"""Dense simultaneous X5 checks for pickup, free travel, placement and homing."""

from dataclasses import dataclass
from pack_geometry import separate_by_view

import numpy as np
from action_motion import ARMS
from native_withdraw import actual_row
from pack_geometry import (
    TABLE_Z,
    Body,
    arm_pairs,
    box,
    check_wrist,
    geom,
    measured_frame,
    parts,
    require,
    stands,
    walls,
)
from pack_routes import OTHER, home, prepare_pick, prepare_place, motion


def shell_check(geoms, static):
    return np.minimum.reduce([v.gap(s) for v in geoms for s in static])


def clearance(geoms, centers, radii):
    return np.minimum.reduce([body.spheres(centers, radii) for body in geoms])


def paired_landing_gap(left, right):
    """Independent release predictions must not allocate the same final space twice."""
    pair = shell_check(left.settled(), right.settled())
    return geom.gap_check("两件物品落位", np.atleast_1d(pair), 0.006)


def stable_parts(shape):
    # These estimates use each object's height and long axis; add 6 mm horizontally
    # for annotation error. They are never used in the separate box-moving checks.
    return [Body(b.center, b.axes, b.half + np.array([0.006, 0.006, 0.002])) for b in shape.body()]


def pack_motion(ws, actions):
    require(1 <= len(actions) <= 2, "每段只能包含一到两个动作")
    c = ws.c
    obs = c.fast.observe()
    arms = {name: box.Arm.read(obs, name) for name in ARMS}
    payloads = dict(c.held_objects)
    contacts = {}
    acquiring = set()
    for name, arm in arms.items():
        require(arm.width >= 0.084 or name in payloads, "有未登记的闭合夹爪")
        pose, _ = ws.model.frames(name, arm.joints, arm.width)
        box.verify_pose(pose[0], arm.pose, 0.002, 0.025, "动作起点")

    def ik(arm, poses):
        return c.preview(ws.rev, arm, poses)

    for action in actions:
        arm = action.get("arm")
        require(arm in arms and arm not in contacts, "一段中每只手臂至多一个动作")
        op = action["op"]
        if op == "pick":
            item = action.get("item")
            require(
                arm not in payloads and item in ws.items and item not in acquiring,
                "手臂已持物、目标不在桌面或两手选中同一件",
            )
            acquiring.add(item)
            contact = prepare_pick(ws, action, arms, ik)
            payloads[arm] = contact.load
        elif op == "place":
            require(arm in payloads, "放物需要该臂已试抬并握稳")
            contact = prepare_place(ws, action, arms, ik)
        elif op == "home":
            require(arm not in payloads, "不能带着物品回位")
            contact = home(arms[arm], ws.origins[arm], action, ws.model)
        else:
            require(op == "move", "无效的装箱动作")
            contact = motion(ws, action, arms, ik)
        contacts[arm] = contact
    require(min(ct.segment.delay for ct in contacts.values()) == 0, "至少一臂立即开始")
    total = max(len(ct.segment) + ct.segment.delay for ct in contacts.values())
    require(total <= c.limit - c.step, f"本段需要 {total} 步，超过剩余 {c.limit - c.step} 步")
    slots = np.arange(1, total + 1)
    q, pose, grip, width = {}, {}, {}, {}
    for name, arm in arms.items():
        initial = c.held_objects[name].grip_command if name in c.held_objects else arm.command
        if name not in contacts:
            q[name] = np.tile(arm.joints, (total, 1))
            grip[name] = np.full(total, initial)
            width[name] = np.full(total, arm.width)
            pose[name] = np.tile(arm.pose, (total, 1))
        else:
            p = contacts[name].segment
            idx = np.clip(slots - p.delay, 0, len(p))
            q[name] = np.vstack([arm.joints, p.joints])[idx]
            grip[name] = np.r_[initial, p.commands][idx]
            width[name] = np.r_[arm.width, p.gaps][idx]
            pose[name] = np.vstack([arm.pose, p.poses])[idx]
    path = np.vstack([actual_row(obs), np.c_[q["left"], width["left"], q["right"], width["right"]]])
    cmds = [
        dict(
            joints={name: q[name][i].tolist() for name in ARMS},
            grippers={name: float(grip[name][i]) for name in ARMS},
        )
        for i in range(total)
    ]
    static = {k: stable_parts(ws.shapes[k]) for k in ws.items if k not in acquiring}
    fixed = {k: p.settled() for k, p in ws.placed.items()}
    plan = Combined(
        contacts,
        payloads,
        walls(ws.rim),
        static,
        fixed,
        pose,
        path,
        cmds,
        ws.shoe_planes,
        getattr(c, "packing_revision", 1) >= 4,
    )
    result = plan.check(ws.model)
    result["parts"] = [ct.segment.info | {"delay": ct.segment.delay} for ct in contacts.values()]
    return plan, result


@dataclass
class Combined:
    contacts: dict
    payloads: dict
    barriers: dict
    stationary: dict
    filled: dict
    poses: dict
    path: np.ndarray
    commands: list
    shoe_planes: object
    check_landings: bool

    def check(self, model, path=None, start=0):
        predicted = path is None
        path = self.path if predicted else path
        idx, poses, centers = measured_frame(model, path)
        times = np.interp(np.arange(idx[-1] + 1), idx, np.arange(len(path)) + start)
        gaps = {"arms": arm_pairs(model, centers)}
        static = self.stationary | self.filled
        r = model.radii
        for side in ARMS:
            if predicted:
                box.verify_pose(self.poses[side], poses[side][idx[1:]], 0.002, 0.035, side + " 正向复核")
            c = centers[side]
            env = check_wrist(model, side, c, self.barriers)
            for name, bodies in static.items():
                env[name] = geom.gap_check(side + " 与 " + name, clearance(bodies, c, r), 0.004)
            gaps[side] = env
        moving = {}
        shoe_pose = None
        for side, h in self.payloads.items():
            contact = self.contacts.get(side)
            item = h.item
            trace = poses[side].copy()
            carrying = np.ones(len(trace), dtype=bool)
            if contact and contact.close:
                until = contact.segment.delay + contact.lift
                trace[times <= until] = h.prepared[0]
                carrying = times > until + 5
            if contact and contact.release:
                until = contact.segment.delay + contact.release
                trace[times >= until] = contact.segment.poses[contact.release - 1]
            point, frame = h.load_at(trace)
            p = parts(item, point, frame)
            if item == "shoe":
                shoe_pose = (point, frame, h.shape)
            moving[side] = p
            # The grasping pads may contact only their own object. The other
            # hand and all non-pad links continue to see its full envelope.
            own = centers[side][:, ~model.pads]
            env = {
                "own": geom.gap_check(item + " 与自身腕部", clearance(p, own, r[~model.pads]), 0.002),
                OTHER[side]: geom.gap_check(item + " 与另一臂", clearance(p, centers[OTHER[side]], r), 0.008),
            }
            for name, barrier in self.barriers.items():
                if name == "floor" and not carrying.any():
                    continue
                dist = shell_check(p, [barrier])
                env[name] = geom.gap_check(item + " 与箱体 " + name, dist, 0.002)
            bottom = np.minimum.reduce([v.corners()[..., 2].min(-1) for v in p])
            if carrying.any():
                env["table"] = geom.gap_check(item + " 与桌面", bottom[carrying] - TABLE_Z, 0.004)
            require(bottom.min() >= TABLE_Z - 0.002, "持物接触段超出桌面")
            for name, bodies in static.items():
                dist = shell_check(p, bodies)
                if self.shoe_planes is not None:
                    if name == "shoe" and name in self.stationary:
                        dist = np.maximum(dist, separate_by_view(self.shoe_planes, p))
                    if item == "shoe":
                        dist = np.maximum(dist, separate_by_view(self.shoe_planes, bodies, shoe_pose))
                env[name] = geom.gap_check(item + " 与 " + name, dist, 0.006)
            env["stands"] = geom.gap_check(item + " 与支架", shell_check(p, stands()), 0.004)
            bound = np.vstack([b.corners().reshape(-1, 3) for b in p])
            require((np.abs(bound[:, :2] - [0, -0.05]) <= [0.69, 0.54]).all(), "持物范围超出桌边")
            if contact and contact.release:
                # Reserve the destination on the other arm through release and withdrawal.
                after = times >= contact.release + contact.segment.delay
                if after.any():
                    swept = contact.landing.settled()
                    if self.check_landings:
                        env["retreat"] = geom.gap_check(
                            item + " 落位与自身腕部", clearance(swept, own[after], r[~model.pads]), 0.002
                        )
                    env["landing"] = geom.gap_check(
                        item + " 落位与另一臂", clearance(swept, centers[OTHER[side]][after], r), 0.008
                    )
            gaps[item] = env
        if len(moving) == 2:
            pair = shell_check(moving["left"], moving["right"])
            if shoe_pose is not None and self.shoe_planes is not None:
                (other,) = [k for k, v in self.payloads.items() if v.item != "shoe"]
                pair = np.maximum(pair, separate_by_view(self.shoe_planes, moving[other], shoe_pose))
            gaps["loads"] = geom.gap_check("两件物品", pair, 0.006)
            if self.check_landings and len(self.contacts) == 2 and all(v.release for v in self.contacts.values()):
                gaps["landings"] = paired_landing_gap(
                    self.contacts["left"].landing, self.contacts["right"].landing
                )
            for side, ct in self.contacts.items():
                if ct.release:
                    after = times >= ct.release + ct.segment.delay
                    if after.any():
                        settled = ct.landing.settled()
                        dist = shell_check(moving[OTHER[side]], settled)
                        geom.gap_check("另一件物品与落位", dist[after], 0.006)
        return dict(samples=len(times), gaps_mm=gaps)
