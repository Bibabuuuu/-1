"""Host-owned X5 previews for the skill experiment. Contact phases retain their original checks."""

from dataclasses import dataclass
from copy import deepcopy

import numpy as np

from action_motion import ARMS, compile_motion, hand_state, retreat
from action_skills import Routes
from native_opening import box, check_start, check_stationary, load_choice, pick, stationary_items, require
from offline_carry import digest
from withdraw_proposal import SHAPE, mm, tcp
from robodojo_box_vision import Box
from robodojo_shoe_vision import TABLE_Z, project


CONTACT_PHASES = {
    "pick": ("approach", "close", "test_lift"),
    "box_lift": ("approach", "close", "lift"),
    "carry_box": ("carry", "lower", "open"),
}


def contact_commands(plan, op):
    phases = CONTACT_PHASES[op]
    return [
        dict(
            joints={plan.arm.name: plan.joints[i].tolist(), plan.fixed.name: plan.fixed.joints.tolist()},
            grippers={plan.arm.name: float(plan.commands[i]), plan.fixed.name: plan.fixed.command},
        )
        for i in np.flatnonzero(np.isin(plan.phases, phases))
    ]


def fields(a, required, optional=()):
    if not set(required) <= set(a) <= set(required) | set(optional):
        raise ValueError(f"参数不符，必填 {list(required)}，可选 {list(optional)}")


def table_pixel(xy):
    require(
        type(xy) is list and len(xy) == 2 and all(type(v) in (float, int) and abs(v) < 700 for v in xy),
        "箱心需为桌面 xy 毫米",
    )
    return project(np.array([[xy[0] / 1000.0, xy[1] / 1000.0, TABLE_Z]]), SHAPE)[0].tolist()


@dataclass
class Permit:
    token: str
    op: str
    before: str
    start: int
    owner: object
    commands: list
    checksum: str
    request: list

    def authorize(self, c, revision, cmd, owner):
        c.check(revision)
        i = c.step - self.start
        require(
            c.actions_sent == c.step
            and c.permit is c.dispatch is self.owner is owner
            and 0 <= i < len(self.commands)
            and cmd == self.commands[i],
            "动作超出许可或与预演不符",
        )


class Workspace:
    """Planning can branch at any observed handoff. Only the latest ticket can be consumed."""

    def __init__(self, c, revision, outlines, rim, *, initial=None, wall_px=None):
        self.c, self.rev = c, revision
        self.routes = Routes()
        self.model = box.load_model(c.robodojo_root)
        self.outlines = deepcopy(outlines)
        self.initial = initial
        self.rim = rim
        self.wall_px = wall_px
        self.ticket = None
        self.serial = 0
        self.halted = False

    @classmethod
    def opening(cls, c, revision):
        choice = load_choice()
        image = c.fast.observe()["rgb"]["cam_head"].copy()
        check_start(choice, image)
        args = choice["arguments"]
        # Only the complete visual outlines and rim are fixed. Drop the old grasp, arms and route.
        rim, _ = box.calibrate_source(image, Box.from_pixels(args["box_rim_px"], SHAPE))
        return cls(c, revision, args["obstacles_px"], rim, initial=image)

    @property
    def held(self):
        return next(iter(self.c.held_objects.values()), None)

    @property
    def items(self):
        return {k: v for k, v in self.outlines.items() if self.held is None or k != self.held.item}

    @property
    def phase(self):
        if self.halted:
            return "halted"
        if self.c.box_locked:
            return self.c.box_plan.stage
        return "free"

    def state_key(self):
        c = self.c
        c.check(self.rev)
        require(
            not self.halted and c.pending is None and c.step == c.actions_sent and len(c.held_objects) <= 1,
            "已停止或观测未同步",
        )
        grip = None
        h = self.held
        if h is not None:
            require(
                c.hold is h and c.held_objects.get(h.arm.name) is h and h.stage in ("lifted", "transported"),
                "持物状态过期",
            )
            h.verify_grip(c.fast.observe())
            grip = [
                h.arm.name,
                h.item,
                h.stage,
                h.grip_command,
                h.grip_width,
                np.asarray(h.payload).tolist(),
                np.asarray(h.prepared[0]).tolist(),
                h.object_height,
            ]
        plan = c.box_plan
        contact = None
        if c.box_locked:
            plan.check(c, self.rev)
            contact = [
                plan.token,
                plan.stage,
                plan.source.rim.tolist(),
                plan.target.rim.tolist(),
                self.wall_px,
                plan.tolerance,
                plan.phases.tolist(),
                plan.joints.tolist(),
                plan.commands.tolist(),
                plan.poses.tolist(),
            ]
        return digest(
            [
                self.rev,
                c.scene_version,
                c.preview_version,
                c.step,
                c.limit,
                c.fast.observe()["state"],
                grip,
                self.rim.rim.tolist(),
                self.items,
                contact,
            ]
        )

    def observe(self):
        c = self.c
        obs = c.fast.observe()
        info = dict(
            step=c.step,
            remaining=c.limit - c.step,
            phase=self.phase,
            hands={k: hand_state(box.Arm.read(obs, k)) for k in ARMS},
            held={name: h.item for name, h in c.held_objects.items()},
            box=self.rim.describe(SHAPE),
            table_items=list(self.items),
        )
        if self.phase in ("lifted", "released"):
            p = c.box_plan
            info.update(box_arm=p.arm.name, target=p.target.describe(SHAPE))
            if self.phase == "released":
                seg = retreat(p, box.Arm.read(obs, p.arm.name))
                info["withdraw"] = dict(
                    steps=len(seg),
                    tcp_mm=[
                        [i + 1, *mm(tcp(seg.poses[i]))]
                        for i in sorted(set(range(0, len(seg), 8)) | {len(seg) - 1})
                    ],
                )
        if self.held is not None and not self.halted:
            info["grip"] = self.held.verify_grip(obs)
        return info

    def discard(self):
        self.ticket = None
        c = self.c
        if c.box_plan is not None and c.box_plan.stage == "previewed":
            c.box_plan = None
        if not c.held_objects and c.hold is not None and c.hold.stage == "previewed":
            c.hold = None

    def _refresh(self):
        c = self.c
        require(self.initial is not None and not c.box_locked, "缺少接触前参考图")
        image = c.fast.observe()["rgb"]["cam_head"]
        if c.step:
            check_stationary(stationary_items(self.initial, image, self.items))
        options = {"inner_face": True} if getattr(c, "inner_face", False) else {}
        observed, _ = box.measure_rim(image, self.rim, **options)
        require(np.max(np.linalg.norm(observed.rim - self.rim.rim, axis=1)) <= 0.006, "接触前箱位有变化，需要重测")
        return observed.image(SHAPE).tolist()

    def _contact(self, a):
        c = self.c
        op = a["op"]
        if op == "carry_box":
            fields(a, ["op"])
            p = c.box_plan
            require(self.phase == "lifted", "当前没有已通过试抬的箱子")
            p.check(c, self.rev)
            obs = c.fast.observe()
            box.check_fixed(p, obs)
            arm = box.Arm.read(obs, p.arm.name)
            require(0.0012 < arm.width < 0.007, "夹壁开度异常")
            last = np.flatnonzero(p.phases == "lift")[-1]
            box.verify_pose(p.poses[last], arm.pose, 0.003, 0.04, "转运前")
            fit = box.verify_image(p, obs["rgb"]["cam_head"], "lift")
            return (
                p,
                contact_commands(p, op),
                dict(lift=fit, target=p.target.describe(SHAPE)),
            )
        require(self.phase == "free", "夹壁在途，请先复核当前状态")
        require(a.get("arm") in ARMS, "缺少手臂")
        if op == "pick":
            fields(a, ["op", "arm", "item", "grasp_px", "length_axis_px"])
            require(self.held is None, "当前仅支持一件稳定持物")
            args = {k: v for k, v in a.items() if k != "op"}
            res = pick._preview_empty(
                c,
                self.rev,
                c.step,
                **args,
                hold_grasp_px=None,
                hold_lift_mm=None,
                lift_only=True,
                obstacles_px=self.items,
                box_rim_px=self._refresh(),
            )
            return c.hold, contact_commands(c.hold, op), res
        fields(a, ["op", "arm", "wall_grasp_px", "target_xy_mm"], ["yaw_deg", "via_xy_mm"])
        via = table_pixel(a["via_xy_mm"]) if "via_xy_mm" in a else None
        res = box.preview(
            c,
            self.rev,
            a["arm"],
            self._refresh(),
            a["wall_grasp_px"],
            table_pixel(a["target_xy_mm"]),
            self.items,
            True,
            target_yaw_deg=a.get("yaw_deg", 0),
            via_center_px=via,
        )
        require(res["ok"], res.get("reason", "搬箱预演未通过"))
        return c.box_plan, contact_commands(c.box_plan, op), res

    def preview(self, actions):
        self.discard()
        self.serial += 1
        before = self.state_key()
        c = self.c
        require(
            type(actions) is list and 1 <= len(actions) <= 2 and all(type(a) is dict for a in actions),
            "须提供一至两个动作",
        )
        first = actions[0].get("op")
        if first in CONTACT_PHASES:
            require(len(actions) == 1, "接触和试抬阶段须独立复核")
            owner, cmd, info = self._contact(actions[0])
            op = first
            info = {k: v for k, v in info.items() if k not in ("path_id", "plan_id")}
        else:
            require(self.phase in ("free", "released"), "夹壁未完成，不允许自由移动")
            release = (c.box_plan, self.wall_px) if self.phase == "released" else None
            owner, info = compile_motion(
                c.fast.observe(),
                actions,
                self.routes,
                lambda arm, poses: c.preview(self.rev, arm, poses),
                self.model,
                self.rim,
                self.items,
                held=self.held,
                release=release,
                budget=c.limit - c.step,
            )
            cmd, op = owner.commands, "motion"
        require(before == self.state_key() and 0 < len(cmd) <= c.limit - c.step, "预演期间状态改变或预算不足")
        checksum = digest(cmd)
        token = digest([before, self.serial, actions, checksum])[:20]
        self.ticket = Permit(token, op, before, c.step, owner, deepcopy(cmd), checksum, deepcopy(actions))
        return dict(plan_id=token, action=op, steps=len(cmd), commands_sha256=checksum, detail=info)

    def consume(self, plan_id):
        t, self.ticket = self.ticket, None
        require(t is not None and t.token == plan_id, "没有匹配的最新预演，或该许可已用过")
        require(t.before == self.state_key() and digest(t.commands) == t.checksum, "观测或动作已变更")
        if t.op == "motion":
            require(digest(t.owner.commands) == t.checksum, "轨迹已变更")
        else:
            require(t.owner is (self.c.hold if t.op == "pick" else self.c.box_plan), "接触预案已变更")
            require(digest(contact_commands(t.owner, t.op)) == t.checksum, "接触指令已变更")
        return t
