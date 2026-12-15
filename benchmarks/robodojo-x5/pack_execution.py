"""X5 simulation only. Both hands retain independent grip evidence throughout a permitted segment."""

from copy import deepcopy

import cv2
import numpy as np

from action_execution import Executor
from action_motion import ARMS
from action_workspace import Permit, SHAPE
from native_opening import box, check_stationary, stationary_items, require
from native_withdraw import actual_row
from offline_carry import digest
from pack_geometry import Shape, geom, shoe_planes
from pack_sweep import pack_motion


def same_target(before, now, name, poly):
    """Check the actual target. A partially hidden target needs multiple unchanged local patches."""
    scores = stationary_items(before, now, {name: poly})
    try:
        check_stationary(scores)
        return dict(halves=scores[name])
    except ValueError:
        pass
    a, b = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for img in (before, now))
    mask = cv2.fillPoly(np.zeros_like(a), [np.int32(poly)], 255)
    key = cv2.goodFeaturesToTrack(a, 60, 0.004, 6, mask=mask, blockSize=3)
    hits, changed = [], []
    for point in [] if key is None else key[:, 0]:
        x, y = map(int, point)
        if min(x, y, 640 - x, 480 - y) < 11:
            continue
        old = a[y - 5 : y + 6, x - 5 : x + 6]
        if old.std() < 11:
            continue
        m = cv2.matchTemplate(b[y - 10 : y + 11, x - 10 : x + 11], old, cv2.TM_CCOEFF_NORMED)
        _, peak, _, pos = cv2.minMaxLoc(m)
        m[pos[1], pos[0]] = -1
        if peak < 0.92 or peak - m.max() < 0.012:
            continue
        (hits if pos == (5, 5) else changed).append([x, y])
    require(
        len(hits) >= 4 and not changed and np.linalg.norm(np.ptp(hits, axis=0)) >= 17,
        f"{name} 抓取前纹理无法确认，原位特征 {len(hits)}，偏移 {len(changed)}。可先将挡住物品的手臂移开",
    )
    return dict(unchanged_patches=hits)


def arm_digest(h):
    return [
        h.arm.name,
        h.item,
        h.stage,
        h.grip_command,
        h.grip_width,
        np.asarray(h.prepared[0]).tolist(),
        np.asarray(h.payload).tolist(),
        h.measured_at_close.tolist(),
        h.object_height,
    ]


def same_load(h, obs, arm):
    reading = h.verify_grip(obs)
    return dict(arm=arm, item=h.item, width_mm=box.Arm.read(obs, arm).width * 1000, **reading)


def guard_pack(c, revision, ticket, cmd, owner):
    require(owner is ticket.owner and not c.box_locked, "装箱执行器与许可不符")
    k = c.step - ticket.start + 1
    for side, h in c.held_objects.items():
        ct = owner.contacts.get(side)
        releasing = bool(ct and ct.release and ct.phase(k) == "release" and h is ct.load)
        require(
            owner.payloads.get(side) is h
            and h.arm.name == side
            and (releasing or cmd["grippers"][side] == h.grip_command),
            "持物手或夹爪命令与许可不符",
        )
    for side, h in owner.payloads.items():
        ct = owner.contacts.get(side)
        if ct and ct.close and k <= ct.segment.delay + ct.lift:
            continue
        if ct and ct.release and k > ct.segment.delay + ct.opened:
            continue
        require(c.held_objects.get(side) is h, "持物消失，停止下发")
    ticket.authorize(c, revision, cmd, owner)


class PackExecutor(Executor):
    def __init__(self, c, rev, outlines, rim, *, initial):
        super().__init__(c, rev, outlines, rim, initial=initial)
        obs = c.fast.observe()
        self.origins = {s: box.Arm.read(obs, s) for s in ARMS}
        self.shapes = {name: Shape.read(name, c.seed, poly) for name, poly in outlines.items()}
        self.obstacles = {o.name: o for o in geom.obstacles(outlines, SHAPE, pad_px=box.OUTLINE_PAD_PX)}
        self.shoe_planes = shoe_planes(c.seed, self.origins["right"], obs["rgb"].get("cam_right_wrist"))
        self.placed = {}
        self.last_fit_step = 0

    @property
    def items(self):
        occupied = {h.item for h in self.c.held_objects.values()} | set(self.placed)
        return {k: v for k, v in self.outlines.items() if k not in occupied}

    def state_key(self):
        c = self.c
        c.check(self.rev)
        require(
            not self.halted
            and c.pending is None
            and c.step == c.actions_sent
            and set(c.held_objects) <= set(ARMS),
            "观测或持物状态失效",
        )
        require(len(self.items) + len(c.held_objects) + len(self.placed) == len(self.outlines), "物品记录不一致")
        hands = {}
        obs = c.fast.observe()
        for side, h in c.held_objects.items():
            require(
                h.arm.name == side and h.item in self.shapes and h.stage in ("lifted", "transported"),
                "持物记录与手臂不符",
            )
            h.verify_grip(obs)
            hands[side] = arm_digest(h)
        if c.box_locked:
            require(len(hands) <= 1 and not self.placed, "不能搬动已装物品的箱子")
        key = super().state_key() if len(hands) < 2 else None
        return digest(
            [
                key,
                self.rev,
                c.scene_version,
                c.preview_version,
                c.step,
                c.limit,
                obs["state"],
                hands,
                self.rim.rim.tolist(),
                self.items,
                self.inventory(),
            ]
        )

    def inventory(self):
        return {
            k: dict(
                estimated_xy_mm=(p.point[:2] * 1000).round(2).tolist(),
                yaw_deg=round(p.facing, 2),
                estimated_base_mm=round(float(p.base * 1000), 2),
            )
            for k, p in self.placed.items()
        }

    def observe(self):
        data = super().observe()
        obs = self.c.fast.observe()
        data.pop("grip", None)
        data["holds"] = {side: same_load(h, obs, side) for side, h in self.c.held_objects.items()}
        data["released_estimates"] = self.inventory()
        data["home_error"] = self.home_error()
        return data

    def home_error(self):
        result = {}
        for side, origin in self.origins.items():
            arm = box.Arm.read(self.c.fast.observe(), side)
            delta = np.linalg.norm(arm.pose[:3] - origin.pose[:3])
            angle = (box.rotation(arm.pose) * box.rotation(origin.pose).inv()).magnitude()
            result[side] = dict(
                mm=round(float(delta * 1000), 3),
                angle_deg=round(float(np.degrees(angle)), 3),
                max_joint_rad=round(float(np.max(abs(arm.joints - origin.joints))), 5),
                open=bool(arm.width >= 0.084),
            )
        return result

    def preview(self, actions):
        self.discard()
        require(
            type(actions) is list and 1 <= len(actions) <= 2 and all(type(x) is dict for x in actions),
            "须指定一或两个动作",
        )
        if self.phase != "free" or any(a.get("op") in ("box_lift", "carry_box", "withdraw") for a in actions):
            require(not self.placed and len(self.c.held_objects) <= 1, "搬箱需要空箱和空手")
            require(
                not any(a.get("op") in ("pick", "place", "home") for a in actions),
                "箱壁接触段不能与抓放或回位组合",
            )
            return super().preview(actions)
        self.serial += 1
        before = self.state_key()
        obs = self.c.fast.observe()
        seen = {}
        for a in actions:
            if a.get("op") == "pick":
                name = a.get("item")
                require(name in self.items, "目标不在桌面")
                seen[name] = same_target(self.initial, obs["rgb"]["cam_head"], name, self.items[name])
        if any(a.get("op") == "place" for a in actions):
            self._measure(obs, None)
            before = self.state_key()
        owner, info = pack_motion(self, actions)
        info["target_checks"] = seen
        require(before == self.state_key(), "预演期间状态改变")
        checksum = digest(owner.commands)
        token = digest([before, self.serial, actions, checksum])[:20]
        self.ticket = Permit(
            token, "packing", before, self.c.step, owner, deepcopy(owner.commands), checksum, deepcopy(actions)
        )
        return dict(
            plan_id=token, action="packing", steps=len(owner.commands), commands_sha256=checksum, detail=info
        )

    def consume(self, plan_id):
        t = self.ticket
        if t is None or t.op != "packing":
            t = super().consume(plan_id)
            if t.op == "box_lift":
                t.owner.enlarged_vote = getattr(self.c, "enlarged_vote", False)
                t.owner.split_lip = getattr(self.c, "packing_revision", 1) >= 5
            return t
        self.ticket = None
        require(t.token == plan_id and t.before == self.state_key(), "装箱许可已过期")
        require(digest(t.commands) == t.checksum == digest(t.owner.commands), "装箱指令与预演不一致")
        return t

    def _readback(self, plan, k, obs):
        c = self.c
        for side, col in zip(ARMS, (0, 7)):
            arm = box.Arm.read(obs, side)
            ct = plan.contacts.get(side)
            part = ct.segment if ct else None
            i = k - part.delay if ct else 0
            phase = ct.phase(k) if ct else "waiting"
            final = not ct or i <= 0 or i >= len(part) or (ct and phase != ct.phase(k + 1))
            box.verify_pose(
                plan.poses[side][k - 1], arm.pose, 0.003 if final else 0.012, 0.04 if final else 0.09, side + phase
            )
            require(
                np.max(abs(arm.joints - plan.path[k, col : col + 6])) <= (0.02 if not ct else 0.12),
                f"{side} 关节偏差超限",
            )
            if ct and ct.close and i == ct.lift:
                h = ct.load
                h.attach(obs)
                h.stage = "lifting"
                c.held_objects[side] = h
                c.evidence("closed", arm=side, item=h.item, width_mm=arm.width * 1000)
            if ct and ct.close and i == len(part):
                h = ct.load
                dz = arm.pose[2] - h.measured_at_close[2]
                require(c.held_objects.get(side) is h and dz >= 0.050, "试抬不足或持物状态改变")
                h.stage = "lifted"
                c.evidence("lifted", arm=side, item=h.item, dz_mm=1000 * dz)
            if ct and ct.release and i == ct.opened:
                h = ct.load
                require(
                    c.held_objects.get(side) is h
                    and arm.width >= h.grip_width + 0.005
                    and abs(arm.width - part.gaps[i - 1]) < 0.004,
                    "未确认松开，停止撤腕",
                )
                h.stage = "released"
                del c.held_objects[side]
                self.placed[h.item] = ct.landing
                c.evidence(
                    "released", arm=side, item=h.item, width_mm=arm.width * 1000, estimate=self.inventory()[h.item]
                )
            if side in c.held_objects and phase != "release":
                c.evidence("grip", **same_load(c.held_objects[side], obs, side))
            if phase == "approach" and i == ct.close:
                require(arm.width >= part.gaps[i - 1] - 0.004, "下探开度异常")
            if side not in c.held_objects and (not ct or i >= len(part) or phase in ("move", "home", "delay")):
                require(arm.width >= 0.084, "空手未完全张开")
        c.hold = self.held

    def _apply(self, t):
        if t.op != "packing":
            return super()._apply(t)
        plan = t.owner
        c = self.c
        start = actual_row(c.fast.observe())
        summary = {}
        for k, cmd in enumerate(t.commands, 1):
            with c.changed:
                before = c.step, c.preview_version, c.scene_version
                obs = c.send_action(self.rev, motion=plan, **cmd)
                require(
                    (c.step, c.preview_version, c.scene_version) == (before[0] + 1, before[1] + 1, before[2]),
                    "装箱动作回读不同步",
                )
            self._readback(plan, k, obs)
            end = actual_row(obs)
            sweep = plan.check(self.model, np.vstack([start, end]), k - 1)
            c.evidence("pack_sweep", **sweep)
            for name, values in sweep["gaps_mm"].items():
                if isinstance(values, dict):
                    values = min(values.values())
                summary[name] = min(summary.get(name, float("inf")), values)
            start = end
        for side, h in c.held_objects.items():
            if side in plan.contacts and not plan.contacts[side].close:
                h.stage = "transported"
        return dict(minimum_mm=summary, released=list(self.placed), official_score_pending=True)

    def outcome(self):
        error = self.home_error()
        released = set(self.placed) == set(self.shapes) and not self.c.held_objects
        home = all(
            e["open"] and e["max_joint_rad"] <= 0.02 and e["mm"] <= 4 and e["angle_deg"] <= 2.5
            for e in error.values()
        )
        return dict(
            reached=bool(released and home and self.phase == "free" and self.c.step <= self.c.limit),
            phase=self.phase,
            estimated_release=self.inventory(),
            held={k: h.item for k, h in self.c.held_objects.items()},
            home_error=error,
            remaining=self.c.limit - self.c.step,
            limits="松爪回读只确认夹爪张开，入箱与任务完成由官方结算判定。",
        )
