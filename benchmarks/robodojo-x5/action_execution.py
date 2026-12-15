"""One-shot execution of the private action workspace's verified X5 simulator commands."""

import numpy as np
from action_workspace import Workspace, box, pick, require, Box, SHAPE
from native_clear_trial import in_region, target_region
from native_withdraw import actual_row
from withdraw_sweep import dual_sweep, geom


def guard_command(c, revision, *, joints, grippers, hold_plan=None, box_plan=None, motion=None):
    """Common command boundary for the native recorder and offline evidence replay."""
    ticket = c.lease
    require(
        ticket is not None
        and c.phase_name == "planner"
        and sum(x is not None for x in (hold_plan, box_plan, motion)) == 1,
        "当前无有效动作许可",
    )
    if ticket.op == "packing":
        from pack_execution import guard_pack

        require(motion is not None, "缺少双臂装箱预案")
        return guard_pack(c, revision, ticket, dict(joints=joints, grippers=grippers), motion)
    if ticket.op == "pick":
        require(
            hold_plan is not None
            and hold_plan is c.hold
            and hold_plan.stage == "running"
            and not c.box_locked
            and not c.held_objects,
            "无效夹持阶段",
        )
        hold_plan.check(c)
        owner = hold_plan
    elif ticket.op == "motion":
        require(motion is not None and (motion.geometry["withdraw"] is not None) == c.box_locked, "未授权的移动")
        if c.box_locked:
            require(c.box_plan.stage == "running", "撤腕未获许可")
            c.box_plan.check(c, revision)
        owner = motion
    else:
        require(box_plan is not None and box_plan is c.box_plan and box_plan.stage == "running", "无效搬箱阶段")
        box_plan.check(c, revision)
        owner = box_plan
    if c.held_objects:
        h = c.hold
        require(
            h is not None
            and c.held_objects == {h.arm.name: h}
            and h.stage in ("lifted", "transported")
            and grippers[h.arm.name] == h.grip_command,
            "持物记录或夹持指令不符",
        )
    ticket.authorize(c, revision, dict(joints=joints, grippers=grippers), owner)


def monitor_held(c, obs):
    if getattr(getattr(c, "lease", None), "op", None) == "packing":
        # The packing executor knows each arm's contact window and checks it on every readback.
        return
    if c.held_objects:
        h = c.hold
        c.evidence(
            "grip", arm=h.arm.name, width_mm=box.Arm.read(obs, h.arm.name).width * 1000, **h.verify_grip(obs)
        )


class Executor(Workspace):
    def _motion(self, motion):
        c = self.c
        p = c.box_plan if c.box_locked else None
        if p:
            require(p.stage == "released" and p.held is self.held, "松箱交接已失效")
            p.stage = "running"
        last = motion.path[0]
        for i, cmd in enumerate(motion.commands):
            with c.changed:
                step, frame, scene = c.step, c.preview_version, c.scene_version
                obs = c.send_action(self.rev, motion=motion, **cmd)
                require(
                    (c.step, c.preview_version, c.scene_version) == (step + 1, frame + 1, scene), "动作回读不同步"
                )
                if p:
                    p.step, p.frame = c.step, c.preview_version
            current = motion.track(obs, i)
            sweep = motion.check(self.model, np.vstack([last, current]))
            c.evidence("sweep", **sweep)
            last = current
            if p and i + 1 == len(motion.segments[p.arm.name]) and i + 1 < len(motion.commands):
                self._measure(obs, p)
        fit = self._measure(obs, p)
        if p:
            p.check(c, self.rev)
            p.stage = "done"
        if self.held is not None and self.held.arm.name in motion.segments:
            self.held.stage = "transported"
        c.box_rim = fit
        self.rim = Box.from_pixels(fit["box_rim_px"], SHAPE)
        return fit

    def _measure(self, obs, plan):
        head = obs["rgb"]["cam_head"]
        if plan is None:
            expected, tolerance = self.rim, 0.006
            _, fit = box.measure_rim(head, expected, verify_motion=True)
        else:
            expected, tolerance = plan.target, plan.tolerance
            fit = box.verify_image(plan, head, "spread")
        actual = Box.from_pixels(fit["box_rim_px"], SHAPE)
        require(
            fit["edge_count"] >= 3 and np.linalg.norm(actual.rim - expected.rim, axis=1).max() <= tolerance,
            "移动终点箱沿不可确认或偏移超限",
        )
        self.c.evidence("rim", measurement=fit)
        return fit

    def _apply(self, t):
        c, p = self.c, t.owner
        if t.op == "pick":

            def grip(h, arm, i, evidence):
                if evidence:
                    c.evidence("grip", arm=arm.name, width_mm=arm.width * 1000, **evidence)

            return pick.execute(c, self.rev, p.token, "previewed", monitor=grip)["evidence"]
        if t.op == "box_lift":
            self.wall_px = t.request[0]["wall_grasp_px"]
            return box.execute(c, self.rev, p.token, "previewed")["measurement"]
        if t.op == "carry_box":
            active, phases = box._begin_stage(c, self.rev, p.token, "lifted")
            require(
                p is active and tuple(phases) == ("carry", "lower", "open", "withdraw", "spread"), "搬箱阶段异常"
            )
            for phase in phases[:3]:
                fit = box.follow_phase(c, p, phase)
            p.check(c, self.rev)
            self.rim = Box.from_pixels(fit["box_rim_px"], SHAPE)
            p.stage = "released"
            return fit
        return self._motion(p)

    def execute(self, plan_id):
        c = self.c
        with c.changed:
            require(c.lease is None and c.dispatch is None and c.permit is None, "已有动作在执行")
            t = self.consume(plan_id)
            c.lease = t
            c.permit = c.dispatch = t.owner
        try:
            c.evidence("approved", plan_id=t.token, op=t.op, commands_sha256=t.checksum, count=len(t.commands))
            result = self._apply(t)
            require(c.step == c.actions_sent == t.start + len(t.commands), "动作数量与回读不一致")
            self.state_key()
            return dict(sent=len(t.commands), observation=self.observe(), evidence=result)
        except Exception:
            self.halted = True
            if c.box_plan and c.box_plan.stage == "running":
                c.box_plan.stage = "halted"
            raise
        finally:
            with c.changed:
                c.permit = c.dispatch = c.lease = None

    def outcome(self):
        """Assess the terminal state, with no requirements on tool usage or action order."""
        c = self.c
        if self.phase != "free":
            return dict(reached=False, phase=self.phase)
        self.state_key()
        obs = c.fast.observe()
        measured, fit = box.measure_rim(obs["rgb"]["cam_head"], self.rim, verify_motion=True)
        hands = all(
            box.Arm.read(obs, side).width >= 0.084 for side in ("left", "right") if side not in c.held_objects
        )
        row = actual_row(obs)
        arm = self.held.arm.name if self.held else None
        endpoint = dual_sweep(
            self.model, measured, np.vstack([row, row]), self.items, held=self.held, held_arm=arm
        )
        body = geom.carried(self.held, box.Arm.read(obs, arm).pose) if arm else None
        obstacles = geom.obstacles(self.items, SHAPE, body, pad_px=box.OUTLINE_PAD_PX)
        gap = geom.BoxSweep(measured, measured, np.zeros(1), np.zeros(1)).check(obstacles)
        reached = (
            hands
            and fit["edge_count"] >= 3
            and in_region(measured.center, target_region(SHAPE))
            and abs(np.degrees(measured.yaw)) <= 5.0
            and c.step <= c.limit
        )
        return dict(
            reached=bool(reached),
            phase=self.phase,
            empty_hands_open=hands,
            measurement=fit,
            endpoint=endpoint,
            box_gaps_mm=gap,
            remaining=c.limit - c.step,
            held={s: h.item for s, h in c.held_objects.items()},
        )
