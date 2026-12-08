"""Staged packing with one simulator owner and a read-only planning worker."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
from threading import Event, Thread
from time import perf_counter

import numpy as np

from nero_fast_tools import ARM, ITEM, MOTION_FIELDS, OPERATOR_PROMPT, vector_schema


def object_schema(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


CHECK_KINDS = ("motion", "holding", "lifted", "released", "in_box", "packed", "settled", "box")
CHECK = object_schema(kind={"type": "string", "enum": list(CHECK_KINDS)}, item=ITEM,
                      arm={"enum": ["left", "right", None], "type": ["string", "null"]})
ACTION = object_schema(tool={"type": "string", "enum": ["move_nero", "set_nero_gripper"]}, arm=ARM,
                       tcp_mm={"anyOf": [vector_schema(3), {"type": "null"}]},
                       orientation=MOTION_FIELDS["orientation"], opening_mm={"type": ["number", "null"]},
                       contact_item=ITEM)
STAGE_SCHEMA = object_schema(decision={"type": "string", "enum": ["execute", "done", "hold"]},
                             reason={"type": "string"}, plan={"type": "array", "items": {"type": "string"}},
                             actions={"type": "array", "items": ACTION},
                             requires={"type": "array", "items": CHECK}, checks={"type": "array", "items": CHECK})

STAGE_PROMPT = OPERATOR_PROMPT + """
You are preparing a verifiable stage, not running the actuators. The local controller executes and verifies.
Your plan is an ordered list of short stage goals covering the remaining task, in the operator's language.
Choose the objects, order, placements, recovery and stage boundaries yourself. For decision execute,
provide commands for plan[0] only, to reach one measurable result. For the unused fields of each action use null.
A move uses world millimeters and an optional orientation as in preview_nero_move.
A gripper command uses opening_mm and passes contact_item when intentionally gripping a named object.
Use at least one check for the executed stage. motion means the requested motion finished, holding means
both jaws contact the named item, lifted additionally means the item rose during the stage, released means
the named item is no longer held, in_box checks its observed location, packed checks the observed placement
rules, settled checks that a released object stays in place, and box requires a visible box.
Use holding as a precondition for a carried-object transfer and box for commands tied to the box position.
For holding and lifted supply both the arm and item. Set unrelated check fields to null.
The supplied images are head, left wrist, right wrist from the same observation. Tools in this request
are read-only and use that snapshot. If a stage is running, plan from its expected completion,
including the arm expected to hold its object. The observed pose still belongs to the running stage.
Do not require a future pose to pass preview from an incompatible snapshot. Plan conditionally and the
controller will preview against the measured state when the preceding stage finishes.
Reconsider the remaining plan in light of any failure, including whether to approach from another side,
retain a grasp, or change which object goes next. A failed attempt can leave partial motion.
For done or hold, return empty actions and checks when no action is needed. Do not report done
until the task and the available evidence support it.
"""

# Minimum changes that can be distinguished in the current RGB-D geometry.
LIFT_EVIDENCE_MM = 10
BOX_CHANGE_MM = 8
SETTLED_DRIFT_MM = 7
SETTLE_SAMPLE_S = .2


@dataclass(frozen=True)
class Observation:
    stamp: dict
    reading: dict
    images: tuple
    tools: object


class PlanInvalid(RuntimeError):
    pass


class StageRejected(RuntimeError):
    def __init__(self, reason, *, uncertain=False, feedback=None):
        super().__init__(reason)
        self.uncertain = uncertain
        self.feedback = feedback


class Preparation:
    def __init__(self, ordinal, observation, prepare, context, model):
        self.ordinal, self.observation = ordinal, observation
        self.started_at = perf_counter()
        self.future = Future()
        self.cancelled = Event()
        self.overlap_steps = 0
        self.conditional = context["running_stage"] is not None
        evidence = (context["last_failure"] or {}).get("evidence") or {}
        self.known_hold_contact = evidence.get("hold_contact")

        def check():
            if self.cancelled.is_set():
                raise PlanInvalid("planning was superseded")

        def worker():
            try:
                proposal, usage = prepare(context, observation.images, observation.tools, check, model=model,
                                          instructions=STAGE_PROMPT, schema=STAGE_SCHEMA)
                self.future.set_result((proposal, usage, perf_counter()))
            except Exception as error:
                self.future.set_exception(error)

        Thread(target=worker, daemon=True, name="nero-stage-planning").start()

    def cancel(self):
        self.cancelled.set()


def validate_proposal(proposal, items):
    if (not isinstance(proposal, dict) or proposal.get("decision") not in ("execute", "done", "hold")
            or not isinstance(proposal.get("reason"), str) or not proposal["reason"].strip()):
        raise StageRejected("慢层没有返回可解析的阶段决定")
    for name in ("plan", "actions", "requires", "checks"):
        if not isinstance(proposal.get(name), list):
            raise StageRejected(f"阶段方案缺少 {name}")
    if any(not isinstance(goal, str) or not goal.strip() for goal in proposal["plan"]):
        raise StageRejected("阶段目标为空")
    if proposal["decision"] != "execute":
        if proposal["actions"]:
            raise StageRejected("结束决定中含有尚未执行的动作")
        return
    if not (proposal["plan"] and proposal["actions"] and proposal["checks"]):
        raise StageRejected("执行阶段需要明确目标、动作及验收条件")
    for check in proposal["requires"] + proposal["checks"]:
        if not isinstance(check, dict) or check.get("kind") not in CHECK_KINDS:
            raise StageRejected("阶段方案包含未知验收条件")
        if check["kind"] in ("motion", "box"):
            continue
        if not isinstance(check.get("item"), str) or check["item"] not in items:
            raise StageRejected("验收条件必须指明场景中的物体")
        if check["kind"] in ("holding", "lifted") and check.get("arm") not in ("left", "right"):
            raise StageRejected("持物条件必须指明左臂或右臂")
    for action in proposal["actions"]:
        if not isinstance(action, dict) or action.get("arm") not in ("left", "right"):
            raise StageRejected("动作必须指明左臂或右臂")
        if action.get("tool") == "move_nero" and isinstance(action.get("tcp_mm"), list) and len(action["tcp_mm"]) == 3:
            continue
        if action.get("tool") == "set_nero_gripper" and type(action.get("opening_mm")) in (int, float):
            continue
        raise StageRejected("阶段方案包含无法放行的动作参数")


def measured_center(reading, item):
    center = reading["items"][item].get("center_mm")
    if center is not None:
        return center
    for arm in reading["arms"].values():
        if arm["held_item"] == item:
            return arm.get("held_center_mm")
    return None


def verify_conditions(conditions, reading, *, initial=None, first_settled=None):
    for check in conditions:
        kind, item, arm = (check.get(key) for key in ("kind", "item", "arm"))
        if kind == "motion":
            continue
        if kind == "box":
            if reading["box"]["center_xy_mm"] is None:
                raise StageRejected("当前相机未确认箱口位置", uncertain=True)
            continue
        holding = {side for side, status in reading["arms"].items() if status["held_item"] == item}
        if kind in ("holding", "lifted") and arm not in holding:
            raise StageRejected(f"{arm} 夹爪未保持 {item} 的双指接触")
        if kind == "lifted":
            before = measured_center(initial or reading, item)
            after = measured_center(reading, item)
            if before is None or after is None:
                raise StageRejected(f"尚无法确认 {item} 离开支撑面", uncertain=True)
            if after[2] - before[2] < LIFT_EVIDENCE_MM:
                raise StageRejected(f"{item} 实测抬升不足以确认离开支撑面")
        if kind in ("released", "in_box", "packed", "settled") and holding:
            raise StageRejected(f"{item} 仍与夹爪同时接触")
        if kind in ("in_box", "packed"):
            mark = reading["items"][item].get("observed_box_check")
            if mark is None:
                raise StageRejected(f"当前相机未确认 {item} 的入箱位置", uncertain=True)
            if not mark["passed" if kind == "packed" else "inside"]:
                raise StageRejected(f"{item} 尚未达到预定的入箱结果", feedback=mark)
        if kind == "settled":
            before = measured_center(first_settled or reading, item)
            after = measured_center(reading, item)
            if before is None or after is None:
                raise StageRejected(f"当前相机看不清 {item} 的释放结果", uncertain=True)
            if np.linalg.norm(np.subtract(after, before)) > SETTLED_DRIFT_MM:
                raise StageRejected(f"{item} 释放后仍在移动")


class NeroStagedJob:
    def __init__(self, fast, prepare, *, task, model, scene, revision, asynchronous, record, check_operator,
                 publish, trace, completed=()):
        self.fast, self.prepare, self.model = fast, prepare, model
        self.task, self.scene, self.revision = task, scene, revision
        self.asynchronous, self.record, self.check_operator = asynchronous, record, check_operator
        self.publish, self.trace = publish, trace
        self.live_tools = fast.tool_set()
        self.completed = list(completed)
        self.plan = []
        self.pending = self.next_plan = None
        self.request_count = 0
        self.current = None
        self.last_failure = None
        self.running_tools = False
        self.last_joints = None
        self.payload = None
        self.lost_contact_steps = 0
        self.payload_initial_depth = 0.
        self.prepared_reported = False

    def snapshot(self):
        self.check_operator()
        reading, images, tools = self.fast.stage_snapshot()
        env = self.fast.env
        stamp = {"scene_version": self.scene, "revision": self.revision, "control_step": env.timestep,
                 "sim_time_s": round(env.data.time, 4), "wall_s": perf_counter(),
                 "cameras": ["head", "left_wrist", "right_wrist"]}
        return Observation(stamp, reading, images, tools)

    def state(self, phase):
        self.publish({"phase": phase, "plan": list(self.plan), "current": None if self.current is None else self.current["plan"][0],
                      "prepared": self.next_plan is not None and self.next_plan.future.done(),
                      "completed": [entry["goal"] for entry in self.completed],
                      "failure": None if self.last_failure is None else self.last_failure["reason"]})

    def request(self, observation, *, reason, running=None):
        self.check_operator()
        context = {"task": self.task, "observation": observation.stamp, "scene": observation.reading,
                   "completed": list(self.completed), "remaining_plan": self.plan[1:] if running else list(self.plan),
                   "running_stage": running, "last_failure": self.last_failure}
        self.request_count += 1
        ticket = Preparation(self.request_count, observation, self.prepare, context, self.model)
        self.trace("plan_requested", plan_revision=ticket.ordinal, reason=reason, observation=observation.stamp,
                   during_stage=running["goal"] if running is not None else None)
        return ticket

    def joint_state(self):
        env = self.fast.env
        return np.r_[*(env.data.qpos[env.q_indices[arm]] for arm in ("left", "right")),
                     *(env.width(arm) for arm in ("left", "right"))]

    def check_shoe_motion(self):
        evidence = self.fast.poll_shoe_motion()
        if evidence is None:
            return
        if self.running_tools:
            self.fast.env.stop_arm()
        wrist = "左腕" if evidence["arm"] == "left" else "右腕"
        raise StageRejected(f"鞋相对{wrist}移动 {evidence['distance_mm']:.1f} mm，"
                            f"转动 {evidence['rotation_deg']:.1f}°",
                            feedback={"shoe_motion": evidence})

    def control_step(self):
        """Called by the simulator owner only after a real actuator step."""
        if not self.running_tools:
            return
        self.check_operator()
        actual = self.joint_state()
        moved = np.any(np.abs(actual - self.last_joints) > 1e-5)
        self.last_joints = actual
        if self.payload is not None:
            arm, item = self.payload
            touching = self.fast.has_grip(arm, item)
            self.lost_contact_steps = 0 if touching else self.lost_contact_steps + 1
            if self.lost_contact_steps >= 2:
                self.fast.check_grips()
                self.fast.env.stop_arm()
                raise StageRejected(f"{arm} 夹持 {item} 的双指接触已丢失")
            depth, pair = self.fast.env.payload_box_contact(item)
            if pair and depth > self.payload_initial_depth + .001:
                self.fast.env.stop_arm()
                raise StageRejected(f"持物碰到箱壁或翻盖。{pair[0]} / {pair[1]}")
        self.check_shoe_motion()
        if not moved or not self.asynchronous or len(self.plan) < 2:
            return
        if self.next_plan is None:
            self.next_plan = self.request(self.snapshot(), reason="overlap",
                                          running={"goal": self.plan[0], "expected": self.current["checks"],
                                                   "commands": self.current["actions"]})
            self.state("执行中 · 后台准备下一段")
        elif not self.next_plan.future.done():
            self.next_plan.overlap_steps += 1
        elif not self.prepared_reported:
            self.prepared_reported = True
            self.state("执行中 · 收到后续预案，待复验")

    def wait_step(self):
        try:
            self.fast.env.step_hold(self.record)
        except RuntimeError as error:
            # Publish the physical update even when the contact guard interrupts the hold.
            self.record()
            raise StageRejected(f"保持时触发接触保护。{error}",
                                feedback={"hold_contact": str(error)}) from error

    def await_plan(self, ticket):
        env = self.fast.env
        started, before = perf_counter(), env.timestep
        while not ticket.future.done():
            self.check_operator()
            try:
                self.wait_step()
            except StageRejected as error:
                if error.feedback["hold_contact"] != ticket.known_hold_contact:
                    self.trace("plan_discarded", reason="new_contact_while_waiting",
                               plan_revision=ticket.ordinal, observation_step=ticket.observation.stamp["control_step"],
                               overlap_motion_steps=ticket.overlap_steps, hold_steps=env.timestep - before)
                    raise
            lost = self.fast.check_grips()
            if lost:
                self.trace("plan_discarded", reason="grasp_changed_while_waiting", lost=lost,
                           plan_revision=ticket.ordinal,
                           observation_step=ticket.observation.stamp["control_step"],
                           overlap_motion_steps=ticket.overlap_steps, hold_steps=env.timestep - before)
                raise StageRejected("等待后续方案时夹持已改变", feedback={"lost": lost})
            self.check_shoe_motion()
        self.check_operator()
        proposal, usage, returned = ticket.future.result()
        plan = proposal.get("plan") if isinstance(proposal, dict) else None
        self.trace("plan_returned", plan_revision=ticket.ordinal, plan=plan,
                   observation_step=ticket.observation.stamp["control_step"], returned_wall_s=returned, request_wall_s=returned - ticket.started_at,
                   overlap_motion_steps=ticket.overlap_steps, hold_steps=env.timestep - before,
                   handoff_wait_s=perf_counter() - started, usage=usage)
        return proposal

    def execute(self, proposal):
        self.running_tools = True
        self.prepared_reported = False
        self.last_joints = self.joint_state()
        try:
            for action in proposal["actions"]:
                self.check_operator()
                tool = action["tool"]
                arm = action["arm"]
                args = {"arm": arm}
                name = self.fast.grip_contacts.get(arm)
                self.payload = (arm, name) if tool == "move_nero" and name is not None else None
                self.lost_contact_steps = 0
                self.payload_initial_depth = 0. if self.payload is None else self.fast.env.payload_box_contact(name)[0]
                if tool == "move_nero":
                    args.update(tcp_mm=action["tcp_mm"], orientation=action.get("orientation"))
                else:
                    args.update(opening_mm=action["opening_mm"], contact_item=action.get("contact_item"))
                result = self.live_tools.invoke(tool, args)
                self.trace("action_result", plan_revision=self.pending.ordinal, tool=tool, arguments=args, result=result)
                self.check_operator()
                if not result["ok"]:
                    raise StageRejected(result["failure"], feedback={"tool": tool, "arguments": args, "result": result})
        finally:
            self.running_tools = False

    def reject(self, error, ticket, observation):
        if self.next_plan is not None:
            self.next_plan.cancel()
            self.trace("plan_discarded", reason="preceding_stage_rejected",
                       observation_step=self.next_plan.observation.stamp["control_step"],
                       overlap_motion_steps=self.next_plan.overlap_steps)
            self.next_plan = None
        ticket.cancel()
        self.last_failure = {"reason": str(error), "goal": self.current["plan"][0] if self.current else None,
                             "evidence": error.feedback, "uncertain": error.uncertain, "observation": observation.stamp}
        self.trace("stage_rejected", plan_revision=ticket.ordinal, **self.last_failure)
        self.current = None
        self.state("等待重规划")
        return self.request(observation, reason="replan")

    @staticmethod
    def verify_base(proposal, planned, actual):
        checks = proposal["requires"] + proposal["checks"]
        if any(check["kind"] in ("box", "in_box", "packed") for check in checks):
            box = actual["box"]["center_xy_mm"]
            if box is None:
                raise StageRejected("接棒时箱口不可见", uncertain=True)
            earlier = planned["box"]["center_xy_mm"]
            if earlier is not None and np.linalg.norm(np.subtract(earlier, box)) > BOX_CHANGE_MM:
                raise StageRejected("箱口已移位，旧坐标需重新规划", feedback={"before": earlier, "now": box})
        verify_conditions(proposal["requires"], actual)

    def run(self):
        boundary = self.snapshot()
        self.pending = self.request(boundary, reason="initial")
        self.state("慢层生成整箱计划")
        try:
            while True:
                try:
                    proposal = self.await_plan(self.pending)
                    if self.fast.env.timestep != boundary.stamp["control_step"]:
                        boundary = self.snapshot()
                    validate_proposal(proposal, self.fast.items)
                    if proposal["decision"] != "execute":
                        if self.pending.conditional:
                            self.pending = self.request(boundary, reason="confirm_after_handoff")
                            continue
                        self.plan = list(proposal["plan"])
                        self.state("完成" if proposal["decision"] == "done" else "慢层保持")
                        self.trace("task_decision", decision=proposal["decision"], reason=proposal["reason"],
                                   observation=boundary.stamp)
                        return proposal
                    self.plan = proposal["plan"]
                    self.current = proposal
                    try:
                        self.verify_base(proposal, self.pending.observation.reading, boundary.reading)
                    except StageRejected as error:
                        if not error.uncertain:
                            raise
                        self.wait_step()
                        boundary = self.snapshot()
                        self.verify_base(proposal, self.pending.observation.reading, boundary.reading)
                    self.trace("stage_started", goal=self.plan[0], observation=boundary.stamp,
                               plan_revision=self.pending.ordinal,
                               planned_at_step=self.pending.observation.stamp["control_step"])
                    self.state("复验通过 · 执行中")
                    self.execute(proposal)
                    observed = self.snapshot()
                    first = observed
                    if any(check["kind"] == "settled" for check in proposal["checks"]):
                        until = self.fast.env.data.time + SETTLE_SAMPLE_S
                        while self.fast.env.data.time < until:
                            self.check_operator()
                            self.wait_step()
                        observed = self.snapshot()
                    try:
                        verify_conditions(proposal["checks"], observed.reading, initial=boundary.reading,
                                          first_settled=first.reading)
                    except StageRejected as error:
                        if not error.uncertain:
                            raise
                        self.wait_step()
                        observed = self.snapshot()
                        verify_conditions(proposal["checks"], observed.reading, initial=boundary.reading,
                                          first_settled=first.reading)
                    subjects = {check["item"] for check in proposal["checks"] if check.get("item")}
                    evidence = {"items": {item: observed.reading["items"][item] for item in sorted(subjects)},
                                "arms": observed.reading["arms"], "box": observed.reading["box"]}
                    self.completed.append({"goal": self.plan[0], "checks": proposal["checks"], "observed": observed.stamp,
                                           "plan_revision": self.pending.ordinal})
                    self.trace("stage_verified", goal=self.plan[0], observation=observed.stamp, plan_revision=self.pending.ordinal,
                               checks=proposal["checks"], evidence=evidence)
                    self.last_failure = None
                    self.current = None
                    self.plan = self.plan[1:]
                    boundary = observed
                    self.pending = self.next_plan or self.request(boundary, reason="serial_handoff")
                    self.next_plan = None
                    self.state("交接检查 · 等待下一段")
                except StageRejected as error:
                    boundary = self.snapshot()
                    self.pending = self.reject(error, self.pending, boundary)
        finally:
            if self.pending is not None:
                self.pending.cancel()
            if self.next_plan is not None:
                self.next_plan.cancel()
