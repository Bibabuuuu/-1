"""Official X5 handoff trial. Fixed grasp through lift, then only model-approved travel."""
import argparse
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from native_clear_trial import (ClearRecorder, Console, DEFAULT_EFFORT, HERE, LoggedDecision, MODEL,
                                VisualToolResult, digest, load_api_key, log, pick, run, save_hold, write)
from carry_tools import tools_for
from check_carry import ARCHIVE, ASSETS, require
from offline_carry import CarryPreview
from plan_carry import geometry_context, SCHEMA
from robodojo_box_x5 import load_model

GOAL = (-.286, -.080, 1.042)
POLICY = """你是 ARX X5 慢层，正在官方仿真中操作。左手已试抬锤子。请持稳避障，将左腕 link6 移至 goal，
到达后保持夹持并停止。右臂保持不动。三路图按头、左腕、右腕排列。几何估计来自开局标注和当前手腕读数。
请自行选择工具和路线，在满足约束的前提下尽量减少动作步数。预演不移动，预演失败可换路线。
只有最新通过的 plan_id 可以执行一次，执行后请核对回读。若执行中止或夹持不明则保持停止，不重抓。
每轮最多一个工具，最多八次调用。用中文报告实际结果和局限。"""


class Planner(LoggedDecision):
    allowed = {"observe_carry", "read_route", "preview_direct", "preview_route", "execute_route"}
    max_requests = 9


class CarryRecorder(ClearRecorder):
    def send_action(self, revision, *, joints, grippers, hold_plan):
        h = self.hold
        if (h is None or h is not hold_plan or h is not self.dispatch or h is not self.permit
                or h.stage != "running" or self.box_plan or self.step != self.actions_sent):
            raise RuntimeError("Active carry stage required")
        h.check(self)
        if self.phase_name == "setup" and not self.held_objects:
            index = self.step
        elif self.phase_name == "planner" and self.held_objects.get("left") is h:
            index = self.step - self.handoff
        else:
            raise RuntimeError("Unexpected owner of action")
        if (not 0 <= index < len(h.joints)
                or joints != {"left": h.joints[index].tolist(), "right": h.fixed.joints.tolist()}
                or grippers != {"left": float(h.commands[index]), "right": h.fixed.command}):
            raise RuntimeError("Action not covered by preview")
        return Console.send_action(self, revision, joints=joints, grippers=grippers)


def execute_approved(c, stage):
    h = c.hold

    def monitor(plan, active, i, texture):
        log(c.out / "grip.jsonl", step=c.step, owner=c.phase_name, phase=str(plan.phases[i]),
            width_mm=active.width*1000, command=float(plan.commands[i]), **texture)

    c.permit = c.dispatch = h
    try:
        return pick.execute(c, h.revision, h.token, stage, monitor=monitor)
    finally:
        c.permit = c.dispatch = None


def setup_args(image, archive=ARCHIVE):
    """Reject a different layout before using any recorded image annotation."""
    record = json.loads((HERE / "native-clear-20261214.json").read_bytes())
    states = (archive / "states.jsonl").read_bytes()
    raw = (archive / "frames/0000-head.png").read_bytes()
    require(digest(states) == record["hashes"]["states.jsonl"]
            and digest(raw) == json.loads(states.splitlines()[0])["head_sha256"], "reference hash")
    reference = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    require(image.shape == reference.shape, "head shape differs")
    args = record["calls"][2]["arguments"]
    require(args["arm"] == "left" and args["item"] == "hammer", "expected left hammer grasp")
    # Never supply a recorded avoidance point or trajectory, even to the setup solver.
    del args["hold_grasp_px"], args["hold_lift_mm"]
    diff = cv2.absdiff(reference, image)
    errors = {}
    for name, region in {**args["obstacles_px"], "box": args["box_rim_px"],
                         "contact": [args["grasp_px"]]}.items():
        x, y = np.min(region, axis=0)
        u, v = np.max(region, axis=0)
        errors[name] = float(diff[y-8:v+9, x-8:u+9].mean())
    require(max(errors.values()) < 4., f"initial RGB differs from reference: {errors}")
    return args, errors


def prepare(c, revision):
    initial = c.fast.observe()
    args, errors = setup_args(initial["rgb"]["cam_head"])
    plan = pick.preview(c, revision, **args, hold_grasp_px=None, hold_lift_mm=None, lift_only=True)
    require(plan["steps"]["move_aside"] == 0 and c.hold.phases[-1] == "test_lift", "unexpected prefix")
    save_hold(c)
    write(c.out / "setup.json", dict(owner="fixed_grasp", args=args, rgb_mae=errors, preview=plan))
    execute_approved(c, "previewed")
    h = c.hold
    h.check(c)
    texture = h.verify_grip(c.fast.observe())
    require(h.stage == "lifted" and c.step == c.actions_sent == len(h.commands), "failed handoff")
    c.handoff = c.step
    c.phase_name = "planner"
    print("lifted", c.step, "steps, grip mm", h.grip_width*1000, flush=True)
    return dict(revision=revision, scene=c.scene_version, step=c.step, frame=c.preview_version, limit=c.limit,
                arm=h.arm.name, held={"left": h.item}, grip_command=h.grip_command,
                state=c.fast.observe()["state"], pick=h.measured_at_close.tolist(),
                box_rim_px=plan["box"]["box_rim_px"], outlines=args["obstacles_px"],
                stable=True, box_locked=c.box_locked, texture=texture)


class NativeCarry(CarryPreview):
    def __init__(self, c, obs):
        self.c = c
        self.lift = c.hold
        super().__init__(load_model(c.robodojo_root), obs, self.official_ik)

    @property
    def sent_count(self):
        return self.c.actions_sent - self.c.handoff

    def check_handoff(self):
        c, h = self.c, self.lift
        h.check(c)
        if (c.hold is not h or h.stage != "lifted" or c.box_plan or c.pending or c.limit != self.obs["limit"]
                or self.sent_count or set(c.held_objects) != {"left"} or c.held_objects["left"] is not h
                or h.grip_command != self.obs["grip_command"] or h.item != self.obs["held"]["left"]
                or c.step != self.obs["step"] or c.preview_version != self.obs["frame"]
                or c.fast.observe()["state"] != self.obs["state"]):
            raise ValueError("交接状态已变化")
        h.verify_grip(c.fast.observe())

    def official_ik(self, name, poses, seed):
        self.check_handoff()
        return self.c.preview(self.lift.revision, name, poses)

    def preview(self, goal, source=None, parent=None):
        self.invalidate()
        self.check_handoff()
        result = super().preview(goal, source, parent)
        self.check_handoff()
        return result

    def execute(self, plan_id):
        c = self.c
        with c.changed:
            commands, poses = self.consume(plan_id)
            self.check_handoff()
            active = pick.Arm.read(c.fast.observe(), "left")
            fixed = pick.Arm.read(c.fast.observe(), "right")
            require(all(cmd["left_ee_joint_state"] == [self.lift.grip_command]
                        and cmd["right_ee_joint_state"] == [fixed.command]
                        and cmd["right_arm_joint_state"] == fixed.joints.tolist() for cmd in commands),
                    "fixed arm or grip changed")
            # Keep the anchor and target gripper command. Replace only the motion segment.
            c.hold = replace(self.lift, token=plan_id, arm=active, fixed=fixed,
                             poses=poses, joints=np.array([cmd["left_arm_joint_state"] for cmd in commands]),
                             phases=np.repeat("move_aside", len(poses)),
                             commands=np.full(len(poses), self.lift.grip_command))
            c.held_objects["left"] = c.hold
            save_hold(c)
        try:
            execute_approved(c, "lifted")
        finally:
            self.obs.update(state=c.fast.observe()["state"], step=c.step, stable=c.hold.stage == "transported")


def run_planner(c, key):
    revision = c.fresh_revision("setup")
    obs = prepare(c, revision)
    host = NativeCarry(c, obs)
    context = geometry_context(obs, GOAL)
    context.update(step=c.step, grip_width_mm=obs["state"]["left_gripper_width_m"][0]*1000,
                   wrist_tracking=obs["texture"], goal_tolerance_mm=3)
    tools = tools_for(host, GOAL, native=True)

    def wrap(name, callback):
        def invoke(args):
            c.check(revision)
            start = c.step
            log(c.out / "requests.jsonl", step=start, tool=name, arguments=args)
            result = callback(args)
            _, frames, _ = c.read(revision)
            result.update(stage=c.hold.stage, step=c.step, width_mm=c.fast.observe()["state"]["left_gripper_width_m"][0]*1000)
            log(c.out / "calls.jsonl", start=start, step=c.step, tool=name, arguments=args,
                result=result, frames=[digest(f) for f in frames])
            print("tool", start, name, c.step, result["ok"], result.get("reason", ""), flush=True)
            return VisualToolResult(result, frames)
        return invoke

    tools.tools = {k: (spec, wrap(k, cb)) for k, (spec, cb) in tools.tools.items()}
    _, frames, _ = c.read(revision)
    write(c.out / "input.json", dict(model=MODEL, effort=DEFAULT_EFFORT, context=context, frames=[digest(f) for f in frames],
                                     obs=obs, instructions=POLICY, schema=SCHEMA, tools=[s for s, _ in tools.tools.values()]))
    api = Planner(key, c.out)
    reply, stats = api.plan_stage(context, frames, tools, lambda: c.check(revision), model=MODEL,
                                  instructions=POLICY, schema=SCHEMA, effort=DEFAULT_EFFORT)
    error = float(np.linalg.norm(c.fast.observe()["state"]["left_ee_pose"][:3] - np.array(GOAL)))
    write(c.out / "answer.json", dict(reply=reply, stats=stats, error_mm=error*1000))
    print("planner", reply, stats, error*1000, "mm", flush=True)
    if (reply["result"] != "done" or error > .003 or c.hold.stage != "transported"
            or host.sent_count != len(c.hold.commands) or c.step != c.actions_sent):
        return False
    c.hold.verify_grip(c.fast.observe())
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robodojo-root", type=Path, default=ASSETS)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--policy-port", type=int, default=16170)
    parser.add_argument("--api-key-file", type=Path, default=Path(".env.local"))
    parser.add_argument("--execute", action="store_true", required=True)
    parser.set_defaults(seed=2, desktop="desktop-tailscale")
    args = parser.parse_args()
    key = load_api_key(args.api_key_file)
    require(key, "missing configured planner")
    cv2.setNumThreads(1)
    sources = [HERE / (k + ".py") for k in ("native_carry_trial", "offline_carry", "carry_tools",
                                            "skill_program", "plan_carry", "check_carry")]
    sys.exit(0 if asyncio.run(run(args, key, recorder=CarryRecorder, planner=run_planner, extra_sources=sources)) else 1)
