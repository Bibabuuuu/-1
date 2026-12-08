"""MuJoCo checks for the stage handoff, with deterministic planner replies."""
from dataclasses import replace
from time import sleep
import unittest

import mujoco
import numpy as np

from nero_fast_tools import NeroFastTools
from nero_pack_arm import CAMERAS
from nero_pack_console import OperatorChange
from nero_staged_workflow import NeroStagedJob
from panda_cup_tray_scene import IMAGE_SIZE
from panda_pack_meshes import load_meshes
from panda_random_pack import ITEMS, RoboDojoPackProgress, make_pack, nero_arms_for_score
from panda_rgbd import RGBD


def condition(kind, arm=None, item=None):
    return {"kind": kind, "arm": arm, "item": item}


def move(tcp, orientation=None):
    return {"tool": "move_nero", "arm": "left", "tcp_mm": tcp, "orientation": orientation,
            "opening_mm": None, "contact_item": None}


def grip(opening, item=None):
    return {"tool": "set_nero_gripper", "arm": "left", "tcp_mm": None, "orientation": None,
            "opening_mm": opening, "contact_item": item}


def response(plan=(), actions=(), requires=(), checks=()):
    return {"decision": "execute" if actions else "done", "reason": "fixture",
            "plan": list(plan), "actions": list(actions), "requires": list(requires), "checks": list(checks)}


def recorded_car_plan(context):
    number = len(context["completed"]) + bool(context["running_stage"])
    if context["last_failure"]:
        return {**response(), "decision": "hold", "reason": context["last_failure"]["reason"]}
    if number == 0:
        return response(("Lift the car", "Place and withdraw"),
                        (move([198.969, 261.606, 935], -25.92), move([198.969, 261.606, 817.403], -25.92),
                         grip(0, "toy_car"), move([200, 264, 985])),
                        checks=(condition("lifted", "left", "toy_car"),))
    if number == 1:
        return response(("Place and withdraw",),
                        (move([77, -8, 980], -180), move([79, -8, 851]), grip(74), move([79, -8, 985])),
                        requires=(condition("holding", "left", "toy_car"), condition("box")),
                        checks=(condition("packed", item="toy_car"), condition("settled", item="toy_car")))
    return response()


def wrist_plan(context):
    number = len(context["completed"]) + bool(context["running_stage"])
    home = list(context["scene"]["arms"]["left"]["home_tcp_mm"])
    if context["last_failure"]:
        alternate = [home[0], home[1], home[2] + 12]
        return response(("Adapt to the new box position",), (move(alternate),),
                        requires=(condition("box"),), checks=(condition("motion"),))
    if number == 0:
        first = [home[0], home[1], home[2] + 23]
        return response(("Raise empty wrist", "Return wrist"), (move(first),), checks=(condition("motion"),))
    if number == 1:
        return response(("Return wrist",), (move(home),),
                        requires=(condition("box"),), checks=(condition("motion"),))
    return response()


def run_case(asynchronous, *, disturb=False, interrupt=False, planner=wrist_plan,
             wait_contact=None, real_recovery=None, task=("Fixture task",), reply_at_step=None):
    meshes = load_meshes()
    items = tuple(replace(item, mesh=meshes[item.name], half_size=meshes[item.name].half_size) for item in ITEMS)
    env, _ = make_pack(17, items=items, robot="nero", ready_pose=True)
    events, snapshots, calls = [], [], []
    shifted = interrupted = False
    stats = RoboDojoPackProgress(env, items, lambda: nero_arms_for_score(env), clock=lambda: env.action_time)

    def trace(event, **fields):
        events.append({"event": event, "step": env.timestep, **fields})

    def check():
        if interrupted:
            raise OperatorChange

    def prepare(context, images, tools, cancelled, **_):
        if reply_at_step is None:
            # A delay here makes the serial/async comparison repeatable without a network call.
            sleep(.22)
        else:
            reply_step = reply_at_step(context)
            while env.timestep < reply_step:
                cancelled()
                sleep(.001)
        cancelled()
        assert set(tools.tools) == {"observe_nero", "preview_nero_move"}
        assert len(images) == 3 and all(not view.flags.writeable for view in images)
        reading = tools.invoke("observe_nero", {})
        assert reading["box"]["center_xy_mm"] == context["scene"]["box"]["center_xy_mm"]
        stats = {"model": "fixture", "requests": 1}
        if real_recovery is not None and context["last_failure"] and not any(call["model"] != "fixture" for call in calls):
            proposal, stats = real_recovery(context, images, tools, cancelled, **_)
        else:
            proposal = planner(context)
        calls.append({"context": context, "decision": proposal["decision"], "model": stats["model"]})
        return proposal, stats

    def record():
        nonlocal shifted, interrupted
        stats.sample()
        job.control_step()
        if job.next_plan and disturb and not shifted:
            env.data.mocap_pos[env.box_mocap, 0] += .038
            mujoco.mj_forward(env.model, env.data)
            shifted = True
        if job.next_plan and interrupt:
            interrupted = True
        if reply_at_step is None:
            sleep(.016)

    if wait_contact is not None:
        def hold_with_contact(callback):
            env_step_hold()
            if not job.completed:
                raise RuntimeError(wait_contact)
            callback()

        env_step_hold = env.step_hold
        env.step_hold = hold_with_contact

    try:
        with mujoco.Renderer(env.model, height=IMAGE_SIZE, width=IMAGE_SIZE * 3 // 2) as renderer:
            views = tuple(RGBD(env, renderer, name, robot_prefixes=("nero_",)) for name in CAMERAS)
            fast = NeroFastTools(env, views, items, record, lambda *_: None, lambda *_: None)
            model = "gpt-6.2-astra" if real_recovery is not None else "fixture"
            job = NeroStagedJob(fast, prepare, task=task, model=model, scene=1, revision=5,
                                asynchronous=asynchronous, record=record, check_operator=check,
                                publish=snapshots.append, trace=trace)
            try:
                outcome = job.run()
            except OperatorChange:
                if not interrupt:
                    raise
                outcome = {"decision": "interrupted"}
                assert job.next_plan.cancelled.is_set()
            stats.sample()
            return {"result": outcome, "events": events, "calls": calls, "completed": job.completed,
                    "scoring": stats.snapshot(), "shifted": shifted, "step": env.timestep}
    finally:
        env.close()


class NeroStageTests(unittest.TestCase):
    def test_empty_jaw_can_reopen_after_closing(self):
        env, _ = make_pack(17, robot="nero", ready_pose=True)
        try:
            env.side = "right"
            pair = {"nero_right_gripper_link1", "nero_right_gripper_link2"}
            contacted = False

            def record_contact():
                nonlocal contacted
                contacted |= any({env.geoms[touch.geom1], env.geoms[touch.geom2]} == pair and touch.dist <= -.0004
                                 for touch in env.data.contact)

            env.hold(1, 50, after_step=record_contact)
            self.assertLess(env.width(), .008)
            self.assertTrue(contacted)
            self.assertTrue(env.opening_clear(-1, np.empty((0, 3))))
            env.hold(-1, 50)
            self.assertGreater(env.width(), .085)
        finally:
            env.close()

    def test_known_hold_contact_does_not_discard_a_recovery(self):
        contact = "contact guard stopped at nero_right_gripper_base / box_flap_front"

        def recover(context):
            if context["completed"]:
                return response()
            home = context["scene"]["arms"]["left"]["home_tcp_mm"]
            return response(("Move the free wrist",), (move([*home[:2], home[2] + 23]),),
                            checks=(condition("motion"),))

        outcome = run_case(True, planner=recover, wait_contact=contact)
        self.assertEqual(outcome["result"]["decision"], "done", outcome["events"])
        discarded = [row for row in outcome["events"] if row["event"] == "plan_discarded"]
        self.assertEqual([row["reason"] for row in discarded], ["new_contact_while_waiting"])
        replan = next(row["context"] for row in outcome["calls"] if row["context"]["last_failure"])
        self.assertEqual(replan["last_failure"]["evidence"]["hold_contact"], contact)
        self.assertEqual(len(outcome["completed"]), 1)

    def test_schedules_and_stale_candidate(self):
        serial, parallel = run_case(False), run_case(True)
        for trial in (serial, parallel):
            self.assertEqual(trial["result"]["decision"], "done", trial["events"])
            self.assertEqual(len(trial["completed"]), 2)
            action_steps = sum(row["result"]["advanced_steps"] for row in trial["events"]
                               if row["event"] == "action_result")
            self.assertEqual(trial["scoring"]["steps"], action_steps // 2)
        def returns(trial):
            return [row for row in trial["events"] if row["event"] == "plan_returned"]

        self.assertTrue(all(not row["overlap_motion_steps"] for row in returns(serial)))
        self.assertTrue(any(row["overlap_motion_steps"] > 0 for row in returns(parallel)))
        self.assertTrue(returns(serial)[1]["hold_steps"] > 0)
        self.assertGreater(parallel["scoring"]["steps"], 0)

        changed = run_case(True, disturb=True)
        self.assertTrue(changed["shifted"])
        self.assertEqual([row["goal"] for row in changed["completed"]],
                         ["Raise empty wrist", "Adapt to the new box position"])
        stale = next(row for row in changed["events"] if row["event"] == "stage_rejected")
        self.assertIn("箱口已移位", stale["reason"])
        self.assertNotIn("Return wrist", [row.get("goal") for row in changed["events"] if row["event"] == "stage_started"])
        correction = next(row["context"] for row in changed["calls"] if row["context"]["last_failure"])
        self.assertEqual(correction["last_failure"]["observation"], correction["observation"])
        self.assertGreater(correction["observation"]["control_step"],
                           next(row["observation"]["control_step"] for row in changed["events"] if row.get("reason") == "overlap"))

        stopped = run_case(True, interrupt=True)
        self.assertEqual(stopped["result"]["decision"], "interrupted")
        self.assertFalse(any(row["event"] == "stage_verified" for row in stopped["events"]))

    def test_car_placement_and_official_score(self):
        trial = run_case(True, planner=recorded_car_plan)
        self.assertEqual(trial["result"]["decision"], "done", trial["events"])
        self.assertEqual(len(trial["completed"]), 2)
        self.assertEqual(trial["scoring"]["score"], 10, trial["scoring"])
        self.assertTrue(trial["scoring"]["marks"]["toy_car"]["passed"])
        self.assertFalse(trial["scoring"]["success"])

    def test_seed_17_reports_shoe_slip_before_losing_contact(self):
        # Reproduce the actual grasp and lift before the slow reply in seed17-async-ba69bc83.
        def approach(pose, orientation=None):
            return {**move(pose, orientation), "arm": "right"}

        def stage(context):
            return len(context["completed"]) + bool(context["running_stage"])

        def plan(context):
            if context["last_failure"]:
                return {**response(), "decision": "hold", "reason": "received shoe measurement"}
            if stage(context) == 0:
                return response(("Grip the shoe", "Lift the shoe", "Transfer"),
                                (approach([31.136, -260.34, 832.797], {"grasp_axis_deg": -166.98}),
                                 {**grip(0, "shoe"), "arm": "right"}),
                                checks=(condition("holding", "right", "shoe"),))
            if stage(context) == 1:
                return response(("Lift the shoe", "Transfer"), (approach([31.136, -260.34, 960]),),
                                requires=(condition("holding", "right", "shoe"),),
                                checks=(condition("lifted", "right", "shoe"),))
            return response()

        def ready_at(context):
            return 0 if context["last_failure"] else (952, 1517, 2300)[stage(context)]

        trial = run_case(True, planner=plan, reply_at_step=ready_at)
        self.assertEqual([entry["goal"] for entry in trial["completed"]], ["Grip the shoe", "Lift the shoe"])
        self.assertEqual(trial["result"]["reason"], "received shoe measurement", trial["events"])
        incoming = next(call["context"] for call in trial["calls"] if call["context"]["last_failure"])
        alert = incoming["last_failure"]["evidence"]["shoe_motion"]
        measured = incoming["scene"]["arms"]["right"]
        self.assertEqual(measured["held_item"], "shoe")
        self.assertEqual(measured["shoe_tracking"], alert)
        self.assertEqual(alert["camera"], "nero_right_wrist")
        self.assertGreater(alert["distance_mm"], 9)
        lift_end = trial["completed"][1]["observed"]["control_step"]
        self.assertGreater(alert["control_step"], lift_end)
        self.assertLess(alert["control_step"] - lift_end, 300)
        self.assertLess(trial["scoring"]["steps"], 40, trial["scoring"])


if __name__ == "__main__":
    unittest.main()
