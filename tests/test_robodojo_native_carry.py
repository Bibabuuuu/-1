"""Native handoff integrity. No API or simulator process is started here."""
import json
from pathlib import Path
import sys
from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"benchmarks/robodojo-x5"
RUN = ROOT/"pack-results/robodojo-official/console-logs/native-carry-20261214/01"
with patch.object(sys, "path", [str(DATA), *sys.path]):
    import check_native_carry as audit
    import native_carry_trial as trial
    import offline_carry as carry
    import plan_box_move
    import plan_carry
    import plan_openings


class NativeCarryTest(unittest.TestCase):
    def test_default_model_in_all_x5_trials(self):
        for mod in (plan_box_move, plan_openings, plan_carry, trial):
            model = getattr(mod, "DEFAULT_MODEL", None) or mod.MODEL
            self.assertEqual((model, mod.DEFAULT_EFFORT), ("gpt-6.3-astra", "high"))
        with self.assertRaisesRegex(RuntimeError, "model or effort"):
            trial.Planner(None, None)._post({"tools":[], "model":trial.MODEL, "reasoning":{"effort":"low"}})

    def test_command_must_match_dispatched_stage(self):
        c = trial.CarryRecorder.__new__(trial.CarryRecorder)
        c.handoff, c.step, c.actions_sent = 97, 97, 97
        c.phase_name, c.box_plan = "planner", None
        h = SimpleNamespace(stage="running", check=Mock(), commands=[.04],
                            joints=np.zeros((1,6)), fixed=SimpleNamespace(joints=np.ones(6), command=1.))
        c.permit = c.hold = c.dispatch = h
        c.held_objects = {"left":h}
        args = dict(joints={"left":[0.]*6,"right":[1.]*6}, grippers={"left":.04,"right":1.}, hold_plan=h)
        with patch.object(trial.Console, "send_action") as send:
            c.send_action(1, **args)
            send.assert_called_once()
            send.reset_mock()
            for key, wrong in (("grippers", {"left":.105,"right":1.}),
                               ("joints", {"left":[1.]*6, "right":[1.]*6}), ("hold_plan", None)):
                with self.assertRaises(RuntimeError):
                    c.send_action(1, **{**args, key:wrong})
            c.permit = None
            with self.assertRaises(RuntimeError):
                c.send_action(1, **args)
            send.assert_not_called()

    def test_grip_and_frame_rechecked_before_consumption_can_dispatch(self):
        for change in ("frame","grasp","command","unstable"):
            obs, _ = carry.initial()
            obs["frame"] = 98
            h = SimpleNamespace(stage="lifted", revision=1, check=Mock(), verify_grip=Mock(),
                                item="hammer", grip_command=.04)
            c = SimpleNamespace(hold=h, changed=RLock(), box_plan=None, pending=None, limit=obs["limit"],
                                actions_sent=97, handoff=97, step=97, preview_version=98, held_objects={"left":h},
                                fast=SimpleNamespace(observe=lambda:obs), robodojo_root=None)
            with patch.object(trial, "load_model", return_value=None):
                host = trial.NativeCarry(c, obs)
            host.check_handoff()
            host._ticket = ("approved", carry.digest(obs), [], [])
            if change == "frame":
                c.preview_version += 1
            elif change == "grasp":
                c.held_objects.clear()
            elif change == "command":
                h.grip_command = .05
            else:
                h.verify_grip.side_effect = ValueError("slip")
            with patch.object(trial, "execute_approved") as execute:
                with self.assertRaises(ValueError):
                    host.execute("approved")
                execute.assert_not_called()
                self.assertIsNone(host._ticket)

    def test_public_summary_keeps_distinct_previews_and_one_move(self):
        result = json.loads((DATA/"native-carry-20261214.json").read_bytes())
        calls = result["calls"]
        self.assertEqual([x["result"]["ok"] for x in calls[:-1]], [False, True, False, True, True, True])
        self.assertTrue(all(x["start"] == x["end"] == 97 for x in calls[:-1]))
        self.assertEqual(calls[-1]["arguments"]["plan_id"], calls[-2]["result"]["plan_id"])
        self.assertEqual(calls[-2]["result"]["commands_sha256"], result["commands_sha256"])
        self.assertEqual(calls[-2]["result"]["mode"], "new")
        self.assertEqual((result["handoff"],result["carry_steps"],result["end"]["step"]), (97,47,144))
        self.assertTrue(result["end"]["completed"])
        self.assertFalse(result["official"]["success"])
        self.assertLess(result["error_mm"],3)
        self.assertFalse(result["clock"]["raw_order_passed"])
        self.assertIsNone(result["motion_seconds"])

    @unittest.skipUnless((RUN/"end.json").is_file(), "requires native capture")
    def test_reconstruct_and_reject_tampered_commands(self):
        result = audit.audit(RUN)
        self.assertEqual(result["model_and_effort_verified"], 8)
        self.assertEqual(result["desktop_commands"], 144)
        rows = audit.rows

        def tamper(path):
            records = rows(path)
            if path.name == "actions.jsonl":
                records[97]["action"]["left_ee_joint_state"] = [.105]
            return records

        with patch.object(audit, "rows", side_effect=tamper):
            with self.assertRaisesRegex(ValueError, "motion not authorized"):
                audit.audit(RUN)
