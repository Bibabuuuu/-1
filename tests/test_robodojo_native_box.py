"""Checks for the native empty-box evidence. Never start a model or simulator."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "robodojo-x5"
EVIDENCE = DATA / "native-box-20261214"
LOCAL = ROOT / "pack-results/robodojo-official/console-logs" / EVIDENCE.name / "09"
spec = importlib.util.spec_from_file_location("check_native_box_trial", DATA / "check_native_box_trial.py")
audit = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", list(sys.path)):
    spec.loader.exec_module(audit)


class NativeBoxTest(unittest.TestCase):
    def test_separate_demo_and_two_real_approvals(self):
        summary = audit.read(EVIDENCE / "summary.json")
        trace = audit.read(EVIDENCE / "decision_trace.json")
        self.assertEqual(audit.sha(EVIDENCE / "decision_trace.json"), summary["decision_trace_sha256"])
        self.assertEqual(trace["demonstration"], audit.read(DATA / "packing_demo.json")["guidance"])
        self.assertEqual(trace["diagnostic_only"]["actions"], 0)
        initial, approved, trial, carry, final = trace["decisions"]
        result = summary["result"]
        self.assertFalse(initial["reply"]["ok"])
        self.assertEqual(initial["arguments"]["obstacles_px"], approved["arguments"]["obstacles_px"])
        self.assertNotEqual(initial["arguments"]["target_center_px"], approved["arguments"]["target_center_px"])
        self.assertEqual(approved["reply"]["plan_id"], result["selected_plan"])
        self.assertNotEqual(result["selected_plan"], trace["diagnostic_only"]["plan_id"])
        self.assertEqual([x["arguments"] for x in (trial, carry)],
                         [dict(plan_id=result["selected_plan"], stage=s) for s in ("previewed", "lifted")])
        self.assertEqual(trial["reply"]["stage"], "lifted")
        self.assertEqual(trial["steps"][1], carry["steps"][0])
        self.assertEqual(carry["steps"][1], sum(result["steps_by_phase"].values()))
        self.assertEqual(final["final_decision"]["decision"], "done")
        self.assertTrue(result["complete"])
        self.assertFalse(summary["official_full_task_result"]["success"])
        self.assertEqual(sum(t["completed"] for t in summary["iterations"]), 1)
        self.assertEqual(result["reconstruction"]["waypoints"], result["accepted_ik_points"])
        self.assertEqual(result["reconstruction"]["scheduled_commands"], result["steps"])
        region = trace["target_region"]
        delta = 1000 * np.array(result["final"]["center_xy_m"]) - region["center_xy_mm"]
        self.assertTrue(np.all(np.abs(delta) <= region["half_extents_xy_mm"]))

    def test_patch_audit_reports_actual_displacement(self):
        # Perturb a high-texture template rather than assuming the argmin is always zero.
        rng = np.random.default_rng(89)
        pixels = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        target = audit.Box(np.array([0., -.105]), 0., np.array([.185, .167]))
        moved = np.roll(pixels, (5, -7), axis=(0, 1))
        measurements = audit.object_check(pixels, moved, target)
        self.assertEqual(len(measurements), 4)
        for match in measurements.values():
            self.assertEqual(match["shift_px"], [-7, 5])

    @unittest.skipUnless((LOCAL / "end.json").exists(), "requires complete local native observations")
    def test_native_actions_and_reference_misuse(self):
        result = audit.audit(LOCAL)
        self.assertTrue(result["complete"])
        self.assertEqual(result["steps"], 270)
        self.assertEqual(result["stable_rim"]["min_visible_edges"], 4)
        original = audit.rows

        def substitute_reference(file):
            rows = original(file)
            if file.name == "actions.jsonl":
                rows[0]["plan_id"] = audit.read(LOCAL / "reference.json")["result"]["plan_id"]
            return rows

        with patch.object(audit, "rows", side_effect=substitute_reference):
            with self.assertRaisesRegex(ValueError, "unattributed command"):
                audit.audit(LOCAL)


if __name__ == "__main__":
    unittest.main()
