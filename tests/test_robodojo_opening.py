"""No network or simulator. Exercise overlap, cancellation and observation guards."""

import sys
from pathlib import Path
from threading import Event, RLock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "benchmarks/robodojo-x5"), *sys.path]):
    import native_opening as trial
    import check_native_opening as verification


class Opening(unittest.TestCase):
    def test_captured_choice(self):
        choice = trial.load_choice()
        self.assertEqual(choice["arguments"]["grasp_px"], [253, 286])
        self.assertEqual(choice["arguments"]["hold_grasp_px"], [193, 323])
        self.assertEqual(choice["arguments"]["hold_lift_mm"], 120)

    def test_summary_and_intervention_boundaries(self):
        results = verification.read(trial.HERE / "native-opening-20261215.json")
        self.assertEqual([r["checked_actions"] for r in results], [125, 233, 255, 234, 379])
        self.assertTrue(all(not r["official"]["success"] and r["official"]["score"] == 0 for r in results))
        self.assertEqual([r["overlap_actions"] for r in results], [0, 108, 90, 108, 114])
        last = results[-1]
        self.assertTrue(last["end"]["completed"])
        self.assertEqual([r["start"] for r in last["authorized"]], [125, 257])
        self.assertEqual(last["grip_samples"], last["checked_actions"] - last["close_step"] + 1)
        self.assertEqual(len(last["wall_experience"]["attempts"]), 8)
        self.assertTrue(
            all(set(r) == {"episode", "arm", "fraction", "outcome"} for r in last["wall_experience"]["attempts"])
        )
        report = verification.read(trial.HERE / "opening-overlap-20261215.json")
        self.assertEqual(len(report["cases"]), 29)
        self.assertEqual(report["passed_all_screens"], [])

    def test_native_replay_rejects_changed_action(self):
        folder = ROOT / "pack-results/robodojo-official/console-logs/free-opening-native-20261215/05"
        if not (folder / "end.json").exists():
            self.skipTest("requires the official archive")
        expected = verification.read(trial.HERE / "native-opening-20261215.json")[-1]
        self.assertEqual(verification.audit(folder), expected)
        original = verification.rows

        def changed(path):
            records = original(path)
            if path.name == "actions.jsonl":
                records[130]["action"]["left_ee_joint_state"] = [0.07]
            return records

        with patch.object(verification, "rows", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "action not covered"):
                verification.audit(folder)

    def test_no_actuation_during_planning_and_no_stale_result(self):
        for invalidate in ("none", "revision", "cancel"):
            cancel, entered, resume = Event(), Event(), Event()
            console = SimpleNamespace(changed=RLock(), revision=1)

            def check(revision):
                if console.revision != revision:
                    raise RuntimeError("stale")

            def plan(context, frames, tools, check_cancelled, **kw):
                self.assertEqual(tools.tools, {})
                self.assertEqual(frames, (b"first",))
                entered.set()
                self.assertTrue(resume.wait(2))
                return "candidate", {}

            console.check = check
            future = trial.start_readonly_plan(
                console,
                1,
                cancel,
                SimpleNamespace(plan_stage=plan),
                {},
                (b"first",),
                model=trial.MODEL,
                effort="high",
                instructions="",
                schema={},
                on_start=lambda: None,
            )
            self.assertTrue(entered.wait(2))
            self.assertFalse(future.done())
            if invalidate == "cancel":
                cancel.set()
            if invalidate == "revision":
                console.revision += 1
            resume.set()
            if invalidate == "none":
                self.assertEqual(future.result(timeout=2), ("candidate", {}))
            else:
                with self.assertRaises(RuntimeError):
                    future.result(timeout=2)

    def test_visual_check_rejects_motion_occlusion_and_flat_frames(self):
        a = np.random.default_rng(5).integers(0, 185, (90, 80, 3), dtype=np.uint8)
        items = {"object": [[20, 15], [55, 15], [55, 75], [20, 75]]}
        trial.check_stationary(trial.stationary_items(a, a + 40, items))
        covered = a.copy()
        covered[45:, :] = 0
        for b in (covered, np.roll(a, 1, axis=0), np.roll(a, -3, axis=1), a * 0):
            with self.assertRaises(ValueError):
                trial.check_stationary(trial.stationary_items(a, b, items))
        with self.assertRaises(ValueError):
            trial.stationary_items(a * 0, a, items)

    def test_live_frames_and_occlusion_negative_control(self):
        logs = ROOT / "pack-results/robodojo-official/console-logs"
        first = logs / "free-opening-native-20261215/01/frames"
        other = logs / "native-clear-20261214/02/frames"
        if not (first / "0125-head.png").exists() or not (other / "0123-head.png").exists():
            self.skipTest("local images unavailable")

        def image(folder, step):
            return trial.cv2.imread(str(folder / f"{step:04d}-head.png"))[:, :, ::-1]

        items = trial.load_choice()["arguments"]["obstacles_px"]
        items.pop("hammer")
        before, after = image(first, 0), image(first, 125)
        trial.check_stationary(trial.stationary_items(before, after, items))
        with self.assertRaisesRegex(ValueError, "electric_toothbrush"):
            trial.check_stationary(trial.stationary_items(image(other, 0), image(other, 123), items))
        for axis in (0, 1):
            for shift in (-3, -2, -1, 1, 2, 3):
                moved = np.roll(after, shift, axis=axis)
                for name, poly in items.items():
                    with self.assertRaises(ValueError):
                        trial.check_stationary(trial.stationary_items(before, moved, {name: poly}))

    def test_rim_conflict_needs_three_mutually_consistent_segments(self):
        import robodojo_box_vision as vision

        image = np.zeros((480, 640, 3), np.uint8)
        expected = vision.Box(np.array([0.0, -0.105]), 0.0, np.array([0.185, 0.167]))
        coarse = np.array([[350.0, 130.0], [349.0, 195.0]])
        native = np.array([[350.0, 130.0], [355.0, 195.0]])
        ambiguous = np.array([[350.0, 130.0], [352.0, 195.0]])
        for enlarged, use_native in ((native + 0.2, True), (native + 3, False), (native[1:] + [-4, 0], False)):
            segments = {0.8: coarse, 1.0: native, 1.25: ambiguous, 1.5: native + 0.1, 2.0: enlarged}

            def lines(gray, corners, scale, proximity):
                return {1: segments[scale]} if len(segments[scale]) == 2 else {}

            with patch.object(vision, "supported_lines", side_effect=lines):
                selected = vision.match_edges(image, expected, 0.0, verify_motion=True)
                np.testing.assert_array_equal(selected[1], native if use_native else coarse)

    def test_interrupted_close_and_lift_frames_with_displacement_control(self):
        import robodojo_box_vision as vision

        logs = ROOT / "pack-results/robodojo-official/console-logs/free-opening-native-20261215"
        for num, step, phase in (("02", 233, "close"), ("03", 255, "lift")):
            folder = logs / num
            if not (folder / "box_preview.json").exists():
                self.skipTest("requires archived close/lift frames")

            def image(n):
                return trial.cv2.imread(str(folder / f"frames/{n:04d}-head.png"))[:, :, ::-1]

            args = trial.json.loads((folder / "candidates.jsonl").read_bytes().splitlines()[-1])["arguments"]
            source, _ = vision.calibrate_source(image(125), vision.Box.from_pixels(args["box_rim_px"], (480, 640)))
            plan = SimpleNamespace(source=source, tolerance=0.006)
            current = image(step)
            fit = trial.box.verify_image(plan, current, phase)
            self.assertLessEqual(max(fit["max_corner_mm"], fit["cross_check_max_corner_mm"]), 6.0)
            for delta in (-6, 6):
                with self.assertRaises(ValueError):
                    trial.box.verify_image(plan, np.roll(current, delta, axis=1), phase)

    def test_unauthorized_gripper_change_or_extra_action_rejected(self):
        c = trial.OpeningRecorder.__new__(trial.OpeningRecorder)
        c.step = c.actions_sent = 0
        h = c.hold = SimpleNamespace(
            check=Mock(),
            commands=[0.04],
            joints=np.zeros((1, 6)),
            arm=SimpleNamespace(name="left"),
            fixed=SimpleNamespace(name="right", joints=np.ones(6), command=1.0),
        )
        args = dict(
            joints={"left": [0.0] * 6, "right": [1.0] * 6}, grippers={"left": 0.04, "right": 1.0}, hold_plan=h
        )
        with patch.object(trial.ClearRecorder, "send_action") as send:
            c.send_action(1, **args)
            send.assert_called_once()
            send.reset_mock()
            with self.assertRaises(RuntimeError):
                c.send_action(1, **{**args, "grippers": {"left": 0.11, "right": 1.0}})
            c.step = c.actions_sent = 1
            with self.assertRaises(RuntimeError):
                c.send_action(1, **args)
            send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
