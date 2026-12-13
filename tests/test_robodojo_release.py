"""The release comparison is display-only and sees a single exact window of public readbacks."""
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robodojo_release import compare_motion, evaluate_probe
from robodojo_slip import GripMonitor
from robodojo_wrist_tracking import WristCamera


class StaticSurface(unittest.TestCase):
    def setUp(self):
        self.poses = np.tile([.031, -.079, .981, .237, -.481, .138, .832], (5, 1))
        self.poses[:, 2] += np.arange(5) * .00475
        self.points = np.mgrid[245:405:30, 60:450:32].reshape(2, -1).T.astype(np.float32)
        cameras = [WristCamera(p, (480, 640)) for p in self.poses]
        surface = cameras[0].on_plane(self.points, .815)
        self.fixed = np.array([camera.project(surface) for camera in cameras])

    def result(self, tracks):
        return compare_motion(tracks, self.poses, np.full(5, 53.), .768, .077)

    def test_observed_motion_has_three_distinct_outcomes(self):
        self.assertEqual(self.result(self.fixed)["verdict"], "separated")
        self.assertEqual(self.result(np.tile(self.points, (5, 1, 1)))["verdict"], "attached")
        lost = self.fixed.copy()
        lost[1:, self.points[:, 1] < 240] = np.nan
        result = self.result(lost)
        self.assertEqual(result["verdict"], "hold")
        self.assertEqual(result["possible"], self.result(self.fixed)["possible"])

    def test_missing_terminal_evidence_cannot_be_replaced_by_earlier_votes(self):
        self.fixed[-1] = self.fixed[-2]
        self.assertEqual(self.result(self.fixed)["verdict"], "hold")
        self.fixed[-1] = np.nan
        self.assertEqual(self.result(self.fixed)["verdict"], "hold")

    def test_unavailable_width_or_missing_step_is_unknown(self):
        frames = [(i, 53., self.poses[i], None) for i in range(1, 5)]
        self.assertEqual(evaluate_probe((0, None), frames, None, self.poses[0], .768, .077)["verdict"], "hold")
        self.assertEqual(evaluate_probe((0, 53.), frames[1:], None, self.poses[0], .768, .077)["verdict"], "hold")


class Observer(unittest.TestCase):
    def setUp(self):
        self.monitor = GripMonitor()
        self.rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        self.obs = {"state": {"right_ee_pose": [.1, 0, 1, 1, 0, 0, 0], "right_gripper_width_m": [.05]},
                    "rgb": {"cam_right_wrist": self.rgb}}
        self.photos = [b"jpeg"] * 3
        self.monitor.start("right", 10, self.obs, self.photos)
        self.monitor.event("right", 10, "release_settled", "稳定")
        self.data = dict(reference=SimpleNamespace(image=self.rgb[:, :, 0], points=np.empty((0, 2))),
                         pose=np.array(self.obs["state"]["right_ee_pose"]), floor=.768, height=.077, legacy=False)

    def capture(self):
        for i in range(11, 15):
            self.monitor.observe(i, self.obs, self.photos)
        self.monitor.record("right", 14, "release", self.data)

    def test_stop_does_not_drop_release_and_new_grip_does_not_inherit_it(self):
        with patch("robodojo_slip.evaluate_probe", return_value={"verdict": "separated"}) as probe:
            self.capture()
            self.monitor.end("right")
            with self.monitor.lock:
                self.assertTrue(self.monitor.lock.wait_for(
                    lambda: self.monitor.grips["right"].release["verdict"] != "pending", timeout=5))
            report = self.monitor.history()["arms"][0]["release"]
            self.assertEqual(report, {"start": 10, "step": 14, "verdict": "separated", "legacy": False})
            self.assertEqual([r[0] for r in probe.call_args.args[1]], [11, 12, 13, 14])
            self.assertNotIn("reference", json.dumps(report))
            self.monitor.start("right", 16, self.obs, self.photos)
            self.assertIsNone(self.monitor.history()["arms"][0]["release"])

    def test_reset_discards_inflight_result_and_has_no_action_dependency(self):
        entered, resume, returned = threading.Event(), threading.Event(), threading.Event()

        def wait(*args):
            entered.set()
            resume.wait(3)
            returned.set()
            return {"verdict": "separated"}

        with patch("robodojo_slip.evaluate_probe", side_effect=wait):
            self.capture()
            self.assertTrue(entered.wait(3))
            self.monitor.clear()
            self.monitor.start("right", 16, self.obs, self.photos)
            resume.set()
            self.assertTrue(returned.wait(3))
            with self.monitor.lock:
                self.assertTrue(self.monitor.lock.wait_for(
                    lambda: self.monitor.grips["right"].rows[16].reading is not None, timeout=4))
            self.assertIsNone(self.monitor.brief()["release"])

    def test_interrupted_probe_and_other_arm(self):
        self.monitor.event("left", 10, "narrow_release_paused", "暂停")
        self.assertIsNone(self.monitor.history()["arms"][0]["release"])
        self.monitor.event("right", 10, "narrow_release_paused", "暂停")
        report = self.monitor.history()["arms"][0]["release"]
        self.assertEqual(report["verdict"], "hold")
        self.assertIsNone(report["legacy"])
