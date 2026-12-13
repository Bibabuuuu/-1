"""The observer sees the same RGB as the policy, with no control authority."""
import base64
import json
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from robodojo_console import Console
from robodojo_slip import GripMonitor, RollingGrip, sustained


def texture(offset=0):
    rgb = np.full((480, 640, 3), 195, np.uint8)
    for y in (80, 141, 175, 232, 286, 365, 382):
        cv2.line(rgb, (240, y + offset), (392, y + offset + 13), (33, 40, 12), 4)
    rgb.flags.writeable = False
    return rgb


def frame(step, z=.89, rgb=None):
    image = texture() if rgb is None else rgb
    state = {key: value for arm in ("left", "right")
             for key, value in ((arm + "_ee_pose", [.1, .2, z, 1, 0, 0, 0]),
                                (arm + "_gripper_width_m", [.048]))}
    return {"rgb": dict.fromkeys(("cam_head", "cam_left_wrist", "cam_right_wrist"), image),
            "state": state, "instruction": "pack", "detailed_instruction": "pack",
            "operator_session": {"step": step, "layout": 0, "limit": 1300}}


def wait_for_sample(test, monitor, arm, step):
    with monitor.lock:
        test.assertTrue(monitor.lock.wait_for(
            lambda: monitor.grips[arm].rows[step].reading is not None, timeout=5))


class MotionTest(unittest.TestCase):
    def test_stable_motion_and_no_texture_are_different(self):
        observer = RollingGrip()
        before = texture()
        self.assertEqual(observer.measure(0, before, 0)[0]["status"], "anchor")
        same, _ = observer.measure(1, before, 0)
        self.assertEqual(same["status"], "quiet")
        self.assertAlmostEqual(same["windows"]["1"]["edge"], 0)
        moved, _ = observer.measure(2, texture(12), 0)
        self.assertEqual(moved["status"], "change")
        self.assertIsNone(moved["windows"]["1"]["jaw"])
        self.assertEqual(moved["last_alert"], 2)
        blank, _ = observer.measure(3, np.zeros_like(before), 0)
        self.assertEqual(blank["status"], "unknown")
        self.assertIsNone(blank["windows"]["1"]["edge"])
        self.assertTrue(np.array_equal(before, texture()))

    def test_gap_does_not_bridge_disconnected_frames_or_latch_an_old_motion(self):
        observer = RollingGrip()
        raw = texture()
        for step in range(11):
            reading, _ = observer.measure(step, texture(12) if step == 0 else raw, 0)
        self.assertEqual(reading["windows"]["10"]["status"], "change")
        self.assertEqual(reading["status"], "quiet")
        broken, _ = observer.measure(15, raw, 0)
        self.assertEqual((broken["status"], broken["windows"]), ("unknown", {}))
        resumed, _ = observer.measure(16, raw, 0)
        self.assertEqual(set(resumed["windows"]), {"1"})
        self.assertEqual(resumed["status"], "quiet")

    def test_direction_requires_support_in_all_three_disjoint_windows(self):
        self.assertTrue(sustained([[1, 2], [0, 2], [1, 2]]))
        for missing in (None, [0, 0], [0, -2], [-2, 0]):
            self.assertFalse(sustained([[0, 4], missing, [0, 2]]))
        self.assertFalse(sustained([[1, 0]] * 3))


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.monitor = GripMonitor()
        self.raw = texture()
        photo = cv2.imencode(".jpg", self.raw)[1].tobytes()
        self.frames = (photo,) * 3

    def test_evidence_is_strictly_per_action_and_photos_are_pinned(self):
        monitor = self.monitor
        monitor.start("right", 48, frame(48), self.frames)
        monitor.observe(49, frame(49, .895), self.frames)
        monitor.record("right", 49, "probe", dict(probe_drift_px=np.float32(3.47),
                       follows_wrist=False, ignored=True, rotation_deg=np.float32(np.nan)))
        monitor.event("right", 49, "lift_probe_rejected", "未通过")
        monitor.observe(49, frame(49, .950), self.frames)
        monitor.observe(50, frame(50), self.frames)
        wait_for_sample(self, monitor, "right", 50)
        state = monitor.history()
        self.assertEqual(monitor.history(state["version"]), {"version": state["version"]})
        json.dumps(state, allow_nan=False)
        grip, = state["arms"]
        first, second, third = grip["rows"]
        self.assertEqual(first["step"], 48)
        self.assertEqual(second["old_label"], "竖直复核未过")
        self.assertNotIn("ignored", second["old"])
        self.assertAlmostEqual(second["old"]["probe_drift_px"], 3.47, places=4)
        self.assertAlmostEqual(second["rise"], 5)
        self.assertAlmostEqual(second["width"], 48)
        self.assertEqual(third["old"], {})
        self.assertEqual(third["old_label"], "本步未复核")
        token = grip["token"]
        self.assertIsNone(monitor.picture(token, 49, 5))
        pic = monitor.picture(token, 49, 1)
        self.assertEqual((pic["step"], pic["start"]), (49, 48))
        encoded = np.frombuffer(base64.b64decode(pic["overlay"]), np.uint8)
        self.assertEqual(cv2.imdecode(encoded, cv2.IMREAD_COLOR).shape, self.raw.shape)
        self.assertTrue(monitor.picture(token, 48, thumb=True).startswith(b"\xff\xd8"))
        monitor.end("right")
        monitor.observe(51, frame(51), self.frames)
        self.assertFalse(monitor.brief()["active"])
        self.assertEqual(monitor.brief()["step"], 50)
        monitor.clear()
        self.assertIsNone(monitor.picture(token, 49, 1))
        self.assertIsNone(monitor.brief())

    def test_scene_rollover_discards_inflight_work_even_when_step_numbers_repeat(self):
        monitor = self.monitor
        entered, finish = threading.Event(), threading.Event()
        original = RollingGrip.measure

        def delayed(obj, step, image, closed):
            entered.set()
            if not finish.wait(timeout=5):
                raise RuntimeError("test synchronization timeout")
            return original(obj, step, image, closed)

        # Some Windows clocks return exactly the same nanosecond reading twice.
        with patch.object(RollingGrip, "measure", delayed), patch("robodojo_slip.time.time_ns", return_value=1):
            monitor.start("right", 3, frame(3), self.frames)
            self.assertTrue(entered.wait(timeout=5))
            old = monitor.history()["arms"][0]["token"]
            try:
                monitor.clear()
                monitor.start("right", 3, frame(3), self.frames)
                monitor.start("left", 3, frame(3), self.frames)
                monitor.end("left")
                monitor.observe(4, frame(4), self.frames)
            finally:
                finish.set()
            wait_for_sample(self, monitor, "right", 4)
        right, left = monitor.history()["arms"]
        self.assertNotEqual(right["token"], old)
        self.assertEqual(len(right["rows"]), 2)
        self.assertFalse(left["active"])
        self.assertEqual(len(left["rows"]), 1)
        self.assertIsNone(monitor.picture(old, 3))

    def test_overload_marks_missing_readings_instead_of_splicing_windows(self):
        monitor = self.monitor
        with monitor.lock:
            monitor.start("right", 0, frame(0), self.frames)
            for step in range(1, 19):
                monitor.observe(step, frame(step, rgb=self.raw), self.frames)
            self.assertEqual(len(monitor.jobs), 16)
            self.assertEqual(monitor.grips["right"].dropped, 3)
        wait_for_sample(self, monitor, "right", 18)
        grip = monitor.history()["arms"][0]
        self.assertEqual([row["status"] for row in grip["rows"][:4]], ["unknown"] * 4)
        self.assertIsNone(monitor.picture(grip["token"], 1))
        self.assertEqual(grip["rows"][4]["windows"]["1"]["start"], 3)

    def test_holding_for_a_new_plan_is_distinct_from_an_unconfirmed_grip(self):
        monitor = self.monitor
        monitor.start("right", 48, frame(48), self.frames)
        monitor.event("right", 48, "held_observation_required", "保持闭爪", verified=False)
        wait_for_sample(self, monitor, "right", 48)
        self.assertEqual(monitor.brief()["old"], "闭爪待复核")
        monitor.observe(49, frame(49), self.frames)
        monitor.event("right", 49, "grip_probe_verified", "随腕")
        monitor.event("right", 49, "held_observation_required", "保持闭爪", verified=True)
        wait_for_sample(self, monitor, "right", 49)
        self.assertEqual(monitor.brief()["old"], "已核实夹持")
        self.assertEqual(monitor.history()["arms"][0]["rows"][0]["old_label"], "闭爪待复核")

    def test_corrupt_frame_is_unavailable_and_does_not_poison_next_grip(self):
        monitor = self.monitor
        with self.assertLogs("robodojo_slip", level="ERROR"):
            monitor.start("right", 5, frame(5, rgb=self.raw[:20]), self.frames)
            wait_for_sample(self, monitor, "right", 5)
        brief = monitor.brief()
        self.assertFalse(brief["image"])
        self.assertEqual(brief["status"], "unknown")
        self.assertIsNone(monitor.picture(brief["token"], 5))
        monitor.start("right", 20, frame(20), self.frames)
        wait_for_sample(self, monitor, "right", 20)
        self.assertEqual(monitor.brief()["status"], "anchor")
        self.assertNotEqual(monitor.brief()["token"], brief["token"])

    def test_console_observer_cannot_advance_actions_or_publish_to_planner(self):
        fast = Mock()
        fast.update_obs.side_effect = lambda data: setattr(fast, "data", data)
        fast.observe.side_effect = lambda: fast.data
        console = Console(fast, lambda img, **_: self.frames[0], None, seed=2)
        console.begin_round()
        console.update_obs(frame(0))
        console.active = True
        rev = console.revision
        before = console.read(rev)
        console.grip_diagnostic(rev + 1, "right", "anchor", fast.data)
        self.assertEqual(console.grip_monitor.history()["arms"], [])
        console.grip_diagnostic(rev, "right", "anchor", fast.data)
        wait_for_sample(self, console.grip_monitor, "right", 0)
        self.assertEqual(console.read(rev), before)
        console.update_obs(frame(1))
        wait_for_sample(self, console.grip_monitor, "right", 1)
        console.shoe_event(rev, "held_observation_required", "等待路线", item="shoe", arm="right",
                           grip_verified=True)
        state = console.snapshot()
        self.assertEqual(state["grip_shadow"]["status"], "quiet")
        self.assertEqual(state["grip_shadow"]["old"], "已核实夹持")
        self.assertNotIn("grip_shadow", console.read(rev)[0])
        self.assertEqual(console.step, 1)
        self.assertIsNone(console.pending)
        fast.action.assert_not_called()
        console.begin_round()
        self.assertIsNone(console.snapshot()["grip_shadow"])


if __name__ == "__main__":
    unittest.main()
