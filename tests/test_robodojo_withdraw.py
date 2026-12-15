"""No simulator, planner credentials, or X5 assets required."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/robodojo-x5"
with patch.object(sys, "path", [str(BENCH), *sys.path]):
    import native_withdraw as trial
    import withdraw_sweep as sweep
    from check_native_withdraw import movements
    from withdraw_proposal import box, pick, rotation, tcp


class Withdrawal(unittest.TestCase):
    def setUp(self):
        self.pose = pick.grip_pose(np.array([-0.23, -0.27]), np.array([0.0, 1.0]), 0.017, lift=0.12)
        state = {}
        for name, width in (("left", 0.01145), ("right", 0.04)):
            state[name + "_arm_joint_state"] = [0.0] * 6
            state[name + "_gripper_width_m"] = [width]
            state[name + "_ee_pose"] = self.pose.tolist()
            state[name + "_ee_joint_state"] = [0.08 if name == "left" else box.x5_opening(box.OPEN)]
        self.obs = {"state": state}
        self.p = SimpleNamespace(
            phases=["open"] + ["withdraw"] * 61 + ["spread"] * 12,
            joints=np.zeros((74, 6)),
            poses=np.tile(self.pose, (74, 1)),
            commands=[box.x5_opening(box.OPEN)] * 62 + [1.0] * 12,
            held=SimpleNamespace(grip_command=0.04),
            check=Mock(),
        )
        self.route = {"delay": 18, "points": [[-190, -270, 980, -40], [-135, -246, 995, -57]]}

    def make(self, delay=18, n=33):
        return sweep.schedule(
            self.obs,
            self.p,
            np.tile(self.pose, (n, 1)),
            np.tile(np.arange(1, n + 1)[:, None] / 1000, (1, 6)),
            delay,
        )

    def test_time_shift_only(self):
        a, b = self.make(), self.make(73)
        self.assertEqual((len(a), len(b)), (73, 106))
        self.assertTrue(np.array_equal(a.q[:74, 7:], b.q[:74, 7:]))
        self.assertTrue(np.array_equal(a.q[19:52, :6], b.q[74:, :6]))
        self.assertTrue(np.array_equal(a.q[-1], b.q[-1]))
        self.assertTrue(np.all(a.commands[:, 0] == 0.04))  # not .08 under load
        self.assertTrue(np.all(a.q[:19, :6] == 0))
        self.assertTrue(np.all(a.q[51:, :6] == 0.033))
        self.assertEqual(a.action(60)["grippers"]["right"], box.x5_opening(box.OPEN))
        self.assertEqual(a.action(61)["grippers"]["right"], 1.0)

    def test_nonoverlapping_remainder_is_not_cut(self):
        timeline = self.make(70, n=10)
        self.assertEqual(len(timeline), 80)
        self.assertTrue(np.all(timeline.q[73:, 7:] == timeline.q[73, 7:]))
        with self.assertRaises(ValueError):
            timeline.action(len(timeline))

    def test_tcp_and_cumulative_rotation(self):
        poses = sweep.left_path(self.pose, self.route)
        self.assertTrue(np.allclose(tcp(poses[-1]), [-0.135, -0.246, 0.995]))
        data = [self.pose, *poses]
        self.assertLessEqual(np.linalg.norm(np.diff([tcp(x) for x in data], axis=0), axis=1).max(), 0.0050001)
        angles = np.array(
            [(rotation(x) * rotation(self.pose).inv()).as_euler("zyx", degrees=True)[0] for x in data]
        )
        self.assertLessEqual(np.abs(np.diff(angles)).max(), 2.5001)
        self.assertAlmostEqual(angles[-1], -57.0)

    def test_reject_invalid_or_excessive_move(self):
        for proposal in (
            dict(self.route, delay=True),
            dict(self.route, delay=74),
            dict(self.route, points=[]),
            dict(self.route, points=[[0, -250, 955, np.nan]]),
            dict(self.route, points=[[0, -250, 800, 0]]),
            dict(self.route, points=[[-400, -370, 990, -110], [150, -275, 990, 110]]),
        ):
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                sweep.left_path(self.pose, proposal)

    def test_changes_to_original_tail_must_stop(self):
        self.p.commands[-1] = 0.4
        with self.assertRaisesRegex(ValueError, "right command"):
            self.make()
        self.p.commands[-1] = 1.0
        self.p.phases[-74] = "lower"
        with self.assertRaisesRegex(ValueError, "release order"):
            self.make()

    def test_loaded_or_unreleased_readings(self):
        self.obs["state"]["right_gripper_width_m"] = [0.0034]
        with self.assertRaisesRegex(ValueError, "released"):
            self.make()
        self.obs["state"]["right_gripper_width_m"] = [0.04]
        self.obs["state"]["left_gripper_width_m"] = [0.022]
        with self.assertRaisesRegex(ValueError, "loaded"):
            self.make()

    def test_changed_command_never_dispatched(self):
        t = self.make()
        c = SimpleNamespace(
            timeline=t, step=trial.START + 24, actions_sent=trial.START + 24, box_plan=self.p, hold=self.p.held
        )
        with patch.object(trial.ClearRecorder, "send_action") as send:
            for key, arm in (("joints", "left"), ("joints", "right"), ("grippers", "left"), ("grippers", "right")):
                cmd = t.action(24)
                cmd[key][arm] = [0.1] * 6 if key == "joints" else 0.1
                with self.assertRaisesRegex(ValueError, "unapproved"):
                    trial.WithdrawRecorder.send_action(c, 1, box_plan=self.p, **cmd)
            c.actions_sent += 1
            with self.assertRaisesRegex(ValueError, "stale"):
                trial.WithdrawRecorder.send_action(c, 1, box_plan=self.p, **t.action(24))
            send.assert_not_called()

    def test_tracking_failure_before_next_step(self):
        t = self.make()
        trial.track(self.obs, t, 0)
        with self.assertRaisesRegex(ValueError, "spread"):
            trial.track(self.obs, t, 72)
        self.obs["state"]["right_gripper_width_m"] = [0.002]
        with self.assertRaisesRegex(ValueError, "closing"):
            trial.track(self.obs, t, 3)
        self.obs["state"]["left_ee_pose"][0] += 0.015
        with self.assertRaisesRegex(ValueError, "left"):
            trial.track(self.obs, t, 3)

    def test_collision_only_between_two_moving_samples(self):
        # Distinct endpoints, separated by 200 mm. Paths cross halfway.
        def frames(arm, qs, widths):
            x = (qs[:, 0] - 0.01) * 10.0
            xyz = np.c_[x, np.zeros(len(x)), np.ones(len(x))]
            return np.tile(self.pose, (len(x), 1)), xyz[:, None, :]

        model = SimpleNamespace(frames=frames, radii=np.array([0.012]))
        self.p.source = Mock()
        target = box.Box(np.array([0.0, -0.1]), 0.0, np.array([0.19, 0.17]))
        q = np.zeros((2, 14))
        q[0, 7] = q[1, 0] = 0.02
        with (
            patch.object(sweep, "arm_environment"),
            patch.object(sweep.geom, "carried"),
            patch.object(sweep.geom, "obstacles", return_value=[]),
        ):
            with self.assertRaisesRegex(ValueError, "双臂"):
                sweep.check_sweep(model, self.p, dict(wall_grasp_px=[], obstacles_px={}), target, q)

    def test_path_with_incomplete_or_discontinuous_joints(self):
        with self.assertRaisesRegex(ValueError, "bad left IK"):
            sweep.schedule(self.obs, self.p, [self.pose], [[0.0, 0.0]], 18)
        t = self.make()
        t.q[25, 7] = 0.45
        with self.assertRaisesRegex(ValueError, "joint jump"):
            sweep.check_sweep(None, self.p, {}, None, t.q)

    def test_rays_also_include_held_payload(self):
        target = box.Box(np.array([0.0, -0.1]), 0.0, np.array([0.19, 0.17]))
        xy = np.array([[-0.35, -0.55], [0.35, -0.55], [0.35, 0.15], [-0.35, 0.15]])
        obj = sweep.geom.Obstacle("held", xy, 0.952, 1.05)
        self.assertEqual(sweep.geom.visible_rim_samples(target, [], np.array([])), [32] * 4)
        with self.assertRaisesRegex(ValueError, "遮挡"):
            sweep.rim_clear(target, [], np.array([]), obj)
        obj.xy = obj.xy + [1.0, 0.0]
        self.assertEqual(sweep.rim_clear(target, [], np.array([]), obj), [32] * 4)

    def test_still_gripper_does_not_count_as_simultaneous(self):
        states = [
            dict(state=dict(left_ee_pose=[0, 0, 0], right_ee_pose=[0, 0, 0])),
            dict(state=dict(left_ee_pose=[0.005, 0, 0], right_ee_pose=[0, 0, 0])),
            dict(state=dict(left_ee_pose=[0.010, 0, 0], right_ee_pose=[0.004, 0, 0])),
        ]
        for obs in states:
            for pose in obs["state"].values():
                pose.extend([1.0, 0.0, 0.0, 0.0])
        m = movements(states)
        self.assertEqual(m["both_gt_1mm"], 1)
        self.assertEqual(m["both_gt_3mm"], 1)
        self.assertEqual(m["first"], trial.START + 2)

    def test_published_control_boundaries(self):
        data = json.loads((BENCH / "native-withdraw-20261215.json").read_bytes())
        self.assertEqual(data["planner"]["selected_index"], 2)
        self.assertEqual([row["ok"] for row in data["offline"]], [False, False, True, True, True])
        self.assertEqual(data["comparison"]["steps_saved"], 33)
        self.assertEqual(data["comparison"]["remaining"], 921)
        self.assertEqual(data["paired"]["motion"]["both_gt_0_5mm"], 34)
        self.assertEqual(data["paired"]["motion"]["both_gt_3mm"], 33)
        self.assertEqual(data["serial"]["motion"]["both_gt_0_5mm"], 0)
        for key, n in (("paired", 379), ("serial", 412)):
            row = data[key]
            self.assertEqual(row["checked_actions"], n)
            self.assertEqual(row["grip"]["after_release"], n - 306)
            self.assertEqual(row["rim"]["edge_count"], 4)
            self.assertFalse(row["official"]["success"])
            self.assertEqual(row["official"]["score"], 0)
        self.assertEqual(data["stopped_before_release"][0]["step"], 235)


if __name__ == "__main__":
    unittest.main()
