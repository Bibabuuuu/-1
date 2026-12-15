import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robodojo_console import Console, Superseded, pack_grippers, shoe_pack_task
from robodojo_shoe import Placement, PreviewBlocked, ShoeTransfer
from robodojo_shoe_vision import RIM_Z, TABLE_Z, coordinate_frame, project


class FastLayer:
    def update_obs(self, obs):
        self.obs = obs

    def observe(self):
        return self.obs

    def action(self, *, arm_targets, gripper_targets):
        return arm_targets


class ActionHandoffTest(unittest.TestCase):
    def setUp(self):
        self.console = Console(FastLayer(), lambda frame, **_: frame, None, seed=0)
        self.console.begin_round()
        self.publish(0)
        self.console.active = True

    def publish(self, step):
        self.console.update_obs({"operator_session": {"step": step, "limit": 1300, "layout": 0},
                                 "rgb": {"head": b"h", "left": b"l", "right": b"r"},
                                 "state": {"observation_step": step}})

    def queue(self):
        results = []

        def request():
            try:
                results.append(self.console.send_action(0, poses={"left": [0, 0, 1]}))
            except Superseded:
                results.append("stopped")

        worker = threading.Thread(target=request, daemon=True)
        worker.start()
        with self.console.changed:
            self.assertTrue(self.console.changed.wait_for(lambda: self.console.pending is not None, timeout=2))
        return worker, results

    def test_pack_readback_uses_two_real_widths_not_commands_or_display_rounding(self):
        state = {"left_gripper_width_m": [.067207], "right_gripper_width_m": [.065047],
                 "left_ee_joint_state": [0.], "right_ee_joint_state": [1.]}
        result = pack_grippers(state, {})
        self.assertEqual(result["minimum_mm"], 67.207)
        self.assertTrue(result["arms"]["left"]["open"])
        self.assertAlmostEqual(result["arms"]["right"]["short_mm"], 2.16)
        self.assertFalse(result["ready"])
        for missing in ([.067206999], [None], [True], [float("nan")], [.123], [], None):
            state["right_gripper_width_m"] = missing
            check = pack_grippers(state, {})
            json.dumps(check, allow_nan=False)
            self.assertFalse(check["ready"])
        state["right_gripper_width_m"] = [.088786]
        self.assertTrue(pack_grippers(state, {})["ready"])
        self.assertFalse(pack_grippers(state, {"left": object()})["ready"])

    def test_pack_done_checks_latest_observation_only_in_release_revision(self):
        c = self.console
        c.api = Mock()
        obs = c.fast.obs
        obs.update(instruction="pack", detailed_instruction="score")
        obs["state"].update(left_gripper_width_m=[.0888], right_gripper_width_m=[.065047])
        c.api.run_tools.return_value = {"decision": "done", "reason": "已完成"}
        c.send_action = Mock(side_effect=AssertionError("no automatic gripper action"))
        c.shoe_event(0, "released_in_box", "已松爪", item="shoe", arm="left")
        self.assertFalse(c.read(0)[0]["pack_grippers"]["ready"])
        c.run_task(0, c.model, "放鞋进箱")
        self.assertEqual(c.events[-1]["decision"], "hold")
        self.assertIn("右臂", c.events[-1]["message"])
        self.assertNotIn("已完成", c.events[-1]["message"])
        c.active = True
        obs["state"]["right_gripper_width_m"] = [.0746]
        c.run_task(0, c.model, "放鞋进箱")
        self.assertEqual(c.events[-1]["decision"], "done")
        c.active = True
        c.revision += 1
        obs["state"]["right_gripper_width_m"] = [.060]
        c.run_task(1, c.model, "单独合拢右爪")
        self.assertEqual(c.events[-1]["decision"], "done")
        c.send_action.assert_not_called()

    def test_gripper_display_separates_holding_from_packing_acceptance(self):
        c = self.console
        obs = c.fast.obs
        obs["state"].update(left_gripper_width_m=[.0888], right_gripper_width_m=[.065047])
        c.update_obs(obs)
        self.assertFalse(c.snapshot()["benchmark"]["after_box_release"])
        c.shoe_event(0, "released_in_box", "已松爪", item="shoe", arm="left")
        result = c.snapshot()["benchmark"]
        self.assertTrue(result["after_box_release"])
        self.assertFalse(result["grippers"]["ready"])
        self.assertEqual(result["grippers"]["arms"]["right"]["short_mm"], 2.16)
        c.held_objects["left"] = object()
        self.assertFalse(c.snapshot()["benchmark"]["after_box_release"])
        c.begin_round()
        self.assertNotIn("grippers", c.snapshot()["benchmark"])

    def test_stop_discards_an_unsent_action(self):
        worker, results = self.queue()
        self.console.stop()
        self.assertEqual(self.console.next_action()["actions"], [])
        worker.join(2)
        self.assertEqual(results, ["stopped"])

    def test_dispatched_action_is_sent_once_and_waits_for_readback(self):
        worker, results = self.queue()
        self.assertEqual(self.console.next_action()["actions"], [{"left": [0, 0, 1]}])
        self.assertEqual(self.console.next_action()["actions"], [])
        self.assertEqual(results, [])
        self.publish(1)
        worker.join(2)
        self.assertEqual(results[0]["state"]["observation_step"], 1)

    def test_preview_uses_its_own_readback_and_does_not_advance_steps(self):
        results = []
        worker = threading.Thread(target=lambda: results.append(
            self.console.preview(0, "left", [[0., 0., 1., 1., 0., 0., 0.]])), daemon=True)
        worker.start()
        with self.console.changed:
            self.assertTrue(self.console.changed.wait_for(lambda: self.console.pending is not None, timeout=2))
        packet = self.console.next_action()
        self.assertEqual(packet["actions"], [])
        self.assertEqual(packet["preview"]["arm"], "left")
        self.publish(0)
        self.assertIsNotNone(self.console.pending)
        self.assertEqual(self.console.next_action()["actions"], [])
        self.console.preview_result({"ok": True, "joints": [[0] * 6]})
        worker.join(2)
        self.assertEqual(results, [{"ok": True, "joints": [[0] * 6]}])
        self.assertEqual(self.console.step, 0)

    def test_common_tools_allow_observing_with_the_unoccupied_arm(self):
        self.console.read = Mock(return_value=({}, (), None))
        self.console.move = Mock(return_value={"ok": True})
        self.console.held_objects["left"] = SimpleNamespace(item="shoe", stage="recovery_blocked")
        tools = self.console.tools(0)
        self.assertTrue({"preview_manipulation", "grasp_and_test_lift", "transfer_held_object",
                         "place_and_verify", "move_end_effector", "set_gripper"}.issubset(tools.tools))
        self.assertNotIn("pack_shoe_guarded", tools.tools)
        for arm, expected in (("left", False), ("right", True)):
            result = tools.invoke("move_end_effector", {"arm": arm, "delta_m": [0., 0., 0.015]})
            self.assertEqual(result.state["ok"], expected)
        self.console.move.assert_called_once_with(0, arm="right", delta_m=[0., 0., 0.015])

    def test_benchmark_left_projects_to_the_right_of_the_head_image(self):
        frame = coordinate_frame()
        reference = np.array([0., 0., TABLE_Z])
        target = reference + 0.1 * np.r_[frame["benchmark_left_xy"], 0.]
        origin_px, target_px = project(np.array([reference, target]), (480, 640))
        self.assertEqual(frame["benchmark_left_in_head_image"], "right")
        self.assertGreater(target_px[0], origin_px[0])
        self.assertAlmostEqual(target_px[1], origin_px[1])

    def test_execution_rejects_wrong_stage_or_stale_preview(self):
        transfer = Mock(revision=0, preview_step=0, stage="previewed")
        self.console.manipulation_plans["left"] = ("test-plan", transfer)
        with self.assertRaisesRegex(ValueError, "动作段"):
            self.console.execute_stage(0, "test-plan", "transported")
        self.publish(1)
        with self.assertRaisesRegex(ValueError, "重新预演"):
            self.console.execute_stage(0, "test-plan", "previewed")
        transfer.execute_grasp.assert_not_called()

    def test_grasp_tool_returns_completed_checks_even_when_transfer_stops(self):
        transfer = Mock(revision=0, preview_step=0, stage="previewed", arm="right", item="shoe",
                        prepared=(None, None, None, None, None, [None] * 3))
        self.console.manipulation_plans["right"] = ("test-plan", transfer)
        self.console.read = Mock(return_value=({}, (b"h", b"l", b"r"), None))
        self.console.shoe_event(0, "before_grasp_preview_passed", "Earlier preview", arm="right", item="shoe")

        def execute_grasp(continue_transfer):
            self.assertTrue(continue_transfer)
            for step, code, details in (
                (58, "transfer_settle_started", {"translation_px": 10.64}),
                (63, "transfer_settle_verified", {"gripper_width_mm": 51.11, "samples": []}),
                (63, "transfer_probe_started", {"steps": 2}),
                (65, "transfer_probe_verified", {}),
                (103, "held_observation_required", {"translation_px": 10.01, "downward_evidence": False}),
            ):
                self.publish(step)
                self.console.shoe_event(0, code, code, arm="right", item="shoe", **details)
            self.console.shoe_event(0, "other_arm", "Unrelated motion", arm="left", item="shoe")
            transfer.stage = "lifted"
            return {"ok": False, "observation_required": True, "grip_verified": True}

        transfer.execute_grasp.side_effect = execute_grasp
        reply = self.console.tools(0).invoke("grasp_and_test_lift",
                                            {"plan_id": "test-plan", "continue_transfer": True})
        self.assertTrue(reply.state["observation_required"])
        self.assertTrue(reply.state["grip_verified"])
        self.assertNotIn("right", self.console.manipulation_plans)
        events = reply.state["execution_events"]
        self.assertEqual([(event["code"], event["step"]) for event in events], [
            ("transfer_settle_started", 58), ("transfer_settle_verified", 63),
            ("transfer_probe_started", 63), ("transfer_probe_verified", 65),
            ("held_observation_required", 103),
        ])
        self.assertEqual(events[0]["translation_px"], 10.64)
        self.assertEqual(events[1]["gripper_width_mm"], 51.11)
        self.assertNotIn("samples", events[1])
        self.assertEqual(events[2]["steps"], 2)
        self.assertEqual(reply.jpeg_frames, (b"h", b"l", b"r"))

    def test_visible_drop_needs_empty_measured_gap_before_clearing_the_arm(self):
        transfer = ShoeTransfer.__new__(ShoeTransfer)
        transfer.console, transfer.arm, transfer.item = self.console, "right", "shoe"
        transfer.staged, transfer.stage = True, "observation_required"
        transfer.observe = Mock()
        self.console.held_objects["right"] = transfer
        self.console.read = Mock(return_value=({}, (b"h", b"l", b"r"), None))
        tools = self.console.tools(0)

        for width_m, empty in ((0.05079, False), (0.00081, True)):
            with self.subTest(width_m=width_m):
                transfer.observe.return_value = {"state": {"right_gripper_width_m": [width_m]}}
                reply = tools.invoke("recheck_held_shoe", {"arm": "right", "empty_visible": True})
                self.assertEqual(reply.state["ok"], empty)
                self.assertEqual("right" not in self.console.held_objects, empty)
                self.assertEqual(self.console.step, 0)
                self.assertIsNone(self.console.pending)
        self.assertTrue(reply.state["dropped"])


class ShoeHandoffTest(unittest.TestCase):
    def test_near_wall_policy_only_accepts_the_inside_long_edge_band(self):
        transfer = self.transfer()
        transfer.view.rim = np.float32([[0., 0.], [.20, 0.], [.20, .16], [0., .16]])
        inside = np.array([[.10, .002, RIM_Z - .01]])
        outside = np.array([[.10, -.008, RIM_Z - .01]])
        flap = np.array([[.001, .08, RIM_Z + .01]])
        self.assertTrue(transfer.out_of_rim(inside, .009))
        self.assertFalse(transfer.out_of_rim(inside, .009, near_long_wall=True))
        self.assertTrue(transfer.out_of_rim(outside, .009, near_long_wall=True))
        self.assertTrue(transfer.out_of_rim(flap, .009, near_long_wall=True))

    def test_release_only_opens_fully_after_shoe_stops_following_wrist(self):
        for stays in (False, True):
            with self.subTest(stays=stays):
                transfer = self.transfer()
                transfer.track = Mock(key="cam_left_wrist")
                transfer.track.wrist.short_move_evidence.return_value = {"stays_at_support": stays}
                transfer.check_box = Mock(return_value=None)
                transfer.measured_width_mm = Mock(return_value=56.)
                transfer.set_holding = Mock()
                transfer.holding = Mock(return_value=True)
                obs = {"rgb": {"cam_left_wrist": None}, "state": {"left_arm_joint_state": [0.] * 6}}
                transfer.send.return_value = transfer.observe.return_value = obs
                path, joints = [transfer.measured()] * 6, [[0.] * 6] * 6
                result = transfer.withdraw_with_small_opening(obs, .056, path, joints, "rim")
                openings = [call.args[1] for call in transfer.send.call_args_list]
                self.assertLess(openings[0], 1.)
                if stays:
                    self.assertEqual(openings[1:], [1., 1.])
                    transfer.set_holding.assert_called_once_with(False)
                    self.assertIsNone(result)
                else:
                    self.assertEqual(len(openings), 1)
                    transfer.set_holding.assert_not_called()
                    self.assertTrue(result["observation_required"])

    def test_box_side_fallback_delays_lift_until_clear_of_flap(self):
        transfer = self.transfer()
        pick = np.array([.40, .02, .940, 1., 0., 0., 0.])
        checkpoint = pick + [0., 0., .055, 0., 0., 0., 0.]
        high = pick + [0., 0., .20, 0., 0., 0., 0.]
        transfer.source_z = TABLE_Z
        transfer.view = SimpleNamespace(
            center=pick[:2], rim=np.float32([[0., 0.], [.20, 0.], [.20, .16], [0., .16]]))

        def land(crossing, yaw, *, pitch, pitch_about_jaw=False):
            if yaw == 0:
                upper = crossing.copy()
                upper[:2] = [.10, .08]
                yield upper, upper - [0., 0., .01, 0., 0., 0., 0.]

        def preview(groups):
            if groups[2][0][0][2] > checkpoint[2]:
                raise PreviewBlocked("source too high", waypoint_index=0)
            return []

        transfer.landing_candidates = land
        transfer.preview = preview
        *_, groups, _joints = transfer.route_to_placement(
            pick, high, checkpoint, [([], False, True), ([], True, False)])
        carry = np.asarray(groups[2][0])
        low = carry[np.isclose(carry[:, 2], checkpoint[2])]
        np.testing.assert_allclose(low[-1, :2], [.10, -.110])
        self.assertAlmostEqual(low[0, 0], pick[0])
        self.assertLess(carry[-1, 2], high[2])
        self.assertEqual(transfer.note.call_args.args[0], "late_lift_previewed")

    def test_confirmed_lift_starts_transport_without_a_second_model_turn(self):
        transfer = self.transfer()
        transfer.confirm_lift.return_value = True, {"lift_mm": 55}
        transfer.refine_landing.side_effect = lambda path, joints, *_: (path, joints)
        with patch("robodojo_shoe.ShoeGripObservation") as track:
            track.return_value.ready.return_value = {"camera": "cam_left_wrist", "head_features": 0, "wrist_features": 9}
            track.return_value.has_followed = True
            self.assertTrue(transfer.run()["ok"])
        codes = [call.args[0] for call in transfer.note.call_args_list]
        self.assertEqual(codes[:4], ["before_grasp_preview_passed", "grasp_tracking_ready", "lift_verified", "transfer_started"])
        self.assertEqual(transfer.begin_landing_plan.call_count, 1)

    def test_slip_during_lift_attempts_table_recovery_before_transfer(self):
        transfer = self.transfer()
        slip = {"status": "slipping", "residual_px": 8, "camera": "cam_left_wrist",
                "moved_from_table": True, "downward_evidence": True}
        transfer.follow.side_effect = [None, slip]
        transfer.return_to_table.return_value = {"ok": False, "returned_to_table": True, "replan": True}
        with patch("robodojo_shoe.ShoeGripObservation") as track:
            track.return_value.ready.return_value = {"camera": "cam_left_wrist", "head_features": 0, "wrist_features": 9}
            track.return_value.has_followed = True
            result = transfer.run()
        self.assertTrue(result["returned_to_table"])
        self.assertEqual(transfer.return_to_table.call_args.args[-1], slip)
        self.assertNotIn("transfer_started", [call.args[0] for call in transfer.note.call_args_list])

    def test_ambiguous_lift_shift_requires_five_observed_hold_steps(self):
        failure = {"status": "slipping", "camera": "cam_left_wrist", "moved_from_table": True,
                   "translation_px": 9.83, "downward_evidence": False}
        for last in ([10.0, 0.0], [13.0, 0.0]):
            with self.subTest(last=last):
                transfer = self.transfer()
                transfer.console.limit, transfer.console.step = 1300, 38
                transfer.payload = np.array([[0., 0., -.17], [.02, 0., -.17]])
                transfer.view.footprint = transfer.payload[:, :2]
                obs = {"state": {"left_arm_joint_state": [0.] * 6, "left_gripper_width_m": [.050]},
                       "rgb": {}}
                transfer.observe.return_value = transfer.send.return_value = obs
                transfer.track = Mock()
                transfer.track.update.side_effect = [
                    {**failure, "translation_xy_px": xy, "rotation_deg": 0.2, "scale_change_pct": 1.0}
                    for xy in ([9.9, 0.], [10., 0.], [10., 0.], [10., 0.], last)
                ]
                transfer.track.wrist.settled_correction.return_value = np.array([[1., 0., .002], [0., 1., 0.]])
                transfer.track.accept_settled_correction.return_value = {"follows_wrist": True, "status": "stable"}
                self.assertEqual(transfer.settle_grip(transfer.measured(), failure, "lift") is None, last[0] == 10.0)
                self.assertEqual(transfer.send.call_count, 5)
                self.assertEqual(transfer.track.accept_settled_correction.call_count, int(last[0] == 10.0))
                if last[0] == 10.0:
                    np.testing.assert_allclose(transfer.view.footprint[:, 0], [.002, .022])

    def test_loss_of_both_views_rechecks_in_place_without_returning_to_table(self):
        lost = {"status": "unobserved", "camera": None, "head_features": 0, "wrist_features": 0}
        recovered = {"status": "stable", "camera": "cam_left_wrist", "follows_wrist": True,
                     "moved_from_table": True, "translation_xy_px": [.5, 0.],
                     "rotation_deg": 0.0, "scale_change_pct": 0.0}
        for can_see in (False, True):
            with self.subTest(can_see=can_see):
                transfer = self.transfer()
                transfer.console.limit, transfer.console.step = 1300, 36
                transfer.console.held_shoe = True
                transfer.observe.return_value = transfer.send.return_value = {
                    "state": {"left_arm_joint_state": [0.] * 6, "left_gripper_width_m": [.050]}, "rgb": {}}
                transfer.track = Mock()
                transfer.track.update.side_effect = [lost] * 2 + [recovered if can_see else lost] * 3
                pose = transfer.measured()
                failure = transfer.settle_grip(pose, lost, "lift")
                self.assertEqual(transfer.send.call_count, 5)
                self.assertTrue(all(call.args == ([0.] * 6, 0.) for call in transfer.send.call_args_list))
                if can_see:
                    self.assertIsNone(failure)
                else:
                    result = transfer.finish_grip_failure(pose, pose, failure, 1)
                    self.assertTrue(result["observation_required"])
                    self.assertTrue(result["possibly_holding"])
                    self.assertEqual(transfer.stage, "observation_required")
                transfer.return_to_table.assert_not_called()

    def test_trial_reacquisition_requires_a_checked_vertical_stroke(self):
        lost = {"status": "unobserved", "camera": None}
        for case in ("unmatched", "blocked", "too_short", "frozen", "still", "support", "width", "ok"):
            with self.subTest(case=case):
                transfer = self.transfer()
                transfer.staged, transfer.stage = True, "grasping"
                start = transfer.measured()
                transfer.closed_pose = start.copy()
                transfer.closed_pose[2] -= .022
                end = start.copy()
                end[2] += .010 if case == "too_short" else .033
                image = np.zeros((10, 10, 3), np.uint8)
                holds = [(start, 48., image)] * 5
                transfer.track = Mock(key="cam_left_wrist", has_followed=False)
                original = transfer.track.wrist
                original.points = np.zeros((12, 2))
                original.match_closed_patch.return_value = case != "unmatched"
                original.short_move_evidence.return_value = {
                    "relative_stable": True, "follows_wrist": case != "support", "probe_drift_px": 0.1}
                original.measure.return_value = {"status": "stable", "follows_wrist": True}
                transfer.reacquire_wrist = Mock(return_value=True)
                transfer.preview = Mock(side_effect=PreviewBlocked("blocked") if case == "blocked" else None,
                                        return_value=[[1, 2, 3, 4]])
                transfer.measured.side_effect = lambda obs: obs["pose"]
                transfer.send.side_effect = lambda step, opening: {
                    "pose": start + np.array([0., 0., .005 * step if case != "still" else 0., 0., 0., 0., 0.]),
                    "state": {"left_gripper_width_m": [.041 if case == "width" else .048]},
                    "rgb": {"cam_left_wrist": image if case == "frozen" else image + step}}
                result = transfer.recheck_interrupted_lift(holds, end, lost)
                self.assertEqual(result is None, case == "ok")
                self.assertEqual(transfer.track.has_followed, case == "ok")
                self.assertEqual(transfer.track.wrist is original, case != "ok")
                self.assertEqual(transfer.send.call_count, 0 if case in ("unmatched", "blocked", "too_short")
                                 else 4 if case in ("support", "ok") else 1)
                if transfer.send.called:
                    path, loaded, opened = transfer.preview.call_args.args[0][0]
                    np.testing.assert_allclose(np.asarray(path)[:, :2], np.zeros((4, 2)))
                    np.testing.assert_allclose(np.asarray(path)[:, 2] - start[2], [.005, .010, .015, .020])
                    self.assertTrue(loaded and not opened)
                    self.assertTrue(all(call.args[1] == 0. for call in transfer.send.call_args_list))

    def test_manual_recheck_never_initiates_lifting_and_unproven_grip_cannot_probe(self):
        transfer = self.transfer()
        transfer.staged, transfer.stage = True, "observation_required"
        transfer.track = Mock(has_followed=False, key="cam_left_wrist")
        transfer.track.update.return_value = lost = {"status": "unobserved", "camera": None}
        transfer.observe.return_value = transfer.send.return_value = {
            "state": {"left_arm_joint_state": [0.] * 6, "left_gripper_width_m": [.05]},
            "rgb": {"cam_left_wrist": np.zeros((5, 5, 3), np.uint8)}}
        transfer.recheck_interrupted_lift = Mock()
        failure = transfer.settle_grip(transfer.measured(), lost, "shoe_recheck")
        self.assertIsNotNone(failure)
        self.assertEqual(transfer.send.call_count, 5)
        transfer.recheck_interrupted_lift.assert_not_called()
        report = transfer.hold_for_observation(failure, 1)
        self.assertFalse(report["short_move_ready"])
        with self.assertRaises(PreviewBlocked):
            transfer.probe_held_shoe()
        self.assertEqual(transfer.send.call_count, 5)

    def test_settled_transfer_previews_only_the_remaining_path_then_probes(self):
        transfer = self.transfer()
        pick = transfer.measured().copy()
        path = [pick + np.array([.01 * i, 0., 0., 0., 0., 0., 0.]) for i in range(1, 6)]
        release = pick + np.array([.4, .4, 0., 0., 0., 0., 0.])
        transfer.payload = np.array([[0., 0., -.17], [.02, 0., -.17]])
        transfer.measured.return_value = path[1]
        transfer.prepared = (pick, pick, release, 0., 0.,
                             [([], False, True), ([], True, False), (path, True, False),
                              ([release], True, False), ([release], False, True)],
                             [[], [], [[0.] * 6] * len(path), [], []])
        transfer.preview = Mock(side_effect=lambda groups: [[[0.] * 6] * len(p) for p, _, _ in groups])
        transfer.settle_grip = Mock(return_value=None)
        failure = {"status": "slipping", "camera": "cam_left_wrist", "translation_px": 9.59}

        def follow(points, _, **kwargs):
            if not transfer.traveled:
                transfer.traveled.extend(points[:2])
                return failure
            transfer.traveled.extend(points)
            transfer.track_result = {"status": "stable", "follows_wrist": True}

        transfer.follow.side_effect = follow
        result = transfer.execute_transfer()
        self.assertTrue(result["transferred"])
        np.testing.assert_allclose(transfer.preview.call_args.args[0][2][0], path[2:])
        np.testing.assert_allclose(transfer.follow.call_args_list[1].args[0], path[2:4])
        np.testing.assert_allclose(transfer.follow.call_args_list[2].args[0], path[4:])
        self.assertIn("transfer_probe_verified", [call.args[0] for call in transfer.note.call_args_list])
        transfer.return_to_table.assert_not_called()

    def test_second_transfer_alarm_near_box_holds_and_returns_the_observation(self):
        candidate = {"status": "slipping", "camera": "cam_left_wrist", "translation_px": 9.59,
                     "gripper_width_mm": 50.79, "downward_evidence": False, "rotation_evidence": False}
        stable = {"status": "stable", "camera": "cam_left_wrist", "follows_wrist": True,
                  "translation_xy_px": [0.5, 0.0], "rotation_deg": 0.14, "scale_change_pct": 1.21}
        for second_evidence in ("unobserved", "stable", "downward"):
            with self.subTest(second_evidence=second_evidence):
                transfer = self.transfer()
                transfer.staged = True
                transfer.console.held_objects = {"left": transfer}
                transfer.console.limit, transfer.console.step = 1300, 92
                transfer.view.rim = np.float32([[.21, -.08], [.35, -.08], [.35, .08], [.21, .08]])
                pick = transfer.measured().copy()
                path = [pick + np.array([x, 0., 0., 0., 0., 0., 0.])
                        for x in (.02, .04, .06, .08, .12)]
                release = pick + np.array([.26, 0., 0., 0., 0., 0., 0.])
                transfer.payload = np.array([[0., 0., -.17], [.02, 0., -.17]])
                transfer.prepared = (pick, pick, release, 0., 0.,
                                     [([], False, True), ([], True, False), (path, True, False),
                                      ([release], True, False), ([release], False, True)],
                                     [[], [], [[0.] * 6] * len(path), [], []])
                transfer.preview = Mock(side_effect=lambda groups: [[[0.] * 6] * len(p) for p, _, _ in groups])
                obs = {"state": {"left_arm_joint_state": [0.1] * 6, "left_gripper_width_m": [0.05079]},
                       "rgb": {}}
                transfer.observe.return_value = transfer.send.return_value = obs
                transfer.track = Mock()
                second_samples = stable if second_evidence == "stable" else {"status": "unobserved", "camera": None}
                transfer.track.update.side_effect = [stable] * 5 + [second_samples] * 5
                second_failure = {**candidate, "downward_evidence": second_evidence == "downward"}

                def follow(points, _, **kwargs):
                    if not transfer.traveled:
                        transfer.traveled.extend(points[:2])
                        transfer.measured.return_value = path[1]
                        return candidate
                    transfer.traveled.extend(points)
                    transfer.measured.return_value = points[-1]
                    transfer.track_result = stable
                    return second_failure if points[-1] is path[-1] else None

                transfer.follow.side_effect = follow
                result = transfer.execute_transfer()
                self.assertFalse(transfer.outside_box(transfer.measured()))
                self.assertEqual(transfer.follow.call_count, 3)
                self.assertTrue(result["observation_required"])
                self.assertTrue(result["possibly_holding"])
                self.assertEqual(result["grip_verified"], second_evidence == "stable")
                self.assertEqual(transfer.stage, "lifted" if second_evidence == "stable" else "observation_required")
                self.assertEqual(transfer.send.call_count, 5 if second_evidence == "downward" else 10)
                self.assertTrue(all(call.args == ([0.1] * 6, 0.0) for call in transfer.send.call_args_list))
                transfer.return_to_table.assert_not_called()

    def test_post_hold_probe_has_a_bounded_path_and_requires_new_follow_evidence(self):
        for outcome in ("blocked", "unverified", "verified"):
            with self.subTest(outcome=outcome):
                transfer = self.transfer()
                transfer.staged, transfer.stage, transfer.short_probe_attempted = True, "observation_required", False
                transfer.console.held_objects = {"left": transfer}
                transfer.prepared = transfer.prepare()
                transfer.payload = np.array([[0., 0., -.17], [.02, 0., -.17]])
                transfer.track = Mock(has_followed=True, key="cam_left_wrist")
                transfer.track.wrist.current = True
                transfer.track.wrist.small_grip_shift.return_value = np.array([.002, 0., 0.])
                transfer.track.wrist.short_move_evidence.return_value = {
                    "relative_stable": True, "follows_wrist": outcome == "verified",
                }
                transfer.track.update.return_value = {"status": "slipping"}
                transfer.track.accept_short_move_shift.return_value = {"status": "stable"}
                start = transfer.measured().copy()
                obs = {"state": {"left_gripper_width_m": [.051]}, "rgb": {"cam_left_wrist": None}}
                transfer.observe.return_value = obs

                def preview(groups):
                    if outcome == "blocked":
                        raise PreviewBlocked("clearance")
                    return [groups[0][0]]

                def send(point, opening):
                    self.assertEqual(opening, 0.)
                    transfer.measured.return_value = point
                    return obs

                transfer.preview = Mock(side_effect=preview)
                transfer.send.side_effect = send
                if outcome == "blocked":
                    with self.assertRaisesRegex(PreviewBlocked, "clearance"):
                        transfer.probe_held_shoe()
                    transfer.send.assert_not_called()
                    continue
                reply = transfer.probe_held_shoe()
                self.assertEqual(transfer.send.call_count, 2)
                self.assertAlmostEqual(np.linalg.norm(transfer.measured()[:3] - start[:3]), .010)
                self.assertLess(np.dot(transfer.measured()[:2] - start[:2], transfer.view.rim.mean(axis=0)), 0.)
                self.assertEqual(reply["grip_verified"], outcome == "verified")
                self.assertEqual(transfer.stage, "lifted" if outcome == "verified" else "observation_required")
                if outcome == "unverified":
                    with self.assertRaises(PreviewBlocked):
                        transfer.probe_held_shoe()
                    self.assertEqual(transfer.send.call_count, 2)

    def test_release_stays_closed_when_measured_direction_fails(self):
        transfer = self.transfer()
        transfer.staged = True
        transfer.goal = Placement("box", None, 0.768, np.array([-1., 0.]), 30., None)
        transfer.local_front = np.array([1., 0., 0.])
        transfer.view = SimpleNamespace(rim=np.float32([[0., 0.], [0.2, 0.], [0.2, 0.1], [0., 0.1]]))
        transfer.box_reference = Mock()
        transfer.placement_width = Mock(return_value=0.05)
        transfer.measured_width_mm = Mock(return_value=50.)
        transfer.refine_landing.side_effect = lambda path, joints, *_: (path, joints)
        transfer.prepared = transfer.prepare()
        reply = transfer.execute_place()
        self.assertFalse(reply["ok"])
        self.assertEqual(reply["front_error_deg"], 180.)
        self.assertEqual(transfer.stage, "transported")
        transfer.send.assert_not_called()

    def test_transfer_reports_signed_benchmark_heading_independently_of_box_alignment(self):
        transfer = self.transfer()
        transfer.view = SimpleNamespace(rim=np.float32([[0., 0.], [0.2, 0.], [0.2, 0.1], [0., 0.1]]))
        transfer.local_front = np.array([1., 0., 0.])
        transfer.prepared = transfer.prepare()
        transfer.background = Mock()
        transfer.measured.return_value = np.array([0., 0., 1., 0., 0., 0., 1.])
        orientation = transfer.execute_transfer()["orientation"]
        self.assertEqual(orientation["front_xy"], [-1., 0.])
        self.assertEqual(orientation["benchmark_left_error_deg"], 180.)
        self.assertEqual(orientation["box_long_axis_error_deg"], 0.)
        self.assertFalse(orientation["within_benchmark_angle_tolerances"])
        transfer.track_result = {"status": "unobserved"}
        unknown = transfer.orientation_evidence(transfer.measured(), observed=True)
        self.assertIsNone(unknown["within_benchmark_angle_tolerances"])

    def test_return_is_verified_before_a_slip_result_requests_replanning(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        transfer = self.transfer()
        transfer.view = SimpleNamespace(rim=np.float32([[.3, .3], [.5, .3], [.5, .5], [.3, .5]]))
        transfer.traveled = []
        transfer.track = Mock()
        transfer.track.near_original_support.return_value = True
        transfer.preview = Mock(side_effect=lambda groups: [[[0.] * 6] * len(path) for path, _, _ in groups])
        pick = transfer.measured().copy()
        pick[2] -= .055
        result = ShoeTransfer.return_to_table(transfer, transfer.measured(), pick,
                                               {"status": "slipping", "residual_px": 8})
        codes = [call.args[0] for call in transfer.note.call_args_list]
        self.assertEqual(codes, ["slip_detected", "return_preview_passed", "returned_to_table", "replan_requested"])
        self.assertTrue(result["returned_to_table"])
        self.assertTrue(result["replan"])
        self.assertEqual(transfer.track.near_original_support.call_count, 2)

    @staticmethod
    def transfer():
        from unittest.mock import Mock
        transfer = ShoeTransfer.__new__(ShoeTransfer)
        pose = np.array([0., 0., 1., 1., 0., 0., 0.])
        path, joints = [pose], [[0.] * 6]
        transfer.console = Mock(held_shoe=False, limit=1300, step=0)
        transfer.console.preview.return_value = {"ok": True, "joints": joints}
        transfer.revision = 0
        transfer.arm = "left"
        transfer.item = "shoe"
        transfer.jaw_sign = -1
        transfer.staged = False
        transfer.goal = None
        transfer.local_front = None
        transfer.track_result = {"status": "stable"}
        transfer.view = SimpleNamespace(rim=np.float32([[.3, .3], [.5, .3], [.5, .5], [.3, .5]]))
        transfer.traveled = []
        transfer.phase = Mock()
        transfer.note = Mock()
        transfer.prepare = Mock(return_value=(pose, pose, pose, 0, 0, [(path, False, False)] * 5, [joints] * 5))
        transfer.follow = Mock(return_value=None)
        transfer.observe = Mock(return_value={"rgb": {"cam_head": None}})
        transfer.measured = Mock(return_value=pose)
        transfer.send = Mock(return_value=transfer.observe())
        transfer.background = None
        transfer.begin_landing_plan = Mock(side_effect=lambda: setattr(transfer, "background", Mock()))
        transfer.refine_landing = Mock()
        transfer.confirm_lift = Mock()
        transfer.return_to_table = Mock()
        transfer.clear = Mock()
        transfer.cancel = threading.Event()
        return transfer


class ConsoleLearningTest(unittest.TestCase):
    @staticmethod
    def add_practice(folder, run, *, verified=True):
        case = {
            "run": run, "item": "shoe", "seed": 0, "layout": 0, "status": "reviewed",
            "end": {"step": 25, "status": "done", "official_score": 10, "action_awaiting_readback": False},
            "evidence": [{"kind": "motion", "step": 1, "id": 1, "message": "确认鞋随腕",
                          "code": "lift_probe_verified", "grasp_px": [99, 33]}] + [
                {"kind": "motion", "step": i, "id": i, "code": "other", "message": "普通动作"}
                for i in range(2, 24)] + [
                {"kind": "motion", "step": 24, "id": 24, "code": "narrow_release_verified", "message": "已分离"},
                {"kind": "motion", "step": 25, "id": 25, "code": "released_in_box", "message": "撤腕"}],
            "review": {"summary": "核对单鞋入箱", "next_test": None, "evidence_refs": [1, 24, 25]},
            "audit": {"ground_truth": "offline only"},
        }
        if verified:
            case["verified_practice"] = {"method": "短移复核", "limits": "同布局单鞋"}
        (Path(folder) / f"{run}.json").write_text(json.dumps(case), encoding="utf-8")
        return case

    def test_four_item_demo_reaches_new_seed_without_source_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            self.add_practice(folder, "000101")
            api = self.make_api()
            api.release_review.set()
            console = self.make_console(folder, api)
            self.assertTrue(console.submit("把锤子、小车、牙刷和鞋子全部装箱"))
            self.wait(console, lambda: console.review and console.review["run"] != "000101"
                      and console.review["status"] == "reviewed")
            self.assertEqual(api.context["target_region"]["center_xy_mm"], [0, -105])
            self.assertEqual(api.context["target_region"]["half_extents_xy_mm"], [30, 30])
            demo = api.context["packing_demonstration"]
            self.assertEqual(set(demo), {"provenance", "grasp_candidates", "limits", "decisions"})
            self.assertEqual(set(demo["grasp_candidates"]), {"hammer", "car", "brush", "shoe", "box_wall"})
            self.assertNotIn("prior_shoe_trials", api.context)
            self.assertNotIn("1235", json.dumps(demo))
            self.assertTrue(any(e.get("code") == "packing_demo_loaded" for e in console.events))
            self.assertEqual(next(console.learning.cases())[1]["item"], "four_items")

    def test_four_item_demo_respects_history_and_task_boundaries(self):
        for history, command in [(False, "四件装箱"), (True, "把鞋子放进箱子"),
                                 (True, "只移动箱子"), (True, "观察四件物品")]:
            with self.subTest(command=command), tempfile.TemporaryDirectory() as folder:
                api = self.make_api()
                api.release_review.set()
                console = self.make_console(folder if history else None, api)
                self.assertTrue(console.submit(command))
                self.wait(console, lambda: not console.active and
                          (not history or console.review and console.review["status"] == "reviewed"))
                self.assertNotIn("packing_demonstration", api.context)
                self.assertEqual("target_region" in api.context, command == "四件装箱")

    def test_cross_scene_evidence_reaches_only_the_requested_task(self):
        from robodojo_experience import Book, episode, fact, fingerprint
        for command, enabled, subjects in [
            ("四件装箱", True, {"hammer", "shoe"}), ("把鞋子放进箱子", True, {"shoe"}),
            ("观察四件物品", True, set()), ("四件装箱", False, set()),
        ]:
            with self.subTest(command=command, enabled=enabled), tempfile.TemporaryDirectory() as folder:
                book = Book(Path(folder) / "x5-memory")
                for item in ("hammer", "shoe"):
                    record = episode(item, 2, 1, "planner", dict(identity=fingerprint(item)),
                                     [fact("executed", item, "pick", "contact", "按物体重新选点",
                                           evidence=dict(world_position="previous absolute pose"))])
                    book.append(record)
                api = self.make_api()
                api.release_review.set()
                console = self.make_console(folder if enabled else None, api)
                self.assertTrue(console.submit(command))
                self.wait(console, lambda: not console.active and
                          (not enabled or console.review and console.review["status"] == "reviewed"))
                portable = api.context.get("portable_experience", {})
                entries = portable.get("entries", [])
                self.assertEqual({e["item"] for e in entries}, subjects)
                self.assertEqual(bool(subjects), "portable_experience" in api.context)
                self.assertNotIn("previous absolute pose", str(api.context))
                self.assertNotIn("prior_shoe_trials", api.context)
                notices = [e for e in console.events if e.get("code") == "portable_experience_loaded"]
                self.assertEqual([e["references"] for e in notices],
                                 [[e["id"] for e in entries]] if subjects else [])

    def test_demo_evidence_and_missing_data(self):
        from robodojo_learning import RoboDojoLearning
        folder = Path(__file__).resolve().parents[1] / "benchmarks" / "robodojo-x5"
        source = json.loads((folder / "packing_demo.json").read_bytes())["source"]
        runs = json.loads((folder / "runs.json").read_bytes())
        self.assertEqual([x["mode"] for x in source["episodes"]], ["codex_assisted", "fixed_replay"])
        self.assertFalse(source["autonomous_planner"])
        for run, episode in zip(runs, source["episodes"], strict=True):
            self.assertEqual(run["end"]["result"]["score"], episode["score"])
            self.assertEqual(run["end"]["previews"], episode["previews"])
        moves = json.loads((folder / "executedPlan.json").read_bytes())["moves"]
        for item, step in source["close_action"].items():
            arm = "left" if item in ("hammer", "brush") else "right"
            self.assertLess(moves[step]["grippers"][arm], moves[step-1]["grippers"][arm])
        with patch.object(Path, "read_bytes", side_effect=FileNotFoundError):
            self.assertIsNone(RoboDojoLearning.packing_demo())
        runs[0]["result"]["success"] = False
        original = (folder / "packing_demo.json").read_bytes()
        with patch.object(Path, "read_bytes", side_effect=[original, json.dumps(runs).encode()]):
            self.assertIsNone(RoboDojoLearning.packing_demo())

    def test_two_checked_successes_reach_planner_once_with_early_observations(self):
        with tempfile.TemporaryDirectory() as folder:
            self.add_practice(folder, "000100", verified=False)
            self.add_practice(folder, "000101")
            self.add_practice(folder, "000102")
            api = self.make_api()
            api.release_review.set()
            console = self.make_console(folder, api)
            self.assertEqual(console.learning.notes("shoe", 2, 0), [])
            self.assertEqual(console.learning.notes("shoe", 0, 1), [])
            self.assertEqual(console.learning.notes("cup", 0, 0), [])
            self.assertTrue(console.submit("把鞋装进纸箱"))
            self.wait(console, lambda: console.review["run"] != "000102" and console.review["status"] == "reviewed")
            lesson, = api.context["prior_shoe_trials"]
            self.assertEqual(lesson["verified_practice"]["method"], "短移复核")
            self.assertEqual([entry["run"] for entry in lesson["support"]], ["000102", "000101"])
            self.assertEqual([row["id"] for row in lesson["observed"]], [1, 24, 25])
            self.assertEqual([r["steps"]["narrow_release_verified"] for r in lesson["support"]], [24, 24])
            self.assertNotIn("audit", lesson)
            self.assertNotIn("grasp_px", json.dumps(lesson))
            event, = [e for e in console.events if e.get("code") == "experience_loaded"]
            self.assertEqual(event["runs"], ["000102", "000101"])
            for num in ("000103", "000104"):
                self.add_practice(folder, num, verified=False)
            previous, recent = console.learning.notes("shoe", 0, 0)
            self.assertEqual(previous, lesson)
            self.assertEqual(recent["ending"], "hold")
            self.assertEqual(recent["unverified_candidate"]["status"], "unverified")

    def test_invalid_or_unconfirmed_outcomes_do_not_promote_a_lesson(self):
        with tempfile.TemporaryDirectory() as folder:
            console = self.make_console(folder, self.make_api())
            self.add_practice(folder, "000101", verified=False)
            self.assertNotIn("verified_practice", console.learning.notes("shoe", 0, 0)[0])
            for patch in ({"official_score": None}, {"official_score": 0}, {"action_awaiting_readback": True},
                          {"status": "hold"}, {"step": 26}):
                with self.subTest(patch=patch):
                    case = self.add_practice(folder, "000101")
                    case["end"].update(patch)
                    (Path(folder) / (case["run"] + ".json")).write_text(json.dumps(case), encoding="utf-8")
                    self.assertEqual(console.learning.notes("shoe", 0, 0), [])
            for refs in ([], [1, 24], [1, 25], [1, 24, 25, 26], [True, 24, 25]):
                case = self.add_practice(folder, "000101")
                case["review"]["evidence_refs"] = refs
                (Path(folder) / (case["run"] + ".json")).write_text(json.dumps(case), encoding="utf-8")
                self.assertEqual(console.learning.notes("shoe", 0, 0), [])

    def test_shoe_history_for_an_unambiguous_followup(self):
        for instruction in ("继续", "继续，尝试放到盒子里面"):
            self.assertTrue(shoe_pack_task(instruction, ["shoe"]))
            for items in ([], ["hammer"], ["shoe", "car"]):
                self.assertFalse(shoe_pack_task(instruction, items))
        self.assertFalse(shoe_pack_task("先把锤子放进箱子", ["shoe"]))

    def test_no_history_mode_does_not_inject_or_request_reviews(self):
        api = self.make_api()
        console = self.make_console(None, api)
        self.assertTrue(console.submit("把鞋放进盒子"))
        self.wait(console, lambda: not console.active)
        self.assertNotIn("prior_shoe_trials", api.context)
        self.assertIsNone(console.review)
        self.assertFalse(any(e.get("code") == "experience_loaded" for e in console.events))

    def test_hold_reviews_in_background_and_saved_evidence_reaches_next_planner(self):
        with tempfile.TemporaryDirectory() as folder:
            api = self.make_api()
            console = self.make_console(folder, api)
            self.assertTrue(console.submit("把鞋子放进盒子"))
            self.wait(console, lambda: console.review and console.review["status"] == "reviewing")
            self.assertFalse(console.active)
            self.assertEqual(console.phase, "等待后续指令")
            case, = Path(folder).glob("*.json")
            evidence = json.loads(case.read_text(encoding="utf-8"))
            self.assertEqual(evidence["end"]["status"], "hold")
            self.assertEqual(len(evidence["images"]), 4)
            api.release_review.set()
            self.wait(console, lambda: console.review["status"] == "reviewed")

            second = self.make_api()
            restarted = self.make_console(folder, second)
            self.assertEqual(restarted.review["status"], "reviewed")
            self.assertEqual(restarted.learning.notes("shoe", 0, 1), [])
            second.release_review.set()
            self.assertTrue(restarted.submit("把鞋子放进盒子"))
            self.wait(restarted, lambda: restarted.review["run"] != evidence["run"] and
                      restarted.review["status"] == "reviewed")
            history, = second.context["prior_shoe_trials"]
            self.assertEqual(history["run"], evidence["run"])
            self.assertEqual(history["unverified_candidate"]["status"], "unverified")

    def test_operator_stop_reviews_once_even_if_planner_replies_late(self):
        with tempfile.TemporaryDirectory() as folder:
            api = self.make_api()
            api.block_plan = True
            api.release_review.set()
            console = self.make_console(folder, api)
            self.assertTrue(console.submit("把鞋子放进盒子"))
            self.assertTrue(api.planning.wait(2))
            console.stop()
            api.release_plan.set()
            self.wait(console, lambda: console.review and console.review["status"] == "reviewed")
            case, = Path(folder).glob("*.json")
            self.assertEqual(json.loads(case.read_text(encoding="utf-8"))["end"]["status"], "operator_stop")

    def wait(self, console, fn):
        with console.changed:
            self.assertTrue(console.changed.wait_for(fn, timeout=2))

    @staticmethod
    def make_console(folder, api):
        console = Console(FastLayer(), lambda frame, **_: frame, api, 0, review_directory=folder)
        api.console = console
        console.begin_round()
        console.update_obs({"operator_session": {"step": 0, "limit": 1300, "layout": 0},
                            "rgb": {"head": b"h", "left": b"l", "right": b"r"},
                            "state": {}, "instruction": "", "detailed_instruction": ""})
        return console

    @staticmethod
    def make_api():
        class Api:
            def __init__(self):
                self.planning = threading.Event()
                self.release_plan = threading.Event()
                self.release_review = threading.Event()
                self.block_plan = False

            def run_tools(self, context, _frames, _instructions, _tools, check, _on_event, **_):
                self.context = json.loads(context)
                self.console.event("fault", "试抬前的观测不足")
                self.planning.set()
                if self.block_plan:
                    self.release_plan.wait(2)
                check()
                return {"decision": "hold", "reason": "等待后续指令"}

            def review_run(self, context, pictures, **_):
                if not self.release_review.wait(2):
                    raise RuntimeError("test review gate timed out")
                return {"summary": "已记录失败证据", "hypothesis": "遮挡", "next_test": "观察腕部画面",
                        "verification": "检查鞋是否可见", "evidence_refs": [context["events"][-1]["id"]]}

        return Api()


if __name__ == "__main__":
    unittest.main()
