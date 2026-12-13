"""Checks for synchronised grip decisions, path pacing and image-only pose updates."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from robodojo_attachment import Attachment, PAD, ShoeReference, TextureReference, CV_TO_WRIST, WRIST_T
from robodojo_grip_control import GripGovernor, paced_targets


def reading(step, trend=(0, 0, 0), one="quiet", five="quiet"):
    return {"windows": {str(n): dict(start=step-n, edge=1., coarse=2., status=status)
                         for n, status in [(1, one), (5, five), (10, "quiet")]},
            "trend": [(x, 0.) for x in trend], "status": one}


def governor():
    with patch("robodojo_grip_control.RollingGrip") as cls:
        return GripGovernor(0, None, 45, .9)


class Response(TestCase):
    def test_one_jump_followed_by_fading_does_not_force_pause(self):
        g = governor()
        for i, trend in enumerate([(0, 0, 3), (0, 3, 2), (3, 2, 1.1), (2, 1, 0)], 1):
            event = g.evaluate(i, reading(i, trend, "change" if i == 1 else "quiet"), 45., 22., {}, "carry")
            self.assertGreater(event.rate, 0)
            if i == 2:
                self.assertEqual(event.trend, "同向减弱")
        self.assertEqual(event.rate, 100)

    def test_sustained_drift_only_gets_braking_grace_in_free_space(self):
        for phase in ("lower", "lift", "carry"):
            g = governor()
            for i in range(1, 5):
                event = g.evaluate(i, reading(i, (2., 2., 2.), five="change"), 45., 25., {}, phase)
                if phase != "carry":
                    self.assertEqual(event.rate, 0)
                    break
                self.assertEqual(event.rate, 40 if i < 4 else 0)

    def test_sustained_closing_and_motion_are_checked_together(self):
        g = governor()
        for i in range(1, 12):
            event = g.evaluate(i, reading(i, (0., 0., 2.8)), 45.-.07*i, 22., {}, "carry")
            if i == 10:
                self.assertEqual(event.rate, 40)
        self.assertEqual(g.narrow, 2)
        self.assertEqual(event.rate, 0)
        self.assertFalse(g.suspect)

    def test_empty_gripper_is_latched(self):
        g = governor()
        self.assertEqual(g.evaluate(1, reading(1), 1., 16., {}, "lift").level, "loss")
        self.assertEqual(g.evaluate(2, reading(2), 45., 16., {}, "hold").level, "loss")
        with self.assertRaises(ValueError):
            g.verified()

    def test_bad_sample_blocks_and_does_not_count_as_quiet(self):
        for width, step in [(None, 1), (float("nan"), 1), (45., 2)]:
            g = governor()
            event = g.evaluate(step, reading(step), width, 30., {}, "carry")
            self.assertEqual(event.rate, 0)
            self.assertEqual(g.quiet, 0)

    def test_recheck_cannot_accelerate_itself(self):
        g = governor()
        g.rate = 0
        g.vision.measure.return_value = (reading(1), None)
        g.observe(1, None, 45., .93, {}, "hold")
        self.assertEqual(g.rate, 0)
        g.verified()
        g.vision.measure.return_value = (reading(2), None)
        g.observe(2, None, 45., .93, {}, "carry")
        self.assertEqual(g.rate, 40)

    def test_pacing_rereads_speed_and_keeps_original_index(self):
        g = SimpleNamespace(rate=40)
        path = [np.array([float(x), 0., 0., 1., 0., 0., 0.]) for x in range(3)]
        go = paced_targets(path[0], [0.], path[1:], [[1.], [2.]], g)
        first = next(go)
        self.assertEqual(first[2:], (0, True))
        self.assertAlmostEqual(first[1][0], .4)
        g.rate = 70
        rest = list(go)
        np.testing.assert_allclose([pt[0][0] for pt in rest], [1.1, 1.8, 2.])
        np.testing.assert_allclose([pt[1][0] for pt in rest], [1.1, 1.8, 2.])
        self.assertEqual(rest[-1][2:], (2, False))
        g.rate = 0
        with self.assertRaises(ValueError):
            next(paced_targets(path[0], [0.], path[1:], [[1.], [2.]], g))



class AttachmentChecks(TestCase):
    def setUp(self):
        self.K = np.array([[330., 0, 320.], [0, 330., 240.], [0, 0, 1.]])
        self.ref = ShoeReference(np.zeros(7), (480, 640, 3), (), np.arange(24), np.empty(0), self.K)
        self.turn = Rotation.from_euler("xyz", [-.4, 10., 2.8], degrees=True)
        self.shift = np.array([.0012, -.0006, .002])

    def test_known_xyz_from_pixels_with_bad_matches(self):
        points = np.random.default_rng(1234).uniform([-24., -22., 45.], [24., 22., 80.], (32, 3))
        camera_turn = CV_TO_WRIST.inv() * self.turn * CV_TO_WRIST
        offset = PAD - WRIST_T
        tvec = 1000 * CV_TO_WRIST.inv().apply(self.shift + offset - self.turn.apply(offset))
        uv = cv2.projectPoints(points, camera_turn.as_rotvec(), tvec, self.K, None)[0].reshape(-1, 2)
        uv[:4] += 90.
        fit = self.ref.fit(points, uv)
        self.assertIsNotNone(fit)
        self.assertEqual(fit.count, 28)
        self.assertLess((fit.turn.inv()*self.turn).magnitude(), 1e-4)
        np.testing.assert_allclose(fit.shift, self.shift, atol=1e-6)

    def test_degenerate_inputs_do_not_authorize_a_pose_change(self):
        xyz = np.ones((12, 3)) * 48.
        self.assertIsNone(self.ref.fit(xyz, np.zeros((12, 2))))
        self.assertIsNone(self.ref.fit(xyz, np.full((12, 2), np.nan)))
        self.assertIsNone(ShoeReference.build([], .82, .1))

    def test_approach_frame_buffer_is_a_deque(self):
        from collections import deque
        frame = np.zeros(self.ref.shape, dtype=np.uint8)
        poses = deque([(np.array([0., 0., z, 1., 0., 0., 0.]), frame) for z in [.973, .94]], maxlen=7)
        self.assertIsNone(ShoeReference.build(poses, .82, .1))

    def test_use_at_least_two_consistent_measurements(self):
        a = Attachment(self.turn, self.shift, 20, .7)
        b = Attachment(self.turn, self.shift+.0005, 19, .8)
        c = Attachment(Rotation.identity(), self.shift, 25, .6)
        for views, good in [([a, None, c], False), ([a, b, c], True), ([a, None, None], False)]:
            with patch.object(self.ref, "at_grip", side_effect=views):
                result = self.ref.consensus([1, 2, 3])
                if good:
                    self.assertTrue(result is a or result is b)
                else:
                    self.assertIsNone(result)

    def test_relative_correction_is_not_double_counted(self):
        first = Attachment(Rotation.from_euler("x", 6., degrees=True), -self.shift, 22, .6)
        second = Attachment(self.turn, self.shift, 20, .7)
        delta, shift = second.relative_to(first)
        correction = Attachment(delta, shift, 20, .7)
        points = np.array([[.15, .02, -.007], [.17, 0., .06]])
        np.testing.assert_allclose(correction.apply(first.apply(points)), second.apply(points), atol=1e-10)



class InFlightRecheck(TestCase):
    def setUp(self):
        from robodojo_shoe import ObjectTransfer
        from unittest.mock import Mock
        transfer = self.o = ObjectTransfer.__new__(ObjectTransfer)
        transfer.console = SimpleNamespace(step=42)
        transfer.grip_guard = governor()
        transfer.grip_guard.quiet = 8
        transfer.grip_guard.rate = 0
        transfer.track = SimpleNamespace(
            key="cam_right_wrist", has_followed=True, wrist=SimpleNamespace(current=True),
            refresh_grip_reference=Mock(return_value={"status": "stable"}))
        self.recent = Mock()
        self.recent.short_move_evidence.return_value = dict(follows_wrist=True, probe_drift_px=.7)
        transfer.motion_views = [(37, np.array([.0, .0, 1., 1., 0., 0., 0.]), self.recent, 47.4)]
        self.image = object()
        self.pose = np.array([.0, .0, 1.01, 1., 0., 0., 0.])
        self.anchor = transfer.attachment = Attachment(Rotation.identity(), np.zeros(3), 18, .3)
        transfer.held_fit = Mock(return_value=Attachment(
            Rotation.from_euler("y", 1.2, degrees=True), np.array([.0003, 0., 0.]), 18, .6))
        transfer.check_remaining_clearance = Mock(return_value=True)
        transfer.note = Mock()
        self.check = {"camera": "cam_right_wrist", "status": "slipping", "translation_px": 9.26,
                      "moved_from_table": True}

    def attempt(self):
        return self.o.verify_quiet_offset(self.check, self.pose, self.image, 47.45, [self.pose])

    def test_quiet_offset_requires_real_motion_and_clearance(self):
        self.assertTrue(self.attempt())
        self.assertEqual(self.o.grip_guard.rate, 40)
        self.assertIs(self.o.attachment, self.anchor)
        self.o.check_remaining_clearance.assert_called_once()
        self.o.track.refresh_grip_reference.assert_called_once()

    def test_no_relaxation_on_downward_motion_missing_evidence_or_large_shift(self):
        for key in ("downward_evidence", "rotation_evidence", "stays_at_support"):
            self.check[key] = True
            self.assertFalse(self.attempt())
            self.check[key] = False
        self.o.check_remaining_clearance.return_value = False
        self.assertFalse(self.attempt())
        self.o.check_remaining_clearance.return_value = True
        self.o.held_fit.return_value = None
        self.assertFalse(self.attempt())
        self.o.held_fit.return_value = Attachment(Rotation.from_euler("y", 4., degrees=True), np.zeros(3), 12, .5)
        self.assertFalse(self.attempt())
        self.o.held_fit.return_value = self.anchor
        self.recent.short_move_evidence.return_value = {"follows_wrist": False}
        self.assertFalse(self.attempt())
        self.o.track.refresh_grip_reference.assert_not_called()
        self.assertEqual(self.o.grip_guard.rate, 0)

    def test_stillness_or_discontinuous_history_cannot_prove_following(self):
        self.pose[2] = 1.
        self.assertFalse(self.attempt())
        self.pose[2] = 1.02
        self.o.console.step = 51
        self.assertFalse(self.attempt())
        self.recent.short_move_evidence.assert_not_called()



class HoldWindows(TestCase):
    def loop(self, stable_at=24, retries=0, max_steps=1000):
        from robodojo_shoe import ObjectTransfer
        from unittest.mock import Mock
        obj = ObjectTransfer.__new__(ObjectTransfer)
        obj.console = SimpleNamespace(step=0, limit=max_steps)
        obj.track = SimpleNamespace(key="wrist", update=lambda *a: {}, has_followed=False)
        obj.grip_guard = g = governor()
        obj.arm = "right"
        obj.outside_box = lambda pose: True
        obj.note = obj.grip_diagnostic = obj.phase = Mock()
        obj.measured = lambda *a: np.array([.4, -.2, .97, 1., 0., 0., 0.])
        obj.measured_width_mm = lambda obs: 46.
        obj.observe = lambda: {"state": {"right_arm_joint_state": [0.] * 6}, "rgb": {"wrist": None}}

        def send(joint, width):
            self.assertEqual(width, 0.)
            obj.console.step += 1
            return obj.observe()

        def check(obs, raw, phase):
            self.assertEqual(phase, "hold")
            if obj.console.step >= stable_at:
                g.quiet += 1

        obj.send, obj.track_grip = send, check
        obj.recheck_interrupted_lift = Mock(side_effect=[{"reseat": True}]*retries+[None])
        result = obj.pause_and_recheck({"status": "unobserved"}, "lift", obj.measured())
        return obj.console.step, obj.recheck_interrupted_lift.call_count, result

    def test_extension_only_if_stabilizing(self):
        self.assertEqual(self.loop(stable_at=23), (30, 1, None))
        self.assertEqual(self.loop(stable_at=25)[:2], (25, 0))
        self.assertEqual(self.loop(stable_at=40)[:2], (25, 0))
        self.assertEqual(self.loop(stable_at=24, max_steps=29)[:2], (25, 0))

    def test_reseat_requires_another_quiet_window_and_cannot_loop(self):
        self.assertEqual(self.loop(stable_at=1, retries=1), (10, 2, None))
        self.assertEqual(self.loop(stable_at=1, retries=3)[:2], (10, 2))



class LiftPoseReview(TestCase):
    def setUp(self):
        from robodojo_shoe import ObjectTransfer
        self.o = o = ObjectTransfer.__new__(ObjectTransfer)
        o.console = SimpleNamespace(step=37)
        o.grip_guard = governor()
        o.grip_guard.step = 37
        o.track_result = {"status": "stable", "follows_wrist": True}
        o.reference = SimpleNamespace(closed=self.fit(0))
        o.attachment = self.fit(8)
        o.update_attachment = Mock()
        o.held_fit = Mock()
        o.hold_for_observation = Mock(return_value={"stopped": True})
        o.note = Mock()

    @staticmethod
    def fit(deg):
        return Attachment(Rotation.from_euler("x", deg, degrees=True), np.zeros(3), 16, .3)

    def test_earlier_correction_does_not_skip_end_of_lift(self):
        self.o.held_fit.return_value = self.fit(13)
        self.assertIsNone(self.o.review_attachment(at_rim=False))
        self.o.update_attachment.assert_called_once_with(self.o.held_fit.return_value)
        self.assertEqual(self.o.grip_guard.max_rate, 40)

    def test_rim_drift_requires_new_preview_even_without_earlier_correction(self):
        self.o.attachment = None
        self.o.held_fit.return_value = self.fit(4)
        self.assertTrue(self.o.review_attachment(at_rim=True)["stopped"])
        self.o.update_attachment.assert_called_once()
        self.assertTrue(self.o.hold_for_observation.call_args.kwargs["grip_verified"])

    def test_mild_change_does_not_reset_the_cumulative_reference(self):
        self.o.held_fit.return_value = self.fit(9.5)
        for at_rim in (False, True):
            self.assertIsNone(self.o.review_attachment(at_rim=at_rim))
        self.o.update_attachment.assert_not_called()
        self.o.hold_for_observation.assert_not_called()

    def test_missing_fit_or_out_of_date_or_loss_at_either_handoff_holds(self):
        for at_rim in (False, True):
            self.o.held_fit.return_value = None
            self.assertTrue(self.o.review_attachment(at_rim=at_rim)["stopped"])
            self.o.held_fit.return_value = self.fit(8)
            for name, value in (("step", 36), ("rate", 0), ("suspect", True)):
                with patch.object(self.o.grip_guard, name, value):
                    self.assertTrue(self.o.review_attachment(at_rim=at_rim)["stopped"])
            self.o.track_result["follows_wrist"] = False
            self.assertTrue(self.o.review_attachment(at_rim=at_rim)["stopped"])
            self.o.track_result["follows_wrist"] = True
        self.o.update_attachment.assert_not_called()

    def test_multiview_requires_baseline_texture_and_a_current_fit(self):
        from collections import deque
        blank = np.zeros((120, 160, 3), np.uint8)
        view = SimpleNamespace(palette=[[0., 0., 0.]])
        for heights in ((.945, .933, .921), (.970, .969, .968, .967), (.960, .950, .940, .930)):
            points = [(np.array([0., 0., z, 1., 0., 0., 0.]), blank) for z in heights]
            self.assertIsNone(TextureReference.from_descent(points, .765, .077, view, blank))
        ref = TextureReference(np.zeros(7), blank.shape, (), np.arange(8), np.zeros((8, 3)), np.eye(3))
        ref.closed = self.fit(0)
        images = [blank.copy() for _ in range(3)]
        ref.recent = deque(zip(images, [self.fit(8), self.fit(8.1), None]))
        self.assertIsNone(ref.consensus(images))
        ref.recent[-1] = (images[-1], self.fit(12))
        self.assertIsNone(ref.consensus(deque(images)))
        ref.recent[-1] = (images[-1], self.fit(8.2))
        self.assertIs(ref.consensus(deque(images)), ref.recent[-1][1])
        self.assertIsNone(ref.consensus([images[-1]] * 3))
        self.assertIsNone(ref.checked_fit(self.fit(21)))
        self.assertIsNone(ref.checked_fit(Attachment(Rotation.identity(), np.array([0, .009, 0]), 12, .3)))

    def test_loss_never_triggers_new_calibration(self):
        self.o.track = SimpleNamespace(has_followed=False)
        self.o.attachment = None
        self.o.lift_images = [object()]
        self.o.grip_guard.suspect = True
        with patch.object(TextureReference, "from_descent") as build:
            self.o.supplement_lift_reference()
            build.assert_not_called()

    def test_recover_a_known_turn_from_two_textured_surfaces_and_reject_occlusion(self):
        from robodojo_shoe_vision import lab_colors, pose_at, rotation
        from robodojo_wrist_tracking import WristCamera

        shape = (240, 320, 3)
        rng = np.random.default_rng(123)
        pattern = cv2.GaussianBlur(rng.integers(20, 110, shape[:2], dtype=np.uint8), (5, 5), .85)
        view = SimpleNamespace(palette=lab_colors(np.full((1, 1, 3), 65, np.uint8))[0],
                               footprint=np.float32([[-.11, -.11], [.11, -.11], [.11, .11], [-.11, .11]]))

        def render(end, degrees=0.):
            # Two independently projected textured planes at different heights.
            eye = WristCamera(end, shape)
            gray = np.zeros_like(pattern)
            for a, b, z in [(84, 152, .808), (168, 236, .824)]:
                src = np.float32([[a, 12], [b, 12], [b, 228], [a, 228]])
                world = camera.on_plane(src, z)
                local = rotation(pose).inv().apply(world - pose[:3])
                rotated = Rotation.from_euler("y", degrees, degrees=True).apply(local - PAD) + PAD
                target = np.float32(eye.project(pose[:3] + rotation(pose).apply(rotated)))
                patch_image = np.zeros_like(pattern)
                patch_image[12:229, a:b+1] = pattern[12:229, a:b+1]
                homography = cv2.getPerspectiveTransform(src, target)
                gray = np.maximum(gray, cv2.warpPerspective(patch_image, homography, shape[:2][::-1]))
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        for sign in (-1, 1):
            with self.subTest(jaw_sign=sign):
                pose = pose_at(np.zeros(2), .795, np.array([1., 0.]), sign, 20., pitch_about_jaw=True)
                camera = WristCamera(pose, shape)
                path = [pose + np.r_[0., 0., z, np.zeros(4)] for z in (.033, .022, .011, 0.)]
                views = [(p, render(p)) for p in path]
                ref = TextureReference.from_descent(views, .765, .077, view, views[-1][1])
                self.assertIsNotNone(ref)
                frames = [render(pose, a) for a in (1., 2., 3., 4.)]
                for frame in frames:
                    ref.observe(frame)
                fit = ref.consensus(frames[-3:])
                self.assertIsNotNone(fit)
                np.testing.assert_allclose(fit.turn.as_rotvec(degrees=True), [0., 4., 0.], atol=.5)
                self.assertLess(np.linalg.norm(fit.shift), .001)
                hidden = np.zeros(shape, dtype=np.uint8)
                ref.observe(hidden)
                self.assertIsNone(ref.consensus([*frames[-2:], hidden]))


class ReleaseSurface(TestCase):
    def setUp(self):
        from robodojo_wrist_tracking import WristCamera, WristShoeTrack
        self.start = np.array([.031, -.079, .981, .237, -.481, .138, .832])
        self.end = self.start.copy()
        self.end[2] += .019
        self.rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        self.ref = WristShoeTrack.__new__(WristShoeTrack)
        self.ref.image = self.rgb[:, :, 0].copy()
        self.ref.points = np.mgrid[240:410:40, 125:361:40].reshape(2, -1).T.astype("f")
        first = WristCamera(self.start, self.rgb.shape)
        second = WristCamera(self.end, self.rgb.shape)
        self.static = second.project(first.on_plane(
            self.ref.points, np.linspace(.782, .835, len(self.ref.points))))

    def check(self, pixels):
        with patch("robodojo_wrist_tracking.track_features",
                   return_value=(pixels, np.ones(len(pixels), dtype=bool))):
            return self.ref.surface_evidence(self.start, self.end, self.rgb, .768, .077)

    def test_static_3d_shoe_surface(self):
        self.assertTrue(self.check(self.static)["stays_at_support"])

    def test_a_held_shoe_does_not_pass(self):
        self.assertFalse(self.check(self.ref.points)["stays_at_support"])

    def test_wrong_direction_or_insufficient_baseline(self):
        self.assertFalse(self.check(2*self.ref.points-self.static)["stays_at_support"])
        self.end[2] = self.start[2] + .001
        self.assertFalse(self.check(self.static)["stays_at_support"])



class UserRecheck(TestCase):
    def test_manual_hold_keeps_the_same_target_and_only_rearms_after_valid_fit(self):
        from unittest.mock import Mock
        from robodojo_shoe import ObjectTransfer
        for ready in (False, True):
            o = ObjectTransfer.__new__(ObjectTransfer)
            o.arm = "right"
            o.stage, o.item, o.staged = "observation_required", "shoe", True
            o.console = SimpleNamespace(step=8, limit=100)
            o.grip_guard = g = governor()
            g.rate = 0
            o.observe = lambda: {"state": {"right_arm_joint_state": [1.] * 6}, "rgb": {}}
            o.measured = lambda obs: np.array([.3, -.16, 1., 1., 0., 0., 0.])
            o.measured_width_mm = lambda obs: 46.
            o.note = o.grip_diagnostic = Mock()
            o.held_fit = Mock(return_value=object() if ready else None)
            o.update_attachment = Mock()
            o.track = SimpleNamespace(has_followed=True, update=lambda rgb, pose: dict(
                status="stable", camera="cam_right_wrist", moved_from_table=True,
                follows_wrist=True, translation_xy_px=[.1, .2], rotation_deg=0., scale_change_pct=.3))

            def check(obs, values, phase):
                self.assertEqual(phase, "hold")
                g.quiet += 1

            o.track_grip = check
            o.send = Mock(side_effect=lambda joint, opening: o.observe())
            failure = o.settle_grip(None, {"status": "unobserved"}, "shoe_recheck")
            self.assertEqual(o.send.call_count, 5)
            self.assertTrue(all(c.args == ([1.] * 6, 0.) for c in o.send.call_args_list))
            self.assertEqual(o.update_attachment.call_count, int(ready))
            self.assertEqual(failure is None, ready)
            self.assertEqual(g.rate, 40 if ready else 0)

    def test_empty_fingers_during_a_frame_gap_latch_loss(self):
        g = governor()
        self.assertEqual(g.evaluate(3, {}, 1., 15., {}, "carry").level, "loss")
        with self.assertRaises(ValueError):
            g.verified()
