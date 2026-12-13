"""Check hand-relative slip geometry independently of the manipulation policy."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from robodojo_shoe_vision import SHOE_TOP, TABLE_Z, pose_at, rotation
from robodojo_wrist_tracking import WristCamera, WristShoeTrack, adjust_held_points


class WristSlipTest(unittest.TestCase):
    def setUp(self):
        self.pose = pose_at([-.19, -.24], TABLE_Z + .030, np.array([0., 1.]))
        self.lifted = self.pose.copy()
        self.lifted[2] += 0.055
        self.track = WristShoeTrack.__new__(WristShoeTrack)
        self.track.image = np.zeros((480, 640), dtype=np.uint8)
        self.track.points = np.array([[188, 150], [205, 222], [235, 295], [258, 166], [294, 251],
                                      [318, 332], [350, 188], [380, 255], [411, 300]], dtype=np.float32)
        self.camera = WristCamera(self.pose, self.track.image.shape)
        self.track.support = self.camera.on_plane(self.track.points, SHOE_TOP)
        self.track.current = True
        self.track.anchor(self.pose)

    def test_reacquire_identifies_the_same_texture_but_needs_motion(self):
        rng = np.random.default_rng(19)
        image = rng.integers(0, 256, self.track.image.shape, dtype=np.uint8)
        bounds = np.float32([[205, 60], [430, 60], [430, 410], [205, 410], [320, 280], [330, 320]])
        self.track.points = bounds
        self.track.anchor(self.pose)
        patch = (image, bounds.copy())
        self.track.image = np.zeros_like(image)
        self.assertFalse(self.track.match_closed_patch(patch, self.pose, self.pose, 50.0))
        self.track.image = rng.integers(0, 256, image.shape, dtype=np.uint8)
        self.assertFalse(self.track.match_closed_patch(patch, self.pose, self.pose, 50.0))
        self.track.image = np.roll(image, (-42, 8), axis=(0, 1))
        self.assertTrue(self.track.match_closed_patch(patch, self.pose, self.pose, 50.0))
        self.assertGreaterEqual(len(self.track.points), 8)
        self.assertFalse(self.track.measure(self.pose)["follows_wrist"])
        self.assertTrue(self.track.measure(self.lifted)["follows_wrist"])

    def test_lift_distinguishes_hand_fixed_shoe_from_shoe_on_table(self):
        self.assertTrue(self.track.measure(self.lifted)["follows_wrist"])
        lifted_camera = WristCamera(self.lifted, self.track.image.shape)
        self.track.points = lifted_camera.project(self.track.support).astype(np.float32)
        self.assertFalse(self.track.measure(self.lifted).get("follows_wrist", False))

    def test_downward_shift_is_relative_to_the_gripper(self):
        self.track.points = self.camera.project(self.track.support + [0, 0, -0.008]).astype(np.float32)
        self.assertNotEqual(self.track.measure(self.pose)["status"], "slipping")
        evidence = self.track.measure(self.pose)
        self.assertEqual(evidence["status"], "slipping")
        self.assertTrue(evidence["downward_evidence"])

    def test_rotation_without_centroid_shift_is_detected(self):
        affine = cv2.getRotationMatrix2D(tuple(self.track.points.mean(axis=0).astype(float)), 8., 1.)
        self.track.points = cv2.transform(self.track.points[None], affine)[0]
        self.track.measure(self.pose)
        evidence = self.track.measure(self.pose)
        self.assertEqual(evidence["status"], "slipping")
        self.assertTrue(evidence["rotation_evidence"])
        self.assertLess(evidence["translation_px"], 1.)
        self.assertAlmostEqual(abs(evidence["rotation_deg"]), 8, delta=0.2)

    def test_stale_points_cannot_confirm_lift(self):
        self.track.current = False
        self.assertEqual(self.track.measure(self.lifted), {"status": "unobserved", "features": 0})

    def test_planar_settling_updates_the_attachment_from_wrist_pixels(self):
        attitude = rotation(self.lifted)
        predicted = attitude.apply(self.track.local) + self.lifted[:3]
        radians = np.deg2rad(2.0)
        turn = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
        shifted = predicted.copy()
        center = predicted[:, :2].mean(axis=0)
        shifted[:, :2] = (predicted[:, :2] - center) @ turn.T + center + [.002, -.001]
        camera = WristCamera(self.lifted, self.track.image.shape)
        self.track.points = camera.project(shifted).astype(np.float32)
        change = self.track.settled_correction(self.lifted)
        self.assertIsNotNone(change)
        actual = attitude.apply(adjust_held_points(self.track.local, self.lifted, change)) + self.lifted[:3]
        np.testing.assert_allclose(actual, shifted, atol=0.0001)

    def test_short_move_distinguishes_a_held_shoe_from_a_stationary_shoe(self):
        start = self.lifted
        camera = WristCamera(start, self.track.image.shape)
        actual = start.copy()
        actual[:3] += 0.010 * camera.attitude[:, 0]
        after = WristCamera(actual, self.track.image.shape)
        fixed = after.project(camera.at_depth(self.track.points, 0.14)).astype(np.float32)
        rgb = np.zeros((*self.track.image.shape, 3), dtype=np.uint8)
        for seen, follows in ((self.track.points, True), (fixed, False)):
            with self.subTest(follows=follows), patch("robodojo_wrist_tracking.track_features",
                                                        return_value=(seen, np.ones(len(seen), dtype=bool))):
                evidence = self.track.short_move_evidence(start, actual, rgb)
                self.assertEqual(evidence["follows_wrist"], follows)
                self.assertGreater(evidence["stationary_motion_px"], 6.)
        with patch("robodojo_wrist_tracking.track_features",
                   return_value=(self.track.points, np.ones(len(self.track.points), dtype=bool))):
            self.assertFalse(self.track.short_move_evidence(start, start, rgb)["follows_wrist"])


if __name__ == "__main__":
    unittest.main()
