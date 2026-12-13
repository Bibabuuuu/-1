"""Read-only console planning and its operator-facing evidence."""
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.request import urlopen

import numpy as np

from robodojo_console import Console, handler_for, read_score
from robodojo_paths import Attempts, PathHistory, Sample
from robodojo_shoe import ObjectTransfer, nearby_centers
from robodojo_shoe_vision import ShoeView, project


class PreviewToolTest(unittest.TestCase):
    def setUp(self):
        self.console = Console(Mock(), lambda image, **_: image.tobytes(), None, seed=2)
        self.console.begin_round()
        self.start = [0., 0., 1., .6, .8, 0., 0.]
        self.publish(0)
        self.console.active = True
        self.console.send_action = Mock(side_effect=AssertionError("preview must not move the arm"))
        self.tools = self.console.tools(0)
        self.request = {"arm": "right", "waypoints": [[.06, 0., 1.], [.06, .04, 1., 1., 0., 0., 0.]]}

    def publish(self, step):
        self.console.fast.observe.return_value = {
            "state": {"right_ee_pose": self.start},
            "rgb": {"cam_head": np.full((480, 640, 3), step, dtype=np.uint8)},
        }
        self.console.update_obs({"operator_session": {"step": step, "limit": 1300, "layout": 0}})

    def test_interpolated_chain_is_read_only_and_preserves_unspecified_orientation(self):
        self.console.preview = Mock(side_effect=lambda rev, arm, path: {"ok": True, "joints": [[0.] * 6] * len(path)})
        result = self.tools.invoke("preview_waypoints", self.request)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["actions_executed"], 0)
        self.assertEqual(self.console.step, 0)
        self.assertFalse(self.console.manipulation_plans)
        self.console.preview.assert_called_once()
        revision, arm, path = self.console.preview.call_args.args
        self.assertEqual((revision, arm), (0, "right"))
        self.assertGreater(len(path), 2)
        self.assertTrue(0 < path[0][0] < .06)
        np.testing.assert_allclose(path[0][3:], self.start[3:], atol=1e-6)
        np.testing.assert_allclose(path[-1], self.request["waypoints"][-1], atol=1e-6)

    def test_diagnosis_identifies_valid_prefix_and_never_reexecutes(self):
        self.console.preview = Mock(return_value={"ok": False, "index": 2, "reason": "IK failed"})
        result = self.tools.invoke("preview_waypoints", self.request)
        self.assertFalse(result["ok"])
        self.assertEqual(result["actions_executed"], 0)
        self.assertTrue(result["phase"])
        self.assertEqual((result["failed_index"], result["last_valid_index"]), (2, 1))
        diagnosis = self.tools.invoke("diagnose_preview", {"path_id": result["path_id"]})
        self.assertEqual((diagnosis["failed_index"], diagnosis["last_valid_index"]), (2, 1))
        self.console.preview.assert_called_once()
        self.console.preview.return_value["index"] = 0
        failed_first = self.tools.invoke("preview_waypoints", self.request)
        self.assertIsNone(failed_first["last_valid_index"])
        self.assertEqual(self.console.step, 0)

    def test_sweep_rejection_does_not_claim_a_solved_ik_prefix(self):
        groups = [([self.start], False, True), ([self.start], True, False)]
        blocked = Sample(groups, "sweep", "table", 1)
        attempts = Attempts()
        attempts.reject(blocked)
        report = PathHistory().add(blocked, attempts, "preview_manipulation", "right", 0,
                                   (480, 640), b"frozen", None)
        self.assertEqual(report["phase"], "试抬")
        self.assertIsNone(report["last_valid_index"])
        self.assertIsNone(report["last_valid_pose"])

    def test_invalid_poses_are_rejected_before_ik(self):
        self.console.preview = Mock()
        for targets in ([], [[.1, .1]], [[2.5, .1, 1.]], [[.1, .1, 1., 0., 0., 0., 0.]], [[.1, np.nan, 1.]]):
            with self.subTest(waypoints=targets):
                result = self.tools.invoke("preview_waypoints", {"arm": "right", "waypoints": targets})
                self.assertFalse(result["ok"])
        self.console.preview.assert_not_called()

    def test_search_checks_the_whole_chain_and_keeps_the_selected_center_and_via(self):
        self.console.fast.observe.return_value.update(instruction="", detailed_instruction="")
        rim = np.float32([[-.10, -.08], [.10, -.08], [.10, .08], [-.10, .08]])
        view = ShoeView(np.zeros((480, 640)), np.zeros((0, 2)), rim / 3, np.array([.18, -.15]),
                        np.array([0., 1.]), rim, np.zeros((5, 3)))
        mid = [.10, -.06, 1.07]

        def land(transfer, transport, yaw, xy, **_):
            if yaw == 0:
                top = np.r_[xy, 1.04, 1., 0., 0., 0.]
                yield top, top - [0., 0., .04, 0., 0., 0., 0.]

        def solve(rev, arm, path):
            if len(path) > 60 and np.linalg.norm(path[-1][:2]) < 1e-6:
                return {"ok": False, "index": len(path) - 1, "reason": "no IK"}
            return {"ok": True, "joints": [[0.] * 6] * len(path)}

        self.console.preview = Mock(side_effect=solve)
        with patch.object(ShoeView, "from_image", return_value=view), patch.object(ObjectTransfer, "clear"), \
                patch.object(ObjectTransfer, "landing_candidates", land):
            result = self.tools.invoke("search_manipulation", {
                "arm": "right", "item": "shoe", "object_box_px": [[1, 1], [10, 10]],
                "box_rim_px": rim.tolist(), "placement": {"surface": "box"},
                "via_points": [mid], "search_radius_mm": 12, "grasp_pitches_deg": [0, 10]}).state
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["actions_executed"], 0)
        self.assertTrue(all(result["waypoints"].values()))
        self.assertGreater(np.linalg.norm(result["center_xy_m"]), 0.)
        self.assertLessEqual(np.linalg.norm(result["center_xy_m"]), .012)
        plan_id, transfer = self.console.manipulation_plans["right"]
        self.assertEqual(plan_id, result["plan_id"])
        np.testing.assert_allclose(transfer.goal.center, result["center_xy_m"])
        self.assertTrue(any(np.allclose(pt[:3], mid) for pt in transfer.prepared[5][2][0]))
        previous = self.tools.invoke("diagnose_preview", {"path_id": result["rejected_path_id"]})
        self.assertEqual((previous["ok"], previous["phase"]), (False, "撤腕"))
        self.assertEqual(self.console.step, 0)

    def test_search_limits_and_fixed_target_are_respected(self):
        center = np.array([-.03, .081])
        points = np.asarray(list(nearby_centers(center, 13)))
        np.testing.assert_array_equal(points[0], center)
        self.assertLessEqual(np.linalg.norm(points - center, axis=1).max(), .01300001)
        self.console.read = Mock(return_value=({}, (), None))
        self.console.preview = Mock()
        for radius, surface in ((0, "box"), (31, "box"), (8, "table")):
            result = self.tools.invoke("search_manipulation", {
                "arm": "right", "placement": {"surface": surface}, "search_radius_mm": radius}).state
            self.assertFalse(result["ok"])
        self.console.preview.assert_not_called()

    def test_http_path_uses_the_original_head_frame_until_scene_reset(self):
        self.console.preview = Mock(return_value={"ok": False, "index": 1, "reason": "IK failed"})
        result = self.tools.invoke("preview_waypoints", self.request)
        self.assertGreater(self.console.snapshot()["path_version"], 0)
        frozen = self.console.jpeg(0)
        self.publish(1)
        self.assertNotEqual(self.console.jpeg(0), frozen)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.console))
        self.addCleanup(server.server_close)
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        worker.start()
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)

        def get(path):
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/paths{path}", timeout=2) as response:
                return response.read()

        record, = json.loads(get(""))["paths"]
        self.assertEqual(record["id"], result["path_id"])
        self.assertEqual(record["step"], 0)
        self.assertEqual(record["kind"], "ik")
        self.assertEqual((record["failed_index"], record["last_valid_index"]), (1, 0))
        point = record["points"][1]
        self.assertEqual(point["phase"], result["phase"])
        expected = project(np.asarray([point["pose"][:3]]), (480, 640))[0]
        np.testing.assert_allclose(point["uv"], expected, atol=.5)
        self.assertEqual(get(f"/{record['id']}.jpg"), frozen)
        self.console.begin_round()
        self.assertEqual(json.loads(get(""))["paths"], [])
        self.assertEqual(self.console.snapshot()["path_version"], 0)


class ScoreTest(unittest.TestCase):
    def test_episode_fraction_to_points(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "desktop.log"
            for fraction, points in ((0., 0.), (.1, 10.), (1., 100.)):
                detail = {"layout_id": 0, "score": fraction, "success": fraction == 1.}
                log.write_text("RUA_RESULT\t" + json.dumps(detail) + "\n", encoding="utf-8")
                self.assertEqual(read_score(log), {**detail, "score": points})
