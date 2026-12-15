"""Regression checks for the offline X5 audit. Uses only tracked evidence."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


FOLDER = Path(__file__).resolve().parents[1] / "benchmarks" / "robodojo-x5"
spec = importlib.util.spec_from_file_location("audit_layouts", FOLDER / "audit_layouts.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class LayoutAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = audit.geometry()
        cls.cases = cls.result["cases"]
        cls.inputs = audit.read(FOLDER / "layout_cases.json")

    def test_archived_slow_openings(self):
        # Check the three recorded answers, without requesting a fresh model prediction.
        from unittest.mock import patch
        import sys
        loader = importlib.util.spec_from_file_location("check_openings", FOLDER / "check_openings.py")
        module = importlib.util.module_from_spec(loader)
        with patch.dict(sys.modules, {"audit_layouts": audit}):
            loader.loader.exec_module(module)
        folder = FOLDER / "openings-20261214"
        request = audit.read(folder / "request.json")
        self.assertEqual(set(request["context"]), {"operator", "coordinate_frame", "candidate_table_px",
                                                   "official_description_and_scoring", "packing_demonstration"})
        self.assertEqual(request["context"]["packing_demonstration"],
                         audit.read(FOLDER / "packing_demo.json")["guidance"])
        results = module.compare(folder)
        self.assertEqual([row["target"] for row in results], ["box_wall", "car", "hammer"])
        self.assertTrue(all(row["exact"] for row in results))
        self.assertEqual([row["max_rim_error_px"] for row in results], [3.16, 1.41, 1.0])
        self.assertLess(results[0]["to_near_edge_px"], 1)
        self.assertTrue(all(row["inside_margin_px"] > 0 for row in results[1:]))
        for i in range(3):
            record = audit.read(folder / f"seed{i}.json")
            self.assertEqual(record["stats"]["requests"], 1)
            self.assertEqual(record["stats"]["model"], request["model"])
            self.assertEqual(set(record["proposal"]), set(request["schema"]["required"]))

    def test_distance_sign_and_segment_endpoints(self):
        square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        self.assertAlmostEqual(audit.signed_gap(square, square + [4., 5.]), 5.)
        self.assertEqual(audit.signed_gap(square, square + [1., 0.]), 0.)
        self.assertAlmostEqual(audit.signed_gap(square, square + [.8, 0.]), -.2)
        self.assertAlmostEqual(audit.signed_gap(square, [.4, .6]), -.4)
        self.assertAlmostEqual(audit.near_edge_distance([4., 4.], square), 5.)

    def test_projection_uses_table_not_rim_height(self):
        xy = audit.ground(self.result["target_px"], audit.TABLE_Z)
        np.testing.assert_allclose(xy, self.inputs["target_rim_xy_mm"], atol=.03)
        for entry in self.cases[0]["grid"]:
            projected = audit.ground(entry["px"], audit.TABLE_Z)
            np.testing.assert_allclose(projected.mean(0), entry["center"], atol=.03)

    def test_fixed_footprint_and_sensitivity(self):
        expected = [set(), {"hammer", "car", "brush"}, {"hammer"}]
        for case, wanted in zip(self.cases, expected):
            for key in ("target_gap", "table_only_gap", "expanded_gap"):
                self.assertEqual({obj for obj, gap in case[key].items() if gap <= 0}, wanted)
            for obj, gap in case["target_gap"].items():
                self.assertLessEqual(case["expanded_gap"][obj], gap)
                self.assertLessEqual(gap, case["table_only_gap"][obj])

    def test_all_nine_centers_per_seed(self):
        for case, free in zip(self.cases, [6, 0, 3]):
            self.assertEqual(len({tuple(item["center"]) for item in case["grid"]}), 9)
            self.assertEqual(sum(not item["flagged"] for item in case["grid"]), free)
        for item in self.cases[1]["grid"]:
            self.assertTrue({"hammer", "car"}.issubset(item["flagged"]))

    def test_old_grip_centers_are_only_consistent_on_reference(self):
        for obj in self.inputs["height_bounds_mm"]:
            self.assertEqual(self.cases[2]["old_grip_distance"][obj], 0.)
            for case in self.cases[:2]:
                self.assertGreater(case["expanded_grip_distance"][obj], 0.)
                self.assertLessEqual(case["expanded_grip_distance"][obj],
                                     case["old_grip_distance"][obj])

    def test_continuous_region_inclusion_and_negative_control(self):
        points = self.cases[1]["witnesses"]
        for item in points.values():
            self.assertGreater(item["fixed_target"], 0.)
        self.assertGreater(points["hammer"]["region_same_yaw"], 0.)
        self.assertLess(points["brush"]["region_same_yaw"], 0.)
        self.assertGreater(points["car"]["region_any_yaw_bound"], 6.)
        self.assertLess(points["hammer"]["region_any_yaw_bound"], 0.)

        # A smaller footprint cannot support the same any-yaw conclusion.
        poly = np.array(self.inputs["target_rim_xy_mm"])
        smaller = (poly - poly.mean(0)) * .85 + poly.mean(0)
        changed = audit.verify_points(self.inputs["cases"][1], self.inputs["height_bounds_mm"], smaller)
        self.assertLess(changed["car"]["region_any_yaw_bound"], 0.)


if __name__ == "__main__":
    unittest.main()
