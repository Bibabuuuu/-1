"""Local model settings, scoring-axis semantics, search and kinematic diagnostics."""

import json
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from nero_api_planner import OpenAIPlanner
from robodojo_console import Console
from robodojo_landing import (
    X5_REACH_BUFFER, inward_lift, nearby_centers, rim_clearance, x5_base_xy,
    x5_extension_margin, x5_reach_bound,
)
from robodojo_learning import RoboDojoLearning
from robodojo_models import compatible_models, select_settings
from robodojo_paths import Attempts, Sample
from robodojo_shoe import ObjectTransfer, Placement, PreviewBlocked
from robodojo_shoe_vision import (
    TABLE_Z, coordinate_frame, image_axis, outline_plane_z, project, refine_shoe_axis,
    pose_at, shoe_axis_pixels, shoe_footprint, unproject,
)


class OperatorSettingsTest(unittest.TestCase):
    def test_models_are_intersected_with_access_and_effort_is_model_specific(self):
        catalog = compatible_models({"gpt-6.2-sol", "gpt-4.1", "gpt-5.5-pro", "audio", "other"})
        self.assertEqual(set(catalog), {"gpt-4.1", "gpt-6.2-sol", "gpt-5.5-pro"})
        self.assertIsNone(select_settings(catalog, "gpt-4.1", None)[1])
        self.assertEqual(select_settings(catalog, "gpt-5.5-pro", None)[1], "medium")
        self.assertEqual(select_settings(catalog, "gpt-6.2-sol", "max")[1], "max")
        for pair in (("audio", "low"), ("gpt-4.1", "low"), ("gpt-6.2-sol", "none"), ("gpt-5.5-pro", "xhigh")):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                select_settings(catalog, *pair)
        with self.assertRaises(ValueError):
            Console(None, None, None, seed=2, available_models=set())
        fallback = Console(None, None, None, seed=2)
        self.assertFalse(fallback.snapshot()["catalog_verified"])

    def test_x5_default_and_explicit_override(self):
        for ids in (None, {"gpt-6.2-astra", "gpt-6.3-astra", "gpt-6.2-sol"}):
            c = Console(None, None, None, 2, available_models=ids)
            state = c.snapshot()
            self.assertEqual((state["selected_model"], state["selected_effort"]), ("gpt-6.3-astra", "high"))
            self.assertEqual(c.configure_model("gpt-6.3-astra", "low")["effort"], "low")
            self.assertEqual(c.configure_model("gpt-6.3-astra")["effort"], "high")
        c = Console(None, None, None, 2, available_models={"gpt-6.2-sol"})
        self.assertEqual(c.model, "gpt-6.2-sol")

    def test_model_and_depth_are_frozen_together(self):
        console = Console(Mock(), lambda im, **_: b"h", Mock(), 2, available_models={"gpt-4o", "gpt-6.2-sol"})
        console.fast.observe.return_value = {"state": {}, "rgb": {"cam_head": None}}
        console.begin_round()
        console.update_obs({"operator_session": {"step": 0, "limit": 1300, "layout": 0}})
        console.configure_model("gpt-6.2-sol", "high")
        with patch("robodojo_console.threading.Thread") as worker:
            self.assertTrue(console.submit("检查"))
            revision, model, _, effort = worker.call_args.kwargs["args"]
        self.assertEqual((model, effort), ("gpt-6.2-sol", "high"))
        console.configure_model(model, "max")
        self.assertTrue(console.snapshot()["next_model_pending"])
        console.configure_model("gpt-4o")
        with self.assertRaises(ValueError):
            console.configure_model("gpt-6.2-sol", "invalid")
        state = console.snapshot()
        self.assertEqual((state["model"], state["effort"]), ("gpt-6.2-sol", "high"))
        self.assertEqual((state["selected_model"], state["selected_effort"]), ("gpt-4o", None))
        console.api.plan_stage.return_value = ({"landing_px": None}, {})
        console.read = Mock(return_value=({"step": 0}, (), None))
        stage = ObjectTransfer.__new__(ObjectTransfer)
        stage.console, stage.revision, stage.cancel = console, revision, threading.Event()
        stage.rim_pixels, stage.item, stage.goal = np.zeros((4, 2)), "shoe", None
        stage.note = Mock()
        stage.begin_landing_plan()
        stage.background.result(timeout=2)
        kwargs = console.api.plan_stage.call_args.kwargs
        self.assertEqual((kwargs["model"], kwargs["effort"]), (model, effort))
        console.api.run_tools.return_value = {"decision": "done", "reason": "ok"}
        console.run_task(revision, model, "检查", effort)
        self.assertEqual(console.api.run_tools.call_args.kwargs["effort"], "high")

    def test_all_request_types_serialize_reasoning_or_omit_it(self):
        api = OpenAIPlanner("test")
        api._post = Mock(return_value={"status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps({"result": True})}]}]})
        for model, effort in (("gpt-6.3-astra", "high"), ("gpt-6.2-sol", "max"), ("gpt-5.5", "none"), ("gpt-4.1", None)):
            args = dict(model=model, effort=effort, schema={}, instructions="test")
            api.run_tools("test", (), tools=None, check_operator=lambda: None, on_event=Mock(), **args)
            api.plan_stage({}, (), None, lambda: None, **args)
            api.review_run({}, (), **args)
            self.assertEqual(api._post.call_count, 3)
            for call in api._post.call_args_list:
                body = call.args[0]
                self.assertEqual(body["model"], model)
                if effort is None:
                    self.assertNotIn("reasoning", body)
                else:
                    self.assertEqual(body["reasoning"], {"effort": effort})
            api._post.reset_mock()

    def test_review_uses_archived_depth(self):
        review = Mock(return_value=dict(summary="ok", evidence_refs=[1], hypothesis=None, next_test=None, verification=None))
        complete = threading.Event()
        with tempfile.TemporaryDirectory() as directory:
            worker = RoboDojoLearning(directory, review, lambda _, status, msg: complete.set() if status == "reviewed" else None)
            worker.record("sample", dict(instructions="test", end={}, evidence=[{"id": 1}],
                                         model="gpt-6.2-sol", effort="xhigh"), [])
            self.assertTrue(complete.wait(2))
            self.assertEqual(review.call_args.kwargs["effort"], "xhigh")


def oblique_shoe(front):
    # Sample independent ellipses for a sole, an upper and a tongue.
    t = np.arange(48) * (2 * np.pi / 48)
    center = np.array([.24, -.11])
    axes = np.array([front, [-front[1], front[0]]])
    rings = []
    for x, a, b, h in ((0, .09, .034, .010), (0, .084, .028, .003),
                       (.034, .045, .018, .054), (.025, .012, .012, .072)):
        plane = np.column_stack((x + a * np.cos(t), b * np.sin(t))) @ axes
        rings.append(np.column_stack((center + plane, np.full(len(t), TABLE_Z + h))))
    shape = (480, 640)
    plane_z = outline_plane_z(TABLE_Z, .030)
    flat = unproject(project(np.vstack(rings), shape), plane_z, shape)[:, :2]
    return cv2.convexHull(np.float32(flat)).reshape(-1, 2).astype(float), center, plane_z


class ShoeFootprintTest(unittest.TestCase):
    def test_height_projection_reduces_spurious_length_and_width(self):
        for angle, exaggerated in ((50, 0), (140, 1)):
            with self.subTest(angle=angle):
                front = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
                outline, center, plane = oblique_shoe(front)
                snapshot = outline.copy()
                used, fit = shoe_footprint(outline, front, TABLE_Z, plane, center)
                self.assertIsNotNone(fit)
                self.assertGreater(fit["observed_mm"][exaggerated] - fit["padded_mm"][exaggerated], 15)
                np.testing.assert_allclose(fit["padded_mm"], [180, 68], atol=5)
                self.assertTrue(np.all(np.subtract(fit["padded_mm"], fit["estimated_mm"]) >= 5.9))
                self.assertTrue(cv2.isContourConvex(np.float32(used)))
                self.assertGreater(cv2.pointPolygonTest(np.float32(used), tuple(center), True), .02)
                np.testing.assert_array_equal(outline, snapshot)

    def test_reject_unusable_fits_and_keep_plausible_outlines_exactly(self):
        front = np.array([.6, .8])
        outline, center, plane = oblique_shoe(front)
        ordinary = center + .8 * (outline - center)
        implausible = center + 1.7 * (outline - center)
        for original, grasp in ((ordinary, center), (outline[:6], center),
                                (implausible, center), (outline, center + [.25, 0.])):
            with self.subTest(n=len(original), grasp=grasp):
                used, fit = shoe_footprint(original, front, TABLE_Z, plane, grasp)
                self.assertIsNone(fit)
                self.assertIs(used, original)

    def test_only_labeled_table_shoes_use_the_horizontal_fit(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        outline, center, plane = oblique_shoe(np.array([.6, .8]))
        axis = dict(shoe_axis=dict(toe_px=[170, 245], heel_px=[220, 195]))
        view = SimpleNamespace(image=image, footprint=outline, center=center, front=np.array([.6, .8]))
        cases = [({}, False), (dict(item="car"), False), (dict(**axis, object_height_m=.058), False),
                 (dict(**axis, source_height_m=TABLE_Z + .04), False), (axis, True)]
        for kwargs, expected in cases:
            with (self.subTest(kwargs=kwargs),
                  patch.object(ObjectTransfer, "observe", return_value={"rgb": {"cam_head": image}}),
                  patch("robodojo_shoe.ShoeView.from_image", return_value=view),
                  patch("robodojo_shoe.shoe_footprint", wraps=shoe_footprint) as estimate):
                transfer = ObjectTransfer(None, 1, "left", [[160, 180], [230, 260]], [], **kwargs)
                self.assertEqual(estimate.called, expected)
                self.assertEqual(transfer.footprint_fit is not None, expected)
                self.assertIs(transfer.view.center, center)
                if expected:
                    self.assertAlmostEqual(estimate.call_args.args[3], plane)
                    self.assertIsNot(transfer.view.footprint, outline)
                else:
                    self.assertIs(transfer.view.footprint, outline)


class TransferStartTest(unittest.TestCase):
    def setUp(self):
        self.t = t = ObjectTransfer.__new__(ObjectTransfer)
        t.staged, t.item, t.arm, t.revision = True, "shoe", "left", 1
        t.source_z, t.grasp_pitch, t.search_radius_mm = TABLE_Z, 0., 20.
        t.console = SimpleNamespace(check=Mock())
        t.attempts = Attempts()
        t.view = SimpleNamespace(center=np.array([-.27, .12]), rim=np.array([
            [.16, -.11], [.38, -.11], [.38, .05], [.16, .05]]))
        t.goal = Placement("box", np.array([-.15, -.24]), TABLE_Z, None, None, None)
        t.note = Mock()
        self.start = pose_at([-.27, -.04], .855, [1., 0.])
        self.high = self.start.copy()
        self.high[2] = 1.135
        self.upper = self.high.copy()
        self.upper[:2] = t.goal.center
        self.prefix = [([], False, True), ([], True, False)]

    def test_inward_lift_keeps_height_orientation_and_original_fallback(self):
        start, high = self.start.copy(), self.high.copy()
        variants = list(self.t.carry_routes(start, high, 0., "direct", self.upper, None))
        self.assertEqual(len(variants), 2)
        first, target = variants[0]
        np.testing.assert_array_equal(first[2:], high[2:])
        self.assertLess(first[1], start[1])
        self.assertGreater(x5_extension_margin("left", first[None, :3], np.array([0., 0., -1.]))[0], .010)
        np.testing.assert_array_equal(high, self.high)
        np.testing.assert_array_equal(start, self.start)
        self.assertIs(target, self.upper)
        self.assertIs(variants[1][0], high)
        self.assertIs(inward_lift("left", high, start), start)
        easy = high.copy()
        easy[1] = -.25
        self.assertIs(inward_lift("left", start, easy), easy)

    def test_near_side_preserves_descending_bridge_explicit_via_and_non_shoe_routes(self):
        t = self.t
        for entry in ("late_lift", "descending"):
            paths = list(t.carry_routes(self.start, self.high, 1.076, entry, self.upper, None))
            self.assertEqual(len(paths), 2)
            self.assertLess(paths[0][1][1], -.11)
            self.assertGreater(paths[1][1][1], .05)
            self.assertEqual(paths[0][0][2], self.start[2])
            self.assertIs(paths[0][-1], self.upper)
            if entry == "descending":
                self.assertEqual(paths[0][2][2], 1.076)
                self.assertEqual(paths[0][3][2], 1.076)
        via = self.start + [.025, 0., .02, 0., 0., 0., 0.]
        fixed, = t.carry_routes(self.start, self.high, 0., "via", self.upper, [via])
        self.assertIs(fixed[0], via)
        t.item = "car"
        normal, = t.carry_routes(self.start, self.high, 0., "direct", self.upper, None)
        self.assertIs(normal[0], self.high)

    def test_reach_bound_includes_wrist_offset_and_never_assumes_forward_elbow(self):
        # The sum of link lengths is an outer bound even if every joint is straight.
        radius = .020 + .264 + np.hypot(.245, .056) + np.hypot(.06775, .0005)
        for arm in ("left", "right"):
            base = np.r_[x5_base_xy(arm), TABLE_Z + .1005]
            axis = np.array([0., 1., 0.])
            p = base + (radius + .02895) * axis
            points = np.array([p, p + .002 * axis, p + .030 * axis])
            bounds = x5_reach_bound(arm, points, axis)
            np.testing.assert_allclose(bounds, [0., -.002, -.030], atol=1.e-10)
            self.assertGreater(bounds[1], -X5_REACH_BUFFER)
            self.assertLess(bounds[2], -X5_REACH_BUFFER)
            self.assertLess(x5_reach_bound(arm, p, -axis), -X5_REACH_BUFFER)

    def test_skip_only_the_outside_part_of_a_landing_neighborhood(self):
        t = self.t
        t.payload = np.zeros((2, 3))
        # The first center is 16 mm beyond the outer bound. A 10 mm
        # translation must still be checked by the real solver.
        radius = .020 + .264 + np.hypot(.245, .056) + np.hypot(.06775, .0005)
        top = np.array([-.30, -.45 + radius + .02895 + .016, TABLE_Z + .1005,
                        np.sqrt(.5), 0., 0., np.sqrt(.5)])
        route = (top, top[2], "side", 0., True, set())
        points = top[:2] + [[0., 0.], [0., -.010], [0., -.020]]
        normals, *_ = rim_clearance(t.view.rim, t.view.rim / 4, points[0], 0.)
        landings = [(top, top - [0., 0., dz, 0., 0., 0., 0.]) for dz in (.02, .03)]
        t.landing_candidates = Mock(return_value=landings)
        skipped = Mock()
        choices = [r for gen in t.ranked_insertions(route, 0., points, normals, .055, skipped)
                   for _, r in gen]
        self.assertEqual(len(choices), 4)
        self.assertEqual(skipped.call_args.args[0], 1)
        self.assertAlmostEqual(skipped.call_args.args[1], -.016)
        for row in choices:
            self.assertGreaterEqual(t.upper_reach(row[-1][1]), -X5_REACH_BUFFER)
        # Explicit via requests bypass this optimization.
        self.assertEqual(sum(1 for g in t.ranked_insertions(route, 0., points, normals, .055)
                             for _ in g), 6)

    def test_an_overlong_preview_does_not_rule_out_a_shorter_descent(self):
        t = self.t
        high = self.start.copy()
        high[2] += .012
        rejected = set()
        t.placement_routes = Mock(return_value=[
            (high, 0., "direct", 0., True, rejected,
             (0., self.upper, self.upper - [0., 0., dz, 0., 0., 0., 0.], self.upper[:2]))
            for dz in (.12, .04)])
        t.preview = Mock(side_effect=[PreviewBlocked("点数超限"), "shorter solved"])
        result = t.route_to_placement(self.start, high, self.start, self.prefix)
        self.assertEqual(result[-1], "shorter solved")
        self.assertFalse(rejected)

    def mock_routes(self, start, shifts):
        def options(*_):
            for x, z in shifts:
                upper = self.upper.copy()
                upper[0] += x
                release = upper.copy()
                release[2] -= z
                yield start, start[2], "direct", 0., True, set(), (0., upper, release, upper[:2])
        self.t.placement_routes = options

    def test_identical_failed_start_is_skipped_only_within_this_grasp(self):
        # Two destinations share an exact first segment. Different targets after it
        # cannot change the same failure before the first turn.
        t = self.t
        rise = self.start.copy()
        rise[2] += .01
        self.mock_routes(rise, [(0., .04), (.01, .04)])
        t.preview = Mock(side_effect=PreviewBlocked("起步", 1, inverse_kinematics=True))
        for count in (1, 2):
            with self.assertRaises(PreviewBlocked):
                t.route_to_placement(self.start, rise, self.start, self.prefix)
            self.assertEqual(t.preview.call_count, count)
            self.assertEqual(t.attempts.filtered["start"], count)

    def test_a_later_ik_failure_does_not_reject_a_shared_start(self):
        t = self.t
        rise = self.start.copy()
        rise[2] += .01
        self.mock_routes(rise, [(0., .04), (.01, .04)])
        t.preview = Mock(side_effect=[PreviewBlocked("转运", 3, inverse_kinematics=True), "solved"])
        result = t.route_to_placement(self.start, rise, self.start, self.prefix)
        self.assertEqual(result[-1], "solved")
        self.assertEqual(t.preview.call_count, 2)
        self.assertEqual(t.attempts.filtered["start"], 0)

    def test_static_screen_must_not_hide_a_reachable_but_colliding_landing(self):
        t = self.t
        unreachable = self.upper.copy()
        unreachable[0] += .90
        upper = self.upper
        t.placement_routes = Mock(return_value=[
            (self.high, 0., "direct", 0., True, set(), (0., p, p - [0., 0., .05, 0., 0., 0., 0.], p[:2]))
            for p in (unreachable, upper)])
        t.placement_width = Mock(return_value=.05)
        t.clear = Mock(side_effect=PreviewBlocked("下探扫掠", 0))
        with self.assertRaises(PreviewBlocked):
            t.route_to_placement(self.start, self.high, self.start, self.prefix)
        sample = t.attempts.failed
        self.assertEqual(sample.kind, "sweep")
        self.assertEqual(sample.unpack()[sample.index][0], "下探")
        self.assertEqual(t.attempts.counts["constraints"], 1)
        self.assertEqual(t.attempts.counts["sweep"], 1)

    def test_landing_ik_may_change_with_another_entrance(self):
        t = self.t
        self.mock_routes(self.high, [(0., .04)])
        rejected = []

        def preview(groups):
            if not rejected:
                rejected.append(groups)
                index = sum(len(seq) for seq, _, _ in groups[:3])
                raise PreviewBlocked("下探逆解", index, inverse_kinematics=True)
            return "next branch solved"

        t.preview = preview
        result = t.route_to_placement(self.start, self.high, self.start, self.prefix)
        self.assertEqual(result[-1], "next branch solved")
        np.testing.assert_allclose(result[-2][3][0], rejected[0][3][0])
        self.assertNotEqual(result[-2][2][0][0][1], rejected[0][2][0][0][1])

    def test_distant_target_has_a_visible_constraint_point_without_any_ik_claim(self):
        self.upper[:2] = [.35, .09]
        t = self.t
        self.mock_routes(self.high, [(0., .04), (-.01, .04)])
        t.preview = Mock()
        with self.assertRaisesRegex(PreviewBlocked, "伸展上限"):
            t.route_to_placement(self.start, self.high, self.start, self.prefix)
        t.preview.assert_not_called()
        sample = t.attempts.failed
        self.assertEqual(sample.kind, "constraints")
        name, pose = sample.unpack()[sample.index]
        self.assertEqual(name, "转运")
        self.assertAlmostEqual(pose[0], .34)
        self.assertAlmostEqual(pose[2], self.upper[2])
        before = t.attempts.failed
        t.attempts.reject(Sample(self.prefix, "ik", "后续另一种抓姿不可达", 0))
        self.assertIs(t.attempts.failed, before)


class PlacementRefinementTest(unittest.TestCase):
    def test_shoe_axis_is_from_toe_to_heel(self):
        shape = (480, 640)
        rect = [[200, 100], [400, 300]]
        labels = {"heel_px": [390, 185], "toe_px": [260, 185]}
        pixels = shoe_axis_pixels(labels, rect, shape)
        self.assertEqual(coordinate_frame()["shoe_axis"], "toe_to_heel")
        np.testing.assert_allclose(image_axis(pixels, .795, shape), [1., 0.], atol=1e-8)
        for invalid in ({}, {**labels, "toe_px": [190, 120]}, {**labels, "heel_px": labels["toe_px"]}):
            with self.assertRaises(ValueError):
                shoe_axis_pixels(invalid, rect, shape)

    def test_shoe_outline_and_unequal_landmark_heights_agree(self):
        shape = (480, 640)
        # A heel and a lower toe cap viewed obliquely on the right side of the table.
        center = np.array([.35, -.105])
        forward, side = np.array([.2, -np.sqrt(.96)]), np.array([np.sqrt(.96), .2])
        pixels = project(np.vstack((np.r_[center - .06 * forward, TABLE_Z + .02],
                                    np.r_[center + .06 * forward, TABLE_Z + .055])), shape)
        hull = np.array([center + x*forward + y*side for x, y in
                         [(-.075, -.028), (.075, -.028), (.075, .028), (-.075, .028)]])
        raw = image_axis(pixels, TABLE_Z + .03, shape)
        axis, info = refine_shoe_axis(pixels, raw, hull, TABLE_Z, shape)
        self.assertGreater(abs(info["applied_deg"]), 8.)
        np.testing.assert_allclose(axis, forward, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(axis), 1., atol=1e-9)

    def test_unreliable_outline_or_short_marks_preserve_signed_input(self):
        shape = (480, 640)
        pts = np.array([[476, 211], [516, 251]])
        wide = np.array([[-.07, -.025], [.07, -.025], [.07, .025], [-.07, .025]])
        square = np.array([[-.05, -.05], [.05, -.05], [.05, .05], [-.05, .05]])
        for labels, hull in ((pts, square), (pts, wide), (pts[::-1], wide), (pts, np.zeros((3, 2))),
                             (np.array([[475, 211], [480, 216]]), wide[:, ::-1])):
            raw = image_axis(labels, TABLE_Z + .03, shape)
            axis, info = refine_shoe_axis(labels, raw, hull, TABLE_Z, shape)
            self.assertEqual(info["applied_deg"], 0.)
            np.testing.assert_array_equal(axis, raw)

    def test_refine_toward_off_center_clearance_and_keep_one_mm_neighborhood(self):
        center = np.array([.017, -.019])
        rim = np.array([[-.10, -.08], [.10, -.08], [.10, .08], [-.10, .08]])
        footprint = rim * .5
        axes, _, slack = rim_clearance(rim, footprint, center, 0.)
        for radius in (.6, 1., 3.5, 13., 25., 30.):
            points = np.array(list(nearby_centers(center, radius, normals=axes, clearance=slack)))
            offsets = (points - center) * 1000.
            np.testing.assert_array_equal(points[0], center)
            self.assertLessEqual(np.linalg.norm(offsets, axis=1).max(), radius + 1e-6)
            self.assertEqual(len(points), len(np.unique(offsets.round(5), axis=0)))
            if radius >= 1:
                for direction in ([1,0], [-1,0], [0,1], [0,-1]):
                    self.assertTrue(np.any(np.all(np.isclose(offsets, direction), axis=1)))
            if radius == 30:
                self.assertTrue(np.min(np.linalg.norm(points, axis=1)) < .002)
        self.assertEqual(len(list(nearby_centers(center, 0))), 1)

    def test_free_wrist_reach_changes_with_height_and_orientation(self):
        # Synthetic vertical link6 on the right side. Only the ranking uses this estimate.
        p = np.array([[.3, -.05, 1.10], [.3, -.05, 1.06]])
        downward = x5_extension_margin("right", p, np.array([0., 0., -1.]))
        self.assertGreater(downward[1], downward[0])
        self.assertTrue((x5_extension_margin("right", p, np.array([0., 1., 0.])) > downward).all())
        p[:, 0] = -.3
        np.testing.assert_allclose(x5_extension_margin("left", p, np.array([0., 0., -1.])), downward)

    def test_discontinuous_joint_commands_do_not_count_as_a_solved_motion(self):
        m = ObjectTransfer.__new__(ObjectTransfer)
        m.console = SimpleNamespace(limit=1300, step=0, preview=Mock(return_value={
            "ok": True, "joints": [[0.] * 6, [0., 0., 2*np.pi, 0., 0., 0.]]}))
        m.revision, m.arm, m.staged = 0, "right", True
        m.clear = Mock()
        with self.assertRaisesRegex(PreviewBlocked, "跳变") as failure:
            m.check_groups([([np.zeros(7)] * 2, False, True)])
        self.assertEqual(failure.exception.waypoint_index, 1)
        self.assertTrue(failure.exception.inverse_kinematics)
