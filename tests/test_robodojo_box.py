"""Regression checks for the simulated X5 empty-box tools, without a simulator."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import unittest

import cv2
import numpy as np

import robodojo_box as move
from robodojo_box_geometry import BoxSweep, Obstacle, carried, obstacles
from robodojo_box_vision import Box, calibrate_source, measure_rim, target_region
from robodojo_console import Console
from robodojo_shoe import ObjectTransfer, OBJECT_HEIGHTS
from robodojo_shoe_vision import TABLE_Z, project


DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "robodojo-x5"
CASES = json.loads((DATA / "layout_cases.json").read_bytes())["cases"]
SHAPE = (480, 640, 3)
SRC = Box.from_pixels(CASES[2]["rim"], SHAPE)
DST = Box(np.array([.0, -.105]), 0., SRC.size)


def lines(box, height=0.):
    """Synthetic edge observations test the measurement logic, not contact physics."""
    img = np.zeros(SHAPE, dtype=np.uint8)
    cv2.polylines(img, [np.rint(box.image(SHAPE, height)).astype(np.int32)], True, (255,)*3, 1)
    return img


def labels(index):
    case = CASES[index]
    return {k: case["brush" if k == "electric_toothbrush" else k] for k in OBJECT_HEIGHTS}


def request(index):
    return dict(arm="right", empty_box=True, obstacles_px=labels(index),
                box_rim_px=CASES[index]["rim"], wall_grasp_px=[326, 220],
                target_center_px=project(np.array([[0., -.105, TABLE_Z]]), SHAPE)[0].tolist())


def console():
    raw = (DATA / "states.jsonl").read_bytes().splitlines()
    state = json.loads(raw[0])
    obs = dict(state=state, rgb={"cam_head": lines(SRC)}, instruction="", detailed_instruction="")
    sensor = SimpleNamespace(observe=lambda: obs, action=lambda **kw: kw)
    c = Console(sensor, None, None, 2)
    c.active = True
    c.resetting = False
    c.available = lambda: True
    c.frames = (b"head",)
    c.preview = Mock(side_effect=AssertionError("Unexpected IK request"))
    return c


class BoxGeometryTest(unittest.TestCase):
    def test_shared_region_reproduces_all_free_target_inputs(self):
        for seed in range(3):
            data = json.loads((DATA / f"box-previews-20261214/region-{seed}.json").read_bytes())
            actual = target_region(SHAPE)
            for key, value in data["context"]["target_region"].items():
                np.testing.assert_allclose(actual[key], value, atol=1e-10, rtol=0)
            self.assertNotIn("target_center_px", data["context"])

    def test_box_order_contact_and_target_height(self):
        swapped = Box.from_pixels(CASES[2]["rim"][::-1], SHAPE)
        np.testing.assert_allclose(swapped.rim, SRC.rim)
        self.assertLess(abs(swapped.grip_offset([326, 220], SHAPE)), .05)
        np.testing.assert_allclose(swapped.at(request(2)["target_center_px"], 0, SHAPE).center, DST.center)
        for point in ([252, 220], [303, 155], [302, 279], [0., float("nan")]):
            with self.assertRaises(ValueError):
                swapped.grip_offset(point, SHAPE)
        with self.assertRaises(ValueError):
            Box.from_pixels([[200, 140]]*4, SHAPE)

    def test_rim_must_be_visible_past_either_wrist(self):
        from robodojo_shoe_vision import HEAD, RIM_Z
        middle = (HEAD + np.r_[DST.center, RIM_Z]) / 2
        blocking = middle[None, :]
        clear = blocking + [.3, 0., 0.]
        size = np.array([.083])
        self.assertEqual(move.visible_rim_samples(DST, (clear, clear), size), [32]*4)
        for ends in ((blocking, clear), (clear, blocking)):
            with self.assertRaisesRegex(ValueError, "遮挡"):
                move.visible_rim_samples(DST, ends, size)
        # A sphere beyond the rim cannot occlude it.
        self.assertEqual(move.visible_rim_samples(DST, (HEAD + 3*(blocking - HEAD),), size), [32]*4)

    def test_visible_edges_correct_the_annotated_depth_before_clamping(self):
        estimate = Box(DST.center, DST.yaw, DST.size - [0., .006])
        # A solid projected face has one boundary per side. Render subpixel
        # corners before downsampling, without a second border from a stroke.
        image = np.zeros((SHAPE[0]*8, SHAPE[1]*8, 3), np.uint8)
        cv2.fillConvexPoly(image, np.rint(DST.image(SHAPE)*8).astype(np.int32), (255,)*3)
        image = cv2.resize(image, (SHAPE[1], SHAPE[0]), interpolation=cv2.INTER_AREA)
        fitted, _ = calibrate_source(image, estimate)
        self.assertLess(abs(fitted.size[1] - DST.size[1]), .004)
        shifted = Box(DST.center + [.011, 0], DST.yaw, DST.size)
        with self.assertRaises(ValueError):
            move.verify_image(SimpleNamespace(target=fitted, tolerance=.006), lines(shifted), "lower")

    def test_full_resolution_gradient_refines_slope_without_recentering(self):
        from robodojo_box_vision import gradient_line
        # Contrast runs from dark to light upwards, at y=40.5. The desired
        # box location is not used to choose the location of this step edge.
        side = np.array([100., 0.])
        img = np.zeros((88, 140), np.uint8)
        img[:41, :] = 175
        sloped = np.array([[20., 38.], [110., 43.]])
        out = gradient_line(img, sloped, side)
        np.testing.assert_allclose(out[:, 1], [40.5]*2, atol=.25)
        offset = np.array([[20., 39.], [110., 39.]])
        np.testing.assert_allclose(gradient_line(img, offset, side), offset)
        np.testing.assert_allclose(gradient_line(255-img, sloped, side), sloped)
        img[:, :85] = 0
        np.testing.assert_allclose(gradient_line(img, sloped, side), sloped)

    def test_occluded_pieces_require_real_collinear_support(self):
        from robodojo_box_vision import joined_fragments

        def pair(x1, x2, y=0., reverse=False):
            segments = np.array([[[0., 0.], [x1, 0.]], [[100.-x2, y], [100., y]]])
            if reverse:
                segments[1] = segments[1, ::-1]
            return joined_fragments(segments, np.ones(2, bool), np.sort(segments[:, :, 0]), 100.,
                                    np.zeros(2), np.array([1., 0.]))

        self.assertIsNotNone(pair(15, 13))
        self.assertIsNone(pair(11, 11))  # A long hidden gap is not visible support.
        self.assertIsNone(pair(15, 13, reverse=True))
        self.assertIsNone(pair(15, 13, y=15))

    def test_motion_gate_catches_displaced_rim_in_each_direction(self):
        plan = SimpleNamespace(source=DST, target=DST, tolerance=.006)
        for stage, z in (("close", 0.), ("carry", move.LIFT)):
            move.verify_image(plan, lines(DST, z), stage)
            for delta in ([.011, 0.], [-.011, 0.], [0., .011], [0., -.011]):
                with self.subTest(stage=stage, delta=delta):
                    moved = Box(DST.center + delta, DST.yaw, DST.size)
                    with self.assertRaises(ValueError):
                        move.verify_image(plan, lines(moved, z), stage)

    def test_second_fit_cannot_excuse_a_bad_first_fit_or_leave_the_plan(self):
        from unittest.mock import patch
        shifted = Box(DST.center + [.009, 0], DST.yaw, DST.size)
        plan = SimpleNamespace(target=DST, tolerance=.006)
        for first, second, count in [(shifted, DST, 1), (DST, shifted, 2)]:
            with patch.object(move, "measure_rim", side_effect=[(first, {}), (second, {})]) as measure:
                with self.assertRaisesRegex(ValueError, "角点偏移"):
                    move.verify_image(plan, lines(DST), "carry")
                self.assertEqual(measure.call_count, count)
                if count == 2:
                    self.assertIs(measure.call_args.args[1], first)
                    self.assertLess(measure.call_args.kwargs["proximity"], 1.)

    def test_image_drives_confirmation(self):
        box, report = measure_rim(lines(DST), DST)
        self.assertLess(np.linalg.norm(box.center - DST.center), .005)
        self.assertGreaterEqual(report["edge_count"], 3)
        for img, target, lift in [(lines(SRC), DST, 0.), (lines(SRC), SRC, move.LIFT),
                                  (np.zeros(SHAPE, np.uint8), SRC, 0.)]:
            with self.assertRaises(ValueError):
                measure_rim(img, target, lift)

    def test_full_obstacle_list_and_unknown_held_arm(self):
        c = console()
        for n, expected in [(1, ("car", "hammer", "electric_toothbrush")), (2, ("hammer",))]:
            c.fast.observe()["rgb"]["cam_head"] = lines(Box.from_pixels(CASES[n]["rim"], SHAPE))
            args = request(n)
            args["wall_grasp_px"] = [481, 223] if n == 1 else [326, 220]
            result = c.tools(0).invoke("preview_box_move", args).state
            self.assertFalse(result["ok"])
            for name in expected:
                self.assertIn(name, result["reason"])
        c.fast.observe()["state"]["left_gripper_width_m"] = [.014]
        with self.assertRaisesRegex(ValueError, "静止臂"):
            move.preview(c, 0, **request(2))
        c.preview.assert_not_called()

    def test_unconfirmed_hold_target_is_not_inferred_from_width(self):
        c = console()
        c.fast.observe()["state"]["left_gripper_width_m"] = [.014]
        c.fast.observe()["state"]["left_ee_joint_state"] = [.10]
        other = c.held_objects["left"] = SimpleNamespace(item="hammer", stage="lifted")
        for target in (None, float("nan"), .2):
            other.grip_command = target
            with self.assertRaisesRegex(ValueError, "夹持指令"):
                move.preview(c, 0, **request(2))
        c.preview.assert_not_called()

    def test_missing_inputs_and_nonempty_rejected_before_ik(self):
        c = console()
        for field, value in (("empty_box", False), ("empty_box", "true"), ("obstacles_px", {}),
                             ("obstacles_px", {**labels(2), "car": [[1, 1]]*3}),
                             ("wall_grasp_px", [259, 154]), ("target_yaw_deg", 45)):
            result = c.tools(0).invoke("preview_box_move", {**request(2), field: value}).state
            self.assertFalse(result["ok"])
        c.preview.assert_not_called()
        self.assertIsNone(c.box_plan)

    def test_straight_sweep_and_turn_clearance(self):
        box = Box.from_pixels(CASES[0]["rim"], SHAPE)
        t = np.linspace(0, 1, 101)
        heights = np.minimum(np.minimum(t, 1-t)*10, 1)*move.LIFT
        items = obstacles(labels(0), SHAPE)
        # The final site alone is free, but the diagonal sweeps by the shoe.
        direct = BoxSweep(box, DST, t, heights)
        shoe = next(o for o in items if o.name == "shoe")
        self.assertGreater(direct.gaps(shoe, False)[-1], .006)
        with self.assertRaisesRegex(ValueError, "shoe"):
            direct.check(items)
        bent = BoxSweep(box, DST, t, heights, np.array([-.022, -.047]))
        self.assertGreater(bent.check(items)["shoe"], 6.)

    def test_uncertain_silhouettes_close_the_gap(self):
        path = BoxSweep(DST, DST, np.ones(1), np.zeros(1))
        self.assertGreater(path.check(obstacles(labels(0), SHAPE))["shoe"], 6)
        with self.assertRaisesRegex(ValueError, "落箱区.*shoe"):
            path.check(obstacles(labels(0), SHAPE, pad_px=move.OUTLINE_PAD_PX))

    def test_flap_and_held_object_block_above_rim(self):
        sweep = BoxSweep(DST, DST, np.zeros(1), np.zeros(1))
        outer = np.array([[.105, -.12], [.125, -.12], [.125, -.08], [.105, -.08]])
        body = Obstacle("held_hammer", outer, TABLE_Z + .12, TABLE_Z + .16)
        self.assertGreater(sweep.gaps(body, False)[0], 0.)
        with self.assertRaisesRegex(ValueError, "held_hammer"):
            sweep.check([body])
        # The fixed hand has no permission to touch the flap.
        with self.assertRaisesRegex(ValueError, "fixed"):
            sweep.arm_clearance(np.array([[[.114, -.105, TABLE_Z+.14]]]), np.array([.01]),
                                np.array([True]), "fixed")

    def test_held_payload_uses_current_pose(self):
        p = np.array([-.25, -.21, .90, 1., 0., 0., 0.])
        fixture = SimpleNamespace(item="hammer", stage="lifted", object_height=.04, prepared=[p],
                                  payload=np.array([[0., 0., 0.], [.05, 0., 0.], [.05, .02, 0.]]))
        item = carried(fixture, p)
        self.assertAlmostEqual(item.bottom, .90)
        self.assertLess(item.xy[:, 0].max(), -.19)
        fixture.stage = "observation_required"
        with self.assertRaises(ValueError):
            carried(fixture, p)


class ScriptedFeedback:
    """Idealized readbacks for protocol tests, with optional fault injection."""
    def __init__(self, c):
        self.c = c
        self.sent = []
        self.inject = lambda phase, obs: None
        obs = c.fast.observe()
        self.frames = {phase: lines(SRC if phase in ("approach", "close", "lift") else DST,
                                    move.LIFT if phase in ("lift", "carry") else 0.) for phase in move.PHASES}
        moving, fixed = (move.Arm.read(obs, name) for name in ("right", "left"))
        groups, ts, hs = move.route(moving, SRC, DST, .04, None)
        idx, _, _, self.widths, cmd, phases = move.schedule(groups, ts, hs)
        c.box_plan = move.BoxPlan(moving, fixed, None, SRC, DST, np.vstack(groups)[idx],
                                  np.zeros((len(idx), 6)), cmd, phases, 0, 0, 0, 0, .006, token="ticket")
        c.exchange = self.exchange

    def exchange(self, order, timeout):
        c = self.c
        plan = c.box_plan
        i = len(self.sent)
        self.sent.append(order.command)
        obs = c.fast.observe()
        phase = plan.phases[i]
        obs["state"]["right_ee_pose"] = plan.poses[i].tolist()
        obs["state"]["right_gripper_width_m"] = [float(self.widths[i])]
        obs["rgb"]["cam_head"] = self.frames[phase]
        c.step += 1
        c.preview_version += 1
        self.inject(phase, obs)
        return obs


class ArchivedBoxProtocolTest(unittest.TestCase):
    """Use the real offline path as input, and simulate only feedback on an isolated console."""

    def test_recorded_free_target_paths(self):
        import sys
        from unittest.mock import patch
        base = DATA.parents[1] / "pack-results/robodojo-official"
        root = base / "upstream/RoboDojo"
        if (not (root / "third_party/curobo/robot/x5_v2/X5A.urdf").is_file()
                or not (base / "console-logs/four-items-20261213/frames/0104.jpg").is_file()
                or not (base / "console-logs" / CASES[0]["frame"]).is_file()):
            self.skipTest("requires local X5 resources and archived head images")
        with patch.object(sys, "path", [str(DATA), str(root), str(root / "XPolicyLab"), *sys.path]):
            from check_box_move import snapshot
            from robodojo_policy.rua_arx_x5.model import ArxX5FastLayer
        for seed in (0, 2):
            with self.subTest(seed=seed):
                archive = json.loads((DATA / f"box-previews-20261214/region-{seed}.json").read_bytes())
                req = archive["calls"][-1]["arguments"]
                snapshot_c, _ = snapshot(base / "console-logs", base / "upstream/RoboDojo", seed, seed == 2)
                preflight = snapshot_c.tools(0).invoke("preview_box_move", req).state
                self.assertTrue(preflight["ok"], preflight.get("reason"))
                self.assertEqual(preflight["predicted_visible_of_32"], [32]*4)
                plan = snapshot_c.box_plan
                c = console()
                c.held_objects = snapshot_c.held_objects.copy()
                c.fast = ArxX5FastLayer("ee")
                c.box_plan, c.step, c.preview_version = plan, plan.step, plan.frame

                def observe(state, image):
                    # Only the head is used for the synthetic rim measurement.
                    blank = np.zeros((4, 4, 3), np.uint8)
                    views = {"cam_head": image, "cam_left_wrist": blank, "cam_right_wrist": blank}
                    widths = {arm: state[arm+"_gripper_width_m"][0] for arm in ("left", "right")}
                    c.fast.update_obs({"state": state, "vision": {k: {"color": v} for k, v in views.items()},
                                       "operator_session": {"gripper_width_m": widths}})
                    return c.fast.observe()

                initial = snapshot_c.fast.observe()
                observe(initial["state"], initial["rgb"]["cam_head"])
                commands = []
                fixed, arm = plan.fixed.name, plan.arm.name
                if seed == 2:
                    self.assertLess(plan.fixed.command, c.fast.observe()["state"]["left_ee_joint_state"][0])
                frames = {p: lines(plan.source if p in ("approach", "close", "lift") else plan.target,
                                   move.LIFT if p in ("lift", "carry") else 0.) for p in move.PHASES}

                def feedback(order, timeout):
                    i = len(commands)
                    cmd = order.command
                    commands.append(cmd)
                    self.assertEqual(cmd.keys(), c.fast.joint_schema.keys())
                    self.assertEqual(cmd[fixed+"_arm_joint_state"], plan.fixed.joints.tolist())
                    self.assertEqual(cmd[fixed+"_ee_joint_state"], [plan.fixed.command])
                    self.assertEqual(cmd[arm+"_arm_joint_state"], plan.joints[i].tolist())
                    state = c.fast.observe()["state"]
                    state[arm+"_arm_joint_state"] = cmd[arm+"_arm_joint_state"]
                    state[arm+"_ee_pose"] = plan.poses[i].tolist()
                    opening, = cmd[arm+"_ee_joint_state"]
                    self.assertEqual(opening, plan.commands[i])
                    width = {0.: move.WALL_GAP, 1.: move.X5_MAX_GAP_M}.get(opening, move.OPEN)
                    state[arm+"_gripper_width_m"] = [width]
                    c.step += 1
                    c.preview_version += 1
                    return observe(state, frames[plan.phases[i]])

                c.exchange = feedback
                for stage, expected in (("previewed", "lifted"), ("lifted", "done")):
                    result = c.tools(0).invoke("execute_box_move", {"plan_id": plan.token, "stage": stage}).state
                    self.assertTrue(result["ok"], result.get("reason"))
                    self.assertEqual(result["stage"], expected)
                self.assertEqual(len(commands), preflight["total_steps"])
                self.assertEqual(len(commands), sum(preflight["steps"].values()))
                self.assertEqual(snapshot_c.step, archive["context"]["observation"]["step"])


class BoxProtocolTest(unittest.TestCase):
    def setUp(self):
        self.c = console()
        self.feedback = ScriptedFeedback(self.c)
        self.tools = self.c.tools(0)
        self.plan = self.c.box_plan

    def execute(self, stage="previewed", token="ticket"):
        return self.tools.invoke("execute_box_move", {"plan_id": token, "stage": stage}).state

    def test_two_stage_move_preserves_other_arm_and_refreshes_rim(self):
        self.c.manipulation_plans["left"] = ("old", object())
        first = self.execute()
        self.assertTrue(first["ok"], first)
        self.assertEqual(first["stage"], "lifted")
        self.assertEqual(self.c.step, sum(self.plan.segments()[k] for k in ("approach", "close", "lift")))
        self.assertEqual(self.c.manipulation_plans, {})
        self.assertTrue(self.c.box_locked)
        self.assertFalse(self.execute()["ok"])
        result = self.execute("lifted")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["stage"], "done")
        np.testing.assert_allclose(result["measurement"]["center_xy_m"], DST.center, atol=.005)
        self.assertFalse(self.c.box_locked)
        self.assertFalse(self.execute("lifted")["ok"])
        self.assertEqual(self.c.step, len(self.plan.commands))
        for command in self.feedback.sent:
            np.testing.assert_allclose(command["arm_targets"]["left"], self.plan.fixed.joints)
            self.assertEqual(command["gripper_targets"]["left"], self.plan.fixed.command)

    def test_stale_or_wrong_ticket_and_budget(self):
        self.assertFalse(self.execute(token="old")["ok"])
        self.assertFalse(self.execute("lifted")["ok"])
        self.c.limit = len(self.plan.commands)-1
        self.assertFalse(self.execute()["ok"])
        self.c.limit = 1300
        for attr in ("step", "preview_version", "scene_version"):
            setattr(self.c, attr, 1)
            self.assertFalse(self.execute()["ok"])
            setattr(self.c, attr, 0)
        self.assertEqual(self.feedback.sent, [])

    def test_halt_on_width_loss_before_lift(self):
        def inject(phase, obs):
            if phase == "close":
                obs["state"]["right_gripper_width_m"] = [.0008]
        self.feedback.inject = inject
        answer = self.execute()
        self.assertFalse(answer["ok"])
        self.assertIn("持箱开度", answer["reason"])
        self.assertEqual(self.plan.stage, "halted")
        self.assertEqual(self.plan.phases[self.c.step], "lift")
        count = len(self.feedback.sent)
        self.assertFalse(self.tools.invoke("set_gripper", {"arm": "right", "opening": 1.}).state["ok"])
        self.assertFalse(self.execute("lifted")["ok"])
        self.assertEqual(len(self.feedback.sent), count)
        self.c.begin_round()
        self.assertFalse(self.c.box_locked)

    def test_other_arm_motion_and_gripper_drift(self):
        for name, value in [("left_gripper_width_m", [.05]), ("left_arm_joint_state", [.1]*6)]:
            c = console()
            sensor = ScriptedFeedback(c)
            sensor.inject = lambda phase, obs: obs["state"].update({name: value})
            with self.assertRaisesRegex(ValueError, "静止臂"):
                move.execute(c, 0, "ticket", "previewed")
            self.assertEqual(c.step, 1)

    def test_unchanged_image_prevents_transfer(self):
        self.feedback.frames["lift"] = self.feedback.frames["approach"]
        self.assertFalse(self.execute()["ok"])
        self.assertEqual(self.plan.phases[self.c.step], "carry")

    def test_failed_support_check_never_commands_release(self):
        self.feedback.frames["lower"] = self.feedback.frames["carry"]
        self.assertTrue(self.execute()["ok"])
        self.assertFalse(self.execute("lifted")["ok"])
        self.assertEqual(self.plan.phases[self.c.step], "open")
        self.assertEqual(self.feedback.sent[-1]["gripper_targets"]["right"], 0.)

    def test_remeasure_after_occlusion(self):
        self.feedback.frames["spread"] = np.zeros(SHAPE, np.uint8)
        self.assertTrue(self.execute()["ok"])
        self.assertFalse(self.execute("lifted")["ok"])
        self.assertEqual(self.plan.stage, "verify")
        self.c.fast.observe()["rgb"]["cam_head"] = lines(DST)
        result = self.tools.invoke("measure_box_rim", {"box_rim_px": DST.image(SHAPE).tolist()}).state
        self.assertTrue(result["ok"], result)
        self.assertFalse(self.c.box_locked)

    def test_track_opening_target_independently_of_contact_readback(self):
        transfer = SimpleNamespace(arm="left", revision=0, console=Mock())
        transfer.console.send_action.return_value = {"state": {"left_ee_joint_state": [.12]}}
        ObjectTransfer.send(transfer, [0.]*6, .02)
        ObjectTransfer.send(transfer, [0.]*6)
        self.assertEqual(transfer.grip_command, .02)
        transfer.console.send_action.side_effect = RuntimeError("readback timeout")
        with self.assertRaises(RuntimeError):
            ObjectTransfer.send(transfer, [0.]*6, .8)
        self.assertEqual(transfer.grip_command, .02)

    def test_hold_invalidation_and_fresh_observation(self):
        held = SimpleNamespace(item="hammer", stage="lifted", cancel=Mock(), measured=lambda obs: None,
                               orientation_evidence=lambda *args, **kwargs: None)
        self.plan.held = self.c.held_objects["left"] = held
        self.plan.fixed.width = .018
        self.plan.fixed.command = 0.
        self.c.fast.observe()["state"]["left_gripper_width_m"] = [.018]
        self.c.fast.observe()["state"]["left_ee_joint_state"] = [0.]
        self.assertTrue(self.execute()["ok"])
        held.cancel.set.assert_called()
        self.assertTrue(held.source_obsolete)
        self.assertTrue(self.execute("lifted")["ok"])
        self.assertTrue(all(cmd["gripper_targets"]["left"] == 0. for cmd in self.feedback.sent))
        with self.assertRaisesRegex(ValueError, "新箱口"):
            self.c.preview_manipulation(0, "left", placement={"surface": "box"})
        with self.assertRaisesRegex(ValueError, "箱沿"):
            self.c.preview_manipulation(0, "left", box_rim_px=SRC.image(SHAPE).tolist(),
                                        placement={"surface": "box"})

    def test_rim_lost_after_jaw_motion(self):
        for phase, next_phase in (("close", "lift"), ("open", "withdraw")):
            with self.subTest(phase=phase):
                c = console()
                stream = ScriptedFeedback(c)
                stream.frames[phase] = np.zeros(SHAPE, np.uint8)
                if phase == "open":
                    move.execute(c, 0, "ticket", "previewed")
                with self.assertRaisesRegex(ValueError, "箱沿"):
                    move.execute(c, 0, "ticket", "previewed" if phase == "close" else "lifted")
                self.assertEqual(c.box_plan.phases[c.step], next_phase)
                self.assertEqual(c.box_plan.stage, "halted")

    def test_new_evidence_before_carry(self):
        self.assertTrue(self.execute()["ok"])
        n = self.c.step
        self.c.fast.observe()["rgb"]["cam_head"] = lines(SRC)
        self.assertFalse(self.execute("lifted")["ok"])
        self.assertEqual(len(self.feedback.sent), n)

    def test_rejected_replacement_forgets_ticket(self):
        self.assertFalse(self.tools.invoke("preview_box_move", {**request(2), "empty_box": False}).state["ok"])
        self.assertIsNone(self.c.box_plan)
        self.assertFalse(self.execute()["ok"])
        self.assertEqual(self.feedback.sent, [])

    def test_old_support_recovery_disabled(self):
        transfer = SimpleNamespace(source_obsolete=True, cancel=Mock(), note=Mock(), holding=lambda: True)
        result = ObjectTransfer.return_to_table(transfer, None, None, {"status": "operator_recovery"})
        self.assertFalse(result["returned_to_table"])
        self.assertTrue(result["possibly_holding"])
        self.assertTrue(result["observation_required"])
        self.assertEqual(transfer.stage, "observation_required")


if __name__ == "__main__":
    unittest.main()
