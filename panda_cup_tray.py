"""Paired local-rule vs GPT choice on a shared, physically screened grasp pool."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from codex_recovery_decision import ask_codex
from panda_cup_tray_scene import (
    BLOCKER_GEOM, CUP_HALF_ENVELOPE, CUP_HALF_HEIGHT, IMAGE_SIZE, LAYOUTS, RIM_GEOMS, RIM_Z,
    TABLE_Z, TARGET_XY, TARGET_YAW, TRAY_CENTER, TRAY_HALF_X, TRAY_HALF_Y, VIEW_CAMERA, make_tray,
    measure_cup, reset_layout, view_options,
)
from panda_smoke import CLOSE, OPEN, hold, move_to

PROOF_LIFT_M = 0.045
MIN_RIM_CLEARANCE_M = 0.005
MAX_CARRY_SLIP_M = 0.018
PLACEMENT_XY_M = 0.020
PLACEMENT_YAW_DEG = 12
PLACEMENT_TILT_DEG = 8
VISION_YAW_MARGIN_DEG = 2


@dataclass(frozen=True)
class Grasp:
    key: str
    position: np.ndarray
    rotation: np.ndarray
    yaw: float
    depth: float


def yaw_error(actual, target):
    return float((actual - target + np.pi) % (2 * np.pi) - np.pi)


def ee_pose(env):
    site = env.robots[0].eef_site_id["right"]
    return env.sim.data.site_xpos[site].copy(), env.sim.data.site_xmat[site].reshape(3, 3).copy()


def cup_pose(env, body_id=None):
    i = env.cube_body_id if body_id is None else body_id
    return env.sim.data.body_xpos[i].copy(), env.sim.data.body_xmat[i].reshape(3, 3).copy()


def handle_yaw(rotation):
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def placement_errors(position, rotation, goal_xy=TARGET_XY, goal_yaw=TARGET_YAW):
    xy = float(np.linalg.norm(position[:2] - goal_xy))
    yaw = abs(np.degrees(yaw_error(handle_yaw(rotation), goal_yaw)))
    tilt = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1))))
    return xy, yaw, tilt


def aligned_for_placement(xy, yaw, tilt):
    return xy <= PLACEMENT_XY_M and yaw <= PLACEMENT_YAW_DEG and tilt <= PLACEMENT_TILT_DEG


def cup_bottom(position, rotation):
    return float(position[2] - CUP_HALF_HEIGHT * abs(rotation[2, 2])
                 - CUP_HALF_ENVELOPE * np.linalg.norm(rotation[2, :2]))


def candidates(env, cup_top, observed_yaw):
    _, initial = ee_pose(env)
    initial_yaw = float(np.arctan2(initial[1, 1], initial[0, 1]))
    specifications = (
        ("top_cross", 90, 0.034),
        ("top_diagonal", 58, 0.034),
        ("top_diagonal_other", 122, 0.034),
        ("top_diagonal_high", 58, 0.024),
        ("top_diagonal_other_high", 122, 0.024),
        ("top_angled_40", 40, 0.034),
    )
    for key, offset_deg, depth in specifications:
        nominal = observed_yaw + np.deg2rad(offset_deg)
        yaw = initial_yaw + (nominal - initial_yaw + np.pi / 2) % np.pi - np.pi / 2
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        down = np.array([0.0, 0.0, -1.0])
        rotation = np.column_stack((np.cross(axis, down), axis, down))
        yield Grasp(key, cup_top - [0, 0, depth], rotation, yaw, depth)


def orient_move(env, goal, rotation, gripper, phase, cup_geoms, after_step=None, tolerance=0.006, *, monitor_contacts=True):
    return move_to(
        env, goal, gripper, phase, allow_cube_contact=gripper == CLOSE,
        orientation=rotation, workpiece_geoms=cup_geoms, after_step=after_step,
        position_tolerance=tolerance, max_steps=115, monitor_contacts=monitor_contacts,
    )


def approach(env, candidate, cup_geoms, after_step=None, *, monitor_contacts=True):
    orient_move(
        env, candidate.position + [0, 0, 0.11], candidate.rotation, OPEN,
        "pregrasp", cup_geoms, after_step, monitor_contacts=monitor_contacts,
    )
    orient_move(env, candidate.position, candidate.rotation, OPEN, "approach", cup_geoms, after_step,
                monitor_contacts=monitor_contacts)


def screen_candidates(env, layout, proposed, cup_geoms, *, reset=None):
    model = env.sim.model
    pad_names = env.robots[0].gripper["right"].contact_geoms
    gripper_ids = np.array([model.geom_name2id(name) for name in pad_names])
    rim_ids = np.array([model.geom_name2id(name) for name in sorted(RIM_GEOMS)])
    data = env.sim.data
    local_boxes = model._model.geom_aabb

    def world_boxes(ids):
        rotation = data.geom_xmat[ids].reshape(-1, 3, 3)
        center = data.geom_xpos[ids] + np.einsum("nij,nj->ni", rotation, local_boxes[ids, :3])
        half_size = np.einsum("nij,nj->ni", np.abs(rotation), local_boxes[ids, 3:])
        return center, half_size

    rim_centers, rim_half_sizes = world_boxes(rim_ids)
    feasible, rejected = [], []
    if reset is None:
        reset = lambda: reset_layout(env, layout)
    for candidate in proposed:
        reset()
        minimum = np.inf

        def clearance():
            nonlocal minimum
            # World-aligned enclosing boxes give a conservative clearance estimate.
            centers, half_sizes = world_boxes(gripper_ids)
            separation = np.abs(centers[:, None, :] - rim_centers) - half_sizes[:, None, :] - rim_half_sizes
            minimum = min(minimum, float(np.linalg.norm(np.maximum(separation, 0), axis=-1).min()))

        try:
            approach(env, candidate, cup_geoms, clearance)
            feasible.append({
                "id": candidate.key,
                "approach": "top",
                "depth_mm": candidate.depth * 1000,
                "jaw_axis_world_deg": round(float(np.degrees(candidate.yaw)), 2),
                "conservative_min_approach_clearance_mm": round(minimum * 1000, 2),
                "grasp_xyz_m": candidate.position.round(5).tolist(),
            })
        except RuntimeError as exc:
            rejected.append({"id": candidate.key, "reason": str(exc)})
    return feasible, rejected


def mug_on_table(env, cup_names):
    model = env.sim.model
    for contact in env.sim.data.contact:
        names = {model.geom_id2name(contact.geom1), model.geom_id2name(contact.geom2)}
        if names & cup_names and any(name and name.startswith("table_") for name in names - cup_names):
            return True
    return False


class CupMotion:
    """The local Panda skills and verifier, shared by both cup entry points."""

    def __init__(self, env, cup_geoms, record, set_stage, *, body_id=None, vision=None):
        self.env = env
        self.record = record
        self.set_stage = set_stage
        self.body_id = body_id
        self.vision = vision
        self.relative_position = None
        self.last_visual_check = 0
        self.cup_names = set(cup_geoms)
        self.hand_names = set(env.robots[0].robot_model.contact_geoms) | set(
            env.robots[0].gripper["right"].contact_geoms
        )
        self.touched_rim = set()
        self.touched_blocker = False
        self.min_clearance = np.inf
        self.max_carry_slip = 0.0
        self.checks = {"grasp_stable": False, "rim_clear": False, "placed": False}

    def pose(self):
        if self.vision is not None:
            if self.relative_position is None:
                return self.measured_pose()
            tcp, rotation = ee_pose(self.env)
            return tcp + rotation @ self.relative_position, rotation @ self.relative_rotation
        return cup_pose(self.env, self.body_id)

    def measured_pose(self, expected=None):
        if self.vision is None:
            return self.pose()
        pose = self.vision.pose(expected)
        if pose is None:
            raise RuntimeError("cup pose is not visible with enough evidence")
        return pose

    def feedback(self):
        self.record()
        if self.vision is not None:
            return
        model = self.env.sim.model
        for contact in self.env.sim.data.contact:
            pair = {model.geom_id2name(contact.geom1), model.geom_id2name(contact.geom2)}
            if pair & RIM_GEOMS and pair & (self.cup_names | self.hand_names):
                self.touched_rim.update(pair & RIM_GEOMS)
            if BLOCKER_GEOM in pair and pair & (self.cup_names | self.hand_names):
                self.touched_blocker = True
        if self.touched_rim:
            raise RuntimeError("unexpected tray-rim contact")
        if self.touched_blocker:
            raise RuntimeError("unexpected contact with the placement blocker")

    def grasp_contact(self):
        if self.vision is not None:
            return 0.012 <= self.vision.width() <= 0.073
        return bool(self.env._check_grasp(
            gripper=self.env.robots[0].gripper["right"], object_geoms=list(self.cup_names),
        ))

    def pick(self, candidate, before_lift=None, on_lift_step=None):
        env = self.env
        body_start = (self.pose()[0] if self.vision is None
                      else candidate.position + [0, 0, candidate.depth - CUP_HALF_HEIGHT])
        self.set_stage("Approach and align")
        approach(env, candidate, self.cup_names, self.feedback, monitor_contacts=self.vision is None)
        self.set_stage("Close fingers")
        hold(env, CLOSE, 25, after_step=self.feedback)
        closing_passed = self.grasp_contact()
        self.checks["fingers_on_cup" if self.vision is None else "grasp_width_passed"] = closing_passed
        if not closing_passed:
            raise RuntimeError("grasp gate: closing evidence did not support a grasp")

        def lift_feedback():
            self.feedback()
            if on_lift_step is not None:
                on_lift_step()

        if before_lift is not None:
            before_lift()
        self.set_stage("Test lift and grip")
        orient_move(
            env, candidate.position + [0, 0, 0.096], candidate.rotation, CLOSE,
            "test lift", self.cup_names, lift_feedback, monitor_contacts=self.vision is None,
        )
        hold(env, CLOSE, 6, after_step=lift_feedback)
        lifted, lifted_rotation = self.measured_pose(body_start + [0, 0, 0.096])
        ee, ee_rotation = ee_pose(env)
        lift_height = float(lifted[2] - body_start[2])
        self.checks["test_lift_mm"] = round(lift_height * 1000, 2)
        self.checks["grasp_stable"] = bool(lift_height >= PROOF_LIFT_M and self.grasp_contact()
                                          and (self.vision is None or np.linalg.norm(lifted[:2] - ee[:2]) < .045))
        if not self.checks["grasp_stable"]:
            raise RuntimeError("lift gate: cup did not rise and stay in both fingers")

        self.lifted_height = float(lifted[2])
        self.relative_position = ee_rotation.T @ (lifted - ee)
        self.relative_rotation = ee_rotation.T @ lifted_rotation
        self.last_visual_check = env.timestep

    def check_slip(self):
        if self.vision is not None:
            if self.env.timestep % 4:
                return
            expected, _ = self.pose()
            measured = self.vision.pose(expected)
            if measured is None:
                if self.env.timestep - self.last_visual_check > 16:
                    raise RuntimeError("carry gate: cup tracking lost")
                return
            position, _ = measured
            self.last_visual_check = self.env.timestep
        else:
            position, _ = self.pose()
        tcp, tcp_rotation = ee_pose(self.env)
        slip = np.linalg.norm(tcp_rotation.T @ (position - tcp) - self.relative_position)
        self.max_carry_slip = max(self.max_carry_slip, float(slip))
        if slip > MAX_CARRY_SLIP_M:
            raise RuntimeError("carry gate: cup slipped relative to the gripper")

    def keep_holding(self):
        hold(self.env, CLOSE, 1, after_step=self.feedback)
        self.check_slip()
        if not self.grasp_contact():
            raise RuntimeError("hold gate: cup no longer in both fingers")

    def move_body(self, position, rotation, phase, *, over_rim=False, on_step=None, tolerance=0.006):
        def feedback():
            self.feedback()
            if over_rim:
                actual, orientation = self.pose()
                clearance = cup_bottom(actual, orientation) - RIM_Z
                self.min_clearance = min(self.min_clearance, clearance)
                self.checks["min_rim_clearance_mm"] = round(float(self.min_clearance * 1000), 2)
                self.check_slip()
                if clearance < MIN_RIM_CLEARANCE_M:
                    raise RuntimeError("carry gate: cup bottom lacks rim clearance")
            if on_step is not None:
                on_step(phase)

        grip_rotation = rotation @ self.relative_rotation.T
        gripper_goal = position - grip_rotation @ self.relative_position
        return orient_move(self.env, gripper_goal, grip_rotation, CLOSE, phase, self.cup_names, feedback, tolerance,
                           monitor_contacts=self.vision is None)

    def check_rim(self):
        carried, _ = self.pose()
        self.checks["rim_clear"] = bool(
            carried[1] + CUP_HALF_ENVELOPE < -TRAY_HALF_Y and (self.vision is not None or not self.touched_rim)
            and self.min_clearance >= MIN_RIM_CLEARANCE_M and self.grasp_contact()
        )
        if not self.checks["rim_clear"]:
            raise RuntimeError("carry gate: cup has not cleared the edge")

    def prepare_release(self, goal_xy, goal_yaw, on_step=None, *, carry_height=None):
        now, rotation = self.pose()
        height = self.lifted_height if carry_height is None else carry_height
        if now[2] < height - 0.009:
            self.set_stage("Return to carry height")
            self.move_body(np.array([*now[:2], height]), rotation, "raise", on_step=on_step)
        self.set_stage("Carry over the tray rim")
        high_position = np.array([*goal_xy, height])
        self.move_body(high_position, rotation, "over rim", over_rim=True, on_step=on_step)
        self.check_rim()

        self.set_stage("Align cup handle to arrow")
        goal_rotation = Rotation.from_euler("z", goal_yaw).as_matrix()
        self.move_body(high_position, goal_rotation, "align handle", over_rim=True, on_step=on_step)
        self.set_stage("Lower to the marked goal")
        near_table = np.array([*goal_xy, TABLE_Z + CUP_HALF_HEIGHT + .007])
        self.move_body(near_table, goal_rotation, "lower", on_step=on_step, tolerance=.004)
        estimate = self.measured_pose(near_table)
        if self.vision is not None:
            position, rotation = self.pose()
            offset = goal_xy - estimate[0][:2]
            correction = yaw_error(goal_yaw, handle_yaw(estimate[1]))
            if abs(correction) > np.deg2rad(5) or np.linalg.norm(offset) > .011:
                self.set_stage("Correct alignment from the latest cup image")
                corrected = Rotation.from_euler("z", correction).as_matrix() @ rotation
                self.move_body(position + [*offset, 0], corrected, "realign", on_step=on_step, tolerance=.0035)
                estimate = self.measured_pose(near_table)
        self.checks["aligned_before_release"] = bool(
            self.grasp_contact() and aligned_for_placement(
                *placement_errors(*estimate, goal_xy, goal_yaw)
            )
        )
        if not self.checks["aligned_before_release"]:
            raise RuntimeError("release gate: measured cup is not held and aligned")

    def release(self, goal_xy, goal_yaw):
        env = self.env
        checks = self.checks
        self.set_stage("Release and withdraw")
        hold(env, OPEN, 24, after_step=self.feedback)
        pose, orientation = ee_pose(env)
        orient_move(env, pose + [0, 0, 0.10], orientation, OPEN, "retreat", self.cup_names, self.feedback,
                    monitor_contacts=self.vision is None)
        resting, resting_rotation = self.measured_pose(np.array([*goal_xy, TABLE_Z + CUP_HALF_HEIGHT]))
        hold(env, OPEN, 14, after_step=self.feedback)
        final, final_rotation = self.measured_pose(np.array([*goal_xy, TABLE_Z + CUP_HALF_HEIGHT]))
        xy, yaw, tilt = placement_errors(final, final_rotation, goal_xy, goal_yaw)
        checks["target_xy_error_mm"] = round(xy * 1000, 2)
        checks["handle_yaw_error_deg"] = round(yaw, 2)
        checks["tilt_error_deg"] = round(tilt, 2)
        checks["released_drift_mm"] = round(float(np.linalg.norm(final - resting) * 1000), 2)
        checks["released_yaw_drift_deg"] = round(abs(np.degrees(
            yaw_error(handle_yaw(final_rotation), handle_yaw(resting_rotation))
        )), 2)
        checks["on_table"] = (mug_on_table(env, self.cup_names) if self.vision is None
                              else bool(abs(cup_bottom(final, final_rotation) - TABLE_Z) <= 0.009))
        checks["placed"] = bool(
            checks["on_table"] and aligned_for_placement(xy, yaw, tilt)
            and checks["released_drift_mm"] <= 3 and checks["released_yaw_drift_deg"] <= 4
            and not self.grasp_contact()
        )
        if checks["placed"] and self.vision is not None and yaw > PLACEMENT_YAW_DEG - VISION_YAW_MARGIN_DEG:
            checks.update(placed=False, outcome="placement_unverified", reason="observed yaw is too close to the tolerance")
        else:
            checks["outcome"] = "success" if checks["placed"] else "placement_gate_failed"


def move_cup(env, candidate, cup_geoms, record, set_stage):
    motion = CupMotion(env, cup_geoms, record, set_stage)
    try:
        motion.pick(candidate)
        motion.prepare_release(TARGET_XY, TARGET_YAW)
        motion.release(TARGET_XY, TARGET_YAW)
    except RuntimeError as exc:
        motion.checks.update(outcome="stopped", reason=str(exc))
    return {**motion.checks, "rim_contacts": sorted(motion.touched_rim)}


class LivePreviewClosed(Exception):
    pass


class Video:
    def __init__(self, env, path, live, *, title="Panda - Cup and tray", cameras=(), object_view_groups=None):
        self.env = env
        self.live = live
        self.title = title
        self.cameras = cameras
        self.camera_index = 0
        self.object_view_groups = object_view_groups
        self.show_models = object_view_groups is not None
        self.renderer = mujoco.Renderer(env.sim.model._model, height=450, width=720)
        self.writer = None if path is None else cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP90"), 20, (720, 450))
        if self.writer is not None and not self.writer.isOpened():
            self.renderer.close()
            raise RuntimeError("video encoder could not open WebM")
        self.options = view_options()
        self.label = ""
        self.stage = "Ready"
        self.frames = 0
        self.next_frame = time.monotonic()
        if self.live:
            try:
                cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.title, 960, 600)
                if self.cameras:
                    cv2.setMouseCallback(self.title, self.on_click)
                self.draw(save=False)
                print(f"Live window is open: {self.title}", flush=True)
            except cv2.error as exc:
                self.live = False
                if self.writer is None:
                    self.renderer.close()
                    raise RuntimeError("could not open the live preview window") from exc
                print(f"Live window unavailable; recording continues: {exc}", flush=True)

    def select_camera(self, index):
        if index != self.camera_index:
            self.camera_index = index
            self.show_models = self.object_view_groups is not None and index == 0

    def on_click(self, event, x, y, _flags, _data):
        if event != cv2.EVENT_LBUTTONDOWN or not 411 <= y < 450 or not 0 <= x < 720:
            return
        tabs = len(self.cameras) + (self.object_view_groups is not None)
        index = x * tabs // 720
        if index < len(self.cameras):
            self.select_camera(index)
        elif self.object_view_groups is not None:
            self.show_models = not self.show_models

    def poll_window(self, delay=1):
        key = cv2.waitKey(delay) & 0xFF
        try:
            visible = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            visible = False
        if key in (27, ord("q")) or not visible:
            raise LivePreviewClosed
        index = key - ord("1")
        if 0 <= index < len(self.cameras):
            self.select_camera(index)
        elif key in (ord("v"), ord("V")) and self.object_view_groups is not None:
            self.show_models = not self.show_models

    def draw_camera_tabs(self, frame):
        labels = [f"{index}  {label}" for index, (label, _) in enumerate(self.cameras, start=1)]
        if self.object_view_groups is not None:
            labels.append("V  Models" if self.show_models else "V  Sensor")
        for index, label in enumerate(labels):
            left, right = index * 720 // len(labels), (index + 1) * 720 // len(labels)
            active = index == self.camera_index or index == len(self.cameras) and self.show_models
            color = (104, 70, 25) if active else (31, 33, 37)
            cv2.rectangle(frame, (left, 411), (right - 1, 449), color, -1)
            cv2.putText(frame, label, (left + 8, 435), cv2.FONT_HERSHEY_SIMPLEX, .45, (245, 245, 246), 1, cv2.LINE_AA)

    def draw(self, *, save=True, pace=True):
        if self.live:
            self.poll_window()
        camera = self.cameras[self.camera_index][1] if self.cameras else VIEW_CAMERA
        if self.object_view_groups is not None:
            sensor_group, model_group = self.object_view_groups
            self.options.geomgroup[sensor_group] = not self.show_models
            self.options.geomgroup[model_group] = self.show_models
        self.renderer.update_scene(self.env.sim.data._data, camera=camera, scene_option=self.options)
        frame = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        cv2.rectangle(frame, (0, 0), (720, 72), (31, 33, 37), -1)
        cv2.putText(frame, self.label, (17, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (245, 245, 246), 1, cv2.LINE_AA)
        cv2.putText(frame, self.stage, (17, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (148, 233, 244), 1, cv2.LINE_AA)
        if self.live and self.cameras:
            self.draw_camera_tabs(frame)
        if save:
            if self.writer is not None:
                self.writer.write(frame)
            self.frames += 1
        if self.live:
            cv2.imshow(self.title, frame)
            self.poll_window()
            if pace:
                self.next_frame = max(time.monotonic(), self.next_frame + 0.05)
                time.sleep(max(0.0, self.next_frame - time.monotonic()))
        return frame

    def wait_until_closed(self):
        if self.live:
            try:
                while True:
                    previous = (self.camera_index, self.show_models)
                    self.poll_window(50)
                    if previous != (self.camera_index, self.show_models):
                        self.draw(save=False, pace=False)
            except LivePreviewClosed:
                pass

    def close(self):
        if self.writer is not None:
            self.writer.release()
        self.renderer.close()
        if self.live:
            cv2.destroyAllWindows()


def match_initial_state(expected, actual):
    expected_pos, expected_rot = expected
    position, rotation = actual
    return np.linalg.norm(position - expected_pos) <= 0.0015 and abs(
        yaw_error(handle_yaw(rotation), handle_yaw(expected_rot))
    ) <= np.deg2rad(2)


def local_grasp(feasible):
    return max(
        feasible, key=lambda c: (c["conservative_min_approach_clearance_mm"], -abs(c["depth_mm"] - 34))
    )["id"]


def ask_grasp(env, top, observed_yaw, frame, feasible, on_hold_step=None):
    allowed = tuple(c["id"] for c in feasible)
    return ask_codex(
        env, {
            "task": "lift the empty cup over the tray rim, then place it upright on the marked pad",
            "target_world_xy_m": TARGET_XY.tolist(),
            "final_handle_world_yaw_deg": float(np.degrees(TARGET_YAW)),
            "measured_cup_top_world_m": top.round(5).tolist(),
            "measured_handle_world_yaw_deg": round(float(np.degrees(observed_yaw)), 2),
            "tray_rim_top_world_m": RIM_Z,
            "tray_rim_inner_faces": {
                "x_max_m": float(TRAY_CENTER[0] + TRAY_HALF_X - 0.005),
                "y_min_m": -TRAY_HALF_Y + 0.005,
                "y_max_m": TRAY_HALF_Y - 0.005,
            },
            "approach_candidates": feasible,
        }, frame, choices=(*allowed, "hold"), on_hold_step=on_hold_step,
        task_prompt=(
            "Select the ID of one mechanically screened grasp for a simulated Panda. The attached "
            "top view shows an orange-handled red cup and the blue tray. Compare only the listed "
            "approach candidates for a firm grasp, clearance at the rim, and orientation at placement. "
            "Return a single candidate ID as decision, or hold if no supplied candidate is suitable. "
            "Write one sentence of rationale. Use no tools and supply no new robot commands."
        ),
    )


def run_layout(env, cup_geoms, layout, sensor, video, policies):
    reset_layout(env, layout)
    paired_start = cup_pose(env)
    top, observed_yaw, frame = measure_cup(env, sensor)
    proposed = {c.key: c for c in candidates(env, top, observed_yaw)}
    video.label = layout.name.replace("_", " ").title()
    video.stage = "Screening grasp candidates"
    if video.live:
        video.draw(save=False, pace=False)
    feasible, rejected = screen_candidates(env, layout, proposed.values(), cup_geoms)
    pool = json.dumps(feasible, sort_keys=True, separators=(",", ":"))
    pool_hash = hashlib.sha256(pool.encode("utf-8")).hexdigest()[:12]
    print(json.dumps({"layout": layout.name, "pool": feasible, "screened_out": rejected}), flush=True)
    rows = []
    finish_frames = []
    for policy in policies:
        reset_layout(env, layout)
        if not match_initial_state(paired_start, cup_pose(env)):
            raise RuntimeError("layout could not be reset to the shared initial pose")
        video.next_frame = time.monotonic()
        video.label = f"{layout.name.replace('_', ' ').title()}  |  {'GPT selects' if policy == 'gpt' else 'Local rule selects'}"
        video.stage = f"Shared candidates: {len(feasible)}"
        first_frame = video.frames
        video.draw()
        row = {"layout": layout.name, "policy": policy, "candidate_pool_id": pool_hash, "video_start_s": first_frame / 20,
               "start_xyz_m": cup_pose(env)[0].round(5).tolist(),
               "start_handle_deg": round(float(np.degrees(handle_yaw(cup_pose(env)[1]))), 2)}
        selected = None
        if feasible and policy == "local":
            selected = local_grasp(feasible)
        elif feasible:
            allowed = tuple(c["id"] for c in feasible)
            video.stage = "Waiting for the model's candidate ID"
            video.draw()

            def wait_frame():
                if env.timestep % 4 == 0 and video.live:
                    video.draw(save=False, pace=False)

            decision = ask_grasp(env, top, observed_yaw, frame, feasible, wait_frame)
            row["model"] = decision
            if decision["decision"] in allowed:
                selected = decision["decision"]

        row["selected"] = selected
        actual_pose = cup_pose(env)
        row["pre_execution_cup_drift_mm"] = round(float(np.linalg.norm(actual_pose[0] - paired_start[0]) * 1000), 3)
        row["pre_execution_yaw_drift_deg"] = round(abs(float(np.degrees(
            yaw_error(handle_yaw(actual_pose[1]), handle_yaw(paired_start[1]))
        ))), 3)
        if selected is None:
            row.update(outcome="hold", reason="no approved selection")
        elif not match_initial_state(paired_start, actual_pose):
            row.update(outcome="hold", reason="cup pose changed beyond the shared start tolerance")
        else:
            def stage(name):
                video.stage = f"{selected}: {name}"

            row.update(move_cup(env, proposed[selected], cup_geoms, video.draw, stage))
        video.stage = "PASS: cup upright and aligned" if row["outcome"] == "success" else "Stopped: " + row.get(
            "reason", row["outcome"]
        )
        for _ in range(14):
            final_frame = video.draw()
        finish_frames.append(cv2.cvtColor(final_frame, cv2.COLOR_BGR2RGB))
        row["video_end_s"] = video.frames / 20
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"layout": layout.name, "candidate_pool_id": pool_hash, "candidates": feasible,
            "rejected_candidates": rejected, "runs": rows}, finish_frames


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--layout", choices=[layout.name for layout in LAYOUTS])
    cli.add_argument("--policy", choices=("local", "gpt", "both"), default="both")
    cli.add_argument("--live", action="store_true", help="show actual simulation frames at execution time")
    cli.add_argument("--output", type=Path, default=Path(__file__).with_name("cup-tray-results") / "paired-run")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    env, cup_geoms = make_tray()
    video = None
    try:
        video = Video(env, args.output / "comparison.webm", args.live)
        all_rows, all_frames = [], []
        with mujoco.Renderer(env.sim.model._model, height=IMAGE_SIZE, width=IMAGE_SIZE) as sensor:
            for layout in LAYOUTS:
                if args.layout and args.layout != layout.name:
                    continue
                policies = ("local", "gpt") if args.policy == "both" else (args.policy,)
                result, finishes = run_layout(env, cup_geoms, layout, sensor, video, policies)
                all_rows.append(result)
                all_frames.append(np.concatenate(finishes, axis=1))
                (args.output / "comparison.json").write_text(
                    json.dumps(all_rows, indent=2) + "\n", encoding="utf-8"
                )
        if all_frames:
            Image.fromarray(np.concatenate(all_frames, axis=0)).save(args.output / "final-frames.png")
    except LivePreviewClosed:
        print("Live preview closed.", flush=True)
    finally:
        if video is not None:
            video.close()
        env.close()


if __name__ == "__main__":
    main()
