"""Preflight, visual handoff and recovery for the official tabletop scene."""

from collections import deque
from concurrent.futures import Future
from copy import copy
from dataclasses import dataclass, replace
from functools import lru_cache
import heapq
import threading

import cv2
import numpy as np

from packing_ik_mcp import LocalPlanningTools
from robodojo_landing import (
    X5_REACH_BUFFER, insertion_slack, interleaved, inward_lift, nearby_centers, rim_clearance,
    x5_base_xy, x5_extension_margin, x5_reach_bound,
)
from robodojo_attachment import ShoeReference, TextureReference
from robodojo_grip_control import GripDecision, GripGovernor, paced_targets
from robodojo_paths import MAX_POINTS, PHASES, Attempts, Sample, keyframes
from robodojo_shoe_vision import (
    BENCHMARK_BOX_AXIS_TOLERANCE_DEG, BENCHMARK_LEFT_TOLERANCE_DEG, BENCHMARK_LEFT_XY,
    FLAP_Z, GRIPPER_REACH, MIN_FEATURES, RIM_Z, TABLE_Z, ShoeView, lab_colors, pixel_array, pose_at, project, rotation,
    outline_plane_z, refine_shoe_axis, shoe_axis_pixels, shoe_footprint, track_features, unproject, waypoints,
)

from robodojo_wrist_tracking import ShoeGripObservation, WristCamera, adjust_held_points, image_change


HEAD = "cam_head"
TRACK_CAMERAS = {HEAD: "头部", "cam_left_wrist": "左腕", "cam_right_wrist": "右腕"}
HOLD_RECHECK_STEPS = 5
BOX_STEP_M = 0.005
RELEASE_GAP_M = 0.006
# The pinned X5 asset uses the same two prismatic joints on both arms.
X5_ZERO_GAP_M = 0.000807
X5_MAX_GAP_M = X5_ZERO_GAP_M + 2 * 0.044
# Nominal heights for RGB projection and an initial grasp estimate. The live
# rectangle and optional grasp/height inputs determine the actual proposal.
OBJECT_HEIGHTS = {"shoe": (0.030, 0.077), "car": (0.023, 0.041),
                  "hammer": (0.024, 0.044), "electric_toothbrush": (0.020, 0.029)}
LANDING = {
    "type": "object",
    "properties": {"landing_px": {"type": ["array", "null"], "items": {"type": "number"}},
                   "requires_replan": {"type": "boolean"},
                   "reason": {"type": "string"}},
    "required": ["landing_px", "requires_replan", "reason"],
    "additionalProperties": False,
}
STAGES = ("观察鞋并预演抓取、抬升和转运", "合爪并抬升，核对鞋相对手腕的位置",
          "沿预演路径转运", "用新画面复核箱口，放下鞋")


class PreviewBlocked(ValueError):
    def __init__(self, message, waypoint_index=None, *, inverse_kinematics=False):
        super().__init__(message)
        self.waypoint_index = waypoint_index
        self.inverse_kinematics = inverse_kinematics


def x5_opening(width_m):
    """Convert the measured X5 finger gap to the evaluator's normalized mean joint value."""
    return ((width_m - X5_ZERO_GAP_M) / 2 + 0.010) / 0.054


def angle_between(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm < 1e-6:
        return 180.
    return float(np.rad2deg(np.arccos(np.clip(np.dot(a, b) / norm, -1., 1.))))


def angle_to_box_axis(front, rim):
    edges = np.roll(rim, -1, axis=0) - rim
    long_axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    return min(angle_between(front, long_axis), angle_between(front, -long_axis))


@dataclass(frozen=True)
class Placement:
    surface: str
    center: np.ndarray | None
    support_z: float
    direction: np.ndarray | None
    angle_tolerance: float | None
    box_axis_tolerance: float | None

    @classmethod
    def from_request(cls, data, view):
        if not isinstance(data, dict) or data.get("surface") not in ("box", "table"):
            raise ValueError("放置目标 surface 需要是 box 或 table")
        surface = data["surface"]
        support = data.get("support_height_m")
        if support is None:
            support = TABLE_Z + (0.00311 if surface == "box" else 0.)
        if not np.isfinite(support) or not TABLE_Z - 0.003 <= support < FLAP_Z:
            raise ValueError("支撑高度需要是桌面或箱内可见支撑面的世界 Z 坐标")
        center = None
        if data.get("center_px") is not None:
            pixel, = pixel_array([data["center_px"]], 1, view.image.shape)
            center = unproject([pixel], RIM_Z if surface == "box" else support, view.image.shape)[0, :2]
        elif surface == "table":
            raise ValueError("放回桌面需要提供目标中心像素")
        direction = data.get("front_direction_xy")
        tolerance = data.get("front_tolerance_deg")
        axis_tolerance = data.get("box_axis_tolerance_deg")
        if any(value is not None and (not np.isfinite(value) or not 0 < value <= 180)
               for value in (tolerance, axis_tolerance)):
            raise ValueError("朝向容差需要是大于 0 且不超过 180 的角度")
        if (direction is not None or axis_tolerance is not None) and view.front is None:
            raise ValueError("指定朝向时请提供 shoe_axis 标注鞋尖和鞋跟，其他物体用 front_pixels")
        if direction is not None:
            direction = np.asarray(direction, dtype=float)
            if (direction.shape != (2,) or not np.isfinite(direction).all()
                    or np.linalg.norm(direction) < 1e-6 or tolerance is None):
                raise ValueError("指定面向时需要非零的世界 XY 方向和 front_tolerance_deg")
            direction /= np.linalg.norm(direction)
        if axis_tolerance is not None and surface != "box":
            raise ValueError("对齐箱长轴只适用于在箱内放置")
        return cls(surface, center, float(support), direction, tolerance, axis_tolerance)

    def check_direction(self, front, rim):
        error = angle_between(front, self.direction) if self.direction is not None else None
        axis_error = angle_to_box_axis(front, rim) if self.box_axis_tolerance is not None else None
        ok = ((error is None or error < self.angle_tolerance)
              and (axis_error is None or axis_error < self.box_axis_tolerance))
        return ok, {"front_error_deg": error, "box_axis_error_deg": axis_error}


def start_readonly_plan(console, revision, cancel, api, context, frames, *, model, effort,
                        instructions, schema, on_start):
    """Plan from captured inputs only. The caller validates a fresh handoff before use."""
    future = Future()

    def check():
        with console.changed:
            if cancel.is_set():
                raise RuntimeError("阶段失效")
            console.check(revision)

    def request():
        try:
            check()
            on_start()
            result = api.plan_stage(context, frames, LocalPlanningTools([]), check,
                                    model=model, effort=effort, instructions=instructions, schema=schema)
            check()
            future.set_result(result)
        except Exception as error:
            future.set_exception(error)

    threading.Thread(target=request, name="robodojo-readonly-plan", daemon=True).start()
    return future


class ObjectTransfer:
    grip_guard = None
    attachment_dirty = False

    def __init__(self, console, revision, arm, shoe_box_px, box_rim_px, grasp_px=None, jaw_sign=1, *,
                 item="shoe", grasp_height_m=None, object_height_m=None, source_height_m=TABLE_Z,
                 front_pixels=None, shoe_axis=None, jaw_pixels=None, grasp_pitch_deg=None, placement=None, staged=False):
        self.console, self.revision, self.arm = console, revision, arm
        self.key = f"{arm}_ee_pose"
        gripper_height, object_height = OBJECT_HEIGHTS[item]
        self.grasp_height = gripper_height if grasp_height_m is None else float(grasp_height_m)
        self.object_height = object_height if object_height_m is None else float(object_height_m)
        self.source_z = float(source_height_m)
        self.grasp_pitch = 0. if grasp_pitch_deg is None else float(grasp_pitch_deg)
        if (not np.isfinite([self.grasp_height, self.object_height, self.source_z]).all()
                or not 0 < self.grasp_height <= self.object_height
                or not TABLE_Z - 0.003 <= self.source_z < FLAP_Z):
            raise ValueError("请提供以米计的合理物体高度、夹持高度和支撑面世界 Z 坐标")
        if not np.isfinite(self.grasp_pitch) or abs(self.grasp_pitch) > 40.:
            raise ValueError("抓取倾角需要在 −40° 到 40° 之间")
        self.item, self.staged = item, staged
        if jaw_sign is None:
            jaw_sign = -1 if arm == "left" else 1
        if jaw_sign not in (-1, 1):
            raise ValueError("jaw_sign 需要是 1 或 -1")
        self.jaw_sign = jaw_sign
        self.start = self.observe()
        if shoe_axis is not None:
            if item != "shoe" or front_pixels is not None:
                raise ValueError("shoe_axis 只用于鞋，不能与 front_pixels 同时提交")
            front_pixels = shoe_axis_pixels(shoe_axis, shoe_box_px, self.start["rgb"][HEAD].shape)
        self.view = ShoeView.from_image(
            self.start["rgb"][HEAD], shoe_box_px, box_rim_px, grasp_px,
            support_z=self.source_z, grasp_height=self.grasp_height,
            tracking_height=min(self.object_height, self.grasp_height + 0.015),
            front_pixels=front_pixels, jaw_pixels=jaw_pixels,
        )
        self.initial_shoe_axis = self.footprint_fit = None
        if shoe_axis is not None and abs(self.source_z - TABLE_Z) <= .003:
            self.view.front, self.initial_shoe_axis = refine_shoe_axis(
                front_pixels, self.view.front, self.view.footprint, self.source_z, self.view.image.shape)
            if .070 <= self.object_height <= .078:
                self.view.footprint, self.footprint_fit = shoe_footprint(
                    self.view.footprint, self.view.front, self.source_z,
                    outline_plane_z(self.source_z, self.grasp_height), self.view.center)
        self.goal = Placement.from_request(placement, self.view) if placement is not None else None
        self.rim_pixels = np.asarray(box_rim_px, dtype=float)
        self.track = self.track_result = None
        self.track_camera = None
        self.background = None
        self.cancel = threading.Event()
        self.background_overlap = 0
        self.traveled = []
        self.prepared = None
        self.short_probe_attempted = self.lateral_probe_attempted = False
        self.stage = "new"
        self.source_obsolete = False
        self.approach_views = deque(maxlen=7)
        self.lift_images = []

    def observe(self):
        with self.console.changed:
            self.console.check(self.revision)
            return self.console.fast.observe()

    def measured(self, obs=None):
        return np.asarray((obs if obs is not None else self.observe())["state"][self.key], dtype=float)

    def measured_width_mm(self, obs):
        width = obs.get("state", {}).get(f"{self.arm}_gripper_width_m")
        return None if width is None else round(1000 * float(width[0]), 2)

    def shoe_box_placement(self):
        return self.staged and self.item == "shoe" and self.goal is not None and self.goal.surface == "box"

    def placement_width(self):
        if self.holding():
            width = self.measured_width_mm(self.observe())
            if width is None:
                raise PreviewBlocked("箱内下探预演需要实测夹指开度")
            return width / 1000
        # Before closing, use the silhouette span along the jaw axis.
        return min(float(np.ptp(self.view.footprint @ self.view.jaw)), X5_MAX_GAP_M)

    def note(self, code, message, **details):
        if self.staged:
            details = {"item": self.item, "arm": self.arm, **details}
        self.console.shoe_event(self.revision, code, message, **details)

    def grip_diagnostic(self, mode, data=None):
        publish = getattr(self.console, "grip_diagnostic", None)
        if publish is not None and self.staged and self.item == "shoe":
            publish(self.revision, self.arm, mode, data)

    def phase(self, completed, state):
        with self.console.changed:
            self.console.check(self.revision)
            if self.staged:
                if self.console.plan is not None:
                    self.console.plan["phase"] = state
                return
            self.console.plan = {"plan": list(STAGES[completed:]), "completed": list(STAGES[:completed]),
                                 "current": STAGES[completed] if completed < len(STAGES) else None,
                                 "phase": state}

    def grasp_targets(self):
        pick = pose_at(self.view.center, self.source_z + self.grasp_height, self.view.jaw, self.jaw_sign,
                       self.grasp_pitch, pitch_about_jaw=True)
        self.payload = rotation(pick).inv().apply(
            np.column_stack((self.view.footprint, np.full(len(self.view.footprint), self.source_z))) - pick[:3])
        self.local_front = (rotation(pick).inv().apply(np.r_[self.view.front, 0.])
                            if self.view.front is not None else None)
        airborne = pick.copy()
        # Raise based on the observed box/rim and estimated flap geometry.
        airborne[2] = FLAP_Z + (pick[2] - TABLE_Z) + 0.019
        return pick, airborne

    def in_rim(self, xy, margin):
        return all(cv2.pointPolygonTest(self.view.rim, tuple(map(float, point)), True) >= margin for point in xy)

    def direction_check(self, pose):
        if self.goal is None or self.local_front is None:
            return True, {}
        front = rotation(pose).apply(self.local_front)[:2]
        return self.goal.check_direction(front, self.view.rim)

    def orientation_evidence(self, pose, *, observed=False):
        source = "measured_link6_with_grasp_axis" if observed else "preflight_pose_with_grasp_axis"
        tracking = (self.track_result or {}).get("status") if observed else None
        front = rotation(pose).apply(self.local_front)[:2] if self.local_front is not None else None
        if front is None or np.linalg.norm(front) < 1e-6:
            return {"source": "front_axis_unavailable", "frame": "world_xy",
                    "within_benchmark_angle_tolerances": None}
        front /= np.linalg.norm(front)
        left_error = angle_between(front, BENCHMARK_LEFT_XY)
        box_error = angle_to_box_axis(front, self.view.rim)
        within_tolerances = None
        if not observed or tracking == "stable":
            within_tolerances = (left_error < BENCHMARK_LEFT_TOLERANCE_DEG
                                 and box_error < BENCHMARK_BOX_AXIS_TOLERANCE_DEG)
        return {
            "source": source, "frame": "world_xy", "front_xy": front.round(6).tolist(),
            **({"axis": "toe_to_heel", "toe_xy": (-front).round(6).tolist()} if self.item == "shoe" else {}),
            **({"initial_shoe_axis": self.initial_shoe_axis} if getattr(self, "initial_shoe_axis", None) else {}),
            "benchmark_left_error_deg": round(left_error, 2), "box_long_axis_error_deg": round(box_error, 2),
            "within_benchmark_angle_tolerances": within_tolerances, "grip_tracking_status": tracking,
        }

    def out_of_rim(self, cloud, allowance, *, near_long_wall=False):
        rim = self.view.rim
        edges = np.roll(rim, -1, axis=0) - rim
        sizes = np.linalg.norm(edges, axis=1)
        shortest = int(np.argmin(sizes))
        for i, (edge, size) in enumerate(zip(edges, sizes, strict=True)):
            tangent = edge / size
            outward = np.array([tangent[1], -tangent[0]])
            has_flap = i == shortest or i == (shortest + 2) % 4
            top = FLAP_Z if has_flap else RIM_Z
            relative = cloud[:, :2] - rim[i]
            segment = relative @ tangent
            vertical = cloud[:, 2]
            offset = np.maximum(0, vertical - RIM_Z) * 0.46 if has_flap else 0.0
            signed = relative @ outward - offset
            if near_long_wall and not has_flap:
                # Only the inside edge band is conditional during a vertical placement.
                # RGB rim annotations and the sampled envelope have several mm of error.
                if np.any((vertical <= top) & (signed > 0.005) &
                          (segment >= -0.005) & (segment <= size + 0.005)):
                    return True
                continue
            distance = np.abs(signed)
            margin = allowance + 0.006
            if np.any((vertical >= TABLE_Z - margin) & (vertical <= top + margin) &
                      (distance <= margin) & (segment >= -margin) & (segment <= size + margin)):
                return True
        return False

    @staticmethod
    @lru_cache(maxsize=32)
    def gripper_samples(open_jaw, box_width):
        jaw_span = 0.080 if open_jaw else 0.063
        palm = np.array([[x, y, z] for x in np.linspace(0, 0.085, 6)
                         for y in np.linspace(-0.087, 0.087, 12) for z in (-0.031, 0, 0.031)])
        fingers = np.array([[x, y, z] for x in np.linspace(0.086, 0.158, 6)
                            for y in (-jaw_span, -jaw_span+0.02, -0.024,
                                      0.024, jaw_span-0.02, jaw_span) for z in (-0.031, 0, 0.031)])
        camera = np.array([[x, y, z] for x in (0.052, 0.086, 0.121) for y in (-0.047, 0, 0.047) for z in (0.030, 0.056, 0.082)])
        if box_width is not None:
            # Link7/8 envelopes in link6 coordinates, split at the neck of each pad.
            half_gap = box_width / 2
            fingers = np.array([[x, sign * (half_gap + y), z]
                                for sign in (-1, 1)
                                for x0, x1, y0, y1, z0, z1 in (
                                    (.071, .123, .006, .038, -.031, .031),
                                    (.123, .158, 0., .014, -.018, .012))
                                for x in np.linspace(x0, x1, 4) for y in (y0, y1) for z in (z0, 0., z1)])
        wrist = np.r_[palm, camera]
        return wrist, fingers

    def clear(self, path, payload, *, open_jaw=False, drop_extra=0.0, payload_points=None, box_width=None):
        # Link6, wrist camera mount and finger envelopes come from the official X5 geometry.
        # CuRobo separately handles full-chain constraints. The box comes from the live RGB rim.
        wrist, fingers = self.gripper_samples(open_jaw, box_width)
        for index, pose in enumerate(path):
            rotate = rotation(pose)
            links = rotate.apply(wrist) + pose[:3]
            pads = rotate.apply(fingers) + pose[:3]
            if min(links[:, 2].min(), pads[:, 2].min()) < TABLE_Z + 0.003:
                raise PreviewBlocked(f"第 {index + 1} 个预演点的夹爪或腕部扫掠到桌面", index)
            if self.out_of_rim(links, 0.005) or self.out_of_rim(pads, 0.005, near_long_wall=box_width is not None):
                raise PreviewBlocked(f"第 {index + 1} 个预演点的夹爪或腕部扫掠到可见箱壁／翻盖边带", index)
            if payload:
                local = self.payload if payload_points is None else payload_points
                attached = rotate.apply(local) + pose[:3]
                # A low contour crosses a wall even if the link6 center itself clears it.
                attached[:, 2] -= drop_extra
                attached = np.concatenate([attached, attached + [0, 0, self.object_height * (0.045 / 0.077)],
                                           attached + [0, 0, self.object_height]])
                if self.out_of_rim(attached, 0.009, near_long_wall=box_width is not None):
                    raise PreviewBlocked(f"第 {index + 1} 个预演点的持物轮廓扫掠到可见箱壁／翻盖边带", index)

    def preview(self, groups):
        attempts = getattr(self, "attempts", None)
        try:
            result = self.check_groups(groups)
        except PreviewBlocked as error:
            if attempts is not None:
                kind = "ik" if error.inverse_kinematics else "sweep" if error.waypoint_index is not None else "constraints"
                attempts.reject(Sample(groups, kind, str(error), error.waypoint_index))
            raise
        if attempts is not None:
            attempts.accept(groups)
        return result

    def check_groups(self, groups):
        phases = PHASES if len(groups) in (2, 5) else ("动作段",) * len(groups)
        if sum(len(segment) for segment, _, _ in groups) > MAX_POINTS:
            raise PreviewBlocked(f"插值后超过官方单次预演上限 {MAX_POINTS} 点")
        widths = {}
        if len(groups) == 5 and self.shoe_box_placement():
            held_width = self.placement_width()
            widths = {3: held_width, 4: min(held_width + RELEASE_GAP_M, X5_MAX_GAP_M)}
        if widths and groups[3][0]:
            # Fail cheap endpoint checks before sweeping an identical long approach.
            index = sum(len(segment) for segment, _, _ in groups[:4]) - 1
            try:
                self.clear([groups[3][0][-1]], True, box_width=widths[3])
                if groups[4][0]:
                    index += 1
                    self.clear([groups[4][0][0]], False, box_width=widths[4])
            except PreviewBlocked as error:
                raise PreviewBlocked(f"下探末端或松爪扫掠未通过。{error}", index) from error
        path = []
        spans = []
        for i, (segment, loaded, open_jaw) in enumerate(groups):
            try:
                self.clear(segment, loaded, open_jaw=open_jaw, box_width=widths.get(i))
            except PreviewBlocked as error:
                if error.waypoint_index is None:
                    raise
                pose = segment[error.waypoint_index].round(5).tolist()
                phase = phases[i]
                raise PreviewBlocked(f"{phase}扫掠未通过。{error} link6 位姿 {pose}",
                                     len(path) + error.waypoint_index) from error
            spans.extend([phases[i]] * len(segment))
            path.extend(segment)
        if widths:
            try:
                self.clear([path[-1]], False, open_jaw=True)
            except PreviewBlocked as error:
                raise PreviewBlocked(f"撤腕后全开扫掠未通过。{error}", len(path) - 1) from error
        if len(path) + (9 if widths else 4) > self.console.limit - self.console.step:
            raise PreviewBlocked("剩余官方动作步不足")
        result = self.console.preview(self.revision, self.arm, path)
        if not result.get("ok"):
            index = result.get("index")
            valid = type(index) is int and 0 <= index < len(path)
            point = path[index].round(5).tolist() if valid else None
            phase = spans[index] if valid else "动作段"
            raise PreviewBlocked(f"{phase}官方预演未通过。{result.get('reason', '')}，点 {index}，link6 位姿 {point}",
                                 waypoint_index=index, inverse_kinematics=True)
        if self.staged and len(result["joints"]) > 1:
            # Commands are absolute joint positions. A different IK branch or a
            # full turn between adjacent samples would invalidate the swept path.
            jumps = np.abs(np.diff(np.asarray(result["joints"], dtype=float), axis=0))
            discontinuities = np.argwhere(jumps > np.pi)
            if len(discontinuities):
                k, j = map(int, discontinuities[0])
                raise PreviewBlocked(f"{spans[k+1]}第 {k+1} 号路点有逆解，但关节 {j+1} 指令跳变 "
                                     f"{np.rad2deg(jumps[k,j]):.1f}°，需要连续的关节解",
                                     waypoint_index=k+1, inverse_kinematics=True)
        start = 0
        joints = []
        for part, _, _ in groups:
            end = start + len(part)
            joints.append(result["joints"][start:end])
            start = end
        return joints

    def choose_landing(self, high, yaw_deg, xy=None, *, pitch=0.0):
        best = next(self.landing_candidates(high, yaw_deg, xy, pitch=pitch), None)
        if best is None:
            raise PreviewBlocked("目标物体轮廓、支撑面或所要求的放置朝向未通过预演")
        return best

    def landing_candidates(self, high, yaw_deg, xy=None, *, pitch=0.0, pitch_about_jaw=False):
        if xy is None:
            xy = self.goal.center if self.goal is not None and self.goal.center is not None else self.view.rim.mean(axis=0)
        in_box = self.goal is None or self.goal.surface == "box"
        start_jaw = np.r_[self.view.jaw, 0]
        yaws = (yaw_deg,) if yaw_deg is not None else (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90)
        for yaw in yaws:
            heading = np.deg2rad(yaw)
            turn = np.array([[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]])
            jaw = turn @ start_jaw[:2]
            centered = self.view.footprint - self.view.footprint.mean(axis=0)
            release_xy = xy + turn @ (self.view.center - self.view.footprint.mean(axis=0))
            footprint = centered @ turn.T + xy
            if in_box and not self.in_rim(footprint, 0.004):
                continue
            if not in_box and any(cv2.pointPolygonTest(self.view.rim, tuple(point), False) >= 0 for point in footprint):
                continue
            low = (RIM_Z + 0.043 if self.goal is None else self.goal.support_z + self.grasp_height + 0.008)
            maximum = high[2] - GRIPPER_REACH
            heights = np.linspace(low, maximum, 7).tolist()
            if self.shoe_box_placement():
                # Set the tilted shoe's lowest estimated point just above its support.
                base = pose_at(release_xy, low, jaw, self.jaw_sign, pitch, pitch_about_jaw=pitch_about_jaw)
                if not self.direction_check(base)[0]:
                    continue
                attitude = rotation(base)
                lowest = float((attitude.apply(self.payload)[:, 2] + base[2]).min())
                pad_offset = attitude.apply([GRIPPER_REACH, 0., 0.])[2]
                floor = low + self.goal.support_z - lowest
                heights = [floor + gap for gap in (0.006, 0.010, 0.014, 0.022) if floor + gap <= maximum]
            elif in_box and self.goal is not None and low <= RIM_Z + 0.043 <= maximum:
                heights.insert(0, RIM_Z + 0.043)
            for pad_z in dict.fromkeys(heights):
                if self.shoe_box_placement():
                    # XY and attitude are identical at all four release heights.
                    release = base.copy()
                    release[2] = pad_z - pad_offset
                else:
                    release = pose_at(release_xy, pad_z, jaw, self.jaw_sign, pitch, pitch_about_jaw=pitch_about_jaw)
                    if not self.direction_check(release)[0]:
                        continue
                upper = release.copy()
                upper[2] = high[2]
                if not self.shoe_box_placement():
                    try:
                        self.clear(waypoints(upper, [release]), True)
                        self.clear(waypoints(release, [upper]), False, open_jaw=True)
                    except PreviewBlocked:
                        continue
                yield upper, release

    def front_waypoint(self, upper, offset=0.085, *, reference=None):
        rim = self.view.rim
        edges = np.roll(rim, -1, axis=0) - rim
        lengths = np.linalg.norm(edges, axis=1)
        longest = int(np.argmax(lengths))
        candidates = []
        for i in (longest, (longest + 2) % 4):
            tangent = edges[i] / lengths[i]
            outward = np.array([tangent[1], -tangent[0]])
            candidates.append((rim[i] + 0.5 * edges[i] + offset * outward, outward))
        goal = upper.copy()
        if reference is None:
            reference = self.view.center
        xy, outward = min(candidates, key=lambda side: np.linalg.norm(side[0] - reference))
        goal[:2] = xy
        return goal, outward

    def carry_routes(self, start, transport, crossing_z, entry, upper, via):
        """Offer the arm-side entrance or a retracted lift before retrying the old route."""
        if via is not None:
            yield [*via, upper]
            return
        shoe_box = self.shoe_box_placement()
        late = entry in ("late_lift", "descending")
        lifted = inward_lift(self.arm, start, transport) if shoe_box and not late else transport
        if entry == "direct":
            if lifted is not transport:
                yield [lifted, upper]
            yield [transport, upper]
            return

        offset = {"late_lift": .110, "descending": .180}.get(entry, .085)
        side, outward = self.front_waypoint(upper, offset)
        choices = [(transport, side, outward)]
        if shoe_box:
            near, normal = self.front_waypoint(upper, offset, reference=x5_base_xy(self.arm))
            if lifted is not transport:
                choices.insert(0, (lifted, side, outward))
            if not np.array_equal(near, side):
                choices.insert(0, (lifted, near, normal))
        for rise, edge, normal in choices:
            if not late:
                yield [rise, edge, upper]
                continue
            low_side = start.copy()
            low_side[:2] = edge[:2]
            outside = start.copy()
            outside[:2] += max(0., (edge[:2] - start[:2]) @ normal) * normal
            targets = [outside, low_side, edge, upper]
            if entry == "descending":
                edge[2] = crossing_z
                bridge = edge.copy()
                bridge[:2] += .70 * (upper[:2] - edge[:2])
                targets.insert(-1, bridge)
            yield targets

    def prepare(self, yaw_deg=None):
        try:
            return self.prepare_for_jaw(yaw_deg)
        except PreviewBlocked:
            self.jaw_sign *= -1
            return self.prepare_for_jaw(yaw_deg)

    def prepare_for_jaw(self, yaw_deg):
        pick, high = self.grasp_targets()
        initial = self.measured(self.start)
        hover = pick.copy()
        hover[2] += 0.079
        if self.staged and self.in_rim([self.view.center], 0.0):
            hover[2] = max(hover[2], high[2])
        approach = waypoints(initial, [hover, pick])
        checkpoint = pick.copy()
        checkpoint[2] += 0.055
        lift = waypoints(pick, [checkpoint])
        prefix = [(approach, False, True), (lift, True, False)]
        if self.staged and self.goal is None:
            return pick, high, checkpoint, None, None, prefix, self.preview(prefix)
        # A failed fixed approach or lift cannot be corrected by changing the landing.
        try:
            self.preview(prefix)
        except PreviewBlocked as error:
            raise PreviewBlocked(f"抓取或试抬预演未通过。{error}", error.waypoint_index) from error
        return self.route_to_placement(pick, high, checkpoint, prefix, yaw_deg)

    def landing_options(self, transport, yaws, pitch, pitch_about_jaw, *, grid=None, offset=0):
        radius = getattr(self, "search_radius_mm", 0)
        options = dict(pitch=pitch, pitch_about_jaw=pitch_about_jaw)
        if not radius:
            for yaw in dict.fromkeys(yaws):
                for upper, release in self.landing_candidates(transport, yaw, **options):
                    yield yaw, upper, release, None
            return
        # Stagger the coarse, refined and 1 mm rounds across approaches. One
        # valid landing at the nominal center must not exhaust the IK budget.
        for depth in range(max((len(points) for points in grid.values()), default=0)):
            for j, (yaw, points) in enumerate(grid.items()):
                if depth >= len(points):
                    continue
                if self.staged:
                    self.console.check(self.revision)
                index = (depth + (offset + j) % 6) % len(points)
                xy = points[index]
                for upper, release in self.landing_candidates(transport, yaw, xy, **options):
                    yield yaw, upper, release, xy

    def upper_reach(self, upper):
        return x5_reach_bound(self.arm, upper[:3], rotation(upper).apply([1., 0., 0.]))

    def ranked_insertions(self, route, yaw, points, normals, width, screen=None):
        """Translate a fixed landing in XY. Its vertical profile and orientation stay constant."""
        transport, _, _, pitch, axis, _ = route
        delta = points - points[0]
        options = self.landing_candidates(transport, yaw, points[0], pitch=pitch, pitch_about_jaw=axis)
        wrist, pads = self.gripper_samples(False, width)
        _, opened = self.gripper_samples(False, min(width + RELEASE_GAP_M, X5_MAX_GAP_M))

        def proposal(upper, release, i):
            shift = np.r_[delta[i], np.zeros(5)]
            return (*route, (yaw, upper + shift, release + shift, points[i]))

        def ranked(upper, release, quality):
            for depth, j in enumerate(np.argsort(-quality, kind="stable")):
                yield -quality[j] + .002 * depth, proposal(upper, release, indices[j])

        # Pad-height alternatives share the exact same upper wrist pose.
        indices = None
        for upper, release in options:
            attitude = rotation(release)
            if indices is None:
                positions = np.tile(upper[:3], (len(points), 1))
                positions[:, :2] += delta
                finger_axis = attitude.apply([1., 0., 0.])
                indices = np.arange(len(points))
                if screen is not None:
                    margin = x5_reach_bound(self.arm, positions, finger_axis)
                    inside = margin >= -X5_REACH_BUFFER
                    if not inside.all():
                        outside = indices[~inside]
                        i = outside[np.argmax(margin[outside])]
                        screen(len(outside), margin[i], proposal(upper, release, i))
                        indices = indices[inside]
                        if not indices.size:
                            return
                reach = x5_extension_margin(self.arm, positions[indices], finger_axis)
            slack = insertion_slack(self.view.rim, normals, attitude.apply(wrist) + release[:3],
                                    attitude.apply(np.vstack((pads, opened))) + release[:3],
                                    attitude.apply(self.payload) + release[:3])
            clearance = np.min(slack - delta[indices] @ normals.T, axis=1)
            quality = np.minimum(reach, clearance) - .0001 * np.abs(pitch - self.grasp_pitch)
            yield ranked(upper, release, quality)

    def placement_routes(self, approaches, high, start, prefix, yaws):
        grid = {}
        radius = getattr(self, "search_radius_mm", 0)
        if radius:
            center = self.goal.center if self.goal.center is not None else self.view.rim.mean(axis=0)
            toward = x5_base_xy(self.arm) - center
            toward /= max(1e-8, np.linalg.norm(toward))
            for yaw in dict.fromkeys(yaws):
                normals, slack, preference = rim_clearance(self.view.rim, self.view.footprint, center, yaw)
                points = np.array(list(nearby_centers(center, radius, normals=normals,
                                                      clearance=preference, toward=toward)))
                # Same convex-polygon clearance as landing_candidates, batched across XY.
                fits = np.all((points - center) @ normals.T <= slack - .004, axis=1)
                if fits.any():
                    grid[yaw] = points[fits]

        def geometry(dz, entry, pitch, pitch_about_jaw):
            transport = high.copy()
            transport[2] += dz
            crossing_z = transport[2]
            if entry == "descending":
                transport[2] = round(RIM_Z + GRIPPER_REACH + 0.030, 3)
            if not prefix[0][0]:
                transport[:2] = start[:2]
            return transport, crossing_z, entry, pitch, pitch_about_jaw, set()

        routes = [geometry(*a) for a in dict.fromkeys(approaches)]
        if radius and self.shoe_box_placement():
            streams = []
            nominal = None
            nearest = None
            width = self.placement_width()

            def screen(count, margin, proposal):
                nonlocal nearest
                self.attempts.filtered["reach"] += count
                if nearest is None or margin > nearest[0]:
                    nearest = margin, proposal

            limit = screen if getattr(self, "via_points", None) is None else None
            for route in routes:
                self.console.check(self.revision)
                for yaw, points in grid.items():
                    if nominal is None and np.array_equal(points[0], center):
                        pair = next(self.landing_candidates(route[0], yaw, center, pitch=route[3],
                                                            pitch_about_jaw=route[4]), None)
                        if pair is not None:
                            top = pair[0]
                            nominal = (*route, (yaw, *pair, center))
                            if limit is None or self.upper_reach(top) >= -X5_REACH_BUFFER:
                                yield nominal
                    streams.extend(self.ranked_insertions(route, yaw, points, normals, width, limit))
            if not streams and nearest is not None:
                # Keep one real proposal for the operator's path inspector.
                yield nearest[1]
            for _, proposal in heapq.merge(*streams, key=lambda pair: pair[0]):
                if nominal is not None and nominal[5] is proposal[5] and nominal[6][0] == proposal[6][0] and \
                        np.array_equal(nominal[6][2], proposal[6][2]):
                    continue
                yield proposal
            return

        def for_entry(offset, route):
            transport, _, _, pitch, axis, _ = route
            for option in self.landing_options(transport, yaws, pitch, axis, grid=grid, offset=offset):
                yield (*route, option)

        streams = (for_entry(i, route) for i, route in enumerate(routes))
        if radius:
            yield from interleaved(streams)
        else:
            for stream in streams:
                yield from stream

    def route_to_placement(self, pick, high, start, prefix, yaw_deg=None):
        yaws = [0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90, -90]
        if self.shoe_box_placement():
            yaws.extend((50, -50))
        if self.goal is not None and self.goal.direction is not None:
            front, desired = self.view.front, self.goal.direction
            delta = np.rad2deg(np.arctan2(desired[1], desired[0]) - np.arctan2(front[1], front[0]))
            fine = [float(delta + offset) for offset in (-5, 5, -10, 10)] if self.shoe_box_placement() else []
            yaws = [float(delta), *fine, *yaws,
                    *(float(delta + offset) for offset in yaws[1:] if abs(offset) <= self.goal.angle_tolerance)]
        elif yaw_deg is not None:
            if not np.isfinite(yaw_deg):
                raise ValueError("放置角需要是有限数值")
            yaws = [yaw_deg, *[yaw for yaw in yaws if yaw != yaw_deg]]
        best_failure = None
        prefix_length = sum(len(segment) for segment, _, _ in prefix)
        # Try different orientations and a lower approach over the side without a flap.
        approaches = ((0., "direct", 0., False), (0., "direct", 16., False), (0., "side", 23., False),
                      (-0.023, "side", 20., False), (-0.042, "side", 20., False), (0.015, "direct", 0., False))
        if self.goal is not None and self.goal.surface == "table":
            # A checked short move on the tabletop can stay at the trial-lift height.
            approaches = ((start[2] - high[2], "direct", 0., False), *approaches)
        else:
            # The low side has no flap. Allow the held object's depth below link6,
            # the existing box-wall margin, and room for positioning error.
            side_height = RIM_Z + (pick[2] - self.source_z) + 0.028
            approaches = (*approaches,
                          (side_height + 0.012 - high[2], "late_lift", 30., False),
                          (side_height + 0.012 - high[2], "late_lift", 34., False),
                          (side_height - high[2], "late_lift", 16., False),
                          (side_height + 0.012 - high[2], "late_lift", 23., False),
                          (side_height - high[2], "late_lift", 0., False))
            if self.shoe_box_placement():
                crossing = side_height + 0.042 - high[2]
                low_crossing = side_height + 0.003 - high[2]
                grip_pitch = self.grasp_pitch
                approaches = ((low_crossing, "late_lift", max(-65., grip_pitch - 30.), True),
                              (low_crossing + 0.010, "late_lift", max(-65., grip_pitch - 40.), True),
                              (crossing - 0.025, "late_lift", grip_pitch - 25., True),
                              (crossing - 0.014, "late_lift", grip_pitch - 25., True),
                              (crossing, "late_lift", grip_pitch - 25., True),
                              (low_crossing, "late_lift", -30., True),
                              (crossing + 0.016, "late_lift", -30., True),
                              (crossing, "late_lift", 25., True),
                              (crossing, "direct", -25., True), *approaches,
                              (0.035, "side", 0., False))
                if grip_pitch:
                    crossing_height = round(RIM_Z + GRIPPER_REACH + 0.068, 3)
                    approaches = ((crossing_height - high[2], "descending", grip_pitch * 2 / 3, True),
                                  (crossing_height + 0.010 - high[2], "descending", grip_pitch * 2 / 3, True),
                                  (low_crossing + 0.006, "late_lift", grip_pitch * 2 / 3, True),
                                  (low_crossing + 0.006, "late_lift", grip_pitch / 2, True),
                                  (low_crossing + 0.016, "late_lift", grip_pitch * 2 / 3, True), *approaches)
        if self.shoe_box_placement() and getattr(self, "search_radius_mm", 0):
            # Keep the grasp angle or try a small change in either direction.
            # Both orders of the jaw axis are valid image annotations.
            dz = round(RIM_Z + GRIPPER_REACH + .068, 3) - high[2]
            approaches = (*approaches, *((dz, "descending", self.grasp_pitch + change, True)
                                         for change in (0., -10., 10., -20., 20.)))
        via = getattr(self, "via_points", None)
        if via is not None:
            via = keyframes(start, via)
            # Keep the model's intermediate points exact, then connect to the pre-drop pose.
            approaches = tuple(dict.fromkeys((dz, "via", pitch, axis) for dz, _, pitch, axis in approaches))
        trials = ik_trials = 0
        shoe_box = self.shoe_box_placement()
        search = shoe_box and bool(getattr(self, "search_radius_mm", 0)) and via is None
        # These sets live only for this grasp, start observation and gripper orientation.
        failed_starts = set()
        failed_releases = set()
        routes = self.placement_routes(approaches, high, start, prefix, yaws)
        for transport, crossing_z, entry, pitch, _, blocked, proposal in routes:
            yaw, upper, release, center = proposal
            if self.staged:
                self.console.check(self.revision)
            key = upper.tobytes()
            if key in blocked:
                continue
            if center is not None and (trials >= 2048 or ik_trials >= 12):
                self.attempts.truncated = True
                raise PreviewBlocked(f"本抓姿达到局部搜索上限。{best_failure}")
            trials += 1
            if center is not None:
                origin = self.goal.center if self.goal.center is not None else self.view.rim.mean(axis=0)
                self.attempts.propose(center - origin, self.search_radius_mm, entry)
            margin = self.upper_reach(upper) if search else None
            outside = search and margin < -X5_REACH_BUFFER
            # First retain a concrete path for any landing that passed the reach screen.
            if (center is not None and shoe_box and not outside and self.attempts.failed
                    and len(self.attempts.failed.groups) == 5 and self.attempts.failed.kind in ("ik", "sweep")):
                # Reuse only failures at an identical endpoint with this payload.
                hit = release.tobytes()
                if hit in failed_releases:
                    self.attempts.filtered["release"] += 1
                    continue
                try:
                    self.clear([release], True, box_width=self.placement_width())
                except PreviewBlocked:
                    failed_releases.add(hit)
                    self.attempts.counts["sweep"] += 1
                    continue
            step = BOX_STEP_M if shoe_box else 0.012
            landing = waypoints(upper, [release], max_step=step)
            retreat = waypoints(release, [upper], max_step=step)
            height_matters = False
            for targets in self.carry_routes(start, transport, crossing_z, entry, upper, via):
                first = targets[0].tobytes()
                if search and not outside and first in failed_starts:
                    self.attempts.filtered["start"] += 1
                    continue
                if center is not None and ik_trials >= 12:
                    self.attempts.truncated = True
                    raise PreviewBlocked(f"本抓姿达到局部搜索上限。{best_failure}")
                spacing = .008 if shoe_box else .012
                departure = waypoints(start, targets[:1], max_step=spacing)
                carry = departure + waypoints(targets[0], targets[1:], max_step=spacing)
                segments = [*prefix, (carry, True, False), (landing, True, False), (retreat, False, True)]
                if outside:
                    # One representative when every proposed start of descent is out of range.
                    reason = f"下探前腕姿超出本臂的连杆伸展上限至少 {-1000*margin:.1f} mm，未送逆解"
                    self.attempts.out_of_reach(segments, prefix_length + len(carry) - 1, reason, margin)
                    best_failure = PreviewBlocked(reason)
                    break
                try:
                    joints = self.preview(segments)
                except PreviewBlocked as error:
                    ik_trials += int(error.inverse_kinematics)
                    if best_failure is None or error.inverse_kinematics or not best_failure.inverse_kinematics:
                        best_failure = error
                    index = error.waypoint_index
                    if index is not None and index < prefix_length + len(carry):
                        if search and prefix_length <= index < prefix_length + len(departure):
                            failed_starts.add(first)
                        continue  # The same landing may work via a different departure.
                    if index is None or error.inverse_kinematics:
                        # A different entrance may change the IK seed for descent.
                        # A shorter descent may also fit the waypoint budget.
                        height_matters = True
                        continue
                    # Switching the entrance cannot repair a failed static landing.
                    break
                if center is not None:
                    self.goal = replace(self.goal, center=center)
                if entry in ("late_lift", "descending"):
                    self.note("late_lift_previewed", "低位横移到箱外长边，抬高后过箱壁的预演通过",
                              approach_z_m=round(float(start[2]), 4),
                              crossing_z_m=round(float(targets[2][2]), 4), pitch_deg=pitch)
                return pick, transport, upper, yaw, pitch, segments, joints
            else:
                # Every entrance failed before the landing. Its height cannot change those points.
                if not height_matters:
                    blocked.add(key)
        if best_failure is None:
            best_failure = "目标物体轮廓、支撑面或所要求的放置朝向未通过预演"
        raise PreviewBlocked(f"当前目标条件内没有通过预演的路径。{best_failure}") from None

    def recent_follow(self, pose, image, width):
        """Use a bounded motion already made. Never infer following from a still frame."""
        if not self.track.has_followed or width is None or width <= 10 or not self.track.wrist.current:
            return None
        for step, earlier, previous, gap in reversed(self.motion_views):
            ago = self.console.step - step
            if (not 5 <= ago <= 12 or gap is None or abs(gap - width) > .5
                    or np.linalg.norm(earlier[:3] - pose[:3]) < .005):
                continue
            result = previous.short_move_evidence(earlier, pose, image)
            if result.get("stays_at_support"):
                return None
            if result.get("follows_wrist"):
                return {**result, "steps": ago}
        return None

    def check_remaining_clearance(self, fit, pose, pending, width):
        """Check the displaced shoe against the same transport and insertion geometry."""
        local = self.attachment_points(fit)
        landing = self.prepared[5][3][0]
        release = landing[-1]
        if self.open_front is not None:
            axis = rotation(self.reference.pose).inv().apply(np.r_[self.open_front, 0.])
            front = rotation(release).apply(fit.turn.apply(axis))[:2]
            if not self.goal.check_direction(front, self.view.rim)[0]:
                return False
        if (rotation(release).apply(local)[:, 2] + release[2]).min() < self.goal.support_z:
            return False
        try:
            self.clear([pose, *pending], True, payload_points=local)
            self.clear(landing, True, payload_points=local, box_width=width / 1000)
        except PreviewBlocked:
            return False
        return True

    def verify_quiet_offset(self, check, pose, image, width, pending):
        """A cumulative pixel offset alone can be resolved in flight with independent evidence."""
        if (self.attachment is None or self.grip_guard.suspect or self.grip_guard.quiet < HOLD_RECHECK_STEPS
                or check.get("camera") != self.track.key or check.get("status") not in ("slipping", "stable")
                or check.get("downward_evidence") or check.get("rotation_evidence")
                or check.get("stays_at_support") or not check.get("moved_from_table")):
            return False
        proof = self.recent_follow(pose, image, width)
        if not proof:
            return False
        fit = self.held_fit()
        if fit is None:
            return False
        turn, shift = fit.relative_to(self.attachment)
        if (turn.magnitude() > np.deg2rad(3.) or np.linalg.norm(shift) > .002
                or not self.check_remaining_clearance(fit, pose, pending, width)):
            return False
        # Reset only the optical baseline. Keep the fixed 3D reference and route
        # so that several individually small changes cannot accumulate unchecked.
        wrist = self.track.refresh_grip_reference(pose)
        self.track_result = {**check, **wrist, **proof}
        self.grip_guard.verified()
        self.note("carry_offset_verified", "已用刚走过的动作确认鞋随腕，鞋姿和余下扫掠复核通过",
                  translation_px=check.get("translation_px"), attachment_angle_deg=round(float(
                      np.degrees(turn.magnitude())), 2), attachment_shift_mm=round(float(
                          1000*np.linalg.norm(shift)), 2), **proof)
        return True

    def track_grip(self, obs, check, mode, *, path=None):
        """Synchronously decide before the next action. UI processing stays one way."""
        guard = self.grip_guard
        if guard is None:
            return None
        width = obs["state"].get(f"{self.arm}_gripper_width_m")
        measured = None if width is None else float(width[0]) * 1000
        pose, image = self.measured(obs), obs["rgb"].get(self.track.key)
        if image is None:
            guard.rate = 0
            return {"status": "missing_wrist"}
        previous = guard.last.level, guard.rate
        decision = guard.observe(self.console.step, image, measured, pose[2], check, mode)
        self.latest_images.append(image)
        if isinstance(self.reference, TextureReference) and not guard.suspect:
            self.reference.observe(image)
        elif self.lift_images:
            # Retain a bounded prefix only while a first lift may still need a replacement reference.
            if (mode in ("lift", "hold") and not guard.suspect and not self.track.has_followed
                    and len(self.lift_images) == self.console.step - guard.closed
                    and len(self.lift_images) < 8 * HOLD_RECHECK_STEPS):
                self.lift_images.append(image)
            else:
                self.lift_images.clear()
                self.approach_views.clear()
        review = (decision.level == "verify" or (
            decision.level == "normal" and guard.max_rate == 40 and check.get("status") == "stable"
            and 6. <= (check.get("translation_px") or 0) < 9. and self.console.step - self.last_review >= 5))
        if mode == "carry" and review and path is not None:
            self.last_review = self.console.step
            if self.verify_quiet_offset(check, pose, image, measured, path[self.finished_waypoints:]):
                decision = guard.last = GripDecision("slow", guard.rate, "累计偏移已复核", "保留限速，继续转运")
        if mode in ("carry", "lower", "hold") and self.track.wrist.current:
            self.motion_views.append((self.console.step, pose.copy(), copy(self.track.wrist), measured))
        else:
            self.motion_views.clear()
        rate = guard.rate if mode not in ("probe", "hold") else (0 if mode == "hold" else 40)
        control = {"phase": mode, "risk": decision.level, "rate": rate, "trend": decision.trend,
                   "reason": decision.reason, "quiet": guard.quiet, "narrow": guard.narrow}
        self.grip_diagnostic("control", control)
        if (mode not in ("probe", "hold") and previous != (decision.level, rate)
                and (rate != previous[1] or not rate)):
            change = f"后续按预演步长的 {rate}% 执行" if rate else "已停住，保持闭爪"
            self.note("grip_speed_changed", f"{decision.trend}，{change}", **control)
        if decision.rate == 0:
            return {**check, "status": "loss_suspected" if guard.suspect else
                    "unobserved" if guard.lost >= 2 else "grip_recheck",
                    "reason": decision.reason, "trend": decision.trend}
        return None

    def start_grip_control(self, after_close):
        self.motion_views = deque(maxlen=12)
        self.last_review = -100
        self.latest_images = deque(maxlen=3)
        self.grip_guard = GripGovernor(self.console.step, after_close["rgb"][self.track.key],
                                       self.measured_width_mm(after_close), self.closed_pose[2])
        self.attachment = None
        self.reference = ShoeReference.build(self.approach_views, self.source_z, self.object_height)
        if self.reference is not None:
            self.reference.closed = self.reference.estimate(after_close["rgb"][self.track.key])
        self.lift_images = [after_close["rgb"][self.track.key]]
        if self.reference is None or self.reference.closed is None:
            self.supplement_lift_reference()
        self.open_footprint = self.view.footprint.copy()
        self.open_front = self.view.front.copy() if self.view.front is not None else None
        calibrated = self.reference is not None and self.reference.closed is not None
        self.note("grip_control_started", "启用逐步滑移检查，已建立夹持参考" if calibrated
                  else "启用逐步滑移检查，三维匹配不足，偏转后不能自动更新夹持",
                  reference_ready=calibrated,
                  reference_points=len(self.reference.indices) if self.reference is not None else 0)

    def supplement_lift_reference(self):
        """Only before the first proven lift, once per grasp, using the same closed frame."""
        if not self.lift_images or self.attachment is not None or self.track.has_followed or self.grip_guard.suspect:
            return
        images, self.lift_images = self.lift_images, []
        views, self.approach_views = self.approach_views, deque(maxlen=7)
        ref = TextureReference.from_descent(views, self.source_z, self.object_height, self.view, images[0])
        if ref is None:
            return
        for image in images[1:]:
            ref.observe(image)
        if len(images) > 1 and ref.consensus(self.latest_images) is None:
            return
        self.reference = ref
        self.note("grip_texture_measured", "用下降时的多幅腕图补建闭爪参考，仍需验证鞋随腕",
                  matched_features=ref.closed.count, reprojection_px=round(ref.closed.error, 2))

    def attachment_points(self, fit):
        world = np.column_stack((self.open_footprint, np.full(len(self.open_footprint), self.source_z)))
        return fit.apply(rotation(self.reference.pose).inv().apply(world - self.reference.pose[:3]))

    def update_attachment(self, fit):
        """Rebuild the complete transform from the original view, never accumulate a duplicate shift."""
        ref = self.reference
        inv = rotation(ref.pose).inv()
        ref.pin(fit)
        self.payload = self.attachment_points(fit)
        self.attachment = fit
        pick = self.prepared[0]
        attitude = rotation(pick)
        self.view.footprint = (attitude.apply(self.payload) + pick[:3])[:, :2]
        if self.open_front is not None:
            self.local_front = fit.turn.apply(inv.apply(np.r_[self.open_front, 0.]))
            self.view.front = attitude.apply(self.local_front)[:2]
        delta, offset = fit.relative_to(ref.closed)
        self.attachment_dirty = True
        self.note("attachment_updated", "按腕图估计更新鞋姿，下一段重新预演",
                  attachment_angle_deg=round(float(np.degrees(delta.magnitude())), 2),
                  attachment_shift_mm=round(float(1000*np.linalg.norm(offset)), 2),
                  attachment_rotation_deg=delta.as_rotvec(degrees=True).round(2).tolist(),
                  matched_features=fit.count, reprojection_px=round(fit.error, 2))

    def send(self, joint, opening=None):
        kwargs = {"joints": {self.arm: joint}}
        if opening is not None:
            kwargs["grippers"] = {self.arm: opening}
        obs = self.console.send_action(self.revision, **kwargs)
        if opening is not None:
            # An object can keep the measured joint open against a closing target.
            self.grip_command = float(opening)
        return obs

    def follow(self, path, joints, *, watch=False, recover=False, remember=False, lifting=False, box_reference=None,
               opening=None):
        if opening is None and watch and self.shoe_box_placement():
            opening = 0.0
        adaptive = self.grip_guard is not None and watch and not recover
        mode = "lift" if lifting else "lower" if box_reference is not None else "carry"
        self.finished_waypoints = 0
        if adaptive:
            start = self.observe()
            targets = paced_targets(self.measured(start), start["state"][f"{self.arm}_arm_joint_state"],
                                    path, joints, self.grip_guard)
        else:
            targets = ((pt, q, i, False) for i, (pt, q) in enumerate(zip(path, joints, strict=True), 1))
        for point, joint, finished, intermediate in targets:
            if adaptive:
                if self.console.step >= self.console.limit - (len(path)-finished) - 1:
                    return {"status": "budget_limit", "reason": "剩余动作步不足以继续本段"}
                if intermediate:
                    try:
                        self.clear([point], True, box_width=self.placement_width() if mode == "lower" else None)
                    except PreviewBlocked as error:
                        return {"status": "sweep_blocked", "reason": str(error)}
            obs = self.send(joint, opening)
            self.finished_waypoints = finished
            if self.background is not None and not self.background.done():
                self.background_overlap += 1
            pose = self.measured(obs)
            if remember:
                self.traveled.append(pose)
            if not watch and self.stage == "grasping" and self.shoe_box_placement():
                self.approach_views.append((pose.copy(), obs["rgb"][f"cam_{self.arm}_wrist"]))
            if np.linalg.norm(pose[:3] - point[:3]) > 0.024:
                return {"status": "tracking_error", "pose_m": pose[:3].round(4).tolist()}
            if box_reference is not None:
                failure = self.check_box(box_reference, obs)
                if failure is not None:
                    return failure
            if watch:
                check = self.track_result = self.track.update(obs["rgb"], pose)
                width = self.measured_width_mm(obs)
                if width is not None:
                    check["gripper_width_mm"] = width
                self.grip_diagnostic("tracking", check)
                if check["status"] != "unobserved" and check["camera"] != self.track_camera:
                    self.track_camera = check["camera"]
                    camera = TRACK_CAMERAS[self.track_camera]
                    self.note("tracking_view_changed", f"持物复核采用{camera}画面", **check)
                if recover:
                    continue
                if adaptive:
                    failure = self.track_grip(obs, check, mode, path=path)
                    if failure is not None:
                        return failure
                    continue
                if check["status"] == "slipping":
                    return {**check, "status": "lift_unverified"} if lifting and not self.track.has_followed else check
                if self.track.lost >= 2:
                    return check
        return None

    def begin_landing_plan(self):
        revision, cancel = self.revision, self.cancel
        state, frames, _ = self.console.read(revision)
        model, effort = self.console.task_model, self.console.task_effort
        constraint = None
        if self.goal is not None:
            constraint = {
                "surface": self.goal.surface,
                "center_xy_m": self.goal.center.tolist() if self.goal.center is not None else None,
                "front_direction_xy": self.goal.direction.tolist() if self.goal.direction is not None else None,
                "front_tolerance_deg": self.goal.angle_tolerance,
                "box_axis_tolerance_deg": self.goal.box_axis_tolerance,
            }

        def started():
            self.console.shoe_event(revision, "background_api_started", f"{model} 后台请求已发起",
                                    model=model, effort=effort)

        self.note("background_started", "抬升／转运期间，慢层已开始后台规划放置",
                  observation_step=state["step"])
        self.background = start_readonly_plan(
            self.console, revision, cancel, self.console.api,
            {"observation": state, "box_rim_px": self.rim_pixels.tolist(),
             "item": self.item, "placement": constraint},
            frames, model=model, effort=effort, on_start=started, schema=LANDING,
            instructions=("核对已提交的放置条件和画面中的障碍。头部图像是第一张。"
                          "需要换手、改变任务目标或重排时把 requires_replan 设为 true 并解释。"
                          "有可用的同区域候选可以建议 [x,y]，否则 landing_px 返回 null。"
                          "先前画面中的夹持尚未验收。"),
        )

    def confirm_lift(self, readback, planned_end):
        pose = self.measured(readback)
        info = self.track_result
        measured_lift = float(pose[2] - self.closed_pose[2])
        end_error = float(np.linalg.norm(pose[:3] - planned_end[:3]))
        end_angle = float((rotation(pose).inv() * rotation(planned_end)).magnitude())
        passed = (info["status"] == "stable" and info.get("follows_wrist", False) and measured_lift >= 0.038
                  and end_error <= 0.012 and end_angle <= np.deg2rad(8))
        return passed, {**info, "lift_mm": round(1000 * measured_lift, 2),
                        "endpoint_error_mm": round(1000 * end_error, 2)}

    def return_to_table(self, high, pick, failure):
        self.cancel.set()
        if getattr(self, "source_obsolete", False):
            reason = "原支撑面可能已被箱子占用，保持夹持，按当前观测另选落点"
            self.stage = "observation_required"
            self.note("return_blocked", reason)
            return {"ok": False, "reason": reason, "failure": failure, "returned_to_table": False,
                    "observation_required": True, "replan": True, "possibly_holding": self.holding()}
        status = failure["status"]
        reason = "持物复核失败"
        if status == "slipping":
            reason = "持物相对夹指发生位移"
            if failure.get("rotation_evidence"):
                reason = f"持物相对夹指转动，腕部画面转角 {failure['rotation_deg']:+.1f}°"
            elif failure.get("downward_evidence"):
                reason = "腕部画面检测到物体朝重力方向滑动"
        self.note("slip_detected" if status == "slipping" else "held_stage_failed",
                  f"{reason}，先撤销放置计划并尝试放回原支撑面", **failure)
        self.stage = "recovery"
        self.phase(1, "快层预演回桌")
        actual = self.measured()
        retreat = high.copy()
        # During a failed vertical lift stay above the original clear tabletop patch.
        over_box = not self.outside_box(actual)
        retreat[2] = max(actual[2], high[2] if over_box else pick[2] + 0.035)
        up = actual.copy()
        up[2] = retreat[2]
        above = retreat.copy()
        above[2] = pick[2] + 0.025
        lowering = pick.copy()
        lowering[2] -= 0.006
        back = [point for point in reversed(self.traveled[:-1]) if point[2] >= pick[2] + 0.025]
        first = waypoints(actual, [*back, retreat] if back else [up, retreat])
        second = waypoints(retreat, [above, lowering])
        try:
            self.clear(first, True, drop_extra=0.016)
            try:
                self.clear(second, True)
            except PreviewBlocked:
                second = waypoints(retreat, [above, pick])
            j1, j2 = self.preview([(first, True, False), (second, True, False)])
            self.note("return_preview_passed", "回桌路径预演通过，保持夹爪闭合，沿已清出的路径降回桌面")
            if self.follow(first, j1, watch=True, recover=True) or self.follow(second, j2, watch=True, recover=True):
                raise PreviewBlocked("回桌动作的腕部实际跟踪偏差过大")
            if not self.track.near_original_support():
                raise PreviewBlocked("头部和抓取臂腕部画面均无法证实物体已回到原支撑面，夹爪保持当前状态")
            self.send(j2[-1], 1.0)
            self.send(j2[-1], 1.0)
            self.set_holding(False)
            exit_path = waypoints(self.measured(), [above])
            (exit_joints,) = self.preview([(exit_path, False, True)])
            if self.follow(exit_path, exit_joints, watch=True, recover=True) or not self.track.near_original_support():
                raise PreviewBlocked("夹爪已松开，但退出后无法确认物体仍在支撑面")
            self.note("returned_to_table", "夹爪松开并退出后，物体仍可见于原支撑位置",
                      support_evidence="退出后可见物体特征仍在原支撑位置")
            recovered = True
        except (PreviewBlocked, RuntimeError) as error:
            self.note("return_blocked", str(error))
            recovered = False
        self.note("replan_requested", "已将滑移与回桌结果交给慢层重新规划", recovered=recovered)
        self.stage = "recovered" if recovered else "recovery_blocked"
        return {"ok": False, "reason": "持物阶段复核未通过", "failure": failure,
                "returned_to_table": recovered, "replan": True,
                "possibly_holding": self.holding()}

    def holding(self):
        if self.staged:
            return self.console.held_objects.get(self.arm) is self
        return self.console.held_shoe

    def set_holding(self, holding):
        if self.staged:
            with self.console.changed:
                if holding:
                    self.console.check(self.revision)
                    self.console.held_objects[self.arm] = self
                elif self.holding():
                    del self.console.held_objects[self.arm]
                    self.grip_diagnostic("end")
        else:
            self.console.held_shoe = holding

    def box_reference(self):
        gray = self.rim_image()
        mask = np.zeros_like(gray)
        near = self.view.rim[np.argsort(self.view.rim[:, 1])[:2]]
        base_pixels = project(np.c_[near, np.full(2, TABLE_Z + .006)], gray.shape)
        for x, y in np.r_[self.rim_pixels, base_pixels].astype(int):
            cv2.circle(mask, (x, y), 12, 255, -1)
        points = cv2.goodFeaturesToTrack(gray, 36, 0.015, 4, mask=mask)
        return gray, points.reshape(-1, 2) if points is not None else np.empty((0, 2))

    def rim_image(self):
        if hasattr(self, "updated_rim_image"):
            return self.updated_rim_image
        return cv2.cvtColor(self.start["rgb"][HEAD], cv2.COLOR_RGB2GRAY)

    def check_box(self, reference, obs):
        first, points = reference
        latest = cv2.cvtColor(obs["rgb"][HEAD], cv2.COLOR_RGB2GRAY)
        seen, kept = track_features(first, latest, points, levels=1)
        anchors = points[kept]
        if len(anchors) < 5 or max(np.ptp(anchors, axis=0)) < 35:
            return {"status": "box_unobserved", "box_features": len(anchors)}
        shift = float(np.median(np.linalg.norm(seen - anchors, axis=1)))
        if shift >= 4.:
            return {"status": "box_moved", "box_shift_px": round(shift, 2), "box_features": len(anchors)}
        return None

    def refine_landing(self, initial_path, initial_joints, high, yaw, pitch):
        result, stats = None, {}
        reason = "后台建议尚未返回，沿用预演通过的方案"
        if self.background is not None and self.background.done():
            try:
                result, stats = self.background.result()
                reason = result["reason"]
            except Exception as error:
                reason = f"后台请求未完成：{error}"
        self.cancel.set()
        fresh = self.observe()
        gray = cv2.cvtColor(fresh["rgb"][HEAD], cv2.COLOR_RGB2GRAY)
        reference = self.rim_image() if self.shoe_box_placement() else self.view.image
        height, width = gray.shape
        # Check fixed visible rim patches in the fresh image before accepting old-frame coordinates.
        patch_scores = []
        for x, y in self.rim_pixels.astype(int):
            y0, y1, x0, x1 = max(0, y - 4), min(height, y + 5), max(0, x - 4), min(width, x + 5)
            first, second = reference[y0:y1, x0:x1], gray[y0:y1, x0:x1]
            patch_scores.append(float(np.mean(np.abs(first.astype(float) - second))))
        if self.shoe_box_placement():
            observed_rim = self.check_box(self.box_reference(), fresh) is None
        else:
            observed_rim = sum(score < 27 for score in patch_scores) >= 2
        self.note("landing_handoff", "转运后取得新画面，复核箱口和持物",
                  observed_rim=observed_rim, overlap_actions=self.background_overlap,
                  background_returned=result is not None, background_model=stats.get("model"),
                  reason=reason)
        if not observed_rim and (self.goal is None or self.goal.surface == "box"):
            raise PreviewBlocked("当前箱口关键边缘被遮挡或发生变化，不能沿用旧落点")
        if result and result.get("requires_replan"):
            raise PreviewBlocked(f"后台复核要求重新规划。{reason}")
        actual = self.measured(fresh)
        flexible_box = self.goal is None or (self.goal.surface == "box" and self.goal.center is None)
        if flexible_box and result and result["landing_px"] is not None:
            try:
                xy = unproject([result["landing_px"]], RIM_Z, gray.shape)[0, :2]
                if self.goal is None and np.linalg.norm(xy - self.view.rim.mean(axis=0)) > 0.05:
                    raise PreviewBlocked("建议落点在本次复核范围之外")
                upper, release = self.choose_landing(high, yaw, xy, pitch=pitch)
                replacement = waypoints(actual, [upper, release])
                joints, = self.preview([(replacement, True, False)])
                self.note("background_adopted", "慢层建议经过新画面复核和重新预演，采用新落点")
                return replacement, joints
            except (PreviewBlocked, ValueError, TypeError):
                self.note("background_discarded", "慢层建议未通过当前箱口或路径复核，沿用原方案")
        if self.shoe_box_placement():
            anchor = getattr(self, "resumed_landing_start", None)
            start = high if anchor is None else anchor
            if (np.linalg.norm(actual[:2] - start[:2]) > 0.009 or abs(actual[2] - start[2]) > 0.024
                    or (rotation(actual).inv() * rotation(start)).magnitude() > np.deg2rad(8)):
                raise PreviewBlocked("实际转运终点偏离预演起点，需要新计划")
            replacement = waypoints(actual, [initial_path[-1]], max_step=BOX_STEP_M)
            self.clear(replacement, True, box_width=self.placement_width())
            ik = self.console.preview(self.revision, self.arm, replacement)
            if not ik.get("ok"):
                index = ik.get("index")
                pose = replacement[index].round(5).tolist() if type(index) is int else None
                raise PreviewBlocked(f"从实测腕姿重算下探未通过。{ik.get('reason')}，点 {index}，link6 位姿 {pose}")
            self.note("measured_landing_previewed", "从实测腕姿重新预演箱内下探", steps=len(replacement))
            return replacement, ik["joints"]
        if np.linalg.norm(actual[:3] - high[:3]) > 0.009:
            raise PreviewBlocked("实际转运终点偏离预演起点，需要新计划")
        self.clear(initial_path, True)
        return initial_path, initial_joints

    def prepare_grasp(self, yaw_deg=None):
        self.phase(0, "抓取前预演")
        self.prepared = self.prepare(yaw_deg)
        _, _, _, yaw, pitch, segments, _ = self.prepared
        self.stage = "previewed"
        self.note("before_grasp_preview_passed", "合爪前的动作段预演通过",
                  lift_points=len(segments[1][0]), carry_points=len(segments[2][0]) if len(segments) > 2 else 0,
                  yaw_deg=yaw, pitch_deg=pitch, arm=self.arm, jaw_sign=self.jaw_sign)

    def prepare_held_transfer(self, request, rim_pixels=None):
        if self.stage not in ("lifted", "transported"):
            raise PreviewBlocked("先复核夹持状态，再从实测腕姿预演新的持物动作")
        cancel = self.cancel
        cancel.set()
        before = self.observe()
        actual = self.measured(before)
        new_goal = Placement.from_request(request, self.view)
        if rim_pixels is not None:
            new_rim = pixel_array(rim_pixels, 4, self.view.image.shape)
            world = unproject(new_rim, RIM_Z, self.view.image.shape)[:, :2]
            polygon = cv2.convexHull(np.float32(world)).reshape(-1, 2)
            if len(polygon) != 4 or not 0.012 <= cv2.contourArea(polygon) <= 0.11:
                raise PreviewBlocked("新画面中的箱口四角没有形成可用轮廓")
        else:
            new_rim, polygon = self.rim_pixels, self.view.rim
        prior_goal, prior_rim, prior_image = self.goal, self.view.rim, self.view.image
        self.goal, self.view.rim = new_goal, polygon
        resume = None
        try:
            pick, high, *_ = self.prepared
            above_rim = self.shoe_box_placement() and self.in_rim([actual[:2]], 0.0)
            same_support = rim_pixels is None and prior_goal is not None and new_goal.support_z == prior_goal.support_z
            same_center = same_support and np.array_equal(new_goal.center, prior_goal.center)
            resume_existing = not (self.attachment_dirty or getattr(self, "via_points", None)
                                   or getattr(self, "search_radius_mm", 0))
            if resume_existing and above_rim and same_center and len(self.prepared[5]) == 5:
                _, _, upper, yaw, pitch, parts, _ = self.prepared
                release = parts[3][0][-1]
                if (release[2] - 0.005 <= actual[2] < upper[2] - 0.024
                        and np.linalg.norm(actual[:2] - release[:2]) <= 0.009
                        and self.direction_check(release)[0]):
                    lower = waypoints(actual, [release], max_step=BOX_STEP_M)
                    retreat = waypoints(release, [upper], max_step=BOX_STEP_M)
                    groups = [([], False, True), ([], True, False), ([], True, False),
                              (lower, True, False), (retreat, False, True)]
                    prepared = pick, high, upper, yaw, pitch, groups, self.preview(groups)
                    resume = actual
            if resume is None and resume_existing and above_rim and same_support and len(self.prepared[5]) == 5:
                carry = np.asarray(self.prepared[5][2][0])
                nearest = int(np.argmin(np.linalg.norm(carry[:, :3] - actual[:3], axis=1)))
                self.repreview_after_settle(actual, carried=nearest)
                prepared = self.prepared
            elif resume is None:
                prepared = self.route_to_placement(pick, high, actual, [([], False, True), ([], True, False)])
        except (ValueError, RuntimeError):
            self.goal, self.view.rim, self.view.image = prior_goal, prior_rim, prior_image
            raise
        self.prepared = prepared
        self.attachment_dirty = False
        self.resumed_landing_start = resume
        self.rim_pixels = new_rim
        self.view.image = cv2.cvtColor(before["rgb"][HEAD], cv2.COLOR_RGB2GRAY)
        if rim_pixels is not None:
            self.updated_rim_image = self.view.image
        self.cancel, self.background, self.background_overlap = threading.Event(), None, 0
        self.stage = "lifted"
        self.note("held_transfer_previewed", "持物阶段的新路线已经预演")

    def outside_box(self, pose):
        return cv2.pointPolygonTest(self.view.rim, tuple(pose[:2]), True) <= -0.11

    @staticmethod
    def uncertain_grip(check):
        return check["status"] == "unobserved" or (
            check["status"] in ("slipping", "lift_unverified")
            and check.get("camera") is not None
            and not (check.get("downward_evidence") or check.get("rotation_evidence"))
        )

    def hold_for_observation(self, failure, completed, reason=None, *, grip_verified=False):
        self.cancel.set()
        self.stage = "lifted" if grip_verified else "observation_required"
        self.phase(completed, "闭爪保姿，等待新路线" if grip_verified else "闭爪保姿，等待新视角复核")
        if reason is None:
            reason = failure.get("reason") or ("已闭爪复核持鞋，请从当前腕姿重新预演" if grip_verified
                      else "夹持仍待确认，已保持闭爪和当前腕姿")
        short_move_ready = bool(not grip_verified and self.track.has_followed
                                and not (self.grip_guard and self.grip_guard.suspect)
                                and not failure.get("downward_evidence") and not failure.get("rotation_evidence"))
        self.note("held_observation_required", reason, grip_verified=grip_verified,
                  short_move_ready=short_move_ready, **failure)
        return {"ok": False, "reason": reason, "failure": failure, "observation_required": True,
                "grip_verified": grip_verified, "short_move_ready": short_move_ready, "returned_to_table": False,
                "possibly_holding": self.holding(), "replan": True}

    def reacquire_wrist(self, wrist, rgb, pose):
        camera = WristCamera(pose, rgb.shape)
        base = rotation(pose).apply(self.payload) + pose[:3]
        cloud = np.r_[base, base + [0, 0, self.object_height]]
        pixels = camera.project(cloud)
        visible = np.isfinite(pixels).all(axis=1)
        if visible.sum() < MIN_FEATURES:
            return False
        mask = np.zeros(rgb.shape[:2], np.uint8)
        outline = cv2.convexHull(np.clip(pixels[visible], -2000, 2000).astype(np.int32))
        cv2.fillConvexPoly(mask, outline, 255)
        colors = lab_colors(rgb)
        distance = np.min([np.linalg.norm(colors - sample, axis=2) for sample in self.view.palette], axis=0)
        mask[distance > 20.] = 0
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        corners = cv2.goodFeaturesToTrack(gray, 100, 0.008, 7, mask=cv2.erode(mask, np.ones((5, 5), np.uint8)))
        if corners is None:
            return False
        points = corners.reshape(-1, 2)
        if image_change(points, points) is None:
            return False
        depth = float(np.median(-((cloud[visible] - camera.origin) @ camera.attitude[:, 2])))
        wrist.image, wrist.points, wrist.reference = gray, points, points.copy()
        wrist.local = rotation(pose).inv().apply(camera.at_depth(points, depth) - pose[:3])
        wrist.support = rotation(self.closed_pose).apply(wrist.local) + self.closed_pose[:3]
        wrist.stationary = tuple(wrist.support + [0, 0, dz] for dz in (-0.020, 0., 0.020))
        wrist.current = True
        wrist.slipping = 0
        return True

    def probe_held_shoe(self):
        if self.grip_guard is not None and self.grip_guard.suspect:
            raise PreviewBlocked("疑似脱夹，停止搬运并核对落点")
        if self.grip_guard is not None and self.grip_guard.step != self.console.step:
            raise PreviewBlocked("暂停后已有其他动作，先闭爪原地复核，再预演短移")
        if self.stage != "observation_required" or not self.track.has_followed:
            raise PreviewBlocked("只有已提离支撑且正在保姿待观察的鞋可以尝试一次短移复核")
        if self.track_result.get("downward_evidence") or self.track_result.get("rotation_evidence"):
            raise PreviewBlocked("已出现下滑或转动证据，保持闭爪并继续观察")
        before = self.observe()
        start = self.measured(before)
        initial_width = self.measured_width_mm(before)
        wrist, camera = self.track.wrist, self.track.key
        wrist.follow(before["rgb"][camera])
        shift = wrist.small_grip_shift()
        if shift is None and not wrist.current and self.shoe_box_placement():
            wrist = copy(wrist)
            if self.reacquire_wrist(wrist, before["rgb"][camera], start):
                shift = np.zeros(3)
        if initial_width is None or not initial_width > 10. or shift is None:
            raise PreviewBlocked("当前腕部图像和开度不足以预演短移")
        rim = self.view.rim
        over_box = self.in_rim([start[:2]], 0.)
        if self.short_probe_attempted and (not over_box or getattr(self, "lateral_probe_attempted", False)):
            raise PreviewBlocked("当前暂停点的短移复核已执行，请用新视角确认")
        if over_box:
            if not self.shoe_box_placement() or start[2] < self.prepared[2][2] - 0.024:
                raise PreviewBlocked("当前腕姿缺少可复核的箱口短移段")
            lateral = np.r_[self.prepared[2][:2] - start[:2], 0.]
            if np.linalg.norm(lateral) < 0.010:
                lateral = np.r_[rim.mean(axis=0) - start[:2], 0.]
            options = [(lateral, True)] if np.linalg.norm(lateral) >= 0.010 else []
            edges = np.roll(rim, -1, axis=0) - rim
            axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
            across = np.array([-axis[1], axis[0], 0.])
            options.extend([(across, True), (-across, True)])
            if not self.short_probe_attempted:
                options.append((np.array([0., 0., 1.]), False))
        else:
            options = [(np.r_[start[:2] - rim.mean(axis=0), 0.], False)]
        # Include the original and the newly estimated contours during the diagnostic motion.
        outlines = np.vstack((self.payload, self.payload + shift))
        if self.grip_guard is not None:
            estimate = self.held_fit()
            if estimate is None:
                raise PreviewBlocked("当前腕图不足以估计鞋姿，先保持闭爪复核")
            outlines = np.vstack((outlines, self.attachment_points(estimate)))
        blocked = PreviewBlocked("箱口上方剩余平移不足以短移复核")
        for direction, lateral in options:
            delta = np.r_[direction / np.linalg.norm(direction), np.zeros(4)]
            path = [start + distance * delta for distance in (0.005, 0.010)]
            try:
                self.clear(path if over_box else [start, *path], True, payload_points=outlines)
                if not over_box:
                    self.clear(path, True, drop_extra=0.012, payload_points=outlines)
                joints, = self.preview([(path, True, False)])
            except PreviewBlocked as error:
                blocked = error
            else:
                break
        else:
            raise blocked
        self.short_probe_attempted = True
        self.lateral_probe_attempted = lateral
        self.phase(2, "闭爪短移，复核鞋是否随腕")
        message = "在箱口上方闭爪抬高取证" if over_box else "保持高度和腕姿，向箱外短移取证"
        if lateral:
            message = "在箱口上方保持高度，向预演落点短移取证"
        self.note("grip_probe_started", message, steps=len(path), requested_mm=10.0)
        for point, joint in zip(path, joints, strict=True):
            obs = self.send(joint, 0.)
            pose = self.measured(obs)
            self.traveled.append(pose)
            width = self.measured_width_mm(obs)
            evidence = wrist.short_move_evidence(start, pose, obs["rgb"][camera])
            self.grip_diagnostic("probe", evidence)
            signal = self.track_grip(obs, evidence, "probe")
            if signal:
                return self.hold_for_observation(signal, 2)
            error = float(np.linalg.norm(pose[:3] - point[:3]))
            evidence.update(camera=camera, gripper_width_mm=width,
                            motion_mm=round(float(1000 * np.linalg.norm(pose[:3] - start[:3])), 2),
                            position_error_mm=round(1000 * error, 2))
            pose_ok = (error <= 0.004
                       and (rotation(start).inv() * rotation(pose)).magnitude() <= np.deg2rad(2.0))
            width_ok = width is not None and abs(width - initial_width) <= 2.
            if not pose_ok or not width_ok or not evidence["relative_stable"]:
                return self.hold_for_observation({"status": "probe_unverified", **evidence}, 2,
                                                 "短移中的腕姿、夹爪开度或相对图像未通过复核")
        if not evidence["follows_wrist"]:
            return self.hold_for_observation({"status": "probe_unverified", **evidence}, 2,
                                             "短移的图像证据仍不足以确认鞋随腕")
        self.track.wrist = wrist
        self.track_result = self.track.update(obs["rgb"], pose)
        if not wrist.current:
            return self.hold_for_observation({"status": "probe_unverified", **evidence}, 2,
                                             "短移后无法更新持鞋特征")
        if self.grip_guard is not None:
            current = self.held_fit()
            if current is None:
                return self.hold_for_observation({"status": "attachment_unverified"}, 2,
                                                 "短移已完成，仍需复核鞋姿")
            self.update_attachment(current)
            wrist_reading = self.track.refresh_grip_reference(pose)
            self.track_result = {**self.track_result, **wrist_reading, **evidence}
            self.grip_guard.verified()
            self.note("grip_probe_verified", "短移后确认鞋随腕，已更新夹持姿态", **evidence)
            return self.hold_for_observation(self.track_result, 2, grip_verified=True)
        wrist_reading = self.track.accept_short_move_shift(pose, shift)
        self.track_result = {**self.track_result, **wrist_reading, **evidence}
        self.payload += shift
        pick = self.prepared[0]
        self.view.footprint = (rotation(pick).apply(self.payload) + pick[:3])[:, :2]
        self.note("grip_probe_verified", "短移后确认鞋随腕，已更新夹持偏移", **evidence)
        return self.hold_for_observation(self.track_result, 2, grip_verified=True)

    def finish_grip_failure(self, high, pick, failure, completed, *, recheck_stage=None):
        if self.staged and self.item == "shoe":
            if recheck_stage is not None:
                failure = self.settle_grip(pick, failure, recheck_stage)
            if failure is None:
                return self.hold_for_observation(self.track_result, completed, grip_verified=True)
            return self.hold_for_observation(failure, completed)
        if self.item == "shoe" and self.uncertain_grip(failure) and self.outside_box(self.measured()):
            return self.hold_for_observation(failure, completed)
        return self.return_to_table(high, pick, failure)

    def pause_and_recheck(self, failure, stage, lift_end):
        """Reobserve at the same target. Only an authorized free-space segment can probe."""
        guard = self.grip_guard
        if (stage not in ("lift", "transfer") or guard.suspect
                or failure.get("status") not in ("unobserved", "grip_recheck", "slipping", "lift_unverified")
                or (stage == "lift" and lift_end is None)
                or (stage == "transfer" and not self.track.has_followed)):
            return failure
        start = self.measured()
        if not self.outside_box(start):
            # Only a stationary review above the rim is allowed here. It may
            # certify travel already completed, never request a new near-box probe.
            if (stage != "transfer" or self.attachment is None
                    or (rotation(start).apply(self.payload)[:, 2] + start[2]).min() < RIM_Z + .015):
                return failure
        self.phase(1 if stage == "lift" else 2, "保持闭爪，等待鞋面变化减弱")
        self.note(f"{stage}_settle_started", "闭爪保姿，每五步复核，五组后仅对已趋稳的鞋补一组", **failure)
        retried = retried_image = False
        for group in range(6):
            if self.console.limit - self.console.step <= HOLD_RECHECK_STEPS:
                break
            if group == 5:
                if guard.quiet < 2 or guard.narrow or guard.suspect:
                    break
                self.note("hold_extension", "出现平稳趋势，保持原位再观察一组", quiet=guard.quiet)
            joint = self.observe()["state"][f"{self.arm}_arm_joint_state"]
            holds = []
            for _ in range(HOLD_RECHECK_STEPS):
                obs = self.send(joint, 0.)
                pose = self.measured(obs)
                width = self.measured_width_mm(obs)
                check = self.track_result = {**self.track.update(obs["rgb"], pose), "gripper_width_mm": width}
                self.grip_diagnostic("hold", check)
                signal = self.track_grip(obs, check, "hold")
                if (guard.suspect or guard.narrow >= 2 or width is None or width <= 10
                        or not np.isfinite(pose).all() or np.linalg.norm(pose[:3] - start[:3]) > .004
                        or (rotation(start).inv()*rotation(pose)).magnitude() > np.deg2rad(2.)
                        or self.track.key not in obs["rgb"]):
                    return signal or {"status": "hold_unverified", "gripper_width_mm": width}
                holds.append((pose.copy(), width, obs["rgb"][self.track.key]))
            self.note("hold_window", f"保姿第 {group+1} 组，连续平稳 {guard.quiet} 步",
                      steps=HOLD_RECHECK_STEPS, quiet=guard.quiet, gripper_width_mm=width)
            if guard.quiet < HOLD_RECHECK_STEPS:
                continue
            if stage == "transfer":
                pending = self.prepared[5][2][0][self.finished_waypoints:]
                if (guard.last.rate > 0 and self.verify_quiet_offset(
                        check, pose, holds[-1][2], width, pending)):
                    self.resume_same_route = True
                    return None
                if not self.outside_box(pose):
                    return failure
                return self.check_carry_pause(holds, failure)
            outcome = self.recheck_interrupted_lift(holds, lift_end, failure)
            if outcome and outcome.get("retry_image") and not retried_image and group < 5:
                # A fresh set of stationary images can restore identity. It never grants motion.
                retried_image = True
                self.note("lift_patch_retry", "鞋姿补测一致，闭爪原位再采一组，仍需重新识别同一片鞋面")
                continue
            if not (outcome and outcome.get("reseat") and not retried and group < 5):
                return outcome
            # A supported tip can settle again in the first few mm. No new
            # movement until the same quiet, image, width and sweep tests pass.
            retried = True
            start = self.measured()
            guard.quiet = 0
            self.note("lift_reseat", "试抬起步时鞋面微动，先保姿，稳定后最多再复核一次")
        self.note(f"{stage}_settle_rejected", "保姿复核仍有变化或剩余动作步不足")
        return failure

    def held_fit(self):
        if self.reference is None or self.reference.closed is None:
            return None
        return self.reference.consensus(self.latest_images)

    def review_attachment(self, *, at_rim):
        """Compare the latest measured transform with the one used to preview the next segment."""
        guard = self.grip_guard
        if guard is None:
            return None
        where = "箱口" if at_rim else "试抬结束"
        if (guard.suspect or guard.rate <= 0 or guard.step != self.console.step
                or self.track_result.get("status") != "stable" or not self.track_result.get("follows_wrist")):
            return self.hold_for_observation(self.track_result, 2, f"{where}未确认鞋随腕，保持闭爪")
        current = self.held_fit()
        if current is None:
            return self.hold_for_observation({"status": "attachment_unverified"}, 2,
                                             f"{where}无法核实当前鞋姿，保持闭爪")
        turn, shift = current.relative_to(self.attachment or self.reference.closed)
        angle = float(np.degrees(turn.magnitude()))
        offset = float(1000 * np.linalg.norm(shift))
        changed = angle > (3. if at_rim else 2.) or offset > 2.
        if changed:
            self.update_attachment(current)
            guard.verified()
            if at_rim:
                return self.hold_for_observation(self.track_result, 2, "箱口鞋姿已变化，请重新预演下探",
                                                 grip_verified=True)
        else:
            self.note("attachment_checked", f"{where}复核，鞋姿与预演一致",
                      attachment_angle_deg=round(angle, 2), attachment_shift_mm=round(offset, 2))
        return None

    def confirm_probe(self, wrist, width, reading, code, details):
        fit = self.held_fit()
        if fit is None:
            self.note("attachment_unverified", "无法从连续腕图估计夹持变化，保留当前闭爪姿态")
            return {"status": "attachment_unverified", "camera": self.track.key}
        self.update_attachment(fit)
        self.track.wrist, self.track.last_wrist = wrist, reading
        self.track.has_followed, self.track.lost = True, 0
        self.track_camera = self.track.key
        self.track_result = {**reading, "camera": self.track.key, "gripper_width_mm": width}
        self.grip_guard.verified()
        self.note(code, "短移已确认鞋随腕，限速并重新预演", **details)
        return None

    def check_carry_pause(self, holds, failure):
        start, initial, image = holds[-1]
        wrist = copy(self.track.wrist)
        if (np.ptp([w for _, w, _ in holds]) > 2. or not self.reacquire_wrist(wrist, image, start)
                or not wrist.match_closed_patch(self.track.closed_patch, self.closed_pose, start, initial)
                or not all(wrist.short_move_evidence(start, p, im)["relative_stable"] for p, _, im in holds[-3:-1])):
            return failure
        fit = self.held_fit()
        if fit is None:
            return failure
        # Probe along an unconsumed straight section, never toward an unpreviewed target.
        pending = self.prepared[5][2][0][self.finished_waypoints:]
        target = next((p for p in pending if np.linalg.norm(p[:3]-start[:3]) >= .010), None)
        if target is None or (rotation(start).inv()*rotation(target)).magnitude() > np.deg2rad(2):
            return failure
        delta = target[:3] - start[:3]
        delta /= np.linalg.norm(delta)
        path = [start + np.r_[i*.002*delta, np.zeros(4)] for i in range(1, 6)]
        if not all(self.outside_box(point) for point in path):
            return failure
        outlines = np.vstack((self.payload, self.attachment_points(fit)))
        try:
            self.clear([start, *path], True, drop_extra=.012, payload_points=outlines)
            joints, = self.preview([(path, True, False)])
        except PreviewBlocked as error:
            return {"status": "probe_blocked", "reason": str(error)}
        self.note("transfer_probe_started", "在箱外沿原方向闭爪试移 10 mm", steps=len(path))
        for target, joint in zip(path, joints, strict=True):
            obs = self.send(joint, 0.)
            pose, width = self.measured(obs), self.measured_width_mm(obs)
            current = obs["rgb"][self.track.key]
            evidence = wrist.short_move_evidence(start, pose, current)
            self.grip_diagnostic("probe", evidence)
            signal = self.track_grip(obs, evidence, "probe")
            if (signal or not evidence["relative_stable"] or np.array_equal(current, image)
                    or width is None or abs(width-initial) > 2 or width <= 10
                    or not np.isfinite(pose).all() or np.linalg.norm(pose[:3]-target[:3]) > .004
                    or (rotation(start).inv()*rotation(pose)).magnitude() > np.deg2rad(2)):
                return signal or {"status": "probe_unverified", **evidence}
            image = current
        wrist.follow(current)
        reading = wrist.measure(pose)
        if not evidence.get("follows_wrist") or reading["status"] != "stable":
            return {"status": "probe_unverified", **evidence}
        # For a lateral probe the stationary test is the short-motion parallax test.
        return self.confirm_probe(wrist, width, {**reading, "follows_wrist": True},
                                  "grip_probe_verified", evidence)

    def recheck_interrupted_lift(self, holds, end, failure):
        """Use only the remaining vertical trial stroke to test a newly identified shoe."""
        start, width, image = holds[-1]
        camera = self.track.key
        details = {"camera": camera, "gripper_width_mm": width}

        def reject(reason):
            self.note("lift_probe_rejected", reason, **details)
            return {**failure, "reason": reason, "lift_probe": dict(details, reason=reason)}

        if (not self.outside_box(start) or np.linalg.norm(start[:2] - end[:2]) > .004
                or np.linalg.norm(start[:2] - self.closed_pose[:2]) > .004
                or (rotation(start).inv() * rotation(end)).magnitude() > np.deg2rad(2.)):
            return reject("当前腕姿不在箱外竖直试抬段内")
        if any(w is None or not 10. < w <= 1000 * X5_MAX_GAP_M for _, w, _ in holds) or (
                np.ptp([w for _, w, _ in holds]) > 2.):
            return reject("保姿时夹指开度不足或仍在变化")
        wrist = copy(self.track.wrist)
        if not (self.reacquire_wrist(wrist, image, start)
                and wrist.match_closed_patch(self.track.closed_patch, self.closed_pose, start, width)):
            refused = reject("未能从闭爪时的腕图重新识别同一片鞋面")
            if (isinstance(getattr(self, "reference", None), TextureReference)
                    and self.grip_guard is not None and not self.grip_guard.suspect and not self.grip_guard.narrow
                    and self.grip_guard.quiet >= HOLD_RECHECK_STEPS and self.held_fit() is not None):
                refused["retry_image"] = True
            return refused
        details["matched_features"] = len(wrist.points)
        tail = [wrist.short_move_evidence(start, pose, rgb) for pose, _, rgb in holds[-3:-1]]
        if not all(sample["relative_stable"] for sample in tail):
            return reject("已匹配到鞋面，但保姿末三帧仍不稳定")
        details["hold_drift_px"] = max(sample["probe_drift_px"] for sample in tail)
        self.note("lift_patch_reacquired", "保姿时重新识别出鞋面，尚未确认离桌", **details)

        adaptive = self.grip_guard is not None
        rise = min(.030 if adaptive else .020, float(end[2] - start[2]))
        count = int(np.ceil(rise / .002)) if adaptive else 4
        if rise < .015 or self.console.limit - self.console.step < count:
            return reject("剩余竖直试抬距离或动作步不足以核对随腕运动")
        path = [start + np.r_[0., 0., dz, np.zeros(4)] for dz in np.linspace(rise / count, rise, count)]
        outlines = None
        if adaptive:
            fit = self.held_fit()
            if fit is None and getattr(self, "lift_images", None):
                self.supplement_lift_reference()
                fit = self.held_fit()
            if fit is None:
                return reject("连续腕图不能稳定估计夹持变化")
            outlines = np.vstack((self.payload, self.attachment_points(fit)))
            if isinstance(self.reference, TextureReference):
                self.reference.pin_hold(fit, image)
                rotation_diff, displacement = fit.relative_to(self.reference.closed)
                details["attachment_angle_deg"] = round(float(np.degrees(rotation_diff.magnitude())), 2)
                details["attachment_shift_mm"] = round(float(1000 * np.linalg.norm(displacement)), 2)
                self.note("lift_attachment_measured", "静止偏转已补测，保留闭爪参考，待竖直短移复核", **details)
        try:
            self.clear(path, True, drop_extra=.012, payload_points=outlines)
            joints, = self.preview([(path, True, False)])
        except PreviewBlocked as error:
            return reject(f"竖直复核段未通过预演。{error}")
        self.phase(1, "闭爪竖直试抬，复核鞋是否随腕")
        self.note("lift_probe_started", "在剩余试抬范围内逐步竖直复核", steps=len(path),
                  requested_mm=round(rise * 1000, 2), **details)
        previous = image
        for point, joint in zip(path, joints, strict=True):
            obs = self.send(joint, 0.)
            pose, measured = self.measured(obs), self.measured_width_mm(obs)
            current = obs["rgb"][camera]
            evidence = wrist.short_move_evidence(start, pose, current)
            self.grip_diagnostic("probe", evidence)
            dz = float(pose[2] - start[2])
            details.update(evidence, gripper_width_mm=measured, probe_lift_mm=round(dz * 1000, 2))
            if (not np.isfinite(pose).all() or np.linalg.norm(pose[:3] - point[:3]) > .004
                    or (rotation(start).inv() * rotation(pose)).magnitude() > np.deg2rad(2.)
                    or measured is None or not measured > 10. or abs(measured - width) > 2.):
                return reject("竖直复核时实测腕姿或夹指开度异常")
            signal = self.track_grip(obs, evidence, "probe") if adaptive else None
            if np.array_equal(previous, current):
                return reject("竖直复核时腕图未更新")
            if adaptive and (signal or self.grip_guard.vision.last_alert == self.console.step):
                return reject("试抬期间再次出现明显变化或连续观测不足")
            if not evidence["relative_stable"]:
                response = reject("竖直复核时鞋面相对夹指不稳定")
                if (adaptive and 0 < dz <= .006 and end[2] - pose[2] >= .020
                        and 2.5 < evidence.get("probe_drift_px", 0) <= 5.
                        and abs(measured - width) <= .5 and not evidence.get("stays_at_support")
                        and not self.grip_guard.narrow and not self.grip_guard.suspect):
                    current_fit = self.held_fit()
                    if current_fit is not None:
                        turn, shift = current_fit.relative_to(fit)
                        if turn.magnitude() <= np.deg2rad(2.) and np.linalg.norm(shift) <= .001:
                            response["reseat"] = True
                return response
            previous = current.copy()
            if adaptive:
                if point[2] - start[2] < min(.020, rise) - 1e-6:
                    continue
                candidate = copy(wrist)
                candidate.follow(current)
                reading = candidate.measure(pose)
                details["table_error_px"] = reading.get("table_error_px")
                if (dz < .015 or not evidence["follows_wrist"] or reading["status"] != "stable"
                        or reading.get("downward_evidence") or reading.get("rotation_evidence")
                        or reading.get("residual_px", 10) >= 9 or reading.get("translation_px", 10) >= 9):
                    return reject("竖直短移未通过随腕复核")
                if reading.get("follows_wrist"):
                    return self.confirm_probe(candidate, measured, reading, "lift_probe_verified", details)
                if reading.get("table_error_px") is None or reading.get("moved_from_table"):
                    return reject("无法确认鞋面与夹指稳定同步")
                self.note("lift_more_parallax", "鞋面平稳但静止预测差距仍不足", **details)
        if adaptive:
            return reject("到达本次竖直复核上限，仍无法排除鞋留在桌上")
        wrist.follow(current)
        reading = wrist.measure(pose)
        if (dz < .015 or not evidence["follows_wrist"] or not reading.get("follows_wrist")
                or reading["status"] != "stable"):
            return reject("竖直复核的运动或图像证据不足以排除鞋仍在桌面")
        # Commit only the verified image reference. A homography does not identify the 3D attachment.
        self.track.wrist, self.track.last_wrist = wrist, reading
        self.track.has_followed, self.track.lost = True, 0
        self.track_camera = camera
        self.track_result = {**reading, "camera": camera, "gripper_width_mm": measured}
        self.note("lift_probe_verified", "竖直复核确认鞋随腕，沿用抓取时估计的鞋轴和轮廓", **details)
        return None

    def settle_grip(self, pick, failure, stage, *, lift_end=None):
        if self.grip_guard is not None and stage in {"lift", "transfer", "place"}:
            return self.pause_and_recheck(failure, stage, lift_end)
        if (self.item != "shoe" or not self.uncertain_grip(failure)
                or self.console.limit - self.console.step <= HOLD_RECHECK_STEPS):
            return failure
        obs = self.observe()
        start_pose = self.measured(obs)
        if not self.staged and not self.outside_box(start_pose):
            return failure
        joint = obs["state"][f"{self.arm}_arm_joint_state"]
        self.note(f"{stage}_settle_started", "鞋夹持待复核，保持闭爪补采五步观测", **failure)
        samples, lost_frames = [], []
        allow_reacquire = (lift_end is not None and stage == "lift" and self.stage == "grasping"
                           and self.staged and failure["status"] == "unobserved" and not self.track.has_followed
                           and not failure.get("downward_evidence") and not failure.get("rotation_evidence"))
        wrist_camera = f"cam_{self.arm}_wrist"
        for _ in range(HOLD_RECHECK_STEPS):
            obs = self.send(joint, 0.0)
            pose = self.measured(obs)
            width = self.measured_width_mm(obs)
            check = self.track_result = {**self.track.update(obs["rgb"], pose), "gripper_width_mm": width}
            self.grip_diagnostic("hold", check)
            if self.grip_guard is not None:
                signal = self.track_grip(obs, check, "hold")
                if self.grip_guard.suspect or self.grip_guard.narrow >= 2:
                    return signal or failure
            if check["status"] == "slipping" and (check.get("downward_evidence") or check.get("rotation_evidence")):
                return check
            if (np.linalg.norm(pose[:3] - start_pose[:3]) > 0.004
                    or (rotation(start_pose).inv() * rotation(pose)).magnitude() > np.deg2rad(2.0)):
                self.note(f"{stage}_settle_rejected", "保姿时腕姿变化过大", **check)
                return failure
            camera = check.get("camera")
            if (allow_reacquire and check["status"] == "unobserved" and camera is None
                    and wrist_camera in obs["rgb"]):
                lost_frames.append((pose.copy(), width, obs["rgb"][wrist_camera].copy()))
            usable = check["status"] == "stable" and check.get("follows_wrist")
            wrist_visible = (camera == wrist_camera and check.get("moved_from_table")
                             and not check.get("downward_evidence")
                             and abs(check.get("scale_change_pct", 0.0)) < 12.0)
            if samples and samples[-1]["camera"] != camera:
                samples.clear()
            if camera is None or width is None or width <= 10.0 or not (usable or wrist_visible):
                samples.clear()
                continue
            samples.append({"camera": camera, "stable": bool(usable), "gripper_width_mm": width,
                            "xy_px": check.get("translation_xy_px"), "rotation_deg": check.get("rotation_deg"),
                            "scale_change_pct": check.get("scale_change_pct")})
        if len(lost_frames) == HOLD_RECHECK_STEPS and not self.track.has_followed:
            return self.recheck_interrupted_lift(lost_frames, lift_end, failure)
        tail = samples[-3:]
        if len(tail) < 3 or np.ptp([s["gripper_width_mm"] for s in tail]) > 2.0:
            self.note(f"{stage}_settle_rejected", "保姿后仍缺少连续、开度稳定的持物观测", samples=samples)
            return failure
        if tail[-1]["camera"] == wrist_camera:
            if (np.linalg.norm(np.ptp([s["xy_px"] for s in tail], axis=0)) > 1.5
                    or np.ptp([s["rotation_deg"] for s in tail]) > 1.0
                    or np.ptp([s["scale_change_pct"] for s in tail]) > 2.0):
                self.note(f"{stage}_settle_rejected", "保姿后鞋相对夹指仍在变化", samples=samples)
                return failure
        if self.grip_guard is not None:
            # An explicit hold request is never an implicit motion permit.
            if (not self.track.has_followed or self.grip_guard.quiet < HOLD_RECHECK_STEPS
                    or self.grip_guard.suspect or not all(s["stable"] for s in tail)):
                return failure
            fit = self.held_fit()
            if fit is None:
                return {"status": "attachment_unverified", "reason": "保姿后仍无法核实鞋姿"}
            self.update_attachment(fit)
            self.grip_guard.verified()
        if all(s["stable"] for s in tail):
            self.note(f"{stage}_settle_verified", "保姿期间重新确认鞋随腕且开度稳定", samples=samples)
            return None
        change = self.track.wrist.settled_correction(pose)
        if change is None:
            self.note(f"{stage}_settle_rejected", "腕部图像无法确认新的夹持偏移", samples=samples)
            return failure
        wrist = self.track.accept_settled_correction(pose, change)
        self.track_result = {**check, **wrist}
        if not wrist.get("follows_wrist"):
            self.note(f"{stage}_settle_rejected", "保姿后仍无法确认鞋已离开支撑面", samples=samples)
            return failure
        previous_center = self.payload.mean(axis=0)
        self.payload = adjust_held_points(self.payload, pose, change)
        pick_attitude = rotation(pick)
        self.view.footprint = (pick_attitude.apply(self.payload) + pick[:3])[:, :2]
        if self.local_front is not None:
            points = adjust_held_points(np.vstack((np.zeros(3), self.local_front)), pose, change)
            self.local_front = points[1] - points[0]
            self.view.front = pick_attitude.apply(self.local_front)[:2]
        self.note(f"{stage}_settle_verified", "保姿复核通过，已更新腕部到鞋的平面偏移",
                  samples=samples, gripper_width_mm=width,
                  attachment_shift_mm=round(float(1000 * np.linalg.norm(self.payload.mean(axis=0) - previous_center)), 2))
        return None

    def repreview_after_settle(self, actual, carried=0):
        pick, high, upper, yaw, pitch, segments, _ = self.prepared
        prefix = [([], False, True), ([], True, False)]
        if carried and getattr(self, "resume_same_route", False) and not self.attachment_dirty:
            pending = segments[2][0][carried:]
            if len(pending) == 0:
                raise PreviewBlocked("转运已经到达末端，请从当前腕姿复核下探")
            remainder = waypoints(actual, [pending[0]]) + list(pending[1:])
            groups = [*prefix, (remainder, True, False), *segments[3:]]
            controls = self.preview(groups)
            self.prepared = pick, high, upper, yaw, pitch, groups, controls
            self.note("carry_resumed", "保姿后已用实测腕姿重新预演剩余路径，继续限速转运")
            return
        if self.attachment_dirty and self.shoe_box_placement():
            # Search around the original request, never around an already shifted candidate.
            if carried and getattr(self, "via_points", None):
                raise PreviewBlocked("已走过部分指定关键点，需要基于当前腕姿重新提交剩余关键点")
            step = self.console.step
            old_goal = self.goal
            self.goal = getattr(self, "requested_placement", self.goal)
            self.search_radius_mm = getattr(self, "requested_radius", 0)
            self.attempts = attempts = Attempts()
            try:
                self.prepared = self.route_to_placement(pick, high, actual, prefix)
            except PreviewBlocked as error:
                self.goal = old_goal
                self.console.publish_paths(self.revision, self.arm, "grip_replan", step, attempts, error=error)
                raise
            finally:
                self.attempts = None
                self.search_radius_mm = 0
            self.console.publish_paths(self.revision, self.arm, "grip_replan", step, attempts)
            self.attachment_dirty = False
            self.resumed_landing_start = None
            return
        carry, lower, retreat = segments[2:]
        release = lower[0][-1]
        footprint = (rotation(release).apply(self.payload) + release[:3])[:, :2]
        flexible_box = self.goal is None or (self.goal.surface == "box" and self.goal.center is None)
        if flexible_box and self.in_rim(footprint, 0.004) and self.direction_check(release)[0]:
            pending = carry[0][carried:] or carry[0][-1:]
            remaining = [*prefix, (waypoints(actual, [pending[0]]) + pending[1:], True, False), lower, retreat]
            try:
                joints = self.preview(remaining)
                self.prepared = pick, high, upper, yaw, pitch, remaining, joints
                return
            except PreviewBlocked:
                pass
        self.prepared = self.route_to_placement(pick, high, actual, prefix)

    def execute_grasp(self, continue_transfer=False):
        pick, high, _, _, _, segments, joints = self.prepared
        approach, lift = (segment[0] for segment in segments[:2])
        ja, jl = joints[:2]
        close_steps = 13 if self.staged and self.item == "shoe" and getattr(self, "grasp_pitch", 0.) else 2
        if self.staged and len(approach) + len(lift) + close_steps + 1 > self.console.limit - self.console.step:
            raise PreviewBlocked("剩余官方动作步不足以完成抓取和试抬")
        self.stage = "grasping"
        if self.staged:
            current = self.observe()
            opening = current["state"][f"{self.arm}_ee_joint_state"][0]
            if opening < 0.99:
                self.clear([self.measured(current)], False, open_jaw=True)
                self.console.send_action(self.revision, joints={}, grippers={self.arm: 1.0})
        if self.follow(approach, ja):
            self.note("replan_requested", "空夹爪靠近时末端复核失败，交给慢层")
            return {"ok": False, "reason": "需要重新规划抓取进场"}
        before_close = self.observe()
        self.closed_pose = self.measured(before_close)
        self.track = ShoeGripObservation(self.view, before_close["rgb"], self.closed_pose, self.arm)
        ready = self.track.ready()
        if ready is None:
            raise PreviewBlocked("合爪前头部和腕部均未找到足够的物体特征")
        self.track_camera = ready["camera"]
        message = ("合爪前物体跟踪已建立" if self.track_camera == HEAD else "头部被遮挡，合爪前改用抓取臂腕部")
        self.note("grasp_tracking_ready", message, **ready)
        self.phase(1, "合爪、抬升并复核")
        self.set_holding(True)
        for _ in range(close_steps):
            after_close = self.send(ja[-1], 0.0)
        self.closed_pose = self.measured(after_close)
        self.track.anchor(after_close["rgb"], self.closed_pose)
        self.grip_diagnostic("anchor", after_close)
        if self.shoe_box_placement():
            self.start_grip_control(after_close)
        closed_width = self.measured_width_mm(after_close)
        if closed_width is not None:
            self.note("gripper_width_measured", f"合爪后夹指实测开度 {closed_width:.1f} mm", gripper_width_mm=closed_width)
        if self.grip_guard is not None and (
                closed_width is None or not np.isfinite(closed_width) or closed_width <= 10.):
            self.grip_guard.suspect = closed_width is not None and closed_width <= 2.
            self.grip_guard.rate = 0
            return self.hold_for_observation({"status": "grip_width_unverified"}, 1,
                                             "闭爪后开度未知或接近空爪，暂停试抬")
        if len(segments) > 2:
            self.begin_landing_plan()
        failure = self.follow(lift, jl, watch=True, lifting=True)
        if self.item == "shoe" and failure is None and self.track_result["status"] == "unobserved":
            failure = self.track_result
        settled = False
        if failure is not None:
            failure = self.settle_grip(pick, failure, "lift", lift_end=lift[-1])
            settled = failure is None
        if settled:
            remaining_lift = waypoints(self.measured(), [lift[-1]],
                                       max_step=.005 if self.grip_guard is not None else .012)
            try:
                (remaining_joints,) = self.preview([(remaining_lift, True, False)])
            except PreviewBlocked as error:
                failure = {"status": "lift_unverified", "reason": str(error)}
            else:
                failure = self.follow(remaining_lift, remaining_joints, watch=True, lifting=True)
        if failure is not None:
            return self.finish_grip_failure(high, pick, failure, 1)
        lifted = self.observe()
        passed, report = self.confirm_lift(lifted, lift[-1])
        if not passed:
            if self.item == "shoe" and (self.staged or report["status"] == "unobserved"):
                return self.finish_grip_failure(high, pick, report, 1)
            return self.return_to_table(high, pick, {"status": "lift_unverified", **{
                key: value for key, value in report.items() if key != "status"}})
        if self.grip_guard is not None:
            self.lift_images.clear()
            self.approach_views.clear()
        pending = self.review_attachment(at_rim=False)
        if pending is not None:
            return pending
        camera = TRACK_CAMERAS.get(report.get("camera"), "视觉")
        suffix = "，直接接续已授权的转运" if continue_transfer else ""
        self.note("lift_verified", f"{camera}复核试抬通过{suffix}", **report)
        self.stage = "lifted"
        if (settled or self.attachment_dirty) and len(segments) > 2:
            try:
                self.repreview_after_settle(self.measured(lifted))
            except PreviewBlocked as error:
                self.cancel.set()
                self.note("replan_requested", f"夹持已复核，剩余转运需要新路线。{error}")
                if self.attachment_dirty:
                    return self.hold_for_observation({"status": "route_unverified"}, 2, str(error), grip_verified=True)
                return {"ok": False, "lift_verified": True, "possibly_holding": True, "reason": str(error)}
            self.note("settled_transfer_previewed", "基于更新后的持鞋位置重新预演转运和撤离")
        if continue_transfer:
            result = self.execute_transfer()
            return {**result, "lift_verified": True, "lift_evidence": report}
        return {"ok": True, "lift_verified": True, "lift_evidence": report}

    def execute_transfer(self):
        pick, high, _, _, _, segments, joints = self.prepared
        if len(segments) <= 2:
            raise PreviewBlocked("这条预案只包含抓取和试抬，需要先预演持物路线")
        if self.attachment_dirty:
            raise PreviewBlocked("夹持关系已更新，需要重新预演转运")
        if self.grip_guard is not None and self.grip_guard.rate <= 0:
            raise PreviewBlocked("持鞋状态仍待复核，暂停搬运")
        self.short_probe_attempted = self.lateral_probe_attempted = False
        self.stage = "carrying"
        self.resume_same_route = False
        if self.background is None:
            self.begin_landing_plan()
        self.phase(2, "转运，慢层并行检查放置条件")
        self.note("transfer_started", "开始执行已预演的转运")
        started_at = len(self.traveled)
        failure = self.follow(segments[2][0], joints[2], watch=True, remember=True)
        if failure is not None:
            failure = self.settle_grip(pick, failure, "transfer")
            if failure is not None:
                return self.finish_grip_failure(high, pick, failure, 2)
            actual = self.measured()
            if self.staged and not self.resume_same_route and not self.outside_box(actual):
                return self.hold_for_observation(self.track_result, 2, grip_verified=True)
            try:
                completed = self.finished_waypoints if self.grip_guard is not None else len(self.traveled) - started_at
                self.repreview_after_settle(actual, carried=completed)
            except PreviewBlocked as error:
                return self.hold_for_observation({"status": "route_unverified"}, 2, str(error), grip_verified=True)
            _, _, _, _, _, segments, joints = self.prepared
            path, controls = segments[2][0], joints[2]
            probe = 0 if self.resume_same_route else min(2, len(path))
            if len(path) == 0 or not all(self.outside_box(point) for point in path[:probe]):
                return self.hold_for_observation({"status": "outside_probe_unavailable"}, 2,
                                                 "剩余路径缺少箱外短移段，保持闭爪并请求重新预演",
                                                 grip_verified=True)
            if probe:
                self.note("transfer_probe_started", "已从实测腕姿重新预演，先在箱外短移复核", steps=probe)
                failure = self.follow(path[:probe], controls[:probe], watch=True, remember=True)
                if failure is not None:
                    return self.finish_grip_failure(high, pick, failure, 2, recheck_stage="transfer")
                if not self.track_result.get("follows_wrist"):
                    return self.hold_for_observation(self.track_result, 2, "箱外短移后仍无法确认鞋随夹爪移动")
                self.note("transfer_probe_verified", "箱外短移后仍确认鞋随腕移动")
            failure = self.follow(path[probe:], controls[probe:], watch=True, remember=True)
            if failure is not None:
                return self.finish_grip_failure(high, pick, failure, 2, recheck_stage="transfer")
        pending = self.review_attachment(at_rim=True)
        if pending is not None:
            return pending
        self.stage = "transported"
        self.phase(3, "用新观测复核放置")
        orientation = self.orientation_evidence(self.measured(), observed=True)
        self.note("transfer_verified", "转运完成，回传世界坐标朝向估计和三路画面", orientation=orientation)
        return {"ok": True, "lift_verified": True, "transferred": True, "orientation": orientation}

    def execute_place(self):
        pick, high, upper, yaw, pitch, segments, joints = self.prepared
        self.short_probe_attempted = self.lateral_probe_attempted = False
        landing, jd = segments[3][0], joints[3]
        narrow = self.shoe_box_placement()
        box_reference = self.box_reference() if narrow else None
        try:
            try:
                landing, jd = self.refine_landing(landing, jd, upper, yaw, pitch)
                step = BOX_STEP_M if narrow else 0.012
                exit_path = waypoints(landing[-1], [upper], max_step=step)
                width = min(self.placement_width() + RELEASE_GAP_M, X5_MAX_GAP_M) if narrow else None
                self.clear(exit_path, False, open_jaw=True, box_width=width)
                reserve = 24 if self.grip_guard is not None else 8
                if narrow and len(landing) + len(exit_path) + reserve > self.console.limit - self.console.step:
                    raise PreviewBlocked("剩余官方动作步不足以完成下探和撤腕")
            except PreviewBlocked as error:
                if self.staged:
                    self.note("replan_requested", str(error))
                    return {"ok": False, "reason": str(error), "replan": True, "possibly_holding": True}
                return self.return_to_table(high, pick, {"status": "landing_blocked", "reason": str(error)})
            self.stage = "placing"
            failure = self.follow(landing, jd, watch=True, remember=True, box_reference=box_reference)
            if failure is not None:
                if failure["status"] in ("box_moved", "box_unobserved"):
                    return self.hold_for_observation(failure, 3, "箱口位置变化或暂时不可见，已停在当前下探点")
                if self.staged and self.item == "shoe":
                    return self.finish_grip_failure(high, pick, failure, 3, recheck_stage="place")
                return self.return_to_table(high, pick, failure)
            observed = self.observe()
            observed_pose = self.measured(observed)
            if narrow:
                if self.grip_guard is not None and (self.track_result.get("status") != "stable"
                                                    or not self.track_result.get("follows_wrist")):
                    return self.hold_for_observation(self.track_result, 3, "下探末段持鞋状态未确认，暂停松爪")
                exit_path = waypoints(observed_pose, [upper], max_step=BOX_STEP_M)
                width = self.measured_width_mm(observed)
                if width is None:
                    return self.hold_for_observation({"status": "gripper_width_unavailable"}, 3,
                                                     "缺少实测开度，已保持闭爪等待复核")
                held_width = width / 1000
                for extra in (RELEASE_GAP_M, 0.004, 0.002):
                    width = min(held_width + extra, X5_MAX_GAP_M)
                    try:
                        self.clear([observed_pose, *exit_path], False, box_width=width)
                        self.clear([exit_path[-1]], False, open_jaw=True)
                    except PreviewBlocked as error:
                        reason = str(error)
                    else:
                        break
                else:
                    return self.hold_for_observation({"status": "retreat_blocked"}, 3, reason,
                                                     grip_verified=True)
            exit_check = self.console.preview(self.revision, self.arm, exit_path)
            if not exit_check.get("ok"):
                if self.staged and self.item == "shoe":
                    verified = (self.track_result["status"] == "stable"
                                and self.track_result.get("follows_wrist", False))
                    return self.hold_for_observation({"status": "retreat_blocked", **exit_check}, 3,
                                                     "撤腕预演受阻，已保持闭爪", grip_verified=verified)
                return self.return_to_table(high, pick, {"status": "retreat_blocked", **exit_check})
            allowed, direction = self.direction_check(observed_pose)
            orientation = self.orientation_evidence(observed_pose, observed=True)
            if not allowed:
                self.stage = "transported"
                reason = "实测腕姿和持物方向估计未满足提交的朝向条件，保持夹持并交回慢层"
                self.note("replan_requested", reason, orientation=orientation, **direction)
                return {"ok": False, "reason": reason, "replan": True, "possibly_holding": True,
                        "orientation": orientation, **direction}
            if narrow:
                retreat = self.withdraw_with_small_opening(observed, width, exit_path, exit_check["joints"], box_reference)
                if retreat is not None:
                    return retreat
            else:
                self.send(jd[-1], 1.0)
                self.send(jd[-1], 1.0)
                self.set_holding(False)
                retreat = self.follow(exit_path, exit_check["joints"])
            self.stage = "released"
            in_box = self.goal is None or self.goal.surface == "box"
            self.note("released_in_box" if in_box else "released_on_table",
                      "已按预演松爪，用新三路画面检查物体位置、朝向和支撑",
                      orientation_before_release=orientation, **direction)
            self.phase(4, "等待按当前指令验收")
            return {"ok": retreat is None, "released": True, "retreated": retreat is None,
                    "visual_acceptance_required": True, "orientation_before_release": orientation, **direction,
                    "note": "用松爪并退出后的三路画面核对物体位置、方向与真实支撑"}
        finally:
            self.cancel.set()

    def observe_release(self, hold, opening, width, box_reference):
        """Wait with the narrow opening fixed, then reacquire texture on the settled shoe."""
        self.note("release_observing", "保持松爪开度，等鞋面稳定后再验证分离")
        stable = 0
        reference = None
        for n in range(1, 17):
            current = self.send(hold, opening)
            failure = self.check_box(box_reference, current)
            if failure is not None:
                return None, None, failure
            gap = self.measured_width_mm(current)
            if gap is None or not np.isfinite(gap) or abs(gap - width * 1000) > 1.5:
                return None, None, {"status": "narrow_opening_unverified", "gripper_width_mm": gap}
            pose, image = self.measured(current), current["rgb"][self.track.key]
            if reference is None:
                reference = copy(self.track.wrist)
                if not self.reacquire_wrist(reference, image, pose):
                    reference = None
                    continue
                origin = pose.copy()
                continue
            proof = reference.short_move_evidence(origin, pose, image)
            if (not proof.get("relative_stable") or proof.get("probe_drift_px", 10.) > 1.5
                    or proof.get("features", 0) < 10 or np.linalg.norm(pose[:3] - origin[:3]) > .002):
                reference, stable = None, 0
                continue
            stable += 1
            if stable >= 3:
                if not self.reacquire_wrist(reference, image, pose):
                    return None, None, {"status": "released_texture_unavailable"}
                self.note("release_settled", "已重新识别平稳鞋面，按预演小幅提腕确认分离",
                          steps=n, features=len(reference.points), probe_drift_px=proof["probe_drift_px"])
                return current, reference, None
        return None, None, {"status": "release_still_moving"}

    def withdraw_with_small_opening(self, observed, width, path, joints, box_reference):
        opening = x5_opening(width)
        hold = observed["state"][f"{self.arm}_arm_joint_state"]
        self.stage = "release_unverified"
        self.note("narrow_release_started", "箱内仅打开脱夹所需间隙", release_width_mm=round(width * 1000, 2))
        failure = None
        for _ in range(5):
            frame = self.send(hold, opening)
            failure = self.check_box(box_reference, frame)
            if failure is not None:
                break
            measured = self.measured_width_mm(frame)
            if measured is not None and abs(measured / 1000 - width) <= 0.0015:
                break
        else:
            failure = {"status": "narrow_opening_unverified", "gripper_width_mm": measured}
        if failure is None:
            if self.grip_guard is not None:
                frame, reference, failure = self.observe_release(hold, opening, width, box_reference)
            else:
                reference = self.track.wrist
                reference.follow(frame["rgb"][self.track.key])
        if failure is None:
            probe_start = self.measured(frame)
            probe = min(4, len(path))
            failure = self.follow(path[:probe], joints[:probe], box_reference=box_reference, opening=opening)
            if failure is None:
                current = self.observe()
                if self.grip_guard is not None:
                    evidence = reference.surface_evidence(probe_start, self.measured(current),
                                                          current["rgb"][self.track.key],
                                                          self.goal.support_z, self.object_height)
                    # Only report after the controlling check. The observer cannot authorize withdrawal.
                    self.grip_diagnostic("release", {"reference": reference, "pose": probe_start,
                                                     "floor": self.goal.support_z, "height": self.object_height,
                                                     "legacy": bool(evidence.get("stays_at_support"))})
                else:
                    evidence = reference.short_move_evidence(probe_start, self.measured(current),
                                                             current["rgb"][self.track.key])
                if not evidence.get("stays_at_support"):
                    failure = {"status": "release_unverified", **evidence}
                else:
                    self.set_holding(False)
                    self.note("narrow_release_verified", "提腕短移确认鞋留在支撑处", **evidence)
                    failure = self.follow(path[probe:], joints[probe:], box_reference=box_reference, opening=opening)
        if failure is not None:
            holding = self.holding()
            if not holding:
                self.stage = "released"
            self.note("narrow_release_paused", "已保留当前夹爪开度，请用新画面复核箱子和鞋", **failure)
            return {"ok": False, "released": not holding, "retreated": False,
                    "observation_required": True, "possibly_holding": holding, "failure": failure}
        try:
            self.clear([self.measured()], False, open_jaw=True)
        except PreviewBlocked as error:
            self.stage = "released"
            self.note("narrow_release_paused", "鞋已留在箱内，实测腕姿仍处于全开边带", reason=str(error))
            return {"ok": False, "released": True, "retreated": True, "observation_required": True,
                    "failure": {"status": "full_open_blocked", "reason": str(error)}}
        self.send(joints[-1], 1.0)
        self.send(joints[-1], 1.0)
        return None

    def run(self, yaw_deg=None):
        """Retain the shoe fixture entry point for controlled comparisons."""
        if self.holding():
            raise ValueError("本臂仍无法确认夹爪已空，需要先复核夹持状态")
        self.prepare_grasp(yaw_deg)
        try:
            picked = self.execute_grasp(continue_transfer=True)
            return self.execute_place() if picked["ok"] else picked
        finally:
            self.cancel.set()


ShoeTransfer = ObjectTransfer
