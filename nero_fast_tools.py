"""Simulated NERO primitives called directly by the operator's planner."""
from __future__ import annotations

from copy import copy
from functools import partial
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from codex_recovery_decision import CodexRequest
from nero_pack_arm import GRIPPER_TRAVEL
from nero_shoe_tracking import ShoeTracking
from packing_ik_mcp import LocalPlanningTools
from panda_random_pack import (
    BOX_FLOOR, BOX_HALF, BOX_WALL, TABLE_Z, HeldPackingItem, item_clear, item_collision_parts,
    locate_box, measure_item, pack_cloud, pack_score_box, pack_score_item, pickup_from_depth,
    points_inside_item, wrist_rotation,
)


def vector_schema(size):
    return {"type": "array", "items": {"type": "number"}, "minItems": size, "maxItems": size}


ARM = {"type": "string", "enum": ["left", "right"]}
ITEM = {"type": ["string", "null"]}
MOTION_FIELDS = {
    "arm": ARM,
    "tcp_mm": vector_schema(3),
    "orientation": {
        "description": "Null keeps the measured tool orientation. A number is object yaw in degrees for a "
                       "downward-facing grasp. Four numbers are an absolute tool quaternion [x,y,z,w]. "
                       "For a top grasp pass the orientation from grasp_hint. Its grasp_axis_deg allows "
                       "either wrist direction on the same line. The feasible path with less joint travel wins.",
        "anyOf": [{"type": "null"}, {"type": "number"}, vector_schema(4),
                  {"type": "object", "properties": {"grasp_axis_deg": {"type": "number"}},
                   "required": ["grasp_axis_deg"], "additionalProperties": False}],
    },
}
MAX_OPENING_MM = 2000 * GRIPPER_TRAVEL
TABLE_CONTACT_TOLERANCE_M = .001
OPERATOR_PROMPT = (
    "Use the available NERO simulator tools to carry out the operator's task under the scoring rules they give. "
    "You decide which tools to call and in what order. When following a top-grasp hint, pass its orientation "
    "object so the motion tool can choose the shorter of the two equivalent jaw directions. "
    "Tool results report what actually happened, including "
    "rejections and partial motion. Respond in the operator's language. Return done when finished or hold "
    "when the task cannot progress."
)


def mm(values):
    return (np.asarray(values) * 1000).round(3).tolist()


def attitude(rotation):
    return Rotation.from_matrix(rotation).as_quat().round(6).tolist()


class NeroFastTools:
    def __init__(self, env, views, items, record, stage, on_event):
        self.env, self.views = env, views
        self.items = {item.name: item for item in items}
        self.record, self.stage, self.on_event = record, stage, on_event
        self.held = {}
        self.grip_contacts = {}
        self.last_seen = {}
        self.shoe_tracks = {}
        self.shoe_readings = {}
        self.adjusting_gripper = None

    def _tool(self, name, description, fields, required, callback, *, read_only):
        return ({
            "name": name, "description": description,
            "inputSchema": {"type": "object", "properties": fields, "required": required,
                            "additionalProperties": False},
            "annotations": {"readOnlyHint": read_only},
        }, partial(self._invoke, name, callback))

    def tool_set(self, *, frozen=None):
        observe = self.observe
        preview = partial(self.tcp, execute=False)
        if frozen is not None:
            reading, frame, box = frozen
            observe = lambda: reading
            preview = partial(self.tcp, execute=False, observation=(frame, box))
        tools = [
            self._tool("observe_nero", "Read the latest RGB-D item poses, box dimensions, optional top-grasp poses "
                       "with an orientation that picks the lower-travel jaw direction, "
                       "measured arm poses and home poses. Shoe tracking reports measured wrist-relative motion "
                       "when the held shoe is visible. RGB-D score checks are observations, not ground truth.",
                       {}, [], observe, read_only=True),
            self._tool("preview_nero_move", "Check a path to a world TCP pose in millimeters without moving. "
                       "Reports joint travel or the reason the path failed. Moving rechecks the scene independently.",
                       MOTION_FIELDS, ["arm", "tcp_mm"], preview, read_only=True),
        ]
        if frozen is not None:
            return LocalPlanningTools(tools)
        return LocalPlanningTools(tools + [
            self._tool("move_nero", "Move one arm to a world TCP pose in millimeters while keeping its current "
                       "gripper command. Checks joint limits and the path, then reports measured motion.",
                       MOTION_FIELDS, ["arm", "tcp_mm"], partial(self.tcp, execute=True), read_only=False),
            self._tool("set_nero_gripper", "Set a jaw opening in millimeters. Zero closes, 92 opens fully. Set "
                       "contact_item when intentionally gripping a known item. Reports measured opening and "
                       "whether both pads contact it.", {
                           "arm": ARM,
                           "opening_mm": {"type": "number", "minimum": 0, "maximum": MAX_OPENING_MM},
                           "contact_item": ITEM,
                       }, ["arm", "opening_mm"], self.grip, read_only=False),
        ])

    def _invoke(self, name, callback, arguments):
        start = self.env.timestep
        try:
            result = {"ok": True, **callback(**arguments)}
        except (RuntimeError, ValueError, OverflowError, TypeError) as error:
            result = {"ok": False, "failure": str(error)}
            if getattr(error, "feedback", None) is not None:
                result["evidence"] = error.feedback
            arm = arguments.get("arm") if isinstance(arguments, dict) else None
            if isinstance(arm, str) and arm in self.env.home:
                result["arm_state"] = self._arm(arm)
        result.update(step=self.env.timestep, advanced_steps=self.env.timestep - start)
        self.on_event("tool", {"tool": name, "result": result})
        return result

    def _frame(self, frames=None):
        if frames is None:
            frames = tuple(view.read() for view in self.views[:3])
        head, left, right = frames
        frame = head.combine(left).combine(right)
        try:
            box = locate_box(frame)
        except RuntimeError:
            box = None
        if box is not None:
            self.env.observed_box = box
        return frame, box

    def _arm(self, arm):
        tcp, rotation = self.env.pose(arm)
        home_tcp, home_rotation = self.env.home[arm]
        held = self.held.get(arm)
        return {"tcp_mm": mm(tcp), "quaternion_xyzw": attitude(rotation),
                "held_center_mm": None if held is None else mm(tcp + rotation @ held.relative),
                "home_tcp_mm": mm(home_tcp), "home_quaternion_xyzw": attitude(home_rotation),
                "opening_mm": round(1000 * self.env.width(arm), 2),
                "held_item": self.grip_contacts.get(arm), "held_pose_estimated": arm in self.held,
                "shoe_tracking": self.shoe_readings.get(arm)}

    def observe(self):
        return self._describe(*self._frame())

    def has_grip(self, arm, name):
        return self._pads_touch(self.items[name], arm)

    def _clear_shoe_tracking(self, arm):
        self.shoe_tracks.pop(arm, None)
        self.shoe_readings.pop(arm, None)

    def _sample_shoe_motion(self, arm):
        tracker = self.shoe_tracks.get(arm)
        if tracker is None:
            tracker = self.shoe_tracks[arm] = ShoeTracking(arm)
        view = self.views[1 if arm == "left" else 2]
        tcp, wrist = self.env.pose(arm)
        evidence = tracker.update((view, self.views[0]), self.items["shoe"], tcp, wrist,
                                  step=self.env.timestep, time=self.env.data.time)
        self.shoe_readings[arm] = tracker.reading
        return evidence

    def poll_shoe_motion(self):
        for arm, name in self.grip_contacts.items():
            if name == "shoe" and arm != self.adjusting_gripper and self.has_grip(arm, name):
                evidence = self._sample_shoe_motion(arm)
                if evidence is not None:
                    return evidence
        return None

    def check_grips(self):
        lost = []
        for arm, name in tuple(self.grip_contacts.items()):
            if not self.has_grip(arm, name):
                self.grip_contacts.pop(arm)
                self.held.pop(arm, None)
                self._clear_shoe_tracking(arm)
                lost.append((arm, name))
        return lost

    def stage_snapshot(self):
        self.check_grips()
        frames = tuple(view.read() for view in self.views[:3])
        frame, box = self._frame(frames)
        reading = self._describe(frame, box)
        preview = copy(self)
        preview.env = self.env.preview_state()
        preview.views = ()
        preview.record = preview.stage = None
        preview.on_event = lambda *_: None
        preview.held = self.held.copy()
        preview.grip_contacts = self.grip_contacts.copy()
        preview.last_seen = self.last_seen.copy()
        preview.shoe_tracks = {}
        preview.shoe_readings = self.shoe_readings.copy()
        # These arrays come from this control step. Workers can only read them.
        for value in (frame.rgb, frame.xyz, frame.robot, *(view.rgb for view in frames)):
            value.setflags(write=False)
        return reading, tuple(view.rgb for view in frames), preview.tool_set(frozen=(reading, frame, box))

    def _describe(self, frame, box):
        score_box = None if box is None else pack_score_box(np.r_[box, TABLE_Z], np.eye(3))
        items = {}
        for name, item in self.items.items():
            row = {"size_mm": mm(np.asarray(item.half_size) * 2)}
            items[name] = row
            try:
                center, yaw = measure_item(frame, item)
            except RuntimeError as error:
                row["observation_failure"] = str(error)
                continue
            self.last_seen[name] = (center, yaw)
            inside = box is not None and np.all(np.abs(center[:2] - box) < BOX_HALF)
            row.update(center_mm=mm(center), yaw_deg=round(math.degrees(yaw), 2))
            if score_box is not None:
                row["observed_box_check"] = pack_score_item(
                    item, center, Rotation.from_euler("z", yaw).as_matrix(), score_box,
                )
            support = max(BOX_FLOOR, center[2] - item.half_size[2]) if inside else TABLE_Z
            try:
                grasp, _ = pickup_from_depth(frame, item, center, yaw, support_z=support,
                                             max_opening=2 * GRIPPER_TRAVEL)
            except RuntimeError as error:
                row["grasp_observation_failure"] = str(error)
            else:
                grasp[2] = max(grasp[2], support + self.env.finger_depth + .003)
                yaw_deg = math.degrees(yaw)
                row["grasp_hint"] = {"tcp_mm": mm(grasp), "down_yaw_deg": round(yaw_deg, 2),
                                     "alternate_down_yaw_deg": round(yaw_deg % 360 - 180, 2),
                                     "orientation": {"grasp_axis_deg": round(yaw_deg, 2)}}
        return {"arms": {arm: self._arm(arm) for arm in self.env.home}, "items": items,
                "box": {"center_xy_mm": None if box is None else mm(box), "inside_xy_mm": mm(2 * BOX_HALF),
                        "floor_z_mm": round(1000 * BOX_FLOOR, 2), "rim_z_mm": round(1000 * BOX_WALL, 2)},
                "table_z_mm": round(1000 * TABLE_Z, 2)}

    def _obstacles(self, frame, arm):
        held = self.held.get(arm)
        if held is None:
            return pack_cloud(frame), None
        tcp, rotation = self.env.pose(arm)
        center = tcp + rotation @ held.relative
        basis = rotation @ held.basis
        forward = basis[:, 0]
        cloud = pack_cloud(frame, held.item, center, math.atan2(forward[1], forward[0]))
        cloud = cloud[~points_inside_item(cloud, held.item, center, basis)]
        vertices = np.vstack([points for points, _ in item_collision_parts(held.item.mesh.collision)])
        table = self.env.model.geom("table_top")
        table_low = table.pos[:2] - table.size[:2]
        table_high = table.pos[:2] + table.size[:2]
        table_z = float(table.pos[2] + table.size[2])
        starting_bottom = (vertices @ basis[2] + center[2]).min()
        lowest = min(table_z, starting_bottom) - TABLE_CONTACT_TOLERANCE_M

        def clear(goal, orientation):
            payload_center = goal + orientation @ held.relative
            payload_basis = orientation @ held.basis
            points = vertices @ payload_basis.T + payload_center
            low, high = points.min(axis=0), points.max(axis=0)
            over_table = np.all(high[:2] >= table_low) and np.all(low[:2] <= table_high)
            if over_table and low[2] < lowest:
                raise RuntimeError(f"carried {held.item.name} would hit the tabletop")
            return item_clear(cloud, held.item, payload_center, payload_basis)

        return cloud, clear

    def _record_payload_motion(self, item):
        tolerance = TABLE_CONTACT_TOLERANCE_M
        limit = max(tolerance, self.env.tabletop_penetration(item) + tolerance)

        def after_step():
            nonlocal limit
            depth = self.env.tabletop_penetration(item)
            if depth > limit:
                self.env.stop_arm()
                raise RuntimeError(f"tabletop contact stopped carried {item}")
            if depth == 0:
                limit = tolerance
            if self.record is not None:
                self.record()

        return after_step

    def _preview_orientations(self, target, rotations, clear, holding):
        start = self.env.data.qpos[self.env.q_indices[self.env.side]]
        feasible, failures = [], []
        for rotation in rotations:
            try:
                path, _ = self.env.preview_motion(target, rotation, "TCP preview",
                                                  pose_is_clear=clear, holding=holding)
            except RuntimeError as error:
                failures.append(str(error))
                continue
            travel = np.rad2deg(np.abs(np.diff(np.vstack((start, path)), axis=0)).sum(axis=0))
            feasible.append((rotation, travel, len(path)))
        if not feasible:
            raise RuntimeError(" | ".join(failures))
        return min(feasible, key=lambda option: option[1].sum())

    def tcp(self, arm, tcp_mm, orientation=None, *, execute, observation=None):
        if not isinstance(arm, str) or arm not in self.env.home:
            raise ValueError("unknown arm")
        target = np.asarray(tcp_mm, dtype=float) / 1000
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("TCP needs three finite world coordinates in millimeters")
        if isinstance(orientation, dict):
            axis = orientation.get("grasp_axis_deg")
            if type(axis) not in (int, float) or not math.isfinite(axis):
                raise ValueError("grasp axis needs a finite angle in degrees")
            yaw = math.radians(axis)
            rotations = (wrist_rotation(yaw), wrist_rotation(yaw + math.pi))
        elif orientation is None:
            rotations = (self.env.pose(arm)[1],)
        elif type(orientation) in (int, float):
            rotations = (wrist_rotation(math.radians(orientation)),)
        else:
            rotations = (Rotation.from_quat(orientation).as_matrix(),)
        if any(r.shape != (3, 3) or not np.all(np.isfinite(r)) for r in rotations):
            raise ValueError("orientation needs a finite yaw or quaternion")
        frame, _ = self._frame() if observation is None else observation
        held = self.held.get(arm)
        clear = self._obstacles(frame, arm)[1] if held is not None else None
        prior_side, prior_item = self.env.side, self.env.item
        self.env.side, self.env.item = arm, self.grip_contacts.get(arm, "")
        try:
            rotation = rotations[0]
            planned = {}
            if not execute or len(rotations) > 1:
                rotation, travel, steps = self._preview_orientations(target, rotations, clear, held is not None)
                planned = {"path_control_steps": steps, "joint_travel_deg": round(float(travel.sum()), 1),
                           "largest_joint_travel_deg": round(float(travel.max()), 1),
                           "selected_quaternion_xyzw": attitude(rotation)}
            if not execute:
                return {**planned, "arm_state": self._arm(arm)}
            self.stage("快层执行末端运动")
            command = 1 - 2 * float(self.env.data.ctrl[self.env.grippers[arm]]) / GRIPPER_TRAVEL
            contact = self.grip_contacts.get(arm)
            record = self.record if contact is None else self._record_payload_motion(contact)
            error = self.env.move(target, rotation, command, "TCP move", after_step=record, pose_is_clear=clear)
            if contact is not None and not self._pads_touch(self.items[contact]):
                self.grip_contacts.pop(arm, None)
                self.held.pop(arm, None)
                self._clear_shoe_tracking(arm)
            return {**planned, "servo_error_mm": error, "arm_state": self._arm(arm)}
        finally:
            if not execute:
                self.env.side, self.env.item = prior_side, prior_item

    def _pads_touch(self, item, arm=None):
        parts = tuple(f"{item.name}_mesh_contact_{i:02}" for i in range(len(item.mesh.collision)))
        return self.env.both_fingers_touch(parts, side=arm)

    def grip(self, arm, opening_mm, contact_item=None):
        if not isinstance(arm, str) or arm not in self.env.home:
            raise ValueError("unknown arm")
        if type(opening_mm) not in (int, float) or not 0 <= opening_mm <= MAX_OPENING_MM:
            raise ValueError("opening is outside the physical gripper travel")
        if contact_item is not None and (not isinstance(contact_item, str) or contact_item not in self.items):
            raise ValueError("unknown contact item")
        frame, _ = self._frame()
        existing_contact = self.grip_contacts.get(arm)
        item = self.items.get(existing_contact if existing_contact is not None else contact_item)
        closing = opening_mm < 1000 * self.env.width(arm)
        measured = None
        if closing and existing_contact is None and item is not None:
            # The wrist may hide a marker at the end of the approach.
            prior = self.last_seen.get(item.name)
            try:
                measured = measure_item(frame, item, heading_hint=prior[1] if prior is not None else None)
            except RuntimeError:
                measured = prior
        self.env.side, self.env.item = arm, "" if item is None else item.name
        command = 1 - 2 * opening_mm / MAX_OPENING_MM
        if not closing:
            cloud, _ = self._obstacles(frame, arm)
            if not self.env.opening_clear(command, cloud):
                raise RuntimeError("the gripper opening would collide")
        self.stage("快层调整夹爪")
        self.adjusting_gripper = arm
        self._clear_shoe_tracking(arm)
        try:
            self.env.hold(command, 24, after_step=self.record)
        finally:
            self.adjusting_gripper = None
        touching = item is not None and self._pads_touch(item)
        if touching:
            self.grip_contacts[arm] = item.name
            if measured is not None:
                center, yaw = measured
                tcp, rotation = self.env.pose(arm)
                self.held[arm] = HeldPackingItem(item, arm, rotation.T @ (center - tcp),
                                                 rotation.T @ Rotation.from_euler("z", yaw).as_matrix())
            if item.name == "shoe":
                self._sample_shoe_motion(arm)
        else:
            self.grip_contacts.pop(arm, None)
            self.held.pop(arm, None)
        return {"both_pads_touch": touching, "arm_state": self._arm(arm)}

    def run(self, task, check_operator, *, model=None, api=None):
        self.stage("慢层选择要调用的工具")
        tool_set = self.tool_set()
        frame = self.views[0].read().rgb
        choices = ("done", "hold")
        if api is not None:
            reply = api.run(task, frame, choices, OPERATOR_PROMPT, tool_set, check_operator, self.on_event,
                            model=model)
            self.on_event("plan", reply)
            return reply
        request = CodexRequest({"task": task}, frame, choices, OPERATOR_PROMPT,
                               planning_tool=tool_set, model=model, limit_duration=False)
        try:
            while True:
                check_operator()
                reply = request.poll()
                if reply is not None:
                    self.on_event("plan", reply)
                    return reply
                time.sleep(.025)
        finally:
            request.close()
