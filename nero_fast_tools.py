"""Simulated NERO primitives called directly by the operator's planner."""
from __future__ import annotations

from functools import partial
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from codex_recovery_decision import CodexRequest
from nero_pack_arm import GRIPPER_TRAVEL
from packing_ik_mcp import LocalPlanningTools
from panda_random_pack import (
    BOX_FLOOR, BOX_HALF, BOX_WALL, TABLE_Z, HeldPackingItem, held_item_clear,
    locate_box, measure_item, pack_cloud, pack_score_box, pack_score_item, pickup_from_depth, wrist_rotation,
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
                       "downward-facing grasp. Four numbers are an absolute tool quaternion [x,y,z,w].",
        "anyOf": [{"type": "null"}, {"type": "number"}, vector_schema(4)],
    },
}
MAX_OPENING_MM = 2000 * GRIPPER_TRAVEL
OPERATOR_PROMPT = (
    "Use the available NERO simulator tools to carry out the operator's task under the scoring rules they give. "
    "You decide which tools to call and in what order. Tool results report what actually happened, including "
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

    def _tool(self, name, description, fields, required, callback, *, read_only):
        return ({
            "name": name, "description": description,
            "inputSchema": {"type": "object", "properties": fields, "required": required,
                            "additionalProperties": False},
            "annotations": {"readOnlyHint": read_only},
        }, partial(self._invoke, name, callback))

    def tool_set(self):
        return LocalPlanningTools([
            self._tool("observe_nero", "Read the latest RGB-D item poses, box dimensions, optional top-grasp poses, "
                       "measured arm poses and home poses. RGB-D score checks are observations, not ground truth.",
                       {}, [], self.observe, read_only=True),
            self._tool("preview_nero_move", "Check a path to a world TCP pose in millimeters without moving. "
                       "Returns IK or collision failures. Moving rechecks the scene independently.",
                       MOTION_FIELDS, ["arm", "tcp_mm"], partial(self.tcp, execute=False), read_only=True),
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
            arm = arguments.get("arm") if isinstance(arguments, dict) else None
            if isinstance(arm, str) and arm in self.env.home:
                result["arm_state"] = self._arm(arm)
        result.update(step=self.env.timestep, advanced_steps=self.env.timestep - start)
        self.on_event("tool", {"tool": name, "result": result})
        return result

    def _frame(self):
        head, left, right, _ = self.views
        frame = head.read().combine(left.read()).combine(right.read())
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
        return {"tcp_mm": mm(tcp), "quaternion_xyzw": attitude(rotation),
                "home_tcp_mm": mm(home_tcp), "home_quaternion_xyzw": attitude(home_rotation),
                "opening_mm": round(1000 * self.env.width(arm), 2),
                "held_item": self.grip_contacts.get(arm), "held_pose_estimated": arm in self.held}

    def observe(self):
        frame, box = self._frame()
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
                row["grasp_hint"] = {"tcp_mm": mm(grasp), "down_yaw_deg": round(math.degrees(yaw), 2)}
        return {"arms": {arm: self._arm(arm) for arm in self.env.home}, "items": items,
                "box": {"center_xy_mm": None if box is None else mm(box), "inside_xy_mm": mm(2 * BOX_HALF),
                        "floor_z_mm": round(1000 * BOX_FLOOR, 2), "rim_z_mm": round(1000 * BOX_WALL, 2)},
                "table_z_mm": round(1000 * TABLE_Z, 2)}

    def _obstacles(self, frame, arm):
        held = self.held.get(arm)
        if held is None:
            return pack_cloud(frame), None
        tcp, rotation = self.env.pose(arm)
        forward = (rotation @ held.basis)[:, 0]
        cloud = pack_cloud(frame, held.item, tcp + rotation @ held.relative, math.atan2(forward[1], forward[0]))
        return cloud, partial(held_item_clear, cloud, held.item, held.relative, held.basis)

    def tcp(self, arm, tcp_mm, orientation=None, *, execute):
        if not isinstance(arm, str) or arm not in self.env.home:
            raise ValueError("unknown arm")
        target = np.asarray(tcp_mm, dtype=float) / 1000
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("TCP needs three finite world coordinates in millimeters")
        if orientation is None:
            rotation = self.env.pose(arm)[1]
        elif type(orientation) in (int, float):
            rotation = wrist_rotation(math.radians(orientation))
        else:
            rotation = Rotation.from_quat(orientation).as_matrix()
        if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
            raise ValueError("orientation needs a finite yaw or quaternion")
        frame, _ = self._frame()
        held = self.held.get(arm)
        clear = self._obstacles(frame, arm)[1] if held is not None else None
        prior_side, prior_item = self.env.side, self.env.item
        self.env.side, self.env.item = arm, self.grip_contacts.get(arm, "")
        try:
            if not execute:
                path, _ = self.env.preview_motion(target, rotation, "TCP preview",
                                                  pose_is_clear=clear, holding=held is not None)
                return {"path_control_steps": len(path), "arm_state": self._arm(arm)}
            self.stage("快层执行末端运动")
            command = 1 - 2 * float(self.env.data.ctrl[self.env.grippers[arm]]) / GRIPPER_TRAVEL
            error = self.env.move(target, rotation, command, "TCP move", after_step=self.record, pose_is_clear=clear)
            contact = self.grip_contacts.get(arm)
            if contact is not None and not self._pads_touch(self.items[contact]):
                self.grip_contacts.pop(arm, None)
                self.held.pop(arm, None)
            return {"servo_error_mm": error, "arm_state": self._arm(arm)}
        finally:
            if not execute:
                self.env.side, self.env.item = prior_side, prior_item

    def _pads_touch(self, item):
        parts = tuple(f"{item.name}_mesh_contact_{i:02}" for i in range(len(item.mesh.collision)))
        return self.env.both_fingers_touch(parts)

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
        self.env.hold(command, 24, after_step=self.record)
        touching = item is not None and self._pads_touch(item)
        if touching:
            self.grip_contacts[arm] = item.name
            if measured is not None:
                center, yaw = measured
                tcp, rotation = self.env.pose(arm)
                self.held[arm] = HeldPackingItem(item, arm, rotation.T @ (center - tcp),
                                                 rotation.T @ Rotation.from_euler("z", yaw).as_matrix())
        else:
            self.grip_contacts.pop(arm, None)
            self.held.pop(arm, None)
        return {"both_pads_touch": touching, "arm_state": self._arm(arm)}

    def run(self, task, check_operator):
        self.stage("慢层选择要调用的工具")
        tool_set = self.tool_set()
        request = CodexRequest({"task": task}, self.views[0].read().rgb, ("done", "hold"), OPERATOR_PROMPT,
                               planning_tool=tool_set)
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
