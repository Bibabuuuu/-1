"""Open NERO model and the simulation fast layer for randomized packing."""
from __future__ import annotations

from copy import copy
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from robosuite.utils.binding_utils import MjSim
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from panda_cup_tray_scene import TABLE_Z, add_aimed_camera, vec

ASSETS = Path(__file__).with_name("pack-assets") / "open-nero"
SIDES = ("left", "right")
OPPOSING_FINGERS = {frozenset(f"nero_{side}_gripper_link{i}" for i in (1, 2)) for side in SIDES}
CAMERAS = ("nero_head", "nero_left_wrist", "nero_right_wrist")
OVERVIEW = "nero_overview"
CAMERA_VIEWS = tuple(zip(("Overview", "Head RGB-D", "Left wrist RGB-D", "Right wrist RGB-D"),
                         (OVERVIEW, *CAMERAS)))
BASE = (-.30, 0, .53)
CONTROL_SUBSTEPS = 10
GRIPPER_TRAVEL = .046
HOME_ROTATION = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
HALF_TURN = np.diag([-1., -1., 1.])
PARK_JOINTS = {
    "left": (-2.42, .54, .67, 2.07, -2.14, .90, -1.40),
    "right": (-.37, -1.68, 1.22, 2.07, -.04, -.39, .72),
}
# Work-ready, downward wrists in front of the mount and on either side of the table.
READY_JOINTS = {
    "left": (-2.03338, .81523, .60842, 1.62400, -2.13771, .68455, -1.20389),
    "right": (1.99743, .79822, -.54959, 1.62393, -1.05822, .70267, 1.24346),
}


def urdf_origin(element):
    origin = element.find("origin")
    if origin is None:
        return np.zeros(3), Rotation.identity()
    return (np.fromstring(origin.get("xyz", "0 0 0"), sep=" "),
            Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")))


def pose_attrs(element):
    position, rotation = urdf_origin(element)
    return {"pos": vec(position), "quat": vec(rotation.as_quat(scalar_first=True))}


def nero_scene():
    """Reuse the pinned official assembly, including its mounting, limits and inertias."""
    source = ET.parse(ASSETS / "dual_nero.urdf").getroot()
    links = {link.get("name"): link for link in source.findall("link")}
    children = {name: [] for name in links}
    for joint in source.findall("joint"):
        children[joint.find("parent").get("link")].append(joint)

    root = ET.Element("mujoco", model="open_nero_packing")
    ET.SubElement(root, "compiler", angle="radian", balanceinertia="true")
    option = ET.SubElement(root, "option", timestep=".002", integrator="implicitfast",
                           iterations="65", gravity="0 0 -9.81")
    ET.SubElement(option, "flag", multiccd="enable")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="800", offheight="600")
    ET.SubElement(visual, "map", znear=".008", zfar="22")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 2.4", dir="0 0 -1", diffuse=".7 .7 .7")
    ET.SubElement(world, "light", pos="1 -.65 1.9", dir="-1 .6 -1", diffuse=".45 .45 .45")
    ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 .1", rgba=".21 .24 .28 1")
    ET.SubElement(world, "geom", name="table_top", type="box", group="1", pos=vec((.125, 0, TABLE_Z - .025)),
                  size=".365 .385 .025", rgba=".48 .46 .43 1")
    ET.SubElement(world, "geom", name="pedestal", type="box", group="1",
                  pos=vec((BASE[0] - .03, BASE[1], BASE[2] / 2)), size=vec((.16, .18, BASE[2] / 2)),
                  rgba=".20 .21 .23 1")
    for x in (-.18, .43):
        for y in (-.34, .34):
            ET.SubElement(world, "geom", name=f"table_leg_{x}_{y}", type="box", group="1",
                          pos=vec((x, y, .375)), size=".025 .025 .375", rgba=".25 .27 .29 1")
    add_aimed_camera(world, OVERVIEW, (.99, -.95, 1.64), (-.06, 0, 1.00), 43)
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "texture", type="skybox", builtin="gradient",
                  rgb1=".25 .30 .37", rgb2=".08 .10 .14", width="128", height="512")
    actuators = ET.SubElement(root, "actuator")
    equality = ET.SubElement(root, "equality")
    contacts = ET.SubElement(root, "contact")
    mount = ET.SubElement(world, "body", name="base_link", pos=vec(BASE))

    # The stand DAEs use the URDF assembly frame. The official arm links are
    # also supplied as STLs and load directly in MuJoCo.
    arm_directory = ASSETS / "meshes" / "nero" / "meshes"
    meshes = {}

    def install_geom(body, link_name):
        link = links[link_name]
        role = link_name.removeprefix("left_").removeprefix("right_")
        shape = link.find("collision")
        if role == "base_link":
            path = ASSETS / "meshes" / "base_link.obj"
        elif role == "top_camera_stand_Link":
            path = ASSETS / "meshes" / "camera_stand_link.obj"
        elif role == "camera_stand_link":
            path = ASSETS / "meshes" / "realsense_mid_stand.obj"
        elif role == "arm_base":
            path = arm_directory / "base_link.stl"
        elif role.startswith("link") or role.startswith("gripper_"):
            path = arm_directory / (role + ".stl")
        elif role == "camera_link":
            path = ASSETS / "meshes" / "d435.obj"
            if not path.is_file():
                # The optical frame and the housing move with the wrist.
                active = "0" if link_name.startswith("top_") else "1"
                ET.SubElement(body, "geom", name="nero_" + link_name, type="box", size=".014 .045 .014",
                              pos="-.008 0 0", group="1", rgba=".77 .79 .82 1", mass="0",
                              contype=active, conaffinity=active)
                return
            shape = link.find("visual")
        else:
            return
        if not path.is_file():
            raise FileNotFoundError(f"Missing official Open NERO mesh {path}")
        if path not in meshes:
            meshes[path] = f"nero_mesh_{len(meshes)}"
            ET.SubElement(assets, "mesh", name=meshes[path], file=path.resolve().as_posix())
        paint = (".17 .19 .21 1" if role.startswith("gripper_") or role == "base_link"
                 else ".71 .75 .80 1" if role in {"link1", "link3", "link5", "camera_link"}
                 else ".28 .31 .34 1")
        geom = ET.SubElement(body, "geom", name="nero_" + link_name, type="mesh", mesh=meshes[path],
                             group="1", rgba=paint, mass="0", **pose_attrs(shape))
        if role == "camera_link" and link_name.startswith("top_"):
            geom.attrib.update(contype="0", conaffinity="0")
        if role in {"gripper_link1", "gripper_link2"}:
            geom.attrib.update(friction="1.75 .02 .002", condim="4")

    def install_link(body, name):
        install_geom(body, name)
        if name in {"top_d435_camera_link", "left_d435_camera_link", "right_d435_camera_link"}:
            camera = dict(zip(("top_d435_camera_link", "left_d435_camera_link", "right_d435_camera_link"),
                              CAMERAS))[name]
            # ROS camera_link looks along +X; MuJoCo looks along local -Z.
            ET.SubElement(body, "camera", name=camera, xyaxes="0 -1 0 0 0 1", fovy="61")
        if name in {"left_gripper_base", "right_gripper_base"}:
            side = name.split("_", 1)[0]
            ET.SubElement(body, "site", name=f"{side}_tcp", pos="0 0 .123", xyaxes="0 1 0 -1 0 0", size=".003")
        inertial = links[name].find("inertial")
        if inertial is not None:
            mass = float(inertial.find("mass").get("value"))
            if mass > 0:
                pos, frame = urdf_origin(inertial)
                xx, yy, zz, xy, xz, yz = (float(inertial.find("inertia").get("i" + key))
                                          for key in ("xx", "yy", "zz", "xy", "xz", "yz"))
                matrix = frame.as_matrix()
                inertia = matrix @ np.array(((xx, xy, xz), (xy, yy, yz), (xz, yz, zz))) @ matrix.T
                full = (*inertia.diagonal(), inertia[0, 1], inertia[0, 2], inertia[1, 2])
                ET.SubElement(body, "inertial", pos=vec(pos), mass=str(mass), fullinertia=vec(full))
        for joint in children[name]:
            child = joint.find("child").get("link")
            child_body = ET.SubElement(body, "body", name=child, gravcomp="1", **pose_attrs(joint))
            joint_name = joint.get("name")
            kind = joint.get("type")
            if kind == "prismatic" or (kind == "revolute" and child != "top_camera_stand_Link"):
                limit = joint.find("limit")
                span = f"{limit.get('lower')} {limit.get('upper')}"
                ET.SubElement(child_body, "joint", name=joint_name, type="slide" if kind == "prismatic" else "hinge",
                              axis=joint.find("axis").get("xyz"), range=span, damping=".4", armature=".012")
                if kind == "revolute":
                    ET.SubElement(actuators, "position", name=joint_name, joint=joint_name,
                                  ctrlrange=span, kp="750", kv="55", forcerange="-110 110")
            install_link(child_body, child)

    install_link(mount, "base_link")
    for side in SIDES:
        first, second = (f"{side}_gripper_joint{i}" for i in (1, 2))
        ET.SubElement(equality, "joint", joint1=second, joint2=first, polycoef="0 -1 0 0 0", solref=".004 1")
        ET.SubElement(actuators, "position", name=f"{side}_grip", joint=first, ctrlrange="0 .05",
                      kp="2600", kv="45", forcerange="-45 45")
        ET.SubElement(contacts, "exclude", body1="base_link", body2=f"{side}_link1")
        # These adjoining shoulder/wrist shells share mating volumes in the CAD meshes.
        for inner, outer in (("arm_base", "link1"), ("link5", "link7"), ("link5", "gripper_flange")):
            ET.SubElement(contacts, "exclude", body1=f"{side}_{inner}", body2=f"{side}_{outer}")
        for finger in (1, 2):
            ET.SubElement(contacts, "exclude", body1=f"{side}_link7", body2=f"{side}_gripper_link{finger}")
    return root


DESCENT_START_IK_UNAVAILABLE = "no IK at the top of the descent"


class MotionPreviewRejected(RuntimeError):
    """A trajectory was rejected before any commands were sent."""


class NeroPackArm:
    """Local actuator control and preflight using measured robot joints."""

    def __init__(self, root, *, ready_pose=False):
        self.sim = MjSim.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.model, self.data = self.sim.model._model, self.sim.data._data
        self.probe = mujoco.MjData(self.model)
        self.timestep = 0
        self.action_steps = 0
        self.side = "right"
        self.item = ""
        self.path_checks = 0
        self.guard_hits = 0
        self.contact_stops = 0
        self.joint_space_transfers = 0
        self.observed_box = None
        box_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        self.box_mocap = int(self.model.body_mocapid[box_id]) if box_id >= 0 else -1
        self.geoms = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.joints = {side: [self.model.joint(f"{side}_joint{i}") for i in range(1, 8)] for side in SIDES}
        self.q_indices = {side: np.array([int(j.qposadr[0]) for j in joints]) for side, joints in self.joints.items()}
        self.limits = {side: np.array([j.range for j in joints]).T for side, joints in self.joints.items()}
        self.actuators = {side: [self.model.actuator(j.name).id for j in joints] for side, joints in self.joints.items()}
        self.grippers = {side: self.model.actuator(f"{side}_grip").id for side in SIDES}
        self.sites = {side: self.model.site(f"{side}_tcp").id for side in SIDES}
        self.home_joints = READY_JOINTS if ready_pose else PARK_JOINTS
        for side, q in self.home_joints.items():
            self.data.qpos[self.q_indices[side]] = q
            self.data.ctrl[self.actuators[side]] = q
            for finger, opening in ((1, GRIPPER_TRAVEL), (2, -GRIPPER_TRAVEL)):
                self.data.joint(f"{side}_gripper_joint{finger}").qpos[:] = opening
            self.data.ctrl[self.grippers[side]] = GRIPPER_TRAVEL
        mujoco.mj_forward(self.model, self.data)
        self.home = {side: (self.data.site_xpos[site].copy(), self.data.site_xmat[site].reshape(3, 3).copy())
                     for side, site in self.sites.items()}
        self.finger_depth = max(self._finger_depth(side, finger) for side in SIDES for finger in (1, 2))

    def _finger_geometry(self, side, finger):
        geom = self.model.geom(f"nero_{side}_gripper_link{finger}")
        mesh = self.model.mesh(int(geom.dataid[0]))
        start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
        return geom, self.model.mesh_vert[start:start + count]

    def _finger_depth(self, side, finger):
        geom, vertices = self._finger_geometry(side, finger)
        surface = vertices @ self.data.geom_xmat[geom.id].reshape(3, 3).T + self.data.geom_xpos[geom.id]
        tcp, basis = self.home[side]
        return float(np.max((surface - tcp) @ basis[:, 2]))

    def solve(self, side, goal, rotation, initial):
        site = self.sites[side]
        indices = self.q_indices[side]
        lo, hi = self.limits[side]
        seed = np.clip(initial, lo + .001, hi - .001)

        def residual(q):
            self.probe.qpos[indices] = q
            mujoco.mj_kinematics(self.model, self.probe)
            actual = self.probe.site_xmat[site].reshape(3, 3)
            angle = Rotation.from_matrix(actual @ rotation.T).as_rotvec()
            return np.r_[self.probe.site_xpos[site] - goal, .11 * angle, .001 * (q - seed)]

        fit = least_squares(residual, seed, bounds=(lo, hi), max_nfev=85, ftol=1e-5, gtol=1e-6)
        return fit.x if np.linalg.norm(fit.fun[:3]) < .0035 and np.linalg.norm(fit.fun[3:6]) < .006 else None

    def pose(self, side=None):
        site = self.sites[self.side if side is None else side]
        return self.data.site_xpos[site].copy(), self.data.site_xmat[site].reshape(3, 3).copy()

    def width(self, side=None):
        side = self.side if side is None else side
        return sum(abs(float(self.data.joint(f"{side}_gripper_joint{i}").qpos[0])) for i in (1, 2))

    @staticmethod
    def _gripper_position(gripper):
        return float((1 - np.clip(gripper, -1, 1)) * .5 * GRIPPER_TRAVEL)

    def release_command(self, held_width):
        """Open enough to let go, before withdrawing from a narrow space."""
        return float(np.clip(1 - (held_width + .014) / GRIPPER_TRAVEL, -1, 1))

    def _copy_robot_to_probe(self):
        self.probe.qpos[:] = self.model.qpos0
        if self.observed_box is not None and self.box_mocap >= 0:
            self.probe.mocap_pos[self.box_mocap] = [*self.observed_box, TABLE_Z]
        for side in SIDES:
            addresses = self.q_indices[side]
            self.probe.qpos[addresses] = self.data.qpos[addresses]
            for finger in (1, 2):
                name = f"{side}_gripper_joint{finger}"
                self.probe.joint(name).qpos[:] = self.data.joint(name).qpos

    def preview_state(self):
        """Duplicate the robot readings without sharing the live controls or probe."""
        snapshot = copy(self)
        snapshot.probe = mujoco.MjData(self.model)
        snapshot._copy_robot_to_probe()
        snapshot.data, snapshot.probe = snapshot.probe, mujoco.MjData(self.model)
        snapshot.sim = None
        mujoco.mj_kinematics(self.model, snapshot.data)
        return snapshot

    def opening_clear(self, gripper, cloud):
        """Compare observed obstacles to the two jaws' swept bounds."""
        self._copy_robot_to_probe()
        target = self._gripper_position(gripper)
        joints = [self.probe.joint(f"{self.side}_gripper_joint{finger}") for finger in (1, 2)]
        start = [float(joint.qpos[0]) for joint in joints]
        for travels in np.linspace(start, [target, -target], 9)[1:]:
            for joint, travel in zip(joints, travels):
                joint.qpos[:] = travel
            mujoco.mj_fwdPosition(self.model, self.probe)
            if self.collision(self.probe, preview=True):
                return False
        for finger in (1, 2):
            geom, vertices = self._finger_geometry(self.side, finger)
            origin = self.data.geom_xpos[geom.id]
            rotation = self.data.geom_xmat[geom.id].reshape(3, 3)
            slide = (self.probe.geom_xpos[geom.id] - origin) @ rotation
            sample = (cloud - origin) @ rotation
            low = vertices.min(axis=0) + np.minimum(slide, 0) - .002
            high = vertices.max(axis=0) + np.maximum(slide, 0) + .002
            if np.count_nonzero(((sample >= low) & (sample <= high)).all(axis=1)) >= 4:
                return False
        return True

    def both_fingers_touch(self, parts, *, side=None):
        side = self.side if side is None else side
        hits = set()
        for contact in self.data.contact:
            pair = {self.geoms[contact.geom1], self.geoms[contact.geom2]}
            if pair.intersection(parts):
                hits.update(pair - set(parts))
        return all(f"nero_{side}_gripper_link{i}" in hits for i in (1, 2))

    def tabletop_penetration(self, item):
        """Read simulated contact depth between the payload and the tabletop."""
        table = self.model.geom("table_top").id
        depths = [0.]
        for contact in self.data.contact:
            ids = (contact.geom1, contact.geom2)
            if table in ids and any(self.geoms[g].startswith(item + "_") for g in ids):
                depths.append(-contact.dist)
        return max(depths)

    def payload_box_contact(self, item):
        depth, pair = 0., None
        for touch in self.data.contact:
            first, second = self.geoms[touch.geom1], self.geoms[touch.geom2]
            if not first.startswith(item + "_mesh_contact_"):
                first, second = second, first
            if (first.startswith(item + "_mesh_contact_") and second.startswith(("box_wall_", "box_flap_"))
                    and -touch.dist > depth):
                depth, pair = -touch.dist, (first, second)
        return depth, pair

    def stop_arm(self):
        self.data.ctrl[self.actuators[self.side]] = self.data.qpos[self.q_indices[self.side]]

    def collision(self, data, *, preview):
        for touch in data.contact:
            if touch.dist > -.0004:
                continue
            first, second = self.geoms[touch.geom1], self.geoms[touch.geom2]
            if not first.startswith("nero_"):
                first, second = second, first
            if not first.startswith("nero_"):
                continue
            # Closing an empty jaw can bring its two pads into physical contact.
            if frozenset((first, second)) in OPPOSING_FINGERS:
                continue
            static_or_robot = second.startswith(("nero_", "table_", "floor", "pedestal"))
            static_or_robot |= (not preview or self.observed_box is not None) and second.startswith("box_")
            if static_or_robot:
                return f"{first} / {second}"
            if preview:
                continue
            if (first.startswith(f"nero_{self.side}_gripper_link")
                    and second.startswith(self.item + "_")):
                continue
            return f"{first} / {second}"
        return None

    def descent_collision(self, side, above, goal, rotation, opening, *, pose_is_clear=None):
        """Preview the insertion with the whole arm and the observed box."""
        previous = self.side
        self.side = side
        self._copy_robot_to_probe()
        for finger, travel in ((1, opening / 2), (2, -opening / 2)):
            self.probe.joint(f"{side}_gripper_joint{finger}").qpos[:] = travel
        problem = DESCENT_START_IK_UNAVAILABLE
        try:
            for seed in (self.data.qpos[self.q_indices[side]], np.zeros(7)):
                q = self.solve(side, above, rotation, seed)
                if q is None:
                    continue
                self.probe.qpos[self.q_indices[side]] = q
                mujoco.mj_fwdPosition(self.model, self.probe)
                problem = self.collision(self.probe, preview=True)
                if problem:
                    continue
                if pose_is_clear is not None and not pose_is_clear(above, rotation):
                    problem = "held object overlaps observed obstacles at the descent start"
                    continue
                try:
                    self._cartesian_path(q, above, rotation, goal, rotation, pose_is_clear)
                except RuntimeError as error:
                    problem = str(error)
                    continue
                return None
            return problem
        finally:
            self.side = previous

    def select(self, item, pickup, rotation, box, *, accept=None):
        """Select an arm that can reach the observed pickup and box with a vertical tool."""
        self.item = item
        order = sorted(SIDES, key=lambda side: np.linalg.norm(self.home[side][0][:2] - pickup[:2])
                       + .65 * np.linalg.norm(self.home[side][0][:2] - box))
        for side in order:
            q = self.data.qpos[self.q_indices[side]]
            for aligned, delivery in ((rotation, HALF_TURN @ HOME_ROTATION), (HALF_TURN @ rotation, HOME_ROTATION)):
                if not any(self.solve(side, pickup, aligned, seed) is not None for seed in (q, np.zeros(7))):
                    continue
                if accept is None:
                    clear = any(self.solve(side, np.r_[box, 1.0], delivery, seed) is not None for seed in (q, np.zeros(7)))
                else:
                    clear = accept(side, aligned)
                if clear:
                    self.side = side
                    return aligned
        raise RuntimeError("neither NERO arm can reach both the observed grasp and box")

    @property
    def action_time(self):
        return self.action_steps * (CONTROL_SUBSTEPS * self.model.opt.timestep)

    def _step(self, after_step, *, action=True):
        mujoco.mj_step(self.model, self.data, nstep=CONTROL_SUBSTEPS)
        self.timestep += 1
        if action:
            self.action_steps += 1
        collision = self.collision(self.data, preview=False)
        if collision:
            self.guard_hits += 1
            self.contact_stops += 1
            self.stop_arm()
            raise RuntimeError(f"contact guard stopped at {collision}")
        if after_step is not None:
            after_step()

    def step_hold(self, after_step=None):
        self._step(after_step, action=False)

    def hold(self, gripper, steps, *, after_step=None):
        self.data.ctrl[self.grippers[self.side]] = self._gripper_position(gripper)
        for _ in range(steps):
            self._step(after_step)

    def _checked_segment(self, start, target, pose_is_clear, *, max_delta=.035):
        count = max(1, int(np.ceil(np.max(np.abs(target - start)) / max_delta)))
        site = self.sites[self.side]
        path = np.linspace(start, target, count + 1)[1:]
        for point in path:
            self.probe.qpos[self.q_indices[self.side]] = point
            mujoco.mj_fwdPosition(self.model, self.probe)
            collision = self.collision(self.probe, preview=True)
            if collision:
                raise RuntimeError(f"preview stopped at {collision}")
            if pose_is_clear and not pose_is_clear(self.probe.site_xpos[site], self.probe.site_xmat[site].reshape(3, 3)):
                raise RuntimeError("held object would leave the observed clear corridor")
        return path

    def _cartesian_path(self, q, start, basis, goal, rotation, pose_is_clear):
        travel = np.linalg.norm(goal - start)
        turn = Rotation.from_matrix(rotation @ basis.T).magnitude()
        count = max(1, int(np.ceil(max(travel / .045, turn / .31))))
        slerp = Slerp([0, 1], Rotation.from_matrix(np.stack((basis, rotation))))
        path = []
        for index in range(1, count + 1):
            part = index / count
            point = start + part * (goal - start)
            target = self.solve(self.side, point, slerp(part).as_matrix(), q)
            if target is None:
                raise RuntimeError(f"{self.side} NERO has no joint-limit-valid Cartesian path at TCP {point.round(5).tolist()} m")
            path.extend(self._checked_segment(q, target, pose_is_clear))
            q = target
        return path

    def _transfer_path(self, q, start, basis, goal, rotation, pose_is_clear, *, holding):
        rotation_path = Slerp([0, 1], Rotation.from_matrix(np.stack((basis, rotation))))
        for seed in (q, np.zeros(7), self.home_joints[self.side]):
            target = self.solve(self.side, goal, rotation, seed)
            if target is None:
                continue
            candidates = [(q, target)]
            if holding:
                for fraction in (1 / 3, .5, 2 / 3):
                    middle = self.solve(self.side, start + fraction * (goal - start),
                                        rotation_path(fraction).as_matrix(), q + fraction * (target - q))
                    if middle is not None:
                        candidates.append((q, middle, target))
            feasible = []
            for stops in candidates:
                try:
                    path = np.vstack([self._checked_segment(a, b, pose_is_clear, max_delta=.022)
                                      for a, b in zip(stops, stops[1:])])
                except RuntimeError:
                    continue
                if not holding:
                    return path
                feasible.append(path)
            if feasible:
                return min(feasible, key=lambda path: self._carry_cost(q, path))
        raise RuntimeError("neither Cartesian travel nor a joint-space transfer cleared preflight")

    def _carry_cost(self, start, path):
        """Penalize joint travel and the peak tilt of the loaded gripper."""
        site = self.sites[self.side]
        upright = 1.0
        for point in path:
            self.probe.qpos[self.q_indices[self.side]] = point
            mujoco.mj_kinematics(self.model, self.probe)
            upright = min(upright, float(-self.probe.site_xmat[site, 8]))
        joint_travel = np.abs(np.diff(np.vstack((start, path)), axis=0)).sum()
        return joint_travel + np.arccos(np.clip(upright, -1, 1))

    def preview_motion(self, goal, rotation, phase, *, pose_is_clear=None, holding=False):
        """Compute the same path used before servo execution, without changing live controls."""
        start, basis = self.pose()
        q = self.data.qpos[self.q_indices[self.side]].copy()
        self._copy_robot_to_probe()
        try:
            return self._cartesian_path(q, start, basis, goal, rotation, pose_is_clear), False
        except RuntimeError as error:
            if pose_is_clear is None:
                raise MotionPreviewRejected(f"{phase}: {error}") from error
            try:
                return self._transfer_path(q, start, basis, goal, rotation, pose_is_clear, holding=holding), True
            except RuntimeError as fallback:
                raise MotionPreviewRejected(f"{phase}: {error}. {fallback}") from fallback

    def move(self, goal, rotation, gripper, phase, _geoms=(), after_step=None, tolerance=.006,
             *, monitor_contacts=True, pose_is_clear=None):
        try:
            path, fallback = self.preview_motion(goal, rotation, phase, pose_is_clear=pose_is_clear,
                                                 holding=gripper > 0)
        except MotionPreviewRejected as error:
            if pose_is_clear is None:
                self.guard_hits += "preview stopped" in str(error)
            raise
        self.joint_space_transfers += int(fallback)
        self.path_checks += 1
        self.data.ctrl[self.grippers[self.side]] = self._gripper_position(gripper)
        for point in path:
            self.data.ctrl[self.actuators[self.side]] = point
            self._step(after_step)
        for _ in range(45):
            measured, measured_rotation = self.pose()
            distance = np.linalg.norm(goal - measured)
            angle = Rotation.from_matrix(rotation @ measured_rotation.T).magnitude()
            if distance <= tolerance and angle <= .065:
                return round(float(distance) * 1000, 2)
            self._step(after_step)
        self.stop_arm()
        raise RuntimeError(f"{phase}: {self.side} servo stopped {distance * 1000:.1f} mm from the goal")

    def close(self):
        # Renderers belong to the caller and are closed before the environment.
        pass
