"""MuJoCo scene and calibrated vision for the Panda cup-and-tray trial."""
from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from panda_smoke import OPEN, capture_rgbd, hold, make_lift, unproject_pixels

TABLE_Z = 0.8
CUP_RADIUS = 0.027
CUP_HALF_HEIGHT = 0.037
CUP_HALF_ENVELOPE = 0.054  # includes the handle
TRAY_CENTER = np.array([0.037, 0.0])
TRAY_HALF_X = 0.128
TRAY_HALF_Y = 0.115
TRAY_FLOOR_Z = 0.808
RIM_Z = 0.844
TARGET_XY = np.array([0.065, -0.205])
TARGET_YAW = np.pi / 4
BACKUP_XY = np.array([-0.105, -0.218])
BLOCKER_HALF_M = 0.023
BLOCKER_GEOM = "placement_blocker"
GREEN_CUP_BODY = "green_cup"
MEASURE_CAMERA = "cup_measure"
SIDE_CAMERA = "cup_measure_side"
OPPOSITE_CAMERA = "cup_measure_opposite"
VIEW_CAMERA = "cup_view"
IMAGE_SIZE = 384
RIM_GEOMS = {"tray_rim_back", "tray_rim_left", "tray_rim_right"}


@dataclass(frozen=True)
class Layout:
    name: str
    cup_xy: tuple[float, float]
    handle_angle: float


LAYOUTS = (
    Layout("center", (0.035, 0.0), 0.0),
    Layout("edge", (0.035, 0.053), 0.0),
    Layout("edge_handle", (0.035, 0.053), np.pi / 2),
)


def vec(values):
    return " ".join(f"{value:.8g}" for value in values)


def quaternion(rotation):
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return (w, x, y, z)


def add_geom(parent, name, kind, rgba, **attributes):
    attrs = {key: vec(value) if isinstance(value, (tuple, list, np.ndarray)) else str(value)
             for key, value in attributes.items()}
    attrs.setdefault("contype", "1")
    attrs.setdefault("conaffinity", "1")
    return ET.SubElement(parent, "geom", name=name, type=kind, rgba=vec(rgba), group="1", **attrs)


def add_cup(body, stock_contact_name, stock_visual_name, *, prefix="", color=(0.76, 0.13, 0.105, 1)):
    for child in list(body):
        if child.tag in {"geom", "inertial"}:
            body.remove(child)
    ET.SubElement(body, "inertial", pos="0.003 0 0", mass="0.065",
                  diaginertia="0.000047 0.000052 0.000032")
    # Lift's object registry needs its original visual geometry name on reset.
    add_geom(body, stock_visual_name, "sphere", (0, 0, 0, 0), size=(0.001,),
             contype=0, conaffinity=0, mass=0)
    gold = (0.99, 0.68, 0.055, 1)
    friction = "1.15 .012 .003"
    # The recessed flat foot gives a stable multi-point contact on the tray and table.
    floor = add_geom(
        body, stock_contact_name, "box", (0, 0, 0, 0), pos=(0, 0, -0.0335),
        size=(0.017, 0.017, 0.0035), mass=0.015, friction=friction,
    )
    add_geom(
        body, prefix + "cup_bottom_shell", "cylinder", color, pos=(0, 0, -0.0335),
        size=(0.027, 0.0035), mass=0, contype=0, conaffinity=0,
    )
    names = [floor.get("name")]
    tracking_color = (0.92, 0.035, 0.81, 1) if prefix else (0.02, 0.035, 0.96, 1)
    for index in range(16):
        angle = index * np.pi / 8
        name = f"{prefix}cup_wall_{index}"
        add_geom(
            body, name, "box", color, pos=(0.025 * np.cos(angle), 0.025 * np.sin(angle), 0.003),
            size=(0.002, 0.0055, 0.034), quat=(np.cos(angle / 2), 0, 0, np.sin(angle / 2)),
            mass=0.0026, friction=friction,
        )
        add_geom(body, name + "_tracking_band", "box", tracking_color,
                 pos=(0.0272 * np.cos(angle), 0.0272 * np.sin(angle), -0.011),
                 size=(0.0003, 0.0047, 0.0029), quat=(np.cos(angle / 2), 0, 0, np.sin(angle / 2)),
                 contype=0, conaffinity=0, mass=0)
        names.append(name)

    handle = ((0.025, 0, 0.019), (0.044, 0, 0.019), (0.050, 0, 0.009),
              (0.050, 0, -0.009), (0.044, 0, -0.019), (0.025, 0, -0.019))
    for index, (start, end) in enumerate(zip(handle, handle[1:])):
        name = f"{prefix}cup_handle_{index}"
        add_geom(body, name, "capsule", gold, fromto=(*start, *end), size=(0.0035,),
                 mass=0.0016, friction=friction)
        names.append(name)
    return tuple(names)


def add_target(parent, center, z, color, prefix=""):
    add_geom(parent, prefix + "place_target", "cylinder", color, pos=(*center, z + 0.0004),
             size=(0.057, 0.0003), contype=0, conaffinity=0)
    direction = np.array([np.cos(TARGET_YAW), np.sin(TARGET_YAW)])
    tip = center + 0.060 * direction
    for side in (-1, 1):
        shoulder = tip - 0.016 * direction + side * 0.010 * np.array([-direction[1], direction[0]])
        add_geom(parent, f"{prefix}arrow_{side}", "capsule", (0.04, 0.26, 0.20, 1),
                 fromto=(*shoulder, z + 0.001, *tip, z + 0.001),
                 size=(0.0018,), contype=0, conaffinity=0)


def add_pad_markers(body, name, color):
    for index, angle in enumerate(np.arange(6) * np.pi / 3):
        xy = 0.053 * np.array([np.cos(angle), np.sin(angle)])
        add_geom(body, f"{name}_marker_{index}", "cylinder", color, pos=(*xy, 0.001),
                 size=(0.004, 0.0006), contype=0, conaffinity=0)


def add_workspace(world, movable_targets=False):
    blue = (0.15, 0.36, 0.61, 1)
    add_geom(world, "tray_floor", "box", blue, pos=(*TRAY_CENTER, 0.804),
             size=(TRAY_HALF_X, TRAY_HALF_Y + 0.005, 0.004), friction=".85 .01 .002")
    halfway = (TRAY_FLOOR_Z + RIM_Z) / 2
    height = (RIM_Z - TRAY_FLOOR_Z) / 2
    add_geom(world, "tray_rim_back", "box", blue,
             pos=(TRAY_CENTER[0] + TRAY_HALF_X, 0, halfway), size=(0.005, TRAY_HALF_Y, height))
    for sign, name in ((-1, "tray_rim_left"), (1, "tray_rim_right")):
        add_geom(world, name, "box", blue, pos=(TRAY_CENTER[0], sign * TRAY_HALF_Y, halfway),
                 size=(TRAY_HALF_X, 0.005, height))

    green = (0.10, 0.50, 0.40, 0.53)
    if movable_targets:
        primary = ET.SubElement(world, "body", name="primary_pad", mocap="true", pos=vec((*TARGET_XY, TABLE_Z)))
        backup = ET.SubElement(world, "body", name="backup_pad", mocap="true", pos=vec((*BACKUP_XY, TABLE_Z)))
        add_target(primary, np.zeros(2), 0.0, green)
        add_target(backup, np.zeros(2), 0.0, (0.40, 0.29, 0.77, 0.65), "backup_")
        add_pad_markers(primary, "primary", (0.02, 0.76, 0.92, 1))
        add_pad_markers(backup, "backup", (0.92, 0.035, 0.81, 1))
        barrier = ET.SubElement(world, "body", name="goal_blocker", mocap="true", pos="0 0 -0.5")
        add_geom(barrier, BLOCKER_GEOM, "box", (0.94, 0.62, 0.12, 1),
                 size=(BLOCKER_HALF_M, BLOCKER_HALF_M, BLOCKER_HALF_M))
        unfamiliar = ET.SubElement(world, "body", name="test_cylinder", mocap="true", pos="0 0 -0.5")
        add_geom(unfamiliar, "test_cylinder_surface", "cylinder", (0.30, 0.36, 0.30, 1),
                 size=(0.021, 0.060))
        panel = ET.SubElement(world, "body", name="test_occluder", mocap="true", pos="0 0 -0.5")
        add_geom(panel, "test_panel", "box", (0.20, 0.20, 0.20, 1), size=(0.20, 0.27, 0.004),
                 contype=0, conaffinity=0)
    else:
        add_target(world, TARGET_XY, TABLE_Z, green)

    add_cameras(world)


def add_cameras(world):
    ET.SubElement(world, "camera", name=MEASURE_CAMERA, pos=vec((0.025, -0.035, 1.53)),
                  quat="1 0 0 0", mode="fixed", fovy="45")
    add_aimed_camera(world, SIDE_CAMERA, (0.31, -0.51, 1.25), (0.02, -0.07, .89), 55)
    add_aimed_camera(world, OPPOSITE_CAMERA, (0.24, 0.50, 1.18), (0.03, -0.08, .89), 58)
    add_aimed_camera(world, VIEW_CAMERA, (1.05, -1.29, 1.46), (-0.08, -0.015, 0.99), 46)


def add_aimed_camera(world, name, eye, target, fovy):
    eye = np.asarray(eye)
    facing = np.asarray(target) - eye
    facing /= np.linalg.norm(facing)
    right = np.cross(facing, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, facing)
    orientation = np.column_stack((right, up, -facing))
    ET.SubElement(world, "camera", name=name, pos=vec(eye),
                  quat=vec(quaternion(orientation)), mode="fixed", fovy=str(fovy))


def make_tray(*, movable_targets=False, two_cups=False):
    env = make_lift(horizon=3200)
    try:
        env.reset()
        root = ET.fromstring(env.model.get_xml())
        visual = root.find("visual")
        if visual is None:
            visual = ET.SubElement(root, "visual")
        framebuffer = visual.find("global")
        if framebuffer is None:
            framebuffer = ET.SubElement(visual, "global")
        framebuffer.set("offwidth", "800")
        framebuffer.set("offheight", "600")
        body = root.find(f".//body[@name='{env.cube.root_body}']")
        cup_geoms = add_cup(body, env.cube.contact_geoms[0], env.cube.visual_geoms[0])
        world = root.find("worldbody")
        add_workspace(world, movable_targets)
        if two_cups:
            position = (0.095, 0.043, TRAY_FLOOR_Z + CUP_HALF_HEIGHT + 0.002)
            green_cup = ET.SubElement(world, "body", name=GREEN_CUP_BODY, pos=vec(position))
            ET.SubElement(green_cup, "freejoint", name="green_cup_joint")
            add_cup(green_cup, "green_cup_foot", "green_cup_visual", prefix="green_", color=(0.08, 0.68, 0.14, 1))
        env.reset_from_xml_string(ET.tostring(root, encoding="unicode"))
        return env, cup_geoms
    except Exception:
        env.close()
        raise


def reset_layout(env, layout):
    env.reset()
    qpos = (*layout.cup_xy, TRAY_FLOOR_Z + CUP_HALF_HEIGHT + 0.002,
            np.cos(layout.handle_angle / 2), 0, 0, np.sin(layout.handle_angle / 2))
    env.sim.data.set_joint_qpos(env.cube.joints[0], qpos)
    env.sim.forward()
    hold(env, OPEN, 18)


def view_options():
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    options.sitegroup[:] = 0
    return options


def measure_cup(env, renderer, *, color="red"):
    rgb, depth = capture_rgbd(env, renderer, MEASURE_CAMERA)
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    if color == "red":
        mask = (red > 65) & (red - green > 37) & (red - blue > 37)
    elif color == "green":
        mask = (green > 80) & (green - red > 45) & (green - blue > 45)
    else:
        raise ValueError(f"unsupported cup color {color!r}")
    rows, cols = np.nonzero(mask)
    body = unproject_pixels(env, depth, rows, cols, MEASURE_CAMERA)
    body = body[(body[:, 2] > TRAY_FLOOR_Z + 0.015) & (body[:, 2] < TRAY_FLOOR_Z + 0.09)]
    if len(body) < 35:
        raise RuntimeError("RGB-D could not locate the cup rim")
    rim = body[body[:, 2] >= np.percentile(body[:, 2], 90) - 0.003]
    median = np.median(rim[:, :2], axis=0)
    centered = rim[:, :2] - median
    fit, *_ = np.linalg.lstsq(
        np.column_stack((2 * centered, np.ones(len(centered)))), np.sum(centered ** 2, axis=1), rcond=None
    )
    center = median + fit[:2]
    if np.linalg.norm(fit[:2]) > 0.02:
        raise RuntimeError("cup rim is too occluded for a reliable center")
    rows, cols = np.nonzero((green > 85) & (red > green) & (green - blue > 45))
    handle = unproject_pixels(env, depth, rows, cols, MEASURE_CAMERA)
    radius = np.linalg.norm(handle[:, :2] - center, axis=1)
    handle = handle[(radius > 0.028) & (radius < 0.058) & (handle[:, 2] > TRAY_FLOOR_Z + 0.012)]
    if len(handle) < 9:
        raise RuntimeError("RGB-D could not locate the cup handle")
    direction = np.median(handle[:, :2], axis=0) - center
    top = np.array([*center, np.median(rim[:, 2])])
    return top, float(np.arctan2(direction[1], direction[0])), rgb
