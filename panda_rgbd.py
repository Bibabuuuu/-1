"""Calibrated RGB-D and encoder observations shared by Panda manipulation tasks."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import mujoco
import numpy as np
from scipy.ndimage import label

from panda_smoke import capture_rgbd, unproject_pixels


@dataclass(frozen=True)
class Frame:
    step: int
    rgb: np.ndarray
    xyz: np.ndarray
    robot: np.ndarray

    def obstacles(self, surface_z, *, ignore=None):
        valid = ~self.robot & (self.xyz[:, :, 2] > surface_z + 0.006)
        if ignore is not None:
            valid &= ~ignore
        # Keep the nearest-return geometry at about 3 mm spacing on this fixture.
        return self.xyz[::2, ::2][valid[::2, ::2]]

    def combine(self, other):
        return Frame(self.step, np.concatenate((self.rgb, other.rgb)), np.concatenate((self.xyz, other.xyz)),
                     np.concatenate((self.robot, other.robot)))


class RGBD:
    def __init__(self, env, renderer, camera, *, mask_robot=True, robot_prefixes=None):
        self.env = env
        self.renderer = renderer
        self.camera = camera
        self.last = None
        model = env.sim.model
        if robot_prefixes is None:
            robot = env.robots[0]
            robot_prefixes = (robot.robot_model.naming_prefix, robot.gripper["right"].naming_prefix)
            self.finger_joints = robot.gripper["right"].joints
        self.robot_ids = [index for index in range(model.ngeom) if mask_robot
                          and (model.geom_id2name(index) or "").startswith(robot_prefixes)]
        self.visible = mujoco.MjvOption()
        self.visible.geomgroup[0] = 0
        self.visible.sitegroup[:] = 0
        self.robot_only = mujoco.MjvOption()
        self.robot_only.geomgroup[:] = 0
        self.robot_only.geomgroup[5] = 1
        self.robot_only.sitegroup[:] = 0

    def width(self):
        return sum(abs(float(self.env.sim.data.get_joint_qpos(name))) for name in self.finger_joints)

    def read(self):
        step = self.env.timestep
        if self.last is not None and self.last.step == step:
            return self.last
        rgb, depth = capture_rgbd(self.env, self.renderer, self.camera, scene_option=self.visible)
        rows, cols = np.indices(depth.shape)
        xyz = unproject_pixels(self.env, depth, rows.ravel(), cols.ravel(), self.camera)

        inside = np.zeros(depth.shape, dtype=bool)
        if self.robot_ids:
            # Render the known arm by itself, as a self-mask from its joint state.
            # Segmentation IDs and the poses of scene objects are not forwarded.
            groups = self.env.sim.model.geom_group
            observed_links = [index for index in self.robot_ids if self.visible.geomgroup[groups[index]]]
            original = groups[observed_links].copy()
            try:
                groups[observed_links] = 5
                self.renderer.update_scene(self.env.sim.data._data, camera=self.camera, scene_option=self.robot_only)
                self.renderer.enable_depth_rendering()
                own_depth = self.renderer.render()
                inside = (own_depth < 2.0) & (np.abs(depth - own_depth) < .004)
            finally:
                self.renderer.disable_depth_rendering()
                groups[observed_links] = original
        self.last = Frame(step, rgb, xyz.reshape(*depth.shape, 3), inside)
        return self.last


def color_components(mask, cloud, *, min_pixels):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [np.median(cloud[labels == index], axis=0) for index in range(1, count)
            if stats[index, cv2.CC_STAT_AREA] >= min_pixels]


def along_segment(points, start_xy, end_xy, radius):
    """Point returns within a swept horizontal footprint, including both ends."""
    start_xy = np.asarray(start_xy)
    offset = points[:, :2] - start_xy
    delta = np.asarray(end_xy) - start_xy
    length_sq = float(delta @ delta)
    if length_sq > 0.0:
        t = np.clip((offset[:, 0] * delta[0] + offset[:, 1] * delta[1]) / length_sq, 0, 1)
        offset = offset - t[:, None] * delta
    return points[(offset**2).sum(axis=1) <= radius**2]


def transfer_height(points, start_xy, end_xy, radius, height, *, bottom_offset, ceiling):
    """First feasible height for a vertical lift followed by a horizontal transfer."""
    swept = along_segment(points, start_xy, end_xy, radius)
    if len(swept) >= 3:
        height = max(height, float(swept[:, 2].max()) + bottom_offset + 0.014)
    return height if height <= ceiling else None


def support_connected(points, surface_z):
    """Use depth surfaces connected to the tabletop in the side view."""
    origin = np.array([-0.37, -0.37, surface_z])
    size = (63, 63, 31)
    cell = np.floor((points - origin) / .012).astype(int)
    keep = np.all((cell >= 0) & (cell < np.asarray(size)), axis=1)
    cell, points = cell[keep], points[keep]
    grid = np.zeros(size, dtype=bool)
    keys = tuple(cell.T)
    grid[keys] = True
    groups, _ = label(grid, structure=np.ones((3, 3, 3), dtype=bool))
    seeds = np.unique(groups[:, :, :2])
    seeds = seeds[seeds != 0]
    return points[np.isin(groups[keys], seeds)]
