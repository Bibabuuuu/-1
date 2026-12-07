"""Cup and pad measurements from calibrated images and gripper encoders."""
from __future__ import annotations

import numpy as np

from panda_cup_tray_scene import CUP_HALF_ENVELOPE, CUP_HALF_HEIGHT, OPPOSITE_CAMERA, SIDE_CAMERA, TABLE_Z, TRAY_HALF_Y
from panda_rgbd import RGBD, along_segment, color_components, support_connected


def cup_masks(rgb, color):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    if color == "red":
        body = (red > 65) & (red - green > 37) & (red - blue > 37)
    else:
        body = (green > 80) & (green - red > 45) & (green - blue > 45) & (blue - red > 5)
    handle = (green > 85) & (red > green) & (green - blue > 45)
    return body, handle


def cup_measurement(frame, color, expected=None):
    body, handle = cup_masks(frame.rgb, color)
    points = frame.xyz
    search = (points[:, :, 2] > TABLE_Z + 0.014) & (points[:, :, 2] < TABLE_Z + 0.34)
    if expected is not None:
        search &= ((np.abs(points[:, :, 0] - expected[0]) < 0.062) & (np.abs(points[:, :, 1] - expected[1]) < 0.062)
                   & (np.abs(points[:, :, 2] - expected[2]) < 0.078))
    work = points[body & search]
    if len(work) < 35:
        return None
    rim = work[work[:, 2] >= np.percentile(work[:, 2], 90) - 0.005]
    # Fit the upper outline, allowing for fingers hiding part of the rim.
    median = np.median(rim[:, :2], axis=0)
    centered = rim[:, :2] - median
    fit, _, rank, _ = np.linalg.lstsq(np.c_[2 * centered, np.ones(len(centered))], (centered**2).sum(1), rcond=None)
    radius_sq = float(fit[2] + fit[:2] @ fit[:2])
    if rank != 3 or not 0.020**2 <= radius_sq <= 0.034**2 or np.linalg.norm(fit[:2]) > 0.033:
        return None
    center = median + fit[:2]
    z = float(np.median(rim[:, 2]))

    handle_points = points[handle & search]
    radii = np.linalg.norm(handle_points[:, :2] - center, axis=1)
    handle_points = handle_points[(radii > .031) & (radii < .059)
                                  & (handle_points[:, 2] > z - .065) & (handle_points[:, 2] < z - .008)]
    if len(handle_points) < 7:
        return None
    direction = np.median(handle_points[:, :2], axis=0) - center
    if np.linalg.norm(direction) < .027:
        return None

    offset = work[:, :2] - center
    near_edge = ((np.linalg.norm(offset, axis=1) > .020) & (np.linalg.norm(offset, axis=1) < .032)
                 & (np.abs(work[:, 2] - z) < .010))
    edge = work[near_edge]
    sectors = (np.arctan2(offset[near_edge, 1], offset[near_edge, 0]) + np.pi) / (2 * np.pi)
    top_samples = []
    for index in range(12):
        sector = edge[(sectors >= index / 12) & (sectors < (index + 1) / 12)]
        if len(sector) >= 5:
            sector_top = np.quantile(sector[:, 2], .87)
            closest = np.argsort(np.abs(sector[:, 2] - sector_top))[:3]
            top_samples.append(np.median(sector[closest], axis=0))
    if len(top_samples) < 6:
        return None
    samples = np.asarray(top_samples)
    a = np.c_[samples[:, :2] - center, np.ones(len(samples))]
    slope, _, rank, _ = np.linalg.lstsq(a, samples[:, 2], rcond=None)
    interior = np.abs(a @ slope - samples[:, 2]) <= .004
    if rank != 3 or np.count_nonzero(interior) < 6:
        return None
    slope, _, rank, _ = np.linalg.lstsq(a[interior], samples[interior, 2], rcond=None)
    if rank != 3:
        return None
    normal = np.array([-slope[0], -slope[1], 1.0])
    normal /= np.linalg.norm(normal)
    x_axis = np.array([*direction, slope[:2] @ direction])
    x_axis /= np.linalg.norm(x_axis)
    rotation = np.column_stack((x_axis, np.cross(normal, x_axis), normal))
    return np.array([*center, slope[2]]) - CUP_HALF_HEIGHT * normal, rotation


def band_pose(frame, color, expected):
    xyz = frame.xyz
    r, g, b = frame.rgb.astype(np.int16).transpose(2, 0, 1)
    band = ((b > 142) & (b - r > 88) & (b - g > 84) if color == "red"
            else (r > 147) & (r - g > 74) & (b - g > 70))
    near = ((xyz[:, :, 0] - expected[0])**2 + (xyz[:, :, 1] - expected[1])**2 < .060**2)
    z = xyz[:, :, 2]
    work = xyz[band & near & (np.abs(z - (expected[2] - .011)) < .032)]
    if len(work) < 24:
        return None
    median = np.median(work, axis=0)
    work = work[np.abs(work[:, 2] - median[2]) < .010]
    delta = work - median
    xy = delta[:, :2]
    design = np.c_[2 * xy, np.ones(len(xy))]
    circle, _, rank, _ = np.linalg.lstsq(design, (xy**2).sum(1), rcond=None)
    center = median[:2] + circle[:2]
    radius = np.linalg.norm(work[:, :2] - center, axis=1)
    if (rank != 3 or np.linalg.norm(center - expected[:2]) > .033 or
            np.median(np.abs(radius - .0276)) > .004):
        return None
    mat = np.c_[work[:, :2] - center, np.ones(len(xy))]
    slope, _, _, _ = np.linalg.lstsq(mat, work[:, 2], rcond=None)
    if np.max(np.abs(slope[:2])) > .35 or np.median(np.abs(mat @ slope - work[:, 2])) > .003:
        return None
    center_z = float(slope[2] + .011)
    handle = xyz[(r > g) & (g > 85) & (g - b > 45) & near & (np.abs(z - center_z) < .031)]
    radial = np.linalg.norm(handle[:, :2] - center, axis=1)
    handle = handle[(radial > .033) & (radial < .058)]
    if len(handle) < 5:
        return None
    direction = np.median(handle[:, :2], axis=0) - center
    if np.linalg.norm(direction) < .028:
        return None
    normal = np.array([-slope[0], -slope[1], 1])
    normal /= np.linalg.norm(normal)
    axis = np.array([*direction, slope[:2] @ direction])
    axis /= np.linalg.norm(axis)
    return np.array([*center, center_z]), np.column_stack((axis, np.cross(normal, axis), normal))


class CupVision:
    def __init__(self, camera, color):
        self.camera = camera
        self.color = color
        self.side = RGBD(camera.env, camera.renderer, SIDE_CAMERA)
        self.opposite = RGBD(camera.env, camera.renderer, OPPOSITE_CAMERA, mask_robot=False)

    def pose(self, expected=None):
        top = self.camera.read()
        estimate = cup_measurement(top, self.color, expected)
        if estimate is not None:
            return estimate
        sides = self.side.read().combine(self.opposite.read())
        if expected is not None:
            estimate = band_pose(sides, self.color, expected)
            if estimate is not None:
                return estimate
        return cup_measurement(sides, self.color, expected)

    def width(self):
        return self.camera.width()

    def obstacle_points(self, carried=None, *, side=False, rotation=None):
        frame = self.side.read() if side else self.camera.read()
        if carried is None:
            points = frame.obstacles(TABLE_Z)
            return support_connected(points, TABLE_Z) if side else points
        body, handle = cup_masks(frame.rgb, self.color)
        r, g, b = frame.rgb.astype(np.int16).transpose(2, 0, 1)
        band = ((b > 142) & (b - r > 88) & (b - g > 84) if self.color == "red"
                else (r > 147) & (r - g > 74) & (b - g > 70))
        offset = frame.xyz - carried
        radial = offset[:, :, 0]**2 + offset[:, :, 1]**2
        own_cup = ((body | band) & (radial < 0.039**2)) | (handle & (radial < 0.063**2))
        own_cup &= np.abs(offset[:, :, 2]) < CUP_HALF_HEIGHT + 0.013
        if rotation is not None:
            local = offset @ rotation
            shell = (local[:, :, :2]**2).sum(axis=2) < .036**2
            shell &= np.abs(local[:, :, 2]) < .046
            handle_volume = ((local[:, :, 0] > .018) & (local[:, :, 0] < .062)
                             & (np.abs(local[:, :, 1]) < .016) & (np.abs(local[:, :, 2]) < .029))
            own_cup |= shell | handle_volume
        points = frame.obstacles(TABLE_Z, ignore=own_cup)
        return support_connected(points, TABLE_Z) if side else points


def observe_pads(frame, obstacles, table_half_size):
    red, green, blue = frame.rgb.astype(np.int16).transpose(2, 0, 1)
    on_surface = (frame.xyz[:, :, 2] > TABLE_Z - .004) & (frame.xyz[:, :, 2] < TABLE_Z + .005)
    masks = {
        "primary": (green - red > 55) & (blue >= green - 2) & (green > 110),
        "backup": (red - green > 65) & (blue - green > 55) & (red > 160),
    }
    results = {}
    for name, mask in masks.items():
        dots = color_components(mask & on_surface, frame.xyz, min_pixels=7)
        unknown = {"xy_m": None, "state": "unknown", "free": False, "occupied": False}
        results[name] = unknown
        if len(dots) < 3:
            continue
        dots = np.asarray(dots)[:, :2]
        local = dots - dots.mean(axis=0)
        if np.linalg.svd(local, compute_uv=False)[-1] < .014:
            continue
        fit, _, _, _ = np.linalg.lstsq(np.c_[2 * local, np.ones(len(dots))], (local**2).sum(1), rcond=None)
        xy = dots.mean(axis=0) + fit[:2]
        if np.max(np.abs(np.linalg.norm(dots - xy, axis=1) - .053)) > .004:
            continue
        over_pad = along_segment(obstacles, xy, xy, CUP_HALF_ENVELOPE)
        in_bounds = xy[1] + CUP_HALF_ENVELOPE < -TRAY_HALF_Y and np.all(np.abs(xy) < table_half_size - CUP_HALF_ENVELOPE)
        occupied = len(over_pad) >= 7
        coverage = np.count_nonzero(on_surface & ((frame.xyz[:, :, 0] - xy[0])**2
                                    + (frame.xyz[:, :, 1] - xy[1])**2 < CUP_HALF_ENVELOPE**2))
        if coverage < 280 and not occupied:
            continue
        results[name] = {"xy_m": xy.round(5).tolist(), "state": "occupied" if occupied else "free" if in_bounds else "unreachable",
                         "free": bool(in_bounds and not occupied), "occupied": occupied, "points_over_pad": len(over_pad)}
    return results
