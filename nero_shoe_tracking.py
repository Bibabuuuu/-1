"""Track the same RGB-D shoe features in wrist coordinates across frames."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from panda_random_pack import item_mask


SAMPLE_PERIOD_S = .14
MIN_MATCHES = 8
SLIP_DISTANCE_M = .010
SLIP_ANGLE_DEG = 15


@dataclass(frozen=True)
class ShoeFrame:
    camera: str
    step: int
    gray: np.ndarray
    mask: np.ndarray
    xyz: np.ndarray
    tcp: np.ndarray
    wrist: np.ndarray
    corners: np.ndarray

    def in_wrist(self, xy):
        pixel = xy.astype(int)
        x, y = pixel.T
        height, width = self.mask.shape
        right, bottom = np.minimum(x + 1, width - 1), np.minimum(y + 1, height - 1)
        sx, sy = (xy - pixel).T[:, :, None]
        top_row = (1 - sx) * self.xyz[y, x] + sx * self.xyz[y, right]
        bottom_row = (1 - sx) * self.xyz[bottom, x] + sx * self.xyz[bottom, right]
        return ((1 - sy) * top_row + sy * bottom_row - self.tcp) @ self.wrist


def detect_features(view, item, tcp, wrist):
    frame = view.read()
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    mask = item_mask(hsv, item) & ~frame.robot
    offset = frame.xyz[mask] - tcp
    mask[mask] = np.einsum("ij,ij->i", offset, offset) < .20 ** 2
    # Avoid color boundaries where a subpixel feature can jump to a different depth surface.
    interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    corners = cv2.goodFeaturesToTrack(gray, 80, .012, 6, mask=interior)
    if corners is None or len(corners) < MIN_MATCHES:
        return None
    return ShoeFrame(view.camera, frame.step, gray, interior, frame.xyz, tcp, wrist, corners)


def fit_rigid(source, target):
    start, end = source.mean(axis=0), target.mean(axis=0)
    u, singular, vt = np.linalg.svd((source - start).T @ (target - end))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rotation = u @ vt
    return rotation, end - start @ rotation, singular


def match_motion(before, after):
    """Fit a rigid displacement using only mutually tracked shoe pixels with valid depth."""
    new, status, _ = cv2.calcOpticalFlowPyrLK(before.gray, after.gray, before.corners, None,
                                            winSize=(17, 17), maxLevel=2)
    if new is None:
        return None
    old, new = before.corners[status[:, 0] == 1], new[status[:, 0] == 1]
    if len(old) < MIN_MATCHES:
        return None
    back, status, _ = cv2.calcOpticalFlowPyrLK(after.gray, before.gray, new, None,
                                             winSize=(17, 17), maxLevel=2)
    if back is None:
        return None
    follows = (status[:, 0] == 1) & (np.linalg.norm((old - back)[:, 0], axis=1) < 1.25)
    xy, next_xy = old[follows, 0], new[follows, 0]
    height, width = after.mask.shape
    pixel = np.rint(next_xy).astype(int)
    inside = ((next_xy >= 0) & (pixel < [width, height])).all(axis=1)
    xy, next_xy = xy[inside], next_xy[inside]
    x, y = pixel[inside].T
    matches = after.mask[y, x].astype(bool)
    source, target = before.in_wrist(xy[matches]), after.in_wrist(next_xy[matches])
    if len(source) < MIN_MATCHES:
        return None
    delta = target - source
    plausible = np.linalg.norm(delta - np.median(delta, axis=0), axis=1) < .009
    source, target = source[plausible], target[plausible]
    if len(source) < MIN_MATCHES:
        return None
    rotation, offset, _ = fit_rigid(source, target)
    inliers = np.linalg.norm(source @ rotation + offset - target, axis=1) < .0035
    if np.count_nonzero(inliers) < max(MIN_MATCHES, len(source) / 2):
        return None
    source, target = source[inliers], target[inliers]
    rotation, offset, singular = fit_rigid(source, target)
    if singular[1] < len(source) * .004 ** 2:
        return None
    residual = np.median(np.linalg.norm(source @ rotation + offset - target, axis=1))
    return rotation, offset, len(source), float(residual)


class ShoeTracking:
    def __init__(self, arm):
        self.arm = arm
        self.previous = None
        self.reading = None
        self.next_sample = 0.
        self.misses = self.above_limit = 0
        self.reported = False

    def _reference(self, current):
        self.previous = current
        self.reference_step = current.step
        self.anchor = np.median(current.in_wrist(current.corners[:, 0]), axis=0)
        self.rotation, self.offset = np.eye(3), np.zeros(3)
        self.misses = self.above_limit = 0

    def update(self, views, item, tcp, wrist, *, step, time):
        if time + 1e-8 < self.next_sample:
            return None
        self.next_sample = time + SAMPLE_PERIOD_S
        if self.previous is not None:
            views = sorted(views, key=lambda view: view.camera != self.previous.camera)
        current = detect_features(views[0], item, tcp, wrist)
        if current is None:
            current = detect_features(views[1], item, tcp, wrist)
        reading = {"arm": self.arm, "item": "shoe", "control_step": step, "status": "unobserved"}
        self.reading = reading
        if current is None:
            self.above_limit = 0
            return None
        if self.previous is None or self.previous.camera != current.camera or self.misses >= 2:
            self._reference(current)
            reading.update(status="reference", camera=current.camera, reference_step=current.step)
            return None
        match = match_motion(self.previous, current)
        if match is None:
            self.misses += 1
            self.above_limit = 0
            return None
        rotation, offset, points, residual = match
        self.previous, self.misses = current, 0
        self.rotation = self.rotation @ rotation
        self.offset = self.offset @ rotation + offset
        displacement = self.anchor @ self.rotation + self.offset - self.anchor
        distance = float(np.linalg.norm(displacement))
        angle = float(np.rad2deg(Rotation.from_matrix(self.rotation.T).magnitude()))
        reading.update(status="tracked", camera=current.camera, reference_step=self.reference_step,
                       displacement_in_wrist_mm=(1000 * displacement).round(2).tolist(),
                       distance_mm=round(distance * 1000, 2), rotation_deg=round(angle, 2),
                       matched_points=points, fit_residual_mm=round(residual * 1000, 2))
        above = distance >= max(SLIP_DISTANCE_M, 3 * residual) or angle >= SLIP_ANGLE_DEG
        self.above_limit = self.above_limit + 1 if above else 0
        if self.above_limit < 2:
            return None
        reading["status"] = "slipping"
        if self.reported:
            return None
        self.reported = True
        return reading
