"""Metric shoe attachment from two approach views and subsequent wrist images.

The triangulated points describe the textured top of the shoe. They are used
only to update a rigid transform. The existing footprint and signed axis
remain the source of object geometry. No simulator actor state is needed.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from robodojo_shoe_vision import GRIPPER_REACH, lab_colors, rotation, track_features
from robodojo_wrist_tracking import WRIST_R, WRIST_T, WristCamera


PAD = np.array([GRIPPER_REACH, 0., 0.])
CV_TO_WRIST = Rotation.from_matrix(WRIST_R @ np.diag([1., -1., -1.]))
MIN_INLIERS = 8


def features(rgb):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    points, desc = cv2.SIFT_create(nfeatures=1400, contrastThreshold=.015).detectAndCompute(image, None)
    return np.float32([p.pt for p in points]).reshape(-1, 2), desc


def correspondences(first, second):
    _, a = first
    _, b = second
    if a is None or b is None or min(len(a), len(b)) < MIN_INLIERS:
        return np.empty((0, 2), int)
    matcher = cv2.BFMatcher()
    rev = {m.queryIdx: m.trainIdx for m in matcher.match(b, a)}
    pairs = [(m.queryIdx, m.trainIdx) for m, n in matcher.knnMatch(a, b, k=2)
             if m.distance < .79 * n.distance and rev[m.trainIdx] == m.queryIdx]
    return np.asarray(pairs, int).reshape(-1, 2)


def triangulate(camera, other, first, second):
    def projection(view):
        return np.column_stack((view.attitude.T, -view.attitude.T @ view.origin))

    def normalized(view, xy):
        return ((xy-view.center) * (-1., 1.) / view.focal).T

    points = cv2.triangulatePoints(projection(camera), projection(other),
                                   normalized(camera, first), normalized(other, second)).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return points[:, :3] / points[:, 3:]


@dataclass(frozen=True)
class Attachment:
    """Open-wrist to current-wrist transform, referenced to the center of the finger pads."""
    turn: Rotation
    shift: np.ndarray
    count: int
    error: float

    def apply(self, local):
        return self.turn.apply(local - PAD) + PAD + self.shift

    def relative_to(self, previous):
        delta = self.turn * previous.turn.inv()
        return delta, self.shift - delta.apply(previous.shift)


@dataclass
class ShoeReference:
    pose: np.ndarray
    shape: tuple
    descriptors: tuple
    indices: np.ndarray
    camera_points: np.ndarray
    intrinsics: np.ndarray
    closed: Attachment | None = None
    candidate: tuple | None = None
    anchor: tuple | None = None

    @classmethod
    def build(cls, views, support, height):
        """Use the last straight, open-gripper descent, before closing the jaws."""
        views = list(views)  # the operator caches a bounded deque, not a sliceable list
        if len(views) < 2:
            return None
        pose, rgb = views[-1]
        eligible = [(p, image) for p, image in views[:-1]
                    if .018 <= p[2] - pose[2] <= .055 and np.linalg.norm(p[:2] - pose[:2]) < .004
                    and (rotation(p).inv() * rotation(pose)).magnitude() < np.deg2rad(2)]
        if not eligible:
            return None
        origin, prior = min(eligible, key=lambda pair: abs(pair[0][2] - pose[2] - .033))
        camera, other = WristCamera(pose, rgb.shape), WristCamera(origin, prior.shape)
        base, far = features(rgb), features(prior)
        pairs = correspondences(base, far)
        # Restrict the pre-grasp features to the space between the fingers.
        pairs = pairs[np.abs(base[0][pairs[:, 0], 0] - camera.center[0]) < .2 * rgb.shape[1]]
        if len(pairs) < MIN_INLIERS:
            return None
        first, second = base[0][pairs[:, 0]], far[0][pairs[:, 1]]
        xyz = triangulate(camera, other, first, second)
        with np.errstate(invalid="ignore"):
            valid = (np.isfinite(xyz).all(axis=1)
                     & (xyz[:, 2] > support + .003) & (xyz[:, 2] < support + height + .003)
                     & (np.linalg.norm(camera.project(xyz) - first, axis=1) < 1.2)
                     & (np.linalg.norm(other.project(xyz) - second, axis=1) < 1.2))
        if valid.sum() < MIN_INLIERS:
            return None
        coords = (xyz[valid] - camera.origin) @ camera.attitude * (1., -1., -1.)
        cx, cy = camera.center
        K = np.array([[camera.focal, 0, cx], [0, camera.focal, cy], [0, 0, 1.]])
        return cls(pose.copy(), rgb.shape, base, pairs[valid, 0], coords * 1000, K)

    def estimate(self, rgb):
        if rgb.shape != self.shape:
            return None
        current = features(rgb)
        pairs = correspondences(self.descriptors, current)
        _, source, target = np.intersect1d(self.indices, pairs[:, 0], return_indices=True)
        if len(source) < MIN_INLIERS:
            return None
        pts = self.camera_points[source]
        pixels = current[0][pairs[target, 1]].astype(np.float64)
        return self.fit(pts, pixels)

    def fit(self, pts, pixels):
        """Reject ambiguous geometry, poor image agreement and large changes around the pad."""
        if len(pts) < MIN_INLIERS or not np.isfinite(pts).all() or not np.isfinite(pixels).all():
            return None
        try:
            ok, r, t, indices = cv2.solvePnPRansac(
                pts, pixels, self.intrinsics, None, iterationsCount=500, reprojectionError=2.,
                confidence=.999, flags=cv2.SOLVEPNP_SQPNP)
            if not ok or indices is None or len(indices) < max(MIN_INLIERS, .65 * len(pts)):
                return None
            keep = indices.ravel()
            # SIFT sometimes reports multiple orientations at the same point.
            uv = pixels[keep]
            if (len(np.unique(np.rint(uv), axis=0)) < MIN_INLIERS or np.ptp(uv, axis=0).min() < 40
                    or np.ptp(pts[keep, 2]) < 3. or cv2.contourArea(cv2.convexHull(np.float32(uv))) < 1500):
                return None
            r, t = cv2.solvePnPRefineLM(pts[keep], uv, self.intrinsics, None, r, t)
            if not np.isfinite([r, t]).all():
                return None
            projected = cv2.projectPoints(pts[keep], r, t, self.intrinsics, None)[0].reshape(-1, 2)
        except cv2.error:
            return None
        residual = np.linalg.norm(uv - projected, axis=1)
        if not np.isfinite(residual).all() or np.median(residual) > 1.2 or np.max(residual) > 3.:
            return None
        camera_turn = Rotation.from_rotvec(r.ravel())
        if np.min(camera_turn.apply(pts[keep])[:, 2] + t[2, 0]) <= 7.:
            return None
        turn = CV_TO_WRIST * camera_turn * CV_TO_WRIST.inv()
        offset = PAD - WRIST_T
        shift = turn.apply(offset) + CV_TO_WRIST.apply(t.ravel()) / 1000 - offset
        if np.linalg.norm(shift) > .012 or turn.magnitude() > np.deg2rad(25):
            return None
        return Attachment(turn, shift, len(keep), float(np.median(residual)))

    @staticmethod
    def texture(rgb):
        """Subtract slowly varying illumination before a direct, reversible match."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return cv2.addWeighted(gray, 2., cv2.GaussianBlur(gray, (0, 0), 6), -2., 128.)

    def pin(self, fit):
        # Keep the exact image which produced a trusted 3D estimate. No accumulation
        # of 2D flow, and no replacement of the pre-grasp landmarks.
        if self.anchor is not None or self.candidate is None or self.candidate[0] is not fit:
            return
        uv, inside = self.project_fit(fit, self.camera_points)
        if inside.sum() >= MIN_INLIERS:
            self.anchor = (self.texture(self.candidate[1]), uv[inside].astype(np.float32),
                           self.camera_points[inside])
        self.candidate = None

    def project_fit(self, fit, points):
        local = CV_TO_WRIST.apply(points * .001) + WRIST_T
        xyz = CV_TO_WRIST.inv().apply(fit.apply(local) - WRIST_T) * 1000
        projected = xyz @ self.intrinsics.T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = projected[:, :2] / projected[:, 2:]
        inside = ((xyz[:, 2] > 7.) & (uv >= 10).all(axis=1)
                  & (uv < np.array(self.shape[:2][::-1]) - 10).all(axis=1))
        return uv, inside

    def from_anchor(self, rgb):
        if self.anchor is None or rgb.shape != self.shape:
            return None
        base, uv, points = self.anchor
        pixels, keep = track_features(base, self.texture(rgb), uv, levels=2)
        return self.fit(points[keep], pixels.astype(np.float64))

    def at_grip(self, rgb):
        if self.closed is None:
            return None
        trial = self.from_anchor(rgb)
        if trial is None:
            trial = self.estimate(rgb)
        return self.checked_fit(trial)

    def checked_fit(self, trial):
        if trial is None:
            return None
        turn, shift = trial.relative_to(self.closed)
        if turn.magnitude() > np.deg2rad(20) or np.linalg.norm(shift) > .008:
            return None
        return trial

    def consensus(self, images):
        """Use a measured medoid, so outlier rejection never invents a new pose."""
        pairs = [(self.at_grip(rgb), rgb) for rgb in images]
        estimates = [v for v, _ in pairs if v is not None]
        if len(estimates) < 2:
            return None
        def distance(a, b):
            turn, shift = a.relative_to(b)
            return max(np.degrees(turn.magnitude()) / 2., np.linalg.norm(shift) / .0015)
        best = min(estimates, key=lambda e: sum(distance(e, y) for y in estimates))
        if sum(distance(best, other) <= 1. for other in estimates) < 2:
            return None
        if self.anchor is None:
            self.candidate = next(pair for pair in pairs if pair[0] is best)
        return best


def patch_depths(camera, image, pixels, earlier, levels):
    """Measure depth from agreement across calibrated open-jaw views of the stationary shoe."""
    # For each height, reproject the whole small patch, including the effects of wrist tilt.
    offsets = np.mgrid[-8:9:2, -8:9:2].reshape(2, -1).T
    uv = pixels[:, None] + offsets
    rays = (uv.reshape(-1, 2) - camera.center) / camera.focal
    rays = np.c_[rays[:, 0], -rays[:, 1], -np.ones(len(rays))] @ camera.attitude.T
    if np.any(np.abs(rays[:, 2]) < 1e-6):
        return None
    rays /= rays[:, 2:3]

    def patches(gray, grid):
        samples = cv2.remap(gray, np.float32(grid), None, cv2.INTER_LINEAR)
        centered = samples - samples.mean(axis=1, keepdims=True)
        return centered, np.linalg.norm(centered, axis=1)

    base, scale = patches(np.float32(image), uv)
    base /= np.maximum(scale[:, None], 1e-6)
    scores = []
    for other, gray in earlier:
        origin = (camera.origin - other.origin) @ other.attitude
        slopes = rays @ other.attitude
        plane_scores = []
        for z in levels:
            q = origin + slopes * (z - camera.origin[2])
            if np.any(q[:, 2] >= -.007):
                return None
            xy = other.center + q[:, :2] * (-other.focal, other.focal) / q[:, 2:]
            xy = xy.reshape(uv.shape)
            inside = ((xy > 2) & (xy < np.array(gray.shape[::-1]) - 3)).all(axis=(1, 2))
            sample, norm = patches(gray, xy)
            score = np.sum(base * sample, axis=1) / np.maximum(norm, 1e-6)
            plane_scores.append(np.where(inside, score, -1.))
        scores.append(plane_scores)
    scores = np.asarray(scores)
    mean = scores.mean(axis=0)
    best = mean.argmax(axis=0)
    depth = levels[best]
    # Exclude repeated lace patterns, flat areas and disagreeing depth estimates.
    runner_up = np.where(np.abs(levels[:, None] - depth) > .0026, mean, -2.).max(axis=0)
    keep = ((scale > 1.2 * np.sqrt(len(offsets))) & (mean.max(axis=0) > .70)
            & (mean.max(axis=0) - runner_up > .055)
            & (np.abs(levels[scores.argmax(axis=1)] - depth).max(axis=0) < .0017))
    if keep.sum() < MIN_INLIERS:
        return None
    return keep, camera.on_plane(pixels[keep], depth[keep])


class TextureReference(ShoeReference):
    """Fallback for weak SIFT coverage. Every pose is fit to the original metric points."""

    @classmethod
    def from_descent(cls, views, support, height, view, closed_image):
        if len(views) < 4 or not .003 < height <= .20:
            return None
        pose, rgb = views[-1]
        h, w = rgb.shape[:2]
        earlier = []
        baseline = 0.
        for old, image in reversed(list(views)[:-1]):
            dz = old[2] - pose[2]
            if (image.shape != rgb.shape or not baseline + .007 <= dz <= .055
                    or np.linalg.norm(old[:2] - pose[:2]) >= .004
                    or (rotation(old).inv() * rotation(pose)).magnitude() >= np.deg2rad(2)):
                continue
            earlier.append((WristCamera(old, image.shape), np.float32(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))))
            baseline = dz
            if len(earlier) == 3:
                break
        if len(earlier) < 3 or closed_image.shape != rgb.shape or not len(view.palette):
            return None
        colors = lab_colors(rgb)
        mask = np.minimum.reduce([np.linalg.norm(colors - p, axis=2) for p in view.palette]) <= 20.
        y, x = np.ogrid[:h, :w]
        mask &= (np.abs(x - w / 2) < .20 * w) & (np.abs(y - h / 2) < .44 * h)
        mask = cv2.erode(np.uint8(mask) * 255, np.ones((9, 9), np.uint8))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        points = cv2.goodFeaturesToTrack(cv2.createCLAHE(clipLimit=3.).apply(gray), 300, .0015, 6, mask=mask)
        if points is None or len(points) < MIN_INLIERS:
            return None
        pixels = points.reshape(-1, 2)
        camera = WristCamera(pose, rgb.shape)
        levels = support + np.arange(.0035, height + .0029, .0005)
        # At steep wrist pitches the top of the assumed shoe volume may extend
        # above the camera. Only use planes visible on downward rays.
        levels = levels[levels < camera.origin[2] - .007]
        if len(levels) < 7:
            return None
        measured = patch_depths(camera, gray, pixels, earlier, levels)
        if measured is None:
            return None
        keep, xyz = measured
        footprint = np.float32(view.footprint)
        inside = np.array([cv2.pointPolygonTest(footprint, tuple(p[:2]), True) >= .002 for p in xyz])
        if inside.sum() < MIN_INLIERS:
            return None
        coords = (xyz[inside] - camera.origin) @ camera.attitude * (1000., -1000., -1000.)
        cx, cy = camera.center
        intrinsics = np.array([[camera.focal, 0, cx], [0, camera.focal, cy], [0, 0, 1.]])
        ref = cls(pose.copy(), rgb.shape, (np.empty((0, 2)), None), np.arange(len(coords)), coords, intrinsics)
        end, valid = track_features(ref.texture(rgb), ref.texture(closed_image), pixels[keep][inside], levels=3)
        ref.closed = ref.fit(coords[valid], end.astype(float))
        if ref.closed is None:
            return None
        ref.candidate = ref.closed, closed_image
        ref.pin(ref.closed)
        if ref.anchor is None:
            return None
        ref.previous, ref.guide, _ = ref.anchor
        ref.recent = deque(maxlen=3)
        return ref

    def observe(self, rgb):
        # Short frame-to-frame flow only initializes the match back to a measured anchor.
        # Lost points, a degenerate fit or a large absolute change cannot certify a grasp.
        gray, uv, points = self.anchor
        now = self.texture(rgb)
        valid = np.ones(len(uv), dtype=bool)
        guess = self.guide.copy()
        for before, start, levels, limit in ((self.previous, self.guide, 3, 55.), (gray, uv, 1, 6.)):
            opts = dict(winSize=(19, 19), maxLevel=levels, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            seen, ok, err = cv2.calcOpticalFlowPyrLK(before, now, start, guess.copy(), **opts)
            back, rev, _ = cv2.calcOpticalFlowPyrLK(now, before, seen, start.copy(), **opts)
            valid &= ((ok.ravel() == 1) & (rev.ravel() == 1) & (err.ravel() < 25.)
                      & (np.linalg.norm(back - start, axis=1) < 1.5)
                      & (np.linalg.norm(seen - guess, axis=1) < limit))
            guess = seen
            if levels == 3:
                self.guide = seen
        self.previous = now
        fit = self.checked_fit(self.fit(points[valid], seen[valid].astype(float)))
        if fit is not None:
            projected, inside = self.project_fit(fit, points)
            self.guide[inside] = projected[inside]
        self.recent.append((rgb, fit))

    def pin_hold(self, fit, image):
        """Refresh texture once after reidentification. Keep the original closed pose and metric points."""
        if getattr(self, "hold_pinned", False):
            return
        last = self.at_grip(image)
        if last is None:
            return
        turn, shift = last.relative_to(fit)
        if turn.magnitude() > np.deg2rad(2.) or np.linalg.norm(shift) > .0015:
            return
        uv, valid = self.project_fit(last, self.camera_points)
        if valid.sum() < MIN_INLIERS:
            return
        self.previous = self.texture(image)
        self.guide = np.float32(uv[valid])
        self.anchor = self.previous, self.guide, self.camera_points[valid]
        self.hold_pinned = True

    def at_grip(self, rgb):
        return next((fit for image, fit in self.recent if image is rgb), None)

    def consensus(self, images):
        images = list(images)
        if len(images) < 2:
            return None
        latest = self.at_grip(images[-1])
        if latest is None:
            return None
        for earlier in images[:-1]:
            previous = self.at_grip(earlier)
            if previous is None or earlier is images[-1]:
                continue
            turn, shift = latest.relative_to(previous)
            if turn.magnitude() <= np.deg2rad(2.) and np.linalg.norm(shift) <= .0015:
                return latest
        return None
