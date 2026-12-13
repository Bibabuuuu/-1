"""Grip-relative tracking using the RGB camera rigidly mounted on each ARX X5 wrist."""

import cv2
import numpy as np

from robodojo_shoe_vision import MIN_FEATURES, SHOE_TOP, TABLE_Z, ShoeTrack, lab_colors, rotation, track_features


# Published pinhole mount in link6 coordinates. Camera faces -Z, image up is +Y.
WRIST_R = np.array([[0., 0.5, -np.sqrt(3) / 2], [-1., 0., 0.], [0., np.sqrt(3) / 2, 0.5]])
WRIST_T = np.array([0.084842, 0., 0.05094])
WRIST_FOCAL_PER_WIDTH = 13 / 20.955
PROBE_DEPTHS = (0.06, 0.14, 0.25)
TABLE_HEIGHTS = (TABLE_Z + 0.025, SHOE_TOP, TABLE_Z + 0.060)


class WristCamera:
    def __init__(self, pose, shape):
        link = rotation(pose).as_matrix()
        self.origin = pose[:3] + link @ WRIST_T
        self.attitude = link @ WRIST_R
        self.center = (np.asarray(shape[:2][::-1], dtype=float) - 1) / 2
        self.focal = shape[1] * WRIST_FOCAL_PER_WIDTH

    def project(self, points):
        coordinates = (points - self.origin) @ self.attitude
        depth = -coordinates[:, 2]
        # Points too near or behind the camera cannot provide a correspondence.
        d = np.where(depth > 0.007, depth, np.nan)
        return self.center + self.focal * coordinates[:, :2] * (1, -1) / d[:, None]

    def on_plane(self, pixels, z):
        xy = (pixels - self.center) / self.focal
        direction = np.c_[xy[:, 0], -xy[:, 1], -np.ones(len(xy))] @ self.attitude.T
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = (z - self.origin[2]) / direction[:, 2]
        distance = np.where(distance > 0.007, distance, np.nan)
        return self.origin + direction * distance[:, None]

    def at_depth(self, pixels, depth):
        xy = (pixels - self.center) / self.focal
        rays = np.c_[xy[:, 0], -xy[:, 1], -np.ones(len(xy))] @ self.attitude.T
        return self.origin + depth * rays


def wrist_features(rgb, view, camera):
    """Select textured pixels whose rays and appearance match the observed object."""
    colors = lab_colors(rgb)
    distance = np.min([np.linalg.norm(colors - sample, axis=2) for sample in view.palette], axis=0)
    mask = cv2.erode(np.uint8(distance <= 20.) * 255, np.ones((5, 5), dtype=np.uint8))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    found = cv2.goodFeaturesToTrack(gray, 140, 0.008, 7, mask=mask)
    if found is None:
        return np.empty((0, 2), dtype=np.float32)
    pixels = found.reshape(-1, 2)
    footprint = np.asarray(view.footprint, dtype=np.float32)
    projected = camera.on_plane(pixels, view.tracking_z)
    # The head-derived outline is approximate. Select points on the visible inside of that outline.
    kept = [i for i, xy in enumerate(projected[:, :2]) if np.isfinite(xy).all()
            and cv2.pointPolygonTest(footprint, tuple(map(float, xy)), True) >= 0.002]
    return pixels[kept]


def image_change(reference, measured):
    """Describe relative image displacement, angle and scale using coherent correspondences."""
    if len(reference) < MIN_FEATURES or min(np.ptp(reference, axis=0)) < 14:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(reference, measured, method=cv2.RANSAC,
                                                     ransacReprojThreshold=3, maxIters=200)
    if transform is None:
        return None
    matches = inliers.ravel() != 0
    if matches.sum() < MIN_FEATURES or matches.mean() < 0.55:
        return None
    ref, seen = reference[matches], measured[matches]
    if min(np.ptp(ref, axis=0)) < 14:
        return None
    xy = seen.mean(axis=0) - ref.mean(axis=0)
    angle = float(np.degrees(np.arctan2(transform[1, 0], transform[0, 0])))
    scale = float(np.linalg.norm(transform[:, 0]))
    return matches, xy, angle, scale


def adjust_held_points(points, pose, change):
    """Apply a small measured XY correction in world coordinates."""
    attitude = rotation(pose)
    world = attitude.apply(points) + pose[:3]
    world[:, :2] = world[:, :2] @ change[:, :2].T + change[:, 2]
    return attitude.inv().apply(world - pose[:3])


class WristShoeTrack:
    stationary_heights = TABLE_HEIGHTS

    def __init__(self, view, rgb, pose):
        self.image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        camera = WristCamera(pose, self.image.shape)
        self.points = wrist_features(rgb, view, camera)
        self.support = camera.on_plane(self.points, view.tracking_z)
        self.stationary_heights = tuple(view.tracking_z + z - SHOE_TOP for z in TABLE_HEIGHTS)
        self.reference = self.points.copy()
        self.stationary = ()
        self.local = np.empty((0, 3))
        self.slipping = 0
        self.current = True

    def follow(self, rgb):
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        matched, good = track_features(self.image, image, self.points, levels=3)
        self.current = len(matched) >= MIN_FEATURES and image_change(self.reference[good], matched) is not None
        if not self.current:
            return
        self.points = matched
        self.reference, self.support = self.reference[good], self.support[good]
        if self.stationary:
            self.stationary = tuple(world[good] for world in self.stationary)
            self.local = self.local[good]
        self.image = image

    def anchor(self, pose):
        self.reference = self.points.copy()
        camera = WristCamera(pose, self.image.shape)
        self.stationary = tuple(camera.on_plane(self.points, z) for z in self.stationary_heights)
        self.local = rotation(pose).inv().apply(self.stationary[1] - pose[:3])
        self.slipping = 0

    def measure(self, pose):
        fit = image_change(self.reference, self.points) if self.current else None
        if fit is None:
            self.slipping = 0
            return {"status": "unobserved", "features": 0}
        selected, xy, angle, scale = fit
        ref, seen = self.reference[selected], self.points[selected]
        drift = float(np.median(np.linalg.norm(seen - ref, axis=1)))
        translation = float(np.linalg.norm(xy))
        camera = WristCamera(pose, self.image.shape)
        # Contrast a hand-fixed shoe against a shoe still on the tabletop when the wrist lifts.
        alternatives = [camera.project(world[selected]) for world in self.stationary]
        table_error = min(np.median(np.linalg.norm(px - seen, axis=1)) for px in alternatives)
        table_motion = min(np.median(np.linalg.norm(px - ref, axis=1)) for px in alternatives)

        expected = rotation(pose).apply(self.local[selected]) + pose[:3]
        downward = camera.project(expected + [0, 0, -0.008]) - ref
        offsets = seen - ref
        norm = float(np.linalg.norm(downward) * np.linalg.norm(offsets))
        alignment = float(np.sum(downward * offsets) / norm) if norm > 0 else 0.
        pixel_limit = 9.0
        excess_rotation = abs(angle) >= 6.0
        shift = translation >= pixel_limit or excess_rotation or abs(scale - 1) >= 0.12
        self.slipping = self.slipping + 1 if shift else 0
        support = camera.project(self.support[selected])
        support_error = float(np.median(np.linalg.norm(support - seen, axis=1)))
        moved_from_table = bool(table_error >= 18 and table_motion >= 18)
        return {"status": "slipping" if self.slipping >= 2 else "stable", "features": int(selected.sum()),
                "translation_px": round(translation, 2), "rotation_deg": round(angle, 2),
                "translation_xy_px": xy.round(2).tolist(),
                "scale_change_pct": round((scale - 1) * 100, 2), "residual_px": round(drift, 2),
                "downward_evidence": bool(shift and alignment >= 0.63 and drift >= 5),
                "rotation_evidence": bool(self.slipping >= 2 and excess_rotation),
                "moved_from_table": moved_from_table,
                "follows_wrist": moved_from_table and not shift and drift < pixel_limit,
                "table_error_px": round(float(table_error), 2) if np.isfinite(table_error) else None,
                "support_error_px": round(support_error, 2) if np.isfinite(support_error) else None}

    def settled_correction(self, pose):
        fit = image_change(self.reference, self.points) if self.current else None
        if fit is None:
            return None
        selected = fit[0]
        predicted = rotation(pose).apply(self.local[selected]) + pose[:3]
        camera = WristCamera(pose, self.image.shape)
        seen = camera.on_plane(self.points[selected], predicted[:, 2])
        if not np.isfinite(seen).all():
            return None
        transform, inliers = cv2.estimateAffinePartial2D(
            predicted[:, :2] * 1000, seen[:, :2] * 1000, ransacReprojThreshold=1.5)
        if transform is None or inliers.mean() < 0.65:
            return None
        scale = np.linalg.norm(transform[:, 0])
        angle = abs(np.degrees(np.arctan2(transform[1, 0], transform[0, 0])))
        if abs(scale - 1) > 0.08 or angle > 6:
            return None
        keep = inliers.ravel() != 0
        origin, destination = predicted[keep, :2].mean(axis=0), seen[keep, :2].mean(axis=0)
        if np.linalg.norm(destination - origin) > 0.008:
            return None
        turn = transform[:, :2] / scale
        return np.column_stack((turn, destination - turn @ origin))

    def small_grip_shift(self):
        fit = image_change(self.reference, self.points) if self.current else None
        if fit is None:
            return None
        selected, _, angle, scale = fit
        if abs(angle) > 2.0 or abs(scale - 1.) > 0.04:
            return None
        depth = -((self.local[selected] - WRIST_T) @ WRIST_R[:, 2])
        if not np.isfinite(depth).all() or np.any(depth <= 0.007):
            return None
        image_shift = (self.points[selected] - self.reference[selected]) * (1., -1.)
        shifts = image_shift * depth[:, None] / (self.image.shape[1] * WRIST_FOCAL_PER_WIDTH)
        center = np.median(shifts, axis=0)
        if np.linalg.norm(center) > 0.008 or np.mean(np.linalg.norm(shifts - center, axis=1) <= 0.0015) < 0.65:
            return None
        # Depth is retained from the previous grasp model. Only update the
        # small displacement parallel to the image plane after the motion test.
        return WRIST_R @ np.r_[center, 0.]

    def match_closed_patch(self, closed_patch, closed_pose, pose, width_mm):
        """Reidentify the shoe on a provisional track. Matching alone cannot prove a lift."""
        old_image, old_points = closed_patch
        if len(old_points) < MIN_FEATURES or len(self.points) < MIN_FEATURES:
            return False
        camera = WristCamera(pose, self.image.shape)
        depth = float(np.median(-((self.local - WRIST_T) @ WRIST_R[:, 2])))
        if not np.isfinite(depth) or depth <= 0.007:
            return False
        # Stay between the fingers. The camera's x axis is parallel to the jaw.
        half_gap = min(camera.focal * width_mm / (2000 * depth), self.image.shape[1] * .16)
        sift = cv2.SIFT_create(nfeatures=650)

        def features(image, points):
            mask = np.zeros_like(image)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.int32(points)), 255)
            mask[:, np.abs(np.arange(image.shape[1]) - camera.center[0]) >= half_gap] = 0
            return sift.detectAndCompute(image, mask)

        first, a = features(old_image, old_points)
        last, b = features(self.image, self.points)
        if a is None or b is None or min(len(a), len(b)) < 8:
            return False
        matcher = cv2.BFMatcher()
        reverse = {m.queryIdx: m.trainIdx for m in matcher.match(b, a)}
        pairs = [m for m, n in matcher.knnMatch(a, b, k=2)
                 if m.distance < .75 * n.distance and reverse[m.trainIdx] == m.queryIdx]
        if len(pairs) < 8:
            return False
        before = np.float32([first[m.queryIdx].pt for m in pairs])
        after = np.float32([last[m.trainIdx].pt for m in pairs])
        # Several SIFT orientations at one pixel count only once.
        for which in (0, 1):
            _, unique = np.unique(np.rint((before, after)[which]), axis=0, return_index=True)
            if len(unique) < 8:
                return False
            before, after = before[unique], after[unique]
        # Use the projective fit only for outlier rejection, never to infer a 3D grasp.
        transform, inliers = cv2.findHomography(before, after, cv2.RANSAC, 3.)
        if transform is None or not np.isfinite(transform).all() or inliers.mean() < .55:
            return False
        valid = inliers.ravel().astype(bool)
        before, after = before[valid], after[valid]
        if len(after) < 8 or any(min(np.ptp(p, axis=0)) < 14 or cv2.contourArea(cv2.convexHull(p)) < 200
                                 for p in (before, after)):
            return False
        self.reference, self.points = after.copy(), after
        self.local = rotation(pose).inv().apply(camera.at_depth(after, depth) - pose[:3])
        self.support = WristCamera(closed_pose, old_image.shape).on_plane(before, self.stationary_heights[1])
        # The comparison starts at this pause, independent of any motion while tracking was lost.
        self.stationary = tuple(camera.at_depth(after, z) for z in PROBE_DEPTHS)
        return True

    def surface_evidence(self, start, actual, after_rgb, support_z, height):
        """Check features against the whole height range above a known stationary support."""
        empty = {"features": 0, "stays_at_support": False}
        if actual[2]-start[2] < .008 or np.linalg.norm(actual[:2]-start[:2]) > .004:
            return empty
        after = cv2.cvtColor(after_rgb, cv2.COLOR_RGB2GRAY)
        seen, kept = track_features(self.image, after, self.points, levels=3)
        if len(seen) < MIN_FEATURES:
            return empty
        ref = self.points[kept]
        before, now = WristCamera(start, self.image.shape), WristCamera(actual, after.shape)
        # A point on a stationary shoe must land between its projected sole
        # and top positions. They form a line segment in the new camera.
        sole = now.project(before.on_plane(ref, support_z))
        top = now.project(before.on_plane(ref, support_z + height))
        ray = top - sole
        def residual(pts):
            factor = np.sum((pts-sole)*ray, axis=1)/np.maximum(1e-8, np.sum(ray*ray, axis=1))
            return np.linalg.norm(pts - (sole + factor.clip(0, 1)[:, None]*ray), axis=1)
        motion, error = residual(ref), residual(seen)
        drift = np.linalg.norm(seen-ref, axis=1)
        valid = np.isfinite(motion) & np.isfinite(error) & (motion >= 6.)
        supported = valid & (error <= 3.) & (drift >= 6.)
        if (supported.sum() < max(10, MIN_FEATURES, .65 * len(seen))
                or np.min(np.ptp(ref[supported], axis=0)) < 32):
            return {**empty, "features": len(seen)}
        return {"features": int(supported.sum()), "stays_at_support": True, "follows_wrist": False,
                "probe_drift_px": round(float(np.median(drift[supported])), 2),
                "stationary_motion_px": round(float(np.median(motion[supported])), 2),
                "stationary_error_px": round(float(np.median(error[supported])), 2)}

    def short_move_evidence(self, start, actual, after_rgb):
        after = cv2.cvtColor(after_rgb, cv2.COLOR_RGB2GRAY)
        seen, kept = track_features(self.image, after, self.points, levels=3)
        fit = image_change(self.points[kept], seen)
        if fit is None:
            return {"features": 0, "relative_stable": False, "follows_wrist": False}
        selected, _, angle, scale = fit
        ref, seen = self.points[kept][selected], seen[selected]
        first, last = WristCamera(start, self.image.shape), WristCamera(actual, self.image.shape)
        # Include multiple depths spanning the visible shoe at the X5 fingers.
        static = [last.project(first.at_depth(ref, depth)) for depth in PROBE_DEPTHS]
        parallax = min(float(np.median(np.linalg.norm(px - ref, axis=1))) for px in static)
        stationary_error = min(float(np.median(np.linalg.norm(px - seen, axis=1))) for px in static)
        drift = float(np.median(np.linalg.norm(seen - ref, axis=1)))
        stable = drift <= 2.5 and abs(angle) <= 2.0 and abs(scale - 1.) <= 0.04
        separated = np.isfinite([parallax, stationary_error]).all()
        return {"features": len(ref), "relative_stable": stable,
                "probe_drift_px": round(drift, 2),
                "stationary_motion_px": round(parallax, 2) if separated else None,
                "stationary_error_px": round(stationary_error, 2) if separated else None,
                "stays_at_support": bool(separated and drift >= 6.0 and stationary_error <= min(5.0, drift * 0.6)),
                "follows_wrist": bool(stable and separated and parallax >= 6.0 and stationary_error >= 5.0)}


class ShoeGripObservation:
    """Keep an independent grasp reference for each camera so a handoff cannot erase slip."""

    def __init__(self, view, frames, pose, arm):
        self.view = view
        self.head = ShoeTrack(view, pose)
        self.head.update(frames["cam_head"], pose)
        self.key = f"cam_{arm}_wrist"
        self.wrist = WristShoeTrack(view, frames[self.key], pose)
        self.lost = 0
        self.has_followed = False
        self.last_wrist = {}

    def ready(self):
        wrist = self.wrist.current and image_change(self.wrist.points, self.wrist.points) is not None
        if len(self.head.points) < MIN_FEATURES and not wrist:
            return None
        return {"camera": self.key if len(self.head.points) < MIN_FEATURES else "cam_head",
                "head_features": len(self.head.points), "wrist_features": len(self.wrist.points)}

    def anchor(self, frames, pose):
        self.head.update(frames["cam_head"], pose)
        if len(self.head.points) >= MIN_FEATURES:
            self.head.anchor_closed_grip(pose)
        self.wrist.follow(frames[self.key])
        if not self.wrist.current:
            self.wrist = WristShoeTrack(self.view, frames[self.key], pose)
        self.wrist.anchor(pose)
        self.closed_patch = (self.wrist.image, self.wrist.points.copy())
        self.close_height = pose[2]

    def update(self, frames, pose):
        head = self.head.update(frames["cam_head"], pose)
        self.wrist.follow(frames[self.key])
        self.last_wrist = wrist = self.wrist.measure(pose)
        if wrist["status"] != "unobserved":
            selected, source = wrist, self.key
        else:
            selected = head
            source = "cam_head" if head["status"] != "unobserved" else None
        status = selected["status"]
        self.lost = self.lost + 1 if status == "unobserved" else 0
        # This evidence distinguishes an already-lifted shoe shifting in the grip from an empty lift.
        seen_off_table = selected.get("moved_from_table") or selected.get("follows_wrist")
        self.has_followed |= bool(seen_off_table and pose[2] - self.close_height >= 0.015)
        return {**selected, "camera": source, "head_features": head["features"],
                "wrist_features": wrist["features"], "head_occluded": head["status"] == "unobserved"}

    def near_original_support(self):
        error = self.last_wrist.get("support_error_px")
        return self.head.near_original_support() or (error is not None and error <= 16)

    def accept_settled_correction(self, pose, change):
        self.head.local = adjust_held_points(self.head.local, pose, change)
        self.wrist.local = adjust_held_points(self.wrist.local, pose, change)
        return self.refresh_grip_reference(pose)

    def accept_short_move_shift(self, pose, shift):
        self.head.local += shift
        self.wrist.local += shift
        return self.refresh_grip_reference(pose)

    def refresh_grip_reference(self, pose):
        self.head.slipping = self.wrist.slipping = 0
        # Keep the original table and support references for any subsequent recovery.
        self.wrist.reference = self.wrist.points.copy()
        self.last_wrist = self.wrist.measure(pose)
        return self.last_wrist
