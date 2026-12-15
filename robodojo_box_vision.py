"""Head RGB measurements for moving an upright, empty X5 box.

World quantities are metres. Corners run near-left, near-right, far-right,
far-left. The surfaces above the two short edges are open flaps.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from robodojo_shoe_vision import RIM_Z, TABLE_Z, pixel_array, project, unproject


def target_region(shape):
    """Common working area for the X5 four-item task. A guide, never a clearance claim."""
    region = {"center_xy_mm": [0, -105], "half_extents_xy_mm": [30, 30]}
    if shape is not None:
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        xy = region["center_xy_mm"] + signs * region["half_extents_xy_mm"]
        region["corners_on_table_px"] = [
            project(np.array([[x/1000, y/1000, TABLE_Z]]), shape)[0].tolist() for x, y in xy]
    return region


def pixels(values, count, shape):
    if np.asarray(values).dtype.kind not in "iuf":
        raise ValueError("标注必须是原始头图上的数值像素")
    return pixel_array(values, count, shape)


@dataclass(frozen=True)
class Box:
    center: np.ndarray
    yaw: float
    size: np.ndarray

    @property
    def axes(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, s], [-s, c]])

    @property
    def rim(self):
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        return self.center + (signs * self.size / 2) @ self.axes

    def image(self, shape, lift=0.):
        return project(np.c_[self.rim, np.full(4, RIM_Z + lift)], shape)

    def describe(self, shape, lift=0.):
        return {"center_xy_m": self.center.round(5).tolist(),
                "yaw_deg": round(float(np.degrees(self.yaw)), 2),
                "box_rim_px": self.image(shape, lift).round(2).tolist()}

    @classmethod
    def from_pixels(cls, corners, shape):
        raw = unproject(pixels(corners, 4, shape), RIM_Z, shape)[:, :2]
        hull = cv2.convexHull(raw.astype(np.float32)).reshape(-1, 2).astype(float)
        if len(hull) != 4:
            raise ValueError("箱口四角必须构成凸四边形")
        i = np.argmin((hull + np.roll(hull, -1, axis=0))[:, 1])
        hull = np.roll(hull, -i, axis=0)
        along = (hull[1] - hull[0] + hull[2] - hull[3]) / 2
        side = (hull[3] - hull[0] + hull[2] - hull[1]) / 2
        size = np.array([np.linalg.norm(along), np.linalg.norm(side)])
        box = cls(hull.mean(0), np.arctan2(along[1], along[0]), size)
        if (np.any(np.abs(size - [.189, .168]) > [.012, .011])
                or size[0] <= size[1] or abs(box.yaw) > np.deg2rad(40)
                or np.linalg.norm(hull - box.rim, axis=1).max() > .010):
            raise ValueError("箱口大小、近侧长壁或直角不明确，请重新标注内沿四角")
        return box

    def grip_offset(self, contact, shape):
        point = unproject(pixels([contact], 1, shape), RIM_Z, shape)[0, :2]
        x, y = self.axes @ (point - self.center)
        if abs(y + self.size[1] / 2) > .010 or abs(x) > self.size[0] / 2 - .035:
            raise ValueError("夹点须落在近侧长壁上沿，距侧面翻盖至少 35 mm")
        return float(x)

    def at(self, center_px, yaw_deg, shape):
        if type(yaw_deg) not in (int, float) or not abs(yaw_deg) <= 30:
            raise ValueError("目标偏角须在 ±30 度内")
        xy = unproject(pixels([center_px], 1, shape), TABLE_Z, shape)[0, :2]
        return Box(xy, np.deg2rad(yaw_deg), self.size)


def same_support(a, b):
    """Two detector scales agree over most of the same visible pixels."""
    direction = a[1] - a[0]
    length = np.linalg.norm(direction)
    along = (b - a[0]) @ (direction / length)
    distance = (b - a[0]) @ (direction[[1, 0]] * [1, -1] / length)
    overlap = min(along.max(), length) - max(along.min(), 0.)
    return overlap >= .75 * length and np.abs(distance).max() <= 1.2


def mutual_support(a, b):
    return same_support(a, b) and same_support(b, a)


def inner_near_line(gray, corners):
    """On an unobstructed opening, separate the inside of the dark rim from the outside wall."""
    a, b = corners[:2]
    # The first edge is the near lip, imaged left to right. Search from inside to outside.
    along = b - a
    length = np.linalg.norm(along)
    n = along[[1, 0]] * [-1, 1] / length
    x = np.linspace(.06, .94, 81)
    d = np.arange(-6., 8.01, .25)
    locations = a + along * x[:, None, None] + d[:, None] * n
    profile = cv2.remap(gray, locations.astype(np.float32), None, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).astype(float)
    drop = profile[:, :-4] - profile[:, 4:]
    peak = drop[:, :-12].argmax(1)
    rows = np.arange(len(x))
    strength = drop[rows, peak]
    rise = -drop[rows[:, None], peak[:, None]+np.arange(3, 13)].min(1)
    y = d[peak+2]
    keep = (strength >= 25.) & (rise >= np.maximum(10., .2*strength)) & (peak > 0) & (peak < drop.shape[1]-13)
    for _ in range(3):
        if keep.mean() < .70 or np.ptp(x[keep]) < .70:
            return None
        m, q = np.polyfit(x[keep], y[keep], 1)
        keep &= abs(y - (m*x + q)) <= .65
    if keep.mean() < .70 or np.ptp(x[keep]) < .70 or abs(m) > .05*length:
        return None
    return np.array([a+q*n, b+(m+q)*n])


def split_near_line(gray, corners, proximity):
    """Recover an occluded near edge from two visible pieces of the dark lip.

    Only count pixels in the two end regions. Demand opposite transitions on
    both sides of the lip and separate line-detector support for its outer edge.
    The position used by the pose fit is the inside edge, as at calibration.
    """
    a, b = corners[:2]
    length = np.linalg.norm(b - a)
    tangent = (b - a) / length
    normal = tangent[[1, 0]] * [-1., 1.]
    x = np.arange(2., length - 2.)
    d = np.arange(-7., 7.01, .25)
    grid = a + tangent*x[:, None, None] + normal*d[:, None]
    profile = cv2.remap(gray, grid.astype(np.float32), None, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).astype(float)
    fall = profile[:, :-4] - profile[:, 4:]
    rise = -fall
    # Pair a fall with a rise 0.75 to 3 pixels further out. Break ties on contrast.
    shifts = range(3, 13)
    match = np.maximum.reduce([np.minimum(fall[:, :-12], rise[:, z:z+fall.shape[1]-12])
                               for z in shifts])
    k = (match + .025*fall[:, :-12]).argmax(1)
    rows = np.arange(len(x))
    sep = np.stack([rise[rows, k+z] for z in shifts]).argmax(0) + 3
    y = d[k+2]
    outer_y = d[k+sep+2]
    left, right = x < .28*length, x > .72*length
    valid = ((match[rows, k] >= 10) & (rise[rows, k+sep] >= 20)
             & (k > 0) & (k < match.shape[1]-1) & (left | right))

    def contiguous(mask):
        boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)
        return len(boundaries) > 0 and np.diff(boundaries, axis=1).max() >= .09*length

    def enough(mask):
        return (mask.sum() >= .23*length and np.ptp(x[mask]) >= .75*length
                and contiguous(mask & left) and contiguous(mask & right))

    if not enough(valid):
        return None
    ends = (valid & left, valid & right)
    m, q = np.polyfit([np.median(x[e]) for e in ends], [np.median(y[e]) for e in ends], 1)
    for _ in range(3):
        valid &= abs(y - m*x - q) <= .75
        if not enough(valid):
            return None
        m, q = np.polyfit(x[valid], y[valid], 1)
    if abs(m) >= .12 or abs(q) > 7. or abs(m*length+q) > 7. or (abs(y[valid]-m*x[valid]-q) > .75).any():
        return None
    om, oq = np.polyfit(x[valid], outer_y[valid], 1)
    if abs(om) >= .12 or not enough(valid & (abs(outer_y - om*x - oq) <= .75)):
        return None
    outer = np.array([a+oq*normal, b+(om*length+oq)*normal])
    for scale in (1., 1.25, 1.5, 2.):
        line = supported_lines(gray, corners, scale, proximity).get(0)
        if line is not None and mutual_support(outer, line):
            return np.array([a+q*normal, b+(m*length+q)*normal])
    return None


def match_edges(image, expected, lift, *, verify_motion=False, proximity=1., enlarged_vote=False,
                inner_face=False, split_lip=False):
    """Find actual visible segments. Compare support lines, not clipped endpoints."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    corners = expected.image(image.shape, lift)
    found = supported_lines(gray, corners, .8, proximity)
    if verify_motion or len(found) < 3:
        # Under wrist occlusion a downsampled line can merge the flap with
        # its side wall. Prefer a line seen at native and enlarged resolution,
        # independently of whether it increases or decreases the pose error.
        native = supported_lines(gray, corners, 1., proximity)
        other = supported_lines(gray, corners, 1.25, proximity)
        larger = double = None
        for i in sorted(native.keys() & other.keys()):
            if same_support(native[i], other[i]):
                found[i] = native[i]
            elif (verify_motion and i in found and not mutual_support(found[i], native[i])
                  and not mutual_support(found[i], other[i])):
                # A downsampled line may merge a flap seam with the wall. When
                # all three scales disagree, require a majority of five with
                # pairwise agreement on the same segment before changing it.
                if larger is None:
                    larger = supported_lines(gray, corners, 1.5, proximity)
                if i not in larger:
                    continue
                # During wrist occlusion the three enlarged views may agree
                # with one another even when the native segment is truncated.
                # Choose on pairwise support before fitting any box pose.
                candidates = (native, other) if enlarged_vote else (native,)
                for candidate in candidates:
                    if not mutual_support(candidate[i], larger[i]):
                        continue
                    if double is None:
                        double = supported_lines(gray, corners, 2., proximity)
                    if (i in double and mutual_support(candidate[i], double[i])
                            and mutual_support(larger[i], double[i])):
                        found[i] = candidate[i]
                        break
        # A thick rim can cause the native scale to choose the opposite
        # edge of the same strip. Missing sides may only be recovered
        # from two consistent detections, never by loosening the fit.
        if verify_motion and len(found) < 3:
            if larger is None:
                larger = supported_lines(gray, corners, 1.5, proximity)
            for i in sorted((other.keys() & larger.keys()) - found.keys()):
                if same_support(other[i], larger[i]):
                    found[i] = other[i]
    if inner_face and not verify_motion and not lift:
        interior = inner_near_line(gray, corners)
        if interior is not None:
            found[0] = interior
    if verify_motion:
        for i, segment in found.items():
            side = corners[(i+1) % 4] - corners[i]
            found[i] = gradient_line(gray, segment, side)
        if split_lip and set(found) == {1, 3}:
            edge = split_near_line(gray, corners, proximity)
            if edge is not None:
                found[0] = edge
    return found


def gradient_line(gray, segment, side):
    """Refit a long candidate to coherent full-resolution contrast.

    A segment detector can combine a lid's painted seam and the side wall
    into a sloping line. Sample *along the detected segment*, independent
    of how close it is to the desired pose. Positive contrast follows the
    segment detector's directed bright-side normal.
    """
    length = np.linalg.norm(segment[1] - segment[0])
    if length < .45 * np.linalg.norm(side):
        return segment
    t = (segment[1] - segment[0]) / length
    n = t[[1, 0]] * [1., -1.]
    x = np.arange(1., length - 1.)
    offsets = np.arange(-4., 4.01, .25)
    grid = segment[0] + x[:, None, None]*t + offsets[:, None]*n
    profile = cv2.remap(gray, grid.astype(np.float32), None, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).astype(float)
    contrast = profile[:, 4:] - profile[:, :-4]
    indices = contrast.argmax(axis=1)
    strength = contrast.max(axis=1)
    valid = (strength >= 15.) & (indices > 0) & (indices < contrast.shape[1]-1)
    if valid.sum() < .6 * len(x):
        return segment
    y = offsets[indices + 2]
    for _ in range(2):
        slope, intercept = np.polyfit(x[valid], y[valid], 1)
        valid &= np.abs(y - slope*x - intercept) <= .8
        if valid.sum() < .6 * len(x):
            return segment
    d = intercept + slope*np.array([0., length])
    corrected = segment + d[:, None]*n
    tangent = side / np.linalg.norm(side)
    delta = corrected[1] - corrected[0]
    # Keep the original subpixel line on gradual/parallel offsets: nearby
    # markings can be stronger than the rim and must not shift a good fit.
    tilt = abs(delta @ (tangent[[1, 0]] * [1., -1.]))
    if (abs(d[1]-d[0]) < 1.5 or np.max(abs(d)) > 3.5
            or tilt >= .12 * abs(delta @ tangent)):
        return segment
    return corrected


def joined_fragments(lines, possible, along, length, start, tangent):
    """Fit two disjoint, like-polarity visible pieces, counting no occluded pixels."""
    ids = np.flatnonzero(possible)
    best = None
    normal = np.array([-tangent[1], tangent[0]])
    for left in ids:
        for right in ids:
            if along[right, 0] <= along[left, 1] + .05*length:
                continue
            spans = np.clip(along[[left, right]], 0., length)
            visible = np.diff(spans, axis=1).sum() / length
            if visible < .23:
                continue
            points = lines[[left, right]] - start
            x = points @ tangent
            if np.prod(x[:, 1] - x[:, 0]) <= 0:
                continue
            x, y = x.ravel(), (points @ normal).ravel()
            slope = ((x - x.mean()) @ (y - y.mean())) / np.sum((x - x.mean())**2)
            intercept = y.mean() - slope * x.mean()
            error = np.max(abs(y - intercept - slope*x))
            if error > .75 or abs(slope) >= .12:
                continue
            extent = np.array([spans[0, 0], spans[1, 1]])
            distance = intercept + slope * extent
            cost = abs(distance).mean() + 14 * abs(slope) + error - 3 * visible
            if best is None or cost < best[0]:
                best = cost, start + extent[:, None]*tangent + distance[:, None]*normal
    return best


def supported_lines(gray, corners, scale, proximity=1.):
    lines = cv2.createLineSegmentDetector(0, scale).detect(gray)[0]
    if lines is None:
        return {}
    lines = lines.reshape(-1, 2, 2)
    found = {}
    for i, start in enumerate(corners):
        vector = corners[(i + 1) % 4] - start
        length = np.linalg.norm(vector)
        tangent = vector / length
        offset = lines - start
        along = np.sort(offset @ tangent, axis=1)
        overlap = (np.minimum(along[:, 1], length) - np.maximum(along[:, 0], 0)) / length
        dist = offset @ np.array([-tangent[1], tangent[0]])
        tilt = abs(dist[:, 1] - dist[:, 0]) / np.maximum(np.ptp(along, axis=1), 1.)
        consistent = (np.max(abs(dist), axis=1) <= 7.) & (tilt < .12)
        ok = (overlap >= .23) & consistent
        cost = proximity * np.abs(dist).mean(axis=1) + 14 * tilt - 3 * overlap
        if scale >= 1. and not np.any(ok & (overlap >= .5)):
            pair = joined_fragments(lines, consistent & (overlap >= .09), along, length, start, tangent)
            if pair is not None and (not ok.any() or pair[0] <= cost[ok].min() + .5):
                found[i] = pair[1]
                continue
        if ok.any():
            # The detector sometimes extends a side across the wall and table.
            # Outside the physical edge that extension provides no yaw evidence.
            index = np.argmin(np.where(ok, cost, np.inf))
            segment = lines[index]
            x = offset[index] @ tangent
            weight = (np.clip(x, 0., length) - x[0]) / (x[1] - x[0])
            found[i] = segment[0] + weight[:, None] * (segment[1] - segment[0])
    return found


def calibrate_source(image, expected, *, inner_face=False):
    """Use the unoccluded opposing edges to measure aperture size before grasping.

    The held-box verifier must then keep these dimensions fixed. When one edge
    is hidden, refitting its dimension from the remaining edge would absorb slip.
    """
    options = {"inner_face": True} if inner_face else {}
    initial, _ = measure_rim(image, expected, **options)
    lines = match_edges(image, initial, 0., **options)
    size = initial.size.copy()
    corners = initial.image(image.shape)
    for axis, low, high in ((0, 3, 1), (1, 0, 2)):
        coordinates = []
        for index in (low, high):
            segment = lines.get(index)
            side = corners[(index+1) % 4] - corners[index]
            if segment is None or np.linalg.norm(segment[1]-segment[0]) < .5*np.linalg.norm(side):
                break
            xy = unproject(segment, RIM_Z, image.shape)[:, :2]
            offsets = (xy - initial.center) @ initial.axes[axis]
            if np.ptp(offsets) > .004:
                break
            coordinates.append(offsets.mean())
        if len(coordinates) == 2:
            size[axis] = coordinates[1] - coordinates[0]
    if np.any(np.abs(size - [.189, .168]) > [.012, .011]) or size[0] <= size[1]:
        raise ValueError("可见边线推算的箱口尺寸异常，需重新标注")
    box, fit = measure_rim(image, Box(initial.center, initial.yaw, size), **options)
    fit["aperture_mm"] = (1000 * size).round(2).tolist()
    fit["center_delta_mm"] = round(1000 * float(np.linalg.norm(box.center - expected.center)), 2)
    if np.linalg.norm(box.center - expected.center) > .014 or abs(box.yaw-expected.yaw) > np.deg2rad(5):
        raise ValueError("尺寸复核后箱口位置与标注偏差过大")
    return box, fit


def measure_rim(image, expected, lift=0., *, verify_motion=False, proximity=1., enlarged_vote=False,
                inner_face=False, split_lip=False):
    """Estimate rigid translation and yaw at the expected height from three or four edges."""
    edges = match_edges(image, expected, lift, verify_motion=verify_motion, proximity=proximity,
                        enlarged_vote=enlarged_vote, inner_face=inner_face, split_lip=split_lip)
    if len(edges) < 3:
        raise ValueError(f"箱沿仅匹配 {len(edges)} 条，需至少三条边才能复测")
    indices = np.array(list(edges))
    lines = np.stack(list(edges.values()))

    def shifted(offset):
        return Box(expected.center + offset[:2], expected.yaw + offset[2], expected.size)

    def residual(offset):
        corners = shifted(offset).image(image.shape, lift)
        vectors = (np.roll(corners, -1, axis=0) - corners)[indices]
        normals = vectors[:, [1, 0]] * [1, -1] / np.linalg.norm(vectors, axis=1)[:, None]
        return np.sum((lines - corners[indices, None, :]) * normals[:, None, :], axis=2).ravel()

    fit = least_squares(residual, np.zeros(3), loss="soft_l1", f_scale=.7)
    error = np.abs(residual(fit.x))
    if (not fit.success or np.linalg.norm(fit.x[:2]) > .014 or abs(fit.x[2]) > np.deg2rad(5)
            or error.max() > 3. or error.mean() > 1.6):
        raise ValueError("箱沿复测与预期位姿不一致，需重观测")
    box = shifted(fit.x)
    return box, {**box.describe(image.shape, lift), "edge_count": len(edges),
                 "mean_error_px": round(float(error.mean()), 2),
                 "center_delta_mm": round(float(1000 * np.linalg.norm(fit.x[:2])), 2)}
