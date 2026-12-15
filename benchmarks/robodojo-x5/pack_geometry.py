"""X5 packing estimates in metres. Only RGB annotations, measured robot state and shape priors."""

from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist

from action_motion import ARMS
from withdraw_proposal import SHAPE, TABLE_Z, RIM_Z, FLAP_Z, box, require
from withdraw_sweep import geom, joint_jumps
from robodojo_shoe_vision import unproject

# Independent front and rear visual landmarks on each frozen first image.
# Front means head, toe, or car nose. Coordinates label the object, not a grasp.
LANDMARKS = (
    dict(
        hammer=[[412, 186], [409, 246]],
        car=[[378, 322], [439, 291]],
        shoe=[[262, 285], [173, 328]],
        electric_toothbrush=[[455, 206], [511, 252]],
    ),
    dict(
        hammer=[[312, 186], [300, 232]],
        car=[[294, 305], [322, 239]],
        shoe=[[194, 194], [221, 257]],
        electric_toothbrush=[[337, 298], [375, 240]],
    ),
    dict(
        hammer=[[234, 309], [275, 256]],
        car=[[451, 307], [447, 228]],
        shoe=[[471, 209], [520, 254]],
        electric_toothbrush=[[209, 195], [201, 257]],
    ),
)

# Approximate part bounds from the earlier multi-view pickup and insertion checks.
# Each box has (front, back, right, left, bottom, top) in local mm. X points to the rear.
# These estimates never replace the original padded obstacle outlines for a box move.
PARTS = {
    "hammer": [(-74, -42, -34, 34, 0, 33), (-55, 73, -10, 10, 0, 21)],
    # Projected wheels and roof have different lengths from the bumper.
    "car": [
        (-87, 88, -30, 30, 9, 27),
        (-32, 59, -28, 28, 26, 44),
        (-74, 73, -34, 34, 10, 26),
        (-65, -40, -34, 34, 0, 26),
        (32, 58, -34, 34, 0, 26),
    ],
    "electric_toothbrush": [(-86, -62, -8, 8, 0, 24), (-71, -24, -7, 7, 0, 19), (-31, 86, -12, 12, 0, 29)],
    "shoe": [(-85, 85, -36, 36, 0, 30), (-75, 18, -34, 34, 24, 53), (4, 81, -34, 34, 24, 77)],
}
HEIGHT = dict(hammer=17, car=23, electric_toothbrush=17, shoe=35)
SIGNS = np.array(list(product((-1.0, 1.0), repeat=3)))
ZERO = np.eye(3)


def yaw(degrees):
    return Rotation.from_euler("z", degrees, degrees=True)


def rot_y(degrees):
    return Rotation.from_euler("y", degrees, degrees=True)


def rot_x(degrees):
    return Rotation.from_euler("x", degrees, degrees=True)


@dataclass
class Body:
    center: np.ndarray
    axes: np.ndarray
    half: np.ndarray

    def corners(self):
        return self.center[..., None, :] + (SIGNS * self.half) @ self.axes

    def spheres(self, centers, radii):
        off = (centers - self.center[..., None, :]) @ self.axes.swapaxes(-1, -2)
        delta = np.abs(off) - self.half
        return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(delta.max(axis=-1), 0) - radii

    def gap(self, other):
        # The face normals of both boxes give a lower bound on separation.
        # Skipping edge cross-products can reject a viable motion, never certify an overlap.
        rel = self.center - other.center
        forward = self.axes @ other.axes.swapaxes(-1, -2)
        a = np.abs((self.axes @ rel[..., None])[..., 0]) - self.half - np.abs(forward) @ other.half
        b = (
            np.abs((other.axes @ rel[..., None])[..., 0])
            - other.half
            - np.abs(forward.swapaxes(-1, -2)) @ self.half
        )
        return np.maximum(a.max(-1), b.max(-1))


def solid(point, frame, bounds):
    limits = np.asarray(bounds).reshape(3, 2)
    return Body(
        point + frame.apply(limits.mean(1)), frame.as_matrix().swapaxes(-1, -2), (limits[:, 1] - limits[:, 0]) / 2
    )


def parts(name, point, frame):
    return [solid(point, frame, np.asarray(r) * 0.001) for r in PARTS[name]]


@dataclass
class Shape:
    name: str
    center: np.ndarray
    frame: Rotation
    angle: float
    span: float
    landmarks: list

    @classmethod
    def read(cls, name, seed, contour):
        marks = LANDMARKS[seed][name]
        require(
            all(cv2.pointPolygonTest(np.float32(contour), tuple(p), True) >= -6 for p in marks),
            "语义端点不在物品轮廓，需重新观察",
        )
        height = HEIGHT[name]
        # The two upper shoe landmarks sit above the grasp cross-section.
        ab = unproject(marks, TABLE_Z + (0.047 if name == "shoe" else height * 0.001), SHAPE)[:, :2]
        d = ab[1] - ab[0]
        span = np.linalg.norm(d)
        require(0.080 < span < 0.206, "请重新核对长轴端点和视角")
        theta = float(np.degrees(np.arctan2(d[1], d[0])))
        center = ab.mean(0)
        if name == "hammer":
            center -= 0.006 * d / span  # the first mark is the handle/head joint
        return cls(name, np.r_[center, TABLE_Z], yaw(theta), theta, float(span), marks)

    def describe(self):
        return dict(
            front_to_back_px=self.landmarks,
            axis_deg=round(self.angle, 1),
            center_xy_mm=np.round(1000 * self.center[:2], 1).tolist(),
            size_mm=[
                max(b[k + 1] for b in PARTS[self.name]) - min(b[k] for b in PARTS[self.name]) for k in (0, 2, 4)
            ],
        )

    def body(self):
        return parts(self.name, self.center, self.frame)


def walls(rim):
    a, b = rim.size / 2
    h = RIM_Z - TABLE_Z
    base = np.r_[rim.center, TABLE_Z]
    frame = yaw(np.degrees(rim.yaw))
    pieces = {"floor": solid(base, frame, (-a, a, -b, b, 0, 0.003))}
    for sign in (-1, 1):
        tag = "near" if sign < 0 else "far"
        pieces[tag] = solid(base, frame, (-a - 0.004, a + 0.004, sign * b - 0.002, sign * b + 0.002, 0, h))
        side = "left" if sign < 0 else "right"
        pieces[side] = solid(base, frame, (sign * a - 0.002, sign * a + 0.002, -b - 0.002, b + 0.002, 0, h))
        lid = base + frame.apply([sign * a, 0, h])
        incline = frame * rot_y(sign * np.degrees(np.arctan(0.46)))
        pieces[side + "_lid"] = solid(
            lid, incline, (-0.002, 0.002, -b - 0.002, b + 0.002, 0, (FLAP_Z - RIM_Z) * np.hypot(1, 0.46))
        )
    return pieces


def stands():
    return [Body((np.array(hi) + lo) / 2, ZERO, (np.array(hi) - lo) / 2) for lo, hi in geom.STAND]


def separation(a, b):
    return np.min([np.min(x.gap(y)) for x in a for y in b])


def measured_frame(model, path):
    jumps = joint_jumps(path)
    counts = np.maximum(2, np.ceil(jumps / 0.018).astype(int))
    dense = np.vstack((path[0], box.interpolate(path, counts)))
    samples = np.r_[0, counts.cumsum()]
    poses, centers = {}, {}
    for arm, k in zip(ARMS, (0, 7)):
        poses[arm], centers[arm] = model.frames(arm, dense[:, k : k + 6], dense[:, k + 6])
        model.check_self(centers[arm])
    return samples, poses, centers


def arm_pairs(model, centers):
    s = model.radii[:, None] + model.radii
    return geom.gap_check(
        "双臂", np.array([(cdist(a, b) - s).min() for a, b in zip(centers["left"], centers["right"])]), 0.008
    )


def check_wrist(model, side, centers, barriers):
    r = model.radii
    active = model.names != "base_link"
    results = {"table": geom.gap_check(side + " 桌面", centers[:, active, 2] - r[active] - TABLE_Z)}
    for name, b in barriers.items():
        results[name] = geom.gap_check(side + " " + name, b.spheres(centers, r), 0.002)
    for i, b in enumerate(stands()):
        results["stand_" + str(i)] = geom.gap_check(side + " 支架", b.spheres(centers, r))
    return results


# In the seed-2 home view the shoe and car overlap in a head-view extrusion.
# The previously marked toe/heel silhouette is cut off by the wrist image.
# Extend its lower edge outside the visible image, with six pixels of padding.
SHOE_WRIST = [
    [371, 300],
    [384, 278],
    [408, 274],
    [504, 301],
    [540, 387],
    [542, 425],
    [520, 510],
    [475, 510],
    [442, 469],
    [372, 344],
]
WRIST_SHA = "7431b82e412e0a06f4aacb4fabee01f6e7443f5eb2a37b8079acdebbf1a2a370"


def shoe_planes(seed, arm, image):
    if seed != 2 or image is None:
        return None
    from native_opening import BASE, digest
    from robodojo_wrist_tracking import WristCamera

    source = BASE / "console-logs/four-items-20261213/raw/0000-cam_right_wrist.png"
    raw = source.read_bytes()
    require(digest(raw) == WRIST_SHA, "右腕轮廓参考帧已改变")
    original = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    if image.shape != original.shape or cv2.absdiff(original, image)[263:, 355:552].mean() >= 4:
        return None
    view = WristCamera(arm.pose, SHAPE)
    poly = geom.hull(np.asarray(SHOE_WRIST, float))
    sides = np.roll(poly, -1, axis=0) - poly
    normals = sides[:, [1, 0]] * [1, -1] / np.linalg.norm(sides, axis=1)[:, None]
    low = view.on_plane(poly + normals * 6, TABLE_Z)
    high = view.on_plane(poly + normals * 6, TABLE_Z + 0.082)
    along = view.on_plane(poly + normals * 6 + sides, TABLE_Z)
    n = np.cross(along - low, high - low)
    n = n / np.linalg.norm(n, axis=1)[:, None]
    center = view.on_plane(np.array([poly.mean(0)]), TABLE_Z)[0]
    n[np.einsum("ij,ij->i", n, center - low) > 0] *= -1
    return n, (low * n).sum(1)


def separate_by_view(planes, obstacles, transform=None):
    """Return an additional lower bound on separation from the initial multi-view silhouette."""
    n, b = planes
    if transform is not None:
        point, frame, shape = transform
        delta = frame * shape.frame.inv()
        b = b - shape.center @ n.T
        n = n @ delta.as_matrix().swapaxes(-1, -2)
        b = b + (n * point[:, None, :]).sum(-1)
    return np.minimum.reduce(
        [((item.corners() @ n.swapaxes(-1, -2)) - np.expand_dims(b, -2)).min(-2).max(-1) for item in obstacles]
    )
