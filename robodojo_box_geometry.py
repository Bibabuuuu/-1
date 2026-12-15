"""Swept-volume checks for the upright X5 box and the arm that stays still."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from robodojo_box_vision import pixels
from robodojo_shoe import OBJECT_HEIGHTS
from robodojo_shoe_vision import FLAP_Z, HEAD, RIM_Z, TABLE_Z, rotation, unproject

# Physical units are metres. The short-side flap slope comes from the X5 box.
WALL = RIM_Z - TABLE_Z
FLAP = FLAP_Z - RIM_Z
OVERHANG = .46 * FLAP
# Conservative union of the camera stand's base, pole and upper camera housing.
STAND = (
    ((-.151, -.516, .715), (.151, -.424, .775)),
    ((-.034, -.504, .715), (.034, -.436, .818)),
    ((-.016, -.486, .715), (.016, -.454, 1.353)),
    ((-.042, -.491, 1.247), (.090, -.405, 1.353)),
)


def visible_rim_samples(box, arms, radii):
    """Conservative head-to-rim ray screen using both X5 sphere models.

    Counts per side are a preflight estimate. The RGB measurement after
    withdrawal still has to find the real edges.
    """
    rim = box.rim
    xy = np.linspace(rim, np.roll(rim, -1, axis=0), 32).reshape(-1, 2)
    rays = np.c_[xy, np.full(len(xy), RIM_Z)] - HEAD
    clear = np.ones(len(xy), dtype=bool)
    for centers in arms:
        delta = centers - HEAD
        t = np.clip((delta @ rays.T) / np.sum(rays**2, axis=1), 0., 1.)
        gap = np.linalg.norm(delta[:, None, :] - t[:, :, None]*rays, axis=2)
        clear &= np.all(gap > radii[:, None] + .004, axis=0)
    counts = clear.reshape(32, 4).sum(axis=0)
    if (counts >= 16).sum() < 3:
        raise ValueError("撤腕后手臂仍遮挡箱口，预计可见过半的箱沿少于三条")
    return counts.tolist()


def hull(points):
    p = cv2.convexHull(np.asarray(points, np.float32)).reshape(-1, 2)
    if len(p) < 3 or cv2.contourArea(p) < .00008:
        raise ValueError("物品轮廓不足以检查扫掠空间")
    return p.astype(float)


@dataclass
class Obstacle:
    name: str
    xy: np.ndarray
    bottom: float
    top: float

    def normals(self):
        edges = np.roll(self.xy, -1, axis=0) - self.xy
        return edges[:, [1, 0]] * [1, -1] / np.linalg.norm(edges, axis=1)[:, None]

    def distance(self, xyz):
        # Lower bound on distance to the closed prism. Conservative near vertices.
        d = np.maximum(self.bottom - xyz[..., 2], xyz[..., 2] - self.top)
        for point, normal in zip(self.xy, self.normals()):
            d = np.maximum(d, (xyz[..., :2] - point) @ normal)
        return d


def carried(transfer, pose):
    """Enclose both ends of each vertical generator after rotation about link6."""
    item = transfer.item
    if item not in OBJECT_HEIGHTS or transfer.stage not in ("lifted", "transported"):
        raise ValueError("请先复核另一臂持物状态并移开，不能在尚未确认起抬时搬箱")
    pick = transfer.prepared[0]
    local = np.asarray(transfer.payload, float)
    height = max(OBJECT_HEIGHTS[item][1], float(transfer.object_height))
    if (local.ndim != 2 or local.shape[1] != 3 or not np.isfinite(local).all()
            or not np.isfinite(height) or height > .2):
        raise ValueError("静止手持物范围无效")
    up = rotation(pick).inv().apply([0., 0., height])
    verts = rotation(pose).apply(np.vstack((local, local + up))) + pose[:3]
    if verts[:, 2].min() < TABLE_Z + .010:
        raise ValueError("另一臂持物未确认离桌")
    return Obstacle("held_" + item, hull(verts[:, :2]), verts[:, 2].min(), verts[:, 2].max())


def obstacles(labels, shape, held=None, *, pad_px=0., height_scale=1.):
    """Extrude each silhouette on the table and at its assumed top height.

    The optional image-space box adds a symmetric annotation error allowance.
    A held payload already has a separate wrist-relative 3D envelope.
    """
    expected = set(OBJECT_HEIGHTS)
    if held is not None:
        expected.remove(held.name.removeprefix("held_"))
    if not isinstance(labels, dict) or set(labels) != expected:
        raise ValueError(f"必须逐一提供全部未持物品的轮廓 {sorted(expected)}")
    result = []
    for name, values in labels.items():
        if not isinstance(values, list) or not 3 <= len(values) <= 32:
            raise ValueError(f"{name} 需提供 3–32 个可见轮廓点")
        px = pixels(values, len(values), shape)
        if cv2.contourArea(cv2.convexHull(px.astype(np.float32))) < 40:
            raise ValueError(f"{name} 标注面积过小")
        if pad_px:
            offsets = pad_px * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
            px = (px[:, None] + offsets).reshape(-1, 2)
        top = TABLE_Z + height_scale * OBJECT_HEIGHTS[name][1]
        xy = hull(np.vstack([unproject(px, z, shape)[:, :2] for z in (TABLE_Z, top)]))
        result.append(Obstacle(name, xy, TABLE_Z, top))
    return result + ([held] if held is not None else [])


def gap_check(name, distances, margin=.004):
    i = np.argmin(distances)
    gap = float(distances.flat[i])
    if not np.isfinite(gap) or gap < margin:
        index = np.unravel_index(i, distances.shape)[0]
        raise ValueError(f"{name} 间隙不足 {1000*gap:.1f} mm，样本 {index}，需 {margin*1000:g} mm")
    return round(gap * 1000, 2)


class BoxSweep:
    def __init__(self, source, target, progress, lift, via=None):
        self.xy = source.center + progress[:, None] * (target.center - source.center)
        if via is not None:
            self.xy += (1 - np.abs(2 * progress[:, None] - 1)) * (via - (source.center + target.center) / 2)
        angle = source.yaw + progress * (target.yaw - source.yaw)
        c, s = np.cos(angle), np.sin(angle)
        self.axes = np.stack((np.c_[c, s], np.c_[-s, c]), axis=1)
        self.half = source.size / 2
        self.z = TABLE_Z + lift
        self.half_width = np.array([self.half[0] + OVERHANG, self.half[1]])

    def gaps(self, obj, flaps):
        # Separating axes of the object and of the moving box. Include the
        # whole upper rectangle for flaps, so an overhanging payload fails closed.
        half = self.half_width if flaps else self.half
        bottom, top = (WALL, WALL + FLAP) if flaps else (0., WALL)
        sep = np.maximum(self.z + bottom - obj.top, obj.bottom - self.z - top)
        local = (obj.xy - self.xy[:, None, :]) @ self.axes.transpose(0, 2, 1)
        sep = np.maximum(sep, np.maximum(local.min(1) - half, -local.max(1) - half).max(1))
        for point, normal in zip(obj.xy, obj.normals()):
            sep = np.maximum(sep, (self.xy - point) @ normal - np.abs(self.axes @ normal) @ half)
        return sep

    def check(self, bodies):
        limits = np.abs(self.axes.transpose(0, 2, 1)) @ self.half
        table = np.array([.7, .55]) - np.abs(self.xy - [0, -.05]) - limits
        gaps = {"table_edge": gap_check("箱底超出桌面", table, .010)}
        routes = {obj.name: np.minimum(self.gaps(obj, False), self.gaps(obj, True)) for obj in bodies}
        blocked = [f"{key} ({values[-1]*1000:.1f} mm)" for key, values in routes.items() if values[-1] < .006]
        if blocked:
            raise ValueError("落箱区占用或间隙不足，需清障或换位，" + "、".join(blocked))
        for key, values in routes.items():
            gaps[key] = gap_check("搬箱路径与 " + key, values, .006)
        for lo, hi in STAND:
            x, y, z = lo
            u, v, w = hi
            pole = Obstacle("stand", np.array([[x, y], [u, y], [u, v], [x, v]]), z, w)
            gap_check("箱体与相机支架", self.gaps(pole, True))
            gap_check("箱体与相机支架", self.gaps(pole, False))
        return gaps

    def arm_clearance(self, centers, radii, pads, name, contact=None):
        p = (centers[..., :2] - self.xy[:, None, :]) @ self.axes.transpose(0, 2, 1)
        x, y = p[..., 0], p[..., 1]
        z = centers[..., 2] - self.z[:, None]
        a, b = self.half
        # Only the two moving fingers may straddle the chosen wall while closing.
        # All other spheres see a solid box. Both inclined flaps remain obstacles.
        outer = np.maximum.reduce((abs(x)-a, abs(y)-b, z-WALL, -z))
        if contact is not None:
            offset, attached = contact
            within = pads[None, :] & (abs(x-offset) < .033)
            near = np.hypot(y+b, np.maximum(np.maximum(z-WALL, -z), 0.))
            contact_zone = within & attached[:, None] & (abs(y+b) < .055) & (z > .018)
            side = np.minimum(a-abs(x), np.minimum(b-y, z))
            finger = np.where(contact_zone, side, np.minimum(side, near))
            outer = np.where(within & (abs(y+b) < .090) & (z < WALL+.060), finger, outer)
        rise = np.clip((.46 * (abs(x)-a) + z-WALL) / (1+.46**2), 0., FLAP)
        flap = np.sqrt((abs(x)-a-.46*rise)**2 + (z-WALL-rise)**2 + np.maximum(abs(y)-b, 0.)**2)
        return gap_check(name, np.minimum(outer, flap) - radii, .002)


def arm_sweep(model, arm, qs, widths, fixed, bodies, sweep, offset, attached):
    """Evaluate real IK results including intermediate joints and gripper sweeps."""
    poses, centers = model.frames(arm, qs, widths)
    model.check_self(centers)
    radii = model.radii
    active = model.names != "base_link"
    gaps = {
        "table": gap_check("手臂与桌面", centers[:, active, 2] - radii[active] - TABLE_Z),
        "wall": sweep.arm_clearance(centers, radii, model.pads, "搬箱臂与箱体或翻盖", (offset, attached)),
        "stationary": sweep.arm_clearance(fixed, radii, model.pads, "另一臂与箱体或翻盖"),
    }
    sep = cdist(centers.reshape(-1, 3), fixed[0]).reshape(len(qs), len(radii), -1)
    sep -= radii[None, None, :]
    gaps["arms"] = gap_check("两臂", sep.min(axis=2) - radii, .008)
    for lo, hi in STAND:
        delta = np.maximum(lo - centers, centers - hi)
        gap_check("手臂与支架", np.linalg.norm(np.maximum(delta, 0.), axis=2) - radii)
    for obj in bodies:
        gaps[obj.name] = gap_check("搬箱臂与 " + obj.name, obj.distance(centers) - radii,
                                   .008 if obj.name.startswith("held_") else .004)
    return poses, gaps
