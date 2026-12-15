"""Synchronized, interpolated X5 sweeps for the bench-only release-to-staging window."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from withdraw_proposal import SHAPE, box, pick, require, rotation, tcp
import robodojo_box_geometry as geom
from robodojo_shoe_vision import HEAD, RIM_Z, TABLE_Z

RETREAT = 61
WINDOW = RETREAT + 12


def left_path(start, route):
    """Limit TCP translation and rotation separately, without padding time."""
    require(type(route["delay"]) is int and 0 <= route["delay"] <= WINDOW, "bad delay")
    return tcp_path(start, route["points"], max_goals=3, x_range=(-0.42, 0.16))


def tcp_path(start, points, *, max_goals=16, x_range=(-0.42, 0.42)):
    """Interpolate relative world-Z turns and absolute TCP positions for either arm."""
    goals = np.asarray(points)
    require(
        goals.ndim == 2
        and 1 <= len(goals) <= max_goals
        and goals.shape[1:] == (4,)
        and goals.dtype.kind in "fiu"
        and np.isfinite(goals).all(),
        "invalid goals",
    )
    origin = rotation(start)
    last, yaw = tcp(start), 0.0
    poses = []
    for x, y, z, angle in goals:
        point = np.array([x, y, z]) / 1000.0
        require(
            x_range[0] <= point[0] <= x_range[1]
            and -0.40 <= point[1] <= 0.05
            and 0.89 <= point[2] <= 1.10
            and abs(angle) <= 120,
            "outside staging workspace",
        )
        n = int(np.ceil(max(np.linalg.norm(point - last) / 0.005, abs(angle - yaw) / 2.5)))
        require(0 < n <= 100 - len(poses), "empty segment or too many steps")
        for i in range(1, n + 1):
            f = i / n
            turn = Rotation.from_euler("z", yaw + f * (angle - yaw), degrees=True) * origin
            poses.append(np.r_[last + f * (point - last) - turn.apply(box.TCP), turn.as_quat(scalar_first=True)])
        last, yaw = point, angle
    return np.asarray(poses)


def right_tail(plan):
    require(
        list(plan.phases[-WINDOW - 1 :]) == ["open"] + ["withdraw"] * RETREAT + ["spread"] * 12, "release order"
    )
    q, poses, cmd = [np.asarray(x[-WINDOW:], float) for x in (plan.joints, plan.poses, plan.commands)]
    require(
        q.shape == (WINDOW, 6)
        and poses.shape == (WINDOW, 7)
        and np.array_equal(cmd, np.r_[np.full(RETREAT, box.x5_opening(box.OPEN)), np.ones(12)]),
        "right command differs from withdrawal",
    )
    return q, poses, cmd


@dataclass
class Schedule:
    q: np.ndarray  # measured start + [left joints, left width, right joints, right width] in m, rad
    left: np.ndarray
    right: np.ndarray
    commands: np.ndarray
    delay: int
    count: int

    def __len__(self):
        return len(self.commands)

    def action(self, i):
        require(0 <= i < len(self), "out of schedule")
        q = self.q[i + 1]
        return dict(
            joints=dict(left=q[:6].tolist(), right=q[7:13].tolist()),
            grippers=dict(left=float(self.commands[i, 0]), right=float(self.commands[i, 1])),
        )


def schedule(obs, plan, poses, joint_path, delay):
    a, b = [box.Arm.read(obs, name) for name in ("left", "right")]
    q, p, cmd = right_tail(plan)
    require(
        abs(b.width - box.OPEN) <= 0.004 and 0.010 < a.width < 0.019 and plan.held.grip_command == 0.04,
        "expected released right and loaded left",
    )
    require(type(delay) is int and 0 <= delay <= WINDOW and 1 <= len(poses) <= 100, "invalid schedule")
    require(np.shape(joint_path) == (len(poses), 6) and np.isfinite(joint_path).all(), "bad left IK")
    n = max(WINDOW, delay + len(poses))
    i = np.arange(1, n + 1)
    lidx = np.clip(i - delay, 0, len(poses))
    ridx = np.minimum(i, WINDOW) - 1
    width = np.r_[np.full(RETREAT, box.OPEN), np.linspace(box.OPEN, box.X5_MAX_GAP_M, 13)[1:]]
    path = np.c_[np.vstack([a.joints, joint_path])[lidx], np.full(n, a.width), q[ridx], width[ridx]]
    start = np.r_[a.joints, a.width, b.joints, b.width]
    return Schedule(
        np.vstack([start, path]),
        np.vstack([a.pose, poses])[lidx],
        p[ridx],
        np.c_[np.full(n, plan.held.grip_command), cmd[ridx]],
        delay,
        len(poses),
    )


def rim_clear(target, arms, radii, body):
    if body is None:
        return geom.visible_rim_samples(target, arms, radii)
    # Conservative lower bound. Subtract every payload-blocked ray, even if also blocked by an arm.
    counts = geom.visible_rim_samples(target, arms, radii)
    rim = target.rim
    xy = np.linspace(rim, np.roll(rim, -1, axis=0), 32).reshape(-1, 2)
    rays = np.c_[xy, np.full(len(xy), RIM_Z)] - HEAD
    normal = body.normals()
    mat = np.vstack([np.c_[normal, np.zeros(len(normal))], [0, 0, 1], [0, 0, -1]])
    bound = np.r_[(normal * body.xy).sum(1), body.top, -body.bottom] + 0.004
    slope = mat @ rays.T
    slack = (bound - mat @ HEAD)[:, None]
    t = slack / np.where(slope != 0, slope, 1)
    near = np.maximum(0, np.where(slope < 0, t, -np.inf).max(0))
    far = np.minimum(1, np.where(slope > 0, t, np.inf).min(0))
    blocked = (near <= far) & ~np.any((slope == 0) & (slack < 0), axis=0)
    visible = np.maximum(0, counts - blocked.reshape(32, 4).sum(0))
    require((visible >= 16).sum() >= 3, f"载荷与手臂遮挡箱沿 {visible.tolist()}")
    return visible.tolist()


def arm_environment(model, centers, sweep, other, arm, contact):
    radii = model.radii
    active = model.names != "base_link"
    model.check_self(centers)
    gaps = {
        "wall": sweep.arm_clearance(centers, radii, model.pads, arm + " 箱体或翻盖", contact),
        "table": geom.gap_check(arm + " 桌面", centers[:, active, 2] - radii[active] - TABLE_Z),
    }
    for j, (lo, hi) in enumerate(geom.STAND):
        delta = np.maximum(lo - centers, centers - hi)
        gaps[f"stand_{j}"] = geom.gap_check(arm + " 支架", np.linalg.norm(np.maximum(delta, 0.0), axis=2) - radii)
    for obj in other:
        gaps[obj.name] = geom.gap_check(arm + " " + obj.name, obj.distance(centers) - radii)
    return gaps


def joint_jumps(path):
    require(path.ndim == 2 and path.shape[1] == 14 and len(path) > 1 and np.isfinite(path).all(), "invalid sweep")
    jumps = np.max(np.abs(np.diff(path, axis=0)), axis=1)
    require(jumps.max() < 0.36, f"joint jump {jumps.max():.3f}")
    return jumps


def check_sweep(model, plan, args, target, path, *, intended=None, visibility=True):
    joint_jumps(path)  # Validate recorded joint data before reading scene metadata.
    return dual_sweep(
        model,
        target,
        path,
        args["obstacles_px"],
        held=plan.held,
        held_arm="left",
        withdraw=("right", plan.source, args["wall_grasp_px"], WINDOW),
        intended=intended,
        visibility=visibility,
    )


def dual_sweep(
    model, target, path, outlines, *, held=None, held_arm=None, withdraw=None, intended=None, visibility=True
):
    """Check both moving arms. Only the certified withdrawing pads may straddle a wall."""
    require(
        (held is None and held_arm is None) or (held is not None and held_arm in ("left", "right")),
        "unbound payload",
    )
    jumps = joint_jumps(path)
    counts = np.maximum(2, np.ceil(jumps / 0.018).astype(int))
    dense = np.vstack([path[0], box.interpolate(path, counts)])
    idx = counts.cumsum()
    left, lcenters = model.frames("left", dense[:, :6], dense[:, 6])
    right, rcenters = model.frames("right", dense[:, 7:13], dense[:, 13])
    if intended is not None:
        for expected, actual, label in [(intended.left, left, "left"), (intended.right, right, "right")]:
            box.verify_pose(expected, actual[idx], 0.002, 0.035, label + " 正向复核")
    zero = np.zeros(len(dense))
    contacts = {"left": None, "right": None}
    if withdraw is not None:
        side, source, pixel, spread = withdraw
        require(side in contacts and side != held_arm and spread > 0, "invalid withdraw")
        contacts[side] = (source.grip_offset(pixel, SHAPE), zero.astype(bool))
    sweep = geom.BoxSweep(target, target, zero, zero)
    moving, opposite, other_arm = (right, lcenters, "left") if held_arm == "right" else (left, rcenters, "right")
    body = geom.carried(held, moving[0]) if held is not None else None
    other = geom.obstacles(outlines, SHAPE, body, pad_px=box.OUTLINE_PAD_PX)
    if held is not None:
        other = other[:-1]
    gaps = dict(
        left=arm_environment(model, lcenters, sweep, other, "left", contacts["left"]),
        right=arm_environment(model, rcenters, sweep, other, "right", contacts["right"]),
    )
    radii = model.radii
    radii_sum = radii[:, None] + radii
    gaps["arms"] = geom.gap_check(
        "双臂", np.array([(cdist(a, b) - radii_sum).min() for a, b in zip(lcenters, rcenters)]), 0.008
    )
    payload = {}
    for k, pose in enumerate(moving if held is not None else ()):
        body = geom.carried(held, pose)
        try:
            detail = pick.payload_clearance(body, np.zeros((1, 3)), target, other, opposite[k : k + 1], radii)
        except ValueError as exc:
            raise ValueError(f"持物扫掠 {k}/{len(left) - 1}: {exc}") from exc
        detail[other_arm] = detail.pop("stationary")
        for name, gap in detail.items():
            payload[name] = min(payload.get(name, gap), gap)
    if held is not None:
        gaps[held.item] = payload
    result = dict(samples=len(dense), gaps_mm=gaps)
    if visibility:
        result["visible_of_32"] = rim_clear(target, (lcenters[-1], rcenters[-1]), radii, body)
        if withdraw is not None and len(idx) > spread:
            k = idx[spread - 1]
            result["spread_visible_of_32"] = rim_clear(
                target,
                (lcenters[k], rcenters[k]),
                radii,
                geom.carried(held, moving[k]) if held is not None else None,
            )
    return result
