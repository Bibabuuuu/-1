"""Read-only comparison of shoe release evidence on a completed four-step wrist probe."""

import cv2
import numpy as np

from robodojo_shoe_vision import MIN_FEATURES, rotation, track_features
from robodojo_wrist_tracking import WristCamera


def _expected_motion(poses, tracks, floor, height):
    """Nearest stationary projection anywhere between the support and the top of the shoe."""
    start = WristCamera(poses[0], (480, 640))
    low = start.on_plane(tracks[0], floor)
    high = start.on_plane(tracks[0], floor + height)
    minimum, errors = [], []
    for pose, measured in zip(poses[1:], tracks[1:]):
        camera = WristCamera(pose, (480, 640))
        base = camera.project(low)
        ray = camera.project(high) - base

        def distance(points):
            fraction = np.sum((points - base) * ray, axis=1) / np.maximum(1e-8, np.sum(ray * ray, axis=1))
            return np.linalg.norm(points - (base + fraction.clip(0, 1)[:, None] * ray), axis=1)

        minimum.append(distance(tracks[0]))
        errors.append(distance(measured))
    return np.asarray(minimum), np.asarray(errors)


def compare_motion(tracks, poses, widths, floor, height):
    """All quantities are visible to the robot. Track dropouts are NaNs, never yes votes."""
    rise = poses[-1, 2] - poses[0, 2]
    details = {"rise_mm": round(float(1000 * rise), 2)}
    if rise < .008 or np.linalg.norm(poses[-1, :2] - poses[0, :2]) > .004:
        return {**details, "verdict": "hold", "reason": "提腕位移不足或横移过大"}
    ref = tracks[0]
    camera = WristCamera(poses[0], (480, 640))
    half_gap = np.min(widths) / 2000.
    tips = np.array([[.158, side * half_gap, -.018] for side in (-1, 1)])
    edges = np.sort(camera.project(rotation(poses[0]).apply(tips) + poses[0, :3])[:, 0])
    inside = (ref[:, 0] >= edges[0] + 10) & (ref[:, 0] <= edges[1] - 10)
    motion, error = _expected_motion(poses, tracks, floor, height)
    drift = np.linalg.norm(tracks[1:] - ref, axis=2)
    # Count all initially informative points in the denominator, including lost matches.
    eligible = inside & np.isfinite(motion[-1]) & (motion[-1] >= 6)
    valid = eligible & np.isfinite(error[-1]) & np.isfinite(drift[-1])
    early = (error[:-1] <= 3) & (motion[:-1] >= 1.5) & (drift[:-1] >= .55 * motion[:-1])
    votes = valid & (error[-1] <= 3) & (drift[-1] >= 6) & (early.sum(axis=0) >= 2)
    counter = valid & (drift[-1] <= .35 * motion[-1]) & (error[-1] > 3)

    # Check the last increment separately so a late catch isn't hidden by early movement.
    delta = motion[-1] - motion[-2]
    continued = valid & np.isfinite(drift[-2]) & (delta >= 1) & ((drift[-1] - drift[-2]) >= .55 * delta)
    halves, terminal = [], []
    for region in (ref[:, 1] < 239.5, ref[:, 1] >= 239.5):
        zone = valid & region
        halves.append(int((votes & region).sum()))
        terminal.append(bool((continued & region).sum() >= max(3, .65 * zone.sum())
                             and np.median(drift[-1, zone] / motion[-1, zone]) >= 1.))
    details.update(possible=int(eligible.sum()), consistent=int(votes.sum()), counter=int(counter.sum()),
                   halves=halves, terminal=terminal)
    if counter.sum() >= 3 and np.max(np.ptp(ref[counter], axis=0)) >= 10:
        return {**details, "verdict": "attached", "reason": "多个点随腕移动"}
    if votes.sum() < max(10, MIN_FEATURES, .65 * eligible.sum()):
        return {**details, "verdict": "hold", "reason": "多帧一致点不足"}
    if min(halves) < 3 or np.min(np.ptp(ref[votes], axis=0)) < 32:
        return {**details, "verdict": "hold", "reason": "鞋面两侧证据不全"}
    if not all(terminal):
        return {**details, "verdict": "hold", "reason": "末步或累计视差不足"}
    return {**details, "verdict": "separated", "reason": "两区及末步符合静止投影"}

def evaluate_probe(start, frames, reference, pose, floor, height):
    """Re-track exactly the four actual readbacks following release_settled, off the control thread."""
    step, width = start
    if [f[0] for f in frames] != list(range(step + 1, step + 5)):
        return {"verdict": "hold", "reason": "缺少连续四步提腕画面"}
    widths = np.asarray([width, *(f[1] for f in frames)], dtype=float)
    poses = np.asarray([pose, *(f[2] for f in frames)], dtype=float)
    if (poses.shape != (5, 7) or not np.isfinite(poses).all() or not np.isfinite(widths).all()
            or np.min(widths) <= 0 or not np.isfinite([floor, height]).all() or height <= 0):
        return {"verdict": "hold", "reason": "腕姿或开度读数不完整"}
    gray, points = reference
    if (gray.shape != (480, 640) or len(points) < MIN_FEATURES or not np.isfinite(points).all()
            or any(f[3].shape != (480, 640, 3) for f in frames)):
        return {"verdict": "hold", "reason": "腕图或起始特征不足"}
    tracks = np.full((5, len(points), 2), np.nan)
    tracks[0] = points
    for i, (_, _, _, rgb) in enumerate(frames, 1):
        seen, kept = track_features(gray, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), points, levels=3)
        tracks[i, kept] = seen
    return compare_motion(tracks, poses, widths, floor, height)
