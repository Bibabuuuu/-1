"""Offline X5 ideal-chain witnesses. No cuRobo or simulator calls.

The eight analytical branches come from the archived X5 shoulder-plane
analysis. Only the local benchmark uses them. Live previews always require
the official solver and the calibrated FK/collision checks.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from robodojo_landing import x5_base_xy
from robodojo_shoe_vision import TABLE_Z


def branches(arm, poses):
    frame = Rotation.from_quat(poses[:, 3:], scalar_first=True).as_matrix()
    finger, jaw = frame[:, :, 0], frame[:, :, 1]
    wrist = poses[:, :3] - np.r_[x5_base_xy(arm), TABLE_Z + .1005] - .02895 * finger
    radius = np.linalg.norm(wrist[:, :2], axis=1)
    bearing = np.arctan2(wrist[:, 1], wrist[:, 0])
    offset = np.arcsin(.0005 / np.maximum(radius, .0005))
    first, second = .264, np.hypot(.245, .056)
    delta = np.arctan2(.056, .245)

    def dot(a, b):
        return np.sum(a * b, axis=1)

    for theta in (bearing + offset, bearing + np.pi - offset):
        u = np.c_[np.cos(theta), np.sin(theta), np.zeros(len(poses))]
        v = np.c_[-u[:, 1], u[:, 0], u[:, 2]]
        axial = dot(finger, v)
        plane = finger - axial[:, None] * v
        length = np.linalg.norm(plane, axis=1)
        for sign in (1, -1):
            x = sign * plane / np.maximum(length[:, None], 1e-12)
            c, s = dot(x, u), -x[:, 2]
            a = dot(wrist, u) - .02 - .06775 * c
            b = wrist[:, 2] + .06775 * s
            d = np.hypot(a, b)
            valid = ((radius > .0005) & (length > 1e-7) &
                     (d >= first - second) & (d <= first + second))
            roll = np.arctan2(-axial, dot(x, finger))
            y = x * np.sin(roll)[:, None] + v * np.cos(roll)[:, None]
            z = s[:, None] * u + c[:, None] * [0., 0., 1.]
            turn = np.arctan2(dot(jaw, z), dot(jaw, y))
            elbow = np.arccos(np.clip((d*d - first**2 - second**2) / (2*first*second), -1, 1))
            for bend in (elbow, -elbow):
                slope = np.arctan2(b, a) - np.arctan2(second*np.sin(bend), first + second*np.cos(bend))
                q2 = np.pi - slope
                q23 = delta - slope - bend
                q = np.c_[theta - np.pi / 2, q2, q2 - q23, q23 - np.arctan2(s, c), roll, turn]
                yield np.where(valid[:, None], (q + np.pi) % (2*np.pi) - np.pi, np.nan)


def solve(arm, poses, seed):
    candidates = np.stack(list(branches(arm, np.asarray(poses))), axis=1)
    solution = []
    for i, choices in enumerate(candidates):
        delta = choices - seed
        delta[:, :5] = (delta[:, :5] + np.pi) % (2*np.pi) - np.pi
        valid = (np.isfinite(delta).all(axis=1) & (np.abs(choices[:, -1]) <= 3.14))
        if not valid.any():
            return {"ok": False, "index": i, "reason": "未找到离线解析解"}
        seed = seed + delta[np.argmin(np.where(valid, np.linalg.norm(delta, axis=1), np.inf))]
        solution.append(seed.tolist())
    return {"ok": True, "joints": solution}
