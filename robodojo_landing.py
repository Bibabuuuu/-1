"""Bounded XY search on the observed box. All returned centers still need a full preview."""

import numpy as np

from robodojo_shoe_vision import FLAP_Z, RIM_Z, TABLE_Z, rotation


_OFFSETS = np.array([(x, y) for x in (-1., 0., 1.) for y in (-1., 0., 1.)])


def nearby_centers(center, radius_mm, *, normals=None, clearance=None, toward=None):
    """Refine promising translations from a coarse grid to 1 mm inside the allowed disk.

    Keep the requested center and a fine neighborhood there even if the estimated
    box clearance favors a different location. A margin only ranks proposals.
    """
    center = np.asarray(center, dtype=float)
    yield center
    if radius_mm <= 0:
        return
    radius = float(radius_mm)
    step = min(8., radius)
    visited = {(0., 0.)}
    emitted = set()
    anchors = np.zeros((1, 2))
    while True:
        if step == min(8., radius):
            ticks = np.arange(-int(radius / step), int(radius / step) + 1) * step
            samples = np.array(np.meshgrid(ticks, ticks)).reshape(2, -1).T
            # Also cover the boundary, including disks smaller than one millimeter.
            unit = _OFFSETS[np.any(_OFFSETS, axis=1)]
            samples = np.vstack((samples, radius * unit / np.linalg.norm(unit, axis=1)[:, None]))
        else:
            samples = (anchors[:, None, :] + step * _OFFSETS).reshape(-1, 2)
        samples = np.unique(samples, axis=0)
        distance = np.linalg.norm(samples, axis=1)
        samples = samples[distance <= radius + 1e-10]
        distance = np.linalg.norm(samples, axis=1)
        if normals is None:
            order = np.argsort(distance, kind="stable")
        else:
            # Distance to the closest edge and a tie-breaker favoring the request.
            margins = np.min(clearance - samples @ normals.T / 1000., axis=1)
            order = np.lexsort((distance, -np.round(margins, 8)))
        ranked = samples[order]
        anchors = np.vstack(([0., 0.], ranked[:3]))
        if normals is not None and toward is not None:
            # Also refine near the arm-facing part of the admissible region.
            quality = np.minimum(margins, (samples @ toward - radius) / 1000. + 0.015)
            anchors = np.vstack((anchors, samples[np.argmax(quality)]))
        fresh = []
        for xy in ranked:
            key = tuple(xy.round(7))
            if key not in visited:
                visited.add(key)
                fresh.append(xy)
        if fresh:
            # One winner per scale is tested before spending the budget on siblings.
            emitted.add(tuple(fresh[0].round(7)))
            yield center + fresh[0] / 1000.
        if step <= 1.:
            break
        step = max(1., step / 2.)
    # Explicitly retain 1/2/4/8 mm moves relative to the observation, including
    # diagonals. Then sample the rest of the coarse neighborhood.
    for offset in sorted(visited - {(0., 0.)}, key=lambda p: (np.hypot(*p), p)):
        if offset not in emitted and np.hypot(*offset) <= radius + 1e-10:
            emitted.add(offset)
            yield center + np.array(offset) / 1000.


def rim_clearance(rim, footprint, center, yaw_deg):
    """Signed margin of a rotated footprint to each observed convex rim edge."""
    edges = np.roll(rim, -1, axis=0) - rim
    sizes = np.linalg.norm(edges, axis=1)
    normals = np.column_stack((edges[:, 1], -edges[:, 0])) / sizes[:, None]
    angle = np.deg2rad(yaw_deg)
    c, s = np.cos(angle), np.sin(angle)
    rotated = (footprint - footprint.mean(axis=0)) @ np.array([[c, s], [-s, c]])
    free = np.sum((rim - center) * normals, axis=1) - np.max(rotated @ normals.T, axis=0)
    # Favor clearance near the two flap edges. This is a proposal ranking only.
    short = int(np.argmin(sizes))
    preference = free.copy()
    preference[[short, (short + 2) % 4]] -= .015
    return normals, free, preference


def interleaved(iterators):
    """Round-robin across nonempty independent generators, without precomputing paths."""
    pending = list(iterators)
    while pending:
        more = []
        for stream in pending:
            sample = next(stream, None)
            if sample is not None:
                yield sample
                more.append(stream)
        pending = more


def x5_base_xy(arm):
    return np.array([.3 if arm == "right" else -.3, -.45])


def x5_extension_margin(arm, positions, finger_axis):
    """Approximate signed reach (m) on the forward elbow branch, for ranking only.

    dual_x5.yml supplies the base poses, X5A.urdf the joint translations.
    Project link6 +X onto the radial plane to remove the joint4/5 offsets.
    Near a wrist singularity or on a different branch this estimate is unreliable.
    No candidate is accepted or eliminated by this estimate.
    """
    w = np.asarray(positions) - np.r_[x5_base_xy(arm), .765] - .02895 * finger_axis
    azimuth = np.arctan2(w[:, 1], w[:, 0]) + np.arcsin(.0005 / np.maximum(.0005, np.linalg.norm(w[:, :2], axis=1)))
    u = np.column_stack((np.cos(azimuth), np.sin(azimuth), np.zeros(len(w))))
    v = np.column_stack((-u[:, 1], u[:, 0], u[:, 2]))
    axis = finger_axis - v * (v @ finger_axis)[:, None]
    axis /= np.maximum(1e-8, np.linalg.norm(axis, axis=1))[:, None]
    elbow = w + .0005 * v - .02 * u - [0., 0., .1005] - .06775 * axis
    return .264 + np.hypot(.245, .056) - np.linalg.norm(elbow, axis=1)


# A bound on the *best possible* reach across all elbow branches. Leave
# 10 mm outside it for numerical and pose tolerance (cuRobo uses 1 mm
# position and 0.02 orientation tolerance for this fixed-base X5).
X5_REACH_BUFFER = .010


def x5_reach_bound(arm, positions, finger_axis):
    """Upper bound in m for link6, not a solution or a joint-limit check."""
    # In X5A.urdf the +/-86.5 mm offsets cancel about joint5's Z axis.
    # Remove joint6's offset along the requested finger direction. The
    # shoulder can move at most 20 mm horizontally toward that point.
    v = np.asarray(positions) - np.r_[x5_base_xy(arm), TABLE_Z + .1005] - .02895 * finger_axis
    radial = np.maximum(0., np.linalg.norm(v[..., :2], axis=-1) - .020)
    links = .264 + np.hypot(.245, .056) + np.hypot(.06775, .0005)
    return links - np.hypot(radial, v[..., 2])


def inward_lift(arm, start, raised):
    """If a vertical rise is tight, propose a diagonal rise with the same final Z and attitude."""
    inward = x5_base_xy(arm) - start[:2]
    distance = np.linalg.norm(inward)
    if raised[2] <= start[2] or distance < .020:
        return raised
    # Rank retractions only. A poor estimate never vetoes the original trajectory.
    moves = np.arange(0., min(distance / 2, .160) + 1e-9, .010)
    positions = np.tile(raised[:3], (len(moves), 1))
    positions[:, :2] += moves[:, None] * inward / distance
    margins = x5_extension_margin(arm, positions, rotation(raised).apply([1., 0., 0.]))
    if margins[0] >= .005:
        return raised
    clear = np.flatnonzero(margins >= .015)
    i = clear[0] if clear.size else np.argmax(margins)
    if not i:
        return raised
    adjusted = raised.copy()
    adjusted[:2] = positions[i, :2]
    return adjusted


def insertion_slack(rim, normals, links, pads, load):
    """Rank the projected interior envelopes at release, never replace clear()."""
    lengths = np.linalg.norm(np.roll(rim, -1, axis=0) - rim, axis=1)
    short = np.argmin(lengths) % 2
    slack = np.full(4, np.inf)
    for cloud, gap, conditional in ((links, .011, False), (pads, .011, True), (load, .015, True)):
        z = cloud[:, 2, None]
        flap = (np.arange(4) % 2 == short)
        limit = np.where(flap, FLAP_Z + gap, RIM_Z if conditional else RIM_Z + gap)
        offset = np.where(flap, .46 * np.maximum(0, z - RIM_Z), 0.)
        free = np.sum(rim * normals, axis=1) - cloud[:, :2] @ normals.T + offset
        margin = np.where(flap | (not conditional), gap, -.005)
        slack = np.minimum(slack, np.min(np.where(z <= limit, free - margin, np.inf), axis=0))
    return slack
