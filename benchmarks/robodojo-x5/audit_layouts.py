"""Read-only X5 layout audit using existing state logs and manual RGB labels.

Run from a checkout with numpy, scipy and opencv-python. No camera, simulator,
model, credentials or actuator connection. Optional --logs checks the original
local RGB files and archived controls. All calculations are in mm unless noted.
"""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
try:
    from robodojo_shoe_vision import TABLE_Z, RIM_Z, project, unproject, rotation
finally:
    sys.path.pop(0)

SHAPE = (480, 640)
GRID_X = (-30, 0, 30)
GRID_Y = (-135, -105, -75)
PIXEL_ERROR = 3
HEIGHT_FACTOR = 1.25
# Last observation before closing, not the contacted object's centre.
PICKS = {"hammer": (70, "left"), "rim": (130, "right"), "car": (369, "right"),
         "brush": (619, "left"), "shoe": (811, "right")}


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(l) for l in p.read_bytes().splitlines() if l.strip()]


def require(test, reason):
    if not test:
        raise ValueError(reason)


def midpoint(state, arm):
    pose = np.asarray(state[arm + "_ee_pose"])
    return 1000 * (pose[:3] + rotation(pose).apply([.145, 0, -.00144]))


def ground(pix, z):
    return unproject(pix, z, SHAPE)[:, :2] * 1000


def image(points):
    return project(np.atleast_2d(points) / 1000, SHAPE)


def hull(pts):
    return pts[ConvexHull(pts).vertices]


def occupied(pixels, height, margin=0):
    # Extrude the silhouette rays between the table and an assumed upper plane.
    # This is a conservative envelope only if those height and mask bounds hold.
    shifts = list(itertools.product([-margin, margin], repeat=2)) if margin else [(0, 0)]
    return hull(np.vstack([ground(np.array(pixels) + d, TABLE_Z + h / 1000)
                           for d in shifts for h in (0, height)]))


def signed_gap(a, b):
    """Signed planar separation for convex sets in mm, negative for overlap.

    This does not measure penetration in 3D or test a motion trajectory.
    """
    p = hull((a[:, None, :] - np.atleast_2d(b)).reshape(-1, 2))
    return -float(cv2.pointPolygonTest(p.astype('float32'), (0., 0.), True))


def near_edge_distance(xy, rim):
    a, b = rim[:2]
    d = b - a
    return float(np.linalg.norm(xy - a - d * np.clip((xy - a) @ d / (d @ d), 0, 1)))


def verify_points(case, bounds, target):
    """Conditional inclusion test independent of an object's convex outline.

    At a fixed height, rays through a pixel rectangle intersect the horizontal
    plane in a convex quadrilateral. Intermediate heights give homothetic
    sections. Testing their extreme vertices against all four extreme centre
    offsets suffices for inclusion in the convex footprint at the same yaw.
    The inscribed disc bound is independent of yaw.
    """
    centered = (target - target.mean(0)).astype("float32")
    radius = float(cv2.pointPolygonTest(centered, (0., 0.), True))
    corners = np.array(list(itertools.product(GRID_X[::2], GRID_Y[::2])))
    results = {}
    for obj, pixel in case.get("witnesses", {}).items():
        ray_pixels = np.add(pixel, list(itertools.product([-PIXEL_ERROR, PIXEL_ERROR], repeat=2)))
        points = np.vstack([ground(ray_pixels, TABLE_Z + h / 1000)
                            for h in (0, bounds[obj] * HEIGHT_FACTOR)])
        require(cv2.pointPolygonTest(np.array(case[obj], np.float32),
                                    tuple(pixel), True) > 0, obj)
        shifted = (points[:, None] - corners).reshape(-1, 2)

        def margin(poly, pts):
            return min(cv2.pointPolygonTest(poly.astype("float32"), tuple(pt), True)
                       for pt in pts)

        furthest = float(np.linalg.norm(shifted, axis=1).max())
        results[obj] = dict(pixel=pixel, fixed_target=round(margin(target, points), 1),
                            region_same_yaw=round(margin(centered, shifted), 1),
                            region_any_yaw_bound=round(radius - furthest, 1),
                            max_radius=round(furthest, 1), inradius=round(radius, 1))
    return results


def scene(case, bounds, target, hand):
    rim = ground(case["rim"], RIM_Z)
    edge = rim[1] - rim[0]
    angle = np.degrees(np.arctan2(edge[1], edge[0]))
    envelopes = {k: occupied(case[k], h) for k, h in bounds.items()}
    gap = {k: signed_gap(poly, target) for k, poly in envelopes.items()}
    # These two sensitivity cases are not statistical confidence intervals.
    flat = {k: signed_gap(occupied(case[k], 0), target) for k in bounds}
    expanded = {k: occupied(case[k], h * HEIGHT_FACTOR, PIXEL_ERROR) for k, h in bounds.items()}
    wide = {k: signed_gap(poly, target) for k, poly in expanded.items()}
    wide_probes = {k: max(0., signed_gap(poly, hand[k][:2])) for k, poly in expanded.items()}
    probes = {}
    for k, p in hand.items():
        if k == "rim":
            probes[k] = near_edge_distance(p[:2], rim)
        else:
            probes[k] = max(0., signed_gap(envelopes[k], p[:2]))
    # Nine probes in the historical preferred area, holding yaw and footprint fixed.
    # Clip nothing out of the scene. No sweep, approach, reach or release test here.
    offsets = target - target.mean(0)
    candidates = []
    for x, y in itertools.product(GRID_X, GRID_Y):
        proposal = offsets + [x, y]
        g = {k: signed_gap(poly, proposal) for k, poly in envelopes.items()}
        candidates.append(dict(center=[x, y], flagged=[k for k, v in g.items() if v <= 0],
                               min_gap=round(min(g.values()), 1),
                               px=footprint_px(proposal)))
    return dict(seed=case["seed"], layout=case["layout"], center=rim.mean(0).round(1).tolist(),
                yaw_deg=round(float(angle), 1),
                target_gap={k: round(v, 1) for k, v in gap.items()},
                table_only_gap={k: round(v, 1) for k, v in flat.items()},
                expanded_gap={k: round(v, 1) for k, v in wide.items()},
                old_grip_distance={k: round(v, 1) for k, v in probes.items()},
                expanded_grip_distance={k: round(v, 1) for k, v in wide_probes.items()},
                grid=candidates, witnesses=verify_points(case, bounds, target))


def footprint_px(target):
    return image(np.c_[target, np.full(len(target), TABLE_Z * 1000)]).round(2).tolist()


def geometry():
    data = read(HERE / "layout_cases.json")
    trace = read(HERE / "trace.json")
    runs = read(HERE / "runs.json")
    digest = hashlib.sha256((HERE / "states.jsonl").read_bytes()).hexdigest()
    require(len(runs) == 2 and all(digest == run["states_sha256"] for run in runs),
            "Unexpected reference states")
    require(data["format"] == 1 and all(c["step"] == c["layout"] == 0 for c in data["cases"]),
            "Expected initial frame of layout 0 for each seed")
    require(hashlib.sha256((HERE / "executedPlan.json").read_bytes()).hexdigest() ==
            trace["sha256"], "Unexpected reference plan")
    states = rows(HERE / "states.jsonl")
    moves = read(HERE / "executedPlan.json")["moves"]
    require(len(states) == len(moves) + 1 == 1236, "Invalid reference state count")
    hand = {}
    for k, (i, arm) in PICKS.items():
        require(moves[i]["grippers"][arm] < moves[i-1]["grippers"][arm],
                "Not a gripper close: " + k)
        hand[k] = midpoint(states[i], arm)
    target = np.array(data["target_rim_xy_mm"])
    require(target.shape == (4, 2) and cv2.isContourConvex(target.astype("float32")),
            "Reference rim must be a convex quadrilateral in boundary order")
    result = dict(target_px=footprint_px(target),
                  target_center=target.mean(0).round(1).tolist(),
                  grip_px={k: image(p)[0].round(1).tolist() for k, p in hand.items()},
                  grip_xyz={k: p.round(1).tolist() for k, p in hand.items()},
                  cases=[scene(c, data["height_bounds_mm"], target, hand) for c in data["cases"]])
    require([s["seed"] for s in result["cases"]] == [0, 1, 2], "Seed mismatch")
    return result


def check_sources(logs):
    data = read(HERE / "layout_cases.json")
    head = []
    for c in data["cases"]:
        path = logs / c["frame"]
        require(hashlib.sha256(path.read_bytes()).hexdigest() == c["sha256"], c["frame"])
        rgb = cv2.imread(str(path))
        require(rgb is not None and rgb.shape == (*SHAPE, 3), "Frame size")
        head.append(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY))
    check = read(logs / "experience/01796786597079008200-3.json")
    require((check["seed"], check["layout"], check["started_step"]) == (0, 0, 0)
            and any(i["step"] == 0 and i["camera"] == "head"
                    and i["file"] == Path(data["cases"][0]["frame"]).name
                    for i in check["images"]), "seed 0 provenance")
    black = logs / "shoe-learning-20261212/seed1"
    ctx = read(black / "initial-context.json")["observation"]
    require((ctx["step"], ctx["layout"]) == (0, 0)
            and "/arx_x5/1_ckpt_name=" in (black / "desktop.log").read_text(
                encoding="utf8", errors="replace"), "seed 1 provenance")
    for step in (0, 244):
        obs = read(logs / f"four-items-20261213/raw/{step:04d}.json")
        require((obs["seed"], obs["layout"], obs["step"]) == (2, 0, step), "seed 2 provenance")
    require(np.allclose(np.array(read(logs / "four-items-20261213/box.json")["rim"]) * 1000,
                        data["target_rim_xy_mm"], atol=.0001, rtol=0), "Reference footprint")
    out = []
    for i, gray in enumerate(head):
        metrics = []
        for x, y, X, Y in [(40, 271, 108, 306), (528, 274, 591, 308), (275, 409, 365, 465)]:
            scores = cv2.matchTemplate(gray[y-9:Y+9, x-9:X+9], head[2][y:Y, x:X],
                                       cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            metrics.append(dict(dx=u-9, dy=v-9, ncc=round(score, 4)))
        out.append(dict(seed=i, patches=metrics))
    return out


def lineage(logs):
    """Audit equality of sent target commands. Do not import live study scripts."""
    stages = ["box-handoff", "two-items", "three-items", "four-items"]
    dirs = [logs / (s + "-20261213") for s in stages]
    moves = read(HERE / "executedPlan.json")["moves"]
    keys = ("joints", "grippers")

    def command(m):
        return {k: m[k] for k in keys}

    def same(m, n, arm):
        return all(m[k][arm] == n[k][arm] for k in keys)

    def prefix(a, b, arm):
        return sum(1 for _ in itertools.takewhile(lambda pair: same(*pair, arm), zip(a, b)))

    traces = []
    for folder in dirs:
        n = read(folder / "end.json")["step"]
        attempts = rows(folder / "actions.jsonl")
        require([x["step"] for x in attempts[:n]] == list(range(n)), str(folder))
        traces.append([command(x["command"]) for x in attempts[:n]])
    _, two, three, four = traces
    require(four == [command(m) for m in moves], "Full action log mismatch")
    counts = []
    for a, b, i in zip(traces, traces[1:], range(3)):
        equal = {arm: prefix(a, b, arm) for arm in ("left", "right")}
        counts.append(dict(earlier=stages[i], later=stages[i+1], **equal,
                           both=min(equal.values())))
    require([c["both"] for c in counts] == [244, 420, 779], "Prefix mismatch")
    require(all(same(m, three[min(k, 1008)], "left") for k, m in enumerate(four)),
            "Left arm differs from the 50-point plan")
    require(all(same(four[i], two[i + 96], "right") for i in range(420, 677)),
            "Car rescheduling differs")

    # Indices from box-handoff-20261213/schedule.py:seq(24). A repeated index
    # holds a pose. Count matching actuator targets, not independent decisions.
    indices = {
        "left": np.r_[0:80, 102:120, np.full(32, 119), 120:152, np.full(82, 151)],
        "right": np.r_[0:50, np.full(24, 49), 50:106, 120:234],
    }
    with gzip.open(logs / "box-wall-20261213/actuator_commands.jsonl.gz") as f:
        ref = [json.loads(line) for line in itertools.islice(f, 9, 2340, 10)]
    match = {}
    for arm, seq in indices.items():
        matches = []
        for i, idx in enumerate(seq):
            r = ref[idx]
            same_q = four[i]["joints"][arm] == r["applied_targets"][arm]["arm_position_target_rad"]
            same_g = four[i]["grippers"][arm] == r["measured_before_physics"][arm]["gripper_command_normalized"]
            matches.append(same_q and same_g)
        match[arm] = dict(equal=sum(matches), steps=len(seq), distinct_source_indices=len(set(seq)))
    checks = {}
    for f, expected in [(dirs[-1], 16), (logs / "four-items-replay-20261213", 29)]:
        records = [read(p) for p in sorted((f / "results").glob("check*.json"))]
        checks[f.name] = [r["step"] for r in records]
        require(len(records) == len(set(checks[f.name])) == expected, f.name + " checkpoints")
        require(all(r["max_width_delta_mm"] <= 2 and r["max_link_delta_mm"] <= 2
                    and len(r["mae"]) == 3 and max(r["mae"].values()) <= 8 for r in records),
                f.name + " drift")
    return dict(shared_prefix=counts, arm_reference_first_244=match, checks=checks,
                same_left_through=1009, right_shifted_actions=257, earlier_by=96)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, help="Local original console-logs directory")
    parser.add_argument("--out", type=Path, help="Optional output JSON")
    args = parser.parse_args()
    result = geometry()
    if args.logs:
        result["source_checks"] = check_sources(args.logs)
        result["action_checks"] = lineage(args.logs)
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf8")
    else:
        print(text)


if __name__ == "__main__":
    main()
