"""Diagnostics for the same link6 samples used by the native evaluator."""
from collections import Counter, deque
from dataclasses import dataclass
import json

import numpy as np

from robodojo_shoe_vision import CAMERA_ROT, HEAD, project, waypoints

PHASES = ("抓取", "试抬", "转运", "下探", "撤腕")
MAX_POINTS = 240  # Native path_preview.preview_path request limit.


def keyframes(start, values):
    if not isinstance(values, list) or not 1 <= len(values) <= 16:
        raise ValueError("需要 1 到 16 个世界坐标关键点")
    q = np.asarray(start[3:], dtype=float)
    poses = []
    for row in values:
        p = np.asarray(row)
        if (p.shape not in ((3,), (7,)) or p.dtype.kind not in "iuf" or not np.isfinite(p).all()
                or np.max(np.abs(p[:3])) > 3):
            raise ValueError("路点须为米制 xyz 或 xyz 加 wxyz，坐标绝对值不超过 3 米")
        if len(p) == 7:
            norm = np.linalg.norm(p[3:])
            if norm < 1e-6 or not np.isfinite(norm):
                raise ValueError("姿态四元数无效")
            q = p[3:] / norm
        poses.append(np.r_[p[:3], q])
    return poses


def interpolate(start, values):
    path = waypoints(start, keyframes(start, values), max_step=.008)
    if len(path) > MAX_POINTS:
        raise ValueError(f"插值后共 {len(path)} 点，超过官方单次上限 {MAX_POINTS}，请拆段")
    return path


@dataclass
class Sample:
    groups: list
    kind: str
    reason: str = ""
    index: int | None = None

    def unpack(self):
        phases = PHASES if len(self.groups) in (2, 5) else ("路点",) * len(self.groups)
        return [(phase, p) for phase, (segment, _, _) in zip(phases, self.groups) for p in segment]


class Attempts:
    """Retain one representative rejection and the selected path, not every search sample."""
    def __init__(self):
        self.failed = self.accepted = None
        self.counts = Counter()
        self.filtered = Counter()
        self.closest_margin = None
        self.truncated = False
        self.offsets = set()
        self.entries = Counter()
        self.radius = self.offset = None

    def propose(self, delta, radius_mm, entry):
        self.radius = radius_mm
        self.offset = (1000. * np.asarray(delta)).round(4).tolist()
        self.offsets.add(tuple(self.offset))
        self.entries[entry] += 1

    def coverage(self, ok):
        if not self.offsets:
            return None
        norms = np.linalg.norm(list(self.offsets), axis=1)
        nonzero = norms[norms > 0.]
        return {"radius_mm": self.radius, "centers": len(self.offsets),
                "nearest_nonzero_mm": round(float(nonzero.min()), 3) if len(nonzero) else None,
                "entries": dict(self.entries), "selected_offset_mm": self.offset if ok else None,
                **({"filtered": dict(self.filtered)} if self.filtered else {})}

    def out_of_reach(self, groups, index, reason, margin):
        # Use the closest of the unreachable targets if no complete route got farther.
        self.counts["constraints"] += 1
        if self.failed and len(self.failed.groups) == 5 and self.failed.kind != "constraints":
            return
        if self.closest_margin is None or margin > self.closest_margin:
            self.closest_margin = margin
            self.failed = Sample(groups, "constraints", reason, index)

    def reject(self, sample):
        self.counts[sample.kind] += 1
        # A later failed grasp must not hide evidence from a complete proposal.
        def priority(entry):
            return (len(entry.groups) == 5, entry.kind == "ik", entry.kind == "sweep")

        if self.failed is None or priority(sample) >= priority(self.failed):
            self.failed = sample

    def accept(self, groups):
        self.accepted = Sample(groups, "ok")


def describe(path):
    points = path["points"]
    i = path["failed_index"]
    j = path["last_valid_index"]
    return {
        **{k: path[k] for k in ("ok", "step", "arm", "kind", "reason", "failed_index",
                               "last_valid_index", "attempts", "rejections", "search_truncated", "tool")},
        "path_id": path["id"], "point_count": len(points), "search": path.get("search"),
        "phase": points[i]["phase"] if i is not None else None,
        "failed_pose": points[i]["pose"] if i is not None else None,
        "last_valid_pose": points[j]["pose"] if j is not None else None,
        "phase_targets": {p["phase"]: p["pose"] for p in points},
        "actions_executed": 0,
    }


class PathHistory:
    """Called under Console.changed. Frames stay tied to the preview even after motion."""
    def __init__(self):
        self.serial = 0
        self.entries = deque(maxlen=24)

    def clear(self):
        self.entries.clear()

    @property
    def version(self):
        return self.serial if self.entries else 0

    def add(self, sample, attempts, tool, arm, step, shape, frame, trace):
        pairs = sample.unpack()
        points = []
        if pairs:
            xyz = np.asarray([p[:3] for _, p in pairs])
            visible = ((xyz - HEAD) @ CAMERA_ROT)[:, 2] < -1e-5
            with np.errstate(invalid="ignore", divide="ignore"):
                projected = project(xyz, shape)
            for (phase, pose), uv, front in zip(pairs, projected, visible):
                points.append({"phase": phase, "pose": np.asarray(pose).round(7).tolist(),
                               "uv": uv.round(2).tolist() if front and np.isfinite(uv).all() else None})
        self.serial += 1
        ok = sample.kind == "ok"
        i = sample.index
        if type(i) is not int or not 0 <= i < len(points):
            i = None
        # Geometry is checked before IK. A sweep rejection proves no preceding IK solutions.
        last = len(points) - 1 if ok and points else None
        if sample.kind == "ik" and i is not None and i > 0:
            last = i - 1
        entry = {"id": self.serial, "step": step, "arm": arm, "tool": tool, "ok": ok,
                 "width": shape[1], "height": shape[0], "points": points, "kind": sample.kind,
                 "reason": sample.reason, "failed_index": i, "last_valid_index": last,
                 "attempts": sum(attempts.counts.values()) + int(ok), "rejections": dict(attempts.counts),
                 "search_truncated": attempts.truncated, "search": attempts.coverage(ok)}
        self.entries.append((entry, frame))
        if trace is not None:
            folder = trace.with_suffix(".paths")
            folder.mkdir(exist_ok=True)
            (folder / f"{self.serial}.jpg").write_bytes(frame)
            (folder / f"{self.serial}.json").write_text(json.dumps(entry, ensure_ascii=False, allow_nan=False),
                                                       encoding="utf-8")
        return describe(entry)
