"""Passive X5 shoe-grip diagnostics. Inputs are measured wrist data and wrist RGB only."""
from __future__ import annotations

import base64
import json
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from functools import wraps
from uuid import uuid4

import cv2
import numpy as np

from robodojo_release import evaluate_probe


# Frozen before the two confirmation grasps, seed 2. See the comparison in plan 03.
# Values are a cosine distance x 100, and a percentage of unmatched Canny pixels.
LIMITS = {1: (36.09396597, 35.03625685), 5: (31.96926986, 35.16439808),
          10: (30.11973546, 41.23982667)}
HISTORY_STEPS = 600  # Retain a full slow carry through release, bounded per gripper.
REGIONS = ((38, 171), (171, 290), (290, 440))
X0, X1 = 225, 415
KERNEL = np.ones((5, 5), np.uint8)
LABELS = {"anchor": "合爪基准", "quiet": "近期相对平稳", "change": "明显相对变化",
          "watch": "单项提示变化", "drift": "持续同向位移", "unknown": "证据不足"}
log = logging.getLogger(__name__)


def gradient(rgb):
    gray = cv2.cvtColor(rgb[38:440, X0:X1], cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (48, 101), interpolation=cv2.INTER_AREA).astype(np.float32)
    smooth = cv2.GaussianBlur(small, (13, 13), 2.)
    return cv2.merge([cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)])


def contrast(a, b):
    na, nb = cv2.norm(a), cv2.norm(b)
    if min(na, nb) < 1e-5:
        return None
    cosine = (na * na + nb * nb - cv2.norm(a, b) ** 2) / (2 * na * nb)
    return max(0., 100. * (1. - min(1., cosine)))


def unmatched(a, b):
    na, nb = cv2.countNonZero(a), cv2.countNonZero(b)
    if min(na, nb) < 60:
        return None
    ha = cv2.countNonZero(cv2.bitwise_and(a, cv2.dilate(b, KERNEL)))
    hb = cv2.countNonZero(cv2.bitwise_and(b, cv2.dilate(a, KERNEL)))
    return 100. * (1. - .5 * (ha / na + hb / nb))


def finger_line(edge, gray):
    """Fit the outside edge in the lower left corner. Mirror the image for the right finger."""
    row, col = np.nonzero(edge[230:407, 8:148])
    x, y = col + 8, row + 230
    keep = ((gray[y-5, x].astype(int) - gray[y+6, x]) > 18) & (gray[y+6, x] < 112)
    x, y = x[keep].astype(float), y[keep].astype(float)
    if len(x) < 22:
        return None
    best, selected = 0., None
    for slope in np.arange(.40, .711, .015):
        intercept = y + slope * (x - 70.)
        votes = np.bincount(np.clip(np.rint(intercept).astype(int), 0, 479), minlength=480)
        peak = int(np.argmax(np.convolve(votes, np.ones(3), "same")[269:361])) + 269
        near = np.abs(intercept - peak) <= 1.8
        count = near.sum()
        if count < 22:
            continue
        span = float(np.ptp(x[near]))
        if span >= 35 and count + .15 * span > best:
            best, selected = count + .15 * span, near
    if selected is None:
        return None
    for _ in range(2):
        slope, intercept = np.polyfit(x[selected] - 70., y[selected], 1)
        selected = np.abs(y - (intercept + slope * (x - 70.))) < 1.8
        if selected.sum() < 20:
            return None
    if -.74 < slope < -.36 and np.ptp(x[selected]) >= 35:
        return float(slope), float(intercept)
    return None


class Features:
    def __init__(self, step, rgb):
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError("expected the 640x480 X5 wrist camera")
        self.step = step
        self.grad = gradient(rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 100)
        self.edge = edges[38:440, X0:X1].copy()
        self.lines = left, right = finger_line(edges, gray), finger_line(edges[:, ::-1], gray[:, ::-1])
        self.jaw = self.local = None
        if left and right and abs(left[0] - right[0]) <= .085:
            dx = (left[1] - right[1]) / (-left[0] - right[0])
            if abs(dx) < 22:
                self.jaw = dx
                self.local = edges[38:440, X0 + round(dx):X1 + round(dx)].copy()
        self.smooth = cv2.GaussianBlur(edges.astype(np.float32), (7, 7), 1.25)


def edge_motion(first, last):
    """Median motion of matched patches relative to the visually detected jaw centre."""
    if first.jaw is None or last.jaw is None:
        return None
    shifts = []
    dx, dy = 65, 88
    padded = cv2.copyMakeBorder(last.smooth, dy, dy, dx, dx, cv2.BORDER_CONSTANT, value=0)

    def refine(left, centre, right):
        denom = 2 * (left - 2 * centre + right)
        return float(np.clip((left - right) / denom, -.5, .5)) if abs(denom) > 1e-8 else 0.

    for y0, y1 in REGIONS:
        patch = first.smooth[y0:y1, X0:X1]
        if np.count_nonzero(patch > 10) < 75:
            continue
        area = padded[y0:y1 + 2*dy, X0:X1 + 2*dx]
        corr = cv2.matchTemplate(area, patch, cv2.TM_CCORR_NORMED)
        _, quality, _, (x, y) = cv2.minMaxLoc(corr)
        if quality < .5 or not 0 < x < 2*dx or not 0 < y < 2*dy:
            continue
        shifts.append([x - dx + refine(*corr[y, x-1:x+2]) - (last.jaw - first.jaw),
                       y - dy + refine(*corr[y-1:y+2, x])])
    if len(shifts) < 2:
        return None
    return np.median(shifts, axis=0).tolist()


def sustained(vectors):
    # Three disjoint five-step intervals. Direction in pixels is not a gravity estimate.
    if len(vectors) != 3 or any(v is None for v in vectors):
        return False
    unit = np.asarray(vectors)
    lengths = np.linalg.norm(unit, axis=1)
    if min(lengths) < 1. or sum(lengths) < 5.:
        return False
    unit = unit / lengths[:, None]
    return bool((unit @ unit.T).min() >= .8)


def compare(first, last):
    coarse = contrast(first.grad, last.grad)
    fixed = unmatched(first.edge, last.edge)
    jaw = None if first.local is None or last.local is None else unmatched(first.local, last.local)
    high, limit = LIMITS[last.step - first.step]
    votes = int(coarse is not None and coarse >= high) + int(fixed is not None and fixed >= limit)
    status = ("change" if votes == 2 else "watch" if votes else
              "unknown" if coarse is None or fixed is None else "quiet")
    return {"start": first.step, "coarse": coarse, "edge": fixed, "jaw": jaw, "status": status}


class RollingGrip:
    """Private to the analysis worker. No references to the controller or its tracking state."""
    def __init__(self):
        self.recent = {}
        self.vectors = {}
        self.anchor = None
        self.last_alert = None

    def measure(self, step, rgb, closed):
        current = Features(step, rgb)
        if step == closed:
            self.anchor = current
        if step - 1 not in self.recent:
            self.recent.clear()
            self.vectors.clear()
        windows = {str(h): compare(self.recent[step-h], current) for h in LIMITS if step-h in self.recent}
        motion = edge_motion(self.recent[step-5], current) if "5" in windows else None
        self.vectors[step] = motion
        vectors = [self.vectors.get(step-d) for d in (10, 5, 0)]
        # Ten steps is context only. A large old displacement must not latch the alarm.
        cues = [windows[k]["status"] for k in ("1", "5") if k in windows]
        status = ("anchor" if step == closed else "change" if "change" in cues else
                  "drift" if sustained(vectors) else "watch" if "watch" in cues else
                  "quiet" if "quiet" in cues and "unknown" not in cues else "unknown")
        if status in ("change", "drift"):
            self.last_alert = step
        self.recent[step] = current
        self.recent.pop(step-10, None)
        self.vectors.pop(step-10, None)
        baseline = unmatched(self.anchor.edge, current.edge) if self.anchor is not None else None
        return {"windows": windows, "status": status, "reference_edge": baseline, "trend": vectors,
                "last_alert": self.last_alert, "lines": current.lines}, np.packbits(current.edge)

def overlay(previous, current, photo, lines, *, thumbnail=False):
    """The same tolerance as unmatched(). Color only actual Canny edges, never mask outlines."""
    raw = cv2.imdecode(np.frombuffer(photo, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    canvas = cv2.cvtColor(raw // 4, cv2.COLOR_GRAY2BGR)
    region = canvas[38:440, X0:X1]
    a = np.unpackbits(previous, count=402*190).reshape(402, 190)
    b = np.unpackbits(current, count=402*190).reshape(402, 190)
    white = (a & cv2.dilate(b, KERNEL)) | (b & cv2.dilate(a, KERNEL))
    for pixels, color in ((a, (59, 162, 255)), (b, (255, 212, 53)), (white, (255, 255, 255))):
        region[cv2.dilate(pixels, np.ones((2, 2), np.uint8)) > 0] = color
    cv2.rectangle(canvas, (X0-3, 35), (X1+3, 442), (110, 118, 95), 1)
    for side, spec in enumerate(lines):
        if spec:
            points = [(639-x if side else x, round(spec[1] + spec[0]*(x-70))) for x in (8, 147)]
            cv2.line(canvas, *points, (158, 226, 98), 3, cv2.LINE_AA)
    if thumbnail:
        small = cv2.resize(canvas[:, 150:490], (150, 144), interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    return cv2.imencode(".png", canvas, [cv2.IMWRITE_PNG_COMPRESSION, 2])[1].tobytes()


@dataclass
class Sample:
    step: int
    photo: bytes
    width: float | None
    rise: float
    old: dict = field(default_factory=dict)
    control: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    reading: dict | None = None
    bits: np.ndarray | None = None

    def public(self):
        return {"step": self.step, "width": self.width, "rise": self.rise,
                "old": self.old, "control": self.control, "events": self.events.copy(), **self.reading}


class Grip:
    def __init__(self, arm, step, z):
        self.token = f"{arm}-{uuid4().hex}"
        self.arm, self.closed, self.z = arm, step, z
        self.rolling = RollingGrip()
        self.active = True
        self.rows = {}
        self.dropped = 0
        self.release_start = None
        self.release_frames = []
        self.release = None

    def reference(self, row, gap):
        if gap == 4:
            if (self.release and self.release["step"] == row.step
                    and self.release["start"] == row.step - 4):
                start = self.rows.get(row.step - 4)
                return start if start and start.bits is not None else None
            return None
        windows = row.reading["windows"]
        if gap == 0:
            gap = 5 if "5" in windows else 1
        return self.rows.get(row.step-gap) if str(gap) in windows else None


def passive(method):
    @wraps(method)
    def isolated(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except Exception:
            log.exception("Wrist diagnostics failed during %s", method.__name__)

    return isolated


class GripMonitor:
    """Bounded, non-blocking copy of public camera samples. Never sends actions or changes a grip."""
    def __init__(self, release_trace=None):
        self.lock = threading.Condition()
        self.release_trace = release_trace
        self.release_jobs = {}
        self.grips = {}
        self.jobs = deque()
        self.version = time.time_ns()
        self.worker = None

    @passive
    def clear(self):
        with self.lock:
            self.jobs.clear()
            self.release_jobs.clear()
            self.grips.clear()
            self.version += 1

    @passive
    def end(self, arm=None):
        with self.lock:
            for grip in self.grips.values():
                if arm is None or arm == grip.arm:
                    grip.active = False
                    grip.release_frames.clear()
            self.version += 1

    @passive
    def start(self, arm, step, obs, photos):
        with self.lock:
            self.release_jobs.pop(arm, None)
            self.grips[arm] = Grip(arm, step, float(obs["state"][f"{arm}_ee_pose"][2]))
            self.jobs = deque(job for job in self.jobs if job[0].arm != arm)
            self._submit(self.grips[arm], step, obs, photos[1 if arm == "left" else 2])

    @passive
    def observe(self, step, obs, photos):
        with self.lock:
            for arm, grip in self.grips.items():
                if grip.active:
                    self._submit(grip, step, obs, photos[1 if arm == "left" else 2])

    def _submit(self, grip, step, obs, photo):
        if grip.rows and step <= next(reversed(grip.rows)):
            return
        # ArxX5FastLayer publishes fresh, read-only arrays on each real action.
        rgb = obs["rgb"][f"cam_{grip.arm}_wrist"]
        state = obs["state"]
        width = state.get(f"{grip.arm}_gripper_width_m")
        row = Sample(step, bytes(photo), None if width is None else 1000.*float(width[0]),
                     1000.*(float(state[f"{grip.arm}_ee_pose"][2]) - grip.z))
        grip.rows[step] = row
        if grip.release_start is not None and step <= grip.release_start[0] + 4:
            grip.release_frames.append((step, row.width, state[f"{grip.arm}_ee_pose"], rgb))
        if len(grip.rows) > HISTORY_STEPS:
            del grip.rows[next(iter(grip.rows))]
        if len(self.jobs) >= 16:
            stale, sample, _ = self.jobs.popleft()
            stale.dropped += 1
            sample.reading = {"status": "unknown", "windows": {}, "reason": "处理积压，已跳过"}
        self.jobs.append((grip, row, rgb))
        self._wake()

    def _wake(self):
        self.version += 1
        if self.worker is None or not self.worker.is_alive():
            self.worker = threading.Thread(target=self._run, name="wrist-observer", daemon=True)
            self.worker.start()
        self.lock.notify_all()

    def _run(self):
        while True:
            with self.lock:
                if not self.lock.wait_for(lambda: self.release_jobs or self.jobs, timeout=30):
                    self.worker = None
                    return
                release = self.release_jobs.popitem()[1] if self.release_jobs else None
                if release is None:
                    grip, row, rgb = self.jobs.popleft()
            if release is not None:
                self._compare_release(*release)
                del release
                continue
            start = time.perf_counter()
            try:
                data, bits = grip.rolling.measure(row.step, rgb, grip.closed)
            except Exception:
                log.exception("Skipped wrist diagnostics at step %s", row.step)
                data, bits = {"status": "unknown", "windows": {}, "reason": "图像处理失败"}, None
            data["ms"] = round((time.perf_counter() - start) * 1000., 2)
            with self.lock:
                if self.grips.get(grip.arm) is grip:
                    row.reading, row.bits = data, bits
                    self.version += 1
                    self.lock.notify_all()
            del rgb, grip, row

    @passive
    def _compare_release(self, grip, pending, samples, context):
        try:
            result = evaluate_probe(*samples)
        except Exception:
            log.exception("Release diagnostics failed at step %s", pending["step"])
            result = {"verdict": "hold", "reason": "旁路分析失败"}
        with self.lock:
            if self.grips.get(grip.arm) is not grip or grip.release is not pending:
                return
            grip.release = report = {**pending, **result}
            self.version += 1
            self.lock.notify_all()
        if self.release_trace is not None:
            record = {**context, "arm": grip.arm, "token": grip.token, **report}
            with self.release_trace.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    @passive
    def record(self, arm, step, mode, fields):
        """Attach actual tracker/probe evidence to that step only. No extrapolation across actions."""
        with self.lock:
            grip = self.grips.get(arm)
            row = grip.rows.get(step) if grip else None
            if row is None:
                return
            if mode == "release":
                if grip.release_start is None:
                    return
                ref = fields["reference"]
                pending = {"start": grip.release_start[0], "step": step, "verdict": "pending",
                           "legacy": fields["legacy"]}
                frames = grip.release_frames if step == grip.release_start[0] + 4 else []
                samples = (grip.release_start, frames, (ref.image.copy(), ref.points.copy()),
                           fields["pose"].copy(), fields["floor"], fields["height"])
                grip.release = pending
                grip.release_start, grip.release_frames = None, []
                self.release_jobs[arm] = (grip, pending, samples, fields.get("context", {}))
                self._wake()
                return
            if mode == "control":
                row.control = {k: fields[k] for k in ("phase", "rate", "risk", "trend", "reason", "quiet", "narrow")
                               if k in fields}
                self.version += 1
                return
            keys = ("status", "camera", "features", "translation_px", "rotation_deg", "probe_drift_px",
                    "relative_stable", "follows_wrist", "downward_evidence", "rotation_evidence",
                    "stationary_motion_px", "stationary_error_px", "stays_at_support")
            evidence = {}
            for key in keys:
                value = fields.get(key)
                if isinstance(value, np.generic):
                    value = value.item()
                if isinstance(value, (str, bool, int)) or isinstance(value, float) and math.isfinite(value):
                    evidence[key] = value
            row.old = {"mode": mode, **evidence}
            self.version += 1

    @passive
    def event(self, arm, step, code, message, *, verified=False):
        with self.lock:
            grip = self.grips.get(arm)
            row = grip.rows.get(step) if grip else None
            if row is not None and code == "release_settled":
                grip.release_start = (step, row.width)
                grip.release_frames = []
                grip.release = None
            if grip is not None and code == "narrow_release_paused" and grip.release_start is not None:
                grip.release = {"start": grip.release_start[0], "step": step, "verdict": "hold",
                                "reason": "提腕中断，未完成原判据复核", "legacy": None}
                grip.release_start, grip.release_frames = None, []
                self.version += 1
            if row is not None and len(row.events) < 8:
                item = {"code": code, "message": message}
                if code == "held_observation_required" and verified:
                    item["grip_verified"] = True
                row.events.append(item)
                self.version += 1

    @staticmethod
    def old_label(row):
        codes = {x["code"] for x in row.events}
        if "lift_probe_rejected" in codes:
            return "竖直复核未过"
        if "lift_patch_reacquired" in codes:
            return "找回鞋面"
        if "held_observation_required" in codes:
            # A confirmed grip can be waiting for a new route. It does not need another grip check.
            verified = any(event.get("grip_verified") for event in row.events)
            return "已核实夹持" if verified else "闭爪待复核"
        if "lift_verified" in codes or "lift_probe_verified" in codes:
            return "试抬已核实"
        if row.old.get("mode") == "probe":
            return "短移图像稳定" if row.old.get("relative_stable") else "短移待复核"
        return {"unobserved": "跟踪不足", "stable": "未报滑移", "slipping": "报滑移"}.get(
            row.old.get("status"), "本步未复核")

    def brief(self):
        with self.lock:
            for grip in sorted(self.grips.values(), key=lambda g: (g.active, g.closed), reverse=True):
                row = next((r for r in reversed(grip.rows.values()) if r.reading), None)
                if row is None:
                    continue
                status = row.reading["status"]
                return {"token": grip.token, "arm": grip.arm, "step": row.step,
                        "label": LABELS[status], "status": status, "active": grip.active,
                        "old": self.old_label(row), "control": row.control, "image": row.bits is not None,
                        "release": grip.release}
        return None

    def history(self, since=""):
        with self.lock:
            version = str(self.version)
            if version == since:
                return {"version": version}
            arms = []
            for grip in self.grips.values():
                rows = []
                for row in grip.rows.values():
                    if row.reading is None:
                        continue
                    # At the beginning of the retained interval a comparison frame may have expired.
                    windows = {k: v for k, v in row.reading["windows"].items()
                               if v["start"] in grip.rows}
                    rows.append({**row.public(), "windows": windows, "old_label": self.old_label(row)})
                arms.append({"arm": grip.arm, "token": grip.token, "closed": grip.closed,
                             "active": grip.active, "dropped": grip.dropped, "rows": rows, "release": grip.release})
            return {"version": version, "limits": LIMITS, "labels": LABELS, "arms": arms}

    def picture(self, token, step, gap=0, *, thumb=False):
        # Pin images and metadata to the exact grip and action. Never relabel a later frame.
        with self.lock:
            grip = next((g for g in self.grips.values() if g.token == token), None)
            row = grip.rows.get(step) if grip else None
            if row is None or row.reading is None or row.bits is None:
                return None
            ref = grip.reference(row, gap)
            if ref is None and not thumb and gap:
                return None
            ref = ref or row
        image = overlay(ref.bits, row.bits, row.photo, row.reading["lines"], thumbnail=thumb)
        if thumb:
            return image

        def encode(blob):
            return base64.b64encode(blob).decode("ascii")

        return {"step": step, "start": ref.step, "token": token, "before": encode(ref.photo),
                "after": encode(row.photo), "overlay": encode(image)}
