"""Offline checks of prior X5 wrist footage and dual-scale box-rim measurements."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from check_native_actions import records
from check_native_opening import sha
from pack_geometry import SHAPE
from pack_grip import EdgeReference
from native_opening import HERE, BASE, box, pick, require
from experience_seed import pinned


def wrist_check():
    frames = BASE / "console-logs/four-items-20261213"
    require(sha(HERE / "states.jsonl") == pinned("runs")[0]["states_sha256"], "changed states")
    states = records(HERE, "states")
    reports = {}
    for name, arm, start, stop in [
        ("hammer", "left", 82, 379),
        ("car", "right", 381, 624),
        ("electric_toothbrush", "left", 631, 849),
        ("shoe", "right", 823, 1085),
    ]:

        def load(k):
            return cv2.imread(str(frames / arm / f"{k:04d}.jpg"))[:, :, ::-1]

        reference = load(start)
        regional = EdgeReference(reference, states[start][arm + "_gripper_width_m"][0])
        report = dict(arm=arm, start=start, last=stop - 1, frames=stop - start)
        for method, measure in (
            ("point_track", lambda image: pick.wrist_lock(reference, image)),
            ("regions", regional.measure),
        ):
            good = []
            errors = []
            for k in range(start, stop):
                try:
                    good.append(measure(load(k)))
                except ValueError as exc:
                    errors.append(str(exc).split(" ")[0])
            report[method] = dict(
                passed=len(good),
                p90_px_max=max((e["p90_px"] for e in good), default=None),
                failed=len(errors),
                reasons=dict(Counter(errors)),
            )
        if name in ("car", "electric_toothbrush"):
            cases = []
            for axis in (0, 1):
                for dx in (0, 3, 6, 12, 18, 25):
                    try:
                        regional.measure(np.roll(reference, dx, axis))
                        passed = True
                    except ValueError:
                        passed = False
                    require(passed == (dx < 6), f"shift classification changed for {name} {axis} {dx}")
                    cases.append(dict(axis=axis, px=dx, passed=passed))
            report["synthetic"] = cases
        reports[name] = report
    return reports


def rim_checks(folder):
    preview = next(
        x
        for x in reversed(records(folder, "calls"))
        if x["tool"] == "preview_actions"
        and x["result"]["ok"]
        and x["arguments"]["actions"][0]["op"] == "box_lift"
    )
    detail = preview["result"]["detail"]
    plan = SimpleNamespace(
        source=box.Box.from_pixels(detail["source"]["box_rim_px"], SHAPE),
        target=box.Box.from_pixels(detail["target"]["box_rim_px"], SHAPE),
        tolerance=min(
            0.006,
            min(detail["box_gaps_mm"].values()) / 1000 - 0.002,
            detail["arm_gaps_mm"]["stationary"] / 1000 - 0.002,
        ),
    )
    states = records(folder, "states")
    k = preview["start"]
    report = []
    for phase, steps in detail["steps"].items():
        k += steps
        if k >= len(states):
            break
        if phase == "withdraw":
            continue
        path = folder / "frames" / f"{k:04d}-head.png"
        require(sha(path) == states[k]["head_sha256"], "head changed")
        rgb = cv2.imread(str(path))[:, :, ::-1]
        row = dict(step=k, phase=phase, head_sha256=sha(path), tolerance_mm=1000 * plan.tolerance)
        for key, enlarge, split in (
            ("original", False, False),
            ("with_vote", True, False),
            ("split_lip", True, True),
        ):
            plan.enlarged_vote = enlarge
            plan.split_lip = split
            try:
                fit = box.verify_image(plan, rgb, phase)
                value = dict(
                    ok=True,
                    edges=fit["edge_count"],
                    mean_px=fit["mean_error_px"],
                    max_corner_mm=fit.get("max_corner_mm"),
                    second_mm=fit.get("cross_check_max_corner_mm"),
                )
            except ValueError as exc:
                value = dict(ok=False, reason=str(exc))
            row[key] = value
        report.append(row)
    return report


def source_checks(folder):
    """Compare first-frame measurements only, independent of any planned grip or score."""
    logs = BASE / "console-logs"
    archive = [logs / "action-skills-20261215" / f for f in ("ready01", "open01")]
    archive.extend(folder / f for f in ("live02", "live03", "live04", "live05"))
    samples = []

    def check(frame, seed, label):
        params = pinned("layout_cases")["cases"][seed]
        expected = box.Box.from_pixels(params["rim"], SHAPE)
        im = cv2.imread(str(frame))[:, :, ::-1]
        row = dict(source=label, seed=seed, sha256=sha(frame))
        for interior in (False, True):
            _, fit = box.calibrate_source(im, expected, inner_face=interior)
            row["inner" if interior else "prior"] = fit
        return row

    for f in archive:
        frame = f / "frames/0000-head.png"
        require(sha(frame) == records(f, "states")[0]["head_sha256"], "changed initial frame")
        samples.append(check(frame, 2, f.name))
    variants = []
    for seed, params in enumerate(pinned("layout_cases")["cases"]):
        frame = logs / params["frame"]
        require(sha(frame) == params["sha256"], "changed visual reference")
        variants.append(check(frame, seed, "layout_cases"))
    spans = {}
    for key in ("prior", "inner"):
        values = [s[key]["aperture_mm"][1] for s in samples]
        spans[key] = [min(values), max(values)]
    require(spans["inner"][1] - spans["inner"][0] < 0.5, "inconsistent front edge on a fixed source")
    return dict(near_wall_mm=spans, initial=samples, alignments=variants)


def car_checks(folder):
    """Re-examine earlier wrist trials under one fixed rule. Do not edit their original conclusions."""
    from pack_grip import CarReference

    cases = [("demo", 381, 623), ("live04", 482, 527), ("live06", 483, 828)]
    reports = {}
    for tag, start, end in cases:
        src = folder / tag
        if tag == "demo":
            state = records(HERE, "states")[start]

            def load(k):
                return cv2.imread(str(BASE / "console-logs" / "four-items-20261213" / "right" / f"{k:04d}.jpg"))[
                    :, :, ::-1
                ]
        else:
            state = records(src, "states")[start]["state"]
            manifest = {
                e["step"]: e["sha256"]
                for e in records(src, "evidence")
                if e["kind"] == "wrist_frame" and e["side"] == "right"
            }

            def load(k):
                path = src / "frames" / f"{k:04d}-right.png"
                require(sha(path) == manifest[k], "wrong car frame")
                return cv2.imread(str(path))[:, :, ::-1]

        origin = load(start)
        ref = CarReference(origin, state["right_gripper_width_m"][0])
        passed = []
        failed = []
        sides = Counter()
        for k in range(start, end + 1):
            try:
                result = ref.measure(load(k))
                passed.append(result)
                sides.update([len(result["contours"])])
            except ValueError as exc:
                failed.append([k, str(exc)])
        shifts = []
        for axis in (0, 1):
            for dx in (-12, -6, 0, 3, 6, 12, 18, 25):
                try:
                    ref.measure(np.roll(origin, dx, axis))
                    accepted = True
                except ValueError:
                    accepted = False
                require(accepted == (abs(dx) < 6), "unexpected synthetic car shift classification")
                shifts.append(dict(axis=axis, px=dx, passed=accepted))
        if tag == "live04":
            require([x[0] for x in failed] == list(range(499, 528)), "changed side displacement detection")
        else:
            require(not failed, "unexpected contour loss")
        reports[tag] = dict(
            first=start,
            through=end,
            frames=end - start + 1,
            accepted=len(passed),
            contours_supported=dict(sides),
            first_rejection=failed[0] if failed else None,
            last_rejection=failed[-1] if failed else None,
            synthetic=shifts,
            last_valid=passed[-1],
        )
    return reports


def run(folder):
    logs = BASE / "console-logs"
    refs = [logs / "action-skills-20261215" / "ready01", *(folder / f"live{i:02d}" for i in range(2, 10))]
    rims = {p.name: rim_checks(p) for p in refs}
    require(
        len(rims["ready01"]) == 7 and all(r[k]["ok"] for r in rims["ready01"] for k in ("with_vote", "original")),
        "a successful phase changed",
    )
    bad = rims["live02"][-1]
    require(not bad["original"]["ok"] and not bad["with_vote"]["ok"], "out-of-bound pose accepted")
    recovered = (rims["live08"][-1], rims["live09"][2])
    require(
        all(row["phase"] == "lift" and not row["with_vote"]["ok"] and row["split_lip"]["ok"] for row in recovered),
        "partial rim regression",
    )
    require(
        all(row["with_vote"] == row["split_lip"] for name in rims for row in rims[name] if row not in recovered),
        "unrelated edge measurement changed",
    )
    require(not rims["live05"][-1]["split_lip"]["ok"], "cross-check veto missing")
    mismatch = rims["live03"][-1]
    require(not mismatch["original"]["ok"] and mismatch["with_vote"]["ok"], "cross-scale occlusion regression")
    return dict(
        rims=rims,
        calibration=source_checks(folder),
        wrist=wrist_check(),
        reflective_car=car_checks(folder),
        limits=[
            "Stored demonstration JPEGs have no annotated true slippage. Counts are agreement with a stop rule.",
            "Synthetic pixel translations do not establish real slip, tracking recall, or millimetres.",
            "The second fit and original clearance threshold remain in force. No action was issued.",
            "A revised fit on a previous frame does not change its historical score or decision.",
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    checked = run(args.base)
    args.out.write_text(json.dumps(checked, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    print("checked", sum(map(len, checked["rims"].values())), "rim images")
    for subject, data in checked["wrist"].items():
        print(subject, data["frames"], data["point_track"]["passed"], data["regions"]["passed"])
