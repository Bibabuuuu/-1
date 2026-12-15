"""Counterfactual timing screen for the recorded opening. No trajectory export or simulation."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from check_native_box_trial import check, read, rows, sha
from native_opening import ASSETS, HERE, box, check_stationary, stationary_items
import robodojo_box_geometry as geometry


def inspect(folder, audit):
    check(audit["end"]["completed"] and audit["run"] == folder.name, "need a completed trial")
    for name, digest in audit["hashes"].items():
        check(sha(folder / name) == digest, "trial changed")
    states = rows(folder / "states.jsonl")
    hold = read(folder / "hold_plan_1.json")
    pick = read(folder / "choice.json")["arguments"]
    move = read(folder / "box_preview.json")
    check(
        hold["arm"] == "left" and hold["item"] == "hammer" and move["arm"] == "right",
        "this screen assumes the recorded left/right assignment",
    )
    at = len(hold["phases"])
    count = move["phases"].count("approach")
    check(count < at and move["phases"][:count] == ["approach"] * count, "phase alignment")
    contact = hold["phases"].index("close")
    closed = hold["phases"].index("test_lift")
    model = box.load_model(ASSETS)
    shape = (480, 640)
    hammer = next(
        o
        for o in geometry.obstacles(pick["obstacles_px"], shape, pad_px=box.OUTLINE_PAD_PX)
        if o.name == hold["item"]
    )
    up = box.rotation(hold["poses"][contact]).inv().apply([0.0, 0.0, hammer.top - hammer.bottom])
    payload = np.vstack((hold["payload"], hold["payload"] + up))
    source = box.Box.from_pixels(audit["pick_preview"]["box"]["box_rim_px"], shape)
    items = {k: v for k, v in pick["obstacles_px"].items() if k != hold["item"]}

    def image(i):
        path = folder / f"frames/{i:04d}-head.png"
        check(sha(path) == states[i]["head_sha256"], "image hash")
        return cv2.imread(str(path))[:, :, ::-1]

    initial = image(0)

    # The serial frame at at+k has the two arm positions that would meet
    # at the earlier handoff, assuming ideal tracking and unmoved objects.
    def occluded(k):
        scores = stationary_items(initial, image(at + k), items)
        failed = []
        for name, halves in scores.items():
            try:
                check_stationary({name: halves})
            except ValueError:
                failed.append(name)
        return failed

    def readback(i, arm):
        v = box.Arm.read(states[i], arm)
        return np.r_[v.joints, v.width]

    def paired(k):
        first = at - k
        series = np.array([np.r_[readback(first + j, "left"), readback(at + j, "right")] for j in range(k + 1)])
        counts = np.maximum(2, np.ceil(np.abs(np.diff(series, axis=0)).max(axis=1) / 0.018).astype(int))
        v = np.vstack([series[0], box.interpolate(series, counts)])
        ticks = np.r_[first, first + box.interpolate(np.arange(k + 1), counts)]
        poses, left = model.frames("left", v[:, :6], v[:, 6])
        _, right = model.frames("right", v[:, 7:13], v[:, 13])
        arm_gap = min((cdist(a, b) - model.radii[:, None] - model.radii).min() for a, b in zip(left, right))
        vertices = payload @ Rotation.from_quat(poses[:, 3:], scalar_first=True).as_matrix().transpose(0, 2, 1)
        vertices += poses[:, None, :3]
        grip_gap = np.inf
        for step, xyz, centers in zip(ticks, vertices, right, strict=True):
            body = (
                hammer
                if step <= closed
                else geometry.Obstacle("held_hammer", geometry.hull(xyz[:, :2]), xyz[:, 2].min(), xyz[:, 2].max())
            )
            grip_gap = min(grip_gap, (body.distance(centers) - model.radii).min())
        try:
            visible = geometry.visible_rim_samples(source, [left[-1], right[-1]], model.radii)
        except ValueError:
            visible = None
        return dict(
            advance=k,
            start=first,
            samples=len(v),
            arm_gap_mm=round(float(arm_gap * 1000), 2),
            hammer_gap_mm=round(float(grip_gap * 1000), 2),
            rim_support=visible,
            fails_table_check=occluded(k),
            passes_distances=bool(min(arm_gap, grip_gap) >= 0.008),
        )

    # The old 244-step boundary is a budget reference only. It has a different
    # grasp, final wrist poses, and box pose. No commands from it are consumed.
    reference = read(HERE / "runs.json")[0]["end"]["step"] - 244
    remaining = 1300 - audit["checked_actions"]
    deficit = reference - remaining
    check(0 < deficit < count, "not the reference experiment")
    cases = [paired(k) for k in range(deficit, count + 1)]
    return dict(
        reference_tail_steps=reference,
        remaining_steps=remaining,
        shortfall_if_same_tail=deficit,
        preplan_completed_after_step=audit["overlap_actions"],
        approach_steps=count,
        passed_distances_and_rim=[x["advance"] for x in cases if x["passes_distances"] and x["rim_support"]],
        passed_all_screens=[
            x["advance"]
            for x in cases
            if x["passes_distances"] and x["rim_support"] and not x["fails_table_check"]
        ],
        cases=cases,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    (trial,) = [r for r in read(args.audit) if r["run"] == args.folder.name]
    result = inspect(args.folder, trial)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print({k: v for k, v in result.items() if k != "cases"})
