"""Reproduce offline box sweeps in the pinned X5 checkout. Never send actions.

Input fixtures use the human-labelled silhouettes from the layout audit. For
the stationary hand test only, reconstruct the hammer envelope from the
recorded pick at observation 70 and the two real arm states at 104.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from offline_x5_ik import solve
from robodojo_box import LIFT, OUTLINE_PAD_PX, verify_image
from robodojo_box_geometry import BoxSweep, hull, obstacles
from robodojo_box_vision import Box, calibrate_source, measure_rim
from robodojo_box_x5 import load_model
from robodojo_console import Console
from robodojo_shoe_vision import TABLE_Z, project, rotation, unproject


def read(path):
    return json.loads(path.read_bytes())


def center_px(x, y):
    return project(np.array([[x/1000, y/1000, TABLE_Z]]), (480, 640))[0].tolist()


class SnapshotConsole(Console):
    def available(self):
        return True

    def preview(self, revision, arm, path):
        self.check(revision)
        return solve(arm, path, self.fast.observe()["state"][arm + "_arm_joint_state"])

    def send_action(self, *args, **kwargs):
        raise AssertionError("Read-only archive")


def snapshot(logs, root, seed, holding=False):
    case = read(HERE / "layout_cases.json")["cases"][seed]
    head = logs / case["frame"]
    if hashlib.sha256(head.read_bytes()).hexdigest() != case["sha256"]:
        raise ValueError("Unexpected initial frame")
    raw = (HERE / "states.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != read(HERE / "runs.json")[0]["states_sha256"]:
        raise ValueError("Unexpected states")
    rows = raw.splitlines()
    if holding and seed != 2:
        raise ValueError("Only seed 2 has the recorded held-hammer snapshot")
    step = 104 if holding else 0
    # The seed 2 home joints are a kinematic reference for seeds 0 and 1.
    state = json.loads(rows[step])
    if holding:
        head = logs / "four-items-20261213/frames/0104.jpg"
        if hashlib.sha256(head.read_bytes()).hexdigest() != "645f9702258f8c6369ed03f4304b0f95da467e6539b3e919c832913a97e0070c":
            raise ValueError("Unexpected held-hammer image")
    image = cv2.imread(str(head))
    obs = {"state": state, "rgb": {"cam_head": image[:, :, ::-1]}, "instruction": "pack_objects_into_box_random",
           "detailed_instruction": read(HERE / "openings-20261214/request.json")["context"]["official_description_and_scoring"]}
    console = SnapshotConsole(SimpleNamespace(observe=lambda: obs), None, None, seed)
    console.robodojo_root = root
    console.active = True
    console.resetting = False
    console.step = step
    console.frames = (head.read_bytes(),)
    labels = {k: case["brush" if k == "electric_toothbrush" else k]
              for k in ("hammer", "shoe", "car", "electric_toothbrush")}
    if holding:
        pose = np.array(json.loads(rows[70])["left_ee_pose"])
        handle = labels.pop("hammer")
        foot = hull(np.vstack([unproject(handle, h, image.shape)[:, :2]
                               for h in (TABLE_Z, TABLE_Z + .029)]))
        payload = rotation(pose).inv().apply(np.c_[foot, np.full(len(foot), TABLE_Z)] - pose[:3])
        # The single command *before* the snapshot is state for the stationary hand.
        # No future action, transfer path or target is supplied to the planner or solver.
        raw = (HERE / "executedPlan.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != read(HERE / "runs.json")[0]["actions_sha256"]:
            raise ValueError("Unexpected gripper history")
        hold = json.loads(raw)["moves"][step-1]["grippers"]["left"]
        console.held_objects["left"] = SimpleNamespace(
            item="hammer", stage="lifted", grip_command=hold, cancel=Event(), prepared=[pose], payload=payload,
            object_height=.044, measured=lambda data: data["state"]["left_ee_pose"],
            orientation_evidence=lambda *args, **kwargs: None)
    params = dict(arm="left" if seed == 0 else "right", box_rim_px=case["rim"],
                  wall_grasp_px=[[278, 213], [481, 223], [326, 220]][seed],
                  target_center_px=center_px(0, -105), obstacles_px=labels, empty_box=True)
    return console, params


def assess_sensitivity(image, request):
    """Independent dense box-only sweep. Negative separation is overlap of envelopes."""
    shape = image.shape
    source, _ = calibrate_source(image, Box.from_pixels(request["box_rim_px"], shape))
    target = source.at(request["target_center_px"], request.get("target_yaw_deg", 0), shape)
    via = request.get("via_center_px")
    if via is not None:
        via = unproject([via], TABLE_Z, shape)[0, :2]
    t = np.r_[0., np.linspace(0., 1., 401), 1.]
    path = BoxSweep(source, target, t, np.r_[0., np.full(len(t)-2, LIFT), 0.], via)
    results = {}
    for pad, height in [(0, 1.), (OUTLINE_PAD_PX, 1.), (OUTLINE_PAD_PX, 1.25)]:
        labels = request["obstacles_px"]
        bodies = obstacles(labels, shape, pad_px=pad, height_scale=height)
        results[f"pad{pad}_height{height:g}"] = {
            obj.name: round(1000 * float(np.minimum(path.gaps(obj, False), path.gaps(obj, True)).min()), 2)
            for obj in bodies}
    return results


def replay(logs, root, name, expected):
    record = read(HERE / "box-previews-20261214" / (name + ".json"))
    seed = record["seed"]
    console, manual = snapshot(logs, root, seed, seed == 2)
    start = console.step
    if (record["steps_executed"] != 0 or len(record["calls"]) != len(expected)
            or not 1 <= len(record["responses"]) <= 4
            or start != record["context"]["observation"]["step"]):
        raise ValueError(f"Unexpected trace for {name}")
    audit = []
    initial = record["calls"][0]["arguments"]
    for call, should_pass in zip(record["calls"], expected, strict=True):
        req, old = call["arguments"], call["result"]
        if (call["tool"] != "preview_box_move" or req["obstacles_px"] != initial["obstacles_px"]
                or req["box_rim_px"] != initial["box_rim_px"]):
            raise ValueError("Inputs changed or non-preview call in archive")
        xy = unproject([req["target_center_px"]], TABLE_Z, (480, 640))[0, :2] * 1000
        if np.max(abs(xy - [0, -105])) > 30.001 or req.get("target_yaw_deg", 0) != 0:
            raise ValueError("Target outside common area")
        row = dict(original_ok=old["ok"], target_mm=xy.round(2).tolist(),
                   original_steps=old.get("total_steps"), original_reason=old.get("reason"))
        for key, values in (("model", req), ("manual_contours", dict(req, obstacles_px=manual["obstacles_px"])),
                            ("manual_all", dict(req, obstacles_px=manual["obstacles_px"],
                                                box_rim_px=manual["box_rim_px"]))):
            result = console.tools(0).invoke("preview_box_move", values).state
            if (console.step != start or result["ok"] != should_pass
                    or should_pass != (console.box_plan is not None) or ("plan_id" in result) != should_pass):
                raise ValueError((name, key, result.get("reason"), start, console.step))
            if key == "model":
                # The native trial calibrated the rim span and wall mid-plane.
                # Keep the old metrics beside the new ones. Rejections must
                # still identify the same obstruction, even if the index moved.
                if not old["ok"]:
                    keys = [k for k in ("关节跳变", "shoe", "hammer", "car", "electric_toothbrush")
                            if k in old["reason"]]
                    if not keys or not all(k in result.get("reason", "") for k in keys):
                        raise ValueError((name, result.get("reason"), old.get("reason")))
                if result["ok"]:
                    row["step_delta"] = result["total_steps"] - old["total_steps"]
                    if (sum(result["steps"].values()) != len(console.box_plan.commands)
                            or result["total_steps"] != sum(result["steps"].values())
                            or min(result["box_gaps_mm"].values()) < 6):
                        raise ValueError("Invalid recalibrated schedule or clearance")
                    row["source_aperture_mm"] = result["source"]["aperture_mm"]
                if name.startswith("region-") and result["ok"] != old["ok"]:
                    raise ValueError("Common-area decision mismatch")
                if result["ok"] and seed == 2:
                    fixed = console.box_plan.fixed
                    if fixed.command != console.held_objects["left"].grip_command:
                        raise ValueError("Stationary arm lost grip target")
            row[key] = {k: result[k] for k in ("ok", "reason", "total_steps", "arm_gaps_mm", "box_gaps_mm",
                                              "nominal_box_gaps_mm", "predicted_visible_of_32") if k in result}
        audit.append(row)
    final = dict(calls=audit, steps_executed=console.step-start,
                 requests=record["stats"]["requests"], api_s=round(sum(r["elapsed_s"] for r in record["responses"]), 2))
    if seed == 0:
        final["sensitivity_mm"] = assess_sensitivity(console.fast.observe()["rgb"]["cam_head"], req)
    return final


def cross_check(logs, root):
    """Unmatched old images are a negative control, never execution evidence."""
    c, _ = snapshot(logs, root, 2, True)
    trace = read(HERE / "box-previews-20261214/planner-2.json")
    result = c.tools(0).invoke("preview_box_move", trace["calls"][-1]["arguments"]).state
    if not result["ok"]:
        raise ValueError(result["reason"])
    checks = {}
    for step, phase, expected in [(130, "approach", True), (162, "lift", False), (179, "carry", False),
                                  (193, "lower", False), (244, "spread", True)]:
        path = logs / f"four-items-20261213/frames/{step:04d}.jpg"
        frame = cv2.imread(str(path))
        try:
            checks[step] = dict(ok=True, measurement=verify_image(c.box_plan, frame[:, :, ::-1], phase))
        except ValueError as error:
            checks[step] = dict(ok=False, reason=str(error))
        checks[step].update(phase=phase, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if checks[step]["ok"] != expected:
            raise ValueError((step, checks[step]))
    return checks


def check(logs, root):
    scenarios = [
        ("straight", 0, False, None, "shoe"),
        ("detour", 0, False, (-22, -47), "外扩"),
        ("occupied", 1, False, None, "落箱区"),
        ("before_clear", 2, False, None, "hammer"),
        ("holding", 2, True, None, None),
    ]
    out = {}
    for key, seed, held, via, reason in scenarios:
        console, request = snapshot(logs, root, seed, held)
        if via:
            request["via_center_px"] = center_px(*via)
        step = console.step
        result = console.tools(0).invoke("preview_box_move", request).state
        if console.step != step or (reason is None and not result["ok"]) or (
                reason and (result["ok"] or reason not in result["reason"])):
            raise ValueError((key, result))
        out[key] = {k: result[k] for k in ("ok", "reason", "steps", "total_steps", "arm_gaps_mm", "box_gaps_mm")
                    if k in result}

    src = Box.from_pixels(request["box_rim_px"], (480, 640))
    for index, lift, center, yaw in [(162, .054, src.center, src.yaw),
                                     (244, 0., np.array([0., -.105]), 0.)]:
        frame = cv2.imread(str(logs / f"four-items-20261213/frames/{index:04d}.jpg"))
        _, measurement = measure_rim(frame[:, :, ::-1], Box(center, yaw, src.size), lift)
        out[f"archived_{index}"] = measurement
    rows = [json.loads(x) for x in (HERE / "states.jsonl").read_bytes().splitlines()]
    for arm in ("left", "right"):
        poses, _ = load_model(root).frames(arm, [s[arm+"_arm_joint_state"] for s in rows],
                                          [s[arm+"_gripper_width_m"][0] for s in rows])
        recorded = np.array([s[arm+"_ee_pose"] for s in rows])
        diff = np.linalg.norm(poses[:, :3] - recorded[:, :3], axis=1)
        if diff.max() > .001:
            raise ValueError("X5 FK and archived state mismatch")
        out[arm + "_max_fk_error_mm"] = round(1000 * float(diff.max()), 4)
    expectations = {"planner-0": [False, False, False], "planner-2": [False, True],
                    "region-0": [False, True], "region-1": [False], "region-2": [False, True]}
    out["replay"] = {key: replay(logs, root, key, expected) for key, expected in expectations.items()}
    out["different_trajectory"] = cross_check(logs, root)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    base = HERE.parents[1] / "pack-results/robodojo-official"
    parser.add_argument("--logs", type=Path, default=base / "console-logs")
    parser.add_argument("--root", type=Path, default=base / "upstream/RoboDojo")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(check(args.logs, args.root), ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_bytes((text + "\n").encode("utf8"))
    else:
        print(text)
