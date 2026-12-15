"""Verify the causal trace of one native X5 empty-box attempt, including a stopped attempt.

Uses only the observations, planner calls, official IK answers and commands on disk.
A valid stopped trace is still an unsuccessful move. No connection or model requests.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from robodojo_box import Arm, OUTLINE_PAD_PX, PHASES, TCP, route, schedule, verify_image
from robodojo_box_geometry import BoxSweep, obstacles
from robodojo_box_vision import Box, calibrate_source, measure_rim, target_region
from robodojo_shoe_vision import TABLE_Z, unproject


def read(file):
    return json.loads(file.read_bytes())


def rows(file):
    return [json.loads(line) for line in file.read_bytes().splitlines() if line]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rebuild(directory, selected, initial, request, review):
    """Reconstruct the approved path from the incoming RGB and the model's arguments."""
    hashes = read(directory / "source_hashes.json")
    for name in ("robodojo_box.py", "robodojo_box_geometry.py", "robodojo_box_vision.py",
                 "robodojo_shoe_vision.py", "robodojo_shoe.py"):
        check(sha(HERE.parents[1] / name) == hashes[name], "requires the original build for " + name)
    rgb = cv2.imread(str(directory / "frames" / "0000-head.png"))[:, :, ::-1]
    moving = Arm.read({"state": initial}, request["arm"])
    source, _ = calibrate_source(rgb, Box.from_pixels(request["box_rim_px"], rgb.shape))
    offset = source.grip_offset(request["wall_grasp_px"], rgb.shape)
    target = source.at(request["target_center_px"], request.get("target_yaw_deg", 0.), rgb.shape)
    via = request.get("via_center_px")
    if via is not None:
        via = unproject([via], TABLE_Z, rgb.shape)[0, :2]
    groups, values, heights = route(moving, source, target, offset, via)
    poses = np.vstack(groups)
    indices, _, _, _, commands, phases = schedule(groups, values, heights)
    check(np.allclose(poses, review["poses"], atol=1e-8, rtol=0)
          and np.allclose(poses[indices], selected["poses"], atol=1e-8, rtol=0),
          "planner arguments do not reproduce native waypoints")
    check(np.array_equal(commands, selected["commands"]) and np.array_equal(phases, selected["phases"]),
          "opening or schedule not derived from the selected plan")
    return dict(waypoints=len(poses), scheduled_commands=len(commands),
                max_abs_pose_component_delta=float(np.max(np.abs(poses-review["poses"]))),
                wall_offset_mm=round(offset*1000, 3))


def watch_fixed_wrist(frames, end):
    """Extra offline view of the hammer occluded by the flap in the head image.

    The fixed scene-0 right-camera polygon was annotated on frame 0 during
    review. No annotation from this audit is provided to the live planner.
    """
    polygon = np.array([[197, 246], [202, 231], [255, 235], [264, 241], [262, 269],
                        [254, 275], [225, 273], [138, 419], [116, 407], [199, 266]], np.int32)
    x, y, w, h = cv2.boundingRect(polygon)
    pad = 12
    template = cv2.imread(str(frames / "0000-cam_right_wrist.jpg"))[y:y+h, x:x+w]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [polygon - [x, y]], 255)
    offsets = []
    errors = []
    for i in range(end+1):
        frame = cv2.imread(str(frames / f"{i:04d}-cam_right_wrist.jpg"))
        crop = frame[y-pad:y+h+pad, x-pad:x+w+pad]
        match = cv2.matchTemplate(crop, template, cv2.TM_SQDIFF_NORMED, mask=mask)
        error, _, loc, _ = cv2.minMaxLoc(match)
        errors.append(error)
        offsets.append([i-pad for i in loc])
    return dict(camera="cam_right_wrist", item="hammer", annotated_on_step=0,
                observations=len(offsets), max_shift_px=round(float(np.max(np.linalg.norm(offsets, axis=1))), 3),
                max_normalized_error=round(max(errors), 6), final_shift_px=offsets[-1])


def settled_rim(frames, expected, start, end):
    measurements = []
    for step in range(start, end+1):
        image = cv2.imread(str(frames / f"{step:04d}-head.png"))
        box, report = measure_rim(image[:, :, ::-1], expected, verify_motion=True)
        measurements.append((box, report["edge_count"]))
    positions = np.array([m[0].center for m in measurements])
    yaw = np.degrees([m[0].yaw for m in measurements])
    return dict(first=int(start), last=end, observations=len(measurements),
                min_visible_edges=min(m[1] for m in measurements),
                maximum_pairwise_center_mm=round(float(1000*np.max(np.linalg.norm(
                    positions[:, None] - positions[None, :], axis=2))), 3),
                yaw_range_deg=round(float(np.ptp(yaw)), 3))


def object_check(before, after, final_box):
    """Offline only. Use separate silhouettes from the initial-layout audit.

    Find the best translation of each masked RGB patch near its original
    location. Weak matches are inconclusive. This cannot rule out transient
    contact or motion hidden between frames.
    """
    case = read(HERE / "layout_cases.json")["cases"][0]
    labels = {name: case["brush" if name == "electric_toothbrush" else name]
              for name in ("shoe", "hammer", "car", "electric_toothbrush")}
    sweep = BoxSweep(final_box, final_box, np.ones(1), np.zeros(1))
    results = {}
    pad = 12
    for obj in obstacles(labels, before.shape, pad_px=OUTLINE_PAD_PX):
        outline = np.array(labels[obj.name], np.int32)
        x, y, w, h = cv2.boundingRect(outline)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [outline - [x, y]], 255)
        first = before[y:y+h, x:x+w]
        last = after[y-pad:y+h+pad, x-pad:x+w+pad]
        # Normalized squared RGB residual inside the foreground mask.
        scores = cv2.matchTemplate(last, first, cv2.TM_SQDIFF_NORMED, mask=mask)
        error, _, loc, _ = cv2.minMaxLoc(scores)
        shift = [int(i-pad) for i in loc]
        gap = 1000 * min(float(sweep.gaps(obj, flaps)[0]) for flaps in (False, True))
        results[obj.name] = dict(shift_px=shift, normalized_error=round(error, 6),
                                 final_envelope_gap_mm=round(gap, 2))
    return results


def stress_check(directory, result):
    """Probe association with wrong priors on recorded, rounded plan geometry.

    The images do not change. Each counterfactual changes only the expected
    box centre. These are software regression probes, not physical slip trials.
    """
    if not result.get("steps"):
        return []
    plan, = (p for p in map(read, directory.glob("planner_plan_*.json"))
             if p["token"] == result["selected_plan"])
    out = []
    for phase in ("approach", "close", "lift", "carry", "lower", "open"):
        step = max(i for i, label in enumerate(plan["phases"], 1) if label == phase)
        if step > result["steps"]:
            break
        frame = directory / "frames" / f"{step:04d}-head.png"
        rgb = cv2.imread(str(frame))[:, :, ::-1]
        key = "source" if phase in ("approach", "close", "lift") else "target"
        base = Box.from_pixels(plan[key]["box_rim_px"], rgb.shape)
        probes = []
        for dx, dy in ((0, 0), (11, 0), (-11, 0), (0, 11), (0, -11)):
            expected = Box(base.center + np.array([dx, dy])/1000, base.yaw, base.size)
            proxy = SimpleNamespace(source=expected, target=expected, tolerance=plan["tolerance_m"])
            try:
                fit = verify_image(proxy, rgb, phase)
                probe = dict(ok=True, delta_mm=fit["max_corner_mm"],
                             cross_check_mm=fit["cross_check_max_corner_mm"])
            except ValueError as exc:
                probe = dict(ok=False, reason=str(exc))
            probes.append(dict(prior_shift_mm=[dx, dy], **probe))
        out.append(dict(step=step, phase=phase, tolerance_mm=round(plan["tolerance_m"]*1000, 2),
                        sha256=sha(frame), probes=probes))
    return out


def audit(directory, *, check_build=False):
    b = directory
    raw = lambda name: read(b / (name + ".json"))
    stream = lambda name: rows(b / (name + ".jsonl"))
    end = raw("end")
    ref, inp = raw("reference"), raw("input")
    answer = raw("answer") if (b / "answer.json").exists() else None
    proposals, reviews, reqs, calls = (stream(k) for k in ("responses", "ik", "requests", "calls"))
    actions = stream("actions") if (b / "actions.jsonl").exists() else []
    states = stream("states")
    frames = b / "frames"
    check(end["issued"] == end["step"] == len(actions) == len(states)-1, "action/readback lengths")
    check(all(i == r["step"] and r["layout"] == 0 and r["scene"] == 1
              for i, r in enumerate(states)), "step sequence or scene changed")
    for i, r in enumerate(states):
        check(sha(frames / f"{i:04d}-head.png") == r["head_sha256"], f"frame {i}")
    context = inp["context"]
    check(context["observation"]["step"] == 0 and context["observation"]["robot_state"] == states[0]["state"],
          "initial observations")
    check(set(context) == {"operator", "observation", "packing_demonstration", "target_region",
                          "official_description_and_scoring"} and "box_move" not in context["observation"],
          "unexpected input to planner")
    check(set(context["packing_demonstration"]) == {"provenance", "grasp_candidates", "limits", "decisions"},
          "the demonstration should not contain actions")
    for i, camera in enumerate(["cam_head", "cam_left_wrist", "cam_right_wrist"]):
        check(sha(frames / f"0000-{camera}.jpg") == inp["frames"][i], "initial camera mismatch")
    check(ref["actions"] == 0 and ref["preview_count"] == 1 and ref["result"]["ok"]
          and reviews[0]["phase"] == "reference" and reviews[0]["response"]["ok"]
          and reviews[0]["step"] == 0, "missing native preflight")
    check(reviews[0]["t"] < proposals[0]["t"] and len(reviews) == end["ik"], "preview timeline")
    output_calls = [(r["t"], m["name"], json.loads(m["arguments"])) for r in proposals for m in r["output"]
                    if m["type"] == "function_call"]
    check(len(output_calls) == len(reqs) == len(calls), "missing action or tool response")
    check(context["target_region"] == target_region((480, 640)), "changed shared area")
    allowed = {"observe_scene", "measure_box_rim", "preview_box_move", "execute_box_move"}
    check({x["name"] for x in inp["tools"]} == allowed
          and all(t[1] in allowed for t in output_calls), "unexpected tool access")
    stats = {k: sum(r["usage"][k] for r in proposals) for k in ("input_tokens", "output_tokens")}
    stats.update(requests=len(proposals), model=inp["model"],
                 cached_input_tokens=sum(r["usage"]["input_tokens_details"]["cached_tokens"] for r in proposals))
    if answer is None:
        check(not actions and not end["completed"] and not end["issued"], "missing planner decision")
    else:
        check(stats == answer["stats"], "usage mismatch")
        last = proposals[-1]["output"][-1]
        check(last["type"] == "message" and json.loads(last["content"][0]["text"]) == answer["reply"],
              "final decision is not the planner's response")
    ticket = None
    cursor = 0
    stages = []
    last_reply = 0
    for (t, name, arguments), sent, received in zip(output_calls, reqs, calls, strict=True):
        check(t <= sent["t"] <= received["t"] and sent["arguments"] == received["arguments"] == arguments and
              name == received["tool"] == sent["tool"], "planner/tool mismatch")
        result = received["result"]
        check(sent["step"] == received["start"] == cursor, "out-of-band movement")
        if name in ("preview_box_move", "execute_box_move"):
            check(t > last_reply, "decision did not wait for preceding tool output")
            last_reply = received["t"]
        if name == "preview_box_move":
            check(cursor == 0, "more than one move attempted")
            ticket = result.get("plan_id") if result["ok"] else None
            if ticket:
                check(ticket != ref["result"]["plan_id"], "reference plan reused")
        if name == "execute_box_move":
            check(ticket and arguments["plan_id"] == ticket, "wrong approval")
            stages.append(arguments["stage"])
            for order in actions[cursor:received["step"]]:
                check(order["step"] == cursor and order["plan_id"] == ticket
                      and sent["t"] <= order["t"] <= received["t"], "unattributed command")
                cursor += 1
        check(cursor == received["step"], "movement outside execute_box_move")
    check(cursor == len(actions), "missing issued actions")
    check(stages == ["previewed", "lifted"][:len(stages)], "stage order")
    report = {"steps": cursor, "preflight_ik_points": len(reviews[0]["poses"]),
              "calls": [dict(tool=a["tool"], arguments=a["arguments"], start=a["start"], end=a["step"],
                             ok=a["result"]["ok"], reason=a["result"].get("reason")) for a in calls],
              "stats": stats, "reply": answer["reply"] if answer else None, "elapsed_s": end["seconds"],
              "stage": end["stage"], "complete": False, "trace_sha256": sha(b / "calls.jsonl")}
    report["finished_response"] = answer is not None
    if not cursor:
        check(not end["completed"], "no executed actions")
        return report
    token = actions[0]["plan_id"]
    plan_files = [p for p in b.glob("planner_plan_*.json") if read(p)["token"] == token]
    check(len(plan_files) == 1, "plan record")
    selected = read(plan_files[0])
    move = next(c for c in calls if c["tool"] == "preview_box_move" and c["result"].get("plan_id") == token)
    candidate = move["result"]
    ik = next(p for p in reviews if move["start"] == p["step"] and p["phase"] == "planner"
              and p["index"] == int(plan_files[0].stem.split("_")[-1]))
    check(ik["response"]["ok"] and ik["t"] <= move["t"], "native inverse kinematics")
    schedule = selected["phases"]
    check(list(dict.fromkeys(schedule)) == list(PHASES) and Counter(schedule) == candidate["steps"],
          "unexpected schedule")
    k = -1
    for i, segment in enumerate(schedule):
        if segment not in ("close", "open", "spread"):
            k += 1
        check(selected["joints"][i] == ik["response"]["joints"][k]
              and selected["poses"][i] == ik["poses"][k], "unapproved waypoint")
    check(k+1 == len(ik["poses"]), "unused IK target")
    arm = selected["arm"]
    request = move["arguments"]
    shape = (480, 640)
    goal_xy = unproject([request["target_center_px"]], TABLE_Z, shape)[0, :2]
    check(arm == request["arm"] == ik["arm"] and request["empty_box"] is True, "arm selection")
    check(np.linalg.norm(goal_xy - candidate["target"]["center_xy_m"]) < .00001
          and request.get("target_yaw_deg", 0) == candidate["target"]["yaw_deg"], "goal selection")
    check(candidate["target"] == selected["target"] and selected["token"] == token, "selected target")
    check(move["t"] >= ik["t"] >= next(q["t"] for q in reqs
                                       if q["tool"] == "preview_box_move" and q["arguments"] == request),
          "IK before planner request")
    fixed = "right" if arm == "left" else "left"
    initial = states[0]["state"]
    if check_build:
        report["reconstruction"] = rebuild(b, selected, initial, request, ik)
    for i, row in enumerate(actions):
        cmd = row["action"]
        check(row["plan_id"] == token and cmd[arm+"_arm_joint_state"] == selected["joints"][i]
              and cmd[arm+"_ee_joint_state"] == [selected["commands"][i]], "command/plan mismatch")
        check(cmd[fixed+"_arm_joint_state"] == initial[fixed+"_arm_joint_state"]
              and cmd[fixed+"_ee_joint_state"] == initial[fixed+"_ee_joint_state"], "fixed arm command changed")

    def field(key):
        return np.array([r["state"][key] for r in states])

    static = field(fixed+"_ee_pose")
    wrist = field(arm+"_ee_pose")
    tcp = wrist[:, :3] + Rotation.from_quat(wrist[:, 3:], scalar_first=True).apply(TCP)
    gaps = field(arm+"_gripper_width_m")[:, 0] * 1000
    report.update(arm=arm, target=candidate["target"], source=candidate["source"],
                  steps_by_phase=candidate["steps"], selected_plan=token,
                  actions_sha256=sha(b/"actions.jsonl"), states_sha256=sha(b/"states.jsonl"),
                  accepted_ik_points=len(ik["poses"]), min_clearance_mm=candidate["box_gaps_mm"],
                  other_wrist_motion_mm=round(float(np.linalg.norm(static[:, :3]-static[0, :3], axis=1).max())*1000, 4),
                  checkpoints=[{k:v for k,v in r.items() if k in ("phase","step","gripper_width_mm","measurement")}
                               for r in stream("events") if r.get("code") == "box_phase"])
    bounds = np.cumsum([candidate["steps"][s] for s in PHASES])
    if cursor >= bounds[1]:
        report["closed_gap_mm"] = round(float(gaps[bounds[1]]), 3)
    if cursor >= bounds[2]:
        report["tcp_lift_mm"] = round(float(1000 * (tcp[bounds[2],2]-tcp[bounds[1],2])), 3)
    if end["completed"]:
        check(cursor == len(selected["commands"]) and stages == ["previewed","lifted"] and
              end["stage"] == "done" and answer["reply"]["decision"] == "done", "incomplete phase")
        check(gaps[-1] > 84 and report["tcp_lift_mm"] > 48, "lift or opening unconfirmed")
        holding = gaps[bounds[1]:bounds[4]+1]
        check(np.all((1.2 < holding) & (holding < 7)), "loss of grip")
        center = np.array(end["measurement"]["center_xy_m"]) * 1000
        goal = np.array(candidate["target"]["center_xy_m"]) * 1000
        start = np.array(candidate["source"]["center_xy_m"]) * 1000
        region = context["target_region"]
        check(np.all(abs(center-region["center_xy_mm"]) <= region["half_extents_xy_mm"]), "outside requested area")
        before, after = [cv2.imread(str(frames / f"{i:04d}-head.png")) for i in (0, cursor)]
        # Recompute from lossless camera data. Rounded pixel exports introduce
        # a small quantization error relative to the in-memory plan.
        expected = Box.from_pixels(candidate["target"]["box_rim_px"], shape)
        box, fit = measure_rim(after[:, :, ::-1], expected, verify_motion=True)
        check(np.linalg.norm(1000*box.center - center) < .5
              and abs(fit["yaw_deg"] - end["measurement"]["yaw_deg"]) < .2, "final visual measurement")
        moves = [r for r in calls if r["tool"] == "execute_box_move"]
        check(moves[0]["result"]["stage"] == "lifted" and moves[0]["step"] == bounds[2]
              and moves[1]["start"] == bounds[2] and proposals[-1]["t"] > moves[-1]["t"],
              "missing independent slow-layer decision after the lift")
        check([r["phase"] for r in report["checkpoints"]] == list(PHASES)
              and [r["step"] for r in report["checkpoints"]] == bounds.tolist(), "phase boundaries")
        report["object_patches"] = object_check(before, after, box)
        report["stable_rim"] = settled_rim(frames, expected, bounds[-2], cursor)
        if fixed == "right":
            report["wrist_view"] = watch_fixed_wrist(frames, cursor)
        report["predicted_visible_of_32"] = candidate.get("predicted_visible_of_32")
        report["final_refit"] = fit
        report["arm_gaps_mm"] = candidate["arm_gaps_mm"]
        report["changed_preview_after_rejection"] = any(
            r["tool"] == "preview_box_move" and not r["result"]["ok"] and r["arguments"] != request
            for r in calls)
        report.update(final=end["measurement"], movement_mm=round(float(np.linalg.norm(center-start)), 2),
                      center_error_mm=round(float(np.linalg.norm(center-goal)), 2),
                      final_gap_mm=round(float(gaps[-1]), 2),
                      hold_gap_range_mm=[round(float(q), 3) for q in (min(holding),max(holding))],
                      complete=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stress", action="store_true", help="Recheck original and displaced box priors")
    parser.add_argument("--check-build", action="store_true", help="Rebuild the path with the original code")
    args = parser.parse_args()
    report = audit(args.run, check_build=args.check_build)
    if args.stress:
        report["stress"] = stress_check(args.run, report)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.write_bytes((text+"\n").encode("utf8"))
    else:
        print(text)
