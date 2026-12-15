"""Offline audit of a completed native handoff, from observations to each action."""
import argparse
from datetime import datetime
import json
import re
from pathlib import Path

import cv2
import numpy as np

from check_native_box_trial import check, read, rows, sha
from native_carry_trial import GOAL, POLICY, setup_args
from offline_carry import Arm, CarryPreview, digest, validate
from plan_carry import ASSETS, SCHEMA, geometry_context
from robodojo_box_x5 import load_model
from robodojo_box import verify_pose


def audit(folder, root=ASSETS):
    def stream(name):
        return rows(folder / (name + ".jsonl"))

    end, setup, inp, answer = [read(folder / (name+".json")) for name in ("end", "setup", "input", "answer")]
    states, actions, ik, calls, requests, turns, grip = map(
        stream, ("states", "actions", "ik", "calls", "requests", "responses", "grip"))
    obs, context = inp["obs"], inp["context"]
    split = obs["step"]
    checks = [e for e in stream("events") if e.get("code") == "hold_phase"]
    check([e["phase"] for e in checks] == ["approach", "close", "test_lift", "move_aside"], "stages")
    close = checks[1]["step"]
    check(end["completed"] and end["hold"] == "transported" and split == checks[2]["step"]
          and end["step"] == end["issued"] == len(states)-1 == len(actions) == checks[3]["step"]
          and end["seed"] == 2 and end["layout"] == 0 and 0 < close < split < end["step"], "boundary")
    frames = folder/"frames"
    for i, s in enumerate(states):
        check(s["step"] == i and s["scene"] == obs["scene"] and s["layout"] == 0
              and s["head_sha256"] == sha(frames/f"{i:04d}-head.png"), "frame provenance")
    args, errors = setup_args(cv2.imread(str(frames/"0000-head.png"))[:, :, ::-1])
    check(args == setup["args"] and errors == setup["rgb_mae"] and setup["owner"] == "fixed_grasp"
          and obs["outlines"] == args["obstacles_px"] and obs["box_rim_px"] == setup["preview"]["box"]["box_rim_px"]
          and obs["held"] == {"left": "hammer"} and obs["pick"] == states[close]["state"]["left_ee_pose"]
          and obs["state"] == states[split]["state"], "handoff observation")
    expected = geometry_context(obs, GOAL)
    expected.update(step=split, grip_width_mm=obs["state"]["left_gripper_width_m"][0]*1000,
                    wrist_tracking=obs["texture"], goal_tolerance_mm=3)
    check(digest(context) == digest(expected) and inp["instructions"] == POLICY and inp["schema"] == SCHEMA,
          "planner input changed")
    check((inp["model"], inp["effort"]) == ("gpt-6.3-astra", "high"), "requested settings")
    check(len(turns) == len(calls)+1 == len(requests)+1 <= 9 and len(ik) == end["ik"], "request count")

    def cameras(k):
        return [sha(frames/f"{k:04d}-cam_{name}.jpg") for name in ("head", "left_wrist", "right_wrist")]

    check(inp["frames"] == cameras(split), "handoff images")
    for i, turn in enumerate(turns):
        check(turn["n"] == i+1 and turn["model"] == turn["requested"] == inp["model"]
              and turn["effort"] == turn["returned_effort"] == inp["effort"]
              and len(turn["output"]) == 1 and turn["output"][0]["status"] == "completed", "model settings")
        check(turn["new_images"] == (calls[i-1]["frames"] if i else inp["frames"]), "missing feedback")
    check(json.loads(turns[-1]["output"][0]["content"][0]["text"]) == answer["reply"]
          and answer["reply"]["result"] == "done", "completion")
    stats = answer["stats"]
    check(stats["model"] == inp["model"] and stats["requests"] == len(turns)
          and all(stats[k] == sum(t["usage"][k] for t in turns) for k in ("input_tokens", "output_tokens"))
          and stats["cached_input_tokens"] == sum(t["usage"]["input_tokens_details"]["cached_tokens"] for t in turns),
          "usage")
    prefix = read(folder/"hold_plan_1.json")
    idx = -1
    check(ik[0]["phase"] == "setup" and ik[0]["step"] == 0 and ik[0]["response"]["ok"]
          and prefix["token"] == setup["preview"]["plan_id"] and len(prefix["phases"]) == split
          and prefix["phases"] == ["approach"]*checks[0]["step"] + ["close"]*(close-checks[0]["step"])
          + ["test_lift"]*(split-close), "fixed prefix")
    for i, phase in enumerate(prefix["phases"]):
        if phase != "close":
            idx += 1
        check(prefix["poses"][i] == ik[0]["poses"][idx]
              and prefix["joints"][i] == ik[0]["response"]["joints"][idx], "prefix IK")
    check(idx+1 == len(ik[0]["poses"]) and checks[2]["wrist_dz_mm"] >= 50, "lift")
    model = load_model(root)
    cursor, ik_index = split, 1

    def recorded_ik(arm, poses, seed):
        nonlocal ik_index
        row = ik[ik_index]
        ik_index += 1
        check(row["phase"] == "planner" and row["index"] == ik_index and row["step"] == split
              and row["arm"] == arm == "left" and np.array_equal(poses, row["poses"])
              and np.array_equal(seed, obs["state"]["left_arm_joint_state"]), "route IK source")
        return row["response"]

    replay = CarryPreview(model, obs, recorded_ik)
    selected = None
    decisions = []
    for turn, req, call in zip(turns[:-1], requests, calls, strict=True):
        msg = turn["output"][0]
        name, params, result = call["tool"], call["arguments"], call["result"]
        check(msg["type"] == "function_call" and msg["name"] == name == req["tool"]
              and json.loads(msg["arguments"]) == req["arguments"] == params
              and turn["t"] <= req["t"] <= call["t"] and req["step"] == call["start"] == cursor,
              "tool attribution")
        if name in ("preview_direct", "preview_route"):
            check(cursor == split, "preview after motion")
            try:
                review = replay.preview(GOAL, **params)
            except ValueError as exc:
                check(not result["ok"] and result["reason"] == str(exc) and result["sent"] == 0, "rejection")
            else:
                check(result["ok"] and digest(review) == digest({k: result[k] for k in review}), "approval")
        elif name == "execute_route":
            check(result["ok"] and selected is None, "unexpected execution")
            selected = read(folder/f"hold_plan_{ik_index}.json")
            commands, poses = replay.consume(params["plan_id"])
            check(params["plan_id"] == selected["token"] and np.array_equal(poses, selected["poses"])
                  and result["sent"] == len(commands) == len(actions)-split, "execution plan")
            check(all(req["t"] <= a["t"] <= call["t"] for a in actions[split:]), "outside execute call")
            actual = [a["action"] for a in actions[split:]]
            check(commands == actual, "motion not authorized by preview")
            cursor += len(commands)
        else:
            check(name in ("read_route", "observe_carry"), "unexpected tool")
        check(call["step"] == cursor and cameras(cursor) == call["frames"], "unexpected motion or images")
        decisions.append(dict(tool=name, arguments=params, start=call["start"], end=cursor,
                              seconds=turn["seconds"], result=result))
    check(cursor == len(actions) and ik_index == len(ik) and selected is not None, "extra commands or IK")
    desktop = next(folder.glob("desktop-*.log")).read_text(encoding="utf8", errors="replace")
    desktop = re.sub(r"\x1b\[[0-9;]*m", "", desktop)
    native_steps = [int(n) for n in re.findall(r"env0 step: (\d+) / 1300", desktop)]
    check(native_steps == list(range(1, len(states))), "desktop step sequence")
    # Keep the raw clock failure. Only a corresponding OS event can account
    # for a regression between a command and its next observed state.
    clock = None
    time_key = "monotonic_ns" if "monotonic_ns" in states[0] else "t"
    for i, row in enumerate(actions):
        plan, j, ref = (prefix, i, 0) if i < split else (selected, i-split, split)
        fixed = states[ref]["state"]
        command = row["action"]
        check(row["step"] == i and row["plan_id"] == plan["token"]
              and command["left_arm_joint_state"] == plan["joints"][j]
              and command["left_ee_joint_state"] == [plan["commands"][j]]
              and command["right_arm_joint_state"] == fixed["right_arm_joint_state"]
              and command["right_ee_joint_state"] == fixed["right_ee_joint_state"], "joint or grip mismatch")
        check(states[i][time_key] <= row[time_key], "action before observation")
        if row[time_key] > states[i+1][time_key]:
            path = folder/"clock-adjustment.json"
            check(time_key == "t" and clock is None and path.is_file(), "unexplained clock regression")
            event = read(path)
            old, new = (datetime.fromisoformat(event[k]).timestamp() for k in ("old","new"))
            check(event["provider"] == "Microsoft-Windows-Kernel-General" and event["id"] == 1
                  and abs((new-old)*1000 - event["delta_ms"]) < 1 and old > new
                  and row["t"] <= old and new <= states[i+1]["t"] < row["t"], "clock event mismatch")
            clock = dict(event=event, step=i, raw_order_passed=False,
                         raw_seconds=states[i+1]["t"]-row["t"],
                         adjusted_seconds=(old-row["t"])+(states[i+1]["t"]-new))
    check([g["step"] for g in grip] == list(range(close, len(states))), "missing grip checks")
    for g in grip:
        i = g["step"]
        w = states[i]["state"]["left_gripper_width_m"][0]*1000
        check(g["width_mm"] == w and 10 < w < 19 and abs(w-grip[0]["width_mm"]) <= 1.5
              and [g["command"]] == [obs["grip_command"]] == actions[i-1]["action"]["left_ee_joint_state"]
              and g["median_px"] <= 5 and g["p90_px"] <= 12 and g["matched"] >= max(6, .4*g["corners"])
              and g["owner"] == ("setup" if i <= split else "planner"), "grip guard")
    moving, fixed = Arm.read(obs, "left"), Arm.read(obs, "right")
    right = [Arm.read(s, "right") for s in states[split+1:]]
    left = [Arm.read(s, "left") for s in states[split+1:]]
    q = np.array([a.joints for a in left])
    p = np.array([a.pose for a in left])
    verify_pose(fixed.pose, np.array([a.pose for a in right]), .003, .025, "right arm")
    check(all(np.max(abs(a.joints-fixed.joints)) <= .02 and abs(a.width-fixed.width) <= .0015 for a in right),
          "right arm drift")
    verify_pose(poses, p, .012, .09, "left tracking")
    verify_pose(poses[-1], p[-1], .003, .04, "goal")
    check(np.max(abs(q-np.asarray(selected["joints"]))) <= .12, "joint tracking")
    _, measured = validate(model, obs, moving, fixed, p, ik=lambda *_: dict(ok=True, joints=q))
    error = float(np.linalg.norm(p[-1,:3]-GOAL)*1000)
    check(error <= 3 and np.isclose(answer["error_mm"], error), "goal error")
    tracking = [g for g in grip if g["step"] > split]
    widths = [g["width_mm"] for g in tracking]
    official, = [json.loads(line.split("\t",1)[1]) for line in desktop.splitlines() if line.startswith("RUA_RESULT\t")]
    hashes = {f.name: sha(f) for f in sorted(folder.glob("*.jsonl"))}
    hashes.update({f.name: sha(f) for f in sorted(folder.glob("*.json")) if f.name != "audit.json"})
    return dict(scope="fixed grasp to trial lift, model controls only the subsequent translation",
                end=end, official=official, handoff=split, checks=checks, input=inp, calls=decisions,
                answer=answer, model_and_effort_verified=len(turns), api_seconds=round(sum(t["seconds"] for t in turns),3),
                seconds_to_first_command=round(actions[split]["t"]-states[split]["t"],3),
                clock=clock, desktop_commands=len(native_steps),
                motion_seconds=None if clock else round(states[-1]["t"]-actions[split]["t"],3),
                selected=selected["token"], commands_sha256=digest(actual), carry_steps=len(left),
                readback_sweep=measured, width_range_mm=[min(widths),max(widths)],
                peak_median_px=max(g["median_px"] for g in tracking), peak_p90_px=max(g["p90_px"] for g in tracking),
                max_tracking_mm=float(np.linalg.norm(p[:,:3]-poses[:,:3],axis=1).max()*1000),
                error_mm=error, hashes=hashes, response_settings=[
                    {k:t[k] for k in ("n","requested","model","effort","returned_effort","seconds")} for t in turns])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, default=ASSETS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.folder, args.root)
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                            encoding="utf8", newline="\n")
    print({k:v for k,v in result.items() if k not in ("checks","calls","input","hashes","answer","response_settings")})
