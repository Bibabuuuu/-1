"""Screen slow-layer suggestions against the archived release, without sending any actions."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from withdraw_proposal import SHAPE, Box, at_release, box, digest, read, require, verified, write
from withdraw_sweep import WINDOW, check_sweep, left_path, schedule
from native_opening import ASSETS
import offline_x5_ik


def load_scene(path):
    state, measured = at_release(path)
    hold = json.loads(verified(path, "hold_plan_1.json"))
    plan = json.loads(verified(path, "box_preview.json"))
    params = next(
        x["arguments"]
        for x in map(json.loads, verified(path, "candidates.jsonl").splitlines())
        if x["result"]["ok"]
    )
    require(hold["item"] == "hammer" and hold["arm"] == "left" and plan["arm"] == "right", "wrong scene")
    held = SimpleNamespace(
        item=hold["item"],
        stage="transported",
        payload=hold["payload"],
        grip_command=hold["commands"][-1],
        object_height=0.044,
        prepared=(np.asarray(hold["poses"][hold["phases"].index("close")]),),
    )
    p = SimpleNamespace(**plan, held=held)
    p.source = Box.from_pixels(p.source["box_rim_px"], SHAPE)
    p.target = Box.from_pixels(p.target["box_rim_px"], SHAPE)
    return state, p, params, Box.from_pixels(measured["box_rim_px"], SHAPE)


def preflight(model, obs, plan, args, measured, poses, solution, delay):
    require(solution["ok"], f"IK {solution.get('index')}: {solution.get('reason')}")
    result = {}
    for mode, wait in (("paired", delay), ("serial", WINDOW)):
        timeline = schedule(obs, plan, poses, solution["joints"], wait)
        result[mode] = dict(steps=len(timeline))
        for label, target in (("planned_box", plan.target), ("observed_box", measured)):
            result[mode][label] = check_sweep(model, plan, args, target, timeline.q, intended=timeline)
    return result


def screen(path, folder):
    obs, plan, args, measured = load_scene(path)
    left = box.Arm.read(obs, "left")
    model = box.load_model(ASSETS)
    results = []
    for i, route in enumerate(read(folder / "answer.json")["reply"]["candidates"]):
        row = dict(index=i, proposal=route)
        try:
            poses = left_path(left.pose, route)
            row["left_steps"] = len(poses)
            solution = offline_x5_ik.solve("left", poses, left.joints)
            row.update(preflight(model, obs, plan, args, measured, poses, solution, route["delay"]))
            row["ok"] = True
        except ValueError as exc:
            row.update(ok=False, error=str(exc))
        results.append(row)
        print(i, row.get("left_steps"), row.get("error") or row["paired"]["observed_box"], flush=True)
    chosen = next((x["index"] for x in results if x["ok"]), None)
    return dict(answer_sha=digest((folder / "answer.json").read_bytes()), routes=results, selected=chosen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--proposal", type=Path, required=True)
    args = p.parse_args()
    result = screen(args.source, args.proposal)
    write(args.proposal / "screen.json", result)
    print("selected", result["selected"])
