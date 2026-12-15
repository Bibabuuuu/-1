"""Explicit editing capability test. Only the archived release and analytical IK, no execution tool."""

import argparse
import json
from pathlib import Path

import numpy as np

from native_opening import (
    ASSETS,
    BASE,
    DEFAULT_EFFORT,
    MODEL,
    LoggedDecision,
    digest,
    load_api_key,
    require,
    write,
)
from action_workspace import Workspace
from action_tools import ActionTools
from check_box_move import snapshot
from check_withdraw_routes import load_scene
from check_native_opening import verify_model
from offline_carry import digest as canonical
from withdraw_proposal import CAMERAS, START, box, read, tcp, verified
from robodojo_shoe_vision import rotation

SOURCE = BASE / "console-logs/free-opening-native-20261215/05"
PROMPT = """这是一次指定的技能维护测试，只有离线运动学预演。当前右手已松箱，左手持锤。三图为头、左腕、右腕。
请阅读 raise_then_shift 技能，修改副本。希望左手从第一段就能边平移边抬高边转锤，至少两段，保留原版。
目标和中间点由你自己定。与右手撤腕一起预演，左手把锤柄转至近似平行箱长边（夹爪闭合轴与世界 Y 轴夹角不超过10度），TCP升高至少45毫米，水平到箱心的距离减小至少30毫米，且保留箱口视野。锤柄垂直于夹爪闭合轴。两臂合计耗时不超过原撤腕步数。
注意障碍、净空和可见性。收到拒绝可改点或修改代码。最多九次调用，每轮一个。只在满足要求时返回 ready 和最新预演编号，不能确认则返回 hold。中文报告，不能声称已经执行。"""
SCHEMA = dict(
    type="object",
    properties=dict(
        result=dict(type="string", enum=["ready", "hold"]), plan_id=dict(type="string"), reason=dict(type="string")
    ),
    required=["result", "plan_id", "reason"],
    additionalProperties=False,
)


class Editor(LoggedDecision):
    allowed = {"observe", "read_skill", "save_skill", "preview_actions"}
    max_requests = 10


def frozen_scene(path=SOURCE):
    state, p, args, rim = load_scene(path)
    c, _ = snapshot(BASE / "console-logs", ASSETS, 2)
    h = p.held
    rg = next(v for v in map(json.loads, verified(path, "fixed.jsonl").splitlines()) if v["step"] == START)
    require(
        rg["matched"] >= max(6, 0.4 * rg["corners"]) and rg["median_px"] <= 5 and rg["p90_px"] <= 12,
        "archive grip",
    )

    def recorded_grip(obs):
        require(c.step == START and obs["state"] == state["state"], "archived observation changed")
        return {k: rg[k] for k in ("corners", "matched", "median_px", "p90_px")}

    h.arm = box.Arm.read(state, "left")
    h.grip_width = h.arm.width
    h.verify_grip = recorded_grip
    c.hold = h
    c.held_objects = {"left": h}
    c.step = c.actions_sent = START
    c.fast.observe()["state"] = json.loads(json.dumps(state["state"]))
    c.box_plan = box.BoxPlan(
        box.Arm.read(state, "right"),
        h.arm,
        h,
        p.source,
        p.target,
        np.array(p.poses),
        np.array(p.joints),
        np.array(p.commands),
        np.array(p.phases),
        0,
        c.scene_version,
        c.step,
        c.preview_version,
        p.tolerance_m,
        p.token,
        "released",
    )
    c.frames = tuple((path / "frames" / f"{START:04d}-cam_{n}.jpg").read_bytes() for n in CAMERAS)
    ws = Workspace(c, 0, args["obstacles_px"], rim, wall_px=args["wall_grasp_px"])
    return ws


def inputs(ws):
    tools = ActionTools(ws)
    context = dict(observation=ws.observe(), table_outlines_px=ws.items, held="hammer", ik="offline")
    frames = ws.c.frames
    info = dict(
        model=MODEL,
        effort=DEFAULT_EFFORT,
        instructions=PROMPT,
        tools=tools.specs(),
        schema=SCHEMA,
        context=context,
        frames=[digest(f) for f in frames],
    )
    return info, tools


def assess(ws, tools, reply):
    t = ws.ticket
    require(ws.c.step == ws.c.actions_sent == START and "execute_preview" not in tools.tools, "must be read-only")
    result = dict(ready=False, executed_actions=0, calls=len(tools.calls))
    if reply["result"] != "ready" or t is None or t.token != reply["plan_id"]:
        return result
    part = t.owner.segments.get("left")
    if part is None:
        return result
    original = ws.routes.read("raise_then_shift")
    info = part.info
    start = tcp(ws.held.arm.pose)
    end = tcp(part.poses[-1])
    mid = np.asarray(info["points"][0])
    jaw = rotation(part.poses[-1]).apply([0, 1, 0])
    error = float(np.degrees(np.arccos(np.clip(abs(jaw[1]), 0.0, 1.0))))

    def distance(point):
        return np.linalg.norm(point[:2] - ws.rim.center)

    rise = float((end[2] - start[2]) * 1000)
    approach = float((distance(start) - distance(end)) * 1000)
    first = bool(
        len(info["points"]) >= 2
        and mid[2] > start[2] * 1000
        and abs(mid[3]) > 0.01
        and np.linalg.norm(mid[:2] - start[:2] * 1000) > 1.0
    )
    versions = {
        r["result"]["version"]: r["result"]["parent"]
        for r in tools.calls
        if r["tool"] == "save_skill" and r["result"]["ok"]
    }
    ancestor = info.get("version")
    while ancestor in versions:
        ancestor = versions[ancestor]
    edited = info["mode"] == "edited" and ancestor == original["version"]
    within = len(t.commands) <= len(t.owner.segments["right"])
    result.update(
        ready=edited and first and within and rise >= 45 and approach >= 30 and error <= 10,
        original=original["version"],
        version=info.get("version"),
        first_segment_combined=first,
        edited=edited,
        steps=len(t.commands),
        left_steps=len(part),
        delay=part.delay,
        rise_mm=round(rise, 3),
        approach_mm=round(approach, 3),
        jaw_error_deg=round(error, 3),
    )
    return result


def replay(out):
    ws = frozen_scene()
    info, tools = inputs(ws)
    require(canonical(info) == canonical(read(out / "input.json")), "planner input changed")
    turns, answer = verify_model(out, info["frames"])
    for line, turn in zip(
        (out / "calls.jsonl").read_bytes().splitlines() if (out / "calls.jsonl").exists() else [],
        turns[:-1],
        strict=True,
    ):
        record = json.loads(line)
        (part,) = turn["output"]
        require(
            part["type"] == "function_call"
            and record["tool"] == part["name"]
            and record["arguments"] == json.loads(part["arguments"]),
            "call attribution",
        )
        tools.invoke(record["tool"], record["arguments"])
        require(canonical(tools.calls[-1]) == canonical(record), "unreproducible result")
    result = assess(ws, tools, answer)
    require(result == read(out / "assessment.json"), "assessment changed")
    return result


def send(out, key):
    ws = frozen_scene()
    info, tools = inputs(ws)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "input.json", info)

    def report(row):
        write(out / "calls.jsonl", row, append=True)
        print(row["tool"], row["result"].get("reason", row["result"].get("steps", "ok")), flush=True)
        return row["result"]

    tools.report = report
    reply, stats = Editor(key, out).plan_stage(
        info["context"],
        ws.c.frames,
        tools,
        lambda: ws.c.check(0),
        model=MODEL,
        effort=DEFAULT_EFFORT,
        instructions=PROMPT,
        schema=SCHEMA,
    )
    write(out / "answer.json", dict(reply=reply, stats=stats))
    write(out / "assessment.json", assess(ws, tools, reply))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--send", type=Path)
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--api-key-file", type=Path, default=Path(".env.local"))
    args = parser.parse_args()
    if args.send:
        key = load_api_key(args.api_key_file)
        require(key, "missing configured planner")
        send(args.send, key)
    print(replay(args.send or args.replay))
