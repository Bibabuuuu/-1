"""Bounded slow-layer trial on an offline X5 snapshot. Local replay by default."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from carry_tools import tools_for
from check_carry import ASSETS, require
from nero_api_planner import OpenAIPlanner, load_api_key
from offline_carry import OfflineCarry, SHAPE, digest, initial
from robodojo_box import OUTLINE_PAD_PX
from robodojo_box_geometry import FLAP, OVERHANG, WALL, obstacles
from robodojo_box_vision import Box
from robodojo_box_x5 import load_model
from robodojo_shoe_vision import TABLE_Z
from robodojo_models import DEFAULT_EFFORT, DEFAULT_MODEL as MODEL

INSTRUCTIONS = """你是 X5 的慢层。请将左手正在夹持的锤子移到指定的手腕位置，全程持稳、避开物体。
这是离线运动学模拟，无物理接触反馈。根据观测自行选择工具和路线。如能通过预演，请亲自调用模拟执行并核对结果。
可以改方案或停止。每次最多调用一个工具，最多 6 次工具调用。用中文报告实际结果。"""
EFFICIENT = INSTRUCTIONS + "在满足约束的前提下，尽量减少机械臂动作步数。"
SCHEMA = {"type": "object", "properties": {"result": {"enum": ["done", "hold"]}, "reason": {"type": "string"}},
          "required": ["result", "reason"], "additionalProperties": False}


def scene(root, case):
    obs, goal = initial()
    if case == "side":
        # Deliberately selected to discriminate between direct and custom routes.
        goal = (-.286, -.080, 1.042)
    host = OfflineCarry(load_model(root), obs)
    return host, tools_for(host, goal), geometry_context(obs, goal)


def geometry_context(obs, goal):
    box = Box.from_pixels(obs["box_rim_px"], SHAPE)
    start = obs["state"]["left_ee_pose"][:3]
    bodies = {}
    for obj in obstacles(obs["outlines"], SHAPE, pad_px=OUTLINE_PAD_PX):
        shift = np.subtract(start, obs["pick"][:3]) if obj.name == "hammer" else np.zeros(3)
        bodies[obj.name] = np.round([np.r_[edge, z] + shift for edge, z in
                                     [(obj.xy.min(0), obj.bottom), (obj.xy.max(0), obj.top)]], 5).tolist()
    context = dict(start=start, goal=goal, units="世界坐标米，link6，z 向上。朝向、夹持和右臂固定。",
                   bounds="物体估计包围盒 [最小 xyz, 最大 xyz]。锤子跟随手腕平移。以预演为准。",
                   objects=bodies, table_z=TABLE_Z, rim_xy=box.rim.round(5).tolist(),
                   rim_z=TABLE_Z+WALL, flap_extra_height=FLAP, short_end_overhang=OVERHANG)
    return context


def decision(part):
    # Keep the tool input or final report, not provider IDs or unrelated metadata.
    if part["type"] == "function_call":
        return {key: part[key] for key in ("type", "status", "name", "arguments")}
    return dict(type=part["type"], status=part["status"],
                content=[{"text": p["text"]} for p in part["content"] if p["type"] == "output_text"])


class Trial(OpenAIPlanner):
    def __init__(self, key, record):
        super().__init__(key)
        self.log = record["responses"]

    def _post(self, body):
        if len(self.log) >= 7:
            raise RuntimeError("Reached request limit")
        if len(self.log) == 6:
            body["tools"] = []
        body["max_output_tokens"] = 1600
        tic = time.monotonic()
        reply = super()._post(body)
        output = [part for part in reply["output"] if part["type"] in ("function_call", "message")]
        require(len(output) == 1, "expected a single decision")
        self.log.append(dict(model=reply["model"], elapsed_s=round(time.monotonic()-tic, 3),
                             usage=reply.get("usage"), output=decision(output[0])))
        print(len(self.log), output[0].get("name", "reply"), flush=True)
        return reply


def verify(record, root):
    require(record["case"] in ("original", "side"), "unknown goal")
    host, tools, context = scene(root, record["case"])
    require(digest(record["context"]) == digest(context) and record["instructions"] in (INSTRUCTIONS, EFFICIENT)
            and record["schema"] == SCHEMA and (record["model"], record["effort"]) in
            {(MODEL, DEFAULT_EFFORT), ("gpt-6.2-astra", "low")}
            and record["tools"] == [s for s, _ in tools.tools.values()], "input changed")
    replies = record["responses"]
    require(len(replies) == len(record["calls"])+1 <= 7, "reply count")
    require(all(r["output"]["status"] == "completed" and r["model"] == record["model"] for r in replies),
            "incomplete response or different model")
    usage = [r["usage"] for r in replies]
    require(record["stats"] == dict(model=record["model"], requests=len(usage),
                                    input_tokens=sum(u["input_tokens"] for u in usage),
                                    output_tokens=sum(u["output_tokens"] for u in usage),
                                    cached_input_tokens=sum(u["input_tokens_details"]["cached_tokens"] for u in usage)),
            "request count or tokens changed")
    for turn, call in zip(replies[:-1], record["calls"], strict=True):
        msg = turn["output"]
        require(msg["type"] == "function_call" and msg["name"] == call["tool"]
                and json.loads(msg["arguments"]) == call["arguments"], "tool attribution")
        result = tools.invoke(call["tool"], call["arguments"])
        require(digest(result) == digest(call["result"]), "offline result changed")
    reply = replies[-1]["output"]
    require(reply["type"] == "message" and json.loads(reply["content"][0]["text"]) == record["answer"],
            "planner answer")
    require(record["sent"] == len(host.sent) and digest(host.sent) == record["sent_sha256"], "commands changed")
    error = np.linalg.norm(np.subtract(host.obs["state"]["left_ee_pose"][:3], context["goal"]))
    reached = bool(host.sent and error < .002 and host.obs["stable"])
    require(record["answer"]["result"] != "done" or reached, "unsupported completion")
    return dict(reached=reached,
                steps=len(host.sent), error_mm=round(float(error)*1000, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ASSETS)
    parser.add_argument("--case", choices=["original", "side"], default="side")
    parser.add_argument("--efficient", action="store_true", help="add a step-minimization objective")
    parser.add_argument("--api-key-file", type=Path, default=Path(".env.local"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--send", type=Path, help="send the geometric context to the model and save a new trial")
    mode.add_argument("--replay", type=Path, nargs="+", help="locally reconstruct and verify recorded calls")
    args = parser.parse_args()
    if args.replay:
        for file in args.replay:
            print(file.name, verify(json.loads(file.read_bytes()), args.root))
        return
    host, tools, context = scene(args.root, args.case)
    key = load_api_key(args.api_key_file)
    require(key, "missing configured planner")
    instructions = EFFICIENT if args.efficient else INSTRUCTIONS
    record = dict(case=args.case, context=context, instructions=instructions, model=MODEL, effort=DEFAULT_EFFORT,
                  schema=SCHEMA, tools=[s for s, _ in tools.tools.values()], responses=[])
    with args.send.open("x", encoding="utf8", newline="\n") as out:
        try:
            api = Trial(key, record)
            record["answer"], record["stats"] = api.plan_stage(context, (), tools, lambda: None, model=MODEL,
                                                               instructions=instructions, schema=SCHEMA,
                                                               effort=DEFAULT_EFFORT)
            print(record["answer"], record["stats"])
        finally:
            record.update(calls=tools.calls, sent=len(host.sent), sent_sha256=digest(host.sent))
            json.dump(record, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
    print(verify(json.loads(args.send.read_bytes()), args.root))


if __name__ == "__main__":
    main()
