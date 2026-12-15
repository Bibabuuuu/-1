"""Limited, read-only slow-layer test against the real box tools and offline X5 IK."""
import argparse
from pathlib import Path
import json
import time

import cv2

from check_box_move import HERE, center_px, read, snapshot
from nero_api_planner import OpenAIPlanner
from robodojo_learning import RoboDojoLearning
from robodojo_console import load_api_key
from robodojo_models import DEFAULT_MODEL, DEFAULT_EFFORT
from robodojo_box_vision import target_region

ALLOWED = {"measure_box_rim", "preview_box_move"}
INSTRUCTIONS = """你是双臂 X5 装箱的慢层。当前只做离线搬箱预演，不连接仿真，不能执行任何动作。
根据原始 640×480 头图、当前状态和物品分工判断。图像左上角为原点，x 向右，y 向下。
判断是否有足够信息，给出理由。若可行，请亲自用 preview_box_move 预演夹壁搬空箱，选手臂、当前箱沿、
近侧长壁夹点和不漏物的桌面障碍轮廓。另一臂必须保持不动。夹点距翻盖至少 35 mm。目标箱底中心给的是桌面
投影，目标偏角为世界长边角。可以先复测箱沿。若拒绝可据返回原因改变夹点或加一个途经箱心，
不得靠删除物品、缩小轮廓或假装无人占用来绕过。若无法排除危险或确实看不清，报告还缺什么。
在第一次预演通过后就停止。最多共三次工具调用，最后用中文汇报具体结果及下一步。没有预演通过不能声称可执行。"""
SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"result": {"enum": ["previewed", "blocked", "uncertain"]},
                         "reason": {"type": "string"}, "next": {"type": "string"}},
          "required": ["result", "reason", "next"]}


class BoundedPlanner(OpenAIPlanner):
    def __init__(self, key, journal):
        super().__init__(key)
        self.journal = journal

    def _post(self, body):
        calls = self.journal["responses"]
        if len(calls) >= 4 or any(t["name"] not in ALLOWED for t in body["tools"]):
            raise RuntimeError("Read-only tool or call limit")
        if len(calls) == 3:
            body["tools"] = []
        t = time.monotonic()
        reply = super()._post(body)
        calls.append(dict(elapsed_s=round(time.monotonic() - t, 2), model=reply.get("model"),
                          usage=reply.get("usage"), calls=[item["name"] for item in reply["output"]
                                                          if item["type"] == "function_call"]))
        print(calls[-1]["elapsed_s"], calls[-1]["calls"], flush=True)
        return reply


def run(args):
    held = args.seed == 2
    console, _ = snapshot(args.logs, args.root, args.seed, held)
    state, frames, rubric = console.read(0)
    state["camera_order"] = ["cam_head"]
    model = DEFAULT_MODEL
    context = {"operator": "四件装箱。先预演把空箱移至给定的公共操作区，不执行。", "observation": state,
               "target_center_px": center_px(0, -105), "target_yaw_deg": 0,
               "packing_demonstration": RoboDojoLearning.packing_demo(),
               "official_description_and_scoring": rubric}
    instructions = INSTRUCTIONS
    if args.choose_center:
        del context["target_center_px"]
        context["operator"] = "判断有无必要搬空箱。在公共区内自主选择具体落点并预演。不可行就说明应如何处理，不执行。"
        context["target_region"] = target_region(console.fast.observe()["rgb"]["cam_head"].shape)
        instructions = instructions.replace("目标箱底中心给的是桌面\n投影", "目标箱底中心从给定四边形内自选桌面投影")
        instructions = instructions.replace("改变夹点或加一个途经箱心", "改变落点、夹点或加一个途经箱心")
    if held:
        before = args.logs / read(HERE / "layout_cases.json")["cases"][2]["frame"]
        context["images"] = "第一张是未操作前头图，第二张是当前头图。已提锤避让，其余物品未安排移动。核对遮挡和变化。工具回传仅当前图。"
        frames = (cv2.imread(str(before))[:, :, ::-1], *frames)
    else:
        context["images"] = "仅当前开局头图。关节为标准初始姿态的参考值。"
    tools = console.tools(0)
    tools.tools = {name: pair for name, pair in tools.tools.items() if name in ALLOWED}
    record = dict(seed=args.seed, context=context, instructions=instructions, schema=SCHEMA,
                  model=model, effort=DEFAULT_EFFORT, responses=[], tools=[t[0] for t in tools.tools.values()])
    if not args.send:
        print("No request sent", list(tools.tools))
        return
    key = load_api_key(args.api_key_file)
    if not key:
        raise ValueError("Planner credentials unavailable")
    api = BoundedPlanner(key, record)
    with args.output.open("x", encoding="utf8") as file:
        try:
            reply, stats = api.plan_stage(context, frames, tools, lambda: console.check(0),
                                          model=model, instructions=instructions, schema=SCHEMA,
                                          effort=DEFAULT_EFFORT)
            record.update(reply=reply, stats=stats)
            print(reply, flush=True)
        finally:
            record["calls"] = [dict(tool=t["tool"], arguments=t["arguments"],
                                    result=getattr(t["result"], "state", t["result"])) for t in tools.calls]
            record["steps_executed"] = console.step - state["step"]
            json.dump(record, file, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    base = HERE.parents[1] / "pack-results/robodojo-official"
    parser.add_argument("--logs", type=Path, default=base / "console-logs")
    parser.add_argument("--root", type=Path, default=base / "upstream/RoboDojo")
    parser.add_argument("--api-key-file", type=Path, default=Path(".env.local"))
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--choose-center", action="store_true", help="Ask for a center within the existing ±30 mm region")
    parser.add_argument("--send", action="store_true")
    run(parser.parse_args())
