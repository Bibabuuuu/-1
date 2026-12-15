"""One read-only X5 first-action decision. No fixed targets or motion interface."""
import argparse
from pathlib import Path
import json

from check_box_move import snapshot
from check_carry import ASSETS, BASE, require
from native_clear_trial import pick, pick_tools, VisualToolResult, digest
from plan_carry import Trial, MODEL, DEFAULT_EFFORT, load_api_key

PROMPT = """你负责双臂机器人装箱。当前仅有开局头部 RGB，原图640×480，像素从左上向右下增大。
自主规划并用只读工具检查第一段操作。没有动作执行权限。可以根据拒绝反馈调整方案，不得为通过而缩小物体。
最多六次工具调用。请用中文说清第一步的选择、预演是否通过、另一只手的分工和后续计划。"""
SCHEMA = dict(type="object", additionalProperties=False, properties={
    "choice": {"type":"string"}, "reason":{"type":"string"}, "next":{"type":"string"}},
    required=["choice","reason","next"])


def opening(seed):
    c, _ = snapshot(BASE/"console-logs", ASSETS, seed)
    c.ik_count = 0
    state, frames, rubric = c.read(0)
    state["camera_order"] = ["cam_head"]
    context = dict(task="将四件物品装入箱子并回位，预算1300步。", observation=state, scoring=rubric)
    tools = c.tools(0)
    spec = pick_tools(tools)[0]
    allowed = {"preview_box_move", "preview_manipulation", "search_manipulation", "measure_box_rim"}
    tools.tools = {k:v for k,v in tools.tools.items() if k in allowed}

    def preview(args):
        if set(args) != set(spec["inputSchema"]["properties"]):
            return dict(ok=False, reason="参数与预演接口不符")
        c.ik_count += 1
        try:
            return pick.preview(c, 0, **args)
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            return dict(ok=False, reason=str(exc))

    tools.tools[spec["name"]] = spec, preview
    record = dict(seed=seed, context=context, frames=[digest(f) for f in frames], instructions=PROMPT,
                  tools=[s for s,_ in tools.tools.values()], schema=SCHEMA, model=MODEL, effort=DEFAULT_EFFORT,
                  responses=[])
    return c, frames, tools, record


def result(value):
    return value.state if isinstance(value, VisualToolResult) else value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--api-key-file",type=Path,default=Path(".env.local"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--send", type=Path)
    group.add_argument("--replay", type=Path)
    args = p.parse_args()
    c, frames, tools, record = opening(2)
    if args.replay:
        saved = json.loads(args.replay.read_bytes())
        for k,v in record.items():
            if k != "responses":
                require(saved[k] == json.loads(json.dumps(v)), k)
        for row, turn in zip(saved["calls"], saved["responses"][:-1], strict=True):
            msg = turn["output"]
            require(row["tool"] == msg["name"] and row["arguments"] == json.loads(msg["arguments"]), "decision")
            value = result(tools.invoke(row["tool"], row["arguments"]))
            require(json.loads(json.dumps(value)) == row["result"], "replay mismatch")
        require(c.step == saved["step"] == 0, "motion")
        require(json.loads(saved["responses"][-1]["output"]["content"][0]["text"]) == saved["answer"], "answer")
        print("verified", len(tools.calls), "calls, zero actions")
        return
    key = load_api_key(args.api_key_file)
    require(key, "missing planner")
    with args.send.open("x",encoding="utf8",newline="\n") as out:
        try:
            record["answer"],record["stats"] = Trial(key, record).plan_stage(
                record["context"],frames,tools,lambda:c.check(0),model=MODEL,effort=DEFAULT_EFFORT,
                instructions=PROMPT,schema=SCHEMA)
            print(record["answer"])
        finally:
            record.update(step=c.step,calls=[{**r,"result":result(r["result"])} for r in tools.calls])
            json.dump(record,out,ensure_ascii=False,indent=2,allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    main()
