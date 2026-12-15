"""Small paired test on held-out layouts. No send_action, external state queries or scene resets."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import cv2

from native_opening import ASSETS, BASE, DEFAULT_EFFORT, MODEL, require, write, load_api_key
from native_clear_trial import LoggedDecision
from action_memory import Session, opening, freeze, restore, memory_inputs
from action_tools import ActionTools
from check_native_opening import verify_model
from experience_seed import DEFAULT_DIR
from experience_update import reflect
from robodojo_experience import Book, fingerprint, read_json, canonical
from check_box_move import snapshot

GOAL = """目标是将桌面四件物品全部装入箱子并回位，在 1300 步内尽量节省操作步数。操作顺序、双臂分工和技能由你决定。
本次只评估你独立选择的开局。仅有当前布局头部 RGB（640×480，左上为原点，向右向下为正）、复核过的首图轮廓和参考归位关节。没有真实执行工具。根据场景自主决定合适的第一段，可以比较或调整方案。可用离线运动学与几何预演，失败时不能缩小轮廓、放宽约束或假定物品已经移走。
夹持点和轴线在头图标注，夹壁在近侧长壁内沿，两端各留至少 35 mm。shared_region 是两臂便利操作区，具体开局自定。若接受最新预演，返回 ready 和其 plan_id。无法确认则 hold 并留空 plan_id。最多八次工具调用，每轮一个。中文说明所选方案、参考依据及局限。"""
SCHEMA = dict(
    type="object",
    properties=dict(
        decision=dict(type="string", enum=["ready", "hold"]),
        plan_id=dict(type="string"),
        reason=dict(type="string"),
    ),
    required=["decision", "plan_id", "reason"],
    additionalProperties=False,
)


class Probe(LoggedDecision):
    allowed = {"preview_actions", "read_skill", "save_skill", "observe", "recall"}
    max_requests = 9


def prepare(seed, frozen, report=None):
    require(not any(r["seed"] == seed for r in frozen["snapshot"]["records"]), "target seen by training corpus")
    c, _ = snapshot(BASE / "console-logs", ASSETS, seed)
    c.actions_sent = c.ik_count = 0
    c.hold = None
    ws = opening(c, 0)
    session = Session(ws, frozen)
    tools = ActionTools(ws, memory=session, report=report)
    data = memory_inputs(ws, tools, session, instructions=GOAL, schema=SCHEMA, model=MODEL, effort=DEFAULT_EFFORT)
    return ws, session, tools, data


def collect(out, seed, frozen, key, *, setup=prepare):
    if setup is prepare:
        require(seed in (0, 1), "expected held-out layout")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "memory.json", frozen)
    write(out / "case.json", dict(seed=seed, layout=0))

    def report(row):
        write(out / "calls.jsonl", row, append=True)
        print(
            seed,
            frozen["mode"],
            row["tool"],
            row["result"].get("reason", row["result"].get("steps", "ok")),
            flush=True,
        )
        return row["result"]

    ws, session, tools, sent = setup(seed, frozen, report)
    start = ws.c.step
    write(out / "input.json", sent)
    reply, stats = Probe(key, out).plan_stage(
        sent["context"],
        ws.c.frames,
        tools,
        lambda: ws.c.check(ws.rev),
        model=MODEL,
        instructions=sent["instructions"],
        schema=sent["schema"],
        effort=DEFAULT_EFFORT,
    )
    write(out / "answer.json", dict(reply=reply, stats=stats))
    require(ws.c.step == ws.c.actions_sent == start, "unexpected movement")


def replay(out, *, setup=prepare):
    seed = read_json(out / "case.json")["seed"]
    frozen = restore(out / "memory.json")
    ws, session, tools, sent = setup(seed, frozen)
    start = ws.c.step
    require(canonical(sent) == canonical(read_json(out / "input.json")), "input mismatch")
    replies, decision = verify_model(out, sent["frames"])
    path = out / "calls.jsonl"
    records = [json.loads(x) for x in path.read_bytes().splitlines()] if path.exists() else []
    sequence = []
    for row, turn in zip(records, replies[:-1], strict=True):
        part = turn["output"][0]
        require(
            part["type"] == "function_call"
            and part["name"] == row["tool"]
            and json.loads(part["arguments"]) == row["arguments"],
            "call attribution",
        )
        args = row["arguments"]
        result = tools.invoke(row["tool"], args)
        require(canonical(row) == canonical(tools.calls[-1]), "replay mismatch")
        seq = dict(tool=row["tool"], arguments=args, ok=result["ok"])
        if row["tool"] == "preview_actions":
            seq.update(
                reason=result.get("reason"),
                id=result.get("plan_id"),
                steps=result.get("steps"),
                checked_refs=[k for k in args.get("experience_ids", []) if k in session.seen],
            )
        if row["tool"] == "recall" and result["ok"]:
            seq["returned_ids"] = [x["id"] for x in result["entries"]]
        sequence.append(seq)
    require(all(not t["new_images"] for t in replies[1:]), "unexpected extra frame")
    require(ws.c.step == ws.c.actions_sent == start and "execute_preview" not in tools.tools, "control boundary")
    t = ws.ticket
    accepted = bool(t and decision["decision"] == "ready" and decision["plan_id"] == t.token)
    chosen = next((x for x in sequence if accepted and x.get("id") == t.token), None)
    comparable = deepcopy(sent)
    del comparable["context"]["memory"]
    return dict(
        seed=seed,
        layout=0,
        mode=session.mode,
        frames=sent["frames"],
        control_sha256=fingerprint(comparable),
        memory_sha256=session.key,
        source_seeds=sorted({v["seed"] for v in session.data["records"]}),
        planner=read_json(out / "answer.json")["stats"],
        effort=sent["effort"],
        decision=decision,
        review=reflect(decision, sequence),
        accepted=accepted,
        chosen=chosen,
        actions_sent=0,
        first_valid=next((i for i, x in enumerate(sequence, 1) if x.get("id")), None),
        preview_rejections=sum(x["tool"] == "preview_actions" and not x["ok"] for x in sequence),
        provided=sent["context"]["memory"]["entries"],
        sequence=sequence,
    )


def paired(base):
    results = []
    for seed in (0, 1):
        a, b = (replay(base / f"s{seed}-{mode}") for mode in ("off", "on"))
        require(
            a["mode"] == "off"
            and b["mode"] == "on"
            and a["seed"] == b["seed"] == seed
            and a["control_sha256"] == b["control_sha256"]
            and not a["provided"]
            and b["provided"]
            and not a["source_seeds"]
            and b["source_seeds"] == [2],
            "mismatched pair",
        )
        results.extend([a, b])
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    p.add_argument("--send", action="store_true")
    p.add_argument(
        "--after-update",
        action="store_true",
        help="Include newly learned records outside the target seed, for a separate follow-up.",
    )
    p.add_argument("--seed", type=int, choices=(0, 1))
    p.add_argument("--mode", choices=("off", "on"))
    p.add_argument("--api-key-file", type=Path, default=Path(".env.local"))
    opts = p.parse_args()
    cv2.setNumThreads(1)
    if opts.send:
        require(opts.seed in (0, 1) and opts.mode, "provide one case")
        data = (
            Book(opts.directory).snapshot(omit_seeds=(opts.seed,) if opts.after_update else (0, 1))
            if opts.mode == "on"
            else dict(format=1, records=[], skipped=[])
        )
        require(not data["skipped"] and bool(data["records"]) == (opts.mode == "on"), "invalid transfer corpus")
        key = load_api_key(opts.api_key_file)
        require(key, "missing planner credential")
        collect(opts.out, opts.seed, freeze(data, opts.mode), key)
    if (opts.out / "case.json").exists():
        result = replay(opts.out)
        print(result["seed"], result["mode"], result["decision"]["decision"], result["accepted"], flush=True)
    else:
        result = paired(opts.out)
        print([(r["seed"], r["mode"], r["accepted"], r["preview_rejections"]) for r in result])
    dest = opts.out / "checked.json"
    if dest.exists():
        require(canonical(result) == canonical(read_json(dest)), "checked result changed")
    else:
        write(dest, result)
