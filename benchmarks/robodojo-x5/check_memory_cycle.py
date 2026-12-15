"""Rebuild staged memory, paired transfer probes and recipe checks. Read-only w.r.t. live memory."""

import argparse
from copy import deepcopy
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from native_opening import BASE, require
from check_native_actions import Recorded, finish_episode, native, verify_model, records
from check_memory_transfer import paired, replay, collect, SCHEMA, load_api_key
from check_skill_edit import frozen_scene
from offline_x5_ik import solve
from action_memory import Session, freeze, restore, memory_inputs
from action_tools import ActionTools
from experience_seed import bootstrap, pinned, DEFAULT_DIR
from robodojo_experience import Book, recall, canonical, read_json, fingerprint


def second_handoff():
    """Reconstruct a different held-arm posture and box position. Stop before the model's old move."""
    folder = BASE / "console-logs/action-skills-20261215/ready01"
    replay = Recorded(folder)
    c = replay.c
    ws = native.Executor.opening(c, 1)
    tools = ActionTools(ws, execute=ws.execute)
    sent = native.inputs(ws, tools, True)
    require(canonical(sent) == canonical(read_json(folder / "input.json")), "release input")
    turns, _ = verify_model(folder, sent["frames"])
    for record, turn in zip(records(folder, "calls"), turns[:-1], strict=True):
        if ws.phase == "released":
            break
        replay.reply = turn
        (call,) = turn["output"]
        require(
            record["tool"] == call["name"] and record["arguments"] == json.loads(call["arguments"]),
            "release attribution",
        )
        result = tools.invoke(record["tool"], record["arguments"])
        require(canonical(result) == canonical(record["result"]), "release mismatch")
    require(ws.phase == "released" and c.step == 321 and ws.held.item == "hammer", "unexpected handoff")

    def offline(rev, arm, poses):
        c.check(rev)
        return solve(arm, poses, c.fast.observe()["state"][arm + "_arm_joint_state"])

    def forbidden(*args, **kwargs):
        raise AssertionError("no execution in comparison")

    c.preview = offline
    c.send_action = forbidden
    return ws


def skill_control(ws, history, goal):
    start = ws.c.step
    memory = Session(ws, freeze(history, "on"))
    tools = ActionTools(ws, memory=memory)
    catalog = tools.invoke("recall", dict(item="hammer", purpose="withdraw"))
    require(catalog["ok"] and len(catalog["skills"]) == 1, "only one tested portable route expected")
    spec = catalog["skills"][0]
    entry = tools.invoke("read_skill", dict(name=spec["name"]))
    require(entry["ok"] and entry["mode"] == "memory" and entry["version"] == spec["version"], "skill lookup")
    result = {}
    for name in ["direct", "raise_then_shift", spec["name"]]:
        trial = tools.invoke(
            "preview_actions",
            dict(actions=[dict(op="withdraw", arm="right"), dict(op="move", arm="left", skill=name, goal=goal)]),
        )
        result[name] = dict(
            passed=trial["ok"],
            reason=trial.get("reason"),
            steps=trial.get("steps"),
            parts=trial.get("detail", {}).get("parts"),
            gap_mm=trial.get("detail", {}).get("gaps_mm", {}).get("hammer", {}).get("box"),
            commands_sha256=trial.get("commands_sha256"),
        )
    require(ws.c.actions_sent == ws.c.step == start and "execute_preview" not in tools.tools, "read-only test")
    return dict(
        snapshot_step=start,
        origin="host comparison",
        issued=0,
        catalog=spec,
        start=ws.observe()["hands"]["left"]["tcp_mm"],
        goal=goal,
        variants=result,
    )


def check_recipes(data):
    # Use the two archived targets exactly as they were proposed. No search to increase acceptance.
    source = pinned("action-skills-20261215")
    edit = source["edit"]
    trial = next(x for x in edit["tool_calls"][-1]["arguments"]["actions"] if x["op"] == "move")
    first = skill_control(frozen_scene(), data, trial["goal"])
    key = first["catalog"]["name"]
    require(
        first["variants"][key]["commands_sha256"]
        == edit["same_goal_controls"]["cases"]["edited"]["commands_sha256"],
        "skill did not round-trip",
    )
    reference = source["native"][1]["tool_sequence"][-2]
    goal = next(x for x in reference["arguments"]["actions"] if x["op"] == "move")["points"][-1]
    second = skill_control(second_handoff(), data, goal)
    require(first["start"] != second["start"] and first["goal"] != second["goal"], "duplicate condition")
    return [first, second]


RELEASE_GOAL = """你在一次 X5 装箱任务的历史松箱时刻。只有当前头图、左腕、右腕和这个时刻的实测状态，没有未来观测。为了后续装箱，希望持物靠近箱口，同时留在外面，锤柄尽量沿箱子长边，两手都能继续操作。夹爪闭合轴与锤柄垂直。保持夹持，避开翻盖，保留箱沿视野。高效利用本次交接，自己选择方法、顺序、是否并行和目标。不要为了使用工具而增加动作。
只允许离线预演。不能确认时可选择保守方案或停止。给出最新认可预演的 plan_id，返回 ready。否则返回 hold 和空 plan_id。最多8次工具调用，每次一个。中文说明选择、可核实的依据和局限。"""


def release_setup(seed, frozen, report=None):
    prior = pinned("action-skills-20261215")["native"][1]["hashes"]["actions.jsonl"]
    require(
        seed == 2 and all(r["evidence"]["identity"] != prior for r in frozen["snapshot"]["records"]),
        "same trial in memory",
    )
    ws = second_handoff()
    memory = Session(ws, frozen)
    tools = ActionTools(ws, memory=memory, report=report)
    sent = memory_inputs(
        ws,
        tools,
        memory,
        instructions=RELEASE_GOAL,
        schema=SCHEMA,
        model=native.MODEL,
        effort=native.DEFAULT_EFFORT,
    )
    return ws, memory, tools, sent


def request_release(out, directory, key):
    data = Book(directory).snapshot()
    prior = pinned("action-skills-20261215")["native"][1]["hashes"]["actions.jsonl"]
    data["records"] = [r for r in data["records"] if r["evidence"]["identity"] != prior]
    require(not data["skipped"], "unexpected invalid records")
    collect(out, 2, freeze(data, "on"), key, setup=release_setup)


def release_check(out):
    result = replay(out, setup=release_setup)
    chosen = result["chosen"]
    result["selected_parts"] = []
    if chosen:
        record = next(r for r in records(out, "calls") if r["result"].get("plan_id") == chosen["id"])
        detail = record["result"]["detail"]
        result["selected_parts"] = detail["parts"]
        result["min_hammer_to_box_mm"] = detail["gaps_mm"]["hammer"]["box"]
    result["reused_skill"] = any(p.get("mode") == "memory" for p in result["selected_parts"])
    return result


def case_summary(row):
    """Keep the original decision and all attempts, distinguishing proposals from sent commands."""
    return {k: v for k, v in row.items() if k != "provided"} | dict(visible_ids=[x["id"] for x in row["provided"]])


def evaluate(base):
    trials = paired(base)
    native_dir = base / "native0"
    before = restore(native_dir / "memory.json")
    require(
        before["mode"] == "on" and {r["seed"] for r in before["snapshot"]["records"]} == {2},
        "unexpected native history",
    )
    require(
        all(row["memory_sha256"] == before["sha256"] for row in trials if row["mode"] == "on"),
        "different initial memories",
    )
    with TemporaryDirectory() as directory:
        imported, snapshot = bootstrap(directory)
        require(canonical(snapshot) == canonical(before["snapshot"]), "source episodes changed")
        require(bootstrap(directory)[0] == 0, "duplicate history")
        run = finish_episode(native_dir, directory)
        require(run["source_snapshot"] == before["sha256"] and run["seed"] == 0, "old pending episode")
        after = Book(directory).snapshot()
        require(len(after["records"]) == len(snapshot["records"]) + 1 and not after["skipped"], "bad update")
        fresh = next(r for r in after["records"] if r["seed"] == 0)
        require(not Book(directory).append(fresh), "duplicate writeback")
        key = fresh["evidence"]["identity"][:12] + "-"
        updated = restore(base / "s1-after" / "memory.json")
        require(canonical(updated["snapshot"]) == canonical(after), "updated memory not delivered")
        follow = replay(base / "s1-after")
        require(
            follow["seed"] == 1
            and follow["source_seeds"] == [0, 2]
            and follow["control_sha256"] == trials[-1]["control_sha256"],
            "new seed contaminated",
        )
        seen = [v for v in follow["provided"] if v["id"].startswith(key)]
        require(seen, "new memory absent from the follow-up")
        cited = sorted(
            {v for call in follow["sequence"] for v in call.get("checked_refs", []) if v.startswith(key)}
        )
        reviews = read_json(base / "s1-after" / "input.json")["context"]["memory"].get("unverified_reviews", [])
        counts = Counter(entry["kind"] for r in after["records"] for entry in r["facts"])
        print("Verified memory growth", imported, len(after["records"]), flush=True)
        update = dict(
            initial=imported,
            after=len(after["records"]),
            histogram=dict(sorted(counts.items())),
            before_sha256=before["sha256"],
            after_sha256=updated["sha256"],
            added=fresh,
            next_input=seen,
            next_unverified=reviews,
            referenced_after_update=cited,
        )
        source = pinned("action-skills-20261215")["native"][1]["hashes"]["actions.jsonl"]
        expected = deepcopy(after)
        expected["records"] = [x for x in expected["records"] if x["evidence"]["identity"] != source]
        require(
            canonical(restore(base / "release" / "memory.json")["snapshot"]) == canonical(expected),
            "future release leak",
        )
        release = release_check(base / "release")
        checks = check_recipes(expected)
        print("Verified release and recipe checks", flush=True)
        return dict(
            scope="Four independent offline opening proposals, one bounded live simulator episode, one post-update and one release probe. No autonomous four-item score.",
            demonstrations=[r for r in snapshot["records"] if r["origin"] == "demonstration"],
            topics=recall(snapshot, limit=24),
            pairs=[case_summary(r) for r in trials],
            native=run,
            update=update,
            after_update=case_summary(follow),
            skill_controls=checks,
            release=case_summary(release),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE / "console-logs/memory-20261215")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request-release", action="store_true")
    mode.add_argument("--out", type=Path)
    parser.add_argument("--memory-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--api-key-file", type=Path, default=Path(".env.local"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.request_release:
        secret = load_api_key(args.api_key_file)
        require(secret, "missing configured planner")
        request_release(args.base / "release", args.memory_dir, secret)
    else:
        audit = evaluate(args.base)
        output = (json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        if args.out.exists():
            require(args.out.read_bytes() == output, "existing published result differs")
        else:
            with args.out.open("xb") as dest:
                dest.write(output)
        print("Verified all trials", fingerprint(audit), flush=True)
