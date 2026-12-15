"""Summarize verified X5 full-task trials. Raw images and commands stay in the local archive."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

from action_memory import restore
from check_native_actions import evidence_hashes, records
from check_native_opening import sha
from check_native_withdraw import official_result
from check_packing import audit, score_points
from native_opening import require
from robodojo_experience import fingerprint
from withdraw_proposal import read


def cited_sources(snapshot, segments):
    """Resolve references from executed plans against the exact pre-run memory, never today's book."""
    used = {ident for segment in segments for ident in segment["references"]}
    out = {}
    for record in snapshot["records"]:
        src = record["evidence"]["identity"]
        for idx, entry in enumerate(record["facts"], 1):
            key = f"{src[:12]}-{idx}"
            if key not in used:
                continue
            require(key not in out, "ambiguous source identity")
            out[key] = dict(
                label=record["label"],
                seed=record["seed"],
                layout=record["layout"],
                origin=record["origin"],
                trace_sha256=src,
                **{k: entry[k] for k in ("kind", "item", "topic", "text")},
            )
    require(set(out) == used, "missing reference in frozen memory")
    return out


def terminal_evidence(run, segments):
    """A server stop is not an exact home readback. Keep both results, including the unused tail."""
    result = run["official"]
    home = run["outcome"]["home_error"]
    stop = run.get("stop") or {}
    success = result["success"] and score_points(result) == 100
    done = {e["item"] for e in run["contacts"] if e["kind"] == "released"}
    expected = {"hammer", "car", "electric_toothbrush", "shoe"}
    if success:
        require(done == expected and not run["outcome"]["held"], "missing release at official success")
        require(all(home[a]["open"] for a in ("left", "right")), "terminal gripper not open")
    early = bool(success and stop.get("error_type") == "Superseded")
    unused = 0
    if early:
        require(segments and segments[-1]["last"] == run["checked_actions"], "terminal command mismatch")
        unused = segments[-1]["planned"] - segments[-1]["executed"]
    precise = all(
        e["open"] and e["max_joint_rad"] <= 0.02 and e["mm"] <= 4 and e["angle_deg"] <= 2.5 for e in home.values()
    )
    return dict(
        official_success=success,
        terminated_by_success_during_execution=early,
        unissued_final_steps=unused,
        precise_home=precise,
    )


def checked(folder, *, recheck=False):
    evidence = folder / "verified-run.json"
    r = read(evidence)
    if recheck:
        require(fingerprint(audit(folder)) == fingerprint(r), "changed replay: " + folder.name)
    hashes = evidence_hashes(folder)
    (desktop,) = folder.glob("desktop-*.log")
    hashes[desktop.name] = sha(desktop)
    n = r["checked_actions"]
    require(hashes == r["hashes"] and official_result(folder, n) == r["official"], "audit source changed")
    actions = records(folder, "actions")
    require(len(actions) == n and [x["step"] for x in actions] == list(range(n)), "command coverage")
    traces = Counter(a["plan_id"] for a in actions)
    plans = {}
    segments = []
    seq = r["tool_sequence"]
    seen = {v["id"] for v in r["memory"]["entries"]}
    for call, row in enumerate(seq, 1):
        if row["tool"] == "recall":
            seen.update(row.get("returned_ids", []))
        if row["tool"] == "preview_actions" and row["ok"]:
            plans[row["plan_id"]] = (call, row)
        if row["tool"] != "execute_preview" or row["step"] == row["start"]:
            continue
        pid = row["arguments"]["plan_id"]
        pc, proposal = plans.pop(pid)
        count = traces.pop(pid)
        require(
            count == row["step"] - row["start"]
            and proposal["step"] == row["start"]
            and all(x["plan_id"] == pid for x in actions[row["start"] : row["step"]])
            and count <= proposal["steps"]
            and (not row["ok"] or count == proposal["steps"]),
            "issued steps differ from selected preview",
        )
        cited = proposal["arguments"].get("experience_ids", [])
        require(set(cited) <= seen, "cited a hidden experience")
        segments.append(
            dict(
                preview_call=pc,
                execution_call=call,
                plan_id=pid,
                selected=proposal["arguments"]["actions"],
                references=cited,
                first=row["start"] + 1,
                last=row["step"],
                planned=proposal["steps"],
                executed=count,
                completed=row["ok"],
                command_hash=proposal["commands_sha256"],
            )
        )
    require(not traces and n == sum(x["executed"] for x in segments), "unattributed action")
    resolved = restore(folder / "memory.json")
    require(resolved["sha256"] == r["source_snapshot"], "wrong experience snapshot")
    return dict(
        run=folder.name,
        task=read(folder / "task.json"),
        audit_sha256=sha(evidence),
        hashes=r["hashes"],
        source_snapshot=r["source_snapshot"],
        official=r["official"],
        score_out_of_100=score_points(r["official"]),
        checked_steps=n,
        finish=r["outcome"],
        terminal_check=terminal_evidence(r, segments),
        calls=dict(Counter(s["tool"] for s in seq)),
        model=r["model"],
        effort=r["effort"],
        planning_seconds=r["planning_seconds"],
        elapsed_seconds=r["elapsed_seconds"],
        source_count=len(resolved["snapshot"]["records"]),
        visible_references=sorted(seen),
        cited_in_executed_plans=cited_sources(resolved["snapshot"], segments),
        network_errors=[
            dict(request=e["n"], attempt=e["attempt"], reason=e["error"]) for e in records(folder, "errors")
        ],
        ik_requests=r["ik"],
        segments=segments,
        rejected=[
            dict(call=i, actions=x["arguments"].get("actions"), reason=x["reason"])
            for i, x in enumerate(seq, 1)
            if not x["ok"] and x["tool"] == "preview_actions"
        ],
        feedback=r["evidence_counts"],
        contacts=r["contacts"],
        grip=r["grip"],
        both_lifted=r["dual_lifted_checks"],
        both_tcp_over_half_mm=r["simultaneous_tcp_gt_0_5mm"],
        residual_gaps_mm=r["minimum_mm"],
        stop=r["stop"],
        planner_decision=r["planner_decision"],
    )


def build(base, recheck=False):
    dirs = sorted(p for p in base.glob("live*") if p.is_dir() and (p / "task.json").exists())
    require(dirs, "no trials")
    rows = []
    for directory in dirs:
        row = checked(directory, recheck=recheck)
        print(row["run"], row["checked_steps"], row["official"], flush=True)
        rows.append(row)
    inputs = read(dirs[-1] / "input.json")
    totals = Counter()
    for r in rows:
        for key in ("requests", "input_tokens", "cached_input_tokens", "output_tokens"):
            totals[key] += r["model"][key]
        totals["checked_steps"] += r["checked_steps"]
        totals["network_errors"] += len(r["network_errors"])
        totals["planning_seconds"] += r["planning_seconds"]
        totals["elapsed_seconds"] += r["elapsed_seconds"]
    for key in ("planning_seconds", "elapsed_seconds"):
        totals[key] = round(totals[key], 3)
    fixture = read(base / "fixture.json")
    require(fixture["physical_actions"] == 0 and fixture["official"] is None, "mixed scoring")
    return dict(
        scope="Development episodes on one known layout. No held-out claim or leaderboard submission.",
        planner=dict(goal=inputs["instructions"], model=inputs["model"], effort=inputs["effort"]),
        boundaries=[
            "Manual initial outlines and semantic endpoints, measured X5 priors and optional memory.",
            "The model chose the actions and executed previews. Host code computes the low-level paths and vetoes.",
            "A recorded gripper opening is not an official per-item credit.",
            "Token counts cover recorded replies. Transport failures have unknown usage. No billing inference.",
            "A cited source indicates an explicit reference. This alone does not establish a causal advantage.",
            "Separate changes and repeated trials on a known layout prevent a success-rate estimate.",
        ],
        totals=totals,
        runs=rows,
        offline_fixture=fixture,
        signal_checks=read(base / "signals.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument(
        "--recheck", action="store_true", help="Replay every physical response against the frozen session."
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = build(args.base, args.recheck)
    args.out.write_bytes((json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    print(dict(data["totals"]))
