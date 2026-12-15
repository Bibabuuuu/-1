"""Check a model-directed X5 episode, including interrupted tool calls. No network or control."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from action_memory import restore
from action_execution import guard_command
from robodojo_console import Superseded
from check_native_actions import Recorded, records, evidence_hashes
from check_native_opening import sha, stamp, verify_model
from check_native_withdraw import official_result
from native_opening import MODEL, DEFAULT_EFFORT, digest as image_hash
from offline_carry import digest
from pack_session import session, PackingPlanner, PACKING_REVISION
from pack_experience import interrupted_contacts, release_details
from robodojo_experience import Book, atomic, fingerprint
from withdraw_proposal import read, require, tcp


def decisions(folder, frames):
    """A stopped run need not have a final message. Do not synthesize a model decision."""
    if (folder / "answer.json").exists():
        require(not records(folder, "stop"), "ambiguous terminal status")
        turns, answer = verify_model(folder, frames)
        return turns[:-1], turns[-1], answer, read(folder / "answer.json")["stats"]
    turns = records(folder, "responses")
    require(turns and len(records(folder, "stop")) == 1, "neither a terminal decision nor a traceable stop")
    for i, t in enumerate(turns, 1):
        require(
            t["n"] == i
            and t["requested"] == t["model"] == MODEL
            and t["effort"] == t["returned_effort"] == DEFAULT_EFFORT
            and len(t["output"]) == 1
            and t["output"][0]["status"] == "completed",
            "unexpected model response",
        )
    totals = dict(model=MODEL, requests=len(turns))
    for key in ("input_tokens", "output_tokens"):
        totals[key] = sum(t["usage"][key] for t in turns)
    totals["cached_input_tokens"] = sum(t["usage"]["input_tokens_details"]["cached_tokens"] for t in turns)
    return turns, None, None, totals


def entry(name, args, at, step, res, holds):
    data = dict(tool=name, arguments=args, start=at, step=step, ok=res["ok"])
    if not res["ok"]:
        data.update(reason=res["reason"])
    elif name == "preview_actions":
        data.update(
            plan_id=res["plan_id"],
            steps=res["steps"],
            commands_sha256=res["commands_sha256"],
            parts=res["detail"].get("parts", []),
            loads=holds,
        )
        if len(holds) == 1:
            side, item = next(iter(holds.items()))
            data.update(load_arm=side, load=item)
    elif name == "recall":
        data.update(returned_ids=[e["id"] for e in res["entries"]])
    return data


def evidence_summary(r):
    """Count only simultaneous checks on two distinct, already lifted payloads."""
    events = []
    hand = {}
    lifted = set()
    hands_at = {}
    pairs = []
    grips = {}
    minimum = {}
    for e in r.evidence:
        kind = e["kind"]
        k = e["step"]
        if kind in ("closed", "lifted", "released"):
            events.append({a: b for a, b in e.items() if a not in ("t", "monotonic_ns")})
            side, item = e["arm"], e["item"]
            if kind == "closed":
                require(side not in hand and item not in hand.values(), "overlapping possession")
                hand[side] = item
            else:
                require(hand[side] == item, "unowned contact")
                if kind == "lifted":
                    lifted.add(side)
                else:
                    lifted.remove(side)
                    del hand[side]
        if kind == "grip":
            side = e["arm"]
            item = hand[side]
            require(e.get("item", item) == item, "wrong wrist identity")
            hands_at.setdefault(k, set()).add(side)
            grips.setdefault(item, []).append(e)
        if kind in ("sweep", "pack_sweep"):
            if len(lifted) == 2 and len(hands_at.get(k, ())) == 2:
                pairs.append(k)
            for obj, dist in e["gaps_mm"].items():
                if isinstance(dist, dict):
                    dist = min(dist.values())
                minimum[obj] = min(dist, minimum.get(obj, dist))
    widths = {}
    for obj, items in grips.items():
        widths[obj] = dict(
            first=items[0]["step"],
            last=items[-1]["step"],
            samples=len(items),
            width_mm=[round(f(e["width_mm"] for e in items), 4) for f in (min, max)],
            p90_px_max=max(e["p90_px"] for e in items),
        )
    motion = [np.array([tcp(x["state"][a + "_ee_pose"]) for x in r.states]) for a in ("left", "right")]
    both = np.minimum(*[np.linalg.norm(np.diff(m, axis=0), axis=1) * 1000 for m in motion]) > 0.5
    return dict(
        contacts=events,
        grip=widths,
        dual_lifted_checks=pairs,
        simultaneous_tcp_gt_0_5mm=int(both.sum()),
        minimum_mm=minimum,
        evidence_counts=dict(Counter(e["kind"] for e in r.evidence)),
    )


class CheckedReplay(Recorded):
    """Some official episodes terminate inside the final retreat to home."""

    terminal_step = None

    def action(self, rev, **kwargs):
        if self.c.step == self.terminal_step:
            # The command must have been permitted, but the receiver never polled for it.
            # Do not count, fabricate or advance a single additional state.
            guard_command(self.c, rev, **kwargs)
            raise Superseded()
        return super().action(rev, **kwargs)


def audit(folder):
    r = CheckedReplay(folder)
    c = r.c
    frozen = restore(folder / "memory.json")
    task = read(folder / "task.json")
    c.enlarged_vote = task.pop("enlarged_vote", False)
    c.inner_face = task.pop("inner_face", False)
    c.packing_revision = task.pop("packing_revision", 1)
    require(
        type(c.packing_revision) is int and 1 <= c.packing_revision <= PACKING_REVISION, "unknown packing revision"
    )
    require(type(c.inner_face) is bool, "invalid source calibration")
    require(
        type(c.enlarged_vote) is bool and task == dict(seed=c.seed, layout=0, mode="packing"), "unexpected X5 task"
    )
    ws, tools, data = session(c, 1, frozen)
    require(digest(data) == digest(read(folder / "input.json")), "changed context, memory or instructions")
    frames = data["frames"]
    turns, terminal, answer, stats = decisions(folder, frames)
    calls = records(folder, "calls")
    end = read(folder / "end.json")
    n = len(r.actions)
    require(
        n == end["step"] == end["issued"] == len(r.states) - 1
        and n <= 1300
        and end["seed"] == c.seed
        and end["layout"] == 0
        and end["ik"] == len(r.ik),
        "inconsistent control count",
    )
    official = official_result(folder, n)
    stops = records(folder, "stop")
    stop = stops[0] if stops else None
    require(
        len(turns) <= PackingPlanner.max_requests - 1
        and (len(turns) == len(calls) or stop and len(turns) == len(calls) + 1),
        "unrecorded model decisions",
    )
    if stop:
        require(stop["step"] == n, "stop at wrong step")
        if stop["error_type"] == "Superseded":
            require(official["success"] or n == 1300, "early loss of control is not normal completion")
            r.terminal_step = n
    sequence = []
    for i, turn in enumerate(turns):
        r.reply = turn
        (call,) = turn["output"]
        name, args = call["name"], json.loads(call["arguments"])
        require(
            call["type"] == "function_call" and name in PackingPlanner.allowed and turn["new_images"] == frames,
            "unexpected tool or images",
        )
        at = c.step
        holds = {a: h.item for a, h in c.held_objects.items()}
        if i == len(calls):
            require(
                stop and name == "execute_preview" and ws.ticket and args == dict(plan_id=ws.ticket.token),
                "unattributed interruption",
            )
            try:
                tools.invoke(name, args)
            except (ValueError, RuntimeError, TypeError, OverflowError, Superseded) as exc:
                require(
                    type(exc).__name__ == stop["error_type"] and str(exc) == stop["error"] and ws.halted,
                    f"unexpected stop at {c.step}: {exc}",
                )
            else:
                raise ValueError("stop not reproduced")
            sequence.append(entry(name, args, at, c.step, dict(ok=False, reason=stop["error"]), holds))
            break
        row = calls[i]
        later = turns[i + 1] if i + 1 < len(turns) else terminal or stop
        require(
            row["tool"] == name
            and digest(row["arguments"]) == digest(args)
            and row["start"] == at
            and stamp(turn) <= stamp(row) <= stamp(later),
            "unexpected tool attribution",
        )
        res = tools.invoke(name, args)
        require(
            digest(res) == digest(row["result"]) and row["step"] == c.step,
            f"tool {i + 1} {name} differed at {at}: {str(res)[:150]}",
        )
        if at != c.step:
            require(name == "execute_preview" and stamp(r.states[c.step]) <= stamp(row), "silent execution")
        frames = [image_hash(f) for f in c.frames] if at != c.step or name == "observe" else []
        require(frames == row["frames"], "image feedback mismatch")
        sequence.append(entry(name, args, at, c.step, res, holds))
    require(
        (terminal is None or frames == terminal["new_images"])
        and c.step == n
        and c.ik_count == len(r.ik)
        and r.tick == len(r.evidence),
        "incomplete replay",
    )
    outcome = ws.outcome()
    require(
        digest(outcome) == digest(read(folder / "outcome.json"))
        and end["completed"] == bool(answer and answer["decision"] == "done" and outcome["reached"]),
        "terminal mismatch",
    )
    hashes = evidence_hashes(folder)
    for artifact in folder.glob("desktop-*.log"):
        hashes[artifact.name] = sha(artifact)
    return dict(
        run=folder.name,
        seed=c.seed,
        layout=0,
        checked_actions=n,
        workspace_steps=c.step,
        ik=c.ik_count,
        model=stats,
        effort=data["effort"],
        official=official,
        planning_seconds=round(sum(t["seconds"] for t in turns + ([terminal] if terminal else [])), 3),
        elapsed_seconds=end["seconds"],
        source_snapshot=frozen["sha256"],
        memory=data["context"]["memory"],
        planner_decision=answer,
        outcome=outcome,
        stop=stop,
        tool_sequence=sequence,
        **evidence_summary(r),
        hashes=hashes,
    )


def score_points(official):
    """Desktop RUA_RESULT stores a fraction, unlike the UI's 100-point display."""
    value = official["score"]
    require(type(value) in (float, int) and 0 <= value <= 1, "expected the raw X5 score fraction")
    require(type(official.get("success")) is bool, "missing task success flag")
    return 100 * value


def summarize(run, initial, previous):
    """Store measured contacts, relative grasp choices and official scope, never executable coordinates."""
    from experience_update import cited_previews, reflect, skill_outcomes, wall_fact, rejection
    from robodojo_experience import SUBJECTS, episode, fact

    seq = run["tool_sequence"]
    n = run["checked_actions"]
    points = score_points(run["official"])
    complete = run["official"]["success"] and points == 100
    actions = {s["plan_id"]: s for s in seq if s["tool"] == "preview_actions" and s["ok"]}
    facts = []
    wall = None
    events = run["contacts"]
    lifted = {(e["item"], e["arm"]): e for e in events if e["kind"] == "lifted"}
    released = {(e["item"], e["arm"]): e for e in events if e["kind"] == "released"}
    for i, x in enumerate(seq, 1):
        if x["tool"] == "preview_actions" and not x["ok"]:
            attempts = x["arguments"].get("actions")
            if type(attempts) is list and len(attempts) == 1 and type(attempts[0]) is dict:
                a = attempts[0]
                if a.get("op") in ("pick", "box_lift") and type(a.get("item", "box")) is str:
                    note = rejection(a, x["reason"], i)
                    if note:
                        facts.append(note)
        if x["tool"] != "execute_preview" or (not x["ok"] and x["start"] == x["step"]):
            continue
        plan = actions[x["arguments"]["plan_id"]]
        for a in plan["arguments"]["actions"]:
            op = a["op"]
            side = a.get("arm")
            if op == "box_lift":
                wall = a, initial if wall is None else None, bool(plan["loads"])
            if op in ("box_lift", "carry_box", "withdraw") and not x["ok"] and wall and wall[1]:
                note = wall_fact(wall[0], wall[1], "halted", held=wall[2])
                note["evidence"].update(step=x["step"], operation=op)
                if "箱口" in x["reason"] and "角点偏移" in x["reason"]:
                    note["text"] += "箱口复测角点偏移超出预留，禁止直接沿用该路径。不能单凭本次测量归因于夹点。"
                facts.append(note)
            if op == "withdraw" and x["ok"] and wall and wall[1]:
                facts.append(wall_fact(wall[0], wall[1], "executed", held=wall[2]))
            if op not in ("place", "pick"):
                continue
            part = next(p for p in plan["parts"] if p["arm"] == side)
            item = part["item"]
            subject = SUBJECTS[item]
            event = (lifted if op == "pick" else released).get((item, side))
            if event and x["start"] < event["step"] <= x["step"]:
                if op == "pick":
                    grip = run["grip"][item]
                    frac = a.get("fraction")
                    rel = f"沿前端向后 {frac:.0%} 处" if frac is not None else "根据图像选择抓点"
                    lo, hi = grip["width_mm"]
                    facts.append(
                        fact(
                            "executed",
                            item,
                            "pick",
                            "handle",
                            f"{subject}{rel}，进近倾角 {part['tilt_deg']:g}°。试抬 {event['dz_mm']:.1f} mm 后通过核对。"
                            f"本段及后续有效夹持回读 {lo:.2f}–{hi:.2f} mm。需复核局部形状和腕图。",
                            evidence=dict(event=event, grip=grip, fraction=frac, tilt_deg=part["tilt_deg"]),
                        )
                    )
                else:
                    note = "本局四件全部得分。" if complete else "仅确认张爪，不单独推断落位或得分。"
                    facts.append(
                        fact(
                            "executed",
                            item,
                            "packing",
                            "release",
                            f"{subject}按箱口相对偏移 {part['offset_mm']} mm 预演，俯仰 {part['pitch_deg']:g}°，"
                            f"侧倾 {part['lean_deg']:g}°，回读确认张爪。{note}核对当前箱内可用空间。",
                            tags=["held"],
                            evidence=dict(
                                step=event["step"],
                                width_mm=event["width_mm"],
                                offset_mm=part["offset_mm"],
                                pitch_deg=part["pitch_deg"],
                                lean_deg=part["lean_deg"],
                            ),
                        )
                    )
            elif not x["ok"] and len(plan["parts"]) == 1:
                facts.append(
                    fact(
                        "halted",
                        item,
                        "pick" if op == "pick" else "packing",
                        "interrupted",
                        f"{subject}本段执行中止，未获得完整接触交接证据。保留预演与实际执行差异，不能据此断言失败原因。",
                        evidence=dict(step=x["step"], call=i),
                    )
                )
    facts.extend(interrupted_contacts(run))
    if run["dual_lifted_checks"]:
        facts.append(
            fact(
                "executed",
                "all",
                "packing",
                "two_loads",
                f"两手各完成试抬后，有 {len(run['dual_lifted_checks'])} 步同时核对两侧夹持回读。"
                "需要分别检查两件物品、双臂和箱盖的间隙。",
            )
        )
    if complete:
        paired = []
        for call in seq:
            if call["tool"] != "execute_preview" or not call["ok"]:
                continue
            parts = actions[call["arguments"]["plan_id"]]["parts"]
            if {p.get("op") for p in parts} != {"pick", "place"}:
                continue
            start = max(p["delay"] for p in parts)
            end = min(p["steps"] + p["delay"] for p in parts)
            if start < end:
                paired.append(dict(first=call["start"] + start + 1, last=call["start"] + end))
        observation = f"其中 {len(paired)} 段曾把一臂放物与另一臂取物交错执行。" if paired else ""
        facts.append(
            fact(
                "executed",
                "all",
                "packing",
                "whole_task",
                f"一次自主四件装箱获得官方满分，执行 {n} 步。{observation}按当前摆放重新选择手臂、次序和落点。",
                evidence=dict(paired_segments=paired, official_success=True),
            )
        )
        # Keep the verified full-task episode useful even without its local frame archive.
        release_details({"facts": facts}, run)
    if not facts:
        facts.append(fact("diagnostic", "all", "packing", "partial", "未取得可迁移的终态证据。"))
    ref = dict(
        identity=run["hashes"]["actions.jsonl" if n else "responses.jsonl"],
        audit_sha256=fingerprint(run),
        artifact=run["run"] + "/verified-run.json",
        source_snapshot=run["source_snapshot"],
        steps=n,
        official_score=run["official"]["score"],
        subtask_reached=complete,
        packing_sources_before=len(previous),
        cited_previews=cited_previews(seq, run["memory"]["entries"]),
    )
    return episode(
        "自主装箱 " + run["run"],
        run["seed"],
        run["layout"],
        "planner",
        ref,
        facts,
        skills=skill_outcomes(seq, previous),
        review=reflect(run["planner_decision"] or {}, seq),
    )


def persist_episode(book, record, run):
    """Keep the original reduction when only the missing arm of an interrupted pair was added.

    packing_view adds this evidence to a copy at retrieval time. Book.append still
    rejects every unrelated change, even when the command identity matches.
    """
    extra = interrupted_contacts(run)
    if extra:
        identity = record["evidence"]["identity"]
        before = next((v for v in book.snapshot()["records"] if v["evidence"]["identity"] == identity), None)
        if before is not None:
            legacy = dict(record, facts=[fact for fact in record["facts"] if fact not in extra])
            if before == legacy and before["evidence"]["audit_sha256"] == fingerprint(run):
                return book.append(before)
    return book.append(record)


def finish(folder, directory=None):
    frozen = restore(folder / "memory.json")
    result = audit(folder)
    file = folder / "verified-run.json"
    if file.exists():
        require(fingerprint(read(file)) == fingerprint(result), "conflicting audit")
    else:
        atomic(file, (json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())
    print("verified", result["checked_actions"], "actions", result["official"], flush=True)
    if directory is not None and frozen["mode"] == "on":
        rim = read(folder / "input.json")["context"]["observation"]["box"]["box_rim_px"]
        record = summarize(result, rim, frozen["snapshot"]["records"])
        book = Book(directory)
        added = persist_episode(book, record, result)
        snapshot = book.render()
        print("learned", added, "episodes", len(snapshot["records"]), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write-memory", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    finish(args.folder, args.write_memory)
