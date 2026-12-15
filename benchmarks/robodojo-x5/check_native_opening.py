"""Audit native opening experiments from the captured model, IK and controller data.
No model request, simulation or access to hidden object poses is needed.
"""

import argparse
import json
from pathlib import Path
import re

import cv2
import numpy as np

from check_box_move import snapshot
from check_native_box_trial import check, read, rows, settled_rim, sha
from native_opening import (
    ASSETS,
    BASE,
    DEFAULT_EFFORT,
    MODEL,
    NEXT,
    PROMPT,
    REVIEW,
    box,
    check_start,
    check_stationary,
    load_choice,
    pick,
    stationary_items,
    wall_memory,
)


def stamp(row):
    return row["monotonic_ns"]


def elapsed(a, b):
    return round((stamp(b) - stamp(a)) / 1e9, 3)


def verify_model(path, frames):
    turns = rows(path / "responses.jsonl")
    answer = read(path / "answer.json")
    stats = answer["stats"]
    for i, turn in enumerate(turns):
        check(
            turn["n"] == i + 1
            and turn["requested"] == turn["model"] == MODEL
            and turn["effort"] == turn["returned_effort"] == DEFAULT_EFFORT
            and len(turn["output"]) == 1
            and turn["output"][0]["status"] == "completed",
            "model settings",
        )
    check(turns[0]["new_images"] == frames, "model images")
    check(json.loads(turns[-1]["output"][0]["content"][0]["text"]) == answer["reply"], "final answer")
    check(
        stats["requests"] == len(turns)
        and stats["model"] == MODEL
        and all(stats[k] == sum(t["usage"][k] for t in turns) for k in ("input_tokens", "output_tokens"))
        and stats["cached_input_tokens"]
        == sum(t["usage"]["input_tokens_details"]["cached_tokens"] for t in turns),
        "usage",
    )
    return turns, answer["reply"]


def verify_actions(actions, states, start, plan, count):
    active, fixed = plan.arm.name, plan.fixed.name
    check(0 < count <= len(plan.commands), "action count")
    for i in range(count):
        k = start + i
        row = actions[k]
        check(stamp(states[k]) <= stamp(row) <= stamp(states[k + 1]), "clock sequence")
        check(
            row["step"] == k
            and row["plan_id"] == plan.token
            and row["action"]
            == {
                active + "_arm_joint_state": plan.joints[i].tolist(),
                active + "_ee_joint_state": [float(plan.commands[i])],
                fixed + "_arm_joint_state": plan.fixed.joints.tolist(),
                fixed + "_ee_joint_state": [plan.fixed.command],
            },
            "action not covered by preview",
        )
        obs = states[k + 1]
        measured = box.Arm.read(obs, active)
        still = box.Arm.read(obs, fixed)
        box.verify_pose(plan.fixed.pose, still.pose, 0.003, 0.025, "fixed")
        check(
            abs(still.width - plan.fixed.width) <= 0.0015
            and max(abs(still.joints - plan.fixed.joints)) <= 0.02
            and max(abs(measured.joints - plan.joints[i])) <= 0.12,
            "joint tracking",
        )
        final = i + 1 == len(plan.phases) or plan.phases[i] != plan.phases[i + 1]
        tolerance = 0.012 if isinstance(plan, pick.Hold) or plan.phases[i] == "approach" else 0.006
        box.verify_pose(
            plan.poses[i], measured.pose, 0.003 if final else tolerance, 0.04 if final else 0.09, "active"
        )
    return round(1000 * float(np.linalg.norm(measured.pose[:3] - plan.poses[count - 1, :3])), 3)


def verify_motion(folder, plan, name):
    saved = read(folder / (name + ".json"))
    check(
        plan.token == saved["token"]
        and plan.arm.name == saved["arm"]
        and all(
            np.array_equal(getattr(plan, key), saved[key]) for key in ("poses", "commands", "joints", "phases")
        ),
        "reconstruction mismatch",
    )


def check_feedback(folder, states, actions, at, proposal, accepted, images, plan):
    review = folder / "review"
    info = read(review / "input.json")
    context = info["context"]
    check(
        info["instructions"] == REVIEW
        and info["frames"] == images(at)
        and context["earlier_plan"] == proposal
        and context["current"]["preview"] == accepted["result"]
        and context["current"]["arguments"] == accepted["arguments"]
        and context["observation"]["robot_state"] == states[at]["state"],
        "handoff input",
    )
    turns, reply = verify_model(review, images(at))
    requests, calls = rows(folder / "requests.jsonl"), rows(folder / "calls.jsonl")
    cursor = at
    stage = "previewed"
    initiated = []
    for turn, req, call in zip(turns[:-1], requests, calls, strict=True):
        (msg,) = turn["output"]
        args = json.loads(msg["arguments"])
        k = call["step"]
        check(
            turn["new_images"] == images(cursor)
            and images(k) == call["frames"]
            and msg["name"] == req["tool"] == call["tool"]
            and req["arguments"] == call["arguments"] == args
            and cursor == call["start"] == req["step"]
            and call["result"]["robot_state"] == states[k]["state"]
            and stamp(turn) <= stamp(req) <= stamp(call),
            "unbound tool or images",
        )
        if msg["name"] == "execute_box_move":
            check(
                stage in ("previewed", "lifted")
                and args == dict(stage=stage, plan_id=plan.token)
                and cursor < k
                and all(stamp(req) <= stamp(a) <= stamp(call) for a in actions[cursor:k]),
                "motion without live authorization",
            )
            initiated.append(
                dict(
                    stage=stage, start=cursor, end=k, ok=call["result"]["ok"], reason=call["result"].get("reason")
                )
            )
            stage = call["result"].get("stage") if call["result"]["ok"] else "halted"
        else:
            check(msg["name"] in ("observe_scene", "measure_box_rim") and cursor == k, "unexpected command")
        cursor = k
    check(cursor == len(actions) and turns[-1]["new_images"] == images(cursor), "extra action")
    for call, turn in zip(calls, turns[1:], strict=True):
        check(stamp(call) <= stamp(turn), "feedback arrived after decision")
    return turns, reply, initiated


def audit(folder):
    states, actions, ik, stages, grip = [
        rows(folder / (key + ".jsonl")) for key in ("states", "actions", "ik", "stages", "grip")
    ]
    end, choice, inp = [read(folder / (key + ".json")) for key in ("end", "choice", "input")]
    frames = folder / "frames"
    n = len(actions)

    def images(k):
        return [sha(frames / f"{k:04d}-cam_{name}.jpg") for name in ("head", "left_wrist", "right_wrist")]

    def image(k):
        return cv2.imread(str(frames / f"{k:04d}-head.png"))[:, :, ::-1]

    check(
        n == end["step"] == end["issued"] == len(states) - 1
        and end["ik"] == len(ik)
        and end["seed"] == 2
        and end["layout"] == 0,
        "counts",
    )
    for k, s in enumerate(states):
        check(
            s["step"] == k
            and s["layout"] == 0
            and s["scene"] == 1
            and s["head_sha256"] == sha(frames / f"{k:04d}-head.png"),
            "frame sequence",
        )
    log = re.sub(r"\x1b\[[0-9;]*m", "", next(folder.glob("desktop-*.log")).read_text("utf8", errors="replace"))
    check(
        [int(x) for x in re.findall(r"env0 step: (\d+) / 1300", log)] == list(range(1, n + 1)), "desktop actions"
    )
    (official,) = [json.loads(x.split("\t", 1)[1]) for x in log.splitlines() if x.startswith("RUA_RESULT\t")]
    original = load_choice()
    check(choice == dict(**original, rgb_mae=check_start(original, image(0))), "opening choice")
    args = choice["arguments"]
    c, _ = snapshot(BASE / "console-logs", ASSETS, 2)
    obs = c.fast.observe()
    obs.update(state=states[0]["state"], rgb={"cam_head": image(0)})
    c.scene_version = c.revision = 1
    c.ik_count = 0

    def recorded(revision, arm, poses):
        row = ik[c.ik_count]
        c.ik_count += 1
        check(
            row["step"] == c.step
            and row["index"] == c.ik_count
            and row["arm"] == arm
            and np.array_equal(poses, row["poses"])
            and revision == 1,
            "official IK arguments",
        )
        return row["response"]

    c.preview = recorded
    preview = pick.preview(c, 1, **args)
    check(preview == read(folder / "preview.json"), "pick preview")
    h = c.hold
    verify_motion(folder, h, "hold_plan_1")
    at = len(h.commands)
    close = preview["steps"]["approach"] + preview["steps"]["close"]
    check(
        [x["stage"] for x in stages] == ["lifted", "transported"]
        and stages[-1]["step"] == at
        and end["hold"] == "transported"
        and stamp(ik[0]) <= stamp(actions[0]),
        "hold stages",
    )
    error = verify_actions(actions, states, 0, h, at)
    check(
        stages[0]["step"] == at - preview["steps"]["move_aside"]
        and all(x["plan_id"] == h.token and x["ok"] for x in stages),
        "pick ticket",
    )
    for stage in stages:
        for ev in stage["evidence"]:
            arm = box.Arm.read(states[ev["step"]], h.arm.name)
            check(
                ev["phase"] == h.phases[ev["step"] - 1]
                and abs(ev["width_mm"] - arm.width * 1000) < 0.001
                and abs(ev["wrist_dz_mm"] - (arm.pose[2] - h.prepared[0][2]) * 1000) < 0.001,
                "phase evidence",
            )
    guard = grip + (rows(folder / "fixed.jsonl") if n > at else [])
    check([x["step"] for x in guard] == list(range(close, n + 1)), "missing grip evidence")
    widths = [s["state"][h.arm.name + "_gripper_width_m"][0] * 1000 for s in states[close:]]
    low, high = pick.WIDTH_MM[h.item]
    for width, g in zip(widths, guard, strict=True):
        check(
            0 < g["matched"] <= g["corners"]
            and 0 <= g["median_px"] <= g["p90_px"]
            and low < width < high
            and abs(width - widths[0]) <= 1.5
            and g["median_px"] <= 5
            and g["p90_px"] <= 12
            and g["matched"] >= max(6, 0.4 * g["corners"]),
            "grip evidence",
        )
    for row in grip:
        i = row["step"]
        check(
            row["command"] == h.commands[i - 1]
            and row["phase"] == h.phases[i - 1]
            and row["width_mm"] == widths[i - close],
            "grip monitor does not match controller",
        )
    turns, proposal = verify_model(folder, inp["frames"])
    ctx = inp["context"]
    start = ctx["observation"]["step"]
    mode = read(folder / "mode.json") if (folder / "mode.json").exists() else {}
    history = mode.get("history", [])
    check(all(name.isdigit() and int(name) < int(folder.name) for name in history), "experience from future run")
    memory = wall_memory([folder.parent / name for name in history]) if history else None
    check(ctx.get("wall_experience") == memory, "unexpected wall memory")
    check(start == (0 if mode.get("overlap") else at), "preplan timing mode")
    check(
        len(turns) == 1
        and start in (0, at)
        and inp["frames"] == images(start)
        and ctx["observation"]["robot_state"] == states[start]["state"]
        and ctx["planned_pick"] == args
        and ctx["opening"] == choice["decision"]
        and ctx["box"] == preview["box"]
        and inp["instructions"] == PROMPT
        and inp["schema"] == NEXT,
        "preplan input",
    )
    (handoff,) = rows(folder / "handoff.jsonl")
    check(
        handoff["step"] == at and stamp(stages[-1]) <= stamp(handoff) and stamp(turns[0]) <= stamp(handoff),
        "early handoff",
    )
    out = dict(
        run=folder.name,
        opening_source=choice["source"],
        end=end,
        official=official,
        checked_actions=n,
        hold_steps=at,
        close_step=close,
        hold_final_error_mm=error,
        hold_checks=[ev for r in stages for ev in r["evidence"]],
        width_mm=[round(min(widths), 4), round(max(widths), 4)],
        grip_samples=len(guard),
        peak_median_px=max(g["median_px"] for g in guard),
        peak_p90_px=max(g["p90_px"] for g in guard),
        pick_preview=preview,
        proposal=proposal,
        planning_step=start,
        proposal_seconds=turns[0]["seconds"],
    )
    if memory:
        out["wall_experience"] = memory
    if (folder / "timing.jsonl").exists():
        ts = {r["event"]: r for r in rows(folder / "timing.jsonl")}
        begin, finish, ready, consume = [ts[k] for k in ("request_start", "response", "hold_ready", "consume")]
        check(
            stamp(begin) <= stamp(turns[0]) <= stamp(finish) <= stamp(consume) <= stamp(handoff)
            and stamp(states[at]) <= stamp(ready) <= stamp(consume)
            and ts["snapshot"]["step"] == start,
            "timing",
        )
        overlaps = [r["step"] for r in states[1 : at + 1] if stamp(begin) <= stamp(r) <= stamp(finish)]
        out.update(
            overlap_actions=len(overlaps),
            ready=ready["ready"],
            response_lead_s=elapsed(finish, ready),
            wait_at_hold_s=elapsed(ready, consume),
            pick_motion_s=elapsed(actions[0], states[at]),
        )
    else:
        check(start == n == at and not end["completed"], "serial control")
        out.update(overlap_actions=0, stop=read(folder / "stop.jsonl")["error"])
    if (folder / "candidates.jsonl").exists():
        obs.update(state=states[at]["state"], rgb={"cam_head": image(at)})
        c.step = h.step = at
        h.stage = "transported"
        c.held_objects[h.arm.name] = h
        items = {k: v for k, v in args["obstacles_px"].items() if k != h.item}
        scores = stationary_items(image(0), image(at), items)
        check_stationary(scores)
        fit = box.remeasure(c, 1, args["box_rim_px"])["measurement"]
        check(
            fit == handoff["fit"]
            and np.max(np.linalg.norm(np.array(args["box_rim_px"]) - fit["box_rim_px"], axis=1)) < 3,
            "rim handoff",
        )
        candidates = rows(folder / "candidates.jsonl")
        out["probes"] = []
        for i, row in enumerate(candidates):
            params = dict(
                **proposal["candidates"][i], box_rim_px=fit["box_rim_px"], obstacles_px=items, empty_box=True
            )
            check(
                row["step"] == at
                and row["index"] == i
                and row["arguments"] == params
                and stamp(row) >= stamp(handoff),
                "proposal not selected by planner",
            )
            try:
                res = box.preview(c, 1, **params)
            except ValueError as exc:
                res = dict(ok=False, reason=str(exc))

            # Console event IDs are allocated by the live UI. Compare the geometry independently.
            def geometry(r):
                return {k: v for k, v in r.items() if k not in ("plan_id", "path_id")}

            check(geometry(res) == geometry(row["result"]), "box IK or sweep changed")
            out["probes"].append(dict(option=proposal["candidates"][i], ok=res["ok"], reason=res.get("reason")))
            check(not res["ok"] or i == len(candidates) - 1, "earlier accepted proposal")
        if candidates[-1]["result"]["ok"]:
            approved = candidates[-1]
            plan = c.box_plan
            plan.token = approved["result"]["plan_id"]
            verify_motion(folder, plan, "box_preview")
            out["box_preview"] = approved["result"]
            if (folder / "review").exists():
                more, reply, authorized = check_feedback(
                    folder, states, actions, at, proposal, approved, images, plan
                )
                check(stamp(approved) <= stamp(more[0]), "authorization before preview")
                turns.extend(more)
                out.update(
                    review=reply,
                    authorized=authorized,
                    decision_seconds=[r["seconds"] for r in more],
                    waits_before_box_actions_s=[
                        elapsed(states[x["start"]], actions[x["start"]]) for x in authorized
                    ],
                )
                if n > at:
                    out["box_final_tracking_mm"] = verify_actions(actions, states, at, plan, n - at)
                if end["completed"]:
                    check(
                        end["stage"] == "done"
                        and n - at == len(plan.commands)
                        and reply["decision"] == "done"
                        and [a["stage"] for a in authorized] == ["previewed", "lifted"]
                        and all(a["ok"] for a in authorized),
                        "incomplete move",
                    )
                    check(
                        authorized[0]["end"] == at + sum(plan.segments()[s] for s in box.PHASES[:3])
                        and authorized[1]["end"] == n,
                        "stage boundary",
                    )
                    expected_phases = [e for e in rows(folder / "events.jsonl") if e.get("code") == "box_phase"]
                    check([e["phase"] for e in expected_phases] == list(box.PHASES), "missing box check")
                    for e in expected_phases:
                        k = e["step"]
                        check(plan.phases[k - 1 - at] == e["phase"], "phase index")
                        if e["phase"] != "withdraw":
                            fit = box.verify_image(plan, image(k), e["phase"])
                            check(fit == e["measurement"], "phase image does not reproduce")
                    positions = [box.Arm.read(s, plan.arm.name) for s in states]
                    lo, hi = expected_phases[1]["step"], expected_phases[4]["step"]
                    openings = [a.width * 1000 for a in positions[lo : hi + 1]]
                    lift = 1000 * (positions[authorized[0]["end"]].pose[2] - positions[lo].pose[2])
                    check(
                        1.2 < min(openings) <= max(openings) < 7 and lift >= 48 and positions[-1].width > 0.084,
                        "grip or lift failure",
                    )
                    out.update(
                        right_wrist_lift_mm=round(float(lift), 3),
                        right_width_mm=[round(min(openings), 3), round(max(openings), 3)],
                        box_phases=[dict(phase=e["phase"], step=e["step"]) for e in expected_phases],
                    )
                    actual, report = box.measure_rim(image(n), plan.target, verify_motion=True)
                    check(
                        np.linalg.norm(actual.center - end["measurement"]["center_xy_m"]) < 0.0005,
                        "final rim measurement",
                    )
                    out.update(
                        stable=settled_rim(frames, plan.target, n - 12, n),
                        final_error_mm=round(1000 * float(np.linalg.norm(actual.center - plan.target.center)), 2),
                        delta_xy_mm=np.round(1000 * (actual.center - plan.source.center), 2).tolist(),
                    )
                else:
                    check(reply["decision"] == "hold", "unverified outcome")
            else:
                check(n == at, "box motion without review")
        else:
            check(n == at and not end["completed"], "rejected candidate with motion")
    check(len(ik) == c.ik_count, "unaccounted IK request")
    check(n == at or "authorized" in out, "unattributed box action")
    check(
        not end["completed"] or ("box_preview" in out and (not mode.get("offer_box") or "stable" in out)),
        "completion without verification",
    )
    out.update(
        requests=len(turns),
        input_tokens=sum(t["usage"]["input_tokens"] for t in turns),
        output_tokens=sum(t["usage"]["output_tokens"] for t in turns),
        cached_input_tokens=sum(t["usage"]["input_tokens_details"]["cached_tokens"] for t in turns),
        model=MODEL,
        effort=DEFAULT_EFFORT,
        hashes={
            f.relative_to(folder).as_posix(): sha(f)
            for f in sorted(folder.rglob("*.json*"))
            if f.suffix in (".json", ".jsonl") and f.name != "audit.json"
        },
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    reports = []
    for folder in args.folders:
        report = audit(folder)
        reports.append(report)
        print(folder.name, report["end"], report["overlap_actions"], report.get("review"), flush=True)
    if args.out:
        args.out.write_text(
            json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
