"""Rebuild both X5 withdrawal controls from RGB, model requests, official IK and live observations."""

import argparse
import json
from pathlib import Path
import re

import cv2
import numpy as np

from check_native_opening import (
    ASSETS,
    BASE,
    check,
    elapsed,
    rows,
    sha,
    snapshot,
    stamp,
    verify_actions,
    verify_model,
    verify_motion,
    settled_rim,
    check_start,
    check_stationary,
    stationary_items,
)
from native_withdraw import actual_row, load_decisions, track
from withdraw_proposal import (
    MODEL,
    DEFAULT_EFFORT,
    PROMPT,
    SCHEMA,
    SHAPE,
    START,
    Box,
    box,
    load_choice,
    mm,
    pick,
    read,
    rotation,
    tcp,
    write,
)
from withdraw_sweep import WINDOW, check_sweep, left_path, schedule
from check_withdraw_routes import preflight, screen


def official_result(folder, n):
    log = re.sub(r"\x1b\[[0-9;]*m", "", next(folder.glob("desktop-*.log")).read_text("utf8", errors="replace"))
    check(
        [int(x) for x in re.findall(r"env0 step: (\d+) / 1300", log)] == list(range(1, n + 1)), "desktop actions"
    )
    (result,) = [json.loads(x.split("\t", 1)[1]) for x in log.splitlines() if x.startswith("RUA_RESULT\t")]
    check(result["layout_id"] == 0, "desktop layout")
    return result


def hashes(folder):
    return {p.name: sha(p) for p in sorted(folder.glob("*.json*"))}


def verify_grip(folder, states, hold, at, close):
    guard = rows(folder / "grip.jsonl") + rows(folder / "fixed.jsonl")
    check([g["step"] for g in guard] == list(range(close, len(states))), "grip coverage")
    widths = [box.Arm.read(s, "left").width * 1000 for s in states[close:]]
    for g, w in zip(guard, widths, strict=True):
        check(
            max(6, 0.4 * g["corners"]) <= g["matched"] <= g["corners"]
            and 0 <= g["median_px"] <= g["p90_px"] <= 12
            and g["median_px"] <= 5
            and 10 < w < 19
            and abs(w - widths[0]) <= 1.5,
            "grip threshold",
        )
        if g["step"] <= at:
            check(g["width_mm"] == w and g["command"] == hold.grip_command, "grip control")
    tail = guard[START - close + 1 :]
    return dict(
        samples=len(guard),
        after_release=len(tail),
        width_mm=[round(float(f(widths[START - close :])), 4) for f in (min, max)],
        min_tracked=min(g["matched"] for g in tail),
        max_median_px=max(g["median_px"] for g in tail),
        max_p90_px=max(g["p90_px"] for g in tail),
    )


def rebuild(folder, states, actions, image, ik, prefix):
    original = load_choice()
    check(read(folder / "choice.json") == dict(**original, rgb_mae=check_start(original, image(0))), "opening")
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
            and row["arm"] == arm
            and np.array_equal(poses, row["poses"])
            and row["index"] == c.ik_count
            and revision == 1
            and stamp(states[c.step]) <= stamp(row) <= stamp(actions[c.step]),
            "official preview",
        )
        return row["response"]

    c.preview = recorded
    args = original["arguments"]
    start = pick.preview(c, 1, **args)
    check(start == read(folder / "preview.json"), "pick reconstruction")
    h = c.hold
    verify_motion(folder, h, "hold_plan_1")
    at = len(h.commands)
    verify_actions(actions, states, 0, h, at)
    close = start["steps"]["approach"] + start["steps"]["close"]
    grip = verify_grip(folder, states, h, at, close)
    obs.update(state=states[at]["state"], rgb={"cam_head": image(at)})
    c.step = h.step = at
    h.stage = "transported"
    c.held_objects["left"] = h
    items = {k: v for k, v in args["obstacles_px"].items() if k != h.item}
    check_stationary(stationary_items(image(0), image(at), items))
    fit = box.remeasure(c, 1, args["box_rim_px"])["measurement"]
    params = dict(**prefix["candidates"][0], box_rim_px=fit["box_rim_px"], obstacles_px=items, empty_box=True)
    (candidate,) = rows(folder / "candidates.jsonl")
    check(candidate["arguments"] == params and candidate["step"] == at, "box choice")
    result = box.preview(c, 1, **params)
    plan = c.box_plan
    plan.token = candidate["result"]["plan_id"]
    check(result["ok"] and plan.held is h and at + len(plan.commands) == START + WINDOW, "box plan")
    verify_motion(folder, plan, "box_preview")
    verify_actions(actions, states, at, plan, START - at)
    events = [x for x in rows(folder / "events.jsonl") if x.get("code") == "box_phase"]
    check([x["phase"] for x in events] == list(box.PHASES[:6]), "box order")
    step = at
    for event in events:
        phase = event["phase"]
        step += plan.segments()[phase]
        check(
            event["step"] == step and box.verify_image(plan, image(step), phase) == event["measurement"],
            "box image",
        )
    check(step == START, "release point")
    c.step = START
    return plan, params, grip, recorded, events[-1]["measurement"]


def command(action):
    return {
        side + "_" + key: value
        for side in ("left", "right")
        for key, value in (
            ("arm_joint_state", action["joints"][side]),
            ("ee_joint_state", [action["grippers"][side]]),
        )
    }


def movements(states):
    # Historical X5 metric uses both measured TCPs and includes small settling movements.
    distance = []
    for arm in ("left", "right"):
        xyz = np.array([tcp(s["state"][arm + "_ee_pose"]) for s in states])
        distance.append(1000 * np.linalg.norm(np.diff(xyz, axis=0), axis=1))
    both = np.minimum(*distance)
    steps = np.flatnonzero(both > 0.5) + START + 1
    return dict(
        both_gt_0_5mm=len(steps),
        both_gt_1mm=int((both > 1.0).sum()),
        first=int(steps[0]) if len(steps) else None,
        last=int(steps[-1]) if len(steps) else None,
        both_gt_2mm=int((both > 2.0).sum()),
        both_gt_3mm=int((both > 3.0).sum()),
    )


def audit(folder, decisions, mode):
    prefix, selection = decisions
    check(read(folder / "mode.json") == dict(**selection, mode=mode, box_decision=prefix), "unbound decision")
    states, actions, ik = [rows(folder / (k + ".jsonl")) for k in ("states", "actions", "ik")]
    n = len(actions)
    end = read(folder / "end.json")
    check(
        n == end["step"] == end["issued"] == len(states) - 1
        and end["completed"]
        and len(ik) == end["ik"] == 3
        and end["seed"] == 2
        and end["layout"] == 0
        and end["stage"] == "done"
        and end["hold"] == "transported",
        "counts",
    )
    frames = folder / "frames"

    def image(k):
        return cv2.imread(str(frames / f"{k:04d}-head.png"))[:, :, ::-1]

    for i, s in enumerate(states):
        check(
            s["step"] == i
            and s["layout"] == 0
            and s["scene"] == 1
            and s["head_sha256"] == sha(frames / f"{i:04d}-head.png"),
            "bad RGB or state sequence",
        )
    plan, params, grip, recorded, release = rebuild(folder, states, actions, image, ik, prefix)
    measured = Box.from_pixels(release["box_rim_px"], SHAPE)
    route = selection["route"]
    obs = states[START]
    start = box.Arm.read(obs, "left")
    poses = left_path(start.pose, route)
    solution = recorded(1, "left", poses)
    model = box.load_model(ASSETS)
    checks = preflight(model, obs, plan, params, measured, poses, solution, route["delay"])
    timeline = schedule(obs, plan, poses, solution["joints"], route["delay"] if mode == "paired" else WINDOW)
    check(len(timeline) == n - START, "unplanned steps")
    check(
        read(folder / "preflight.json")
        == dict(
            release=release,
            mode=mode,
            delay=timeline.delay,
            left_steps=timeline.count,
            steps=len(timeline),
            checks=checks,
            approved=[timeline.action(i) for i in range(len(timeline))],
        ),
        "sweep or command differs",
    )
    observed = [actual_row(obs)]
    for i, row in enumerate(actions[START:]):
        k = i + START
        check(
            row["step"] == k
            and stamp(states[k]) <= stamp(row) <= stamp(states[k + 1])
            and row["plan_id"] == plan.token
            and row["action"] == command(timeline.action(i)),
            "tail mismatch",
        )
        observed.append(track(states[k + 1], timeline, i))
    sweep = check_sweep(model, plan, params, measured, np.array(observed))
    reports = rows(folder / "sweep.jsonl")
    check(
        [r["step"] for r in reports] == list(range(START + 1, n + 1))
        and sum(r["samples"] - 1 for r in reports) + 1 == sweep["samples"],
        "sweep coverage",
    )
    for k, value in sweep["gaps_mm"].items():
        if isinstance(value, dict):
            for key, gap in value.items():
                check(min(r["gaps_mm"][k][key] for r in reports) == gap, "readback sweep")
        else:
            check(min(r["gaps_mm"][k] for r in reports) == value, "arms")
    for k, row in zip(sorted({START + WINDOW, n}), rows(folder / "rim.jsonl"), strict=True):
        fit = box.verify_image(plan, image(k), "spread")
        check(fit == row["measurement"] and row["step"] == k and fit["edge_count"] >= 3, "spread measurement")
    check(fit == end["measurement"], "final measurement")
    stable = settled_rim(frames, plan.target, n - 12, n)
    begin, ta, tb = rows(folder / "timing.jsonl")
    check(
        begin["step"] == ta["step"] == START
        and tb["step"] == n
        and stamp(states[START]) <= stamp(begin) <= stamp(ik[-1]) <= stamp(ta) <= stamp(actions[START])
        and stamp(states[-1]) <= stamp(tb),
        "motion timing",
    )
    left = box.Arm.read(states[-1], "left")
    right = box.Arm.read(states[-1], "right")
    turn = (rotation(left.pose) * rotation(start.pose).inv()).as_euler("zyx", degrees=True)[0]
    metrics = dict(
        run=folder.name,
        mode=mode,
        official=official_result(folder, n),
        checked_actions=n,
        post_release_steps=n - START,
        delay=timeline.delay,
        left_steps=timeline.count,
        first_left_action=START + timeline.delay + 1,
        last_left_action=START + timeline.delay + timeline.count,
        motion=movements(states[START:]),
        left_settling_mm=(
            round(
                1000
                * float(
                    np.linalg.norm(
                        tcp(states[START + timeline.delay + timeline.count + 1]["state"]["left_ee_pose"])
                        - tcp(states[START + timeline.delay + timeline.count]["state"]["left_ee_pose"])
                    )
                ),
                4,
            )
            if START + timeline.delay + timeline.count < n
            else None
        ),
        timing_s=dict(
            release_to_start=elapsed(begin, ta),
            movement_and_checks=elapsed(ta, tb),
            release_through_checks=elapsed(begin, tb),
        ),
        grip=grip,
        right_width_mm=mm(right.width),
        left_start_tcp_mm=mm(tcp(start.pose)),
        left_end_tcp_mm=mm(tcp(left.pose)),
        yaw_change_deg=round(float(turn), 3),
        rim=fit,
        stability=stable,
        readback_sweep=sweep,
        hashes=hashes(folder),
    )
    return metrics, states, actions, ik


def compare(paired, serial):
    p, ps, pa, pi = paired
    s, ss, sa, si = serial
    check(p["mode"] == "paired" and s["mode"] == "serial" and p["left_steps"] == s["left_steps"], "different task")
    check(len(pi[2]["poses"]) == len(si[2]["poses"]) == p["left_steps"], "path lengths")
    left_a, left_b = [np.asarray(ik[2]["poses"]) for ik in (pi, si)]
    box.verify_pose(left_a, left_b, 0.001, 0.01, "matched routes")
    moving = []
    for label, x, y in (
        ("prefix", ps[: START + 1], ss[: START + 1]),
        ("withdraw", ps[START + 1 : START + WINDOW + 1], ss[START + 1 : START + WINDOW + 1]),
        ("staging", ps[p["first_left_action"] : p["last_left_action"] + 1], ss[s["first_left_action"] :]),
        ("end", ps[-1:], ss[-1:]),
    ):
        arms = {"withdraw": ["right"], "staging": ["left"]}.get(label, ["left", "right"])
        for arm in arms:
            a, b = [np.array([f["state"][arm + "_ee_pose"] for f in stream]) for stream in (x, y)]
            check(a.shape == b.shape, "non-matched arm paths")
            box.verify_pose(a, b, 0.003, 0.025, "readback " + label)
            moving.append(
                dict(
                    segment=label,
                    arm=arm,
                    samples=len(a),
                    max_delta_mm=round(1000 * float(np.linalg.norm(a[:, :3] - b[:, :3], axis=1).max()), 4),
                )
            )
    for arm in ("left", "right"):
        box.verify_pose(
            box.Arm.read(ps[-1], arm).pose, box.Arm.read(ss[-1], arm).pose, 0.001, 0.01, "terminal " + arm
        )
    delta_rim = 1000 * np.linalg.norm(np.subtract(p["rim"]["center_xy_m"], s["rim"]["center_xy_m"]))
    check(delta_rim <= 2, "terminal box mismatch")
    saved = len(sa) - len(pa)
    check(
        saved == s["post_release_steps"] - p["post_release_steps"]
        and saved > 0
        and saved == min(p["left_steps"], WINDOW - p["delay"])
        and p["motion"]["both_gt_0_5mm"] >= saved
        and s["motion"]["both_gt_0_5mm"] == 0,
        "missing physical overlap",
    )
    return dict(
        steps_saved=saved,
        tail_reduction_percent=round(100 * saved / s["post_release_steps"], 2),
        remaining=1300 - len(pa),
        terminal_box_delta_mm=round(float(delta_rim), 3),
        terminal_tcp_delta_mm={
            arm: round(
                1000
                * float(
                    np.linalg.norm(tcp(ps[-1]["state"][arm + "_ee_pose"]) - tcp(ss[-1]["state"][arm + "_ee_pose"]))
                ),
                4,
            )
            for arm in ("left", "right")
        },
        same_route_deltas=moving,
        observed_seconds_saved={k: round(s["timing_s"][k] - v, 3) for k, v in p["timing_s"].items()},
    )


def stopped(folder):
    end = read(folder / "end.json")
    n = end["step"]
    states, actions = rows(folder / "states.jsonl"), rows(folder / "actions.jsonl")
    (failure,) = rows(folder / "stop.jsonl")
    check(
        not end["completed"]
        and end["stage"] == "halted"
        and n == end["issued"] == len(actions) == len(states) - 1 == failure["step"]
        and n < START
        and not (folder / "sweep.jsonl").exists(),
        "failure scope",
    )
    preview = read(folder / "box_preview.json")
    first = Box.from_pixels(preview["source"]["box_rim_px"], SHAPE)
    checks = []
    for step in (n - 1, n):
        path = folder / "frames" / f"{step:04d}-head.png"
        check(sha(path) == states[step]["head_sha256"], "failure frame")
        measured, fit = box.measure_rim(cv2.imread(str(path))[:, :, ::-1], first, verify_motion=True)
        checks.append(
            dict(
                step=step,
                edges=fit["edge_count"],
                max_corner_mm_rounded_source=round(
                    1000 * float(np.linalg.norm(measured.rim - first.rim, axis=1).max()), 3
                ),
            )
        )
    return dict(
        run=folder.name,
        official=official_result(folder, n),
        step=n,
        stop=failure["error"],
        tolerance_mm=1000 * preview["tolerance_m"],
        recheck=checks,
        hashes=hashes(folder),
    )


def full_audit(source, proposal, paired, serial, failed):
    decisions = load_decisions(source, proposal)
    inp = read(proposal / "input.json")
    check(inp["schema"] == SCHEMA and inp["instructions"] == PROMPT, "planner contract")
    turns, answer = verify_model(proposal, inp["frames"])
    check(len(turns) == 1, "expected single offline request")
    shortlist = screen(source, proposal)
    check(shortlist == read(proposal / "screen.json"), "offline screen changed")
    p = audit(paired, decisions, "paired")
    s = audit(serial, decisions, "serial")
    check(read(paired / "source_hashes.json") == read(serial / "source_hashes.json"), "code or input changed")
    return dict(
        seed=2,
        layout=0,
        source="native-opening-20261215/05",
        scope="Release to pre-insertion staging only. Offline proposal. Same archived slow-layer prefix. Fresh official IK.",
        planner=dict(
            model=MODEL,
            effort=DEFAULT_EFFORT,
            seconds=turns[0]["seconds"],
            usage=read(proposal / "answer.json")["stats"],
            frames=inp["frames"],
            reply=answer,
            selected_index=shortlist["selected"],
            hashes=hashes(proposal),
        ),
        offline=[
            dict(index=x["index"], ok=x["ok"], steps=x["left_steps"], reason=x.get("error"))
            for x in shortlist["routes"]
        ],
        comparison=compare(p, s),
        paired=p[0],
        serial=s[0],
        stopped_before_release=[stopped(f) for f in failed],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "proposal", "paired", "serial", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--failed", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report = full_audit(args.source, args.proposal, args.paired, args.serial, args.failed)
    write(args.out, report)
    print(report["comparison"])
