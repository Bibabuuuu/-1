"""Run an explicitly selected simulation-only serial/paired control with fresh official IK."""

import argparse
import asyncio
from functools import partial
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from native_opening import (
    ASSETS,
    HERE,
    OPENING,
    ClearRecorder,
    OpeningRecorder,
    check_start,
    execute_approved,
    inspect_next,
    load_choice,
    log,
    pick,
    run,
    save_hold,
    write,
)
from withdraw_proposal import (
    DEFAULT_EFFORT,
    MODEL,
    RECORD,
    SHAPE,
    START,
    Box,
    at_release,
    box,
    digest,
    read,
    require,
    snapshot,
    verified,
)
from check_withdraw_routes import preflight
from withdraw_sweep import RETREAT, WINDOW, check_sweep, left_path, schedule


def load_decisions(source, proposal):
    """Lock both treatments to the same authenticated proposal and offline shortlist."""
    calls = map(json.loads, verified(source, "calls.jsonl").splitlines())
    require(
        [c["arguments"]["stage"] for c in calls if c["tool"] == "execute_box_move"] == ["previewed", "lifted"],
        "missing prefix authorizations",
    )
    prefix = json.loads(verified(source, "answer.json"))["reply"]
    require(
        json.loads(verified(source, "review/answer.json"))["reply"]["decision"] == "done", "prefix not verified"
    )
    context, frames = snapshot(source)
    sent = read(proposal / "input.json")
    response = json.loads((proposal / "responses.jsonl").read_bytes())
    images = [digest(f) for f in frames]
    require(context == sent["context"] and sent["frames"] == images == response["new_images"], "context changed")
    require(
        response["model"] == response["requested"] == sent["model"] == MODEL
        and response["effort"] == response["returned_effort"] == sent["effort"] == DEFAULT_EFFORT,
        "model changed",
    )
    answer = read(proposal / "answer.json")["reply"]
    result = read(proposal / "screen.json")
    require(
        json.loads(response["output"][-1]["content"][0]["text"]) == answer
        and digest((proposal / "answer.json").read_bytes()) == result["answer_sha"],
        "proposal changed",
    )
    require([x["proposal"] for x in result["routes"]] == answer["candidates"], "shortlist changed")
    i = next((j for j, x in enumerate(result["routes"]) if x["ok"]), None)
    require(i is not None and result["selected"] == i, "no approved route")
    option = answer["candidates"][i]
    require(option["delay"] < WINDOW, "planner chose serial only")
    return prefix, dict(index=i, route=option, answer_sha=result["answer_sha"])


class WithdrawRecorder(OpeningRecorder):
    timeline = None

    def send_action(self, revision, *, joints, grippers, box_plan=None, hold_plan=None):
        if self.timeline is None:
            return super().send_action(
                revision, joints=joints, grippers=grippers, box_plan=box_plan, hold_plan=hold_plan
            )
        require(
            hold_plan is None
            and box_plan is self.box_plan
            and box_plan is not None
            and self.step == self.actions_sent
            and box_plan.held is self.hold
            and self.hold is not None,
            "stale or missing withdrawal plan",
        )
        box_plan.check(self, revision)
        expected = self.timeline.action(self.step - START)
        require(expected == dict(joints=joints, grippers=grippers), "unapproved withdrawal action")
        # Keep ClearRecorder's permit/dispatch, held command and per-frame wrist checks.
        return ClearRecorder.send_action(self, revision, joints=joints, grippers=grippers, box_plan=box_plan)


def actual_row(obs):
    a, b = [box.Arm.read(obs, name) for name in ("left", "right")]
    return np.r_[a.joints, a.width, b.joints, b.width]


def track(obs, timeline, i):
    left, right = [box.Arm.read(obs, name) for name in ("left", "right")]
    step = i + 1
    for arm, poses, joints, final in (
        (
            left,
            timeline.left,
            timeline.q[step, :6],
            step <= timeline.delay or step >= timeline.delay + timeline.count,
        ),
        (right, timeline.right, timeline.q[step, 7:13], step == RETREAT or step >= WINDOW),
    ):
        box.verify_pose(poses[i], arm.pose, 0.003 if final else 0.006, 0.04 if final else 0.09, arm.name)
        require(np.abs(arm.joints - joints).max() <= 0.12, "joint tracking")
    require(step > RETREAT or abs(right.width - box.OPEN) <= 0.004, "right closing during withdrawal")
    require(step < WINDOW or right.width >= 0.084, "right did not spread")
    return actual_row(obs)


def certify_release(c, plan, source, params, route, mode, fit, model):
    obs = c.fast.observe()
    require(
        c.step == c.actions_sent == START
        and not c.pending
        and c.box_locked
        and plan.held is c.hold
        and plan.stage == "running"
        and c.hold.stage == "transported"
        and plan.arm.name == "right"
        and plan.fixed.name == "left",
        "release barrier",
    )
    plan.check(c, plan.revision)
    c.hold.verify_grip(obs)
    ref, ref_fit = at_release(source)
    for arm in ("left", "right"):
        before, now = [box.Arm.read(x, arm) for x in (ref, obs)]
        box.verify_pose(before.pose, now.pose, 0.003, 0.025, arm)
        require(
            np.max(abs(before.joints - now.joints)) < 0.02 and abs(before.width - now.width) < 0.0015,
            "release not comparable",
        )
    measured = Box.from_pixels(fit["box_rim_px"], SHAPE)
    reference = Box.from_pixels(ref_fit["box_rim_px"], SHAPE)
    require(np.linalg.norm(measured.rim - reference.rim, axis=1).max() <= 0.006, "different box release")
    poses = left_path(box.Arm.read(obs, "left").pose, route)
    answer = c.preview(plan.revision, "left", poses)
    report = preflight(model, obs, plan, params, measured, poses, answer, route["delay"])
    timeline = schedule(obs, plan, poses, answer["joints"], WINDOW if mode == "serial" else route["delay"])
    require(c.limit - c.step >= len(timeline), "budget")
    plan.check(c, plan.revision)
    require(np.array_equal(actual_row(c.fast.observe()), timeline.q[0]), "release changed")
    c.hold.verify_grip(c.fast.observe())
    write(
        c.out / "preflight.json",
        dict(
            release=fit,
            mode=mode,
            delay=timeline.delay,
            left_steps=timeline.count,
            steps=len(timeline),
            checks=report,
            approved=[timeline.action(i) for i in range(len(timeline))],
        ),
    )
    print("certified", mode, len(timeline), "steps", flush=True)
    return measured, timeline


def withdraw(c, plan, params, measured, timeline, model):
    revision = plan.revision
    previous = timeline.q[0]
    c.timeline = timeline
    log(c.out / "timing.jsonl", event="tail_start", step=c.step)
    for i in range(len(timeline)):
        with c.changed:
            plan.check(c, revision)
            obs = c.send_action(revision, box_plan=plan, **timeline.action(i))
            require(
                (c.step, c.scene_version, c.preview_version) == (plan.step + 1, plan.scene, plan.frame + 1),
                "unmatched withdrawal feedback",
            )
            plan.step, plan.frame = c.step, c.preview_version
        current = track(obs, timeline, i)
        sweep = check_sweep(model, plan, params, measured, np.vstack([previous, current]), visibility=False)
        previous = current
        log(c.out / "sweep.jsonl", step=c.step, **sweep)
        if i + 1 in (WINDOW, len(timeline)):
            fit = box.verify_image(plan, obs["rgb"]["cam_head"], "spread")
            rim = Box.from_pixels(fit["box_rim_px"], SHAPE)
            require(
                fit["edge_count"] >= 3
                and np.linalg.norm(rim.rim - plan.target.rim, axis=1).max() <= plan.tolerance,
                "box moved or insufficient edges at endpoint",
            )
            log(c.out / "rim.jsonl", step=c.step, measurement=fit)
    plan.check(c, revision)
    c.hold.verify_grip(c.fast.observe())
    log(c.out / "timing.jsonl", event="tail_end", step=c.step)
    print("finished", c.step, fit, flush=True)
    return fit


def trial(c, key, *, source, decisions, mode):
    prefix, selection = decisions
    revision = c.fresh_revision("planner")
    require(c.seed == 2 and not c.held_objects and c.hold is None and not c.ik_count, "fresh trial")
    write(c.out / "mode.json", dict(**selection, mode=mode, box_decision=prefix))
    plan = None
    try:
        before = c.fast.observe()["rgb"]["cam_head"].copy()
        choice = load_choice()
        params = choice["arguments"]
        write(c.out / "choice.json", dict(**choice, rgb_mae=check_start(choice, before)))
        first = pick.preview(c, revision, **params)
        save_hold(c)
        write(c.out / "preview.json", first)
        for part in ("previewed", "lifted"):
            log(c.out / "stages.jsonl", **execute_approved(c, part))
        accepted = inspect_next(c, revision, prefix, params, before)
        require(
            accepted is not None
            and all(accepted["arguments"][k] == v for k, v in prefix["candidates"][0].items()),
            "different box move",
        )
        plan = c.box_plan
        c.dispatch = c.permit = plan
        result = box.execute(c, revision, plan.token, "previewed")
        log(c.out / "stages.jsonl", **result)
        require(c.step == 257 and result["stage"] == "lifted", "lift check")
        c.hold.verify_grip(c.fast.observe())
        plan, phases = box._begin_stage(c, revision, plan.token, "lifted")
        require(tuple(phases) == ("carry", "lower", "open", "withdraw", "spread"), "unknown box phases")
        for phase in phases[:3]:
            fit = box.follow_phase(c, plan, phase)
        log(c.out / "timing.jsonl", event="released", step=c.step)
        model = box.load_model(ASSETS)
        measured, timeline = certify_release(
            c, plan, source, accepted["arguments"], selection["route"], mode, fit, model
        )
        end = withdraw(c, plan, accepted["arguments"], measured, timeline, model)
        with c.changed:
            plan.check(c, revision)
            require(
                c.step == c.actions_sent == START + len(timeline) and c.held_objects == {"left": c.hold},
                "end state",
            )
            plan.stage = "done"
            c.box_rim = end
        return True
    except Exception as exc:
        log(c.out / "stop.jsonl", step=c.step, error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        with c.changed:
            if plan is not None and plan.stage == "running":
                plan.stage = "halted"
            c.permit = c.dispatch = c.timeline = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--mode", choices=["serial", "paired"], required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--policy-port", type=int, default=16170)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.set_defaults(robodojo_root=ASSETS, seed=2, desktop="desktop-tailscale")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    decisions = load_decisions(args.source, args.proposal)
    planner = partial(trial, source=args.source, decisions=decisions, mode=args.mode)
    sources = (
        Path(__file__),
        HERE / "native_opening.py",
        HERE / "native_carry_trial.py",
        OPENING,
        RECORD,
        HERE / "withdraw_sweep.py",
        HERE / "withdraw_proposal.py",
        HERE / "check_withdraw_routes.py",
        args.proposal / "input.json",
        args.proposal / "answer.json",
        args.proposal / "screen.json",
    )
    ok = asyncio.run(run(args, None, recorder=WithdrawRecorder, planner=planner, extra_sources=sources))
    sys.exit(0 if ok else 1)
