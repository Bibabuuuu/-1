"""Verify the slow layer's selected opening in a new X5 episode, without replaying actions."""

import argparse
import asyncio
from functools import partial
import json
from threading import Event
from pathlib import Path
import sys

import cv2
import numpy as np

from native_carry_trial import execute_approved
from native_clear_trial import (
    ClearRecorder,
    DEFAULT_EFFORT,
    HERE,
    LoggedDecision,
    MODEL,
    digest,
    load_api_key,
    log,
    pick,
    record_plan,
    run,
    save_hold,
    target_region,
    write,
)
from check_carry import ASSETS, BASE, require
from native_clear_trial import DECISION, build_tools
from robodojo_shoe import start_readonly_plan
import robodojo_box as box

OPENING = HERE / "free-opening-20261215.json"
OPENING_SHA = "47a86d6b1e91bc309ca1ca9cc9e0431b10930e9a1830031db38305d2d6fd2c97"


def load_choice():
    data = OPENING.read_bytes()
    require(digest(data) == OPENING_SHA, "opening trace changed")
    r = json.loads(data)
    choice = r["answer"]["choice"]
    (selected,) = [
        row
        for row in r["calls"]
        if row["tool"] == "preview_pick_hold" and row["result"]["ok"] and row["result"]["plan_id"] in choice
    ]
    require(
        r["seed"] == 2 and r["step"] == 0 and r["model"] == MODEL and r["effort"] == DEFAULT_EFFORT,
        "unexpected opening",
    )
    return dict(source=OPENING_SHA, frame=r["frames"][0], arguments=selected["arguments"], decision=r["answer"])


def region_errors(reference, image, regions):
    require(reference.shape == image.shape == (480, 640, 3), "unexpected head frame")
    diff = cv2.absdiff(reference, image)
    errors = {}
    for name, poly in regions.items():
        x, y, w, h = cv2.boundingRect(np.asarray(poly, np.float32))
        errors[name] = float(diff[max(0, y - 8) : y + h + 8, max(0, x - 8) : x + w + 8].mean())
    return errors


def check_start(choice, image):
    case = json.loads((HERE / "layout_cases.json").read_bytes())["cases"][2]
    data = (BASE / "console-logs" / case["frame"]).read_bytes()
    require(digest(data) == case["sha256"] == choice["frame"], "opening image mismatch")
    rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    args = choice["arguments"]
    errors = region_errors(
        rgb, image, {**args["obstacles_px"], "box": args["box_rim_px"], "contact": [args["grasp_px"]]}
    )
    require(max(errors.values()) < 4.0, f"initial RGB differs from planner view: {errors}")
    return errors


class OpeningRecorder(ClearRecorder):
    def send_action(self, revision, *, joints, grippers, hold_plan=None, box_plan=None):
        if (hold_plan is None) == (box_plan is None) or self.step != self.actions_sent:
            raise RuntimeError("Expected one approved action")
        if hold_plan is not None:
            plan, index = self.hold, self.step
            require(hold_plan is plan, "wrong pick")
            plan.check(self)
        else:
            plan, index = self.box_plan, self.step - len(self.hold.commands)
            require(box_plan is plan, "wrong box plan")
            plan.check(self, revision)
        if (
            not 0 <= index < len(plan.joints)
            or joints != {plan.arm.name: plan.joints[index].tolist(), plan.fixed.name: plan.fixed.joints.tolist()}
            or grippers != {plan.arm.name: float(plan.commands[index]), plan.fixed.name: plan.fixed.command}
        ):
            raise RuntimeError("Command differs from the approved plan")
        return super().send_action(
            revision, joints=joints, grippers=grippers, hold_plan=hold_plan, box_plan=box_plan
        )


POINT = dict(type="array", items=dict(type="number"), minItems=2, maxItems=2)
PAIR = dict(
    type="object",
    additionalProperties=False,
    properties=dict(
        arm=dict(type="string", enum=["left", "right"]),
        wall_grasp_px=POINT,
        target_center_px=POINT,
        target_yaw_deg=dict(type="number"),
    ),
    required=["arm", "wall_grasp_px", "target_center_px", "target_yaw_deg"],
)
NEXT = dict(
    type="object",
    additionalProperties=False,
    properties=dict(reason=dict(type="string"), candidates=dict(type="array", items=PAIR, maxItems=4)),
    required=["reason", "candidates"],
)
PROMPT = """你是双臂 X5 装箱慢层。根据自己已选的开局和观测，为四件装箱规划下一步。
三图为头部、左腕、右腕。假设首段在预定位置持稳再交接，实际持物和箱口由快层重新验证。
若希望移动空箱，请按偏好一次给出最多四组不同的可选方案。若不需要、不确定或另有计划，返回空数组并说明。
像素基于原头图 640×480，左上为原点。wall_grasp_px 是近侧长壁上沿夹点，距端部至少 35 mm。
target_center_px 是目标箱底中心在桌面上的像素，target_yaw_deg 是长边相对世界 X 轴的偏角。
共用区供参考；考虑另一臂持物、翻盖及所有桌面物品。只提供候选，不执行动作。"""


class Proposal(LoggedDecision):
    allowed = set()
    max_requests = 1

    def _post(self, body):
        require(not body["tools"], "background proposal must be read-only")
        log(self.out / "timing.jsonl", event="request_start")
        response = super()._post(body)
        log(self.out / "timing.jsonl", event="response")
        return response


def wall_memory(history):
    """Pass relative contacts and outcomes, never recorded targets, poses, or commands."""
    attempts = []

    def add(args, outcome, run):
        shape = (480, 640)
        source = box.Box.from_pixels(args["box_rim_px"], shape)
        offset = source.grip_offset(args["wall_grasp_px"], shape)
        attempts.append(
            dict(episode=run, arm=args["arm"], fraction=round(0.5 + offset / source.size[0], 3), outcome=outcome)
        )

    previous = json.loads((HERE / "native-clear-20261214.json").read_bytes())
    require(previous["end"]["completed"] and previous["end"]["stage"] == "done", "unconfirmed history")
    moves = [r for r in previous["calls"] if r["tool"] == "execute_box_move" and r["ok"]]
    for row in previous["calls"]:
        if row["tool"] == "preview_box_move":
            if row["ok"]:
                if len(moves) != 2 or not all(m["arguments"]["plan_id"] == row["plan_id"] for m in moves):
                    continue
                outcome = "夹壁、试抬、搬空箱并撤腕复测通过；持物臂位置不同"
            else:
                outcome = row["reason"]
            add(row["arguments"], outcome, "native-clear/02")
    for folder in history:
        end = json.loads((folder / "end.json").read_bytes())
        require((end["seed"], end["layout"]) == (2, 0) and end["hold"] == "transported", "unrelated episode")
        calls = [json.loads(line) for line in (folder / "calls.jsonl").read_bytes().splitlines()]
        for raw in (folder / "candidates.jsonl").read_bytes().splitlines():
            row = json.loads(raw)
            result = row["result"]
            if result["ok"]:
                observed = [
                    r["result"]
                    for r in calls
                    if r["tool"] == "execute_box_move" and r["arguments"]["plan_id"] == result["plan_id"]
                ]
                if not observed:
                    continue
                if end["completed"] and end["stage"] == "done" and observed[-1].get("stage") == "done":
                    outcome = "搬箱并撤腕复测通过"
                else:
                    outcome = observed[-1].get("reason", "未完成搬运")
            else:
                outcome = result["reason"]
            add(row["arguments"], outcome, "opening/" + folder.name)
    return dict(
        scope="种子2布局0，近侧箱壁从图左端到右端的相对位置 fraction，左端0，右端1。"
        "仅作参考。复测失败可能含视觉误差；逆解和碰撞也与落点、姿态有关。请根据当下图像自主决定。",
        attempts=attempts,
    )


def suggest(c, revision, key, choice, plan, cancel, history):
    state, frames, task = c.read(revision)
    context = dict(
        observation=state,
        task=task,
        opening=choice["decision"],
        planned_pick=choice["arguments"],
        box=plan["box"],
        shared_region=target_region((480, 640)),
    )
    if history:
        context["wall_experience"] = wall_memory(history)
    write(
        c.out / "input.json",
        dict(
            context=context,
            frames=[digest(f) for f in frames],
            model=MODEL,
            effort=DEFAULT_EFFORT,
            instructions=PROMPT,
            schema=NEXT,
        ),
    )
    return start_readonly_plan(
        c,
        revision,
        cancel,
        Proposal(key, c.out),
        context,
        frames,
        model=MODEL,
        effort=DEFAULT_EFFORT,
        instructions=PROMPT,
        schema=NEXT,
        on_start=lambda: log(c.out / "timing.jsonl", event="snapshot", step=state["step"]),
    )


def stationary_items(before, after, contours):
    """Test both halves of each visible object, excluding shadows outside the mask."""
    a, b = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(float) for im in (before, after))
    result = {}
    for name, poly in contours.items():
        mask = cv2.fillPoly(np.zeros(a.shape, np.uint8), [np.int32(poly)], 1)
        y, x = np.nonzero(mask)
        require(
            len(y) and min(x.min(), y.min(), a.shape[0] - 1 - y.max(), a.shape[1] - 1 - x.max()) >= 3,
            "incomplete footprint",
        )
        axis = y if np.ptp(y) >= np.ptp(x) else x
        left = axis <= (axis.min() + axis.max()) / 2
        scores = []
        for part in (left, ~left):
            u, v = x[part], y[part]
            patch = a[v, u]
            require(len(patch) >= 30 and patch.std() >= 5, f"{name}: insufficient visual contrast")
            template = patch - patch.mean()
            dy, dx = np.mgrid[-3:4, -3:4]
            search = b[v + dy.reshape(-1, 1), u + dx.reshape(-1, 1)]
            search -= search.mean(axis=1, keepdims=True)
            norm = np.linalg.norm(template) * np.linalg.norm(search, axis=1)
            corr = (search @ template) / np.maximum(norm, 1e-9)
            best = int(corr.argmax())
            center = len(corr) // 2
            scores.append(
                dict(
                    offset_px=[int(dx.flat[best]), int(dy.flat[best])],
                    correlation=float(corr[center]),
                    alternative=float(np.delete(corr, center).max()),
                )
            )
        result[name] = scores
    return result


def check_stationary(scores):
    for name, halves in scores.items():
        require(
            len(halves) == 2
            and all(
                part["offset_px"] == [0, 0]
                and part["correlation"] >= 0.90
                and part["correlation"] - part["alternative"] >= 0.01
                for part in halves
            ),
            f"{name}: displacement or occlusion, re-observe before reusing contours",
        )


def inspect_next(c, revision, reply, args, before):
    h = c.hold
    obs = c.fast.observe()
    require(
        c.step == c.actions_sent == len(h.commands)
        and h.stage == "transported"
        and c.held_objects == {h.arm.name: h}
        and c.permit is None
        and not c.pending,
        "handoff",
    )
    h.check(c)
    grip = h.verify_grip(obs)
    image = obs["rgb"]["cam_head"]
    items = {name: poly for name, poly in args["obstacles_px"].items() if name != h.item}
    errors = region_errors(before, image, items)
    fit = box.remeasure(c, revision, args["box_rim_px"])["measurement"]
    scores = stationary_items(before, image, items)
    log(c.out / "handoff.jsonl", step=c.step, grip=grip, rgb_mae=errors, fit=fit, matches=scores)
    check_stationary(scores)
    previous = np.asarray(args["box_rim_px"])
    require(np.linalg.norm(previous - fit["box_rim_px"], axis=1).max() < 3, "box moved, replan")
    for i, option in enumerate(reply["candidates"]):
        require(set(option) == set(PAIR["required"]) and i < 4, "invalid proposal")
        h.check(c)
        h.verify_grip(c.fast.observe())
        params = dict(**option, box_rim_px=fit["box_rim_px"], obstacles_px=items, empty_box=True)
        try:
            result = box.preview(c, revision, **params)
        except ValueError as exc:
            result = dict(ok=False, reason=str(exc))
        log(c.out / "candidates.jsonl", step=c.step, index=i, arguments=params, result=result)
        print("box", i, result.get("ok"), result.get("reason", result.get("total_steps")), flush=True)
        if result["ok"]:
            c.box_plan.check(c, revision)
            require(c.box_plan.held is h and c.step == h.step == c.actions_sent, "unbound proposal")
            record_plan(c, "box_preview")
            return dict(preview=result, arguments=params, grip=grip, stationary=scores)
    return None


class Review(LoggedDecision):
    allowed = {"execute_box_move", "observe_scene", "measure_box_rim"}
    max_requests = 5


REVIEW = """请复核上一阶段自己提出的候选方案。三图为本次头部、左腕、右腕实测。你有权暂停。
若仍决定搬空箱，按当前通过预演的 plan_id 调用 execute_box_move，previewed 仅夹壁试抬，
结合新观测、夹持开度和复测结果再决定是否调用 lifted 转运、放稳并撤腕。
若证据不足、需改选或出现异常，请 hold 并说明原因，禁止重抓。仅在确认箱子已放稳、持物未丢、
另一臂已撤出且没有压住物品时返回 done。最多四次工具调用。本次不装入物品。"""


def review(c, revision, key, proposal, accepted):
    state, frames, _ = c.read(revision)
    tools = build_tools(c, revision, target_region((480, 640)))
    tools.tools = {k: v for k, v in tools.tools.items() if k in Review.allowed}
    context = dict(observation=state, earlier_plan=proposal, current=accepted)
    folder = c.out / "review"
    folder.mkdir()
    write(
        folder / "input.json",
        dict(
            context=context,
            frames=[digest(f) for f in frames],
            instructions=REVIEW,
            tools=[s for s, _ in tools.tools.values()],
            schema=DECISION,
        ),
    )
    c.box_plan.check(c, revision)
    c.hold.verify_grip(c.fast.observe())
    c.permit = c.box_plan
    try:
        reply, stats = Review(key, folder).plan_stage(
            context,
            frames,
            tools,
            lambda: c.check(revision),
            model=MODEL,
            effort=DEFAULT_EFFORT,
            instructions=REVIEW,
            schema=DECISION,
        )
    finally:
        c.permit = None
    write(folder / "answer.json", dict(reply=reply, stats=stats))
    print("review", reply, flush=True)
    c.hold.verify_grip(c.fast.observe())
    return bool(
        reply["decision"] == "done"
        and c.box_plan.stage == "done"
        and c.box_rim
        and c.step == c.actions_sent == len(c.hold.commands) + len(c.box_plan.commands)
        and box.Arm.read(c.fast.observe(), c.box_plan.arm.name).width > 0.084
    )


def trial(c, key, *, overlap=True, offer_box=False, history=()):
    revision = c.fresh_revision("planner")
    cancel = Event()
    try:
        require(c.seed == 2 and not c.held_objects and c.hold is None and not c.ik_count, "fresh opening")
        before = c.fast.observe()["rgb"]["cam_head"].copy()
        choice = load_choice()
        args = choice["arguments"]
        errors = check_start(choice, before)
        write(c.out / "choice.json", dict(**choice, rgb_mae=errors))
        plan = pick.preview(c, revision, **args)
        save_hold(c)
        write(c.out / "preview.json", plan)
        print("approved", plan["steps"], flush=True)
        write(c.out / "mode.json", dict(overlap=overlap, offer_box=offer_box, history=[p.name for p in history]))
        original = c.hold
        if overlap:
            future = suggest(c, revision, key, choice, plan, cancel, history)
        for part in ("previewed", "lifted"):
            result = execute_approved(c, part)
            log(c.out / "stages.jsonl", **result)
            print(result["evidence"], flush=True)
        if not overlap:
            future = suggest(c, revision, key, choice, plan, cancel, history)
        log(c.out / "timing.jsonl", event="hold_ready", step=c.step, ready=future.done())
        reply, stats = future.result(timeout=200)
        log(c.out / "timing.jsonl", event="consume", step=c.step)
        write(c.out / "answer.json", dict(reply=reply, stats=stats))
        print("proposal", reply, flush=True)
        require(
            original is c.hold and not original.cancel.is_set() and not original.source_obsolete,
            "preplan no longer applies",
        )
        accepted = inspect_next(c, revision, reply, args, before)
        return accepted is not None and (not offer_box or review(c, revision, key, reply, accepted))
    except Exception as exc:
        log(c.out / "stop.jsonl", step=c.step, error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        cancel.set()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--policy-port", type=int, default=16170)
    p.add_argument("--api-key-file", type=Path, default=Path(".env.local"))
    p.add_argument("--execute", action="store_true", required=True)
    p.add_argument("--history", type=Path, nargs="+", help="Earlier trial folders for advisory contact evidence")
    p.add_argument("--serial", action="store_true", help="Start the proposal only after moving aside")
    p.add_argument("--offer-box", action="store_true", help="Allow the planner to request staged box motion")
    p.set_defaults(robodojo_root=ASSETS, seed=2, desktop="desktop-tailscale")
    args = p.parse_args()
    key = load_api_key(args.api_key_file)
    require(key, "missing planner credentials")
    cv2.setNumThreads(1)
    planner = partial(trial, overlap=not args.serial, offer_box=args.offer_box, history=args.history or ())
    sys.exit(
        0
        if asyncio.run(
            run(
                args,
                key,
                recorder=OpeningRecorder,
                planner=planner,
                extra_sources=(Path(__file__), HERE / "native_carry_trial.py", OPENING),
            )
        )
        else 1
    )
