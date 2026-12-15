"""One bounded, model-directed ARX X5 simulation session. No recorded action playback."""

import argparse
from functools import partial
import asyncio
from pathlib import Path
import sys

import cv2

from native_opening import (
    ASSETS,
    BASE,
    DEFAULT_EFFORT,
    HERE,
    MODEL,
    OPENING,
    digest,
    log,
    require,
    run,
    wall_memory,
    write,
)
from native_clear_trial import (
    ClearRecorder,
    Console,
    LoggedDecision,
    VisualToolResult,
    load_api_key,
    target_region,
)
from action_execution import Executor, guard_command, monitor_held
from action_tools import ActionTools
from withdraw_proposal import SHAPE, tcp, box

PROMPT = """你在 RoboDojo 的 ARX X5 官方仿真中操控两只手。目标是让空箱在两臂共用区放稳，长边朝世界 X（允许偏差5度），不要压住物品。结束时双手离开箱壁，箱沿可复测，桌上物品安全，若持有物品继续握稳，不装箱、不放物。
你自己决定方法、顺序、使用哪些手、选点、并发和失败后的调整。可以按已有技能移动、读源码后改副本或直接设计自己的动作，方法不计分。确保安全时尽量少走步数，同时考虑之后双臂装箱的便利。不要为演示工具而增加动作。
三路图依次为头、左腕、右腕。像素标在原始头图 640×480，原点左上。开局视觉轮廓由之前同布局图像提供，本次已复核。夹物时 length_axis_px 是沿可夹部位轴线的两个像素，抓点要在轴线上。经验仅供参考，粗细不均的手柄宜夹有纹理的加粗段，避免细杆。夹箱时夹点距近侧长壁两端至少35毫米，考虑翻盖和其他物品。
预演不移动，只有你调用 execute_preview 才会实际执行。按返回的实际观测重新判断，失败可改方案，无法确认时停止。只能在达到目标时返回 done，否则 hold。最多20次工具调用，每轮一个。中文说明结果、持物和局限。"""
SCHEMA = dict(
    type="object",
    properties=dict(decision=dict(type="string", enum=["done", "hold"]), reason=dict(type="string")),
    required=["decision", "reason"],
    additionalProperties=False,
)


class Planner(LoggedDecision):
    allowed = {"observe", "read_skill", "save_skill", "preview_actions", "execute_preview", "recall"}
    max_requests = 21


class ActionRecorder(ClearRecorder):
    lease = None

    def evidence(self, kind, **data):
        log(self.out / "evidence.jsonl", kind=kind, step=self.step, **data)

    def update_obs(self, obs):
        with self.changed:
            super().update_obs(obs)
            if self.restart:
                return
            # Store lossless wrist data for the independent texture replay.
            rgb = self.fast.observe()["rgb"]
            for side in ("left", "right"):
                ok, png = cv2.imencode(
                    ".png", rgb[f"cam_{side}_wrist"][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
                )
                require(ok, "wrist encoding")
                raw = png.tobytes()
                (self.out / "frames" / f"{self.step:04d}-{side}.png").write_bytes(raw)
                self.evidence("wrist_frame", side=side, sha256=digest(raw))

    def send_action(self, revision, **kwargs):
        guard_command(self, revision, **kwargs)
        obs = Console.send_action(
            self,
            revision,
            joints=kwargs["joints"],
            grippers=kwargs["grippers"],
            box_plan=self.box_plan if self.box_locked else None,
        )
        monitor_held(self, obs)
        return obs

    def next_action(self):
        answer = Console.next_action(self)
        for cmd in answer["actions"]:
            require(
                self.lease is not None
                and self.actions_sent == self.step
                and self.dispatch is self.permit is self.lease.owner,
                "unattributed command",
            )
            log(self.out / "actions.jsonl", step=self.step, plan_id=self.lease.token, action=cmd)
            self.actions_sent += 1
        return answer


READY = """
这局还有一个终态目标：双手中有一手已经稳定夹起任选的一件待装物品。结束时夹持中心 TCP 比刚夹住时高至少 90 mm，留在箱外，便于稍后送入。由你挑选物品、操作时机和预备位置。"""


def verdict(ws, ready_item):
    result = ws.outcome()
    if ready_item:
        lift = None
        h = ws.held
        if h is not None:
            now = box.Arm.read(ws.c.fast.observe(), h.arm.name)
            lift = float((tcp(now.pose)[2] - tcp(h.measured_at_close)[2]) * 1000)
        result.update(ready_lift_mm=lift, reached=result["reached"] and lift is not None and lift >= 90.0)
    return result


def inputs(ws, tools, ready_item=False):
    context = dict(
        observation=ws.observe(),
        shared_region=target_region(SHAPE),
        opening_outlines_px=ws.items,
        advisory_wall_history=wall_memory([BASE / "console-logs/free-opening-native-20261215/05"]),
    )
    return dict(
        model=MODEL,
        effort=DEFAULT_EFFORT,
        instructions=PROMPT + (READY if ready_item else ""),
        schema=SCHEMA,
        context=context,
        tools=tools.specs(),
        frames=[digest(f) for f in ws.c.frames],
    )


def learning_session(c, rev, frozen, ready_item, report=None):
    from action_memory import Session, opening, memory_inputs

    ws = opening(c, rev)
    memory = Session(ws, frozen)
    tools = ActionTools(ws, execute=ws.execute, report=report, memory=memory)
    task = PROMPT.replace("经验仅供参考，粗细不均的手柄宜夹有纹理的加粗段，避免细杆。", "")
    sent = memory_inputs(
        ws,
        tools,
        memory,
        instructions=task + (READY if ready_item else ""),
        schema=SCHEMA,
        model=MODEL,
        effort=DEFAULT_EFFORT,
    )
    return ws, tools, sent


def trial(c, key, *, ready_item=False, frozen=None):
    rev = c.fresh_revision("planner")
    try:
        require(not c.held_objects and not c.ik_count and c.step == 0, "new X5 episode required")

        def report(record):
            c.check(rev)
            changed = record["start"] != c.step
            frames = c.frames if changed or record["tool"] == "observe" else ()
            log(c.out / "calls.jsonl", **record, frames=[digest(f) for f in frames])
            result = record["result"]
            print(
                record["tool"],
                record["start"],
                c.step,
                result.get("action", ""),
                result.get("reason", result.get("steps", "ok")),
                flush=True,
            )
            return VisualToolResult(result, frames) if frames else result

        if frozen is None:
            require(c.seed == 2, "historical baseline requires seed 2")
            ws = Executor.opening(c, rev)
            tools = ActionTools(ws, execute=ws.execute, report=report)
            data = inputs(ws, tools, ready_item)
        else:
            write(c.out / "memory.json", frozen)
            write(c.out / "task.json", dict(seed=c.seed, layout=c.layout, ready_item=ready_item))
            ws, tools, data = learning_session(c, rev, frozen, ready_item, report)
        write(c.out / "input.json", data)
        reply, stats = Planner(key, c.out).plan_stage(
            data["context"],
            c.frames,
            tools,
            lambda: c.check(rev),
            model=MODEL,
            instructions=data["instructions"],
            schema=data["schema"],
            effort=DEFAULT_EFFORT,
        )
        write(c.out / "answer.json", dict(reply=reply, stats=stats))
        outcome = verdict(ws, ready_item)
        write(c.out / "outcome.json", outcome)
        print("answer", reply, stats, "accepted", outcome["reached"], flush=True)
        return reply["decision"] == "done" and outcome["reached"]
    except Exception as exc:
        log(c.out / "stop.jsonl", step=c.step, error_type=type(exc).__name__, error=str(exc))
        raise


def sources():
    return (
        Path(__file__),
        OPENING,
        *(
            HERE / (name + ".py")
            for name in (
                "action_memory",
                "experience_update",
                "experience_seed",
                "check_native_actions",
                "action_execution",
                "action_motion",
                "action_skills",
                "action_tools",
                "action_workspace",
                "skill_program",
                "withdraw_sweep",
                "withdraw_proposal",
                "native_opening",
                "native_withdraw",
                "offline_carry",
            )
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--policy-port", type=int, default=16170)
    p.add_argument("--api-key-file", type=Path, default=Path(".env.local"))
    p.add_argument(
        "--ready-item", action="store_true", help="Also require a stable object raised 90 mm at the end"
    )
    p.add_argument(
        "--pack", action="store_true", help="Let the planner pursue all four placements and return home."
    )
    p.add_argument("--execute", action="store_true", required=True)
    from action_memory import freeze
    from experience_seed import DEFAULT_DIR, bootstrap

    p.add_argument("--seed", type=int, choices=range(3), default=2)
    p.add_argument("--memory-dir", type=Path, default=DEFAULT_DIR)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--no-history", action="store_true", help="No memory retrieval or writeback.")
    group.add_argument(
        "--legacy", action="store_true", help="Repeat earlier seed-2 protocol with explicit wall history."
    )
    p.set_defaults(robodojo_root=ASSETS, desktop="desktop-tailscale")
    args = p.parse_args()
    if args.pack and (args.ready_item or args.legacy):
        p.error("--pack cannot use an opening-only goal or the historical protocol")
    key = load_api_key(args.api_key_file)
    require(key, "missing planner credentials")
    cv2.setNumThreads(1)
    frozen = None
    if args.no_history:
        frozen = freeze(dict(format=1, records=[], skipped=[]), "off")
    elif not args.legacy:
        if args.pack:
            from pack_experience import bootstrap_packing

            added, snapshot = bootstrap_packing(args.memory_dir, args.logs.parent)
        else:
            added, snapshot = bootstrap(args.memory_dir)
        frozen = freeze(snapshot, "on")
        print("memory", len(snapshot["records"]), "new", added, "skipped", len(snapshot["skipped"]), flush=True)
    else:
        require(args.seed == 2, "historical baseline requires seed 2")
    if args.pack:
        from pack_session import trial as pack_trial

        from check_packing import finish

        try:
            asyncio.run(
                run(
                    args,
                    key,
                    recorder=ActionRecorder,
                    planner=partial(pack_trial, frozen=frozen),
                    extra_sources=(*sources(), *sorted(HERE.glob("pack_*.py")), HERE / "check_packing.py"),
                )
            )
        except Exception as exc:
            if not (args.logs / "stop.jsonl").exists():
                raise
            print("session stopped", type(exc).__name__, str(exc), flush=True)
            # Only a reproducible stop with complete action and image evidence may be learned.

        final = finish(args.logs, None if args.no_history else args.memory_dir)
        sys.exit(0 if final["official"]["success"] else 1)
    ok = asyncio.run(
        run(
            args,
            key,
            recorder=ActionRecorder,
            planner=partial(trial, ready_item=args.ready_item, frozen=frozen),
            extra_sources=sources(),
        )
    )
    if frozen is not None:
        from check_native_actions import finish_episode

        finish_episode(args.logs, None if args.no_history else args.memory_dir)
    sys.exit(0 if ok else 1)
