"""X5 regression fixture. Fixed test inputs, frozen images, perfect tracking. Never a planner run."""

import argparse
import json
from pathlib import Path

import cv2

from action_execution import guard_command
from action_memory import freeze
from check_box_move import snapshot
from check_native_actions import records
from check_native_opening import sha
from native_opening import ASSETS, BASE, require, box
from pack_geometry import SHAPE, ARMS
from pack_routes import prepare_pick
from pack_session import session, PACKING_REVISION
from withdraw_proposal import read

# This file is never imported by the planner. The cases exercise different operations on each hand.
FIXTURES = (
    [dict(op="place", arm="left", offset_mm=[0, 7]), dict(op="pick", arm="right", item="car", fraction=0.42)],
    [
        dict(op="place", arm="right", offset_mm=[0, -20]),
        dict(op="pick", arm="left", item="electric_toothbrush", fraction=0.62),
    ],
    [dict(op="place", arm="left", offset_mm=[0, 44]), dict(op="pick", arm="right", item="shoe", fraction=0.58)],
    [dict(op="place", arm="right", offset_mm=[0, 15]), dict(op="home", arm="left")],
    [dict(op="home", arm="right")],
)


def fixture():
    logs = BASE / "console-logs"
    old = logs / "action-skills-20261215/ready01"
    states = records(old, "states")
    end = read(old / "end.json")
    require(end["step"] == 394 and end["completed"] and end["stage"] == "done", "wrong handoff")
    evidence = records(old, "evidence")
    wrists = {(e["step"], e["side"]): e["sha256"] for e in evidence if e["kind"] == "wrist_frame"}

    def image(k, side):
        f = old / "frames" / f"{k:04d}-{side}.png"
        require(sha(f) == (states[k]["head_sha256"] if side == "head" else wrists[k, side]), "changed RGB")
        return cv2.imread(str(f))[:, :, ::-1]

    def obs(k):
        rgb = {"cam_head": image(k, "head")}
        rgb.update({f"cam_{arm}_wrist": image(k, arm) for arm in ARMS})
        return dict(state=states[k]["state"].copy(), rgb=rgb)

    c, _ = snapshot(logs, ASSETS, 2)
    c.actions_sent = c.ik_count = 0
    c.phase_name = "planner"
    c.packing_revision = PACKING_REVISION
    c.hold = c.lease = c.dispatch = c.permit = None
    c.fast.observe().update(obs(0))
    checks = []
    c.evidence = lambda kind, **kw: checks.append(dict(kind=kind, step=c.step, **kw))
    w, t, _ = session(c, 0, freeze(dict(format=1, records=[], skipped=[]), "off"))
    calls = records(old, "calls")
    executed = next(x for x in calls if x["tool"] == "execute_preview" and x["result"]["ok"])
    choice = next(x for x in calls if x["result"].get("plan_id") == executed["arguments"]["plan_id"])
    (pick,) = choice["arguments"]["actions"]
    closed = next(x["step"] for x in evidence if x["kind"] == "grip")
    require(pick["item"] == "hammer" and pick["arm"] == "left", "missing verified hold")
    ct = prepare_pick(w, pick, w.origins, lambda a, p: c.preview(0, a, p))
    h = ct.load
    h.attach(obs(closed))
    h.stage = "transported"
    h.grip_command = records(old, "actions")[-1]["action"]["left_ee_joint_state"][0]
    h.prepared = (h.measured_at_close,)
    c.held_objects["left"] = c.hold = h
    c.step = c.actions_sent = end["step"]
    c.preview_version = c.step + 1
    c.fast.observe().update(obs(c.step))
    w.rim = box.Box.from_pixels(end["measurement"]["box_rim_px"], SHAPE)
    initial = w.observe()
    w.state_key()

    def synthetic(revision, **kw):
        # No Console exchange, physics, score, new images, saved motion or live credentials.
        guard_command(c, revision, **kw)
        plan = kw["motion"]
        c.step += 1
        c.actions_sent += 1
        c.preview_version += 1
        k = c.step - c.lease.start
        now = c.fast.observe()
        for arm, col in zip(ARMS, (6, 13)):
            # The static camera cannot see a new grip. Use a frozen archived
            # contact texture only to exercise the state transitions.
            ct = plan.contacts.get(arm)
            if ct and ct.close and k == ct.lift + ct.segment.delay:
                prior = {"car": 379, "shoe": 823, "electric_toothbrush": 631}[ct.load.item]
                path = logs / "four-items-20261213" / "raw" / f"{prior:04d}-cam_{arm}_wrist.png"
                now["rgb"][f"cam_{arm}_wrist"] = cv2.imread(str(path))[:, :, ::-1]
            now["state"][arm + "_ee_pose"] = plan.poses[arm][k - 1].tolist()
            now["state"][arm + "_arm_joint_state"] = kw["joints"][arm]
            now["state"][arm + "_gripper_width_m"] = [float(plan.path[k, col])]
            now["state"][arm + "_ee_joint_state"] = [kw["grippers"][arm]]
        return now

    c.send_action = synthetic
    report = []
    for actions in FIXTURES:
        pre = t.invoke("preview_actions", dict(actions=actions))
        require(pre["ok"], f"fixture {len(report)}: {pre.get('reason')}")
        k = c.step
        reply = t.invoke("execute_preview", dict(plan_id=pre["plan_id"]))
        require(reply["ok"] and c.step == k + pre["steps"], "mock step discrepancy")
        report.append(
            dict(
                inputs=actions,
                start=k,
                end=c.step,
                detail=pre["detail"]["parts"],
                held=reply["observation"]["held"],
                minimum_mm=reply["evidence"]["minimum_mm"],
            )
        )
    result = w.outcome()
    require(
        result["reached"] and len([e for e in checks if e["kind"] == "pack_sweep"]) == c.step - 394,
        "incomplete idealized fixture",
    )
    return dict(
        mode="offline fixture only",
        packing_revision=PACKING_REVISION,
        source="action-skills-20261215/ready01",
        limits="Frozen RGB, ideal arm and jaw states, estimated landings. No physics, policy, score or real actions.",
        sha256=sha(old / "states.jsonl"),
        initial=initial,
        fixture=report,
        ideal_end=c.step,
        physical_actions=0,
        official=None,
        estimate=result,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    result = fixture()
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("ideal end", result["ideal_end"], "sent", result["physical_actions"])
