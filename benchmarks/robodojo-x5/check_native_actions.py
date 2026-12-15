"""Reconstruct model choices, X5 command permits and observations locally. No API or simulator."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np

import native_actions as native
from action_execution import guard_command, monitor_held
from action_tools import ActionTools
from check_box_move import snapshot
from check_native_opening import rows, sha, verify_model, stamp
from check_native_withdraw import official_result, command
from check_skill_edit import frozen_scene, inputs as edit_inputs, replay as replay_edit
from offline_carry import digest
from withdraw_proposal import read, require, CAMERAS, tcp


def records(folder, name):
    path = folder / (name + ".jsonl")
    return rows(path) if path.exists() else []


def evidence_hashes(folder):
    return {p.name: sha(p) for p in sorted(folder.glob("*.json*")) if p.name != "verified-run.json"}


def failed_edit(folder):
    """Check the original rejected calls against the recorded replies, without executing archived code."""
    data = read(folder / "input.json")
    current, _ = edit_inputs(frozen_scene())
    require(digest(current) == digest(data), "unexpected failed edit task")
    turns, answer = verify_model(folder, data["frames"])
    calls = records(folder, "calls")
    assessment = read(folder / "assessment.json")
    require(
        answer["result"] == "hold"
        and assessment == dict(ready=False, executed_actions=0, calls=len(calls))
        and not records(folder, "actions"),
        "unexpected failed edit assessment",
    )
    reasons = []
    for row, turn in zip(calls, turns[:-1], strict=True):
        (part,) = turn["output"]
        require(
            row["tool"] == part["name"]
            and row["arguments"] == json.loads(part["arguments"])
            and row["start"] == row["step"] == data["context"]["observation"]["step"]
            and row["tool"] in {"read_skill", "save_skill", "preview_actions"},
            "unattributed failed edit call",
        )
        if row["tool"] == "preview_actions":
            require(not row["result"]["ok"] and row["result"]["sent"] == 0, "nonzero execution on failed edit")
            reasons.append(row["result"]["reason"])
    require(len(reasons) > 0, "no failed preview")
    return dict(
        run=folder.name,
        requested_edit=True,
        assessment=assessment,
        model=read(folder / "answer.json")["stats"],
        planner_decision=answer,
        rejected_previews=len(reasons),
        reasons=sorted(set(reasons)),
        host_error="NumPy scalars at the route input failed the native numeric type check.",
        hashes=evidence_hashes(folder),
        source_sha256=sha(folder / "action_motion.py"),
    )


def alternatives(edit, attempt):
    """Host-side comparisons on the same observation. These are not new planner calls."""
    ws = frozen_scene()
    _, tools = edit_inputs(ws)
    origin = ws.c.step
    original = tools.invoke("read_skill", dict(name="raise_then_shift"))
    saved = tools.invoke("save_skill", edit["arguments"])
    require(saved["ok"] and saved["parent"] == original["version"], "edited variant unavailable")
    # The same safe points are also submitted literally and as a separate function with no parent.
    source = edit["arguments"]["source"]
    independent = tools.invoke("save_skill", dict(source=source.replace("def ", "def alternative_", 1)))
    require(independent["ok"] and independent["mode"] == "new", "new route unavailable")
    actions = attempt["arguments"]["actions"]
    withdraw, move = (next(a for a in actions if a["op"] == op) for op in ("withdraw", "move"))
    points = next(part["points"] for part in attempt["result"]["detail"]["parts"] if part["op"] == "move")
    outcomes = {}
    for mode, route in [
        ("withdraw_only", None),
        ("direct", dict(skill="direct", goal=move["goal"])),
        ("raise_then_shift", dict(skill="raise_then_shift", goal=move["goal"])),
        ("edited", dict(skill=saved["name"], goal=move["goal"])),
        ("new", dict(skill=independent["name"], goal=move["goal"])),
        ("points", dict(points=points)),
    ]:
        request = [withdraw] if route is None else [withdraw, dict(op="move", arm=move["arm"], **route)]
        result = tools.invoke("preview_actions", dict(actions=request))
        outcomes[mode] = dict(
            ok=result["ok"],
            reason=result.get("reason"),
            steps=result.get("steps"),
            commands_sha256=result.get("commands_sha256"),
            parts=result.get("detail", {}).get("parts"),
            min_box_mm=result.get("detail", {}).get("gaps_mm", {}).get("hammer", {}).get("box"),
        )
    require(
        ws.c.step == ws.c.actions_sent == origin
        and outcomes["withdraw_only"]["ok"]
        and outcomes["edited"]["commands_sha256"] == attempt["result"]["commands_sha256"]
        and all(outcomes[k]["commands_sha256"] == outcomes["edited"]["commands_sha256"] for k in ("new", "points"))
        and tools.invoke("read_skill", dict(name="raise_then_shift")) == original,
        "changed inputs or command discrepancy",
    )
    return dict(source="offline host comparisons", new_commands_sent=0, cases=outcomes)


def cross_edit(folder):
    result = replay_edit(folder)
    require(result["ready"], "expected a successful maintenance test")
    calls = records(folder, "calls")
    edits = [c for c in calls if c["tool"] == "save_skill" and c["result"]["ok"]]
    attempts = [c for c in calls if c["tool"] == "preview_actions"]
    require(len(edits) == len(attempts) == 2, "expected two code and two target choices")
    cross = []
    for i, edit in enumerate(edits):
        for j, attempt in enumerate(attempts):
            ws = frozen_scene()
            _, tools = edit_inputs(ws)
            base = tools.invoke("read_skill", {"name": "raise_then_shift"})
            require(base["version"] == edit["arguments"]["parent"], "unexpected parent")
            entry = tools.invoke("save_skill", edit["arguments"])
            args = deepcopy(attempt["arguments"])
            move = next(a for a in args["actions"] if a["op"] == "move")
            move["skill"] = entry["name"]
            r = tools.invoke("preview_actions", args)
            cross.append(
                dict(
                    code=i + 1,
                    goal=j + 1,
                    ok=r["ok"],
                    reason=r.get("reason"),
                    min_box_mm=r["detail"]["gaps_mm"]["hammer"]["box"] if r["ok"] else None,
                )
            )
            require(base == tools.invoke("read_skill", {"name": "raise_then_shift"}), "original changed")
    return dict(
        run=folder.name,
        requested_edit=True,
        assessment=result,
        cross=cross,
        same_goal_controls=alternatives(edits[-1], attempts[-1]),
        model=read(folder / "answer.json")["stats"],
        tool_calls=[dict(tool=r["tool"], arguments=r["arguments"], ok=r["result"]["ok"]) for r in calls],
        hashes=evidence_hashes(folder),
    )


def historical_control():
    """Same entry point on two initial layouts, using measured contours from the layout audit."""
    results = []
    for seed, contact, center in [
        (0, [276, 213], [0, -105]),
        (0, [276, 213], [-6.5943, -83.808]),
        (2, [326, 220], [0, -105]),
    ]:
        c, params = snapshot(native.BASE / "console-logs", native.ASSETS, seed)
        c.actions_sent = c.ik_count = 0
        c.hold = None
        im = c.fast.observe()["rgb"]["cam_head"]
        from robodojo_box_vision import Box, calibrate_source

        rim, _ = calibrate_source(im, Box.from_pixels(params["box_rim_px"], im.shape))
        ws = native.Executor(c, 0, params["obstacles_px"], rim, initial=im)
        command = dict(op="box_lift", arm=params["arm"], wall_grasp_px=contact, target_xy_mm=center)
        result = ActionTools(ws).invoke("preview_actions", {"actions": [command]})
        results.append(
            dict(
                seed=seed,
                action=command,
                ok=result["ok"],
                reason=result.get("reason"),
                lift_steps=result.get("steps"),
                full_preview=result.get("detail", {}).get("total_steps"),
            )
        )
        require(c.step == 0 and c.actions_sent == 0 and not c.held_objects, "unexpected action")
    return results


class Recorded:
    def __init__(self, folder):
        self.folder = folder
        self.states = records(folder, "states")
        self.actions = records(folder, "actions")
        self.ik = records(folder, "ik")
        self.evidence = records(folder, "evidence")
        self.tick = 0
        self.reply = None
        seed = read(folder / "task.json")["seed"] if (folder / "memory.json").exists() else 2
        self.c, _ = snapshot(native.BASE / "console-logs", native.ASSETS, seed)
        c = self.c
        c.phase_name = "planner"
        c.revision = c.scene_version = c.event_id = 1
        c.ik_count = c.actions_sent = 0
        c.hold = c.dispatch = c.permit = c.lease = None
        c.preview = self.preview
        c.send_action = self.action
        c.evidence = self.check_entry
        self.observe(0)

    def check_entry(self, kind, **data):
        row = self.evidence[self.tick]
        self.tick += 1
        expect = dict(kind=kind, step=self.c.step, **data)
        require(
            digest({k: v for k, v in row.items() if k not in ("t", "monotonic_ns")}) == digest(expect),
            f"{kind} mismatch at {self.c.step}",
        )

    def observe(self, k):
        c = self.c
        row = self.states[k]
        require(row["step"] == k and row["layout"] == 0 and row["scene"] == 1, "state sequence")
        c.step, c.preview_version = k, k + 1
        images = {}
        for name in ("head", "left", "right"):
            path = self.folder / "frames" / f"{k:04d}-{name}.png"
            if name == "head":
                require(sha(path) == row["head_sha256"], "RGB digest")
            else:
                self.check_entry("wrist_frame", side=name, sha256=sha(path))
            key = "cam_head" if name == "head" else f"cam_{name}_wrist"
            images[key] = cv2.imread(str(path))[:, :, ::-1]
        c.frames = tuple((self.folder / "frames" / f"{k:04d}-cam_{name}.jpg").read_bytes() for name in CAMERAS)
        c.fast.observe().update(state=row["state"], rgb=images)
        return c.fast.observe()

    def preview(self, rev, arm, poses):
        c = self.c
        c.check(rev)
        row = self.ik[c.ik_count]
        c.ik_count += 1
        require(
            c.step == row["step"]
            and row["arm"] == arm
            and np.array_equal(row["poses"], poses)
            and row["index"] == c.ik_count
            and stamp(self.reply) <= stamp(row),
            "IK input changed",
        )
        return row["response"]

    def action(self, rev, **kwargs):
        c = self.c
        guard_command(c, rev, **kwargs)
        k = c.step
        row = self.actions[k]
        require(
            row["action"] == command(kwargs) and row["plan_id"] == c.lease.token and row["step"] == k,
            f"unapproved action {k}",
        )
        require(
            max(stamp(self.states[k]), stamp(self.reply)) <= stamp(row) <= stamp(self.states[k + 1]),
            "action clock",
        )
        c.actions_sent += 1
        obs = self.observe(k + 1)
        monitor_held(c, obs)
        return obs


def audit(folder):
    r = Recorded(folder)
    c = r.c
    current = (folder / "memory.json").exists()
    if current:
        from action_memory import restore

        frozen = restore(folder / "memory.json")
        task = read(folder / "task.json")
        require(
            task["seed"] == c.seed and task["layout"] == 0 and type(task["ready_item"]) is bool, "bad memory task"
        )
        ready_item = task["ready_item"]
        ws, tools, sent = native.learning_session(c, 1, frozen, ready_item)
    else:
        ws = native.Executor.opening(c, 1)
        tools = ActionTools(ws, execute=ws.execute)
        ready_item = read(folder / "input.json")["instructions"] == native.PROMPT + native.READY
        sent = native.inputs(ws, tools, ready_item)
    require(digest(sent) == digest(read(folder / "input.json")), "initial context")
    replies, final = verify_model(folder, sent["frames"])
    n = len(r.actions)
    end = read(folder / "end.json")
    require(
        n == end["step"] == end["issued"] == len(r.states) - 1
        and end["ik"] == len(r.ik)
        and end["seed"] == c.seed
        and end["layout"] == 0,
        "control count",
    )
    frames = sent["frames"]
    sequence = []
    for row, turn, later in zip(records(folder, "calls"), replies[:-1], replies[1:], strict=True):
        r.reply = turn
        (call,) = turn["output"]
        require(
            call["name"] == row["tool"]
            and json.loads(call["arguments"]) == row["arguments"]
            and turn["new_images"] == frames
            and row["start"] == c.step
            and stamp(turn) <= stamp(row) <= stamp(later),
            "unattributed tool call",
        )
        result = tools.invoke(call["name"], row["arguments"])
        require(
            digest(result) == digest(row["result"]) and row["step"] == c.step,
            f"unexpected result at {row['start']} for {row['tool']}",
        )
        visual = row["start"] != c.step or row["tool"] == "observe"
        frames = [native.digest(f) for f in c.frames] if visual else []
        require(frames == row["frames"], "visual feedback")
        if row["start"] != c.step:
            require(
                call["name"] == "execute_preview" and stamp(r.states[c.step]) <= stamp(row), "silent execution"
            )
        entry = dict(step=c.step, tool=row["tool"], arguments=row["arguments"], ok=result["ok"])
        if not result["ok"]:
            entry.update(reason=result["reason"])
        if "plan_id" in result:
            entry.update(
                plan_id=result["plan_id"], steps=result["steps"], commands_sha256=result["commands_sha256"]
            )
            if result["action"] == "motion":
                entry.update(parts=result["detail"]["parts"])
                if current and ws.held is not None:
                    entry.update(load=ws.held.item, load_arm=ws.held.arm.name)
        if current and row["tool"] == "recall" and result["ok"]:
            entry["returned_ids"] = [v["id"] for v in result["entries"]]
        sequence.append(entry)
    require(
        frames == replies[-1]["new_images"]
        and c.step == n
        and c.ik_count == len(r.ik)
        and r.tick == len(r.evidence),
        "incomplete feedback or evidence coverage",
    )
    outcome = native.verdict(ws, ready_item)
    require(
        digest(outcome) == digest(read(folder / "outcome.json"))
        and end["completed"] == (final["decision"] == "done" and outcome["reached"]),
        "end verdict",
    )
    stats = read(folder / "answer.json")["stats"]
    state_xyz = {arm: np.array([tcp(x["state"][arm + "_ee_pose"]) for x in r.states]) for arm in ("left", "right")}
    both = np.minimum(*[np.linalg.norm(np.diff(x, axis=0), axis=1) * 1000 for x in state_xyz.values()])
    grip = [g for g in r.evidence if g["kind"] == "grip"]
    stable = None
    if grip:
        require([g["step"] for g in grip] == list(range(grip[0]["step"], n + 1)), "missing grip checks")
        stable = dict(
            first=grip[0]["step"],
            samples=len(grip),
            width_mm=[round(f(g["width_mm"] for g in grip), 4) for f in (min, max)],
            p90_px_max=max(g["p90_px"] for g in grip),
        )
    from native_opening import check_stationary, stationary_items

    mask_checks = stationary_items(ws.initial, c.fast.observe()["rgb"]["cam_head"], ws.items)
    inconclusive = []
    for item, scores in mask_checks.items():
        try:
            check_stationary({item: scores})
        except ValueError:
            inconclusive.append(item)
    paired = []
    for entry in sequence:
        if len(entry.get("parts", [])) != 2:
            continue
        token = entry["plan_id"]
        steps = [a["step"] + 1 for a in r.actions if a["plan_id"] == token]
        if not steps:
            continue
        require(steps == list(range(entry["step"] + 1, entry["step"] + 1 + entry["steps"])), "partial paired move")
        sweeps = [v for v in r.evidence if v["kind"] == "sweep" and v["step"] in steps]
        require([v["step"] for v in sweeps] == steps, "missing paired sweep checks")
        active = [k for k in steps if both[k - 1] > 0.5]
        item = next(iter(outcome.get("held", {}).values()), None)
        paired.append(
            dict(
                plan_id=token,
                first_step=steps[0],
                last_step=steps[-1],
                both_tcp_gt_0_5mm_at=active,
                min_arm_gap_mm=min(x["gaps_mm"]["arms"] for x in sweeps),
                min_load_to_box_mm=min(x["gaps_mm"][item]["box"] for x in sweeps)
                if item and all(item in x["gaps_mm"] for x in sweeps)
                else None,
            )
        )
    return dict(
        run=folder.name,
        seed=end["seed"],
        layout=end["layout"],
        ready_item_required=ready_item,
        goal=sent["instructions"].splitlines()[0] + (native.READY if ready_item else ""),
        context_sources=[
            "revalidated opening silhouettes and rim",
            ("frozen memory " + frozen["mode"]) if current else "advisory prior box-wall contact fractions",
            "current head and wrist RGB and arm state",
        ],
        checked_actions=n,
        official=official_result(folder, n),
        model=stats,
        effort=sent["effort"],
        planning_seconds=round(sum(x["seconds"] for x in replies), 3),
        workspace_steps=n,
        ik=c.ik_count,
        tool_sequence=sequence,
        **(dict(memory=sent["context"]["memory"], source_snapshot=frozen["sha256"]) if current else {}),
        simultaneous_tcp_gt_0_5mm=int((both > 0.5).sum()),
        paired_moves=paired,
        grip=stable,
        planner_decision=final,
        outcome=outcome,
        terminal_texture_checks=mask_checks,
        terminal_stationarity_inconclusive=inconclusive,
        hashes=evidence_hashes(folder),
    )


def finish_episode(folder, directory):
    """No live memory is consulted while rechecking. Only the frozen, pre-run snapshot is replayed."""
    from action_memory import restore
    from experience_update import from_audit
    from robodojo_experience import Book, fingerprint, atomic

    frozen = restore(folder / "memory.json")
    result = audit(folder)
    output = folder / "verified-run.json"
    if output.exists():
        require(read(output) == result, "inconsistent prior episode audit")
    else:
        atomic(output, (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    if directory is None or frozen["mode"] == "off":
        return result
    ref = dict(
        identity=result["hashes"]["actions.jsonl" if result["checked_actions"] else "responses.jsonl"],
        audit_sha256=fingerprint(result),
        source_snapshot=frozen["sha256"],
        artifact=folder.name + "/verified-run.json",
    )
    start = read(folder / "input.json")["context"]["observation"]["box"]["box_rim_px"]
    row = from_audit(result, ref, start, frozen["snapshot"]["records"])
    book = Book(directory)
    added = book.append(row)
    snapshot = book.render()
    print(
        "verified",
        result["checked_actions"],
        "actions, learned",
        added,
        "episodes",
        len(snapshot["records"]),
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", nargs="*", type=Path, default=[])
    p.add_argument("--edit", type=Path)
    p.add_argument("--failed-edit", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    data = dict(controls=historical_control())
    if args.failed_edit:
        data["failed_edit"] = failed_edit(args.failed_edit)
    if args.edit:
        data["edit"] = cross_edit(args.edit)
    data["native"] = [audit(z) for z in args.native]
    args.out.write_bytes((json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    print("verified", len(data["native"]), "runs", sum(r["checked_actions"] for r in data["native"]), "commands")
