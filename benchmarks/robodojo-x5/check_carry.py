"""Reproduce offline X5 held-translation checks. No network or simulator."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import hold_clearance as hold
from offline_carry import OfflineCarry, digest, initial, read_skill
from robodojo_box_x5 import load_model

BASE = ROOT / "pack-results/robodojo-official"
ASSETS = BASE / "upstream/RoboDojo"
ARCHIVE = BASE / "console-logs/native-clear-20261214/02"

# These are authored interface fixtures, not output from a planner.
NEW = """def arc(start, goal):
    x = (start[0] + goal[0]) / 2
    y = (start[1] + goal[1]) / 2
    return [(x, y, goal[2] + 0.012), goal]
"""
BLOCKED = """def detour(start, goal):
    return [(-0.14, -0.168, 1.02), goal]
"""


def require(value, label):
    if not value:
        raise ValueError(label)


def check_archive(folder):
    obs = json.loads((HERE / "carry-start.json").read_bytes())
    trial = json.loads((HERE / (obs["trial"] + ".json")).read_bytes())

    def rows(name):
        data = (folder / name).read_bytes()
        require(sha256(data).hexdigest() == trial["hashes"][name], name)
        return [json.loads(line) for line in data.splitlines()]

    states = rows("states.jsonl")
    call = rows("calls.jsonl")[obs["preview_call_index"]]
    action = rows("actions.jsonl")[obs["step"] - 1]
    lift = next(x for x in trial["checks"] if x.get("phase") == "test_lift")
    closed = next(x for x in trial["checks"] if x.get("phase") == "close")
    require(call["arguments"] == trial["calls"][obs["preview_call_index"]]["arguments"]
            and call["result"]["plan_id"] == action["plan_id"]
            and call["result"]["box"]["box_rim_px"] == obs["box_rim_px"], "grasp trace")
    require(lift["step"] == obs["step"] == action["step"] + 1
            and obs["revision"] == lift["revision"] and obs["scene"] == lift["scene"]
            and obs["state"] == states[obs["step"]]["state"]
            and obs["pick"] == states[closed["step"]]["state"]["left_ee_pose"]
            and [obs["grip_command"]] == action["action"]["left_ee_joint_state"], "grasp state")

    # The extracted direct policy must leave the archived native geometry intact.
    start = states[0]
    image = (folder / "frames/0000-head.png").read_bytes()
    require(sha256(image).hexdigest() == start["head_sha256"], "initial head image")
    head = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    start["rgb"] = dict(cam_head=head[:, :, ::-1])
    *_, poses, steps = hold.geometry(start, **call["arguments"])
    old = rows("ik.jsonl")[int(action["plan_id"].split("-")[-1])-1]
    require(steps == call["result"]["steps"] and np.array_equal(poses, old["poses"]), "original route changed")


def examples():
    skill = read_skill()
    edit = skill["source"].replace("return [goal]", "via = (start[0], start[1], goal[2])\n    return [via, goal]")
    return {"direct": {}, "edited": dict(source=edit, parent=skill["version"]), "new": dict(source=NEW)}


def run(model, trace=None):
    obs, goal = initial()
    result = dict(scope="offline X5 FK mock, authored examples, no planner or simulator",
                  trial=obs["trial"], step=obs["step"], goal_link6_m=goal, routes=[], rejected=[])
    for mode, draft in examples().items():
        host = OfflineCarry(model, obs)
        preview = host.preview(goal, **draft)
        require(host.obs == obs and not host.sent, "preview changed the scene")
        after = host.execute(preview["plan_id"])
        err = np.linalg.norm(np.array(after["state"]["left_ee_pose"][:3]) - goal)
        require(mode == preview["mode"] and after["step"] == obs["step"] + preview["steps"]
                and digest(host.sent) == preview["commands_sha256"] and err < .002, "route mismatch")
        for command in host.sent:
            require(command["left_ee_joint_state"] == [obs["grip_command"]]
                    and command["right_arm_joint_state"] == obs["state"]["right_arm_joint_state"]
                    and command["right_ee_joint_state"] == obs["state"]["right_ee_joint_state"], "grip changed")
        result["routes"].append(dict(**preview, sent=len(host.sent), sent_sha256=digest(host.sent),
                                     end_error_mm=round(1000*float(err), 4)))
        if trace is not None:
            trace[mode] = host.sent
    require(len({r["sent_sha256"] for r in result["routes"]}) == 3, "expected three different routes")

    for name, reason in (("unreachable", "逆解失败"), ("arm_collision", "箱体或翻盖"),
                         ("payload_collision", "持物与箱壁"), ("stale", "过期"), ("grip_changed", "过期")):
        host = OfflineCarry(model, obs)
        try:
            if name == "unreachable":
                host.preview((.7, -.2, 1.02))
            elif name == "arm_collision":
                host.preview((-.16, -.05, .975))
            elif name == "payload_collision":
                host.preview(goal, BLOCKED)
            else:
                ticket = host.preview(goal)["plan_id"]
                if name == "stale":
                    host.obs["revision"] += 1
                else:
                    host.obs["held"].clear()
                host.execute(ticket)
        except ValueError as exc:
            require(reason in str(exc) and not host.sent, f"unexpected {name}: {exc}")
            result["rejected"].append(dict(case=name, reason=str(exc), sent=len(host.sent)))
        else:
            raise ValueError(f"{name} was not rejected")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ASSETS)
    parser.add_argument("--archive", type=Path, help="also verify input against the original local trace")
    parser.add_argument("--trace", type=Path, help="new JSON file for full simulated commands")
    parser.add_argument("--summary", type=Path, help="new JSON file for the compact audit")
    args = parser.parse_args()
    if args.archive:
        check_archive(args.archive)
        print("Original archive matched")
    trace = {}
    result = run(load_model(args.root), trace)
    for row in result["routes"]:
        print(row["mode"], row["sent"], "steps,", row["end_error_mm"], "mm FK error")
    print(len(result["rejected"]), "rejected, zero commands")
    for file, data in ((args.summary, result), (args.trace, trace)):
        if file:
            with file.open("x", encoding="utf8", newline="\n") as out:
                json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
                out.write("\n")
