"""Offline checks of the X5 simulation trace. No simulator or robot connection."""
from hashlib import sha256
import json
from math import dist, hypot
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("left", "right")


def read(name):
    return json.loads((ROOT / name).read_bytes())


def check(ok, context):
    if not ok:
        raise ValueError(context)


def center(state, arm):
    """Transform the link-local pad midpoint (145, 0, -1.44) mm into world mm."""
    px, py, pz, *quat = state[arm + "_ee_pose"]
    norm = hypot(*quat)
    w, x, y, z = (q / norm for q in quat)
    return (
        1000 * px + 145 * (1 - 2 * (y*y + z*z)) - 2.88 * (x*z + w*y),
        1000 * py + 290 * (x*y + w*z) - 2.88 * (y*z - w*x),
        1000 * pz + 290 * (x*z - w*y) - 1.44 * (1 - 2 * (x*x + y*y)),
    )


def main():
    runs = read("runs.json")
    moves = read("executedPlan.json")["moves"]
    states = [json.loads(line) for line in (ROOT / "states.jsonl").read_bytes().splitlines()]
    trace, audit, repeat = (read(name) for name in ("trace.json", "audit.json", "reproduced.json"))
    check((len(runs), len(moves), len(states)) == (2, 1235, 1236), "unexpected run size")
    check(trace["seed"] == repeat["initial"]["seed"] == 2, "unexpected seed")
    for run in runs:
        for key, name in (("actions", "executedPlan.json"), ("states", "states.jsonl")):
            check(sha256((ROOT / name).read_bytes()).hexdigest() == run[key + "_sha256"], name)
        check(run["actions_sha256"] == trace["sha256"], "action digest")
        check(run["end"]["code"] == 0 and run["end"]["step"] == len(moves), "episode end")
        check(run["result"] == audit["raw"] == repeat["raw_score"] ==
              {"score": 1.0, "layout_id": 0, "success": True}, "official result")
    for i, move in enumerate(moves):
        for arm in ARMS:
            check(len(move["joints"][arm]) == 6 and 0 <= move["grippers"][arm] <= 1, i)
            if arm in move["hold"]:
                lo, hi = move["hold"][arm]
                gap = states[i + 1][arm + "_gripper_width_m"][0] * 1000
                check(lo < gap < hi, f"step {i + 1}, {arm} grasp width")
    gates = repeat["checkpoints"]
    check(len(gates) == 29 and gates[-1]["step"] == len(moves), "checkpoint coverage")
    for gate in gates:
        check(max(gate["mae"].values()) <= 8 and gate["max_link_delta_mm"] <= 2
              and gate["max_width_delta_mm"] <= 2, gate["step"])
    points = [[center(s, arm) for arm in ARMS] for s in states]
    parallel = [all(dist(u, v) > 0.5 for u, v in zip(a, b)) for a, b in zip(points, points[1:])]
    for window in audit["motion"]:
        start, end = window["start"], window["end"]
        check(sum(parallel[start:end]) == window["both"], f"motion {start}-{end}")
    print(f"Verified {len(moves)} actions, {len(states)} states, {len(gates)} checkpoints.")
    print(f"Both arms moving in steps 779-1009: {sum(parallel[779:1009])}/230.")
    print("Recorded results: 100/100 twice on seed 2, layout 0.")


if __name__ == "__main__":
    main()
