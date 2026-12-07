"""Replay and reuse one measured grasp-depth preference in its verified scope."""
from __future__ import annotations

import json
from pathlib import Path

SCOPE = {
    "robot": "Franka Panda with parallel jaws",
    "controller": "robosuite OSC_POSE",
    "scene": "robosuite Lift stock red cube",
    "approach": "calibrated top-down from a settled RGB-D observation",
}
SHALLOW_M = 0.002
DEEP_M = 0.023
PROBE_SEEDS = (5, 8)
HOLDOUT_SEED = 11


def rank_depths(candidates, scope, rule):
    """Reuse only a verified option the current planner can actually execute."""
    order = list(candidates)
    if not isinstance(rule, dict) or rule.get("status") != "verified" or rule.get("scope") != scope:
        return order
    preferred = rule.get("preferred_depth_m")
    if preferred in order:
        order.remove(preferred)
        order.insert(0, preferred)
    return order


def read_experience(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_json(path, value):
    stage = path.with_suffix(".pending")
    stage.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    stage.replace(path)


def verify_preference(rows):
    indexed = {(row["seed"], row["grasp_depth_m"]): row for row in rows}
    for seed in PROBE_SEEDS:
        shallow = indexed[(seed, SHALLOW_M)]
        deep = indexed[(seed, DEEP_M)]
        if shallow["score_check"] or not deep["score_check"] or deep["outcome"] != "grasped":
            raise RuntimeError(f"grasp-depth preference failed the controlled replay on seed {seed}")
    return {
        "status": "verified",
        "scope": SCOPE,
        "preferred_depth_m": DEEP_M,
        "rejected_depth_m": SHALLOW_M,
        "evidence": rows,
    }


def main():
    from panda_workflow import run_workflow

    output = Path(__file__).with_name("workflow-results")
    output.mkdir(exist_ok=True)
    probe = output / "depth-probe.json"

    def run_depth(seed, depth):
        result = run_workflow("experience", output, seed=seed, grasp_depth_m=depth)
        return {key: result.get(key) for key in (
            "seed", "grasp_depth_m", "outcome", "lift_gate_passed", "score_check", "rgbd_rise_mm"
        )}

    rows = read_experience(probe)
    if rows is None:
        rows = [run_depth(seed, depth) for seed in PROBE_SEEDS for depth in (SHALLOW_M, DEEP_M)]
        save_json(probe, rows)
    rule = verify_preference(rows)
    candidate = output / "grasp-experience-candidate.json"
    save_json(candidate, rule)
    restored = read_experience(candidate)
    proposed = (SHALLOW_M, DEEP_M)
    ranked = rank_depths(proposed, SCOPE, restored)
    other_object_order = rank_depths(proposed, {**SCOPE, "scene": "cup on a tray"}, restored)

    holdout = {
        "seed": HOLDOUT_SEED,
        "without_experience": run_depth(HOLDOUT_SEED, proposed[0]),
        "with_experience": run_depth(HOLDOUT_SEED, ranked[0]),
        "out_of_scope_order_kept": other_object_order == list(proposed),
    }
    rule["holdout"] = holdout
    accepted = (
        not holdout["without_experience"]["score_check"]
        and holdout["with_experience"]["score_check"]
        and holdout["with_experience"]["outcome"] == "grasped"
        and holdout["out_of_scope_order_kept"]
    )
    if not accepted:
        rule["status"] = "rejected"
    save_json(output / "grasp-experience.json", rule)
    print(json.dumps(holdout), flush=True)
    assert accepted, holdout


if __name__ == "__main__":
    main()
