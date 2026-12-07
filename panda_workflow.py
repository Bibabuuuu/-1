"""Three-way fast/slow dispatch on the Panda Lift validation scene."""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from codex_recovery_decision import ask_codex
from panda_recovery import MAX_TARGET_DRIFT_M, OBSERVE_EVERY, SHIFT_AT_DESCENT_STEP, displace_cube
from panda_smoke import (
    IMAGE_SIZE,
    OPEN,
    SEED,
    finish_pick,
    grasp_waypoints,
    hold,
    inside_tabletop,
    make_lift,
    move_to,
    observe_cube,
    preview_approach,
)

# The local retry was verified at 140 mm. This deliberately bounded policy
# sends larger changes for reconsideration, even if the arm could still reach.
LOCAL_REPAIR_LIMIT_M = 0.16


class StaleDescent(RuntimeError):
    """Stop submitting the old approach when a new observation invalidates it."""


def target_changed(snapshot, current):
    return current is None or float(np.linalg.norm(snapshot - current)) > MAX_TARGET_DRIFT_M


def run_workflow(case, output, *, displacement_m=0.0, seed=SEED, grasp_depth_m=0.023, planner=ask_codex):
    env = make_lift(seed=seed, horizon=2000)
    env.reset()
    try:
        with mujoco.Renderer(env.sim.model._model, height=IMAGE_SIZE, width=IMAGE_SIZE) as renderer:
            hold(env, OPEN, 14)
            original_top, before = observe_cube(env, renderer)
            if original_top is None:
                return {"case": case, "outcome": "hold", "reason": "initial target not visible"}
            cube_z = float(env.sim.data.body_xpos[env.cube_body_id, 2])
            pregrasp, grasp = grasp_waypoints(original_top, grasp_depth_m)
            lift_goal = grasp + [0, 0, 0.10]
            result = {
                "case": case,
                "route": "direct",
                "seed": seed,
                "grasp_depth_m": grasp_depth_m,
                "model_calls": 0,
                "initial_top_m": original_top.round(5).tolist(),
                "planned_lift_before_approach_m": lift_goal.round(5).tolist(),
            }

            result["initial_preview"] = preview_approach(env, pregrasp, grasp, seed=seed)
            result["initial_pregrasp_error_mm"] = move_to(env, pregrasp, OPEN, "pregrasp")
            start_descent = env.timestep
            trigger_frame = None
            lost_samples = 0

            def monitor_descent():
                nonlocal trigger_frame, lost_samples
                elapsed = env.timestep - start_descent
                if displacement_m and elapsed == SHIFT_AT_DESCENT_STEP:
                    displace_cube(env, displacement_m)
                    result["disturbance_step"] = env.timestep
                if elapsed % OBSERVE_EVERY:
                    return

                top, frame = observe_cube(env, renderer)
                lost_samples = lost_samples + 1 if top is None else 0
                if top is None and lost_samples < 2:
                    return
                if target_changed(original_top, top):
                    trigger_frame = frame
                    result["detected_at_step"] = env.timestep
                    raise StaleDescent("target moved" if top is not None else "target not visible")

            planned_top = original_top
            try:
                result["descent_error_mm"] = move_to(env, grasp, OPEN, "descend", before_step=monitor_descent)
            except StaleDescent as error:
                result["stop_reason"] = str(error)
                result["old_steps_after_detection"] = env.timestep - result["detected_at_step"]
                hold(env, OPEN, 3)

                # Recover toward the already checked original hover pose.
                def retreat():
                    result["retreat_error_mm"] = move_to(env, pregrasp, OPEN, "retreat")

                fresh, frame = observe_cube(env, renderer)
                if fresh is None or not inside_tabletop(env, fresh):
                    retreat()
                    return {**result, "route": "hold", "outcome": "hold", "reason": "no in-bounds fresh target"}

                distance_m = float(np.linalg.norm(fresh[:2] - original_top[:2]))
                result["observed_shift_mm"] = round(distance_m * 1000, 2)
                result["local_repair_limit_mm"] = round(LOCAL_REPAIR_LIMIT_M * 1000, 2)
                if distance_m <= LOCAL_REPAIR_LIMIT_M:
                    result["route"] = "local_recompute"
                    retreat()
                else:
                    result["route"] = "slow_replan"
                    request = {
                        "goal": "lift the red cube",
                        "stage": "descent aborted because the target changed",
                        "reason_for_escalation": "target displacement exceeded the local retry limit",
                        "observation_step": env.timestep,
                        "prior_target_world_m": result["initial_top_m"],
                        "fresh_target_world_m": fresh.round(5).tolist(),
                        "fresh_target_within_workspace": True,
                        "available_recovery_skills": ["retry from a fresh grasp plan", "hold"],
                    }

                    def watch_while_waiting():
                        current, _ = observe_cube(env, renderer)
                        if target_changed(fresh, current):
                            return "scene changed while the model was deciding"
                        return None

                    result["model_calls"] += 1
                    slow = planner(
                        env, request, frame, safe_work=retreat, observe_while_holding=watch_while_waiting
                    )
                    result["slow_layer"] = {"request": request, **slow}
                    if slow.get("decision") != "retry":
                        return {**result, "outcome": "hold", "reason": slow.get("reason", "no valid slow plan")}

                planned_top, _ = observe_cube(env, renderer)
                if target_changed(fresh, planned_top) or not inside_tabletop(env, planned_top):
                    return {**result, "outcome": "hold", "reason": "fresh measurement invalidated retry"}
                pregrasp, grasp = grasp_waypoints(planned_top, grasp_depth_m)
                lift_goal = grasp + [0, 0, 0.10]
                try:
                    result["retry_preview"] = preview_approach(env, pregrasp, grasp, seed=seed)
                except RuntimeError as error:
                    return {**result, "outcome": "hold", "reason": f"retry failed local preview: {error}"}
                result["new_top_m"] = planned_top.round(5).tolist()
                result["retry_lift_planned_m"] = lift_goal.round(5).tolist()
                result["retry_pregrasp_error_mm"] = move_to(env, pregrasp, OPEN, "retry pregrasp")
                result["retry_descent_error_mm"] = move_to(env, grasp, OPEN, "retry descend")

            close_top, _ = observe_cube(env, renderer)
            result["close_gate_passed"] = not target_changed(planned_top, close_top)
            if not result["close_gate_passed"]:
                hold(env, OPEN, 3)
                return {**result, "outcome": "hold", "reason": "target changed before closing"}
            verification, after = finish_pick(
                env, renderer, planned_top, grasp, cube_z, lift_goal=lift_goal, require_contact=True
            )
            result.update(verification)
            if trigger_frame is not None:
                Image.fromarray(np.concatenate((before, trigger_frame, after), axis=1)).save(output / f"{case}.png")
            return result
    finally:
        env.close()


def main():
    from panda_experience import SCOPE, rank_depths, read_experience

    output = Path(__file__).with_name("workflow-results")
    output.mkdir(exist_ok=True)
    candidate_depths = (0.023, 0.002)
    rule = read_experience(output / "grasp-experience.json")
    ranked_depths = rank_depths(candidate_depths, SCOPE, rule)
    records = []
    for case, shift in (("direct", 0.0), ("local_recompute", 0.14), ("slow_replan", 0.22)):
        result = run_workflow(case, output, displacement_m=shift, grasp_depth_m=ranked_depths[0])
        result["verified_experience_available"] = (
            isinstance(rule, dict) and rule.get("status") == "verified" and rule.get("scope") == SCOPE
        )
        records.append(result)
        print(json.dumps(result), flush=True)
    (output / "workflow.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    direct, local, slow = records
    for expected, record in zip(("direct", "local_recompute", "slow_replan"), records):
        assert record["route"] == expected, record
        assert record["close_gate_passed"] and record["lift_gate_passed"], record
        assert record["outcome"] == "grasped" and record["score_check"], record
    assert direct["model_calls"] == local["model_calls"] == 0
    assert local["old_steps_after_detection"] == slow["old_steps_after_detection"] == 0
    assert slow["model_calls"] == 1 and slow["slow_layer"]["decision"] == "retry"
    assert slow["slow_layer"]["safe_work_overlapped"], slow
    assert slow["slow_layer"]["observation_checks_while_holding"] > 0, slow


if __name__ == "__main__":
    main()
