"""Interruption and retry in a controlled Panda Lift disturbance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from panda_smoke import (
    IMAGE_SIZE,
    OPEN,
    approach,
    finish_pick,
    grasp_waypoints,
    hold,
    inside_tabletop,
    make_lift,
    move_to,
    observe_cube,
    preview_approach,
)

SHIFT_M = 0.14
SHIFT_AT_DESCENT_STEP = 5
OBSERVE_EVERY = 2
MAX_TARGET_DRIFT_M = 0.035


class CancelDescent(RuntimeError):
    """The observed scene invalidated the current target."""


def eef_position(env):
    return env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]].copy()


def displace_cube(env, distance_m=SHIFT_M):
    """Inject a fixture fault. Detection uses a subsequent RGB-D frame."""
    joint = env.cube.joints[0]
    pose = env.sim.data.get_joint_qpos(joint).copy()
    pose[1] += distance_m
    env.sim.data.set_joint_qpos(joint, pose)
    env.sim.forward()


def run_episode(case, output, decide_recovery=None):
    env = make_lift(horizon=2000 if decide_recovery is not None else 500)
    env.reset()
    try:
        with mujoco.Renderer(env.sim.model._model, height=IMAGE_SIZE, width=IMAGE_SIZE) as renderer:
            hold(env, OPEN, 14)
            initial_top, before = observe_cube(env, renderer)
            if initial_top is None:
                raise RuntimeError("the initial cube is not visible")
            cube_z = float(env.sim.data.body_xpos[env.cube_body_id, 2])
            pregrasp, grasp = grasp_waypoints(initial_top)
            result = {"case": case, "initial_top_m": initial_top.round(5).tolist()}
            result["initial_preview"] = preview_approach(env, pregrasp, grasp)
            move_to(env, pregrasp, OPEN, "pregrasp")
            descent_start = env.timestep
            detection_frame = None
            missing_frames = 0

            def monitor():
                nonlocal detection_frame, missing_frames
                elapsed = env.timestep - descent_start
                if case != "stable" and elapsed == SHIFT_AT_DESCENT_STEP:
                    displace_cube(env)
                    result["disturbance_step"] = env.timestep
                if case == "keep_old_plan" or elapsed % OBSERVE_EVERY != 0:
                    return

                observed, frame = observe_cube(env, renderer)
                if observed is None:
                    missing_frames += 1
                    if missing_frames < 2:
                        return
                    reason = "target_lost"
                    shift = None
                else:
                    missing_frames = 0
                    shift = float(np.linalg.norm(observed[:2] - initial_top[:2]))
                    if shift <= MAX_TARGET_DRIFT_M:
                        return
                    reason = "target_moved"
                detection_frame = frame
                result["stop"] = {
                    "reason": reason,
                    "step": env.timestep,
                    "measured_shift_mm": None if shift is None else round(shift * 1000, 2),
                }
                raise CancelDescent(reason)

            try:
                move_to(env, grasp, OPEN, "descend", before_step=monitor)
            except CancelDescent:
                stop = result["stop"]
                stop_xyz = eef_position(env)
                stop["old_steps_after_detection"] = env.timestep - stop["step"]
                stop["detection_delay_sim_steps"] = (
                    stop["step"] - result["disturbance_step"] if "disturbance_step" in result else None
                )
                hold(env, OPEN, 3)
                stop["hold_drift_mm"] = round(float(np.linalg.norm(eef_position(env) - stop_xyz)) * 1000, 2)
                result["retreat_error_mm"] = move_to(env, pregrasp, OPEN, "retreat")

                fresh_top, fresh_frame = observe_cube(env, renderer)
                if fresh_top is None or not inside_tabletop(env, fresh_top):
                    return {**result, "outcome": "hold", "reason": "no valid fresh target"}
                result["fresh_top_m"] = fresh_top.round(5).tolist()
                pregrasp, grasp = grasp_waypoints(fresh_top)
                try:
                    result["retry_preview"] = preview_approach(env, pregrasp, grasp)
                except RuntimeError as error:
                    return {**result, "outcome": "hold", "reason": str(error)}
                if decide_recovery is not None:
                    packet = {
                        "goal": "lift the red cube",
                        "reason_for_stop": stop["reason"],
                        "observation_sim_step": env.timestep,
                        "prior_target_world_m": result["initial_top_m"],
                        "fresh_target_world_m": result["fresh_top_m"],
                        "retreated_to_pregrasp": True,
                        "fresh_target_within_workspace": True,
                        "local_approach_preview_passed": True,
                    }
                    decision = decide_recovery(env, packet, fresh_frame)
                    result["slow_layer"] = {"request": packet, **decision}
                    if decision["decision"] != "retry":
                        return {**result, "outcome": "hold", "reason": decision["reason"]}

                    current_top, _ = observe_cube(env, renderer)
                    if (
                        current_top is None or not inside_tabletop(env, current_top)
                        or np.linalg.norm(current_top - fresh_top) > MAX_TARGET_DRIFT_M
                    ):
                        return {**result, "outcome": "hold", "reason": "scene changed during model wait"}
                    fresh_top = current_top
                    pregrasp, grasp = grasp_waypoints(fresh_top)
                    try:
                        result["post_model_preview"] = preview_approach(env, pregrasp, grasp)
                    except RuntimeError as error:
                        return {**result, "outcome": "hold", "reason": str(error)}
                    result["post_model_observation_step"] = env.timestep
                result["retry_approach"] = approach(env, pregrasp, grasp)
                initial_top = fresh_top

            verification, after = finish_pick(env, renderer, initial_top, grasp, cube_z)
            result.update(verification)
            if detection_frame is not None:
                Image.fromarray(np.concatenate((before, detection_frame, after), axis=1)).save(
                    output / f"{case}.png"
                )
            return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex", action="store_true", help="run one recovery with the logged-in Codex CLI")
    args = parser.parse_args()
    output = Path(__file__).with_name("recovery-results")
    output.mkdir(exist_ok=True)
    if args.codex:
        from codex_recovery_decision import ask_codex

        result = run_episode("codex_retry", output, decide_recovery=ask_codex)
        print(json.dumps(result), flush=True)
        (output / "model.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        assert result["slow_layer"]["decision"] == "retry", result["slow_layer"]
        assert result["outcome"] == "grasped" and result["score_check"], result
        return

    results = []
    for case in ("stable", "keep_old_plan", "local_retry"):
        result = run_episode(case, output)
        results.append(result)
        print(json.dumps(result), flush=True)
    (output / "local.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    stable, keep_old_plan, retry = results
    assert "stop" not in stable and stable["outcome"] == "grasped" and stable["score_check"]
    assert keep_old_plan["outcome"] == "empty" and not keep_old_plan["score_check"]
    assert retry["stop"]["reason"] == "target_moved"
    assert retry["stop"]["old_steps_after_detection"] == 0
    assert retry["outcome"] == "grasped" and retry["score_check"]


if __name__ == "__main__":
    main()
