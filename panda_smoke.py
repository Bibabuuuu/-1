"""Offline smoke test for Panda + robosuite Lift with RGB-D and local checks."""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import robosuite
from PIL import Image
from robosuite.controllers import load_composite_controller_config
from scipy.spatial.transform import Rotation

CAMERA = "agentview"
IMAGE_SIZE = 320
SEED = 5
OPEN = -1.0
CLOSE = 1.0
POSITION_TOLERANCE_M = 0.008


def make_lift(*, horizon=500, seed=SEED):
    return robosuite.make(
        "Lift",
        robots="Panda",
        controller_configs=load_composite_controller_config("BASIC", "Panda"),
        initialization_noise=None,
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
        control_freq=20,
        horizon=horizon,
        hard_reset=False,
        seed=seed,
    )


def capture_rgbd(env, renderer, camera=CAMERA, *, scene_option=None):
    renderer.update_scene(env.sim.data._data, camera=camera, scene_option=scene_option)
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render().copy()
    finally:
        renderer.disable_depth_rendering()
    return rgb, depth


def unproject_pixels(env, depth, rows, cols, camera=CAMERA):
    camera_id = env.sim.model.camera_name2id(camera)
    fov_y = np.deg2rad(env.sim.model.cam_fovy[camera_id])
    height, width = depth.shape
    focal_pixels = 0.5 * height / np.tan(0.5 * fov_y)
    x = (cols + 0.5 - 0.5 * width) / focal_pixels
    y = -(rows + 0.5 - 0.5 * height) / focal_pixels
    camera_xyz = np.column_stack((x, y, -np.ones(len(rows)))) * depth[rows, cols, None]
    camera_rotation = env.sim.data.cam_xmat[camera_id].reshape(3, 3)
    return camera_xyz @ camera_rotation.T + env.sim.data.cam_xpos[camera_id]


def observe_cube(env, renderer):
    """Measure the top of the stock red cube from calibrated RGB-D."""
    rgb, depth = capture_rgbd(env, renderer)
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    rows, cols = np.nonzero((red > 70) & (red - green > 45) & (red - blue > 45))
    if len(rows) < 12:
        return None, rgb
    world_xyz = unproject_pixels(env, depth, rows, cols)
    top = world_xyz[world_xyz[:, 2] >= np.percentile(world_xyz[:, 2], 90) - 0.003]
    return np.median(top, axis=0), rgb


def move_to(
    env, goal, gripper, phase, allow_cube_contact=False, *, before_step=None, after_step=None,
    orientation=None, workpiece_geoms=None, position_tolerance=POSITION_TOLERANCE_M, max_steps=65, monitor_contacts=True,
):
    robot = env.robots[0]
    controller = robot.part_controllers["right"]
    site = robot.eef_site_id["right"]
    robot_geoms = set(robot.robot_model.contact_geoms) | set(robot.gripper["right"].contact_geoms)
    object_geoms = set(env.cube.contact_geoms if workpiece_geoms is None else workpiece_geoms)
    action = np.zeros(7)
    action[-1] = gripper

    for _ in range(max_steps):
        if before_step is not None:
            before_step()
        error = goal - env.sim.data.site_xpos[site]
        distance = float(np.linalg.norm(error))
        angle_error = np.zeros(3)
        if orientation is not None:
            measured = env.sim.data.site_xmat[site].reshape(3, 3)
            angle_error = Rotation.from_matrix(orientation @ measured.T).as_rotvec()
        if distance <= position_tolerance and np.linalg.norm(angle_error) <= 0.065:
            return round(distance * 1000, 2)

        # Panda BASIC uses a normalized operational-space delta.
        if controller.input_ref_frame == "base":
            error = np.asarray(controller.origin_ori).T @ error
            angle_error = np.asarray(controller.origin_ori).T @ angle_error
        scale = np.asarray(controller.output_max)
        limit = 0.35 if orientation is not None and gripper == CLOSE else 0.55
        action[:3] = np.clip(0.65 * error / scale[:3], -limit, limit)
        if orientation is not None:
            action[3:6] = np.clip(0.65 * angle_error / scale[3:6], -0.24, 0.24)
        env.step(action)
        if after_step is not None:
            after_step()
        for contact in env.sim.data.contact if monitor_contacts else ():
            g1 = env.sim.model.geom_id2name(contact.geom1)
            g2 = env.sim.model.geom_id2name(contact.geom2)
            if (g1 in robot_geoms) == (g2 in robot_geoms):
                continue
            other = g2 if g1 in robot_geoms else g1
            if allow_cube_contact and other in object_geoms:
                continue
            raise RuntimeError(f"{phase}: unexpected contact with {other}")
    raise RuntimeError(f"{phase}: target not reached within {max_steps} steps")


def approach(env, pregrasp, grasp):
    return {
        "pregrasp_error_mm": move_to(env, pregrasp, OPEN, "pregrasp"),
        "descend_error_mm": move_to(env, grasp, OPEN, "descend"),
    }


def grasp_waypoints(top, depth_m=0.023):
    # Stock Lift cube and the Panda fingers set this grasp depth.
    return top + [0, 0, 0.11], top - [0, 0, depth_m]


def inside_tabletop(env, target):
    edge = np.abs(target[:2] - np.asarray(env.table_offset)[:2])
    return bool(np.all(edge < np.asarray(env.table_full_size)[:2] / 2 - 0.025))


def preview_approach(env, pregrasp, grasp, *, seed=SEED):
    dry_run = make_lift(seed=seed)
    try:
        dry_run.reset()
        dry_run.sim.set_state(env.sim.get_state())
        dry_run.sim.forward()
        return approach(dry_run, pregrasp, grasp)
    finally:
        dry_run.close()


def hold(env, gripper, steps, *, after_step=None):
    action = np.zeros(7)
    action[-1] = gripper
    for _ in range(steps):
        env.step(action)
        if after_step is not None:
            after_step()


def finish_pick(env, renderer, initial_top, grasp, cube_z_start, *, lift_goal=None, require_contact=False):
    hold(env, CLOSE, 25)
    grasp_ok = True
    if require_contact:
        grasp_ok = bool(env._check_grasp(gripper=env.robots[0].gripper["right"], object_geoms=env.cube))
    lift_error = None
    if grasp_ok:
        goal = grasp + [0, 0, 0.10] if lift_goal is None else lift_goal
        lift_error = move_to(env, goal, CLOSE, "lift", allow_cube_contact=True)
    hold(env, CLOSE, 5)
    final_top, after = observe_cube(env, renderer)
    rise = None if final_top is None else float(final_top[2] - initial_top[2])
    ee = env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]]
    separation = None if final_top is None else float(np.linalg.norm(final_top[:2] - ee[:2]))
    verified = grasp_ok and rise is not None and rise >= 0.045 and separation <= 0.035
    result = {
        "lift_error_mm": lift_error,
        "rgbd_rise_mm": None if rise is None else round(rise * 1000, 2),
        "cube_to_gripper_horizontal_mm": None if separation is None else round(separation * 1000, 2),
        "outcome": "unknown" if rise is None else "grasped" if verified else "empty",
        "score_check": bool(env._check_success()),
        "score_check_cube_rise_mm": round(
            (float(env.sim.data.body_xpos[env.cube_body_id, 2]) - cube_z_start) * 1000, 2
        ),
    }
    if require_contact:
        result["lift_gate_passed"] = grasp_ok
    return result, after


def trial(mode, output):
    env = make_lift()
    env.reset()
    try:
        with mujoco.Renderer(env.sim.model._model, height=IMAGE_SIZE, width=IMAGE_SIZE) as renderer:
            # Lift spawns the block slightly above the table. Measure once it settles.
            hold(env, OPEN, 14)
            handoff_step = env.timestep
            initial_top, before = observe_cube(env, renderer)
            if initial_top is None:
                raise RuntimeError("initial red cube was not visible")
            cube_z_start = float(env.sim.data.body_xpos[env.cube_body_id, 2])
            target = initial_top.copy()
            if mode in {"empty", "blocked"}:
                target[1] += 0.14
            if mode == "outside":
                target[0] += 0.8
            pregrasp, grasp = grasp_waypoints(target)
            if mode == "blocked":
                grasp[2] = env.table_offset[2] - 0.015
            result = {"case": mode, "rgbd_top_xyz_m": initial_top.round(5).tolist()}

            if not inside_tabletop(env, target):
                result.update(
                    outcome="precheck_rejected", reason="outside tabletop",
                    live_steps=env.timestep - handoff_step,
                )
                return result

            try:
                result["preview"] = preview_approach(env, pregrasp, grasp)
            except RuntimeError as exc:
                result.update(
                    outcome="precheck_rejected", reason=str(exc),
                    live_steps=env.timestep - handoff_step,
                )
                return result

            result["live_approach"] = approach(env, pregrasp, grasp)
            verification, after = finish_pick(env, renderer, initial_top, grasp, cube_z_start)
            result.update(verification, live_steps=env.timestep - handoff_step)
            if mode == "normal":
                Image.fromarray(np.concatenate((before, after), axis=1)).save(output / "before-after.png")
            return result
    finally:
        env.close()


def main():
    output = Path(__file__).with_name("results")
    output.mkdir(exist_ok=True)
    summaries = []
    for mode in ("normal", "empty", "outside", "blocked"):
        result = trial(mode, output)
        print(json.dumps(result), flush=True)
        summaries.append(result)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    assert summaries[0]["outcome"] == "grasped" and summaries[0]["score_check"]
    assert summaries[1]["outcome"] == "empty" and not summaries[1]["score_check"]
    assert summaries[2]["outcome"] == "precheck_rejected" and summaries[2]["live_steps"] == 0
    assert summaries[3]["outcome"] == "precheck_rejected" and summaries[3]["live_steps"] == 0
    assert "contact" in summaries[3]["reason"]


if __name__ == "__main__":
    main()
