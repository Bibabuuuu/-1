"""RoboDojo's interactive participant policy loop."""

from XPolicyLab.utils.action_chunks import validate_action_chunk
from XPolicyLab.utils.process_data import encode_image_bit

from .path_preview import preview_path


def send_observation(env, client):
    obs = env.get_obs()
    manager = env.robot_manager
    widths = {}
    for arm in ("left", "right"):
        robot = manager.get_robot_by_arm_name(f"{arm}_arm")
        fingers = manager.get_end_effector_real_val(robot, [0])[0]
        # Both X5 prismatic joints open outwards. The pad gap at q=0 is 0.807 mm.
        widths[arm] = max(0.0, float(sum(fingers)) + 0.000807)
    obs["operator_session"] = {
        "step": int(env.take_action_cnt[0]),
        "limit": int(env.step_lim),
        "layout": int(env.env_seeds[0]),
        "gripper_width_m": widths,
    }
    for camera in obs["vision"].values():
        camera["color"] = encode_image_bit(camera["color"], quality=88)
    client.call(func_name="update_obs", obs=obs)


def eval_one_episode(TASK_ENV, model_client):
    TASK_ENV.action_type = model_client.call(func_name="get_action_type")
    model_client.call(func_name="reset")
    send_observation(TASK_ENV, model_client)
    while not TASK_ENV.is_episode_end():
        reply = model_client.call(func_name="next_action")
        if reply["restart"]:
            return
        if "preview" in reply:
            try:
                result = preview_path(TASK_ENV, reply["preview"])
            except (RuntimeError, ValueError, KeyError, AttributeError) as error:
                result = {"ok": False, "reason": str(error)}
            model_client.call(func_name="preview_result", obs=result)
            continue
        actions = reply["actions"]
        if not actions:
            continue
        TASK_ENV.action_type = TASK_ENV.get_action_type(actions[0])
        validate_action_chunk(actions, TASK_ENV)
        TASK_ENV.take_action(actions[0])
        send_observation(TASK_ENV, model_client)
