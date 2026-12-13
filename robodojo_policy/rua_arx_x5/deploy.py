"""Declare the action representation before entering the official loop."""

from XPolicyLab.policy.demo_policy.deploy import eval_one_episode as run_official_episode


def eval_one_episode(TASK_ENV, model_client):
    TASK_ENV.action_type = model_client.call(func_name="get_action_type")
    run_official_episode(TASK_ENV=TASK_ENV, model_client=model_client)
