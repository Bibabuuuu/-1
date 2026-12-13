"""RUA action tools at the RoboDojo ARX X5 public policy boundary."""

import numpy as np

from XPolicyLab.utils.process_data import get_robot_action_dim_info, get_robot_state_schema

ARMS = ("left", "right")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def vector(key, value, width):
    if isinstance(value, (list, tuple)) and any(isinstance(item, (bool, np.bool_)) for item in value):
        raise ValueError(f"{key} must contain numbers")
    array = np.asarray(value)
    if array.shape != (width,) or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{key} must contain {width} finite numbers")
    array = array.astype(float)
    if key.endswith("_ee_pose") and np.linalg.norm(array[3:]) <= 1e-6:
        raise ValueError(f"{key} must contain a nonzero wxyz quaternion")
    return array.tolist()


class ArxX5FastLayer:
    def __init__(self, action_type):
        dimension_info = get_robot_action_dim_info("arx_x5")
        self.action_schema = get_robot_state_schema(action_type, dimension_info)
        self.joint_schema = get_robot_state_schema("joint", dimension_info)
        self.state_schema = {
            **get_robot_state_schema("joint", dimension_info),
            **get_robot_state_schema("ee", dimension_info),
        }
        self.arm_keys = {
            arm: f"{arm}_{'ee_pose' if action_type == 'ee' else 'arm_joint_state'}"
            for arm in ARMS
        }
        self.reset()

    def reset(self):
        self.observation = None

    def update_obs(self, obs):
        """Save one synchronized observation already decoded by XPolicyLab."""
        self.observation = None
        state = {
            key: vector(key, obs["state"][key], width)
            for key, width in self.state_schema.items()
        }
        widths = obs.get("operator_session", {}).get("gripper_width_m", {})
        for arm in self.arm_keys.keys() & widths.keys():
            key = f"{arm}_gripper_width_m"
            state[key] = vector(key, [widths[arm]], 1)
        vision = {}
        for camera in CAMERAS:
            rgb = np.asarray(obs["vision"][camera]["color"])
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                raise ValueError(f"{camera} must contain a uint8 RGB image")
            image = rgb.copy()
            image.setflags(write=False)
            vision[camera] = image
        self.observation = {
            "state": state,
            "rgb": vision,
            "instruction": obs.get("instruction"),
            "detailed_instruction": (obs.get("extra_info") or {}).get("detailed_instruction"),
        }

    def observe(self):
        observation = self.observation
        if observation is None:
            raise RuntimeError("RoboDojo has not supplied an observation for this episode")
        return {
            **observation,
            "state": {key: value.copy() for key, value in observation["state"].items()},
            "rgb": observation["rgb"].copy(),
        }

    def action(self, *, arm_targets=None, gripper_targets=None, joint=False):
        """Build one official action. Unspecified targets hold their last observed state.

        Arm targets are joint radians in joint mode, or xyz in metres and wxyz
        quaternions in ee mode. The origin is the scene's origin. Gripper values
        are normalized commands (0 closed, 1 open).
        """
        observation = self.observation
        if observation is None:
            raise RuntimeError("RoboDojo has not supplied an observation for this episode")
        schema = self.joint_schema if joint else self.action_schema
        action = {key: observation["state"][key].copy() for key in schema}
        for arm, target in (arm_targets or {}).items():
            if arm not in self.arm_keys:
                raise ValueError(f"Unknown ARX X5 arm {arm!r}")
            key = f"{arm}_arm_joint_state" if joint else self.arm_keys[arm]
            action[key] = vector(key, target, schema[key])
        for arm, target in (gripper_targets or {}).items():
            key = f"{arm}_ee_joint_state"
            if key not in schema:
                raise ValueError(f"Unknown ARX X5 arm {arm!r}")
            opening, = vector(key, [target], 1)
            action[key] = [float(np.clip(opening, 0.0, 1.0))]
        return action


class Model(ArxX5FastLayer):
    """A hold-only bench policy for verifying the native evaluator integration."""

    def __init__(self, cfg):
        if cfg["env_cfg_type"] != "arx_x5":
            raise ValueError("This policy requires the official arx_x5 environment")
        self.action_type = cfg["action_type"]
        super().__init__(self.action_type)

    def get_action_type(self):
        return self.action_type

    def get_action(self):
        return [self.action()]
