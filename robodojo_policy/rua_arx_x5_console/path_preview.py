"""Non-mutating checks using the official ARX X5 kinematics."""

import numpy as np


def preview_path(env, request):
    arm = request["arm"]
    if arm not in ("left", "right"):
        raise ValueError("Unknown arm")
    poses = np.asarray(request["poses"], dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 7 or not 1 <= len(poses) <= 240 or not np.isfinite(poses).all():
        raise ValueError("Expected between 1 and 240 finite link6 waypoints")
    manager = env.robot_manager
    robot = manager.get_robot_by_arm_name(f"{arm}_arm")
    planner = manager.ik_solver[robot.robot_name]
    seed = manager.get_joint(robot, [0])[0]
    joints = []
    for index, pose in enumerate(poses):
        result = planner.solve_ik_to_joint(seed, pose.tolist(), robot.entity_origin_pose)
        if result["status"] != "Success":
            return {"ok": False, "index": index, "reason": "官方 cuRobo 未找到满足约束的逆解"}
        target = np.asarray(result["joint_value"], dtype=float)
        if target.shape != seed.shape or not np.isfinite(target).all():
            return {"ok": False, "index": index, "reason": "官方逆解没有返回有效关节角"}
        joints.append(target.tolist())
        seed = target
    return {"ok": True, "joints": joints}
