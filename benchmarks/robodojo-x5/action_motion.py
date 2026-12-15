"""Compile one or two current X5 motions, then validate the complete synchronized path."""

from dataclasses import dataclass
import numpy as np

from withdraw_proposal import box, require, tcp, mm
from withdraw_sweep import dual_sweep, tcp_path
from native_withdraw import actual_row
from robodojo_shoe_vision import rotation

ARMS = ("left", "right")


@dataclass
class Segment:
    poses: np.ndarray
    joints: np.ndarray
    gaps: np.ndarray
    commands: np.ndarray
    delay: int
    info: dict

    def __len__(self):
        return len(self.poses)


def hand_state(arm):
    return dict(
        tcp_mm=mm(tcp(arm.pose)), jaw=rotation(arm.pose).apply([0, 1, 0]).round(5).tolist(), width_mm=mm(arm.width)
    )


def retreat(plan, arm):
    """The withdrawal validated at box preview is the only authorized wall-contact path."""
    require(plan.arm.name == arm.name and abs(arm.width - box.OPEN) <= 0.004, "箱壁未确认松开或撤腕手臂不符")
    phases = list(plan.phases)
    i = phases.index("withdraw")
    n = phases.count("withdraw")
    require(n > 0 and phases[i - 1 :] == ["open"] + ["withdraw"] * n + ["spread"] * 12, "撤腕段不完整")
    q, poses, cmd = (np.asarray(a[i:], float) for a in (plan.joints, plan.poses, plan.commands))
    width = np.r_[np.full(n, box.OPEN), np.linspace(box.OPEN, box.X5_MAX_GAP_M, 13)[1:]]
    require(np.array_equal(cmd, np.r_[np.full(n, box.x5_opening(box.OPEN)), np.ones(12)]), "撤腕开度指令已变")
    require(q.shape == (n + 12, 6) and poses.shape == (n + 12, 7), "撤腕路点不符")
    box.verify_pose(np.asarray(plan.poses[i - 1]), arm.pose, 0.003, 0.04, "松箱状态")
    return Segment(poses, q, width, cmd, 0, dict(op="withdraw", arm=arm.name, steps=len(q), moving_steps=n))


def travel(arm, action, routes, ik, held):
    delay = action.get("delay", 0)
    require(type(delay) is int and 0 <= delay <= 100, "延迟须为 0 至 100 的整数")
    route = routes.expand(
        {k: v for k, v in action.items() if k not in ("op", "arm", "delay")},
        [*(1000 * tcp(arm.pose)).tolist(), 0.0],
    )
    poses = tcp_path(arm.pose, route["points"])
    result = ik(arm.name, poses)
    require(result.get("ok"), f"{arm.name} 逆解未通过，路点 {result.get('index')}，{result.get('reason')}")
    q = np.asarray(result["joints"], float)
    require(q.shape == (len(poses), 6) and np.isfinite(q).all(), "缺少完整逆解")
    grip = held.grip_command if held is not None else arm.command
    return Segment(
        poses,
        q,
        np.full(len(q), arm.width),
        np.full(len(q), grip),
        delay,
        dict(op="move", arm=arm.name, steps=len(q), delay=delay, **route),
    )


@dataclass
class Motion:
    segments: dict
    path: np.ndarray
    commands: list
    left: np.ndarray
    right: np.ndarray
    geometry: dict
    target: object

    def check(self, model, path=None):
        if path is not None:
            return dual_sweep(model, self.target, path, **self.geometry, visibility=False)
        measured = dual_sweep(model, self.target, self.path, intended=self, **self.geometry)
        return measured

    def track(self, obs, i):
        for name, offset in (("left", 0), ("right", 7)):
            arm = box.Arm.read(obs, name)
            part = self.segments.get(name)
            stationary = part is None or i < part.delay or i + 1 >= part.delay + len(part)
            if part is not None and part.info["op"] == "withdraw":
                retreat_steps = part.info["moving_steps"]
                stationary |= i + 1 >= retreat_steps
                require(i >= retreat_steps or abs(arm.width - box.OPEN) <= 0.004, "撤腕中意外闭爪")
                require(i + 1 < len(part) or arm.width >= 0.084, "撤腕后未完全张开")
            elif name != self.geometry["held_arm"]:
                require(arm.width >= 0.084 and abs(arm.width - self.path[0, offset + 6]) <= 0.0015, "空手开度异常")
            expected = getattr(self, name)[i]
            box.verify_pose(expected, arm.pose, 0.003 if stationary else 0.006, 0.04 if stationary else 0.09, name)
            err = np.max(np.abs(arm.joints - self.path[i + 1, offset : offset + 6]))
            require(err <= (0.02 if part is None else 0.12), "手臂关节偏差过大")
        return actual_row(obs)


def compile_motion(obs, actions, routes, ik, model, target, outlines, *, held=None, release=None, budget):
    """Inputs are semantic actions only. The host supplies calibration, contacts and both grippers."""
    require(type(actions) is list and 1 <= len(actions) <= 2, "一次预演需要一至两个动作")
    arms = {k: box.Arm.read(obs, k) for k in ARMS}
    loaded = held.arm.name if held is not None else None
    retract = release[0].arm.name if release is not None else None
    require(loaded != retract or loaded is None, "同一手不能持物并撤离箱壁")
    for name, arm in arms.items():
        if name == loaded:
            require(
                0.001 < arm.width < 0.085
                and 0 <= held.grip_command <= arm.command
                and held.stage in ("lifted", "transported"),
                "持物未确认",
            )
        elif name != retract:
            require(arm.width >= 0.084, "空手未张开")
        pose, _ = model.frames(name, arm.joints, arm.width)
        box.verify_pose(arm.pose, pose[0], 0.002, 0.025, name + " 关节与实测姿态")
    parts = {}
    contact = None
    for a in actions:
        require(type(a) is dict and a.get("arm") in ARMS and a["arm"] not in parts, "每臂至多一个动作")
        name = a["arm"]
        if name == retract:
            require(a == dict(op="withdraw", arm=name), "松箱臂仅允许预演已验证的撤腕段")
            plan, pixel = release
            parts[name] = retreat(plan, arms[name])
            contact = (name, plan.source, pixel, len(parts[name]))
        else:
            require(a.get("op") == "move", "请检查当前手臂是否能执行该动作")
            parts[name] = travel(arms[name], a, routes, ik, held if name == loaded else None)
    require(release is None or contact is not None, "已松箱但尚未撤腕，需包括撤腕段")
    require(min(p.delay for p in parts.values()) == 0, "不能让两只手同时空等")
    n = max(p.delay + len(p) for p in parts.values())
    require(n <= budget, "超出剩余动作步数")
    slots = np.arange(1, n + 1)
    pose, cmd, joints, width = {}, {}, {}, {}
    for name, arm in arms.items():
        start_grip = held.grip_command if name == loaded else arm.command
        if name not in parts:
            joints[name] = np.tile(arm.joints, (n, 1))
            pose[name] = np.tile(arm.pose, (n, 1))
            width[name] = np.full(n, arm.width)
            cmd[name] = np.full(n, start_grip)
        else:
            part = parts[name]
            idx = np.clip(slots - part.delay, 0, len(part))
            joints[name] = np.vstack([arm.joints, part.joints])[idx]
            pose[name] = np.vstack([arm.pose, part.poses])[idx]
            width[name] = np.r_[arm.width, part.gaps][idx]
            cmd[name] = np.r_[start_grip, part.commands][idx]
    path = np.vstack([actual_row(obs), np.c_[joints["left"], width["left"], joints["right"], width["right"]]])
    commands = [
        dict(joints={k: joints[k][i].tolist() for k in ARMS}, grippers={k: float(cmd[k][i]) for k in ARMS})
        for i in range(n)
    ]
    geom = dict(outlines=outlines, held=held, held_arm=loaded, withdraw=contact)
    motion = Motion(parts, path, commands, pose["left"], pose["right"], geom, target)
    checks = motion.check(model)
    if release is not None:
        dual_sweep(model, release[0].target, path, intended=motion, **geom)
    return motion, dict(parts=[p.info for p in parts.values()], **checks)
