"""X5 held translation validation and a separate offline FK mock.

Use an archived grasp, not the subsequent route. Only the host owns the scene,
gripper commands, validation and simulated send. No live execution capability.
"""
from copy import deepcopy
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import hold_clearance as hold
from offline_x5_ik import solve
from robodojo_box import Arm, OUTLINE_PAD_PX, TCP, interpolate, verify_pose
from robodojo_box_geometry import Obstacle, arm_sweep, gap_check, hull, obstacles
from robodojo_box_vision import Box
from robodojo_paths import MAX_POINTS, keyframes
from robodojo_shoe_vision import TABLE_Z, rotation, unproject, waypoints
import skill_program

HERE = Path(__file__).resolve().parent
SHAPE = (480, 640)


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_skill():
    source = getsource(hold.aside_route)
    return dict(source=source, version=sha256(source.encode()).hexdigest())


def initial():
    obs = json.loads((HERE / "carry-start.json").read_bytes())
    trial = json.loads((HERE / (obs["trial"] + ".json")).read_bytes())
    request = trial["calls"][obs["preview_call_index"]]
    args = request["arguments"]
    if not request["ok"] or request["tool"] != "preview_pick_hold":
        raise ValueError("缺少已确认的抓取")
    # Convert the original operator goal to link6 using the measured grasp.
    xy = unproject([args["hold_grasp_px"]], TABLE_Z, SHAPE)[0, :2]
    wrist_xy = xy - rotation(obs["pick"]).apply(TCP)[:2]
    goal = (*wrist_xy, obs["pick"][2] + args["hold_lift_mm"] / 1000.)
    obs.update(arm=args["arm"], held={args["arm"]: args["item"]}, outlines=args["obstacles_px"],
               stable=True, box_locked=False, limit=1300)
    return obs, tuple(map(float, goal))


def payload(obj, pick, poses):
    # Bound small orientation errors even between commanded poses. Any vertex
    # rotates by at most 2*r*sin(angle/2); expand along all three axes.
    turn = (Rotation.from_quat(poses[:, 3:], scalar_first=True) * rotation(pick).inv()).magnitude()
    if turn.max() > .01:
        raise ValueError("只允许保持抓取姿态的平移")
    height = max(abs(obj.bottom-pick[2]), abs(obj.top-pick[2]))
    radius = np.hypot(np.linalg.norm(obj.xy-pick[:2], axis=1).max(), height)
    margin = 2 * radius * np.sin(turn.max()/2)
    corners = margin * np.array([[-1,-1], [1,-1], [1,1], [-1,1]])
    expanded = hull((obj.xy[:, None] + corners).reshape(-1, 2))
    return Obstacle(obj.name, expanded, obj.bottom-margin, obj.top+margin)


def validate(model, obs, moving, fixed, poses, *, ik):
    name = moving.name
    item = obs["held"][name]
    box = Box.from_pixels(obs["box_rim_px"], SHAPE)
    items = obstacles(obs["outlines"], SHAPE, pad_px=OUTLINE_PAD_PX)
    obj = next(o for o in items if o.name == item)
    other = [o for o in items if o.name != item]
    start, _ = model.frames(name, moving.joints, moving.width)
    still, stationary = model.frames(fixed.name, fixed.joints, fixed.width)
    verify_pose(moving.pose, start[0], .002, .025, "持物臂")
    verify_pose(fixed.pose, still[0], .002, .025, "等待臂")
    solution = ik(name, poses, moving.joints)
    if not solution["ok"]:
        label = "离线" if ik is solve else "官方"
        raise ValueError(f"{label}逆解失败，路点 {solution.get('index')}，{solution.get('reason')}")
    joints = np.asarray(solution["joints"], float)
    if joints.shape != (len(poses), 6) or not np.isfinite(joints).all():
        raise ValueError("缺少有效关节解")
    q = np.vstack([moving.joints, joints])
    jumps = np.max(abs(np.diff(q, axis=0)), axis=1)
    if jumps.max() >= .36:
        raise ValueError(f"路点 {jumps.argmax()} 关节跳变")
    counts = np.maximum(2, np.ceil(jumps / .018).astype(int))
    qs = np.vstack([q[0], interpolate(q, counts)])
    sweep = hold.ClosedBox(box, box, np.zeros(len(qs)), np.zeros(len(qs)))
    gaps = {}
    for width in (*np.asarray(hold.WIDTH_MM[item])/1000., moving.width):
        try:
            actual, margins = arm_sweep(model, name, qs, width, stationary, other, sweep, None, None)
        except ValueError as exc:
            raise ValueError(str(exc).replace("搬箱臂", "持物臂")) from exc
        verify_pose(poses, actual[counts.cumsum()], .002, .035, "持物正向复核")
        gaps = {k: min(gaps.get(k, v), v) for k, v in margins.items()}
    pick = np.asarray(obs["pick"])
    body = payload(obj, pick, actual)
    shift = actual[:, :3] - pick[:3]
    carried = hold.payload_clearance(body, shift, box, other, stationary, model.radii)
    carried["table"] = gap_check("持物与桌面", body.bottom + shift[:, 2] - TABLE_Z, .010)
    return joints.tolist(), dict(samples=len(qs), arm_mm=gaps, payload_mm=carried)


class CarryPreview:
    """The caller must explicitly supply the IK implementation. No execution here."""
    def __init__(self, model, obs, ik):
        self.ik = ik
        self.model = model
        self.obs = deepcopy(obs)
        self._ticket = None
        self._serial = 0
        self._grasp = self.grasp()
        self._width = Arm.read(obs, obs["arm"]).width

    def grasp(self):
        return digest({k: self.obs[k] for k in ("arm", "held", "pick", "grip_command")})

    def invalidate(self):
        self._ticket = None

    def preview(self, goal, source=None, parent=None):
        # Any new attempt, even a rejected one, revokes the previous approval.
        self.invalidate()
        self._serial += 1
        obs = self.obs
        before = digest(obs)
        if (obs["stable"] is not True or obs["box_locked"] is not False
                or self.grasp() != self._grasp or set(obs["held"]) != {obs["arm"]}):
            raise ValueError("持物状态变化、未确认或箱体锁定")
        name = obs["arm"]
        moving = Arm.read(obs, name)
        fixed = Arm.read(obs, "right" if name == "left" else "left")
        item = obs["held"][name]
        lo, hi = hold.WIDTH_MM[item]
        if (not lo < moving.width*1000 < hi or abs(moving.width-self._width) > .0015
                or fixed.width < .084 or not 0 <= obs["grip_command"] <= moving.command):
            raise ValueError("持物或等待臂开度异常")
        goal = skill_program.point(goal)
        start = tuple(moving.pose[:3].tolist())
        if source is None:
            if parent is not None:
                raise ValueError("缺少修改后的源码")
            source = read_skill()["source"]
            mode, points = "direct", hold.aside_route(start, goal)
        else:
            if parent is not None and parent != read_skill()["version"]:
                raise ValueError("技能原版本已变化")
            mode = "edited" if parent is not None else "new"
            points = skill_program.route(source, start, goal)
        frames = keyframes(moving.pose, points)
        if np.linalg.norm(frames[-1][:3] - goal) > 1e-6:
            raise ValueError("末路点未到达请求目标")
        poses = np.array(waypoints(moving.pose, frames, max_step=.005))
        if len(poses) > MAX_POINTS or obs["step"] + len(poses) > obs["limit"]:
            raise ValueError("路径超过预演或剩余步数预算")
        joints, gaps = validate(self.model, obs, moving, fixed, poses, ik=self.ik)
        commands = [{name + "_arm_joint_state": row, name + "_ee_joint_state": [obs["grip_command"]],
                     fixed.name + "_arm_joint_state": fixed.joints.tolist(),
                     fixed.name + "_ee_joint_state": [fixed.command]} for row in joints]
        if digest(obs) != before:
            raise ValueError("预演期间观测已改变")
        review = dict(mode=mode, source=source, version=sha256(source.encode()).hexdigest(),
                      parent=parent, points=points, observation=before, steps=len(commands),
                      commands_sha256=digest(commands), **gaps)
        token = digest([self._serial, review])[:16]
        self._ticket = token, before, commands, poses
        return dict(plan_id=token, **review)

    def consume(self, plan_id):
        ticket, self._ticket = self._ticket, None
        if ticket is None or ticket[0] != plan_id:
            raise ValueError("无有效预演或已使用")
        _, before, commands, poses = ticket
        if digest(self.obs) != before:
            raise ValueError("预演已过期，请重读观测")
        return commands, poses


class OfflineCarry(CarryPreview):
    """Single-threaded, single-use approvals for a deterministic FK mock."""
    def __init__(self, model, obs):
        super().__init__(model, obs, solve)
        self.sent = []

    @property
    def sent_count(self):
        return len(self.sent)

    def _simulate(self, command):
        state = self.obs["state"]
        arm = self.obs["arm"]
        pose, _ = self.model.frames(arm, command[arm+"_arm_joint_state"], state[arm+"_gripper_width_m"][0])
        self.sent.append(deepcopy(command))
        state[arm+"_arm_joint_state"] = command[arm+"_arm_joint_state"].copy()
        state[arm+"_ee_pose"] = pose[0].tolist()
        self.obs["step"] += 1

    def execute(self, plan_id):
        commands, poses = self.consume(plan_id)
        expected = deepcopy(self.obs)
        name = expected["arm"]
        for command, pose in zip(commands, poses, strict=True):
            self._simulate(command)
            # Only the moving joints, FK pose and step should change in this mock.
            actual = Arm.read(self.obs, name)
            verify_pose(pose, actual.pose, .002, .035, "模拟回读")
            expected["step"] += 1
            expected["state"][name+"_arm_joint_state"] = command[name+"_arm_joint_state"]
            expected["state"][name+"_ee_pose"] = actual.pose.tolist()
            if digest(self.obs) != digest(expected):
                raise ValueError("执行期间状态变化，已停止")
        return deepcopy(self.obs)
