"""Per-arm path generation for the X5. Contact choices belong to the caller."""

from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from action_workspace import fields
from action_motion import Segment, travel
from pack_geometry import SHAPE, TABLE_Z, HEIGHT, box, yaw, rot_y, rot_x, require, parts
from pack_grip import Grasp
from native_opening import pick
from withdraw_proposal import tcp
from robodojo_shoe_vision import unproject, project, rotation

FULL = box.X5_MAX_GAP_M
OTHER = {"left": "right", "right": "left"}
OPEN_MM = {"car": 76, "hammer": 42, "shoe": 78, "electric_toothbrush": 32}
CLOSE = {"car": 0.085, "hammer": 0.04, "shoe": 0.04, "electric_toothbrush": 0.067}
TILT = {"hammer": 0, "car": 25, "electric_toothbrush": 0, "shoe": 30}
GRASP_MM = {"hammer": 14, "car": 66, "electric_toothbrush": 20.5, "shoe": 47.5}


def number(value, lo, hi, name):
    require(type(value) in (int, float) and lo <= value <= hi, f"{name}需要 {lo} 到 {hi} 之间的数")
    return value


def vector(value, n, lo, hi, name):
    require(type(value) is list and len(value) == n, f"{name}需要{n}个数")
    return np.array([number(x, lo, hi, name) for x in value], float)


def ee(point, frame):
    return np.r_[point - frame.apply(box.TCP), frame.as_quat(scalar_first=True)]


def shift(pose, delta):
    return np.r_[pose[:3] + np.array(delta), pose[3:]]


class Path:
    def __init__(self, arm):
        self.pose = arm.pose
        self.poses = []
        self.names = []

    def to(self, goal, tag, linear=0.006, angular=3.1):
        a = rotation(self.pose)
        dr = rotation(goal) * a.inv()
        start = tcp(self.pose)
        change = tcp(goal) - start
        n = max(1, ceil(np.linalg.norm(change) / linear), ceil(np.degrees(dr.magnitude()) / angular))
        require(n + len(self.poses) <= 240, "单次运动学预演超过 240 步，先缩短一段路线")
        for t in np.arange(1, n + 1) / n:
            self.poses.append(ee(start + t * change, Rotation.from_rotvec(t * dr.as_rotvec()) * a))
        self.names.extend([tag] * n)
        self.pose = goal

    def solve(self, ik, arm):
        poses = np.asarray(self.poses, float)
        result = ik(arm.name, poses)
        if not result.get("ok"):
            idx = result.get("index")
            where = self.names[idx] if isinstance(idx, int) and 0 <= idx < len(self.names) else ""
            raise ValueError(f"{arm.name} {where} 逆解未通过 {idx}/{len(poses)}，{result.get('reason')}")
        q = np.asarray(result["joints"], float)
        require(q.shape == (len(poses), 6) and np.isfinite(q).all(), "逆解数据不全")
        jumps = np.max(np.abs(np.diff(np.vstack([arm.joints, q]), axis=0)), axis=1)
        require(
            jumps.max() < 0.36,
            f"{arm.name} {self.names[jumps.argmax()]} 第{jumps.argmax()}步关节跳变 {jumps.max():.3f} rad",
        )
        return poses, q


@dataclass
class Contact:
    segment: Segment
    load: object = None
    close: int = 0
    lift: int = 0
    release: int = 0
    opened: int = 0
    landing: object = None

    def phase(self, k):
        if k <= self.segment.delay:
            return "delay"
        i = k - self.segment.delay
        if self.close:
            if i <= self.close:
                return "approach"
            if i <= self.lift:
                return "close"
            return "lift"
        if self.release:
            if i <= self.release:
                return "carry"
            if i <= self.opened:
                return "release"
            return "retract"
        return self.segment.info["op"]


def delay_of(a):
    delay = a.get("delay", 0)
    require(type(delay) is int and 0 <= delay <= 150, "动作延迟须为 0 至 150 的整数")
    return delay


def prepare_pick(ws, a, arms, ik):
    side = a["arm"]
    arm = arms[side]
    item = a["item"]
    fields(
        a,
        ["op", "arm", "item"],
        ["delay", "grasp_px", "length_axis_px", "fraction", "tilt_deg", "lift_mm", "reverse_jaw"],
    )
    require(item in ws.items and arm.width >= 0.084, "目标不在桌面或夹爪未完全张开")
    shape = ws.shapes[item]
    h = HEIGHT[item] * 0.001
    if "grasp_px" in a:
        require("fraction" not in a, "抓点像素与轴上比例只能选一个")
        pt = vector(a["grasp_px"], 2, 0, 639, "抓点")
        xy = unproject([pt], TABLE_Z + h, SHAPE)[0, :2]
    else:
        f = number(a.get("fraction"), 0.08, 0.92, "沿物体前端到末端的抓取比例")
        first, last = unproject(shape.landmarks, TABLE_Z + (0.047 if item == "shoe" else h), SHAPE)[:, :2]
        xy = first + f * (last - first)
        pt = project([np.r_[xy, TABLE_Z + h]], SHAPE)[0]
    require(cv2.pointPolygonTest(np.float32(ws.items[item]), tuple(pt), True) >= 0, "抓点在当前轮廓之外")
    grip = np.r_[xy, TABLE_Z + h]
    local = shape.frame.inv().apply(grip - shape.center)
    require(abs(local[1]) <= 0.012, "偏离已观测物体长轴超过12 mm")
    angle = shape.angle
    if "length_axis_px" in a:
        line = a["length_axis_px"]
        require(type(line) is list and len(line) == 2, "长轴须给两个端点")
        ab = unproject([vector(p, 2, 0, 639, "长轴") for p in line], TABLE_Z + h, SHAPE)[:, :2]
        d = ab[1] - ab[0]
        require(np.linalg.norm(d) > 0.02, "两点过近")
        err = (np.degrees(np.arctan2(d[1], d[0])) - angle + 90) % 180 - 90
        require(abs(err) < 15, "局部轴与实测方向差异过大")
        angle += err
    flip = a.get("reverse_jaw", False)
    require(type(flip) is bool, "reverse_jaw 应为布尔值")
    lean = number(a.get("tilt_deg", TILT[item]), 0, 35, "沿长轴的进近倾角")
    up = number(a.get("lift_mm", 105), 55, 160, "试抬高度") * 0.001
    heading = angle + (180 if (np.sin(np.radians(angle)) < 0) ^ flip else 0)
    attitude = yaw(heading) * rot_y(90 - lean * (-1 if flip else 1))
    contact = ee(grip, attitude)
    path = Path(arm)
    above = shift(contact, [0, 0, 0.106])
    pre = shift(contact, [0, 0, 0.048])
    # Approach the near side of a distant object from a reachable wrist attitude.
    if grip[1] > -0.14 or np.linalg.norm(tcp(arm.pose) - tcp(above)) > 0.13:
        stage = ee(grip + [0, -0.067, 0.134], rot_x(18 if lean < 10 else 4) * attitude)
        path.to(stage, "接近", 0.008)
    path.to(above, "对准", 0.007)
    path.to(pre, "下探", 0.005)
    path.to(contact, "接触", 0.0035)
    n = len(path.poses)
    path.to(shift(contact, [0, 0, 0.055]), "试抬", 0.0025)
    if up > 0.055:
        path.to(shift(contact, [0, 0, up]), "提高", 0.004)
    poses, q = path.solve(ik, arm)
    m = pick.CLOSE_STEPS
    idx = np.r_[np.arange(n), np.full(m, n - 1), np.arange(n, len(q))]
    approach_width = {"electric_toothbrush": 0.055, "car": 0.081}.get(item, FULL)
    width = GRASP_MM[item] * 0.001
    gap = np.r_[
        np.full(n, approach_width), np.linspace(approach_width, width, m + 1)[1:], np.full(len(q) - n, width)
    ]
    gap[: min(10, n)] = np.linspace(arm.width, approach_width, min(10, n) + 1)[1:]
    commands = np.r_[np.full(n, box.x5_opening(approach_width)), np.full(m + len(q) - n, CLOSE[item])]
    obj = ws.obstacles[item]
    local_payload = attitude.inv().apply(np.c_[obj.xy, np.full(len(obj.xy), TABLE_Z)] - contact[:3])
    c = ws.c
    load = Grasp(
        arm,
        arms[OTHER[side]],
        item,
        ws.rev,
        c.scene_version,
        c.step,
        c.preview_version,
        poses[idx],
        q[idx],
        commands,
        np.repeat(["approach", "close", "test_lift"], [n, m, len(q) - n]),
        local_payload,
        (contact,),
        obj.top - obj.bottom,
        f"{side}-{ws.serial}",
        grip_command=CLOSE[item],
        shape=shape,
        check_car_sides=getattr(c, "packing_revision", 1) >= 3,
    )
    info = dict(
        op="pick",
        arm=side,
        item=item,
        steps=len(idx),
        grasp_px=pt.round(2).tolist(),
        grip_mm=np.round(1000 * grip, 1).tolist(),
        close_after=n,
        lift_after=n + m,
        tilt_deg=lean,
    )
    return Contact(Segment(poses[idx], q[idx], gap, commands, delay_of(a), info), load=load, close=n, lift=n + m)


def home(arm, origin, action, model):
    fields(action, ["op", "arm"], ["delay"])
    require(arm.width >= 0.084, "未张开手爪，不能回位")
    delta = origin.joints - arm.joints
    n = max(1, ceil(np.max(np.abs(delta)) * 1.5 / 0.055))
    require(n <= 200, "回位角度过大，需先移至可回位姿态")
    t = np.arange(1, n + 1) / n
    t = np.r_[t * t * (3.0 - 2 * t), np.ones(8)]
    q = arm.joints[None, :] + t[:, None] * delta
    poses, _ = model.frames(arm.name, q, FULL)
    return Contact(
        Segment(
            poses,
            q,
            np.full(len(q), FULL),
            np.ones(len(q)),
            delay_of(action),
            dict(op="home", arm=arm.name, steps=len(q)),
        )
    )


def motion(ws, action, arms, ik):
    side = action["arm"]
    obj = ws.c.held_objects.get(side)
    delay = delay_of(action)
    seg = travel(arms[side], dict(action, delay=0), ws.routes, ik, obj)
    seg.delay = delay
    seg.info["delay"] = delay
    return Contact(seg, load=obj)


@dataclass
class Landing:
    shape: object
    point: np.ndarray
    facing: float
    base: float

    def settled(self):
        return parts(self.shape.name, self.point + [0, 0, self.base], yaw(self.facing))


def floor_for(ws, shape, point, angle):
    # Descending volumes may overhang a neighbouring surface. Reserve that surface
    # for support only after release. A recent image is still required for scoring.
    sweep = parts(shape.name, point, yaw(angle))
    top = 0.003
    for prior in ws.placed.values():
        for b in prior.settled():
            if any(planar_overlap(probe, b, 0.005) for probe in sweep):
                top = max(top, b.corners()[:, 2].max() - TABLE_Z)
    return top


def planar_overlap(a, b, margin):
    axes = np.vstack([a.axes[:2], b.axes[:2]])
    x, y = a.corners() @ axes.T, b.corners() @ axes.T
    return max(np.max(x.min(0) - y.max(0)), np.max(y.min(0) - x.max(0))) < margin


def prepare_place(ws, a, arms, ik):
    fields(
        a,
        ["op", "arm", "offset_mm"],
        ["delay", "yaw_deg", "clearance_mm", "lean_deg", "pitch_deg", "lane_y_mm", "via_xy_mm", "open_mm"],
    )
    side = a["arm"]
    arm = arms[side]
    load = ws.c.held_objects[side]
    rim = ws.rim
    item = load.item
    offset = vector(a["offset_mm"], 2, -85, 85, "物体中心相对箱心偏移") / 1000
    angle = float(np.degrees(rim.yaw)) + number(a.get("yaw_deg", 0), -35, 35, "相对箱体偏航")
    require(abs(angle) <= 55, "物体朝向偏离基准")
    # The initial lift and side approach must be above existing contents.
    base = np.r_[rim.center + offset @ rim.axes, TABLE_Z]
    fit = parts(item, base, yaw(angle))
    footprint = (np.vstack([part.corners() for part in fit])[:, :2] - rim.center) @ rim.axes.T
    reserve = 1000 * (rim.size / 2 - np.abs(footprint).max(axis=0))
    require(
        reserve.min() >= 3.0,
        f"物体平放后超出箱口或余量不足，长宽余量 {reserve.round(1).tolist()} mm，请调整偏移或角度",
    )
    floor = floor_for(ws, load.shape, base, angle)
    landing = Landing(load.shape, base, angle, floor)
    close = load.measured_at_close
    local_frame = load.shape.frame.inv() * rotation(close)
    wrist_offset = load.shape.frame.inv().apply(tcp(close) - load.shape.center)
    # Tilt freedoms are independent of the planner's chosen position in the box.
    tilt = number(a.get("pitch_deg", {"car": 24, "hammer": -14}.get(item, 0)), -28, 28, "物体入箱俯仰")
    lean = number(a.get("lean_deg", {"electric_toothbrush": 12}.get(item, 0)), -25, 30, "物体入箱侧倾")
    target = yaw(angle) * rot_x(lean) * rot_y(tilt)
    cloud = np.vstack([part.corners() for part in parts(item, np.zeros(3), target)])
    drop = 0.001 * number(
        a.get("clearance_mm", 28 if item == "electric_toothbrush" else 20), 7, 52, "松开前物底与预计支撑面的距离"
    )
    release = base + np.r_[-(cloud.max(0) + cloud.min(0))[:2] / 2, floor + drop - cloud[:, 2].min()]
    landing_tcp = release + target.apply(wrist_offset)
    require(landing_tcp[2] <= 1.035, "堆叠高度异常，不能确认投放")
    current = tcp(arm.pose)
    path = Path(arm)
    origin = rotation(arm.pose)
    cruise_lean = 18 if item == "shoe" else 26
    fly = yaw(angle) * rot_x(cruise_lean) * rot_y(tilt) * local_frame
    lane = (
        number(a.get("lane_y_mm", max(-365, min(-205, round(1000 * rim.center[1] - 164)))), -390, -165, "过渡区 Y")
        / 1000.0
    )
    overhead = max(0.956 if item != "shoe" else 0.993, landing_tcp[2] + 0.061)
    # Near-side corridor, or an explicit via point selected by the planner.
    via = vector(a["via_xy_mm"], 2, -430, 430, "绕行点") / 1000 if "via_xy_mm" in a else None
    outside = abs(((current[:2] - rim.center) @ rim.axes.T)[0]) > rim.size[0] / 2 + 0.04
    if outside or via is not None:
        start = current.copy()
        start[2] = max(current[2], 0.912)
        if start[2] > current[2] + 0.001:
            path.to(ee(start, origin), "起运", 0.005)
        turn_x = current[0] if abs(current[0]) < 0.305 else np.sign(current[0]) * 0.274
        gate = via if via is not None else [turn_x, min(lane, current[1])]
        path.to(ee(np.r_[gate, max(start[2], overhead)], fly), "绕盖转向", 0.007)
        path.to(ee(np.array([landing_tcp[0], lane, overhead]), fly), "跨越近边", 0.0075)
    elif current[2] < overhead:
        path.to(ee(np.r_[current[:2], overhead], origin), "起运", 0.0045)
    path.to(ee(np.r_[landing_tcp[:2], overhead], fly), "箱口上方", 0.0065)
    path.to(ee(landing_tcp, target * local_frame), "送入", 0.004, 2.3)
    n = len(path.poses)
    # Withdraw above the same contact first. Open completely once outside the walls.
    path.to(ee(np.r_[landing_tcp[:2], overhead], fly), "抬腕", 0.005)
    at_top = len(path.poses)
    outward = -1 if side == "left" else 1
    path.to(ee(np.r_[landing_tcp[0], lane, overhead], fly), "退出近边", 0.0075)
    path.to(ee(np.array([0.184 * outward, lane, 0.947]), fly), "退出共享区", 0.008)
    poses, q = path.solve(ik, arm)
    width = 0.001 * number(a.get("open_mm", OPEN_MM[item]), load.grip_width * 1000 + 6, 88.807, "松爪开度 mm")
    settle, m = 3, 14
    idx = np.r_[np.arange(n), np.full(settle + m, n - 1), np.arange(n, len(q))]
    count = n + settle
    opened = count + m
    spread = at_top + m + settle
    gaps = np.r_[np.full(count, arm.width), np.linspace(arm.width, width, m + 1)[1:], np.full(len(q) - n, width)]
    commands = np.r_[
        np.full(count, load.grip_command),
        np.full(spread - count, box.x5_opening(width)),
        np.ones(len(gaps) - spread),
    ]
    # Use the measured spread duration, not the distance of the arm retreat.
    gaps[spread:] = FULL
    k = min(len(gaps) - spread, 12)
    gaps[spread : spread + k] = np.linspace(width, FULL, k + 1)[1:]
    info = dict(
        op="place",
        arm=side,
        item=item,
        steps=len(idx),
        release_after=count,
        open_after=opened,
        goal_tcp_mm=(1000 * landing_tcp).round(1).tolist(),
        open_mm=round(float(width * 1000), 2),
        estimated_support_mm=round(float(1000 * floor), 1),
        settled_clearance_mm=reserve.round(1).tolist(),
        offset_mm=a["offset_mm"],
        yaw_deg=round(float(angle), 1),
        pitch_deg=tilt,
        lean_deg=lean,
    )
    return Contact(
        Segment(poses[idx], q[idx], gaps, commands, delay_of(a), info),
        load=load,
        release=count,
        opened=opened,
        landing=landing,
    )
