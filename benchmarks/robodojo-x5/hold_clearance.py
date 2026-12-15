"""Bench-only single-object pickup and stationary hold for the X5 simulation.

The planner supplies the object, arm, outline, contact, local axis and parking
point. This adapter never chooses a clearing target, releases it or replays a
saved grasp. All paths start at measured joints and require an IK preview.
"""
from dataclasses import dataclass, field
from threading import Event

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from robodojo_box import Arm, OUTLINE_PAD_PX, TCP, interpolate, verify_pose
from robodojo_box_geometry import BoxSweep, Obstacle, STAND, arm_sweep, gap_check, obstacles
from robodojo_box_vision import Box, calibrate_source, pixels
from robodojo_box_x5 import load_model
from robodojo_paths import MAX_POINTS
from robodojo_shoe import OBJECT_HEIGHTS
from robodojo_shoe_vision import TABLE_Z, rotation, unproject, waypoints

# Prior X5 measurements, in mm. These are checks on the gripped part only.
# Always verify the wrist image as well as the gap.
WIDTH_MM = {"hammer": (10., 19.), "electric_toothbrush": (13., 25.),
            "car": (58., 74.), "shoe": (38., 56.)}
PHASES = ("approach", "close", "test_lift", "move_aside")
CLOSE_STEPS = 12
TEST_LIFT = .055


def wrist_lock(anchor, current):
    """Measure motion of a textured patch between the fingers, away from the pads."""
    before, after = (cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in (anchor, current))
    h, w = before.shape
    zone = np.zeros_like(before)
    zone[h//12:h//2, int(.47*w):int(.53*w)] = 255
    points = cv2.goodFeaturesToTrack(before, 75, .012, 5, mask=zone)
    if points is None or len(points) < 6:
        raise ValueError("腕图夹指间可见纹理不足，无法确认物品随腕")
    lk = dict(winSize=(13, 13), maxLevel=0, criteria=(3, 30, .01))
    moved, f, error = cv2.calcOpticalFlowPyrLK(before, after, points, None, **lk)
    back, r, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, **lk)
    valid = ((f & r).ravel().astype(bool) & (error.ravel() < 14)
             & (np.linalg.norm((points-back)[:, 0], axis=1) < 1.))
    delta = np.linalg.norm((moved-points)[valid, 0], axis=1)
    if len(delta) < max(6, .40*len(points)):
        raise ValueError("腕图中物体纹理对应不足，保持闭爪停止")
    p50, p90 = np.percentile(delta, (50, 90))
    if p50 > 5 or p90 > 12:
        raise ValueError(f"腕图中物体纹理相对移动 {p50:.1f} / {p90:.1f} px，保持闭爪停止")
    return dict(corners=len(points), matched=len(delta), median_px=round(float(p50), 3),
                p90_px=round(float(p90), 3))


@dataclass
class Hold:
    arm: Arm
    fixed: Arm
    item: str
    revision: int
    scene: int
    step: int
    frame: int
    poses: np.ndarray
    joints: np.ndarray
    commands: np.ndarray
    phases: np.ndarray
    payload: np.ndarray
    prepared: tuple
    object_height: float
    token: str
    stage: str = "previewed"
    grip_command: float = 0.
    cancel: Event = field(default_factory=Event)
    source_obsolete: bool = False
    anchor: object = None
    grip_width: float = 0.
    measured_at_close: np.ndarray | None = None

    def measured(self, obs):
        return np.array(obs["state"][self.arm.name + "_ee_pose"])

    def orientation_evidence(self, pose, *, observed=False):
        # No placement axis is asserted by this grasp-only benchmark.
        return None

    def check(self, console):
        console.check(self.revision)
        if ((console.scene_version, console.step, console.preview_version)
                != (self.scene, self.step, self.frame) or console.hold is not self):
            raise ValueError("持物预案已过期，不能接续")

    def image(self, obs):
        return obs["rgb"][f"cam_{self.arm.name}_wrist"]

    def verify_grip(self, obs):
        measured = Arm.read(obs, self.arm.name).width
        lo, hi = WIDTH_MM[self.item]
        if not lo < 1000*measured < hi or abs(measured - self.grip_width) > .0015:
            raise ValueError(f"持物开度异常 {1000*measured:.2f} mm，保持并停止")
        return wrist_lock(self.anchor, self.image(obs))


def grip_pose(xy, jaw, height, *, lift=0., tilt=0., back=0.):
    fingers = np.array([0., 0., -1.])
    closing = np.r_[jaw, 0.]
    vertical = Rotation.from_matrix(np.column_stack((fingers, closing, np.cross(fingers, closing))))
    attitude = Rotation.from_rotvec([tilt, 0., 0.]) * vertical
    point = np.r_[xy + [0., -back], TABLE_Z + height + lift]
    return np.r_[point - attitude.apply(TCP), attitude.as_quat(scalar_first=True)]


# Expose the original move-aside policy separately from its interpolation.
def aside_route(start, goal):
    return [goal]


def geometry(obs, arm, item, grasp_px, length_axis_px, hold_grasp_px, hold_lift_mm,
             box_rim_px, obstacles_px, *, lift_only=False):
    """Reconstruct the selected table contact and swept route from RGB annotations."""
    if arm not in ("left", "right") or item not in WIDTH_MM:
        raise ValueError("未指定有效清障物和手臂")
    moving = Arm.read(obs, arm)
    fixed = Arm.read(obs, "right" if arm == "left" else "left")
    if min(moving.width, fixed.width) < .084:
        raise ValueError("清障从两臂空手张开开始")
    image = obs["rgb"]["cam_head"]
    shape = image.shape
    items = obstacles(obstacles_px, shape, pad_px=OUTLINE_PAD_PX)
    obj = next(o for o in items if o.name == item)
    box, fit = calibrate_source(image, Box.from_pixels(box_rim_px, shape))
    contact = pixels([grasp_px], 1, shape)[0]
    contour = np.array(obstacles_px[item], np.float32)
    if cv2.pointPolygonTest(contour, tuple(contact), True) < 0:
        raise ValueError("抓点不在所选物品轮廓内")
    # The pad tips extend below the TCP. Use a low vertical grasp on slender
    # parts, retaining the full object height for collision checks.
    height = .017 if WIDTH_MM[item][1] <= 25 else OBJECT_HEIGHTS[item][0]
    xy = unproject([contact], TABLE_Z + height, shape)[0, :2]
    axis = unproject(pixels(length_axis_px, 2, shape), TABLE_Z + height, shape)[:, :2]
    direction = axis[1] - axis[0]
    if np.linalg.norm(direction) < .020:
        raise ValueError("请在拟夹局部的长轴中心线上标出相隔明显的两点")
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    if abs((xy-axis[0]) @ normal) > .012:
        raise ValueError("抓点离标注的局部长轴过远")
    # Equivalent jaw orientations. Keep the wrist camera on the outside
    # of the vertical approach irrespective of endpoint annotation order.
    if (normal[0] > 0) == (arm == "left"):
        normal *= -1
    pick = grip_pose(xy, normal, height)
    staging = grip_pose(xy, normal, height, lift=.115, tilt=.4, back=.065)
    hover = grip_pose(xy, normal, height, lift=.073)
    trial = grip_pose(xy, normal, height, lift=TEST_LIFT)
    approach = waypoints(moving.pose, [staging, hover], max_step=.008)
    approach += waypoints(hover, [pick], max_step=.004)
    lift = waypoints(pick, [trial], max_step=.0025)
    aside = []
    if not lift_only:
        if type(hold_lift_mm) not in (float, int) or not 90 <= hold_lift_mm <= 150:
            raise ValueError("避让抬升高度应为 90–150 mm")
        hold = unproject(pixels([hold_grasp_px], 1, shape), TABLE_Z, shape)[0, :2]
        if np.linalg.norm(hold-xy) < .05:
            raise ValueError("选定避让位置离原抓点不足 50 mm")
        parked = grip_pose(hold, normal, height, lift=hold_lift_mm / 1000.)
        aside = waypoints(trial, aside_route(trial, parked), max_step=.005)
    poses = np.vstack(approach + lift + aside)
    if len(poses) > MAX_POINTS:
        raise ValueError("路径超过官方单次预演上限，选择更近的可达避让点")
    steps = dict(zip(PHASES, (len(approach), CLOSE_STEPS, len(lift), len(aside))))
    return moving, fixed, box, fit, obj, items, poses, steps


class ClosedBox(BoxSweep):
    """No box contact is allowed during an object pick, even at the near wall."""
    def arm_clearance(self, centers, radii, pads, name, contact=None):
        return super().arm_clearance(centers, radii, pads, name)


def payload_clearance(obj, delta, box, other, fixed, radii):
    """The lifted payload translates without deliberate rotation."""
    floor = obj.bottom + delta[:, 2]
    shifted = obj.xy[None] + delta[:, None, :2]
    relative = BoxSweep(box, box, np.zeros(len(delta)), -delta[:, 2])
    relative.xy -= delta[:, :2]
    gaps = {"box": gap_check("持物与箱壁或翻盖",
                             np.minimum(relative.gaps(obj, True), relative.gaps(obj, False)), .006),
            "stationary": gap_check("持物与静止臂",
                                    obj.distance(fixed-delta[:, None, :])-radii, .008)}
    if (np.abs(shifted - [0., -.05]) > [.69, .54]).any():
        raise ValueError("持物范围超出桌边")
    bodies = list(other)
    for i, (lo, hi) in enumerate(STAND):
        x, y, z = lo
        u, v, w = hi
        bodies.append(Obstacle(f"stand_{i}", np.array([[x,y],[u,y],[u,v],[x,v]]), z, w))
    for body in bodies:
        axes = np.vstack([obj.normals(), body.normals()])
        a, b = shifted @ axes.T, body.xy @ axes.T
        horizontal = np.maximum(a.min(axis=1)-b.max(axis=0), b.min(axis=0)-a.max(axis=1)).max(axis=1)
        vertical = np.maximum(floor - body.top, body.bottom - obj.top - delta[:, 2])
        gaps[body.name] = gap_check("持物与 " + body.name, np.maximum(horizontal, vertical), .006)
    return gaps


def preview(console, revision, **args):
    return _preview_empty(console, revision, 0, **args)


def _preview_empty(console, revision, observed_step, **args):
    """Bind a new lift to the caller's verified empty-hand observation."""
    with console.changed:
        console.check(revision)
        if console.step != observed_step or console.held_objects or console.box_locked:
            raise ValueError("清障只允许从初始空手状态预演")
        console.hold = console.box_plan = console.permit = None
        state = (revision, console.scene_version, console.step, console.preview_version)
        obs = console.fast.observe()
    moving, fixed, box, fit, obj, items, poses, steps = geometry(obs, **args)
    if sum(steps.values()) > console.limit - console.step:
        raise ValueError("剩余步数不足")
    pick = poses[steps["approach"]-1]
    other = [o for o in items if o.name != obj.name]
    model = load_model(console.robodojo_root)
    initial, _ = model.frames(moving.name, moving.joints, moving.width)
    still, stationary = model.frames(fixed.name, fixed.joints, fixed.width)
    verify_pose(moving.pose, initial[0], .002, .025, "清障臂关节与末端")
    verify_pose(fixed.pose, still[0], .002, .025, "静止臂关节与末端")
    # The image-space silhouette is projected at both object heights
    # and expanded, so the grip area alone cannot represent a long payload.
    offset = poses[steps["approach"]-1:, :3] - pick[:3]
    payload_gaps = payload_clearance(obj, offset, box, other, stationary, model.radii)
    result = console.preview(revision, moving.name, poses)
    if not result.get("ok"):
        raise ValueError(f"清障逆解失败，第 {result.get('index')} 点，{result.get('reason')}")
    joints = np.array(result.get("joints"), float)
    if joints.shape != (len(poses), 6) or not np.isfinite(joints).all():
        raise ValueError("清障逆解数据不完整")
    m = steps["approach"]
    indices = np.r_[np.arange(m), np.full(CLOSE_STEPS, m-1), np.arange(m, len(poses))]
    q = np.vstack([moving.joints, joints[indices]])
    jumps = abs(np.diff(q, axis=0)).max(axis=1)
    if jumps.max() >= .36:
        raise ValueError(f"清障第 {jumps.argmax()} 个路点关节跳变 {jumps.max():.3f} rad，请调整抓点或避让点")
    counts = np.maximum(2, np.ceil(jumps / .018).astype(int))
    qs = interpolate(q, counts)
    sw = ClosedBox(box, box, np.zeros(len(qs)), np.zeros(len(qs)))
    # Check both ends of the allowed loaded opening interval.
    arm_gaps = {}
    for width_mm in WIDTH_MM[obj.name]:
        width = width_mm / 1000.
        widths = np.r_[np.full(m+1, moving.width), np.linspace(moving.width, width, CLOSE_STEPS+1)[1:],
                       np.full(len(poses)-m, width)]
        try:
            actual, margins = arm_sweep(model, moving.name, qs, interpolate(widths, counts),
                                        stationary, other, sw, None, None)
        except ValueError as exc:
            reason = str(exc).replace("搬箱臂", "清障臂")
            raise ValueError(reason+"。换离障碍更远的可见抓点或避让位置，不缩小轮廓") from exc
        verify_pose(poses[indices], actual[counts.cumsum()-1], .002, .035, "清障正向复核")
        arm_gaps = {k: min(arm_gaps.get(k, v), v) for k, v in margins.items()}
    phases = np.repeat(list(steps), list(steps.values()))
    close = .04
    commands = np.where(phases == "approach", 1., close)
    local = rotation(pick).inv().apply(np.c_[obj.xy, np.full(len(obj.xy), TABLE_Z)]-pick[:3])
    token = f"pick-{state[1]}-{revision}-{console.ik_count}"
    plan = Hold(moving, fixed, obj.name, *state, poses[indices], q[1:], commands, phases,
                local, (pick,), obj.top-obj.bottom, token, grip_command=close)
    with console.changed:
        console.check(revision)
        if state != (revision, console.scene_version, console.step, console.preview_version):
            raise ValueError("预演已过期")
        console.hold = plan
    return dict(ok=True, plan_id=token, item=obj.name, arm=moving.name, stage=plan.stage,
                steps=steps, box=fit, arm_gaps_mm=arm_gaps, payload_gaps_mm=payload_gaps,
                grasp_xy_m=(pick[:3]+rotation(pick).apply(TCP))[:2].round(5).tolist(),
                hold_xy_m=(poses[-1, :3]+rotation(poses[-1]).apply(TCP))[:2].round(5).tolist())


def execute(console, revision, plan_id, stage, *, monitor=None):
    with console.changed:
        console.check(revision)
        plan = console.hold
        if (plan is None or stage not in ("previewed", "lifted") or plan.stage != stage
                or plan.token != plan_id or console.permit is not plan):
            raise ValueError("没有慢层已预演的对应清障阶段")
        plan.check(console)
        indices = np.flatnonzero((plan.phases != "move_aside") == (stage == "previewed"))
        if not len(indices):
            raise ValueError("此预案没有该阶段的动作，请重新预演")
        if len(plan.commands)-indices[0] > console.limit - console.step:
            raise ValueError("无足够步数完成避让")
        before = console.fast.observe()
        if stage == "lifted":
            plan.verify_grip(before)
            start = plan.poses[indices[0]-1] if indices[0] else plan.arm.pose
            verify_pose(start, plan.measured(before), .003, .04, "试抬后")
        else:
            verify_pose(plan.arm.pose, plan.measured(before), .001, .01, "预演后")
        plan.stage = "running"
    arm, fixed = plan.arm.name, plan.fixed
    reports = []
    try:
        for i in indices:
            part = plan.phases[i]
            final = i+1 == len(plan.phases) or plan.phases[i+1] != part
            with console.changed:
                plan.check(console)
                obs = console.send_action(revision, hold_plan=plan,
                                          joints={arm: plan.joints[i].tolist(), fixed.name: fixed.joints.tolist()},
                                          grippers={arm: float(plan.commands[i]), fixed.name: fixed.command})
                if (console.scene_version != plan.scene or console.step != plan.step+1
                        or console.preview_version != plan.frame+1):
                    raise ValueError("清障动作回读序号不符")
                plan.step, plan.frame = console.step, console.preview_version
            stationary = Arm.read(obs, fixed.name)
            active = Arm.read(obs, arm)
            verify_pose(fixed.pose, stationary.pose, .003, .025, "等待臂")
            if np.max(abs(stationary.joints-fixed.joints)) > .02 or abs(stationary.width-fixed.width) > .0015:
                raise ValueError("等待臂关节或夹爪读数变化")
            verify_pose(plan.poses[i], active.pose, .003 if final else .012, .04 if final else .09, part)
            if abs(active.joints-plan.joints[i]).max() > .12:
                raise ValueError("清障臂关节跟踪偏差过大")
            if part == "approach" and active.width < .084:
                raise ValueError("下探时开度不足")
            texture = None
            if part == "close" and final:
                plan.grip_width = active.width
                plan.measured_at_close = active.pose.copy()
                plan.anchor = plan.image(obs).copy()
                texture = plan.verify_grip(obs)
            if part in ("test_lift", "move_aside"):
                texture = plan.verify_grip(obs)
            if monitor is not None and texture is not None:
                monitor(plan, active, i, texture)
            if final:
                dz = 1000 * (active.pose[2] - plan.prepared[0][2])
                if part == "test_lift" and dz < 50:
                    raise ValueError("实测试抬未达 50 mm")
                record = dict(phase=str(part), step=plan.step, width_mm=round(active.width*1000, 3),
                              wrist_dz_mm=round(float(dz), 3), texture=texture)
                reports.append(record)
                console.event("motion", "清障阶段复核通过", code="hold_phase", **record)
        with console.changed:
            plan.check(console)
            plan.stage = "lifted" if stage == "previewed" else "transported"
            console.held_objects[arm] = plan
        return dict(ok=True, stage=plan.stage, item=plan.item, arm=arm, plan_id=plan.token,
                    evidence=reports, step=plan.step, holding=True)
    finally:
        if plan.stage == "running":
            plan.stage = "halted"
