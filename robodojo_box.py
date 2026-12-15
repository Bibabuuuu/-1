"""Single-arm, staged empty-box moves for the ARX X5 simulation console."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from robodojo_box_geometry import BoxSweep, arm_sweep, carried, obstacles, visible_rim_samples
from robodojo_box_vision import Box, calibrate_source, measure_rim, pixels
from robodojo_box_x5 import load_model
from robodojo_paths import MAX_POINTS, Attempts
from robodojo_shoe import X5_MAX_GAP_M, x5_opening
from robodojo_shoe_vision import RIM_Z, TABLE_Z, rotation as rotation, unproject, waypoints

# Stress margin for hand/model outlines, not a calibrated camera error.
OUTLINE_PAD_PX = 3
LIFT = .054
OPEN = .040
WALL_GAP = .0033
TCP = np.array([.145, 0., -.00144])
PHASES = ("approach", "close", "lift", "carry", "lower", "open", "withdraw", "spread")


@dataclass
class Arm:
    name: str
    joints: np.ndarray
    pose: np.ndarray
    width: float
    command: float

    @classmethod
    def read(cls, obs, name):
        def vector(key, n):
            data = np.asarray(obs["state"].get(name + "_" + key))
            if data.shape != (n,) or data.dtype.kind not in "iuf" or not np.isfinite(data).all():
                raise ValueError(f"{name} 缺少有效的 {key} 实测状态")
            return data.astype(float)

        arm = cls(name, vector("arm_joint_state", 6), vector("ee_pose", 7),
                  float(vector("gripper_width_m", 1)[0]), float(vector("ee_joint_state", 1)[0]))
        if (not 0 <= arm.width <= .090 or not 0 <= arm.command <= 1
                or abs(np.linalg.norm(arm.pose[3:]) - 1) > .001):
            raise ValueError("夹爪或末端实测状态不在范围内")
        return arm


def contact_pose(box, offset, lift, arm, *, back=0., tilt=0.):
    u, v = box.axes
    # The visual landmark is the inside edge. Straddle the wall mid-plane.
    point = np.r_[box.center + offset*u - (box.size[1]/2 + WALL_GAP/2 + back)*v, RIM_Z - .031 + lift]
    fingers = np.array([0., 0., -1.])
    jaw = np.r_[v if arm == "left" else -v, 0.]
    vertical = Rotation.from_matrix(np.column_stack((fingers, jaw, np.cross(fingers, jaw))))
    attitude = Rotation.from_rotvec(np.r_[u, 0.] * tilt) * vertical
    return np.r_[point - attitude.apply(TCP), attitude.as_quat(scalar_first=True)]


def route(arm, source, target, offset, via):
    """Compute an upright carry from the requested wall coordinate, never from saved controls."""
    def pose(box, up, **extra):
        return contact_pose(box, offset, up, arm.name, **extra)

    pick = pose(source, 0.)
    staging = pose(source, .124, back=.145, tilt=.42)
    entry = pose(source, .106, back=.023, tilt=.38)
    aligned = pose(source, .062)
    approach = waypoints(arm.pose, [staging, entry], max_step=.008)
    approach += waypoints(entry, [aligned, pick], max_step=.004)
    lift = waypoints(pick, [pose(source, LIFT)], max_step=.0025)
    mid = via if via is not None else (source.center + target.center) / 2
    phases = []
    turn = target.yaw - source.yaw
    for i, (start, end) in enumerate(((source.center, mid), (mid, target.center))):
        # Bound translation and rotational travel of the outer flap.
        steps = max(1, int(np.ceil((np.linalg.norm(end - start) + .09 * abs(turn)) / .005)))
        phases.extend((np.linspace(0, 1, steps + 1)[1:] + i) / 2)
    track = BoxSweep(source, target, np.asarray(phases), LIFT, via)
    carry = [pose(Box(xy, source.yaw + t*turn, source.size), LIFT)
             for xy, t in zip(track.xy, phases)]
    lower = waypoints(carry[-1], [pose(target, 0.)], max_step=.003)
    withdraw = waypoints(lower[-1], [pose(target, .080)], max_step=.004)
    withdraw += waypoints(withdraw[-1], [pose(target, .094, back=.094)], max_step=.007)
    # A straight pullback leaves the wrist between the head and the box.
    # Only sidestep after clearing the front wall and both raised flaps.
    aside = withdraw[-1].copy()
    aside[0] += -.215 if arm.name == "left" else .215
    groups = (approach, lift, carry, lower, withdraw)
    spare = max(0, MAX_POINTS - sum(map(len, groups)))
    # Use the available prefix at the same speed. The final visibility
    # screen rejects a partial withdrawal if the view remains obstructed.
    withdraw += waypoints(withdraw[-1], [aside], max_step=.008)[:spare]
    values = (np.zeros(len(approach)), np.zeros(len(lift)), phases,
              np.ones(len(lower)), np.ones(len(withdraw)))
    heights = (np.zeros(len(approach)), np.linspace(0., LIFT, len(lift)+1)[1:],
               np.full(len(carry), LIFT), np.linspace(LIFT, 0., len(lower)+1)[1:], np.zeros(len(withdraw)))
    return groups, values, heights


def schedule(groups, values, heights):
    """Include the stationary commands in the clearance checks and step budget."""
    indices, progress, lift, gaps, commands, phases = [], [], [], [], [], []
    cursor = 0

    def add(idx, t, h, widths, target, phase):
        indices.extend(idx)
        progress.extend(t)
        lift.extend(h)
        gaps.extend(widths)
        commands.extend([target] * len(idx))
        phases.extend([phase] * len(idx))

    for part, group in enumerate(groups):
        phase = ("approach", "lift", "carry", "lower", "withdraw")[part]
        gap = (X5_MAX_GAP_M, WALL_GAP, WALL_GAP, WALL_GAP, OPEN)[part]
        cmd = (1., 0., 0., 0., x5_opening(OPEN))[part]
        add(range(cursor, cursor + len(group)), values[part], heights[part], [gap]*len(group), cmd, phase)
        cursor += len(group)
        if part in (0, 3, 4):
            name, width, target = {0: ("close", WALL_GAP, 0.), 3: ("open", OPEN, x5_opening(OPEN)),
                                   4: ("spread", X5_MAX_GAP_M, 1.)}[part]
            steps = 12
            add([cursor-1]*steps, [progress[-1]]*steps, [0.]*steps,
                np.linspace(gap, width, steps+1)[1:], target, name)
    return tuple(np.asarray(v) for v in (indices, progress, lift, gaps, commands, phases))


def interpolate(array, counts):
    start = np.repeat(array[:-1], counts, axis=0)
    delta = np.repeat(np.diff(array, axis=0), counts, axis=0)
    weight = (1 + np.arange(len(delta)) - np.repeat(counts.cumsum() - counts, counts)) / np.repeat(counts, counts)
    return start + delta * (weight[:, None] if array.ndim == 2 else weight)


def verify_pose(expected, actual, distance, angle, label):
    shift = np.linalg.norm(actual[..., :3] - expected[..., :3], axis=-1)
    rot = (Rotation.from_quat(expected[..., 3:], scalar_first=True).inv()
           * Rotation.from_quat(actual[..., 3:], scalar_first=True)).magnitude()
    if np.any(shift > distance) or np.any(rot > angle):
        raise ValueError(f"{label}位置或转角超差 {np.max(shift)*1000:.1f} mm / {np.degrees(np.max(rot)):.1f}°")


@dataclass
class BoxPlan:
    arm: Arm
    fixed: Arm
    held: object
    source: Box
    target: Box
    poses: np.ndarray
    joints: np.ndarray
    commands: np.ndarray
    phases: np.ndarray
    revision: int
    scene: int
    step: int
    frame: int
    tolerance: float
    token: str = ""
    stage: str = "previewed"
    enlarged_vote: bool = False
    split_lip: bool = False

    def segments(self):
        return {name: int((self.phases == name).sum()) for name in PHASES}

    def check(self, console, revision):
        console.check(revision)
        if (self.revision, self.scene, self.step, self.frame) != (
                revision, console.scene_version, console.step, console.preview_version):
            raise ValueError("搬箱预案已过期，请按最新观测重新预演")
        if (self.arm.name in console.held_objects
                or console.held_objects.get(self.fixed.name) is not self.held):
            raise ValueError("持物状态已改变")


def preview(console, revision, arm, box_rim_px, wall_grasp_px, target_center_px,
            obstacles_px, empty_box, target_yaw_deg=0., via_center_px=None):
    with console.changed:
        console.check(revision)
        if console.box_locked:
            raise ValueError("已有搬箱动作需要复核")
        console.box_plan = None
        if arm not in ("left", "right") or empty_box is not True:
            raise ValueError("仅允许选择一臂夹持已确认空置的箱子")
        state = (revision, console.scene_version, console.step, console.preview_version)
        obs = console.fast.observe()
        held = console.held_objects.copy()
        budget = console.limit - console.step
    image = obs["rgb"]["cam_head"]
    moving = Arm.read(obs, arm)
    fixed = Arm.read(obs, "left" if arm == "right" else "right")
    if arm in held or moving.width < .084:
        raise ValueError("搬箱臂应为空手且已张开，请先检查开度与周边空间")
    other = held.get(fixed.name)
    if other is None and fixed.width < .080:
        raise ValueError("静止臂开度不足且没有已确认的持物记录")
    if other is not None:
        guard = getattr(other, "grip_guard", None)
        if (not .001 < fixed.width < .085 or getattr(guard, "suspect", False)
                or getattr(guard, "rate", 1) <= 0):
            raise ValueError("另一臂持物开度异常或存在滑移嫌疑")
        # Reuse the confirmed *target*, not the normalized joint reading under load.
        hold = getattr(other, "grip_command", None)
        if type(hold) not in (int, float) or not 0 <= hold <= fixed.command:
            raise ValueError("缺少静止臂有效的夹持指令，不能由开度反推夹持力")
        fixed.command = hold
    body = carried(other, fixed.pose) if other is not None else None
    items = obstacles(obstacles_px, image.shape, body)
    options = {"inner_face": True} if getattr(console, "inner_face", False) else {}
    source, fit = calibrate_source(image, Box.from_pixels(box_rim_px, image.shape), **options)
    offset = source.grip_offset(wall_grasp_px, image.shape)
    target = source.at(target_center_px, target_yaw_deg, image.shape)
    via = None
    if via_center_px is not None:
        pixel = pixels([via_center_px], 1, image.shape)
        via = unproject(pixel, TABLE_Z, image.shape)[0, :2]
    groups, values, heights = route(moving, source, target, offset, via)
    indices, progress, lifts, widths, commands, phases = schedule(groups, values, heights)
    if len(indices) > budget:
        raise ValueError(f"搬箱需要 {len(indices)} 步，当前仅余 {budget} 步")
    # Include half steps for the initial occupied-site/sweep screen, before any IK request.
    half = np.full(len(indices), 2)
    broad = BoxSweep(source, target, interpolate(np.r_[0., progress], half),
                     interpolate(np.r_[0., lifts], half), via)
    nominal = broad.check(items)
    if sum(map(len, groups)) > MAX_POINTS:
        raise ValueError("搬箱路点超过官方单次预演上限，请选较近且可达的候选位置")
    model = load_model(console.robodojo_root)
    start_pose, _ = model.frames(arm, moving.joints, moving.width)
    still_pose, stationary = model.frames(fixed.name, fixed.joints, fixed.width)
    verify_pose(moving.pose, start_pose[0], .002, .025, "关节与末端读数")
    verify_pose(fixed.pose, still_pose[0], .002, .025, "静止臂关节与末端读数")
    broad.arm_clearance(stationary, model.radii, model.pads, "静止手臂与箱子")
    poses = np.vstack(groups)
    answer = console.preview(revision, arm, poses)
    if not answer.get("ok"):
        raise ValueError(f"搬箱逆解未通过，路点 {answer.get('index')}，{answer.get('reason')}")
    joint_path = np.asarray(answer.get("joints"), float)
    if joint_path.shape != (len(poses), 6) or not np.isfinite(joint_path).all():
        raise ValueError("预演没有返回完整的关节解")
    q = np.vstack([moving.joints, joint_path[indices]])
    jumps = np.max(abs(np.diff(q, axis=0)), axis=1)
    if jumps.max() >= .36:
        raise ValueError(f"搬箱路径第 {jumps.argmax()} 步关节跳变 {jumps.max():.3f} rad")
    counts = np.maximum(2, np.ceil(jumps / .018).astype(int))
    sweep = BoxSweep(source, target, interpolate(np.r_[0., progress], counts),
                     interpolate(np.r_[0., lifts], counts), via)
    # Retain the nominal result for diagnosis. No ticket is issued on doubt.
    guarded = obstacles(obstacles_px, image.shape, body, pad_px=OUTLINE_PAD_PX)
    try:
        clearance = sweep.check(guarded)
    except ValueError as exc:
        message = f"桌面轮廓各向外扩 {OUTLINE_PAD_PX} px 后，{exc}。请改路线、换落点或先清障"
        with console.changed:
            console.check(revision)
            console.event("fault", message, code="box_clearance", nominal_box_gaps_mm=nominal)
        return dict(ok=False, reason=message, replan=True, nominal_box_gaps_mm=nominal)
    contact = np.repeat(np.isin(phases, ("close", "lift", "carry", "lower", "open")), counts)
    actual, arm_gaps = arm_sweep(model, arm, interpolate(q, counts),
                                interpolate(np.r_[moving.width, widths], counts),
                                stationary, guarded, sweep, offset, contact)
    verify_pose(poses[indices], actual[counts.cumsum()-1], .002, .035, "逆解正向复核")
    _, parked = model.frames(arm, q[-1], widths[-1])
    visible = visible_rim_samples(target, (parked[0], stationary[0]), model.radii)
    # Reserve some clearance for tracking and fitting error before continuing after the lift.
    tolerance = min(.006, min(clearance.values()) / 1000 - .002, arm_gaps["stationary"] / 1000 - .002)
    if tolerance < .002:
        raise ValueError("静止臂或箱体路径没有足够复测余量")
    plan = BoxPlan(moving, fixed, other, source, target, poses[indices], q[1:], commands, phases, *state, tolerance)
    attempts = Attempts()
    attempts.accept([(path, False, False) for path in groups])
    with console.changed:
        plan.check(console, revision)
        if console.limit - console.step < len(commands):
            raise ValueError("剩余步数不足")
        diagnostics = console.publish_paths(revision, arm, "preview_box_move", plan.step, attempts)
        console.event("preview", "搬箱预演通过", code="box_previewed", arm=arm,
                      steps=plan.segments(), box_gaps_mm=clearance, arm_gaps_mm=arm_gaps,
                      predicted_visible_of_32=visible)
        plan.token = f"box-{console.scene_version}-{revision}-{console.event_id}"
        console.box_plan = plan
    return dict(ok=True, plan_id=plan.token, path_id=diagnostics["path_id"], stage=plan.stage, steps=plan.segments(),
                total_steps=len(commands), stationary_arm=fixed.name, source=fit,
                target=target.describe(image.shape), box_gaps_mm=clearance, arm_gaps_mm=arm_gaps,
                predicted_visible_of_32=visible,
                nominal_box_gaps_mm=nominal, outline_padding_px=OUTLINE_PAD_PX)


def check_fixed(plan, obs):
    current = Arm.read(obs, plan.fixed.name)
    verify_pose(plan.fixed.pose, current.pose, .003, .025, "静止臂")
    if np.max(abs(current.joints - plan.fixed.joints)) > .02:
        raise ValueError("静止臂关节偏移")
    if abs(current.width - plan.fixed.width) > .0015:
        raise ValueError("静止臂开度变化，暂停并复核夹持")


def verify_image(plan, image, phase):
    lifted = phase in ("lift", "carry")
    expected = plan.source if phase in ("approach", "close", "lift") else plan.target
    height = LIFT if lifted else 0.
    options = {"enlarged_vote": True} if getattr(plan, "enlarged_vote", False) else {}
    if getattr(plan, "split_lip", False):
        options["split_lip"] = True
    box, fit = measure_rim(image, expected, height, verify_motion=True, **options)
    delta = float(np.linalg.norm(box.rim - expected.rim, axis=1).max())
    if phase != "spread" and delta > plan.tolerance:
        raise ValueError(f"{phase} 箱口角点偏移 {1000*delta:.1f} mm 超出路径预留")
    if phase != "spread":
        # Check a second association centred on the *observed* pose. Favour
        # long, parallel support over proximity to the predicted rectangle.
        # Neither fit can waive a displacement from the original plan.
        other, _ = measure_rim(image, box, height, verify_motion=True, proximity=.1, **options)
        alternate = float(np.linalg.norm(other.rim - expected.rim, axis=1).max())
        if alternate > plan.tolerance:
            raise ValueError(f"{phase} 箱口交叉复测角点偏移 {1000*alternate:.1f} mm 超出路径预留")
        fit["max_corner_mm"] = round(1000 * delta, 2)
        fit["cross_check_max_corner_mm"] = round(1000 * alternate, 2)
    return fit


def remeasure(console, revision, box_rim_px):
    with console.changed:
        console.check(revision)
        plan = console.box_plan
        if console.box_locked and plan.stage != "verify":
            raise ValueError("夹壁过程中不能按桌面高度重测箱口")
        image = console.fast.observe()["rgb"]["cam_head"]
        obs_id = console.preview_version
    box, report = measure_rim(image, Box.from_pixels(box_rim_px, image.shape))
    with console.changed:
        console.check(revision)
        if obs_id != console.preview_version or console.box_plan is not plan:
            raise ValueError("测量期间观测已更新")
        if plan is not None and plan.stage == "verify":
            if (np.linalg.norm(box.center - plan.target.center) > .014
                    or abs(box.yaw - plan.target.yaw) > np.deg2rad(5)):
                raise ValueError("复测箱位偏离目标，请核对落箱结果")
            plan.stage = "done"
            console.box_rim = report
        console.event("preview", "已按头图复核箱口", code="box_measured", measurement=report)
    return dict(ok=True, measurement=report)


def follow_phase(console, plan, phase):
    moving, fixed = plan.arm.name, plan.fixed
    indices = np.flatnonzero(plan.phases == phase)
    for i in indices:
        joints = {moving: plan.joints[i].tolist(), fixed.name: fixed.joints.tolist()}
        grippers = {moving: float(plan.commands[i]), fixed.name: fixed.command}
        with console.changed:
            plan.check(console, plan.revision)
            obs = console.send_action(plan.revision, joints=joints, grippers=grippers, box_plan=plan)
            if (console.scene_version != plan.scene or console.step != plan.step + 1
                    or console.preview_version != plan.frame + 1):
                raise ValueError("搬箱动作未收到对应的下一步观测")
            plan.step, plan.frame = console.step, console.preview_version
        check_fixed(plan, obs)
        active = Arm.read(obs, moving)
        final = i == indices[-1]
        tolerance = .003 if final else (.012 if phase == "approach" else .006)
        verify_pose(plan.poses[i], active.pose, tolerance, .04 if final else .09, phase)
        if np.max(abs(plan.joints[i] - active.joints)) > .12:
            raise ValueError(f"{phase} 关节跟踪偏差过大")
        if phase in ("lift", "carry", "lower") or (phase == "close" and final):
            if not .0012 < active.width < .007:
                raise ValueError(f"持箱开度异常 {1000*active.width:.1f} mm")
        if phase == "approach" and active.width < .084:
            raise ValueError("夹壁前开度不足")
        if phase == "withdraw" or (phase == "open" and final):
            if abs(active.width - OPEN) > .004:
                raise ValueError("松箱开度异常，停止撤腕")
        if phase == "spread" and final and active.width < .084:
            raise ValueError("撤出后夹爪未张开")
    measurement = None
    if phase in ("approach", "close", "lift", "carry", "lower", "open", "spread"):
        if phase == "spread":
            plan.stage = "verify"
        measurement = verify_image(plan, obs["rgb"]["cam_head"], phase)
    with console.changed:
        plan.check(console, plan.revision)
        console.event("motion", "搬箱阶段核对通过", code="box_phase", phase=phase,
                      arm=moving, gripper_width_mm=round(active.width*1000, 2), measurement=measurement)
    return measurement


def _begin_stage(console, revision, plan_id, stage):
    """Atomically validate and claim the still-current stage before any motion."""
    with console.changed:
        console.check(revision)
        plan = console.box_plan
        if (plan is None or plan.token != plan_id or stage not in ("previewed", "lifted")
                or stage != plan.stage):
            raise ValueError("搬箱预案或阶段无效")
        plan.check(console, revision)
        obs = console.fast.observe()
        check_fixed(plan, obs)
        active = Arm.read(obs, plan.arm.name)
        if stage == "previewed":
            verify_pose(plan.arm.pose, active.pose, .001, .01, "起步")
            if abs(active.width - plan.arm.width) > .001:
                raise ValueError("预演后夹爪开度有变化")
        else:
            if not .0012 < active.width < .007:
                raise ValueError("转运前夹壁状态未通过复核")
            last = np.flatnonzero(plan.phases == "lift")[-1]
            verify_pose(plan.poses[last], active.pose, .003, .04, "转运前")
            verify_image(plan, obs["rgb"]["cam_head"], "lift")
        phases = PHASES[:3] if stage == "previewed" else PHASES[3:]
        remaining = len(plan.commands) if stage == "previewed" else np.isin(plan.phases, phases).sum()
        if console.limit - console.step < remaining:
            raise ValueError("没有足够步数完成搬箱与撤腕")
        console.manipulation_plans.clear()
        if plan.held is not None:
            plan.held.source_obsolete = True
            plan.held.cancel.set()
        console.box_rim = None
        plan.stage = "running"
        return plan, phases


def execute(console, revision, plan_id, stage):
    """Run only a previously checked stage. Never auto-open in response to failure."""
    plan, phases = _begin_stage(console, revision, plan_id, stage)
    try:
        for phase in phases:
            measurement = follow_phase(console, plan, phase)
        with console.changed:
            plan.check(console, revision)
            plan.stage = "lifted" if stage == "previewed" else "done"
            if plan.stage == "done":
                console.box_rim = measurement
            return {"ok": True, "stage": plan.stage, "plan_id": plan.token,
                    "step": plan.step, "measurement": measurement,
                    "replan_items": plan.stage == "done"}
    finally:
        with console.changed:
            if plan.stage == "running":
                plan.stage = "halted"
