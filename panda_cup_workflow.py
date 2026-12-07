"""Run asynchronous, evidence-gated placement in the Panda cup simulation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from codex_recovery_decision import CodexRequest
from panda_cup_goals import CupGoals, Goal
from panda_cup_perception import CupVision, observe_pads
from panda_cup_tray import (
    CupMotion, Video, aligned_for_placement, ask_grasp, candidates, cup_pose, ee_pose, local_grasp,
    match_initial_state, mug_on_table, placement_errors,
)
from panda_cup_tray_scene import (
    BLOCKER_HALF_M, CUP_HALF_ENVELOPE, CUP_HALF_HEIGHT, GREEN_CUP_BODY, IMAGE_SIZE, LAYOUTS, Layout, MEASURE_CAMERA,
    BLOCKER_GEOM, RIM_GEOMS, TABLE_Z, TARGET_YAW, make_tray, measure_cup, reset_layout,
)
from panda_experience import read_experience, save_json
from panda_rgbd import RGBD, transfer_height

CASES = ("nominal", "moved", "blocked", "occluded", "stale", "unavailable", "foreign", "corridor", "blind")
POSE_TOLERANCE_M = 0.005
LOCAL_CORRECTION_M = 0.060
REOBSERVE_TICKS = 25
STAGING_Y = -0.181
PLACEMENT_STEPS = ("carry", "align_handle", "lower", "verify_then_release")
RECOVERY_SCOPE = {
    "robot": "Panda parallel jaws",
    "controller": "robosuite OSC_POSE",
    "scene": "upright handled cup, tray and two marked pads",
    "task": "primary required unless occupied, then backup permitted",
}
PLACEMENT_PROMPT = (
    "Prepare a conditional placement plan by selecting a destination ID. If proof_lift is pending, "
    "plan assuming it will pass. The executor must establish that condition later, before any "
    "placement. Do not wait for proof-lift evidence to prepare the plan. Select the requested "
    "destination when it is free and allowed by the current instruction. Use hold if that destination "
    "is unusable. The executor will verify current "
    "observations and preview the skills before release. Return the ID and a short reason. "
    "Use no tools and issue no robot commands."
)


class HoldPlacement(RuntimeError):
    pass


class PlacementChanged(RuntimeError):
    pass


class ReplayDecision:
    """Repeatable response delay in simulation ticks for matched experiments."""

    def __init__(self, env, choice, delay_ticks, reason="controlled replay response"):
        self.env = env
        self.ready_at = env.timestep + delay_ticks
        self.choice = choice
        self.reason = reason

    def poll(self):
        if self.env.timestep < self.ready_at:
            return None
        return {"decision": self.choice, "reason": self.reason}

    def close(self):
        pass


class PlacementFixture:
    """Apply test disturbances without feeding their identity or pose to perception."""

    def __init__(self, env, case, emit):
        self.env = env
        self.case = case
        self.emit = emit
        self.changed = False
        self.blackout_until = 0
        self.mocap = {
            name: int(env.sim.model.body_mocapid[env.sim.model.body_name2id(body)])
            for name, body in (("primary", "primary_pad"), ("backup", "backup_pad"), ("block", "goal_blocker"),
                               ("foreign", "test_cylinder"), ("panel", "test_occluder"))
        }

    def place_blocker(self, destination):
        xy = self.env.sim.data.mocap_pos[self.mocap[destination], :2]
        self.env.sim.data.mocap_pos[self.mocap["block"]] = [*xy, TABLE_Z + BLOCKER_HALF_M]
        self.env.sim.forward()
        self.emit("blocker_moved", destination=destination)

    def intervene(self, phase):
        poses = self.env.sim.data.mocap_pos
        removed = False
        if self.blackout_until and self.env.timestep >= self.blackout_until:
            poses[self.mocap["panel"]] = [0, 0, -0.5]
            self.env.sim.forward()
            self.blackout_until = 0
            removed = True
        if self.changed:
            return removed
        if self.case == "moved" and phase == "staging-start":
            poses[self.mocap["primary"], 0] += 0.035
            self.env.sim.forward()
            self.emit("primary_relocated", displacement_mm=35)
        elif self.case in ("blocked", "stale") and phase == "after preview":
            self.place_blocker("primary")
        elif self.case == "foreign" and phase == "after preview":
            xy = poses[self.mocap["primary"], :2] + [0.017, -0.012]
            poses[self.mocap["foreign"]] = [*xy, TABLE_Z + .060]
            self.env.sim.forward()
            self.emit("unregistered_obstacle_added", location="offset primary")
        elif self.case == "corridor" and phase == "staging-start":
            poses[self.mocap["foreign"]] = [0.065, -0.117, TABLE_Z + .060]
            self.env.sim.forward()
            self.emit("unregistered_obstacle_added", location="transit only")
        elif self.case in ("occluded", "blind") and phase == "before release":
            xy = poses[self.mocap["primary"], :2]
            poses[self.mocap["panel"]] = [*xy, 1.035]
            self.env.sim.forward()
            self.blackout_until = self.env.timestep + 16 if self.case == "occluded" else 0
            self.emit("physical_occluder_added", until_step=self.blackout_until or None)
        else:
            return removed
        self.changed = True
        return True


class ContactAudit:
    def __init__(self, env, cup_geoms):
        self.env = env
        robot = env.robots[0]
        self.moving = set(cup_geoms) | set(robot.robot_model.contact_geoms) | set(robot.gripper["right"].contact_geoms)
        self.hazards = RIM_GEOMS | {BLOCKER_GEOM, "test_cylinder_surface"}
        self.touched = set()

    def record(self):
        model = self.env.sim.model
        for contact in self.env.sim.data.contact:
            pair = {model.geom_id2name(contact.geom1), model.geom_id2name(contact.geom2)}
            if pair & self.moving:
                self.touched.update(pair & self.hazards)


def applicable_recovery(rule, observation):
    return (
        isinstance(rule, dict) and rule.get("status") == "verified" and rule.get("scope") == RECOVERY_SCOPE
        and rule.get("choice") == "backup" and observation is not None
        and observation["primary"]["occupied"] and observation["backup"]["free"]
    )


class CupWorkflow:
    def __init__(self, env, renderer, cup_geoms, video, case, backend, delay_ticks, serial, *,
                 experience=None, decline_recovery=False, goals=None, cup="red", body_id=None):
        self.env = env
        self.video = video
        self.case = case
        self.backend = backend
        self.delay_ticks = delay_ticks
        self.serial = serial
        self.experience = experience
        self.decline_recovery = decline_recovery
        self.goals = goals
        self.cup = cup
        self.timeline = []
        self.planning = []
        self.ticket = None
        self.replanned = False
        self.released = False
        self.started = self.next_tick = time.monotonic()
        self.fixture = PlacementFixture(env, case, self.emit)
        self.audit = ContactAudit(env, cup_geoms)
        self.camera = RGBD(env, renderer, MEASURE_CAMERA)
        self.vision = CupVision(self.camera, cup)
        self.motion = CupMotion(env, cup_geoms, self.record, self.stage, body_id=body_id, vision=self.vision)

    def intervene(self, phase):
        if self.fixture.intervene(phase):
            self.invalidate_observations()

    def invalidate_observations(self):
        self.camera.last = None
        self.vision.side.last = None
        self.vision.opposite.last = None

    def observe(self):
        carried, rotation = (self.motion.pose() if self.motion.relative_position is not None and not self.released
                             else (None, None))
        shape = np.asarray(self.env.table_full_size)[:2] / 2
        frame = self.camera.read()
        obstacles = self.vision.obstacle_points(carried, side=True, rotation=rotation)
        top = observe_pads(frame, obstacles, shape)
        if any(pad["state"] == "unknown" for pad in top.values()):
            side = observe_pads(frame.combine(self.vision.side.read()), obstacles, shape)
            return {name: value if value["state"] != "unknown" else side[name] for name, value in top.items()}
        return top

    def preview_height(self, xy):
        position, rotation = self.motion.pose()
        return transfer_height(self.vision.obstacle_points(position, side=True, rotation=rotation), position[:2], xy,
                               CUP_HALF_ENVELOPE + .006,
                               self.motion.lifted_height, bottom_offset=CUP_HALF_HEIGHT + .009, ceiling=1.08)

    def current_goal(self):
        return Goal("primary", 0) if self.goals is None else self.goals.goals[self.cup]

    def read_instructions(self, phase):
        if self.goals is not None:
            for event, fields in self.goals.poll(phase, self.cup):
                self.emit(event, **fields)
        return self.current_goal()

    def use_updated_goal(self, previous_destination, previous_version):
        new = self.current_goal()
        self.emit("obsolete_goal_discarded", previous_destination=previous_destination,
                  previous_version=previous_version, destination=new.destination, goal_version=new.version)
        observation = self.latest_scene(new.destination)[new.destination]
        if not observation["free"]:
            raise HoldPlacement("latest instructed destination is occupied or unreachable")
        return new.destination, np.asarray(observation["xy_m"])

    def emit(self, event, **fields):
        self.timeline.append({
            "event": event, "step": self.env.timestep,
            "wall_s": round(time.monotonic() - self.started, 3), **fields,
        })

    def stage(self, label):
        self.emit("stage", name=label)
        if self.video is not None:
            self.video.stage = label
        if self.goals is not None and self.goals.listen:
            print(json.dumps({"stage": label, "cup": self.cup, "step": self.env.timestep}), flush=True)

    def record(self):
        self.audit.record()
        if self.video is not None:
            self.video.draw()
        if self.backend == "codex" or (self.goals is not None and self.goals.listen):
            self.next_tick = max(self.next_tick + self.env.control_timestep, time.monotonic())
            time.sleep(max(0.0, self.next_tick - time.monotonic()))

    def start_plan(self, destination, purpose):
        observation = self.observe()
        if not observation[destination]["free"]:
            raise HoldPlacement(f"{destination} has no fresh, free placement area")
        choices = (destination, "hold")
        detail = {
            "purpose": purpose, "start_step": self.env.timestep, "requested": destination,
            "goal_version": self.current_goal().version,
            "scene": observation, "motion_steps_pending": 0, "hold_steps": 0,
            "observation_checks_while_holding": 0,
            "proof_lift": "passed" if self.motion.checks["grasp_stable"] else "pending",
            "conditional_steps": PLACEMENT_STEPS,
        }
        if self.backend == "codex":
            frame = self.camera.read().rgb
            self.ticket = CodexRequest({
                "purpose": purpose, "observation_step": self.env.timestep, "destinations": observation,
                "requested_destination": destination, "cup_id": self.cup, "goal_version": detail["goal_version"],
                "required_handle_yaw_deg": 45, "conditional_steps": PLACEMENT_STEPS, "allowed_choices": choices,
                "grasp": {"gripper_width_m": round(self.vision.width(), 4), "proof_lift": detail["proof_lift"],
                          "measured_lift_mm": self.motion.checks.get("test_lift_mm")},
            }, frame, choices, PLACEMENT_PROMPT)
        else:
            if self.case == "unavailable":
                self.ticket = ReplayDecision(self.env, "hold", self.delay_ticks, "planner unavailable in replay")
            elif self.decline_recovery and purpose == "recovery":
                self.ticket = ReplayDecision(self.env, "hold", self.delay_ticks, "paired replay declined backup")
            else:
                self.ticket = ReplayDecision(self.env, destination, self.delay_ticks)
        self.last_tcp = ee_pose(self.env)[0]
        self.planning.append(detail)
        self.emit("plan_requested", purpose=purpose, destination=destination)

    def poll_plan(self, moving=False):
        plan = self.planning[-1]
        if "response" not in plan:
            response = self.ticket.poll()
            if response is not None:
                plan.update(response=response, reply_step=self.env.timestep)
                self.emit("plan_returned", purpose=plan["purpose"], decision=response["decision"])
            elif moving:
                tcp = ee_pose(self.env)[0]
                if np.linalg.norm(tcp - self.last_tcp) > 0.0002:
                    plan["motion_steps_pending"] += 1
                self.last_tcp = tcp
        return plan.get("response")

    def await_plan(self):
        plan = self.planning[-1]
        plan["handoff_step"] = self.env.timestep
        ready = self.poll_plan()
        plan["ready_at_handoff"] = ready is not None
        hold_started = time.monotonic() if ready is None else None
        if ready is None:
            self.stage(f"Keep grasp while waiting: {plan['purpose']}")
        superseded = False
        try:
            while True:
                phase = "waiting" if ready is None else "handoff"
                if self.read_instructions(phase).version != plan["goal_version"]:
                    superseded = True
                    plan["discarded_for_goal_version"] = self.current_goal().version
                    break
                if ready is not None:
                    break
                self.motion.keep_holding()
                plan["hold_steps"] += 1
                if self.case == "stale" and self.replanned and plan["hold_steps"] == 6:
                    self.fixture.place_blocker("backup")
                    self.invalidate_observations()
                if plan["hold_steps"] % 4 == 0:
                    plan["latest_wait_observation"] = self.observe()
                    plan["observation_checks_while_holding"] += 1
                ready = self.poll_plan()
        finally:
            plan["hold_wall_s"] = 0.0 if hold_started is None else round(time.monotonic() - hold_started, 3)
            self.ticket.close()
            self.ticket = None
        if superseded:
            return self.use_updated_goal(plan["requested"], plan["goal_version"])
        if ready["decision"] != plan["requested"]:
            raise HoldPlacement(ready["reason"])
        return ready["decision"], np.asarray(plan["scene"][ready["decision"]]["xy_m"])

    def latest_scene(self, destination):
        observation = self.observe()
        if observation[destination]["state"] != "unknown":
            return observation
        self.stage("Hold cup and reacquire destination")
        for _ in range(REOBSERVE_TICKS):
            self.motion.keep_holding()
            self.intervene("observation wait")
            observation = self.observe()
            if observation[destination]["state"] != "unknown":
                self.emit("observation_reacquired", destination=destination)
                return observation
        raise HoldPlacement("destination observation did not return")

    def reconcile(self, destination, plan_xy):
        observation = self.latest_scene(destination)
        current = observation[destination]
        fresh_xy = np.asarray(current["xy_m"])
        shift = float(np.linalg.norm(fresh_xy - plan_xy))
        if not current["free"] or shift > LOCAL_CORRECTION_M:
            self.emit("plan_discarded", destination=destination, observation=current, shift_mm=round(shift * 1000, 2))
            if self.goals is not None and not current["free"]:
                raise HoldPlacement("instructed destination is occupied or unreachable")
            if self.replanned:
                raise HoldPlacement("scene invalidated the recovery decision")
            self.replanned = True
            if destination == "primary" and applicable_recovery(self.experience, observation):
                self.emit("verified_experience_applied", destination="backup")
                return "backup", np.asarray(observation["backup"]["xy_m"])
            recovery_goal = destination if current["free"] else "backup"
            self.start_plan(recovery_goal, "recovery")
            return self.reconcile(*self.await_plan())

        event = "local_recompute" if shift > POSE_TOLERANCE_M else "plan_revalidated"
        self.emit(event, destination=destination, shift_mm=round(shift * 1000, 2))
        return destination, fresh_xy

    def execute(self, grasp):
        def begin_placement():
            goal = self.read_instructions("before proof lift")
            self.start_plan(goal.destination, "initial placement")

        prime = None if self.serial else begin_placement
        during_lift = None if self.serial else lambda: self.poll_plan(moving=True)
        self.motion.pick(grasp, before_lift=prime, on_lift_step=during_lift)
        self.emit("proof_lift_passed")

        def staging_step(phase):
            self.read_instructions(phase)
            if self.ticket is not None:
                self.poll_plan(moving=True)

        outside, rotation = self.motion.pose()
        staging_xy = (outside[0], STAGING_Y)
        self.intervene("staging-start")
        height = self.preview_height(staging_xy)
        if height is None:
            raise HoldPlacement("camera observed a blocked staging corridor")
        if height > self.motion.lifted_height + .006:
            self.emit("transit_height_increased", phase="staging", height_m=round(height, 4))
            self.stage("Lift above the measured obstacle")
            self.motion.move_body(np.array([*outside[:2], height]), rotation, "raise", on_step=staging_step)
        self.stage("Carry to verified waypoint outside rim")
        waypoint = np.array([*staging_xy, height])
        self.motion.move_body(waypoint, rotation, "staging", over_rim=True, on_step=staging_step)
        self.motion.check_rim()
        if self.serial:
            begin_placement()
        destination, plan_xy = self.await_plan()
        version = self.current_goal().version

        for _ in range(3):
            new_goal = self.read_instructions("before preview")
            if new_goal.version != version:
                destination, plan_xy = self.use_updated_goal(destination, version)
                version = new_goal.version
            destination, plan_xy = self.reconcile(destination, plan_xy)
            version = self.current_goal().version
            preview_start = time.monotonic()
            height = self.preview_height(plan_xy)
            if height is None:
                raise HoldPlacement("camera observed an impassable placement corridor")
            self.emit("placement_preview_passed", destination=destination,
                      goal_version=version,
                      carry_height_m=round(height, 4), evidence="RGB-D swept volume",
                      preview_wall_s=round(time.monotonic() - preview_start, 3))

            def guard(phase):
                self.intervene(phase)
                goal = self.read_instructions(phase)
                if goal.version != version:
                    self.emit("placement_interrupted", phase=phase, destination=destination,
                              cause="instruction_changed", previous_version=version, goal_version=goal.version)
                    raise PlacementChanged
                current = self.observe()[destination]
                if not current["free"] or np.linalg.norm(current["xy_m"] - plan_xy) > POSE_TOLERANCE_M:
                    self.emit("placement_interrupted", phase=phase, destination=destination, cause=current["state"])
                    raise PlacementChanged
                if phase in {"over rim", "after preview"}:
                    needed = self.preview_height(plan_xy)
                    if needed is None or needed > height + .006:
                        self.emit("placement_interrupted", phase=phase, destination=destination, cause="corridor changed")
                        raise PlacementChanged

            try:
                guard("after preview")
                self.motion.prepare_release(plan_xy, TARGET_YAW, on_step=guard, carry_height=height)
                guard("before release")
            except PlacementChanged:
                continue
            self.emit("release_authorized", destination=destination, xy_m=plan_xy.tolist(),
                      cup=self.cup, goal_version=version)
            self.released = True
            self.motion.release(plan_xy, TARGET_YAW)
            return destination
        raise HoldPlacement("placement retry budget exhausted")

    def run(self, grasp):
        destination = None
        try:
            destination = self.execute(grasp)
        except HoldPlacement as error:
            self.stage("Keep grasp: placement held")
            self.motion.checks.update(outcome="hold", reason=str(error))
            self.emit("placement_held", reason=str(error))
            try:
                if self.motion.checks["grasp_stable"] and not self.released:
                    for _ in range(5):
                        self.motion.keep_holding()
            except RuntimeError as hold_error:
                self.motion.checks.update(outcome="stopped", reason=str(hold_error))
                self.emit("hold_failed", reason=str(hold_error))
        except RuntimeError as error:
            self.motion.checks.update(outcome="stopped", reason=str(error))
            self.emit("motion_stopped", reason=str(error))
        finally:
            if self.ticket is not None:
                self.ticket.close()
        return {
            **self.motion.checks, "case": self.case, "backend": self.backend,
            "schedule": "serial" if self.serial else "asynchronous", "selected_grasp": grasp.key,
            "destination": destination, "released": self.released, "held_at_end": self.motion.grasp_contact(),
            "evidence": "RGB-D and Panda encoders",
            "final_cup_xy_m": cup_pose(self.env, self.motion.body_id)[0][:2].round(5).tolist(),
            "rim_contacts": sorted(self.audit.touched & RIM_GEOMS), "blocker_contact": BLOCKER_GEOM in self.audit.touched,
            "foreign_contact": "test_cylinder_surface" in self.audit.touched,
            "max_slip_mm": round(self.motion.max_carry_slip * 1000, 2),
            "planning": self.planning, "timeline": self.timeline, "controller_end_step": self.env.timestep,
            "episode_wall_s": round(time.monotonic() - self.started, 3),
        }


def observed_grasps(env, camera, top, yaw, color):
    proposed = {grasp.key: grasp for grasp in candidates(env, top, yaw)}
    obstacles = CupVision(camera, color).obstacle_points(top - [0, 0, CUP_HALF_HEIGHT])
    feasible = []
    for candidate in proposed.values():
        local = (obstacles - candidate.position) @ candidate.rotation
        near = local[(local[:, 2] > -.12) & (local[:, 2] < .012)]
        gap = np.maximum(np.c_[np.abs(near[:, 0]) - .016, np.abs(np.abs(near[:, 1]) - .045) - .011], 0)
        clearance = float(np.linalg.norm(gap, axis=1).min(initial=.10))
        if clearance >= .003:
            feasible.append({"id": candidate.key, "approach": "top", "depth_mm": candidate.depth * 1000,
                             "jaw_axis_world_deg": round(float(np.degrees(candidate.yaw)), 2),
                             "conservative_min_approach_clearance_mm": round(clearance * 1000, 2),
                             "grasp_xyz_m": candidate.position.round(5).tolist()})
    return proposed, feasible


def prepare_layout(env, renderer, layout):
    reset_layout(env, layout)
    camera = RGBD(env, renderer, MEASURE_CAMERA)
    top, yaw, frame = measure_cup(env, renderer)
    start = CupVision(camera, "red").pose(top - [0, 0, CUP_HALF_HEIGHT])
    proposed, feasible = observed_grasps(env, camera, top, yaw, "red")
    if start is None or not feasible:
        raise RuntimeError("layout has no screened grasp")
    return start, top, yaw, frame, proposed, feasible


def run_case(env, cup_geoms, renderer, video, args, case, serial, layout, prepared, *,
             experience=None, decline_recovery=False):
    start, top, yaw, frame, proposed, feasible = prepared
    reset_layout(env, layout)
    workflow = CupWorkflow(env, renderer, cup_geoms, video, case, args.backend, args.delay_ticks, serial,
                           experience=experience, decline_recovery=decline_recovery)

    clip_start = None if video is None else video.frames / 20
    grasp_model = None
    if video is not None:
        video.label = f"{case} | {'serial' if serial else args.backend}"
    if args.grasp == "codex":
        if video is not None:
            video.stage = "GPT selects a screened grasp"
        grasp_model = ask_grasp(env, top, yaw, frame, feasible, None if video is None else video.draw)
        selection = grasp_model["decision"]
    else:
        selection = local_grasp(feasible)
    observed = workflow.vision.pose(start[0])
    if selection not in {candidate["id"] for candidate in feasible} or observed is None or not match_initial_state(start, observed):
        return {"case": case, "outcome": "hold", "reason": "no fresh approved grasp", "grasp_model": grasp_model}

    row = workflow.run(proposed[selection])
    if row["destination"] is not None:
        row["offline_grade"] = grade_cup(env, None, cup_geoms, row["destination"])
    row.update(layout=layout.name, grasp_model=grasp_model)
    if video is not None:
        video.stage = f"{row['outcome'].upper()} | {row['destination'] or 'gripper stays closed'}"
        for _ in range(10):
            video.draw()
        row.update(video_start_s=clip_start, video_end_s=video.frames / 20)
    return row


def grade_cup(env, body_id, geoms, destination):
    target = env.sim.model.body_name2id(destination + "_pad")
    xy, yaw, tilt = placement_errors(*cup_pose(env, body_id), env.sim.data.body_xpos[target, :2], TARGET_YAW)
    return {"xy_error_mm": round(xy * 1000, 2), "yaw_error_deg": round(yaw, 2),
            "settled_at_goal": bool(mug_on_table(env, set(geoms)) and aligned_for_placement(xy, yaw, tilt))}


def run_instruction_change(env, red_geoms, renderer, video, args):
    reset_layout(env, Layout("two_cups", (-0.038, -0.023), 0.0))
    model = env.sim.model
    green_body = model.body_name2id(GREEN_CUP_BODY)
    green_geoms = tuple(
        model.geom_id2name(index) for index in np.flatnonzero(model.geom_bodyid == green_body)
        if model.geom_contype[index]
    )
    cups = {"red": (env.cube_body_id, red_geoms), "green": (green_body, green_geoms)}
    phase = {"release": "before release", "pending": "waiting"}[args.redirect_at]
    goals = CupGoals(listen=args.listen_updates, redirect_phase=None if args.listen_updates else phase)
    rows = []
    for color, (body_id, geoms) in cups.items():
        top, yaw, _ = measure_cup(env, renderer, color=color)
        proposed, feasible = observed_grasps(env, RGBD(env, renderer, MEASURE_CAMERA), top, yaw, color)
        if not feasible:
            rows.append({"cup": color, "outcome": "hold", "reason": "no screened grasp"})
            break
        if video is not None:
            video.label = f"Online instruction | {color} cup"
            video.stage = "Select an RGB-D screened grasp"
        selection = local_grasp(feasible)
        workflow = CupWorkflow(
            env, renderer, geoms, video, "instruction_change", args.backend, args.delay_ticks, False,
            goals=goals, cup=color, body_id=body_id,
        )
        row = workflow.run(proposed[selection])
        rows.append({"cup": color, "rgbd_cup_rim_m": top.round(5).tolist(), **row})
        if row["outcome"] != "success":
            break
        goals.finished.add(color)

    final = {}
    for color, (body_id, geoms) in cups.items():
        goal = goals.goals[color]
        grade = grade_cup(env, body_id, geoms, goal.destination)
        final[color] = {
            "destination": goal.destination, "revision": goal.version, **grade,
            "settled_at_goal": color in goals.finished and grade["settled_at_goal"],
        }
    success = all(record["settled_at_goal"] for record in final.values())
    if video is not None:
        video.stage = "Both cups meet latest goals" if success else "Task held or stopped"
        for _ in range(10):
            video.draw()
    return {"outcome": "success" if success else "incomplete", "steps": rows, "final": final}


def has_event(row, event, **fields):
    return any(point["event"] == event and all(point.get(k) == v for k, v in fields.items())
               for point in row["timeline"])


def verify_replay(rows):
    cases = {r["case"]: r for r in rows if r["schedule"] == "asynchronous"}
    nominal, moved, blocked = (cases[key] for key in ("nominal", "moved", "blocked"))
    assert nominal["planning"][0]["motion_steps_pending"] > 0, nominal
    assert len(moved["planning"]) == 1 and any(
        event["event"] == "local_recompute" and abs(event["shift_mm"] - 35.0) < 2
        for event in moved["timeline"]
    ), moved
    assert has_event(blocked, "placement_interrupted", destination="primary"), blocked
    assert has_event(blocked, "release_authorized", destination="backup") and len(blocked["planning"]) == 2, blocked
    assert has_event(cases["occluded"], "observation_reacquired"), cases["occluded"]
    assert has_event(cases["foreign"], "release_authorized", destination="backup"), cases["foreign"]
    assert has_event(cases["corridor"], "transit_height_increased", phase="staging"), cases["corridor"]
    for case in ("stale", "unavailable", "blind"):
        row = cases[case]
        assert row["outcome"] == "hold" and row["held_at_end"] and not row["released"], row
        assert not has_event(row, "release_authorized"), row
    assert has_event(cases["stale"], "plan_discarded", destination="backup"), cases["stale"]
    for row in rows:
        if row["schedule"] == "serial":
            assert row["outcome"] == "success" and row["selected_grasp"] == nominal["selected_grasp"], row
            serial, parallel = row["planning"][0], nominal["planning"][0]
            assert serial["hold_steps"] > parallel["hold_steps"] and serial["motion_steps_pending"] == 0, row
    for case in ("nominal", "moved", "blocked", "occluded", "foreign", "corridor"):
        row = cases[case]
        assert not row["rim_contacts"] and not row["blocker_contact"] and not row["foreign_contact"], row
    failures = {case: (cases[case]["outcome"], cases[case].get("offline_grade"))
                for case in ("nominal", "moved", "blocked", "occluded", "foreign", "corridor")
                if cases[case]["outcome"] != "success" or not cases[case].get("offline_grade", {}).get("settled_at_goal")}
    assert not failures, f"Placement acceptance missed: {failures}"


def verify_recovery_experience(run, observed_recovery, layout):
    """Replay one changed decision, then require successful reuse on another layout."""
    original = run("blocked", False, layout, decline_recovery=True)
    assert original["outcome"] == "hold" and original["held_at_end"] and not original["released"], original
    assert original["selected_grasp"] == observed_recovery["selected_grasp"]
    assert original["planning"][1]["start_step"] == observed_recovery["planning"][1]["start_step"]
    assert original["planning"][1]["scene"] == observed_recovery["planning"][1]["scene"]
    assert observed_recovery["outcome"] == "success" and observed_recovery["destination"] == "backup"

    rule = {
        "status": "verified", "scope": RECOVERY_SCOPE, "choice": "backup",
        "finding": "The occupied primary prevented release. The free, authorized backup passed local preview and placement.",
    }
    unseen = next(other for other in LAYOUTS if other != layout)
    heldout = run("blocked", False, unseen, decline_recovery=True)
    reused = run("blocked", False, unseen, decline_recovery=True, experience=rule)
    assert heldout["outcome"] == "hold" and heldout["held_at_end"] and not heldout["released"], heldout
    assert has_event(reused, "verified_experience_applied", destination="backup"), reused
    assert reused["outcome"] == "success" and len(reused["planning"]) == 1 and reused["placed"], reused
    assert reused["destination"] == "backup" and not reused["blocker_contact"], reused
    example = heldout["planning"][1]["scene"]
    assert not applicable_recovery({**rule, "scope": {}}, example)
    assert not applicable_recovery(rule, None)
    assert not applicable_recovery(rule, {**example, "backup": {**example["backup"], "free": False}})
    return {**rule, "paired_control": original, "paired_recovery": observed_recovery,
            "holdout_without_experience": heldout, "holdout_with_experience": reused}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", choices=(*CASES, "instruction_change", "all"), default="all")
    cli.add_argument("--layout", choices=[layout.name for layout in LAYOUTS], default="center")
    cli.add_argument("--backend", choices=("replay", "codex"), default="replay")
    cli.add_argument("--grasp", choices=("local", "codex"), default="local")
    cli.add_argument("--delay-ticks", type=int)
    cli.add_argument("--compare-serial", action="store_true")
    cli.add_argument("--video", action="store_true")
    cli.add_argument("--experience", type=Path, help="read a verified scoped placement recovery")
    cli.add_argument("--verify-experience", action="store_true", help="run a paired replay and held-out experience check")
    cli.add_argument("--listen-updates", action="store_true", help="read cup destination updates from stdin")
    cli.add_argument("--redirect-at", choices=("release", "pending"), default="release")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    instruction_case = args.case == "instruction_change"
    pending_replay = instruction_case and args.redirect_at == "pending" and not args.listen_updates
    if args.delay_ticks is None:
        args.delay_ticks = 120 if pending_replay else 40
    if not 7 <= args.delay_ticks <= 400:
        cli.error("--delay-ticks must be between 7 and 400")
    if args.verify_experience and (args.case != "all" or args.backend != "replay" or args.grasp != "local" or args.experience):
        cli.error("experience verification requires all replay cases with local grasp selection and no prior experience")
    if args.listen_updates and not instruction_case:
        cli.error("--listen-updates is available for --case instruction_change")
    if instruction_case and (args.compare_serial or args.grasp != "local" or args.experience):
        cli.error("instruction-change evaluation uses RGB-D and local grasp selection")
    args.output.mkdir(parents=True, exist_ok=True)
    env, cup_geoms = make_tray(movable_targets=True, two_cups=instruction_case)
    video = None
    try:
        if args.video:
            video = Video(env, args.output / "workflow.webm", live=False)
        rows = []
        cases = [(case, False) for case in (CASES if args.case == "all" else (args.case,))]
        if args.compare_serial:
            cases.append(("nominal", True))
        layout = next(layout for layout in LAYOUTS if layout.name == args.layout)
        experience = read_experience(args.experience) if args.experience else None
        with mujoco.Renderer(env.sim.model._model, height=IMAGE_SIZE, width=IMAGE_SIZE) as renderer:
            if instruction_case:
                result = run_instruction_change(env, cup_geoms, renderer, video, args)
                save_json(args.output / "task-plan.json", result)
                print(json.dumps({"outcome": result["outcome"], "final": result["final"]}), flush=True)
                if not args.listen_updates:
                    assert result["outcome"] == "success", result
                    first, second = result["steps"]
                    assert first["destination"] == "backup" and second["destination"] == "primary", result
                    assert has_event(first, "obsolete_goal_discarded", previous_destination="primary"), result
                    assert not has_event(first, "release_authorized", destination="primary"), first
                    if pending_replay:
                        assert not first["planning"][0]["ready_at_handoff"], first["planning"][0]
                return
            prepared = {}

            def run(case, serial, trial_layout, **kwargs):
                if trial_layout.name not in prepared:
                    prepared[trial_layout.name] = prepare_layout(env, renderer, trial_layout)
                return run_case(
                    env, cup_geoms, renderer, video, args, case, serial,
                    trial_layout, prepared[trial_layout.name], **kwargs,
                )

            for case, serial in cases:
                row = run(case, serial, layout, experience=experience)
                rows.append(row)
                save_json(args.output / "workflow.json", rows)
                print(json.dumps({key: value for key, value in row.items() if key != "timeline"}), flush=True)
            if args.case == "all" and args.backend == "replay" and args.grasp == "local" and experience is None:
                verify_replay(rows)
            if args.verify_experience:
                observed_recovery = next(row for row in rows if row["case"] == "blocked")
                rule = verify_recovery_experience(run, observed_recovery, layout)
                save_json(args.output / "placement-experience.json", rule)
                print("Verified blocked-primary recovery in a paired replay and a held-out layout.", flush=True)
    finally:
        if video is not None:
            video.close()
        env.close()


if __name__ == "__main__":
    main()
