"""Unit checks for the bench-only action vocabulary. No robot, recordings or API key."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/robodojo-x5"
with patch.object(sys, "path", [str(BENCH), *sys.path]):
    import action_motion as motion
    from action_execution import guard_command
    from action_workspace import Permit, Workspace, digest
    from action_skills import Routes
    from action_tools import ActionTools
    from withdraw_proposal import box, pick, tcp
    from native_actions import verdict


EDIT = """def diagonal(start, goal):
    mid = ((start[0]+goal[0])/2, start[1], goal[2], goal[3]/2)
    return [mid, goal]
"""


class RouteTests(unittest.TestCase):
    start = [-220, -250, 930, 0]
    goal = [-140, -240, 965, -45]

    def setUp(self):
        self.routes = Routes()

    def expand(self, **kw):
        return self.routes.expand(kw, self.start)["points"]

    def test_original_literal_new_and_edit(self):
        self.assertEqual(self.expand(points=[self.goal]), self.expand(skill="direct", goal=self.goal))
        self.assertEqual(self.expand(skill="raise_then_shift", goal=self.goal)[0], (-220, -250, 965, 0))
        original = self.routes.read("raise_then_shift")
        other = Routes()
        with self.assertRaises(ValueError):
            other.draft(EDIT, original["version"])
        entry = self.routes.draft(EDIT, original["version"])
        self.assertEqual(entry["mode"], "edited")
        self.assertEqual(
            self.expand(skill=entry["name"], goal=self.goal), [(-180, -250, 965, -22.5), tuple(self.goal)]
        )
        with self.assertRaises(ValueError):
            other.expand(dict(skill=entry["name"], goal=self.goal), self.start)
        self.assertEqual(other.draft(EDIT)["mode"], "new")
        entry["source"] = "ignored"
        self.assertEqual(self.routes.read(entry["name"])["source"], EDIT)
        self.assertEqual(self.routes.read("raise_then_shift"), original)
        with self.assertRaises(ValueError):
            self.routes.draft(EDIT)

    def test_restricted_expressions_and_finite_dimensions(self):
        for body in [
            "import os\n    return [goal]",
            "return [start.copy()]",
            "return [goal.__class__]",
            "return [(goal[0],0,1,goal[4])]",
            "return [(0,0,900,1/0)]",
            "return [goal, *start]",
        ]:
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.routes.draft("def route(start, goal):\n    " + body)
        for p in [[0, 1, 2], [0, 1, 990, True], [0, 1, float("nan"), 0], [0, 1, float("inf"), 0]]:
            with self.subTest(p=p), self.assertRaises(ValueError):
                self.expand(points=[p])

    def test_no_hidden_goal_or_joint_overrides(self):
        entry = self.routes.draft("def bad(start, goal):\n    return [start]")
        for a in [
            dict(skill=entry["name"], goal=self.goal),
            dict(points=[self.goal], joints=[]),
            dict(points=[self.goal], skill="direct", goal=self.goal),
            dict(points=[self.goal] * 17),
        ]:
            with self.assertRaises(ValueError):
                self.expand(**a)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.pose = pick.grip_pose(np.array([-0.23, -0.27]), np.array([0.0, 1.0]), 0.017, lift=0.12)
        state = {}
        for name in ("left", "right"):
            state[name + "_arm_joint_state"] = [0.0] * 6
            state[name + "_gripper_width_m"] = [0.086]
            state[name + "_ee_pose"] = self.pose.tolist()
            state[name + "_ee_joint_state"] = [1.0]
        self.obs = {"state": state}
        self.model = NS(frames=lambda *a: ([self.pose], None))
        self.left = dict(op="move", arm="left", skill="direct", goal=[-210, -260, 975, 8])
        self.right = dict(op="move", arm="right", points=[[-194, -265, 970, -32]], delay=4)

    def compile(self, actions, *, held=None, budget=100):
        def ik(arm, poses):
            return dict(ok=True, joints=np.repeat((np.arange(1, len(poses) + 1) / 100.0)[:, None], 6, axis=1))

        with patch.object(motion, "dual_sweep", return_value={}) as sweep:
            result, _ = motion.compile_motion(
                self.obs, actions, Routes(), ik, self.model, None, {}, held=held, budget=budget
            )
            sweep.assert_called_once()
        return result

    def test_real_pose_numpy_to_route_and_ik(self):
        a = self.compile([self.left])
        b = self.compile([dict(op="move", arm="left", points=[self.left["goal"]])])
        self.assertEqual(a.commands, b.commands)
        np.testing.assert_allclose(tcp(a.left[-1]), [-0.210, -0.260, 0.975])
        np.testing.assert_allclose(a.right, np.tile(self.pose, (len(a.commands), 1)))

    def test_both_arms_chosen_by_planner(self):
        m = self.compile([self.right, self.left])
        self.assertEqual(len(m.commands), 4 + len(m.segments["right"]))
        np.testing.assert_array_equal(m.path[:5, 7:13], 0)
        np.testing.assert_allclose(m.path[5, 7:13], 0.01)
        np.testing.assert_array_equal(m.path[-1, :6], m.segments["left"].joints[-1])
        self.assertIsNone(m.geometry["held_arm"])
        self.assertIsNone(m.geometry["withdraw"])

    def test_hold_on_right_keeps_command_under_load(self):
        state = self.obs["state"]
        state["right_gripper_width_m"] = [0.011]
        state["right_ee_joint_state"] = [0.08]
        held = NS(arm=NS(name="right"), stage="lifted", grip_command=0.04)
        for actions in [[self.left], [self.left, self.right]]:
            m = self.compile(actions, held=held)
            self.assertEqual(m.geometry["held_arm"], "right")
            self.assertTrue(all(c["grippers"] == dict(left=1.0, right=0.04) for c in m.commands))

    def test_reject_invalid_combinations(self):
        for actions in [
            [self.left, self.left],
            [self.right],
            [self.left | dict(delay=True)],
            [self.left | dict(op="withdraw")],
            [self.left | dict(goal=[-185, -210, 856, 0])],
        ]:
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                self.compile(actions)
        with self.assertRaises(ValueError):
            self.compile([self.left], budget=1)


class PermitTests(unittest.TestCase):
    def setUp(self):
        ws = self.ws = Workspace.__new__(Workspace)
        ws.routes = Routes()
        ws.halted = False
        ws.c = NS(
            step=17,
            actions_sent=17,
            box_plan=None,
            held_objects={},
            hold=None,
            check=Mock(),
            box_locked=False,
            phase_name="planner",
        )
        ws.state_key = Mock(return_value="before")
        self.cmd = dict(joints=dict(left=[0.01] * 6, right=[0.02] * 6), grippers=dict(left=1.0, right=1.0))
        self.owner = NS(commands=[self.cmd.copy()], geometry=dict(withdraw=None))
        ws.ticket = Permit("one", "motion", "before", 17, self.owner, [self.cmd], digest([self.cmd]), [])
        ws.c.permit = ws.c.dispatch = self.owner
        ws.c.lease = ws.ticket

    def test_one_shot_and_latest_only(self):
        self.assertIs(self.ws.consume("one").owner, self.owner)
        with self.assertRaises(ValueError):
            self.ws.consume("one")

    def test_invalid_id_discards_ticket(self):
        with self.assertRaises(ValueError):
            self.ws.consume("old")
        self.assertIsNone(self.ws.ticket)

    def test_changed_state_invalidates(self):
        self.ws.state_key.return_value = "stale"
        with self.assertRaises(ValueError):
            self.ws.consume("one")

    def test_changed_command_invalidates(self):
        self.owner.commands[0]["grippers"] = {}
        with self.assertRaises(ValueError):
            self.ws.consume("one")

    def test_contact_mutation_is_rejected_before_first_command(self):
        c = self.ws.c
        p = c.hold = NS(
            arm=NS(name="left"),
            fixed=NS(name="right", joints=np.array([0.02] * 6), command=1.0),
            joints=np.array([[0.01] * 6, [0.01] * 6]),
            phases=["approach", "close"],
            commands=[1.0, 1.0],
        )
        commands = [self.cmd, self.cmd]
        self.ws.ticket = Permit("test", "pick", "before", c.step, p, commands, digest(commands), [])
        p.commands[1] = 0.0
        with self.assertRaisesRegex(ValueError, "接触指令已变更"):
            self.ws.consume("test")
        self.assertEqual(c.actions_sent, 17)

    def test_new_rejected_preview_revokes_older_permit(self):
        self.ws.serial = 1
        tools = ActionTools(self.ws)
        reply = tools.invoke("preview_actions", dict(actions=[]))
        self.assertFalse(reply["ok"])
        self.assertEqual(reply["sent"], 0)
        self.assertIsNone(self.ws.ticket)
        self.assertEqual(self.ws.c.actions_sent, 17)

    def test_dispatch_checks_current_step_and_action(self):
        c = self.ws.c
        guard_command(c, 1, motion=self.owner, **self.cmd)
        with self.assertRaises(ValueError):
            guard_command(c, 1, motion=self.owner, joints={}, grippers=self.cmd["grippers"])
        c.step += 1
        c.actions_sent += 1
        with self.assertRaises(ValueError):
            guard_command(c, 1, motion=self.owner, **self.cmd)

    def test_preview_only_has_no_execution_and_save_discards_permit(self):
        tools = ActionTools(self.ws)
        self.assertNotIn("execute_preview", [s["name"] for s in tools.specs()])
        self.assertTrue(tools.invoke("save_skill", dict(source=EDIT))["ok"])
        self.assertIsNone(self.ws.ticket)
        self.assertFalse(tools.invoke("execute_preview", dict(plan_id="one"))["ok"])
        self.assertEqual(self.ws.c.step, 17)

    def test_extra_goal_depends_on_measured_lift(self):
        self.ws.outcome = lambda: dict(reached=True)
        self.assertTrue(verdict(self.ws, False)["reached"])
        self.assertFalse(verdict(self.ws, True)["reached"])
        pose = pick.grip_pose(np.array([-0.23, -0.27]), np.array([0.0, 1.0]), 0.017)
        self.ws.c.held_objects["right"] = NS(arm=NS(name="right"), measured_at_close=pose)
        self.ws.c.fast = Mock()
        for height, expected in [(0.089, False), (0.091, True)]:
            lifted = pose.copy()
            lifted[2] += height
            with patch.object(box.Arm, "read", return_value=NS(pose=lifted)):
                self.assertEqual(verdict(self.ws, True)["reached"], expected)


if __name__ == "__main__":
    unittest.main()
