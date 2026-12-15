"""No model or network requests. Exercise the real tool loop with scripted replies."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from nero_api_planner import OpenAIPlanner

DATA = Path(__file__).resolve().parents[1] / "benchmarks/robodojo-x5"
with patch.object(sys, "path", [str(DATA), *sys.path]):
    import skill_program
    import plan_carry
    import check_carry as check
    import offline_carry as carry
    from carry_tools import tools_for


class RouteLanguage(unittest.TestCase):
    def test_coordinates_follow_input(self):
        self.assertEqual(skill_program.route(check.NEW, (0, 1, .9), (2, 2, 1)),
                         [(1., 1.5, 1.012), (2., 2., 1.)])
        base = carry.read_skill()
        self.assertEqual(skill_program.route(base["source"], (0, 0, 0), (1, 1, 1)), [(1., 1., 1.)])

    def test_invalid_input_is_never_executed(self):
        for code in ("import sys\n    return [goal]", "while True: pass",
                     "return [start.__class__, goal]", "return [(1/0,0,0)]",
                     "return [(__import__('os'), 0, 0)]", "return [goal] * 100000",
                     "return [(True, 0, 1)]", "return [(1e999, 0, 1)]",
                     "return [(start[-1], 1, 1)]", "return [1, 2, 3]", "return []",
                     "return [" + "goal,"*17 + "]", "start = goal\n    return [goal]",
                     "return [goal]\n    pass", "return [goal]" + " "*4096):
            with self.subTest(code=code[:40]), self.assertRaises(ValueError):
                skill_program.route("def route(start, goal):\n    "+code, (0, 0, 0), (1, 1, 1))

    @unittest.skipUnless((check.ARCHIVE/"states.jsonl").is_file(), "requires local capture")
    def test_original_grip_provenance(self):
        check.check_archive(check.ARCHIVE)

    def test_invalid_drafts_do_not_fall_back(self):
        obs, goal = carry.initial()
        host = carry.OfflineCarry(None, obs)
        tools = tools_for(host, goal)
        for bad in ({"source": None, "parent": None}, {"source": check.NEW, "parent": "old"},
                    {"source": "bad", "parent": None}, {"source": check.NEW, "parent": None, "stable": True},
                    {"source": "def f(start, goal): return [start]", "parent": None}):
            self.assertFalse(tools.invoke("preview_route", bad)["ok"])
        self.assertFalse(tools.invoke("simulate_route", {"plan_id": "forged"})["ok"])
        self.assertFalse(tools.invoke("send_action", {})["ok"])
        self.assertFalse(host.sent)


@unittest.skipUnless((check.ASSETS/"third_party/curobo/robot/x5_v2/X5A.urdf").is_file(), "requires X5 assets")
class CarryChecks(unittest.TestCase):
    def setUp(self):
        obs, self.goal = carry.initial()
        self.host = carry.OfflineCarry(check.load_model(check.ASSETS), obs)

    def test_three_routes_and_rejections(self):
        results = check.run(self.host.model)
        self.assertEqual([r["sent"] for r in results["routes"]], [40, 51, 43])
        self.assertEqual([r["sent"] for r in results["rejected"]], [0]*5)
        self.assertEqual(results["routes"][1]["parent"], carry.read_skill()["version"])

    def test_recorded_planner_calls_without_network(self):
        records = DATA / "carry-20261214"
        for name, count in (("side-short", 59), ("original-short", 40), ("side-01", 93), ("original-01", 86)):
            with self.subTest(name=name):
                data = json.loads((records / (name+".json")).read_bytes())
                result = plan_carry.verify(data, check.ASSETS)
                self.assertTrue(result["reached"])
                self.assertEqual(result["steps"], count)
                self.assertEqual(data["case"], name.split("-")[0])
                self.assertEqual(data["instructions"] == plan_carry.EFFICIENT, name.endswith("-short"))
        data["calls"][0]["arguments"]["source"] = check.BLOCKED
        with self.assertRaisesRegex(ValueError, "attribution"):
            plan_carry.verify(data, check.ASSETS)

    def test_copy_changes_route_without_changing_original(self):
        tools = tools_for(self.host, self.goal)
        base = tools.invoke("read_route", {})
        edited = tools.invoke("preview_route", check.examples()["edited"])
        self.assertEqual(edited["parent"], base["version"])
        self.assertNotEqual(edited["version"], base["version"])
        self.assertEqual(tools.invoke("read_route", {}), base)
        self.assertFalse(tools.invoke("preview_route", {"source":None, "parent":None})["ok"])
        self.assertFalse(tools.invoke("simulate_route", {"plan_id":edited["plan_id"]})["ok"])
        self.assertFalse(self.host.sent)

    def test_rejected_edit_and_superseding_preview_revoke_old_ticket(self):
        for invalid in (False, True):
            ticket = self.host.preview(self.goal)["plan_id"]
            if invalid:
                with self.assertRaises(ValueError):
                    self.host.preview(self.goal, check.BLOCKED)
            else:
                self.host.preview(self.goal, check.NEW)
            with self.assertRaises(ValueError):
                self.host.execute(ticket)
        self.assertFalse(self.host.sent)

    def test_recheck_both_arms_scene_and_budget(self):
        for field in ("revision", "scene", "step", "limit", "grip_command", "stable",
                      "left_gripper_width_m", "right_arm_joint_state"):
            with self.subTest(field=field):
                ticket = self.host.preview(self.goal)["plan_id"]
                obs = self.host.obs
                if field in obs:
                    obs[field] = False if field == "stable" else obs[field] + 1
                else:
                    obs["state"][field][0] += .0001
                with self.assertRaisesRegex(ValueError, "过期"):
                    self.host.execute(ticket)
                self.host.obs = carry.initial()[0]
        self.assertFalse(self.host.sent)
        self.host.obs["limit"] = self.host.obs["step"]+39
        with self.assertRaisesRegex(ValueError, "预算"):
            self.host.preview(self.goal)

    def test_slip_signal_during_execution_stops_next_command(self):
        ticket = self.host.preview(self.goal)["plan_id"]
        simulate = self.host._simulate

        def slip(command):
            simulate(command)
            self.host.obs["stable"] = False

        with patch.object(self.host, "_simulate", side_effect=slip):
            with self.assertRaisesRegex(ValueError, "执行期间"):
                self.host.execute(ticket)
        self.assertEqual(len(self.host.sent), 1)
        with self.assertRaises(ValueError):
            self.host.execute(ticket)
        with self.assertRaises(ValueError):
            self.host.preview(self.goal)

    def test_new_route_without_library_and_one_use_only(self):
        with patch.object(carry, "read_skill", side_effect=AssertionError("skill accessed")), \
             patch.object(carry.hold, "aside_route", side_effect=AssertionError("skill invoked")):
            p = self.host.preview(self.goal, check.NEW)
            p["points"].clear()
            p["source"] = check.BLOCKED
            after = self.host.execute(p["plan_id"])
            self.assertEqual(after["step"], 140)
            with self.assertRaises(ValueError):
                self.host.execute(p["plan_id"])
            self.assertEqual(carry.digest(self.host.sent), p["commands_sha256"])

    def test_scripted_planner_can_recover_from_rejection(self):
        tools = tools_for(self.host, self.goal)
        api = OpenAIPlanner(None)
        requests = []

        def reply(body):
            requests.append(len(body["input"]))
            i = len(requests)
            if i == 1:
                name, args = "preview_route", {"source": check.BLOCKED, "parent": None}
            else:
                result = json.loads(body["input"][-1]["output"])
                if i == 2:
                    self.assertFalse(result["ok"])
                    self.assertIn("持物与箱壁", result["reason"])
                    name, args = "preview_route", {"source": check.NEW, "parent": None}
                elif i == 3:
                    self.assertFalse(self.host.sent)
                    name, args = "simulate_route", {"plan_id": result["plan_id"]}
                else:
                    self.assertEqual(result["step"], 140)
                    return dict(status="completed", output=[dict(type="message", content=[
                        dict(type="output_text", text='{"done":true}')])])
            return dict(status="completed", output=[dict(type="function_call", call_id=str(i),
                                                        name=name, arguments=json.dumps(args))])

        with patch.object(api, "_post", side_effect=reply):
            outcome, stats = api.plan_stage({}, [], tools, lambda: None, model="scripted",
                                            instructions="test", schema={})
        self.assertTrue(outcome["done"])
        self.assertEqual(stats["requests"], 4)
        self.assertEqual(len(self.host.sent), 43)
