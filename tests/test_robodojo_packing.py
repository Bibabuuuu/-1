"""Offline checks for the X5 four-item planner. No simulator or planner requests."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/robodojo-x5"
with patch.object(sys, "path", [str(BENCH), *sys.path]):
    from action_execution import guard_command
    from action_memory import freeze
    from action_motion import ARMS
    from action_tools import ACTION
    from action_workspace import Permit
    from check_box_move import snapshot
    from check_pack_report import terminal_evidence
    from check_packing import evidence_summary, summarize, CheckedReplay
    from experience_update import skill_outcomes
    from native_opening import ASSETS, BASE
    from pack_execution import same_target
    from pack_sweep import paired_landing_gap
    from pack_geometry import Body, parts, walls, yaw, TABLE_Z
    from pack_grip import EdgeReference, CarReference, coherent_rows
    from pack_routes import Contact, Landing, delay_of, floor_for, number
    from pack_session import session, pack_specs, PackingMemory
    from robodojo_box_vision import Box
    from robodojo_experience import episode, fact, fingerprint
    from action_skills import version


def texture():
    return np.random.default_rng(634).integers(0, 255, (480, 640, 3), dtype=np.uint8)


class VisionAndGeometry(unittest.TestCase):
    def test_patch_displacement_and_loss(self):
        rgb = texture()
        for w in (0.066, 0.0206):
            ref = EdgeReference(rgb, w)
            self.assertGreaterEqual(len(ref.regions), 3)
            self.assertEqual(ref.measure(rgb)["p90_px"], 0)
            for axis in range(2):
                self.assertLessEqual(ref.measure(np.roll(rgb, 3, axis))["median_px"], 4)
                for dx in (6, 12, -10, 24):
                    with self.assertRaises(ValueError):
                        ref.measure(np.roll(rgb, dx, axis))
            with self.assertRaises(ValueError):
                ref.measure(np.zeros_like(rgb))
        with self.assertRaises(ValueError):
            EdgeReference(np.zeros_like(rgb), 0.066)

    def test_roof_and_side_support_are_both_required(self):
        # Side bands carry no internal texture. The centre keeps its texture
        # through the independent contour-only and texture-only perturbations.
        im = np.full((480, 640, 3), 17, np.uint8)
        im[:, 155:485] = 195
        im[:, 240:400] = texture()[:, 240:400]
        ref = CarReference(im, 0.066)
        out = ref.measure(im)
        self.assertEqual(set(out["contours"]), {"left", "right"})
        self.assertEqual(out["median_px"], 0)
        for axis in (0, 1):
            for delta in (-3, 3):
                self.assertLessEqual(ref.measure(np.roll(im, delta, axis))["median_px"], 4)
            for delta in (6, 12, -9):
                with self.assertRaises(ValueError):
                    ref.measure(np.roll(im, delta, axis))
        one = im.copy()
        one[:, :190] = 195
        self.assertEqual(set(ref.measure(one)["contours"]), {"right"})
        one[:, 450:] = 195
        with self.assertRaisesRegex(ValueError, "连续轮廓"):
            ref.measure(one)
        for delta in (-17, 7, 25):
            partial = im.copy()
            partial[:, :210] = np.roll(im, delta, 1)[:, :210]
            with self.assertRaisesRegex(ValueError, "侧边"):
                ref.measure(partial)
        im[:, 240:400] = 195
        with self.assertRaises(ValueError):
            ref.measure(im)

    def test_contour_consensus_cannot_privilege_stationary_outliers(self):
        y = np.arange(16) * 24
        d = np.full(16, 10.0)
        d[::4] = 0
        selected = coherent_rows(y, d)
        self.assertTrue(np.array_equal(selected, d > 0))
        self.assertFalse(coherent_rows(y[:3], d[:3]).any())

    def test_official_termination_never_manufactures_readbacks(self):
        from robodojo_console import Superseded

        replay = object.__new__(CheckedReplay)
        replay.c = NS(step=12)
        replay.terminal_step = 12
        with patch("check_packing.guard_command") as guard, patch("check_native_actions.Recorded.action") as send:
            with self.assertRaises(Superseded):
                replay.action(2, motion=7)
            guard.assert_called_once_with(replay.c, 2, motion=7)
            send.assert_not_called()
            self.assertEqual(replay.c.step, 12)
            guard.side_effect = ValueError("invalid permit")
            with self.assertRaisesRegex(ValueError, "invalid permit"):
                replay.action(2, motion=7)
            replay.c.step = 11
            replay.action(2, motion=3)
            send.assert_called_once_with(2, motion=3)

    def test_target_displacement_or_occlusion_veto(self):
        rgb = texture()
        poly = [[200, 210], [260, 210], [260, 300], [200, 300]]
        self.assertTrue(same_target(rgb, rgb, "car", poly))
        for changed in (np.roll(rgb, 3, 0), np.roll(rgb, -4, 1), np.zeros_like(rgb)):
            with self.assertRaises(ValueError):
                same_target(rgb, changed, "car", poly)

    def test_two_releases_cannot_allocate_the_same_space(self):
        p = np.array([0.0, -0.10, TABLE_Z])
        left = Landing(NS(name="hammer"), p, 0, 0.003)
        right = Landing(NS(name="car"), p.copy(), 0, 0.003)
        with self.assertRaisesRegex(ValueError, "两件物品落位"):
            paired_landing_gap(left, right)
        right.point[1] += 0.08
        self.assertGreaterEqual(paired_landing_gap(left, right), 6)

    def test_open_box_and_load_surfaces(self):
        rim = Box(np.array([0.05, -0.1]), np.deg2rad(18), np.array([0.188, 0.168]))
        shell = walls(rim)
        self.assertEqual(set(shell), {"floor", "left", "right", "near", "far", "left_lid", "right_lid"})
        base = np.r_[rim.center, TABLE_Z + 0.020]
        inside = Body(base, np.eye(3), np.array([0.02, 0.02, 0.01]))
        self.assertTrue(all(inside.gap(b) > 0.005 for b in shell.values()))
        for key, body in shell.items():
            # The bounding face and arm-sphere checks must both catch penetration.
            self.assertLess(body.gap(body), 0, key)
            self.assertLess(body.spheres(body.center[None, :], np.array([0.007])).min(), 0, key)
        bodies = parts("shoe", base, yaw(18))
        self.assertLess(min(b.gap(inside) for b in bodies), 0)
        probe = NS(name="car")
        first = NS(name="hammer")
        p = np.r_[rim.center, TABLE_Z]
        self.assertAlmostEqual(floor_for(NS(placed={}), probe, p, 18), 0.003)
        ws = NS(placed={"hammer": Landing(first, p, 18, 0.003)})
        self.assertGreater(floor_for(ws, probe, p, 18), 0.03)
        self.assertAlmostEqual(floor_for(ws, probe, p + [0, 0.18, 0], 18), 0.003)

    def test_delays_boundaries_and_no_mutation_of_opening(self):
        original = deepcopy(ACTION)
        spec, _ = pack_specs()
        self.assertIn("place", spec["properties"]["op"]["enum"])
        self.assertEqual(ACTION, original)
        for bad in (True, 1.5, 151, -1):
            with self.assertRaises(ValueError):
                delay_of({"delay": bad})
        for bad in (True, float("nan"), float("inf"), None, "2"):
            with self.assertRaises(ValueError):
                number(bad, 0, 80, "fixture")
        seg = NS(delay=4)
        ct = Contact(seg, release=2, opened=4)
        self.assertEqual(
            [ct.phase(k) for k in range(4, 10)], ["delay", "carry", "carry", "release", "release", "retract"]
        )


class OwnershipTests(unittest.TestCase):
    def test_opposite_jaw_locked_through_release_and_missing_load(self):
        left = NS(arm=NS(name="left"), grip_command=0.04)
        right = NS(arm=NS(name="right"), grip_command=0.085)
        cmd = dict(joints={}, grippers=dict(left=0.46, right=0.085))
        contact = Contact(NS(delay=0), load=left, release=1, opened=3)
        owner = NS(payloads=dict(left=left, right=right), contacts={"left": contact})
        c = NS(
            phase_name="planner",
            check=Mock(),
            permit=owner,
            dispatch=owner,
            box_locked=False,
            step=1,
            actions_sent=1,
            held_objects=dict(owner.payloads),
        )
        c.lease = Permit("x", "packing", "a", 0, owner, [cmd] * 5, "b", [])

        def check():
            guard_command(c, 0, **cmd, motion=owner)

        check()
        cmd["grippers"]["right"] = 0.4
        with self.assertRaises(ValueError):
            check()
        cmd["grippers"]["right"] = 0.085
        c.step = c.actions_sent = 0
        with self.assertRaises(ValueError):
            check()
        c.step = c.actions_sent = 3
        del c.held_objects["left"]
        check()
        del c.held_objects["right"]
        with self.assertRaises(ValueError):
            check()

    def test_two_loaded_skills_keep_their_own_scope(self):
        src = "def any_route(start, goal):\n    return [goal]"
        rev = version(src)
        seq = [
            dict(tool="save_skill", ok=True, arguments=dict(source=src)),
            dict(
                tool="preview_actions",
                ok=True,
                plan_id="p",
                loads=dict(left="hammer", right="car"),
                parts=[dict(arm=side, version=rev, name="draft_" + rev[:12]) for side in ARMS],
            ),
            dict(tool="execute_preview", ok=True, arguments=dict(plan_id="p")),
        ]
        self.assertEqual(
            {(x["item"], x["kind"]) for x in skill_outcomes(seq)}, {("hammer", "executed"), ("car", "executed")}
        )

    def test_episode_keeps_negative_outcome_visible_without_a_prescribed_route(self):
        pair = [
            fact("halted", "box", "box", "wall_grip", "箱口复核未通过。"),
            fact("executed", "hammer", "pick", "handle", "试抬夹持通过。"),
        ]
        others = [
            episode(
                "old",
                0,
                0,
                "planner",
                dict(identity=fingerprint(n)),
                [fact("executed", "all", "packing", str(n), str(n))],
            )
            for n in range(24)
        ]
        last = episode("next", 1, 0, "planner", dict(identity="e" * 64, packing_sources_before=24), pair)
        s = PackingMemory.__new__(PackingMemory)
        s.ws = NS(held=None, c=NS(held_objects={}), placed={})
        s.data = dict(format=1, records=others + [last], skipped=[])
        s.blockers = []
        s.catalog = {}
        s.seen = set()
        returned = s.lookup()["entries"]
        self.assertTrue({"e" * 12 + "-1", "e" * 12 + "-2"} <= s.seen)
        self.assertLessEqual(len(returned), 19)
        self.assertTrue(all("action" not in r for r in returned))

    def test_only_dual_lifted_evidence_counts(self):
        data = []
        for k in range(1, 6):
            for side, item, start in [("left", "hammer", 1), ("right", "car", 2)]:
                event = dict(step=k, arm=side, item=item)
                if k == start:
                    data.append(dict(kind="closed", **event))
                if k == start + 1:
                    data.append(dict(kind="lifted", **event))
                if k == 5 and side == "left":
                    data.append(dict(kind="released", **event))
                elif k >= start:
                    data.append(dict(kind="grip", p90_px=0, width_mm=15, **event))
            data.append(dict(kind="pack_sweep", step=k, gaps_mm={"arms": 17}))
        st = {a + "_ee_pose": [0, 0, 1, 1, 0, 0, 0] for a in ARMS}
        result = evidence_summary(NS(evidence=data, states=[dict(state=st)] * 6))
        self.assertEqual(result["dual_lifted_checks"], [3, 4])
        self.assertEqual(result["simultaneous_tcp_gt_0_5mm"], 0)

    def test_partial_score_cannot_label_an_individual_release_successful(self):
        seq = [
            dict(
                tool="preview_actions",
                arguments=dict(actions=[dict(arm="left", op="place")]),
                ok=True,
                plan_id="a",
                loads={"left": "hammer"},
                parts=[dict(arm="left", item="hammer", offset_mm=[0, 10], pitch_deg=0, lean_deg=0)],
            ),
            dict(tool="execute_preview", arguments=dict(plan_id="a"), ok=True, start=0, step=80),
        ]
        run = dict(
            tool_sequence=seq,
            checked_actions=80,
            official=dict(score=0.25, success=False),
            seed=1,
            layout=0,
            hashes={"actions.jsonl": "a" * 64},
            source_snapshot="b" * 64,
            run="unit",
            planner_decision=None,
            dual_lifted_checks=[],
            memory=dict(entries=[]),
            contacts=[dict(kind="released", item="hammer", arm="left", step=50, width_mm=42)],
        )
        row = summarize(run, None, [])
        self.assertFalse(row["evidence"]["subtask_reached"])
        self.assertIn("仅确认张爪", row["facts"][0]["text"])
        self.assertNotIn("全部得分", row["facts"][0]["text"])
        from check_packing import score_points

        self.assertEqual(score_points(run["official"]), 25)
        for invalid in [True, -1.0, 25.0, 100.0, float("nan")]:
            with self.assertRaises(ValueError):
                score_points(dict(score=invalid, success=True))
        run["official"] = dict(score=1.0, success=False)
        self.assertFalse(summarize(run, None, [])["evidence"]["subtask_reached"])
        run["official"]["success"] = True
        row = summarize(run, None, [])
        self.assertTrue(row["evidence"]["subtask_reached"])
        self.assertEqual(row["evidence"]["official_score"], 1)
        self.assertEqual(row["facts"][-1]["topic"], "whole_task")
        self.assertIn("本局四件全部得分", row["facts"][0]["text"])


LOGS = BASE / "console-logs"
RAW = LOGS / "four-items-20261213" / "raw"


@unittest.skipUnless(
    (RAW / "0000-cam_right_wrist.png").is_file() and ASSETS.exists(),
    "Requires the local X5 frame archive and robot model",
)
class SnapshotIntegration(unittest.TestCase):
    """Offline kinematics with ideal arm returns. No physical-grip or scoring assertions."""

    def setUp(self):
        c, _ = snapshot(LOGS, ASSETS, 2)
        c.actions_sent = c.ik_count = 0
        c.hold = c.lease = c.dispatch = c.permit = None
        c.phase_name = "planner"
        self.evidence = []
        c.evidence = lambda kind, **kw: self.evidence.append(dict(kind=kind, step=c.step, **kw))
        c.fast.observe()["rgb"].update(
            {f"cam_{arm}_wrist": cv2.imread(str(RAW / f"0000-cam_{arm}_wrist.png"))[:, :, ::-1] for arm in ARMS}
        )
        self.w, self.tools, self.data = session(c, 0, freeze(dict(format=1, records=[], skipped=[]), "off"))
        self.c = c
        self.left = dict(op="pick", arm="left", item="hammer", fraction=0.54)
        self.right = dict(op="pick", arm="right", item="car", fraction=0.42)

    def preview(self, *actions):
        return self.tools.invoke("preview_actions", dict(actions=list(actions)))

    def execute(self, res):
        return self.tools.invoke("execute_preview", dict(plan_id=res["plan_id"]))

    def fake_readback(self, rev, **kw):
        c = self.c
        guard_command(c, rev, **kw)
        p = kw["motion"]
        c.step += 1
        c.actions_sent += 1
        c.preview_version += 1
        k = c.step - c.lease.start
        obs = c.fast.observe()
        state = obs["state"]
        for arm, col in zip(ARMS, [6, 13]):
            state[arm + "_arm_joint_state"] = kw["joints"][arm]
            state[arm + "_gripper_width_m"] = [float(p.path[k, col])]
            state[arm + "_ee_pose"] = p.poses[arm][k - 1].tolist()
        return obs

    def test_expired_duplicated_and_tampered_permits(self):
        c = self.c
        a = dict(op="home", arm="left")
        res = self.preview(a)
        self.assertTrue(res["ok"])
        c.preview_version += 1
        self.assertFalse(self.execute(res)["ok"])
        res = self.preview(a)
        self.w.ticket.owner.commands[0]["grippers"]["left"] = 0
        self.assertFalse(self.execute(res)["ok"])
        res = self.preview(a)
        self.assertFalse(self.preview(a, a)["ok"])
        self.assertFalse(self.execute(res)["ok"])
        self.assertFalse(self.preview(dict(op="place", arm="left", offset_mm=[0, 0]))["ok"])
        other = dict(self.left, arm="right")
        self.assertFalse(self.preview(self.left, other)["ok"])
        self.assertEqual(c.step, c.actions_sent)
        self.assertEqual(c.step, 0)
        self.assertFalse(self.w.halted)

    def test_over_budget_and_empty_home_do_not_complete(self):
        self.c.limit = 1
        self.assertFalse(self.preview(dict(op="home", arm="right"))["ok"])
        self.assertEqual(self.c.actions_sent, 0)
        self.c.limit = 1300
        self.c.send_action = self.fake_readback
        plan = self.preview(*[dict(op="home", arm=a) for a in ARMS])
        self.assertTrue(self.execute(plan)["ok"])
        self.assertFalse(self.w.outcome()["reached"])
        self.assertFalse(self.execute(plan)["ok"])

    def test_two_wrist_state_and_one_lost_grasp(self):
        self.c.send_action = self.fake_readback
        plan = self.preview(self.left, self.right)
        self.assertTrue(plan["ok"], plan.get("reason"))
        result = self.execute(plan)
        self.assertTrue(result["ok"])
        obs = result["observation"]
        self.assertEqual(obs["held"], dict(left="hammer", right="car"))
        self.assertEqual(set(obs["holds"]), set(ARMS))
        self.assertEqual(len([e for e in self.evidence if e["kind"] == "lifted"]), 2)
        self.assertEqual(len([e for e in self.evidence if e["kind"] == "pack_sweep"]), plan["steps"])
        n = self.c.step
        self.assertFalse(self.preview(dict(op="home", arm="right"))["ok"])
        self.assertFalse(self.preview(dict(op="place", arm="right", offset_mm=[50, 0]))["ok"])
        self.c.fast.observe()["state"]["right_gripper_width_m"] = [0.01]
        with self.assertRaisesRegex(ValueError, "right car"):
            self.w.state_key()
        self.assertEqual(self.c.step, n)
        self.assertFalse(self.w.outcome()["reached"])

    def test_aborted_grasp_freezes_both_hands(self):
        plan = self.preview(self.left, self.right)
        k = min(x["lift_after"] for x in plan["detail"]["parts"])

        def bad_close(rev, **kw):
            obs = self.fake_readback(rev, **kw)
            if self.c.step == k:
                for arm in ARMS:
                    obs["state"][arm + "_gripper_width_m"] = [0.001]
            return obs

        self.c.send_action = bad_close
        with self.assertRaises(ValueError):
            self.execute(plan)
        self.assertTrue(self.w.halted)
        self.assertIsNone(self.c.lease)
        self.assertEqual(self.c.actions_sent, k)
        with self.assertRaises(ValueError):
            self.preview(self.left)
        self.assertEqual(self.c.actions_sent, k)


class AuditedPackingTests(unittest.TestCase):
    @unittest.skipUnless(
        (BASE / "console-logs/packing-20261215/live09/states.jsonl").is_file() and ASSETS.exists(),
        "Requires the original success states and local X5 model",
    )
    def test_early_end_matches_real_home_prefix_and_keeps_tail_unissued(self):
        import json
        from native_opening import box
        from offline_carry import digest
        from pack_routes import home

        folder = BASE / "console-logs/packing-20261215/live09"
        row = json.loads((BENCH / "packing-20261215.json").read_bytes())["runs"][-1]
        seg = row["segments"][-1]
        states = [json.loads(v) for v in (folder / "states.jsonl").read_bytes().splitlines()]
        actions = [json.loads(v) for v in (folder / "actions.jsonl").read_bytes().splitlines()]
        origin = box.Arm.read(states[0], "right")
        start = seg["first"] - 1
        right = box.Arm.read(states[start], "right")
        left = box.Arm.read(states[start], "left")
        route = home(right, origin, seg["selected"][0], box.load_model(ASSETS)).segment
        commands = [
            dict(
                joints=dict(left=left.joints.tolist(), right=q.tolist()),
                grippers=dict(left=left.command, right=float(g)),
            )
            for q, g in zip(route.joints, route.commands, strict=True)
        ]
        self.assertEqual(digest(commands), seg["command_hash"])
        self.assertEqual(len(states), len(actions) + 1)
        self.assertEqual((len(commands), len(actions) - start), (48, 30))
        for original, calibrated in zip(actions[start:], commands[:30], strict=True):
            self.assertEqual(original["plan_id"], seg["plan_id"])
            for side in ARMS:
                self.assertEqual(original["action"][side + "_arm_joint_state"], calibrated["joints"][side])
                self.assertEqual(original["action"][side + "_ee_joint_state"], [calibrated["grippers"][side]])
        self.assertTrue(np.allclose(route.joints[-1], origin.joints, atol=1e-12))
        self.assertLess(np.linalg.norm(route.poses[-1, :3] - origin.pose[:3]), 0.0001)
        actual = box.Arm.read(states[-1], "right")
        self.assertAlmostEqual(np.linalg.norm(actual.pose[:3] - origin.pose[:3]) * 1000, 32.641, delta=0.001)

    def test_portable_library_is_idempotent_without_the_local_archive(self):
        from tempfile import TemporaryDirectory
        from pack_experience import bootstrap_packing
        from experience_seed import pinned
        from robodojo_experience import Book

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base / "library"
            n, active = bootstrap_packing(path, base / "no-runs")
            k, again = bootstrap_packing(path, base / "no-runs")
            self.assertEqual((n, k), (22, 0))
            self.assertEqual(active, again)
            bundle = pinned("packing-experience-20261215")
            self.assertEqual(fingerprint(Book(path).snapshot()), bundle["book_sha256"])
            self.assertEqual(fingerprint(active), bundle["view_sha256"])
            self.assertEqual(sum(len(r["facts"]) for r in Book(path).snapshot()["records"]), 82)
            self.assertEqual(
                len([f for r in active["records"] for f in r["facts"] if f["topic"] == "whole_task"]), 1
            )
            self.assertFalse((base / "no-runs").exists())

    def test_recorded_success_keeps_official_and_precise_home_separate(self):
        import json

        report = json.loads((BENCH / "packing-20261215.json").read_bytes())
        self.assertEqual(report["totals"]["checked_steps"], 4479)
        (r,) = [row for row in report["runs"] if row["official"]["success"]]
        self.assertEqual(r["checked_steps"], 1201)
        self.assertEqual(r["score_out_of_100"], 100)
        self.assertEqual(r["calls"], {"preview_actions": 30, "execute_preview": 12, "recall": 1})
        self.assertEqual(len(r["rejected"]), 13)
        self.assertEqual(r["both_lifted"], [])
        self.assertEqual(r["both_tcp_over_half_mm"], 457)
        self.assertEqual(sum(bool(s["references"]) for s in r["segments"]), 7)
        steps = [i for s in r["segments"] for i in range(s["first"], s["last"] + 1)]
        self.assertEqual(steps, list(range(1, 1202)))
        src = {**r, "outcome": r["finish"], "checked_actions": r["checked_steps"]}
        result = terminal_evidence(src, r["segments"])
        self.assertEqual(result, r["terminal_check"])
        self.assertEqual(result["unissued_final_steps"], 18)
        self.assertTrue(result["official_success"])
        self.assertFalse(result["precise_home"])
        with self.assertRaises(ValueError):
            terminal_evidence(dict(src, contacts=src["contacts"][:-1]), r["segments"])
        src["outcome"]["home_error"]["right"]["open"] = False
        with self.assertRaises(ValueError):
            terminal_evidence(src, r["segments"])


class RequestTests(unittest.TestCase):
    def test_lost_reply_reissues_no_tools_and_rechecks_session(self):
        import pack_session as pack
        from nero_api_planner import OpenAIPlanner

        model = pack.MODEL
        turn = dict(type="function_call", name="execute_preview", call_id="c", arguments='{"plan_id":"p"}')
        done = dict(type="message", content=[dict(type="output_text", text='{"decision":"done"}')])

        def reply(out):
            return dict(status="completed", model=model, output=[out], reasoning=dict(effort=pack.DEFAULT_EFFORT))

        fail = RuntimeError("OpenAI API 连接超时、中断或未返回有效数据")
        checks = Mock()
        client = pack.PackingPlanner(None, Path("."), check_retry=checks)
        tools = NS(invoke=Mock(return_value={"ok": True}), tools={})
        tools.tools = {"execute_preview": (dict(name="execute_preview", description="", inputSchema={}), None)}
        bodies = []
        responses = iter([reply(turn), fail, fail, reply(done)])

        def send(body):
            bodies.append(deepcopy(body))
            r = next(responses)
            if isinstance(r, Exception):
                raise r
            return r

        with (
            patch("native_clear_trial.log"),
            patch("native_clear_trial.time.sleep") as sleep,
            patch.object(OpenAIPlanner, "_post", side_effect=send),
        ):
            answer, stats = client.plan_stage(
                {}, [], tools, lambda: None, model=model, instructions="go", schema={}, effort=pack.DEFAULT_EFFORT
            )
        self.assertEqual(answer, {"decision": "done"})
        self.assertEqual(stats["requests"], 2)
        self.assertEqual(client.retries, 2)
        self.assertEqual([s.args[0] for s in sleep.call_args_list], [1, 3])
        tools.invoke.assert_called_once_with("execute_preview", {"plan_id": "p"})
        self.assertEqual(checks.call_count, 2)
        self.assertEqual(bodies[1:], [bodies[1]] * 3)

    def test_retry_bounds_cancellation_and_non_transport_error(self):
        import pack_session as pack
        from nero_api_planner import OpenAIPlanner
        from robodojo_console import Superseded

        req = dict(model=pack.MODEL, reasoning=dict(effort=pack.DEFAULT_EFFORT), tools=[], input=[{}])
        fail = RuntimeError("OpenAI API 连接超时、中断或未返回有效数据")
        with (
            patch("native_clear_trial.log"),
            patch("native_clear_trial.time.sleep"),
            patch.object(OpenAIPlanner, "_post", side_effect=fail) as send,
        ):
            client = pack.PackingPlanner(None, Path("."))
            with self.assertRaises(RuntimeError):
                client._post(req)
            self.assertEqual(send.call_count, 4)
            with self.assertRaises(RuntimeError):
                client._post(req)
            self.assertEqual(send.call_count, 6)
            client = pack.PackingPlanner(None, Path("."), check_retry=Mock(side_effect=Superseded()))
            with self.assertRaises(Superseded):
                client._post(req)
            self.assertEqual(send.call_count, 7)
            send.side_effect = RuntimeError("HTTP 401")
            with self.assertRaisesRegex(RuntimeError, "401"):
                client._post(req)
            self.assertEqual(send.call_count, 8)


class TransferTests(unittest.TestCase):
    def test_only_a_matched_release_in_the_executed_plan_is_learned(self):
        from pack_experience import release_details

        item = "car"
        note = dict(topic="release", item=item, text="小车。", evidence=dict(step=202, width_mm=78.2))
        part = dict(
            item=item, arm="right", op="place", open_mm=78.0, estimated_support_mm=36.0, delay=2, open_after=50
        )
        proposal = dict(
            tool="preview_actions",
            ok=True,
            plan_id="kept",
            parts=[part],
            arguments=dict(actions=[dict(op="place", arm="right", clearance_mm=23)]),
        )
        rejected = deepcopy(proposal)
        rejected["plan_id"] = "unused"
        rejected["arguments"]["actions"][0]["clearance_mm"] = 46
        seq = [
            rejected,
            proposal,
            dict(tool="execute_preview", ok=False, start=150, step=205, arguments=dict(plan_id="kept")),
        ]
        event = dict(kind="released", item=item, arm="right", step=202, width_mm=78.2)
        run = dict(tool_sequence=seq, contacts=[event])
        rec = dict(facts=[deepcopy(note)])
        release_details(rec, run)
        data = rec["facts"][0]["evidence"]["placement_view"]
        self.assertEqual(data, dict(open_mm=78.0, estimated_support_mm=36.0, clearance_mm=23))
        before = deepcopy(rec)
        release_details(rec, run)
        self.assertEqual(before, rec)
        for override in (
            dict(step=203),
            dict(arm="left"),
            dict(item="hammer"),
            dict(width_mm=71.0),
            dict(kind="closed"),
        ):
            rec = dict(facts=[deepcopy(note)])
            release_details(rec, dict(run, contacts=[event | override]))
            self.assertEqual(rec["facts"], [note])

    def test_multiple_scales_require_three_matching_full_segments(self):
        import robodojo_box_vision as rim

        image = np.zeros((480, 640, 3), dtype=np.uint8)
        expected = Box(np.array([0.0, -0.1]), 0, np.array([0.186, 0.168]))
        lines = {0.8: 80.0, 1.0: 85.0, 1.25: 90.0, 1.5: 90.2, 2.0: 90.1}

        def detect(gray, corners, scale, proximity):
            return {0: np.array([[220.0, lines[scale]], [260.0, lines[scale]]])}

        with patch.object(rim, "supported_lines", side_effect=detect):

            def y(extra):
                return rim.match_edges(image, expected, 0, verify_motion=True, enlarged_vote=extra)[0][0, 1]

            self.assertEqual(y(False), 80.0)
            self.assertEqual(y(True), 90.0)
            lines[2.0] = 86.0
            self.assertEqual(y(True), 80.0)

    def test_vote_cannot_bypass_either_deviation_limit(self):
        import robodojo_box as motion

        expected = Box(np.array([0.0, -0.1]), 0, np.array([0.186, 0.168]))
        wrong = Box(expected.center + [0.0062, 0], expected.yaw, expected.size)
        p = NS(source=expected, target=expected, tolerance=0.006, enlarged_vote=True)
        for pairs in ([(wrong, {})], [(expected, {}), (wrong, {})]):
            with (
                patch.object(motion, "measure_rim", side_effect=pairs),
                self.assertRaisesRegex(ValueError, "超出"),
            ):
                motion.verify_image(p, None, "close")

    def test_interrupted_pair_distinguishes_arms_and_does_not_diagnose_slip(self):
        with patch.object(sys, "path", [str(BENCH), *sys.path]):
            from pack_experience import interrupted_contacts
        seq = [
            dict(
                tool="preview_actions",
                plan_id="p",
                arguments=dict(
                    actions=[dict(op="pick", arm="right", fraction=0.42), dict(op="place", arm="left")]
                ),
                parts=[dict(arm="right", item="car", op="pick", tilt_deg=12), dict(op="place", arm="left")],
            ),
            dict(
                tool="execute_preview",
                arguments=dict(plan_id="p"),
                ok=False,
                reason="腕部纹理核验失败",
                start=1,
                step=41,
            ),
        ]
        run = dict(
            tool_sequence=seq,
            stop=dict(step=41),
            contacts=[
                dict(kind="closed", item="car", arm="right", step=20),
                dict(kind="released", item="hammer", arm="left", step=24),
            ],
            grip=dict(car=dict(last=40), hammer=dict(last=22)),
        )
        (note,) = interrupted_contacts(run)
        self.assertEqual((note["kind"], note["item"]), ("halted", "car"))
        self.assertIn("不能据此断定", note["text"])
        self.assertIn("腕图", note["text"])
        run["contacts"].append(dict(kind="lifted", item="car", arm="right", step=40))
        self.assertEqual(interrupted_contacts(run), [])

    def test_derive_numeric_grasp_without_overwriting_the_demonstration(self):
        with patch.object(sys, "path", [str(BENCH), *sys.path]):
            from experience_seed import demo
            from pack_experience import packing_view
        data = dict(format=1, records=[demo()], skipped=[])
        frozen = fingerprint(data)
        view = packing_view(data, Path("."))
        self.assertEqual(frozen, fingerprint(data))
        self.assertEqual(view, packing_view(view, Path(".")))
        self.assertEqual(data["records"][0]["evidence"]["identity"], view["records"][0]["evidence"]["identity"])
        got = {
            e["item"]: e["evidence"]["packing_view"]
            for e in view["records"][0]["facts"]
            if "packing_view" in e["evidence"]
        }
        self.assertSetEqual(set(got), {"hammer", "shoe", "car", "electric_toothbrush"})
        self.assertAlmostEqual(got["car"]["tilt_deg"], 25, delta=0.2)
        self.assertAlmostEqual(got["electric_toothbrush"]["fraction"], 0.61, delta=0.02)
        self.assertFalse(packing_view(dict(format=1, records=[], skipped=[]), Path("."))["records"])


class OpeningPolarityTests(unittest.TestCase):
    def test_interrupted_wall_requires_two_pieces_and_outer_support(self):
        import robodojo_box_vision as rim

        corners = np.float64([[210, 238], [318, 238], [310, 175], [219, 175]])
        line = np.float64([[211, 239.5], [317, 239.5]])

        def scene(a, b):
            g = np.full((480, 640), 111, np.uint8)
            for x, y in [(211, a), (296, b)]:
                if y is not None:
                    g[y : y + 2, x : x + 21] = 21
                    g[y + 2 :, x : x + 21] = 84
            return g

        visible = scene(238, 238)
        with patch.object(rim, "supported_lines", return_value={0: line}):
            actual = rim.split_near_line(visible, corners, 1)
            self.assertIsNotNone(actual)
            self.assertTrue(np.allclose(actual[:, 1], 237.5, atol=0.26))
            for img in (scene(None, 238), scene(238, None), scene(None, None), scene(233, 243), scene(244, 244)):
                self.assertIsNone(rim.split_near_line(img, corners, 1))
        with patch.object(rim, "supported_lines", return_value={}):
            self.assertIsNone(rim.split_near_line(visible, corners, 1))
        with patch.object(rim, "supported_lines", return_value={0: line + [0, 4]}):
            self.assertIsNone(rim.split_near_line(visible, corners, 1))

    def test_interior_side_not_outer_seam_and_no_vote_under_occlusion(self):
        from robodojo_box_vision import inner_near_line

        c = np.array([[180, 300], [360, 300], [360, 155], [180, 155]], float)
        gray = np.full((480, 640), 145, np.uint8)
        gray[300:302] = 38
        gray[302:] = 110
        first = inner_near_line(gray, c)
        self.assertIsNotNone(first)
        self.assertTrue(np.allclose(first[:, 1], 299.5, atol=0.12))
        self.assertTrue(np.allclose(inner_near_line(gray, c + [0, 2])[:, 1], 299.5, atol=0.12))
        gray[:, 90:262] = 13
        self.assertIsNone(inner_near_line(gray, c))
        self.assertIsNone(inner_near_line(np.full_like(gray, 110), c))

    def test_one_sided_lighting_change_cannot_place_a_wall(self):
        from robodojo_box_vision import inner_near_line

        c = np.array([[180, 300], [360, 300], [360, 155], [180, 155]], float)
        gray = np.full((480, 640), 145, np.uint8)
        gray[299:] = 35
        self.assertIsNone(inner_near_line(gray, c))
