"""X5 experience tests, deterministic and independent of the simulator, network and private logs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from robodojo_experience import Book, episode, fact, fingerprint, recall, candidate_reviews, markdown

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "robodojo-x5"
with patch.object(sys, "path", [str(BENCH), *sys.path]):
    from action_memory import Session, freeze, restore
    from action_skills import Routes, version
    from action_tools import ActionTools
    from experience_seed import history
    from experience_update import cited_previews, reflect, reposition, skill_outcomes, from_audit
    from robodojo_learning import RoboDojoLearning


def demo_row(seed=4, *, status="executed", item="hammer", key="anchor", tags=()):
    purpose = "box" if item == "box" else "pick"
    src = "demonstration" if status == "demo" else "planner"
    return episode(
        str(seed),
        seed,
        0,
        src,
        dict(identity=fingerprint([seed, key, status])),
        [
            fact(
                status,
                item,
                purpose,
                key,
                "夹持回读建议",
                tags=tags,
                evidence=dict(secret="old pose", command=[100, 80]),
            )
        ],
    )


def data(*rows):
    return dict(format=1, records=list(rows), skipped=[])


ROUTE = """def rise(start, goal):
    step = (start[0],start[1],(start[2]+goal[2])/2,goal[3]/2)
    return [step,goal]
"""


class Persistence(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.book = Book(self.root)

    def test_restart_no_double_count_or_overwrite(self):
        first = demo_row()
        self.assertTrue(self.book.append(first))
        self.assertFalse(Book(self.root).append(first))
        self.assertEqual(self.book.render(), data(first))
        self.assertIn("夹持回读建议", (self.root / "经验库.md").read_text("utf8"))
        first["facts"][0]["text"] = "新说法"
        with self.assertRaises(ValueError):
            self.book.append(first)
        self.assertNotIn("新说法", markdown(self.book.snapshot()))

    def test_malformed_and_mutated_records_are_excluded(self):
        self.book.append(demo_row())
        self.book.append(demo_row(5))
        d = self.root / "episodes"
        p = next(d.glob("*.json"))
        p.write_bytes(p.read_bytes().replace("夹持回读建议".encode(), "改写".encode()))
        (d / "damaged.json").write_bytes(b"{")
        snap = self.book.snapshot()
        self.assertEqual(len(snap["skipped"]), 2)
        self.assertEqual(len(snap["records"]), 1)
        self.assertNotIn("改写", str(recall(snap)))

    def test_invalid_metadata_cannot_break_render_or_skill_import(self):
        candidate = dict(
            item="hammer", kind="preview", format="tcp_mm_yaw_deg", source=ROUTE, version=version(ROUTE)
        )
        for delta in (
            dict(label=[]),
            dict(seed=None),
            dict(layout=False),
            dict(review="observation"),
            dict(skills=[candidate]),
            dict(skills=[candidate | dict(parent="short")]),
        ):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                self.book.append(demo_row() | delta)
        for delta in (dict(cited_previews=[{}]), dict(unconfirmed=["unknown"]), dict(official_score="success")):
            row = demo_row()
            row["evidence"].update(delta)
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                self.book.append(row)

    def test_markdown_separates_citations_unconfirmed_evidence_and_review(self):
        row = demo_row()
        row["evidence"].update(
            cited_previews=[
                dict(call=6, ids=["abcdef123456-3"], status="executed"),
                dict(call=7, ids=["abcdef123456-4"], status="rejected"),
            ],
            steps=271,
            official_score=0,
            unconfirmed=["hammer"],
        )
        row["review"] = dict(source="curated", hypothesis="可能被挡住")
        view = markdown(data(row))
        for token in ("第 6 次", "abcdef123456-3", "2 次预演", "整局得分 0", "确认锤子", "整理时提出的假设"):
            self.assertIn(token, view)
        self.assertNotIn("第 7 次", view)
        self.assertNotIn("慢层反思", view)

    def test_regenerated_snapshot_excludes_held_out_seed(self):
        self.book.append(demo_row())
        self.book.append(demo_row(5))
        self.assertEqual(self.book.snapshot(omit_seeds=(5,)), data(demo_row()))

    def test_old_snapshot_is_frozen_even_after_update(self):
        self.book.append(demo_row())
        path = self.root / "frozen.json"
        raw = freeze(self.book.snapshot(), "on")
        path.write_text(json.dumps(raw), "utf8")
        self.book.append(demo_row(5))
        self.assertEqual(restore(path), raw)
        raw["snapshot"]["records"][0]["label"] = "tampered"
        path.write_text(json.dumps(raw), "utf8")
        with self.assertRaises(ValueError):
            restore(path)

    def test_off_and_duplicate_snapshot_are_rejected_when_polluted(self):
        with self.assertRaises(ValueError):
            freeze(data(demo_row()), "off")
        with self.assertRaises(ValueError):
            freeze(data(demo_row(), demo_row()), "on")

    def test_offline_case_cannot_become_executed(self):
        row = demo_row()
        row["origin"] = "offline"
        with self.assertRaises(ValueError):
            self.book.append(row)

    def test_lookup_does_not_send_absolute_source_data(self):
        r = demo_row()
        r["review"] = dict(hypothesis="not proven", source="planner", evidence_refs=[1])
        r["evidence"]["raw"] = dict(plan_id="copied", poses=[[1, 2, 3]])
        got = recall(data(r), item="hammer", purpose="pick")
        self.assertTrue(got)
        for token in ["old pose", "plan_id", "copied", "poses", "not proven", "command", "seed", "layout"]:
            self.assertNotIn(token, str(got))

    def test_use_case_and_subject_filter(self):
        snap = data(demo_row(), demo_row(3, item="box", tags=["free"]), demo_row(2, item="shoe", key="shoe"))
        self.assertEqual([x["item"] for x in recall(snap, item="shoe", purpose="pick")], ["shoe"])
        self.assertEqual(recall(snap, purpose="move"), [])
        self.assertEqual(recall(snap, item="hammer", purpose="box"), [])
        objects = data(demo_row(), demo_row(2, item="shoe", key="shoe"))
        self.assertEqual(recall(objects, blockers=["shoe"])[0]["item"], "shoe")
        self.assertEqual(recall(objects, blockers=["hammer"])[0]["item"], "hammer")

    def test_counterevidence_and_distinct_support(self):
        first = demo_row()
        first["facts"] *= 3
        snap = data(first, demo_row(5), demo_row(6, status="halted"), demo_row(7, status="rejected"))
        rows = recall(snap, item="hammer")
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["evidence_by_episode"], dict(executed=2, halted=1, rejected=1))

    def test_review_requires_evidence_and_is_never_a_fact(self):
        r = demo_row()
        answer = dict(
            hypothesis="改用加粗处可能稳定", next_test="换抓点", verification="核对开度", evidence_refs=[1]
        )
        for bad in ([], [0], [2], [False], ["1"]):
            self.assertIsNone(reflect(dict(review=answer | dict(evidence_refs=bad)), [{}]))
        r["review"] = reflect(dict(review=answer), [{}])
        snap = data(r)
        facts = recall(snap)
        self.assertNotIn("可能稳定", str(facts))
        self.assertEqual(candidate_reviews(snap, facts)[0]["status"], "unverified")
        self.assertEqual(candidate_reviews(snap, []), [])
        r["review"]["hypothesis"] = "绝对坐标(100,200)"
        self.assertEqual(candidate_reviews(snap, facts), [])

    def test_retrieval_for_regular_console_preserves_local_notes(self):
        learning = RoboDojoLearning.__new__(RoboDojoLearning)
        learning.directory = self.root
        shared = Book(self.root / "x5-memory")
        shared.append(demo_row(3, item="shoe", status="demo"))
        shared.append(demo_row(4, item="shoe"))
        self.assertEqual(learning.notes("shoe", 0, 0), [])
        self.assertEqual(len(learning.shared_notes(item="shoe", purpose="pick")), 2)
        self.assertEqual(len(learning.shared_notes()), 1)
        self.assertEqual(list(learning.cases()), [])


class RecipeChecks(unittest.TestCase):
    def setUp(self):
        self.rev = version(ROUTE)
        self.row = demo_row()
        self.row["skills"] = [
            dict(
                item="hammer", kind="preview", format="tcp_mm_yaw_deg", source=ROUTE, version=self.rev, parent=None
            )
        ]
        self.ws = NS(
            routes=Routes(),
            held=None,
            c=NS(step=0),
            halted=False,
            preview=Mock(return_value=dict(steps=1)),
            discard=Mock(),
            observe=Mock(),
        )
        with patch("action_memory.occupancy", return_value=[]):
            self.memory = Session(self.ws, freeze(data(self.row), "on"))
        self.tools = ActionTools(self.ws, memory=self.memory)
        self.name = "memory_" + self.rev[:12]
        self.actions = [dict(op="move", arm="left", skill=self.name, goal=[-100, -220, 998, -23])]

    def test_old_source_immutable_and_rebound_to_current_start(self):
        read = self.tools.invoke("read_skill", dict(name=self.name))
        self.assertEqual(read["source"], ROUTE)
        args = dict(skill=self.name, goal=self.actions[0]["goal"])
        points = self.ws.routes.expand(args, [-200, -300, 900, 0])["points"]
        self.assertEqual(points[0], (-200, -300, 949, -11.5))
        changed = ROUTE.replace("goal[3]/2", "goal[3]/4")
        self.assertTrue(self.tools.invoke("save_skill", dict(source=changed, parent=self.rev))["ok"])
        self.assertEqual(self.tools.invoke("read_skill", dict(name=self.name)), read)
        self.assertNotIn("execute_preview", self.tools.tools)

    def test_wrong_payload_and_arm_rejected(self):
        for h in (None, NS(arm=NS(name="right"), item="hammer"), NS(arm=NS(name="left"), item="shoe")):
            self.ws.held = h
            self.assertFalse(self.tools.invoke("preview_actions", dict(actions=self.actions))["ok"])
        self.ws.preview.assert_not_called()
        self.ws.held = NS(arm=NS(name="left"), item="hammer")
        self.assertTrue(self.tools.invoke("preview_actions", dict(actions=self.actions))["ok"])
        self.ws.preview.assert_called_once_with(self.actions)

    def test_reference_must_have_been_seen(self):
        self.ws.held = NS(arm=NS(name="left"), item="hammer")
        actions = dict(actions=self.actions, experience_ids=[recall(data(self.row))[0]["id"]])
        self.assertFalse(self.tools.invoke("preview_actions", actions)["ok"])
        self.assertTrue(self.tools.invoke("recall", dict(item="hammer", purpose="pick"))["ok"])
        self.assertTrue(self.tools.invoke("preview_actions", actions)["ok"])
        self.ws.preview.assert_called_once_with(self.actions)

    def test_ast_fixed_world_point_and_wrong_digest(self):
        for source in (
            "def r(start,goal):\n    return [(12,23,930,0),goal]",
            "def r(start, goal):\n    import os\n    return [goal]",
            "def r(start, goal):\n    return [start]",
        ):
            with self.assertRaises(ValueError):
                self.ws.routes.remember(source, version(source), None)
        with self.assertRaises(ValueError):
            self.ws.routes.remember(ROUTE, "0" * 64, None)

    def test_pair_tracks_payload_on_each_arm_and_preserves_both_outcomes(self):
        save = dict(tool="save_skill", ok=True, arguments=dict(source=ROUTE))
        base = dict(tool="preview_actions", ok=True, load="hammer", load_arm="left")
        part = dict(version=self.rev, name="draft_" + self.rev[:12])
        pair = dict(base, plan_id="p", parts=[dict(part, arm="right"), dict(part, arm="left")])
        free = dict(base, plan_id="f", parts=[dict(part, arm="right")])
        sent = dict(tool="execute_preview", ok=True, arguments=dict(plan_id="f"))
        results = skill_outcomes([save, pair, free, sent])
        self.assertEqual({s["item"]: s["kind"] for s in results}, {"hammer": "preview", "empty": "executed"})
        with self.assertRaises(ValueError):
            skill_outcomes([save, dict(pair, load_arm=None)])
        self.row["skills"] = results
        with patch("action_memory.occupancy", return_value=[]):
            mem = Session(self.ws, freeze(data(self.row), "on"))
        self.assertEqual(mem.lookup("hammer")["skills"][0]["evidence"], ["preview"])
        self.assertEqual(len(mem.lookup()["skills"]), 2)
        self.assertEqual(mem.lookup("shoe")["skills"], [])

    def test_empty_arm_route_does_not_authorize_a_loaded_arm(self):
        self.row["skills"][0]["item"] = "empty"
        with patch("action_memory.occupancy", return_value=[]):
            mem = Session(self.ws, freeze(data(self.row), "on"))
        self.ws.held = NS(arm=NS(name="left"), item="hammer")
        with self.assertRaises(ValueError):
            mem.preview(self.actions)
        self.ws.preview.assert_not_called()
        right = [self.actions[0] | {"arm": "right"}]
        mem.preview(right)
        self.ws.preview.assert_called_once_with(right)

    def test_no_promotion_without_attributed_preview_and_execution(self):
        save = dict(tool="save_skill", ok=True, arguments=dict(source=ROUTE))
        pre = dict(
            tool="preview_actions",
            ok=True,
            plan_id="ok",
            load="hammer",
            load_arm="left",
            parts=[dict(version=self.rev, name="draft_" + self.rev[:12], arm="left")],
        )
        self.assertEqual(skill_outcomes([save, pre | dict(ok=False)]), [])
        self.assertEqual(skill_outcomes([save, pre])[0]["kind"], "preview")
        wrong = dict(tool="execute_preview", ok=True, arguments=dict(plan_id="unused"))
        self.assertEqual(skill_outcomes([save, pre, wrong])[0]["kind"], "preview")
        sent = wrong | dict(arguments=dict(plan_id="ok"))
        self.assertEqual(skill_outcomes([save, pre, sent])[0]["kind"], "executed")
        pre["parts"][0]["name"] = self.name
        self.assertEqual(skill_outcomes([pre, sent], [self.row])[0]["kind"], "executed")


class Provenance(unittest.TestCase):
    def test_imported_seed_is_only_one_demo_even_with_repeat(self):
        records = list(history())
        demos = [r for r in records if r["origin"] == "demonstration"]
        self.assertEqual(len(demos), 1)
        self.assertEqual(len(demos[0]["evidence"]["episodes"]), 2)
        self.assertEqual({r["seed"] for r in records}, {2})
        self.assertEqual(len(set(r["evidence"]["identity"] for r in records)), len(records))
        fractions = [row["evidence"]["fraction"] for row in demos[0]["facts"][1:]]
        self.assertTrue(len(fractions) == 5 and all(0 < x < 1 for x in fractions))
        self.assertFalse(any(r["kind"] == "diagnostic" for r in recall(data(*records), limit=24)))
        self.assertEqual(sum(len(x["skills"]) for x in records), 3)

    def test_rejected_preview_and_missing_refs(self):
        rows = [
            dict(tool="preview_actions", ok=False, arguments=dict(experience_ids=["x"])),
            dict(tool="recall", ok=True, returned_ids=["x"]),
            dict(tool="preview_actions", ok=False, arguments=dict(experience_ids=["x"])),
        ]
        self.assertEqual(cited_previews(rows, []), [dict(call=3, ids=["x"], status="rejected")])

    def test_no_unobserved_angle_change(self):
        old = dict(target_xy_mm=[0, -105])
        new = dict(target_xy_mm=[5, -86], yaw_deg=0)
        self.assertNotIn("角度", reposition(old, new))
        self.assertIn("落点和角度", reposition(old, new | dict(yaw_deg=4)))

    def test_planner_report_does_not_make_unexecuted_box_a_success(self):
        ref = dict(identity="a" * 64)
        run = dict(
            run="held",
            seed=1,
            layout=0,
            workspace_steps=0,
            checked_actions=0,
            hashes={"responses.jsonl": ref["identity"]},
            official=dict(score=0),
            outcome=dict(reached=False),
            planner_decision=dict(decision="done"),
            grip=None,
            tool_sequence=[
                dict(
                    tool="preview_actions",
                    ok=False,
                    reason="逆解未通过",
                    arguments=dict(actions=[dict(op="box_lift")]),
                )
            ],
        )
        record = from_audit(run, ref, [])
        self.assertEqual(record["facts"][0]["kind"], "rejected")
        self.assertFalse(record["evidence"]["subtask_reached"])
        with self.assertRaises(ValueError):
            from_audit(run | dict(checked_actions=10), ref, [])


if __name__ == "__main__":
    unittest.main()
