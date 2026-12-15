"""Optional memory for the X5 action tools. All contacts and motions still use the current workspace."""

from copy import deepcopy
from hashlib import sha256

import cv2
import numpy as np

from native_opening import BASE, require, region_errors, box
from robodojo_experience import (
    ITEMS,
    PURPOSES,
    LIMITS,
    recall,
    verified,
    fingerprint,
    read_json,
    candidate_reviews,
)
from action_execution import Executor
from experience_seed import pinned
from withdraw_proposal import SHAPE
from robodojo_box_vision import target_region
from robodojo_box_geometry import BoxSweep, obstacles, carried
from robodojo_shoe_vision import TABLE_Z, project

GUIDE = """历史经验仅是候选，按观测选择或忽略。技能可按名称直接用、read_skill 后改副本，或不用技能。memory_ 开头的是曾预演过的历史路线，先看适用物品。不要照搬绝对坐标。若某条经验影响选择或修正，预演时可给 experience_ids 标明已见的记录。无须为证明学习而调用。最后给出简短复盘，区分观测和假设，evidence_refs 为本轮实际工具调用的序号，从1开始。缺少证据时 review 为 null。"""
REVIEW = dict(
    type=["object", "null"],
    properties=dict(
        hypothesis=dict(type="string"),
        next_test=dict(type="string"),
        verification=dict(type="string"),
        evidence_refs=dict(type="array", items=dict(type="integer")),
    ),
    required=["hypothesis", "next_test", "verification", "evidence_refs"],
    additionalProperties=False,
)


def with_review(schema):
    result = deepcopy(schema)
    result["properties"]["review"] = REVIEW
    result["required"].append("review")
    return result


def freeze(snapshot, mode):
    require(mode in ("off", "on"), "invalid memory mode")
    verified(snapshot)
    require(mode != "off" or not snapshot["records"], "history leaked into control")
    return dict(snapshot=snapshot, mode=mode, sha256=fingerprint([snapshot, mode]))


def restore(path):
    saved = read_json(path)
    require(freeze(saved["snapshot"], saved["mode"]) == saved, "frozen memory changed")
    return saved


def opening(c, rev, *, executor=Executor):
    """Load only labels of this seed. Never copy a goal, arm, policy decision or grasp from the labels."""
    require(
        c.seed in (0, 1, 2) and c.step == 0 and c.layout == 0 and not c.held_objects, "unexpected starting scene"
    )
    case = pinned("layout_cases")["cases"][c.seed]
    require(case["seed"] == c.seed and case["layout"] == c.layout, "wrong scene annotation")
    frame = (BASE / "console-logs" / case["frame"]).read_bytes()
    require(sha256(frame).hexdigest() == case["sha256"], "annotation frame changed")
    reference = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    now = c.fast.observe()["rgb"]["cam_head"].copy()
    labels = {
        k: case["brush" if k == "electric_toothbrush" else k]
        for k in ("hammer", "shoe", "car", "electric_toothbrush")
    }
    errors = region_errors(reference, now, {**labels, "box": case["rim"]})
    require(max(errors.values()) < 4.0, f"opening image disagrees with labels: {errors}")
    options = {"inner_face": True} if getattr(c, "inner_face", False) else {}
    rim, _ = box.calibrate_source(now, box.Box.from_pixels(case["rim"], SHAPE), **options)
    return executor(c, rev, labels, rim, initial=now)


def occupancy(ws):
    """Query cue only. Use the same physical padding as box planning, but just at the region centre."""
    xy = np.asarray(target_region(SHAPE)["center_xy_mm"]) / 1000
    pixel = project(np.array([[*xy, TABLE_Z]]), SHAPE)[0].tolist()
    dest = ws.rim.at(pixel, 0, SHAPE)
    zero = np.zeros(1)
    sweep = BoxSweep(dest, dest, zero, zero)
    held = ws.held
    payload = None if held is None else carried(held, box.Arm.read(ws.c.fast.observe(), held.arm.name).pose)
    bodies = obstacles(ws.items, SHAPE, payload, pad_px=box.OUTLINE_PAD_PX)
    if payload is not None:
        bodies = bodies[:-1]
    return sorted(b.name for b in bodies if min(sweep.gaps(b, False)[0], sweep.gaps(b, True)[0]) < 0.006)


class Session:
    def __init__(self, ws, frozen):
        self.ws = ws
        self.mode = frozen["mode"]
        self.data = frozen["snapshot"]
        self.key = frozen["sha256"]
        self.seen = set()
        self.catalog = {}
        self.blockers = occupancy(ws)
        self.skipped = []
        for record in verified(self.data):
            for s in record["skills"]:
                if s["kind"] == "rejected" or s["format"] != "tcp_mm_yaw_deg":
                    continue
                try:
                    name = ws.routes.remember(s["source"], s["version"], s["parent"])
                except (TypeError, OverflowError, ValueError):
                    self.skipped.append(s["version"])
                    continue
                # A trial with an empty hand does not verify the same path with a load.
                meta = self.catalog.setdefault(name, {}).setdefault(
                    s["item"], dict(name=name, items=[s["item"]], evidence=[], version=s["version"])
                )
                if s["kind"] not in meta["evidence"]:
                    meta["evidence"].append(s["kind"])

    @staticmethod
    def schema():
        return dict(
            item=dict(type="string", enum=sorted(ITEMS)), purpose=dict(type="string", enum=sorted(PURPOSES))
        )

    def lookup(self, item="all", purpose="packing"):
        h = self.ws.held
        held = h.item if h is not None else None
        hands = getattr(getattr(self.ws, "c", None), "held_objects", {})
        occupied = {v.item for v in hands.values()}
        if item in occupied:
            held = item
        entries = recall(
            self.data,
            item=item,
            purpose=purpose,
            held=held,
            blockers=[
                name
                for name in self.blockers
                if name != held and name not in occupied and name not in getattr(self.ws, "placed", {})
            ],
            limit=14 if item == "all" and purpose == "packing" else 6,
        )
        self.seen.update(row["id"] for row in entries)
        skills = [
            meta
            for scopes in self.catalog.values()
            for subject, meta in scopes.items()
            if item == "all" or item == subject
        ]
        suggestions = candidate_reviews(self.data, entries)
        result = dict(entries=entries, skills=skills[:8])
        if suggestions:
            result["unverified_reviews"] = suggestions
        return result

    def context(self):
        return dict(
            observation=self.ws.observe(),
            shared_region=target_region(SHAPE),
            opening_outlines_px=self.ws.items,
            memory=dict(status=self.mode, limits=LIMITS, **self.lookup()),
        )

    def preview(self, actions, experience_ids=None):
        refs = [] if experience_ids is None else experience_ids
        require(
            type(refs) is list and len(refs) <= 8 and all(type(x) is str and x in self.seen for x in refs),
            "经验编号未出现在本局检索中",
        )
        require(len(set(refs)) == len(refs), "经验编号重复")
        h = self.ws.held
        for action in actions:
            if type(action) is not dict or action.get("skill") not in self.catalog:
                continue
            scopes = self.catalog[action["skill"]]
            holders = getattr(self.ws.c, "held_objects", None)
            load = holders.get(action.get("arm")) if holders is not None else h
            payload = load.item if load and action.get("arm") == load.arm.name else "empty"
            require(payload in scopes, "历史技能与当前持物或手臂不符")
        return self.ws.preview(actions)


def memory_inputs(ws, tools, session, *, instructions, schema, model, effort):
    return dict(
        model=model,
        effort=effort,
        instructions=instructions + "\n" + GUIDE,
        schema=with_review(schema),
        context=session.context(),
        tools=tools.specs(),
        frames=[sha256(f).hexdigest() for f in ws.c.frames],
    )
