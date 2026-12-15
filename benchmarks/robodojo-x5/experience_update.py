"""Reduce checked X5 actions to bounded, portable observations. Never consume planner claims as proof."""

import re

from action_skills import version
from native_opening import box, require
from robodojo_experience import ITEMS, episode, fact
from withdraw_proposal import SHAPE


def category(reason):
    for word, code, text in [
        ("displacement or occlusion", "visibility", "物品位移或遮挡无法排除，需恢复视野再测"),
        ("占用", "occupied", "落箱区占用或余量不足，可重新选落点或处理占位"),
        ("逆解", "ik", "逆解未通过，考虑改变手臂、夹点或姿态"),
        ("关节", "joint", "关节变化超限，需换路径再检查"),
        ("间隙", "clearance", "估计间隙不足，需改点或换路径"),
        ("视野", "visibility", "箱口视野不足，需换视角或姿态"),
        ("箱沿", "rim", "箱沿复测不充分"),
        ("夹持", "grip", "夹持条件未确认"),
    ]:
        if word in (reason or ""):
            return code, text
    return "other", "未通过预演"


def wall_fact(action, rim, kind, *, held, reason=None):
    src = box.Box.from_pixels(rim, SHAPE)
    offset = src.grip_offset(action["wall_grasp_px"], SHAPE)
    frac = round(float(0.5 + offset / src.size[0]), 3)
    arm = action["arm"]
    side = {"left": "左", "right": "右"}[arm]
    status = "另一手持物" if held else "两手起初空闲"
    label = {"executed": "搬箱并撤腕后复测通过", "preview": "仅几何预演通过", "halted": "执行中止"}
    observed = label.get(kind, category(reason)[1] + "，该预演未执行")
    return fact(
        kind,
        "box",
        "box",
        "wall_grip",
        f"{status}，{side}手在近侧长壁从图左到右约 {frac:.1%} 处夹壁，{observed}。夹点与目标和姿态有关。",
        tags=["held" if held else "free"],
        evidence=dict(fraction=frac, side=arm),
    )


def rejection(action, reason, index, held=None):
    code, text = category(reason)
    op = action.get("op")
    item = action.get("item", held if op == "move" and held else "box")
    if code == "other" or item not in ITEMS or op not in ("box_lift", "pick", "move", "withdraw", "carry_box"):
        return None
    purpose = "box" if op in ("box_lift", "carry_box") else op
    subject = {"box": "搬箱", "pick": "抓取", "move": "移动", "withdraw": "撤腕"}[purpose]
    tags = ["held" if held else "free"]
    if code == "occupied":
        tags.append("occupied")
    return fact(
        "rejected",
        item,
        purpose,
        code,
        f"{subject}预演被拒。{text}，未下发动作。",
        tags=tags,
        evidence=dict(call=index),
    )


def reflect(reply, steps):
    """Cite existing observations only. The planner's prose goes to local review, not the verified channel."""
    data = reply.get("review")
    if not isinstance(data, dict) or not data:
        return None
    refs = data.get("evidence_refs")
    if not isinstance(refs, list) or not refs or not all(type(n) is int and 1 <= n <= len(steps) for n in refs):
        return None
    result = dict(evidence_refs=sorted(set(refs)), source="planner")
    for k in ("hypothesis", "next_test", "verification"):
        text = data.get(k)
        if not isinstance(text, str) or not text.strip() or len(text) > 500:
            return None
        result[k] = text.strip()
    return result


def skill_outcomes(sequence, previous=()):
    """Only recipes tied to a checked preview are retained. Unused and rejected saves grant nothing."""
    drafts = {
        s["version"]: dict(source=s["source"], version=s["version"], parent=s["parent"], format=s["format"])
        for r in previous
        for s in r["skills"]
        if s["format"] == "tcp_mm_yaw_deg" and s["kind"] != "rejected"
    }
    selected = {x["arguments"]["plan_id"] for x in sequence if x["tool"] == "execute_preview" and x["ok"]}
    outcomes = {}
    for row in sequence:
        if not row["ok"]:
            continue
        if row["tool"] == "save_skill":
            args = row["arguments"]
            rev = version(args["source"])
            drafts[rev] = dict(
                source=args["source"], version=rev, parent=args.get("parent"), format="tcp_mm_yaw_deg"
            )
        if row["tool"] != "preview_actions":
            continue
        for part in row.get("parts", []):
            rev = part.get("version")
            if rev not in drafts:
                continue
            require(part["name"] in ("draft_" + rev[:12], "memory_" + rev[:12]), "unattributed draft")
            kind = "executed" if row["plan_id"] in selected else "preview"
            # A paired segment can contain both a free wrist and a loaded wrist.
            arm = part.get("arm")
            require(arm in ("left", "right"), "missing skill arm")
            if row.get("load") is not None:
                require(row.get("load_arm") in ("left", "right"), "missing loaded arm")
            if "loads" in row:
                payload = row["loads"].get(arm, "empty")
            else:
                payload = row["load"] if arm == row.get("load_arm") else "empty"
            key = (rev, payload)
            if key not in outcomes or kind == "executed":
                outcomes[key] = dict(**drafts[rev], kind=kind, item=payload)
    return list(outcomes.values())


def cited_previews(sequence, entries):
    """Record references at decision time. Neither a citation nor a refusal proves causality."""
    seen = {r["id"] for r in entries}
    executed = {x["arguments"]["plan_id"] for x in sequence if x["tool"] == "execute_preview" and x["ok"]}
    linked = []
    for i, row in enumerate(sequence, 1):
        if row["tool"] == "recall":
            seen.update(row.get("returned_ids", []))
        if row["tool"] != "preview_actions":
            continue
        ids = row["arguments"].get("experience_ids")
        if not ids or type(ids) is not list or not all(type(v) is str and v in seen for v in ids):
            continue
        status = "rejected" if not row["ok"] else "executed" if row.get("plan_id") in executed else "preview"
        linked.append(dict(call=i, ids=ids, status=status))
    return linked


def reposition(first, final):
    """Describe the measured intervention, leaving its possible cause to the review."""
    if not first:
        return "曾在双手空闲时直接搬空箱。先检查落点、翻盖与全程净空。"
    changes = []
    if first.get("target_xy_mm") != final["target_xy_mm"]:
        changes.append("落点")
    if first.get("yaw_deg", 0) != final.get("yaw_deg", 0):
        changes.append("角度")
    if not changes:
        return "落箱区占用的预演被拒。重新预演并通过后完成搬箱，仍须核对全程占用。"
    return "曾在首选落点受阻时换" + "和".join(changes) + "，双手空闲即可直接搬空箱。先核对全程占用。"


def from_audit(run, ref, rim, previous=()):
    """Input must come from check_native_actions.audit or a pinned, checked report."""
    sequence = run["tool_sequence"]
    n = run["checked_actions"]
    official = run["official"]
    require(
        n == run["workspace_steps"]
        and (run["hashes"]["actions.jsonl"] if n else run["hashes"]["responses.jsonl"]) == ref["identity"],
        "unbound evidence",
    )
    actual = run["outcome"]
    verified = bool(actual.get("reached"))
    facts = []
    held = None
    plans = {}
    step = 0
    occluded = False
    box_action = None
    released = False
    rejected_goal = None
    for i, x in enumerate(sequence, 1):
        if x["tool"] == "preview_actions":
            proposals = x["arguments"].get("actions")
            if x["ok"]:
                plans[x["plan_id"]] = x
            elif type(proposals) is list and proposals and isinstance(proposals[0], dict):
                note = rejection(proposals[0], x["reason"], i, held)
                if note:
                    occluded |= note["topic"] == "visibility"
                    if (
                        note["topic"] == "occupied"
                        and proposals[0].get("op") == "box_lift"
                        and rejected_goal is None
                    ):
                        rejected_goal = proposals[0]
                    facts.append(note)
        if x["tool"] != "execute_preview" or not x["ok"]:
            continue
        plan = plans.pop(x["arguments"]["plan_id"])
        require(step == plan["step"] and x["step"] == step + plan["steps"], "execution evidence gap")
        step = x["step"]
        for a in plan["arguments"]["actions"]:
            if a["op"] == "pick":
                held = a["item"]
            if a["op"] == "box_lift":
                box_action = a
            if a["op"] == "withdraw":
                released = True
    require(n == step, "uncovered steps")
    if held and run["grip"] and held in actual.get("held", {}).values():
        lo, hi = run["grip"]["width_mm"]
        item_name = {"hammer": "锤子", "car": "小车", "shoe": "鞋子", "electric_toothbrush": "牙刷"}[held]
        facts.append(
            fact(
                "executed",
                held,
                "pick",
                "handle",
                f"{item_name}试抬后持续持稳。开度回读 {lo:.2f}–{hi:.2f} mm，仍须结合腕部纹理复核。",
                tags=["occupied"],
                evidence=run["grip"],
            )
        )
    if verified and released and box_action:
        facts.append(wall_fact(box_action, rim, "executed", held=bool(held)))
        facts.append(
            fact(
                "executed",
                "box",
                "packing",
                "reposition",
                "一种开局可以先持物避让再搬箱。要给另一手和箱沿复测留出空间。"
                if held
                else reposition(rejected_goal, box_action),
                tags=["occupied"] if held or any(f["topic"] == "occupied" for f in facts) else ["free"],
            )
        )
        if occluded and held:
            facts.append(
                fact(
                    "executed",
                    held,
                    "move",
                    "visibility",
                    "持物后桌面纹理一度无法复核。调整持物位置后再检查，随后搬箱通过。位移和遮挡的原因不能仅凭相关度确定。",
                    tags=["held"],
                )
            )
        if held and any(pair["both_tcp_gt_0_5mm_at"] for pair in run["paired_moves"]):
            facts.append(
                fact(
                    "executed",
                    held,
                    "withdraw",
                    "overlap",
                    "松箱后曾将撤腕和另一手的持物移动合并，双臂回读确认重叠。重新检查两臂、持物、箱沿视野。",
                    tags=["held"],
                )
            )
    if not facts:
        facts.append(fact("diagnostic", "all", "packing", "partial", "本轮未取得可迁移的终态证据。"))
    if "memory" in run:
        ref = dict(**ref, cited_previews=cited_previews(sequence, run["memory"]["entries"]))
    clean_name = re.sub(r"[^A-Za-z0-9_-]", "_", run["run"])[:60]
    reference = dict(
        **ref,
        steps=n,
        subtask_reached=verified,
        official_score=official["score"],
        unconfirmed=run.get("terminal_stationarity_inconclusive", []),
    )
    return episode(
        "自主仿真 " + clean_name,
        run["seed"],
        run["layout"],
        "planner",
        reference,
        facts,
        skills=skill_outcomes(sequence, previous),
        review=reflect(run["planner_decision"], sequence),
    )
