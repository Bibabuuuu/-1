"""Evidence-linked X5 experiences. No policy imports, model calls, file execution or action authority."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value):
    return sha256(canonical(value)).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(data)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


KINDS = {
    "demo": "协助示范",
    "executed": "执行回读",
    "halted": "执行停止",
    "preview": "只读预演",
    "rejected": "预演拒绝",
    "diagnostic": "接口诊断",
}
ORIGINS = {
    "demonstration": "人工协助的满分示范与固定复跑",
    "planner": "慢层自主选择动作",
    "assigned_edit": "指定改写的离线测试",
    "offline": "离线检查",
    "diagnostic": "接口诊断",
    "assisted": "辅助操作",
    "planner_with_constraints": "给定部分动作或条件的慢层试验",
}
SUBJECTS = {
    "box": "箱子",
    "hammer": "锤子",
    "car": "小车",
    "electric_toothbrush": "电动牙刷",
    "shoe": "鞋子",
    "all": "全局",
}
ITEMS = set(SUBJECTS)
SKILL_PAYLOADS = {k: v for k, v in SUBJECTS.items() if k not in ("all", "box")}
SKILL_PAYLOADS["empty"] = "空手"
PURPOSES = {"packing", "box", "pick", "move", "withdraw"}
LIMITS = (
    "历史数据仅为可选参考。相对位置按当前物体重算，夹持开度是历史回读，不是控制目标。"
    "重新观察、检查其他物品和路径，重新预演。预演通过不代表实际成功。"
)


def fact(kind, item, purpose, topic, text, *, tags=(), evidence=None):
    """Text comes from host renderers, never the planner's free-form report."""
    return dict(
        kind=kind,
        item=item,
        purpose=purpose,
        topic=topic,
        text=text,
        tags=sorted(set(tags)),
        evidence=evidence or {},
    )


def episode(label, seed, layout, origin, evidence, facts, *, skills=(), review=None):
    return dict(
        format=1,
        robot="arx_x5",
        label=label,
        seed=seed,
        layout=layout,
        origin=origin,
        evidence=evidence,
        facts=list(facts),
        skills=list(skills),
        review=review,
    )


def _check(row):
    if (
        not isinstance(row, dict)
        or row.get("format") != 1
        or row.get("robot") != "arx_x5"
        or row.get("origin") not in ORIGINS
        or not isinstance(row.get("label"), str)
        or not row["label"].strip()
        or type(row.get("seed")) is not int
        or type(row.get("layout")) is not int
    ):
        raise ValueError("incompatible experience")
    if not re.fullmatch(r"[a-f0-9]{64}", row["evidence"]["identity"]):
        raise ValueError("invalid trace identity")
    info = row["evidence"]
    if (
        ("steps" in info and (type(info["steps"]) is not int or info["steps"] < 0))
        or (info.get("official_score") is not None and type(info["official_score"]) not in (int, float))
        or not isinstance(info.get("unconfirmed", []), list)
        or not all(k in ITEMS for k in info.get("unconfirmed", []))
        or not isinstance(info.get("cited_previews", []), list)
    ):
        raise ValueError("invalid execution evidence")
    for citation in info.get("cited_previews", []):
        if (
            not isinstance(citation, dict)
            or type(citation.get("call")) is not int
            or citation["call"] < 1
            or citation.get("status") not in ("executed", "preview", "rejected")
            or not isinstance(citation.get("ids"), list)
            or not citation["ids"]
            or not all(re.fullmatch(r"[a-f0-9]{12}-[1-9][0-9]*", ref) for ref in citation["ids"])
        ):
            raise ValueError("invalid preview citation")
    review = row.get("review")
    if review is not None and (
        not isinstance(review, dict)
        or review.get("source") not in ("planner", "curated")
        or not all(isinstance(review.get(k, ""), str) for k in ("hypothesis", "next_test", "verification"))
        or (
            review["source"] == "planner"
            and (
                not isinstance(review.get("evidence_refs"), list)
                or not review["evidence_refs"]
                or not all(type(n) is int and n > 0 for n in review["evidence_refs"])
            )
        )
    ):
        raise ValueError("invalid review")
    if not isinstance(row["facts"], list) or not isinstance(row["skills"], list):
        raise ValueError("missing evidence rows")
    for entry in row["facts"]:
        if (
            entry["kind"] not in KINDS
            or entry["item"] not in ITEMS
            or entry["purpose"] not in PURPOSES
            or type(entry["text"]) is not str
            or not entry["text"]
            or len(entry["text"]) > 540
            or not isinstance(entry["tags"], list)
            or not all(isinstance(t, str) for t in entry["tags"])
            or not isinstance(entry["topic"], str)
            or not isinstance(entry["evidence"], dict)
        ):
            raise ValueError("malformed experience")
        if row["origin"] in ("offline", "assigned_edit") and entry["kind"] in ("executed", "halted", "demo"):
            raise ValueError("offline evidence cannot assert execution")
        if (entry["kind"] == "demo") != (row["origin"] == "demonstration"):
            raise ValueError("demonstration provenance mismatch")
    for s in row["skills"]:
        if (
            s["kind"] not in ("preview", "executed", "rejected")
            or s["item"] not in SKILL_PAYLOADS
            or not isinstance(s.get("source"), str)
            or not 0 < len(s["source"]) <= 4096
            or s["version"] != sha256(s["source"].encode()).hexdigest()
            or "parent" not in s
            or (s["parent"] is not None and not re.fullmatch(r"[a-f0-9]{64}", s["parent"]))
            or s["format"] not in ("xyz_m", "tcp_mm_yaw_deg")
        ):
            raise ValueError("invalid skill provenance")
        if s["kind"] == "executed" and row["origin"] in ("offline", "assigned_edit"):
            raise ValueError("preview cannot verify a skill execution")
    return row


class Book:
    """One immutable JSON per trace, with a human-readable view derived from verified facts."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def append(self, row):
        _check(row)
        path = self.directory / "episodes" / (row["evidence"]["identity"] + ".json")
        payload = dict(sha256=fingerprint(row), record=row)
        if path.exists():
            if read_json(path) != payload:
                raise ValueError("同一次试验出现不一致的经验，拒绝覆盖")
            return False
        # Link a complete file into place, including when concurrent writers replay the same episode.
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            f.write((json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
        try:
            path.hardlink_to(temp)
        except FileExistsError:
            if read_json(path) != payload:
                raise ValueError("并发写入的试验内容不一致")
            return False
        finally:
            temp.unlink(missing_ok=True)
        return True

    def snapshot(self, *, omit_seeds=()):
        records, skipped = [], []
        for p in sorted((self.directory / "episodes").glob("*.json")):
            try:
                raw = read_json(p)
                row = _check(raw["record"])
                if raw["sha256"] != fingerprint(row) or row["evidence"]["identity"] != p.stem:
                    raise ValueError("trace digest mismatch")
                if row["seed"] not in omit_seeds:
                    records.append(row)
            except (KeyError, TypeError, AttributeError, ValueError, OSError, RecursionError):
                skipped.append(p.name)
        return dict(format=1, records=records, skipped=skipped)

    def render(self):
        snapshot = self.snapshot()
        atomic(self.directory / "经验库.md", markdown(snapshot).encode("utf8"))
        return snapshot


def verified(snapshot):
    if snapshot["format"] != 1:
        raise ValueError("unsupported experience format")
    ids = set()
    for record in snapshot["records"]:
        _check(record)
        key = record["evidence"]["identity"]
        if key in ids:
            raise ValueError("duplicate episode")
        ids.add(key)
    return snapshot["records"]


def recall(snapshot, *, purpose="packing", item="all", held=None, blockers=(), limit=8, demo=True):
    """Match task and observable conditions. No matching on seed, episode score or absolute coordinates."""
    if item not in ITEMS or purpose not in PURPOSES or not 1 <= limit <= 24:
        raise ValueError("invalid retrieval query")
    blockers = set(blockers)
    features = {"held" if held else "free"}
    if blockers:
        features.add("occupied")
    groups = defaultdict(lambda: defaultdict(set))
    candidates = []
    for episode in verified(snapshot):
        source = episode["evidence"]["identity"]
        for i, entry in enumerate(episode["facts"]):
            k, subject = entry["kind"], entry["item"]
            if k == "diagnostic" or (k == "demo" and not demo):
                continue
            if item != "all" and subject not in ("all", item):
                continue
            if purpose != "packing" and entry["purpose"] not in (purpose, "packing"):
                continue
            key = (entry["topic"], subject, entry["purpose"])
            groups[key][k].add(source)
            context = set(entry["tags"])
            # Positive and contrary examples are separate. Never infer task success from a preview.
            weight = {"executed": 6, "halted": 5, "demo": 5, "rejected": 3, "preview": 2}[k]
            weight += 4 * (subject in blockers) + 5 * (subject == held) + 2 * len(context & features)
            weight += 3 * (entry["purpose"] == purpose) + 2 * (subject == item and item != "all")
            if held and entry["purpose"] in ("move", "withdraw"):
                weight += 5
            if not held and entry["purpose"] in ("move", "withdraw"):
                weight -= 6
            if entry["topic"] == "wall_grip" and k == "executed":
                weight += 3
            if k == "demo" and entry["topic"] == "demo_contact":
                weight += 1
            if "held" in context and not held:
                weight -= 1
            if subject == "box" and not held:
                weight += 2
            if subject == "all" and purpose == "packing":
                weight += 2
            candidates.append((weight, key, source, i, episode["origin"], entry))

    def rank(row):
        weight, key, source, i, _, entry = row
        counts = groups[key]
        support = len(counts[entry["kind"]])
        if entry["kind"] == "executed":
            weight -= min(3, len(counts["halted"]))
        return (-weight, -min(3, support), source, i)

    # Diversify by operation and subject before spending the remaining slots on similar records.
    chosen = []
    seen = set()
    for unique in ("operation", "evidence", "all"):
        for _, key, source, i, origin, entry in sorted(candidates, key=rank):
            signature = (key, entry["kind"], entry["text"])
            if signature in seen:
                continue
            if unique == "operation" and any(key[1:] == (v["item"], v["purpose"]) for v in chosen):
                continue
            if unique == "evidence" and any(
                (key, entry["kind"]) == ((v["topic"], v["item"], v["purpose"]), v["kind"]) for v in chosen
            ):
                continue
            seen.add(signature)
            counts = groups[key]
            chosen.append(
                dict(
                    id=source[:12] + "-" + str(i + 1),
                    origin=origin,
                    **{k: entry[k] for k in ("kind", "item", "purpose", "topic", "text")},
                    evidence_by_episode={k: len(v) for k, v in sorted(counts.items()) if v},
                )
            )
            if len(chosen) >= limit:
                return chosen
    return chosen


def candidate_reviews(snapshot, entries):
    """Present short hypotheses only with a matching checked observation. Never use them as success labels."""
    selected = {v["id"] for v in entries}
    suggestions = []
    for row in verified(snapshot):
        review = row.get("review")
        if not isinstance(review, dict) or review.get("source") != "planner" or not review.get("evidence_refs"):
            continue
        text = review.get("hypothesis")
        if (
            not isinstance(text, str)
            or not 1 <= len(text) <= 160
            or not re.fullmatch(r"[\u3400-\u9fff，。、；：？！“”‘’（）\s]+", text)
        ):
            continue
        key = row["evidence"]["identity"][:12]
        refs = [
            key + "-" + str(i + 1)
            for i, note in enumerate(row["facts"])
            if key + "-" + str(i + 1) in selected and note["kind"] != "diagnostic"
        ]
        if refs:
            suggestions.append(
                dict(
                    status="unverified",
                    related=refs,
                    hypothesis=text,
                    limits="同一记录中的模型假设，仅供判断是否值得复测，不作事实或控制指令。",
                )
            )
    return suggestions[:2]


def markdown(snapshot):
    records = verified(snapshot)
    counts = Counter(f["kind"] for r in records for f in r["facts"])
    lines = [
        "# X5 装箱经验库",
        "",
        LIMITS,
        "",
        f"共 {len(records)} 份来源记录，{sum(counts.values())} 条观察。固定复跑与原示范合并。多份记录可能共享开局，不能按份数估计成功率。",
        "",
        "　·　".join(f"{title} {counts[k]} 条" for k, title in KINDS.items() if counts[k]),
        "",
        "下方每条观察末尾是供慢层引用的编号。点击记录链接可核对来源、摘要和复盘。",
        "",
    ]
    if snapshot["skipped"]:
        lines.extend([f"有 {len(snapshot['skipped'])} 份不完整或校验失败的记录未参与检索。", ""])
    for r in sorted(records, key=lambda x: (x["origin"] != "demonstration", x["label"])):
        source = r["evidence"]["identity"]
        lines.extend(
            [
                f"## {r['label']}",
                "",
                f"种子 {r['seed']}，布局 {r['layout']}，{ORIGINS[r['origin']]}。[来源记录](episodes/{source}.json)",
                "",
            ]
        )
        info = r["evidence"]
        if info.get("steps") is not None and info.get("official_score") is not None:
            lines.extend([f"仿真执行 {info['steps']} 步，官方整局得分 {info['official_score']:g}（满分 1）。", ""])
        if info.get("unconfirmed"):
            unclear = "、".join(SUBJECTS.get(k, k) for k in info["unconfirmed"])
            lines.extend([f"**待复核**　仅凭终帧纹理无法确认{unclear}的位置是否保持不变。", ""])
        cited = info.get("cited_previews", [])
        if cited:
            adopted = [v for v in cited if v["status"] == "executed"]
            lines.extend([f"共 {len(cited)} 次预演标注了所参考的经验，其中 {len(adopted)} 次对应实际执行。", ""])
            for v in adopted:
                lines.append(f"- 第 {v['call']} 次工具调用参考了 " + "、".join(f"`{x}`" for x in v["ids"]))
            if adopted:
                lines.append("")
        for i, t in enumerate(r["facts"]):
            lines.append(f"- **{KINDS[t['kind']]}**　{t['text']}  `{source[:12]}-{i + 1}`")
        for s in r["skills"]:
            lines.extend(
                [
                    "",
                    f"**技能 · {KINDS[s['kind']]}**　{SKILL_PAYLOADS[s['item']]}，版本 `{s['version'][:12]}`，格式 `{s['format']}`。",
                    "仅存档，不参与跨场景调用。"
                    if s["kind"] == "rejected" or s["format"] != "tcp_mm_yaw_deg"
                    else "调用前需复核版本与适用物品，再按当前起点和目标预演。",
                    "",
                    "```python",
                    s["source"].rstrip(),
                    "```",
                ]
            )
        if r.get("review"):
            title = "慢层反思" if r["review"]["source"] == "planner" else "整理时提出的假设"
            lines.extend(["", f"**{title}，尚待验证**", ""])
            for key, title in (("hypothesis", "假设"), ("next_test", "待检验"), ("verification", "核验方式")):
                value = r["review"].get(key)
                if value:
                    lines.append(
                        f"- {title}　" + " ".join(value.splitlines()).replace("<", "＜").replace("[", "［")
                    )
        lines.append("")
    return "\n".join(lines) + "\n"
