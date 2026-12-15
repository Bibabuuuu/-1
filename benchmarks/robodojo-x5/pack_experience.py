"""Additional relative observations for the X5 packing view. Source episodes stay immutable."""

from copy import deepcopy
import json
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from experience_seed import pinned
from native_opening import HERE, require
from pack_geometry import LANDMARKS, HEIGHT, SHAPE, TABLE_Z
from robodojo_experience import SUBJECTS, fact, fingerprint
from robodojo_shoe_vision import rotation, unproject
from withdraw_proposal import tcp


def demo_contacts(record):
    """Project the historical TCP onto the same front-to-back axis that pick.fraction uses."""
    if record["evidence"]["identity"] != pinned("packing_demo")["source"]["actions_sha256"]:
        return
    raw = (HERE / "states.jsonl").read_bytes()
    digest = sha256(raw).hexdigest()
    require(
        digest == record["evidence"]["states_sha256"] == pinned("runs")[0]["states_sha256"],
        "demo pose archive changed",
    )
    frames = raw.splitlines()
    for note in record["facts"]:
        item = note["item"]
        if note["topic"] != "demo_contact" or item not in HEIGHT:
            continue
        data = note["evidence"]
        pose = json.loads(frames[data["observed"]])[data["side"] + "_ee_pose"]
        height = 0.047 if item == "shoe" else HEIGHT[item] * 0.001
        a, b = unproject(LANDMARKS[record["seed"]][item], TABLE_Z + height, SHAPE)[:, :2]
        fraction = float((tcp(pose)[:2] - a) @ (b - a) / np.sum((b - a) ** 2))
        vec = rotation(pose).apply([1, 0, 0])
        inclination = float(np.rad2deg(np.arccos(np.clip(-vec[2], -1.0, 1.0))))
        require(0 <= fraction <= 1 and 0 <= inclination <= 40, "invalid recorded contact")
        data["packing_view"] = dict(fraction=round(fraction, 3), tilt_deg=round(inclination, 1))
        note["text"] += (
            f" 换用本工具前端到后端标轴，示范接触点约 {fraction:.0%}，测得进近倾角 {inclination:.0f}°。"
        )
    record["evidence"]["packing_contact_view"] = 1


def interrupted_contacts(run):
    """A stopped compound command can contain both a release and an unfinished pick."""
    if not run.get("stop"):
        return []
    seq = run["tool_sequence"]
    if not seq or seq[-1]["tool"] != "execute_preview" or seq[-1]["ok"]:
        return []
    end = seq[-1]
    plan = next((s for s in seq if s.get("plan_id") == end["arguments"]["plan_id"]), None)
    if not plan or len(plan.get("parts", [])) < 2:
        return []
    events = run["contacts"]
    result = []
    for part in plan["parts"]:
        if part["op"] != "pick":
            continue
        side, item = part["arm"], part["item"]
        kinds = {
            e["kind"]
            for e in events
            if e["arm"] == side and e["item"] == item and end["start"] < e["step"] <= end["step"]
        }
        if "closed" not in kinds or "lifted" in kinds:
            continue
        a = next(a for a in plan["arguments"]["actions"] if a.get("arm") == side)
        f = a.get("fraction")
        rel = f"从前往后 {f:.0%} 处，" if f is not None else ""
        checks = run["grip"].get(item, {})
        observed = ""
        if (
            "腕部纹理" in end["reason"]
            and checks.get("last") == end["step"] - 1
            and sum(v.get("last") == checks["last"] for v in run["grip"].values()) == 1
        ):
            observed = "中止时腕图纹理跟踪未通过。"
        result.append(
            fact(
                "halted",
                item,
                "pick",
                "handle",
                f"{SUBJECTS[item]}{rel}进近倾角 {part['tilt_deg']:g}°，确认闭合后未完成试抬核验。"
                + observed
                + "不能据此断定滑移或单一原因。",
                evidence=dict(fraction=f, tilt_deg=part["tilt_deg"], step=end["step"], verified_grip=checks),
            )
        )
    return result


def release_details(record, run):
    """Enrich the retrieval copy only from a selected placement and its own opening readback."""
    seq = run["tool_sequence"]
    plans = {s["plan_id"]: s for s in seq if s["tool"] == "preview_actions" and s["ok"]}
    for note in record["facts"]:
        data = note["evidence"]
        if note["topic"] != "release" or "placement_view" in data:
            continue
        event = next(
            (
                e
                for e in run["contacts"]
                if e["kind"] == "released"
                and e["step"] == data.get("step")
                and e["item"] == note["item"]
                and e["width_mm"] == data.get("width_mm")
            ),
            None,
        )
        if not event:
            continue
        call = next(
            (s for s in seq if s["tool"] == "execute_preview" and s["start"] < event["step"] <= s["step"]), None
        )
        if call is None:
            continue
        plan = plans[call["arguments"]["plan_id"]]
        part = next(
            (
                p
                for p in plan["parts"]
                if p.get("op") == "place" and p["item"] == note["item"] and p["arm"] == event["arm"]
            ),
            None,
        )
        if not part or call["start"] + part["delay"] + part["open_after"] != event["step"]:
            continue
        action = next(a for a in plan["arguments"]["actions"] if a["op"] == "place" and a["arm"] == event["arm"])
        clearance = part.get("release_clearance_mm", action.get("clearance_mm"))
        data["placement_view"] = dict(
            open_mm=part["open_mm"], estimated_support_mm=part["estimated_support_mm"], clearance_mm=clearance
        )
        extra = f" 预演松爪 {part['open_mm']:g} mm，回读 {event['width_mm']:.1f} mm。"
        if clearance is not None:
            extra += f"预计支撑高 {part['estimated_support_mm']:g} mm，预留 {clearance:g} mm。"
        note["text"] += extra


def bootstrap_packing(directory, archive):
    """Restore missing verified episodes once. Newer local observations stay in the same book."""
    from experience_seed import bootstrap
    from robodojo_experience import Book

    bundle = pinned("packing-experience-20261215")
    require(bundle["format"] == 1 and bundle["robot"] == "arx_x5", "incompatible packing history")
    added, _ = bootstrap(directory)
    book = Book(directory)
    for row in bundle["records"]:
        added += book.append(row)
    view = packing_view(book.render(), archive)
    # Older local reductions may lack a release detail or the interrupted arm.
    # Select the identical supplemental facts if a raw log is no longer present.
    for record in view["records"]:
        replacement = bundle["supplemental_facts"].get(record["evidence"]["identity"])
        if replacement is not None:
            record["facts"] = deepcopy(replacement)
    return added, view


def packing_view(original, archive):
    """Build a copy for the next frozen context. Never change an episode, score, or evidence ID."""
    data = deepcopy(original)
    for rec in data["records"]:
        ref = rec["evidence"]
        if rec["origin"] == "demonstration" and not ref.get("packing_contact_view"):
            demo_contacts(rec)
        # Older packing records summarized only a successfully completed hand of a compound action.
        # Fill the other hand only from the identical, already-verified local audit, if available.
        path = ref.get("artifact", "")
        if "packing_sources_before" not in ref or not re.fullmatch(r"[a-zA-Z0-9_-]+/verified-run\.json", path):
            continue
        file = Path(archive) / path
        if not file.is_file():
            continue
        result = json.loads(file.read_bytes())
        if fingerprint(result) != ref["audit_sha256"]:
            continue
        release_details(rec, result)
        for note in interrupted_contacts(result):
            if note not in rec["facts"]:
                rec["facts"].append(note)
    return data
