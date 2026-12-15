"""Import X5 demonstrations and audited historical outcomes into the local experience book."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from native_opening import BASE, HERE, box, require
from robodojo_experience import Book, episode, fact
from robodojo_learning import RoboDojoLearning
from robodojo_shoe_vision import rotation, unproject
from withdraw_proposal import SHAPE, tcp
from action_skills import Routes, version
from experience_update import from_audit, wall_fact

DEFAULT_DIR = BASE / "console-logs/experience/x5-memory"

# Bind each adapter to the intended archived schema and evidence; never infer success from a filename.
PINS = {
    "packing-experience-20261215": "3a60667c7b7f8fb93b46368fd06998e18db16350e7142bd72ceabef5c84b46e7",
    "packing_demo": "b255e6c8f1cb9baf403ac02fc456dbfad3049959f5dd054ec5130036a2e8fbf8",
    "runs": "4c0e4b34c38f091d8db239b354b3f99d8dc34900995a02ef73f0bc2d697347d1",
    "layout_cases": "fded69cd87c8a846b6d635f66e00285b5225e4a9b28ae65721ea45847130d819",
    "native-clear-20261214": "07857666317c13e0d4d31981b93271aa070da5abe804ee72e05970c3ba2aec4d",
    "native-carry-20261214": "4809253c55084e26d79501d3067c1aca0480d64d0c8949c9b4b5a498670b281f",
    "native-opening-20261215": "41fa5e3118d06e5db096a74c1e38c9edeb54cb91f8dec2a9d14c7aeb8f50373d",
    "action-skills-20261215": "37f8d263cf92d60599cc41adaa1d6f35b4b8c5a4ac9c7fca12194de6c5782b14",
}


def pinned(key):
    raw = (HERE / (key + ".json")).read_bytes()
    require(sha256(raw).hexdigest() == PINS[key], "source changed: " + key)
    return json.loads(raw)


def reference(key, identity, **extra):
    return dict(identity=identity, artifact=key + ".json", sha256=PINS[key], **extra)


# Manual semantic endpoints on the original 640x480 demonstration head frame. They stay local.
# The estimated fraction is along a line at measured TCP height, not a physical mesh coordinate.
AXES = {
    "hammer": ("left", [[235, 309], [276, 257]], "锤头连接处到柄尾"),
    "brush": ("left", [[201, 257], [208, 194]], "刷柄底部到刷头"),
    "car": ("right", [[448, 227], [452, 308]], "车身长轴"),
    "shoe": ("right", [[474, 205], [518, 255]], "鞋尖到鞋跟"),
    "box_wall": ("right", None, "近侧长壁从图左到右"),
}
NAMES = {"hammer": "锤子", "car": "小车", "shoe": "鞋子", "brush": "电动牙刷", "box_wall": "箱壁"}


def relative_contact(item, point, rim=None):
    if item == "box_wall":
        frac = 0.5 + (point[:2] - rim.center) @ rim.axes[0] / rim.size[0]
        axis = rim.axes[0]
    else:
        a, b = unproject(AXES[item][1], point[2], SHAPE)[:, :2]
        axis = (b - a) / np.linalg.norm(b - a)
        frac = (point[:2] - a) @ axis / np.linalg.norm(b - a)
    require(0 <= frac <= 1, "contact outside reference")
    return float(frac), axis


def demo():
    name = "packing_demo"
    data = pinned(name)
    src = data["source"]
    runs = pinned("runs")
    guidance = RoboDojoLearning.packing_demo()
    require(guidance and guidance == data["guidance"], "unverified packing demonstration")
    raw = (HERE / "states.jsonl").read_bytes()
    actions = (HERE / "executedPlan.json").read_bytes()
    require(
        sha256(raw).hexdigest() == runs[0]["states_sha256"]
        and sha256(actions).hexdigest() == src["actions_sha256"],
        "reference trace mismatch",
    )
    states = [json.loads(x) for x in raw.splitlines()]
    moves = json.loads(actions)["moves"]
    require(len(states) == len(moves) + 1 == src["completed_steps"] + 1, "trace length")
    case = pinned("layout_cases")["cases"][2]
    rim = box.Box.from_pixels(case["rim"], SHAPE)
    facts = [
        fact(
            "demo",
            "all",
            "packing",
            "coordination",
            "满分示范仅一条轨迹，含一次固定复跑。" + "".join(guidance["decisions"]),
        )
    ]
    for item, start in src["close_action"].items():
        side, ends, axis_name = AXES[item]
        at = start + 10
        pose = states[at][side + "_ee_pose"]
        point = tcp(pose)
        widths = [states[k][side + "_gripper_width_m"][0] * 1000 for k in range(at, start + 39)]
        rise = 1000 * (tcp(states[start + 38][side + "_ee_pose"])[2] - point[2])
        require(
            moves[start]["grippers"][side] < moves[start - 1]["grippers"][side]
            and min(widths) > 1
            and max(widths) < 80
            and np.ptp(widths) < 1.5
            and rise > 35,
            "missing stable demo lift " + item,
        )
        fraction, axis = relative_contact(item, point, rim)
        jaw = rotation(pose).apply([0, 1, 0])[:2]
        angle = float(np.degrees(np.arccos(np.clip(abs(jaw @ axis) / np.linalg.norm(jaw), 0, 1))))
        # Without a reliable front/rear semantic landmark, do not choose an arbitrary end of the car.
        fraction = min(fraction, 1 - fraction) if item == "car" else fraction
        location = f"沿车身长轴距较近一端约 {fraction:.0%}" if item == "car" else f"沿{axis_name}约 {fraction:.0%}"
        entry = dict(
            side=side,
            close_start=start,
            observed=at,
            end=start + 38,
            fraction=round(fraction, 4),
            axis=axis_name,
            axis_px=ends,
            opening_mm=round(widths[0], 3),
            jaw_axis_deg=round(angle, 2),
            rise_mm=round(float(rise), 2),
        )
        subject = {"box_wall": "box", "brush": "electric_toothbrush"}.get(item, item)
        facts.append(
            fact(
                "demo",
                subject,
                "box" if subject == "box" else "pick",
                "demo_contact",
                f"{NAMES[item]}。{guidance['grasp_candidates'][item]}示范中夹持中心{location}，闭合轴与该轴投影夹角约 {angle:.0f}°，闭爪后开度约 {widths[0]:.1f} mm。单视图粗估。",
                evidence=entry,
            )
        )
    ref = reference(
        name,
        src["actions_sha256"],
        episodes=src["episodes"],
        runs_sha256=PINS["runs"],
        states_sha256=runs[0]["states_sha256"],
        frame_sha256=case["sha256"],
        reference=src["reference"],
    )
    return episode("四件装箱示范与固定复跑", 2, 0, "demonstration", ref, facts)


def history():
    yield demo()
    name = "native-clear-20261214"
    trace = pinned(name)
    stop = trace["first_attempt"]
    require(
        stop["end"]["hold"] == "halted" and stop["end"]["step"] == 72 and "9.99" in stop["calls"][-1]["reason"],
        "unexpected first stop",
    )
    yield episode(
        "试夹锤柄中止",
        2,
        0,
        "planner_with_constraints",
        reference(name, stop["hashes"]["actions.jsonl"], step=72),
        [
            fact(
                "halted",
                "hammer",
                "pick",
                "handle",
                "夹锤柄时开度 9.99 mm，触发下限，未证实夹稳。不能由此认定发生了滑移。",
                tags=["occupied"],
            )
        ],
        review=dict(
            hypothesis="细杆可能无法提供适合这只夹爪的夹持宽度。",
            next_test="比较加粗握把与细杆。",
            verification="核对实测开度、腕部纹理与提起回读。",
            source="curated",
        ),
    )
    require(trace["end"]["completed"] and trace["end"]["stage"] == "done", "incomplete hold")
    facts = [
        fact(
            "executed",
            "hammer",
            "pick",
            "handle",
            f"在有纹理的加粗握把处试夹后，搬箱期间持续持锤。该局开度约 {trace['width_range_mm'][0]:.2f} mm，换物体后需复测。",
            tags=["occupied"],
        )
    ]
    for row in trace["calls"]:
        if row["tool"] == "preview_box_move":
            a = row["arguments"]
            if row["ok"]:
                require(
                    sum(
                        c["arguments"].get("plan_id") == row["plan_id"]
                        and c["tool"] == "execute_box_move"
                        and c["ok"]
                        for c in trace["calls"]
                    )
                    == 2,
                    "missing carry",
                )
            facts.append(
                wall_fact(
                    a,
                    a["box_rim_px"],
                    "executed" if row["ok"] else "rejected",
                    held=True,
                    reason=row.get("reason"),
                )
            )
    yield episode(
        "指定持物避让条件下搬箱",
        2,
        0,
        "planner_with_constraints",
        reference(name, trace["hashes"]["actions.jsonl"]),
        facts,
    )

    name = "native-opening-20261215"
    for run in pinned(name):
        if not run.get("probes"):
            require("occluded" in run["stop"], "unknown interruption")
            yield episode(
                "持锤后桌面复核中止",
                2,
                0,
                "planner_with_constraints",
                reference(name, run["hashes"]["actions.jsonl"]),
                [
                    fact(
                        "halted",
                        "hammer",
                        "move",
                        "visibility",
                        "持锤后无法确认桌面物品未移动，停在预演搬箱之前。",
                        tags=["held"],
                    )
                ],
            )
            continue
        facts = []
        for probe in run["probes"]:
            if not probe["ok"]:
                facts.append(
                    wall_fact(
                        probe["option"],
                        pinned("layout_cases")["cases"][2]["rim"],
                        "rejected",
                        held=True,
                        reason=probe["reason"],
                    )
                )
        if run["end"]["completed"] and run["end"]["stage"] == "done":
            ok = [v for v in run["probes"] if v["ok"]]
            require(len(ok) == 1 and len(run["authorized"]) == 2, "unattributed opening")
            facts.append(
                wall_fact(ok[0]["option"], run["box_preview"]["source"]["box_rim_px"], "executed", held=True)
            )
        elif any(v["ok"] for v in run["probes"]) and run["end"]["stage"] == "halted":
            facts.append(
                fact(
                    "halted",
                    "box",
                    "box",
                    "wall_grip",
                    "试抬或搬运已开始，但复核未通过。预演成功后仍需观测，不能凭原方案继续。",
                    tags=["held"],
                )
            )
        if facts:
            yield episode(
                "异步搬箱 " + run["run"],
                2,
                0,
                "planner_with_constraints",
                reference(name, run["hashes"]["actions.jsonl"]),
                facts,
            )

    name = "native-carry-20261214"
    trace = pinned(name)
    selected = next(
        c["result"]
        for c in trace["calls"]
        if c["tool"] == "preview_route" and c["result"].get("plan_id") == trace["selected"]
    )
    require(
        trace["end"]["completed"] and trace["error_mm"] < 3 and selected["version"] == version(selected["source"]),
        "unexpected carry",
    )
    skill = dict(
        format="xyz_m",
        version=selected["version"],
        source=selected["source"],
        parent=selected["parent"],
        kind="executed",
        item="hammer",
    )
    yield episode(
        "持锤绕行的早期三维路线",
        2,
        0,
        "planner_with_constraints",
        reference(name, trace["hashes"]["actions.jsonl"]),
        [
            fact(
                "executed",
                "hammer",
                "move",
                "detour",
                "持锤直线受阻后曾用中间点绕开箱体。原路线含绝对米制路点，仅存档，不跨场景调用。",
                tags=["held"],
            )
        ],
        skills=[skill],
    )

    name = "action-skills-20261215"
    data = pinned(name)
    for run in data["native"]:
        yield from_audit(
            run, reference(name, run["hashes"]["actions.jsonl"]), pinned("layout_cases")["cases"][2]["rim"]
        )
    edit = data["edit"]
    require(edit["assessment"]["ready"] and not edit["assessment"]["executed_actions"], "expected an offline edit")
    routes = Routes()
    routes.read("raise_then_shift")
    drafts = [routes.draft(**r["arguments"]) for r in edit["tool_calls"] if r["tool"] == "save_skill" and r["ok"]]
    require(drafts[-1]["version"] == edit["assessment"]["version"], "edited source mismatch")
    skills = [
        dict(
            format="tcp_mm_yaw_deg",
            source=d["source"],
            version=d["version"],
            parent=d["parent"],
            kind="preview" if d["version"] == edit["assessment"]["version"] else "rejected",
            item="hammer",
        )
        for d in drafts
    ]
    yield episode(
        "指定改写与松箱快照预演",
        2,
        0,
        "assigned_edit",
        reference(name, edit["hashes"]["calls.jsonl"]),
        [
            fact(
                "preview",
                "hammer",
                "withdraw",
                "tilt_shift",
                "同一松箱快照中，边抬边移边转的副本通过预演，左手 37 步，估计净空 16.01 mm。原版用 43 步，净空 31.18 mm。两者都在对侧撤腕的 73 步内，未实际执行。",
                tags=["held"],
            )
        ],
        skills=skills,
    )
    failed = data["failed_edit"]
    yield episode(
        "早期副本接口错误",
        2,
        0,
        "diagnostic",
        reference(name, failed["hashes"]["calls.jsonl"]),
        [
            fact(
                "diagnostic",
                "all",
                "move",
                "input_error",
                "宿主数值类型转换问题引起 6 次误拒，零执行。排除出操作建议。",
            )
        ],
    )


def bootstrap(directory=DEFAULT_DIR):
    book = Book(directory)
    records = list(history())
    added = sum(book.append(row) for row in records)
    return added, book.render()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    n, snapshot = bootstrap(p.parse_args().directory)
    print("Imported", n, "total", len(snapshot["records"]), "invalid", snapshot["skipped"])
