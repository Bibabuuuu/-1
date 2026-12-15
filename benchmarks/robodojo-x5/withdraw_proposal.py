"""Read-only left-hand route proposals from the observed release of the empty X5 box."""

import argparse
import json
from pathlib import Path

import numpy as np

from native_opening import (
    DEFAULT_EFFORT,
    HERE,
    MODEL,
    Proposal,
    box,
    digest,
    load_api_key,
    load_choice,
    pick,
    require,
    write,
)
from packing_ik_mcp import LocalPlanningTools
from robodojo_shoe_vision import FLAP_Z, RIM_Z, TABLE_Z, rotation
from robodojo_box_vision import Box

RECORD = HERE / "native-opening-20261215.json"
RECORD_SHA = "41fa5e3118d06e5db096a74c1e38c9edeb54cb91f8dec2a9d14c7aeb8f50373d"
SHAPE = (480, 640)
START = 306
CAMERAS = ("head", "left_wrist", "right_wrist")
PROMPT = """你是 ARX X5 仿真慢层。这是一次离线只读规划。三路图像依次为头、左腕、右腕。
左手已稳定夹住锤柄移开，右手刚松开空箱，接下来右手执行已预演的撤腕及张开。你决定此时左手如何为后续装锤子做准备。
目标是尽量利用这段时间，把锤子转到长轴与箱子长边大致平行，向箱前高位靠拢，便于随后从上方进入。此段不入箱，不松锤，不压翻盖。撤腕后头图须足够看清至少三条箱沿，注意遮挡。右臂有体积，远离对方和相机支柱，留出肘部空间。
根据画面和几何自己选择运动时机、方向、距离、高度与中间点。给出 3–6 条按优先次序排列的可选路线，兼顾有效进展、稳定、视野和步数，含不同幅度的保守备选。不要刻意绕路或填满时间。选择 hold 时返回空列表。
每条路线为 1–3 个 [x,y,z,yaw]，xyz 是夹持点 TCP 的绝对世界坐标毫米，yaw 是相对初始姿态绕世界 +Z 的累计旋转度（逆时针为正），夹指继续朝下。夹爪闭合轴与锤柄垂直。+X 朝头图右，+Y 远离相机，+Z 向上。固定限速 5 mm 和 2.5° 每步，直线同步转向。等待步数 delay 取 0 到 73 的整数，73 即串行。最多 100 步左手运动。
只给建议，快层按顺序检查相同路径在串行和所选时序的逆解、扫掠、视野与持物状态，失败则停。说明依据与不确定性。"""


def structure(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


POINT = dict(type="array", items=dict(type="number"), minItems=4, maxItems=4)
ROUTE = structure(
    intent=dict(type="string"),
    delay=dict(type="integer", minimum=0, maximum=73),
    points=dict(type="array", items=POINT, minItems=1, maxItems=3),
)
SCHEMA = structure(
    reason=dict(type="string"),
    candidates=dict(type="array", items=ROUTE, maxItems=6),
)


def read(path):
    return json.loads(path.read_bytes())


def verified(path, name):
    require(digest(RECORD.read_bytes()) == RECORD_SHA, "opening record changed")
    data = (path / name).read_bytes()
    require(digest(data) == read(RECORD)[-1]["hashes"][name], "opening evidence changed: " + name)
    return data


def at_release(path):
    # Only expose the observation and box measurement up to the release barrier.
    state = json.loads(verified(path, "states.jsonl").splitlines()[START])
    event = next(
        x
        for x in map(json.loads, verified(path, "events.jsonl").splitlines())
        if x.get("code") == "box_phase" and x.get("phase") == "open"
    )
    require(state["step"] == event["step"] == START, "release mismatch")
    require(digest((path / "frames" / "0306-head.png").read_bytes()) == state["head_sha256"], "head changed")
    return state, event["measurement"]


def tcp(pose):
    return np.asarray(pose[:3]) + rotation(pose).apply(box.TCP)


def mm(x):
    return (1000 * np.asarray(x)).round(2).tolist()


def snapshot(path):
    state, measured = at_release(path)
    right = json.loads(verified(path, "box_preview.json"))
    idx = right["phases"].index("withdraw")
    tail = right["poses"][idx:]
    require(right["phases"][idx:] == ["withdraw"] * 61 + ["spread"] * 12, "unexpected right window")
    left = box.Arm.read(state, "left")
    turn = rotation(left.pose)
    choice = load_choice()["arguments"]
    rim = Box.from_pixels(measured["box_rim_px"], SHAPE)
    ctx = dict(
        step=state["step"],
        state_m_rad_wxyz=state["state"],
        left_tcp_mm=mm(tcp(left.pose)),
        left_jaw_axis=turn.apply([0, 1, 0]).round(5).tolist(),
        left_item="hammer",
        initial_grasp_annotation_px=choice,
        hammer_height_mm=mm(pick.OBJECT_HEIGHTS["hammer"]),
        released_box=measured,
        rim_world_xy_mm=mm(rim.rim),
        z_mm=dict(table=mm(TABLE_Z), wall=mm(RIM_Z), flap=mm(FLAP_Z)),
        right_tcp_planned_mm={str(j + 1): mm(tcp(tail[j])) for j in list(range(0, 61, 5)) + [72]},
        right_width_mm="40 for steps 1–61, then spread to 88.81 by step 73",
        head_post_mm="x ±16, y -486 to -454, z up to 1353",
    )
    frames = [(path / "frames" / f"0306-cam_{camera}.jpg").read_bytes() for camera in CAMERAS]
    return ctx, frames


def propose(path, out, key, feedback=None):
    context, frames = snapshot(path)
    if feedback:
        context["previous_preflight"] = read(feedback)
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "input.json",
        dict(
            context=context,
            frames=[digest(f) for f in frames],
            model=MODEL,
            effort=DEFAULT_EFFORT,
            instructions=PROMPT,
            schema=SCHEMA,
        ),
    )
    reply, stats = Proposal(key, out).plan_stage(
        context,
        frames,
        LocalPlanningTools([]),
        lambda: None,
        model=MODEL,
        effort=DEFAULT_EFFORT,
        instructions=PROMPT,
        schema=SCHEMA,
    )
    write(out / "answer.json", dict(reply=reply, stats=stats))
    print(reply, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--feedback", type=Path)
    args = parser.parse_args()
    key = load_api_key(args.api_key_file)
    require(key, "missing planner credentials")
    propose(args.source, args.out, key, args.feedback)
