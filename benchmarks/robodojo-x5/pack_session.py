"""Goal-only four-item X5 session. Does not select a task order, hand, grasp, slot or demo."""

from copy import deepcopy

from native_opening import DEFAULT_EFFORT, MODEL, require, digest, log, write
from native_clear_trial import LoggedDecision, VisualToolResult
from native_actions import SCHEMA
from action_memory import Session, opening, memory_inputs
from action_tools import ActionTools, ACTION, PREVIEW
from pack_execution import PackExecutor
from robodojo_experience import recall


PACKING_REVISION = 5


class PackingPlanner(LoggedDecision):
    allowed = {"observe", "preview_actions", "execute_preview", "read_skill", "save_skill", "recall"}
    max_requests = 51
    retry_delays = (1, 3, 8)
    max_retries = 4


GOAL = """在 RoboDojo ARX X5 官方仿真中，将桌面四件物品全部装入箱子，按官方要求放稳、朝向正确，双爪完全张开，双臂回初始姿态。在 1300 步内尽量节省步数。自主决定操作顺序、双手分工、是否移动箱子、使用或改写哪些技能。可以并行也可以串行。历史经验是参考。不给动作顺序或工具使用打分。
眼前是头、左腕、右腕 RGB，像素为原始头图 640×480，原点左上。首图轮廓与语义端点为同布局人工标注，已核对开局图。车头、锤头、刷头、鞋尖朝基准左方，物体长轴与箱子长边对齐。位置以实测箱心为准。共用区供两臂操作参考，考虑障碍、抓取空间和翻盖。释放位置是预测值，观察反馈，不以预测代替官方计分。
预演不发送命令。只有调用 execute_preview 才会执行你最近通过预演的 plan_id。每次执行后核对新图像、回读、剩余步数，再决定下一段。可根据拒绝理由换方案。无法安全继续才停止。最多 50 次工具调用，每轮一个。达到目标后返回 done，未完成则 hold。用中文总结证据、限制和待复核之处。"""


def pack_specs():
    spec = deepcopy(ACTION)
    props = spec["properties"]
    props["op"]["enum"].extend(["place", "home"])
    props.update(
        fraction={"type": "number"},
        tilt_deg={"type": "number"},
        lift_mm={"type": "number"},
        reverse_jaw={"type": "boolean"},
        offset_mm=deepcopy(props["target_xy_mm"]),
        pitch_deg={"type": "number"},
        lean_deg={"type": "number"},
        clearance_mm={"type": "number"},
        lane_y_mm={"type": "number"},
        open_mm={"type": "number"},
    )
    props["delay"]["maximum"] = 150
    lines = PREVIEW.splitlines()
    description = """只读预演。actions 选一臂或同时给两臂动作，每臂一个。可选 delay=0至150 步，至少一臂立即开始。总步数取两臂结束时间最大值。未指定的一臂保持原状态。新预演使上一许可失效。
pick 空手抓取并试抬。给 arm、item，选 fraction（按 objects 中前端到后端的比例 0.08至0.92）或 grasp_px。可自定局部夹持长轴 length_axis_px 两点、沿长轴进近倾角 tilt_deg=0至35、改变夹爪方向 reverse_jaw、抬高 lift_mm=55至160。其他参数按对象几何标定。另一手可持物。
place 已持物手臂的转运、松开和撤出箱口。指定 arm、offset_mm=[物体中心沿箱长边偏移,沿短边偏移]，单位毫米，沿长边正方向为头图右，沿短边正方向远离相机。默认前端朝规定方向，yaw_deg 可相对箱子偏转。可调物底与预计支撑面的高度差 clearance_mm=7至52、物体俯仰 pitch_deg=-28至28、侧倾 lean_deg=-25至30、松爪 open_mm、过渡区世界坐标 lane_y_mm 或绕行点 via_xy_mm。未填则按测量形状生成。考虑长边余量、松开夹指与箱内叠放空间。
home 给 arm，空手张爪回开局实测关节位。pick、place、home 和 move 可自由合并两臂，通不过就调整。搬箱须空箱，箱壁接触与试抬单独复核。"""
    return spec, description + "\n" + "\n".join(lines[2:])


class PackingMemory(Session):
    """Supplement cross-scene retrieval with relevant execution and stop evidence."""

    def lookup(self, item="all", purpose="packing"):
        result = super().lookup(item, purpose)
        packs = [v for v in self.data["records"] if type(v["evidence"].get("packing_sources_before")) is int]
        if not packs or item != "all" or purpose != "packing":
            return result
        # Prefer a more informed episode, never a particular seed, score, tool or hand.
        last = max(packs, key=lambda x: (x["evidence"]["packing_sources_before"], x["evidence"]["identity"]))
        pool = recall(dict(format=1, records=[last], skipped=[]), limit=24)
        existing = {v["id"] for v in result["entries"]}
        extra = [v for k in ("halted", "executed") for v in pool if v["kind"] == k and v["id"] not in existing][:5]
        if getattr(self.ws.c, "packing_revision", 1) >= 2:
            # Do not lose the most recent incomplete grasp as soon as a different object fails.
            extra = []
            seen = set()
            for record in sorted(
                packs,
                key=lambda x: (x["evidence"]["packing_sources_before"], x["evidence"]["identity"]),
                reverse=True,
            ):
                candidates = recall(dict(format=1, records=[record], skipped=[]), limit=24)
                for kind in ("halted", "executed"):
                    for v in candidates:
                        key = (v["kind"], v["item"], v["topic"])
                        if v["kind"] != kind or key in seen:
                            continue
                        seen.add(key)
                        if v["id"] not in existing:
                            extra.append(v)
                if len(extra) >= 5:
                    break
            extra = extra[:5]
        self.seen.update(v["id"] for v in extra)
        result["entries"].extend(extra)
        return result


def session(c, rev, frozen, report=None):
    ws = opening(c, rev, executor=PackExecutor)
    mem = PackingMemory(ws, frozen)
    spec, description = pack_specs()
    tools = ActionTools(ws, execute=ws.execute, report=report, memory=mem, action=spec, preview_text=description)
    data = memory_inputs(ws, tools, mem, instructions=GOAL, schema=SCHEMA, model=MODEL, effort=DEFAULT_EFFORT)
    data["context"].update(
        objects={k: s.describe() for k, s in ws.shapes.items()},
        box_inside_mm=(ws.rim.size * 1000).round(2).tolist(),
    )
    return ws, tools, data


def trial(c, key, *, frozen):
    rev = c.fresh_revision("planner")
    require(not c.held_objects and c.step == c.ik_count == 0 and c.limit == 1300, "必须由新一局开始")
    write(c.out / "memory.json", frozen)
    c.enlarged_vote = c.inner_face = True
    c.packing_revision = PACKING_REVISION
    write(
        c.out / "task.json",
        dict(
            seed=c.seed,
            layout=c.layout,
            mode="packing",
            enlarged_vote=True,
            inner_face=True,
            packing_revision=c.packing_revision,
        ),
    )

    def report(record):
        changed = record["start"] != c.step
        frames = c.frames if changed or record["tool"] == "observe" else ()
        log(c.out / "calls.jsonl", **record, frames=[digest(f) for f in frames])
        res = record["result"]
        print(
            record["tool"],
            record["start"],
            c.step,
            str(record["arguments"])[:320],
            res.get("reason", res.get("steps", "ok")),
            flush=True,
        )
        return VisualToolResult(res, frames) if frames else res

    ws, tools, data = session(c, rev, frozen, report)
    write(c.out / "input.json", data)
    try:
        reply, stats = PackingPlanner(key, c.out, check_retry=lambda: c.check(rev)).plan_stage(
            data["context"],
            c.frames,
            tools,
            lambda: c.check(rev),
            model=MODEL,
            instructions=data["instructions"],
            schema=data["schema"],
            effort=DEFAULT_EFFORT,
        )
        write(c.out / "answer.json", dict(reply=reply, stats=stats))
        print("answer", reply, stats, flush=True)
        return reply["decision"] == "done" and ws.outcome()["reached"]
    except Exception as exc:
        log(c.out / "stop.jsonl", step=c.step, error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        write(c.out / "outcome.json", ws.outcome())
