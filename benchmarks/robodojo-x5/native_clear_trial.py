"""One seed-2 ARX X5 clearance-and-box trial. No archived start or action replay."""
import argparse
import asyncio
from base64 import b64decode
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from native_box_trial import (DECISION, HERE, Console, EpisodeEnded, OpenAIPlanner, Recorder,
                              RoboDojoLearning, VisualToolResult, digest, load_api_key, log, record_plan,
                              serve_scene, target_region, write)
from robodojo_models import DEFAULT_EFFORT, DEFAULT_MODEL as MODEL
import hold_clearance as pick
from robodojo_shoe_vision import TABLE_Z, unproject

TASK = "把空箱搬到双臂共用区。确认落点和沿途占用，自己决定如何清障；可用一臂抓起占位物持稳避让，另一臂搬空箱。撤腕复测后停止，保留手中物品，不装箱。"
POLICY = """你是 RoboDojo ARX X5 仿真慢层。请用真实工具执行本次子任务。图像依次为头部、左腕、右腕。
用当前三路图、回读、通用经验判断，先用 report_plan 简述落箱区占用、行动理由、两手分工和暂停条件。
所有像素标在 640×480 原始头图，原点左上，X 向右，Y 向下。你自己选物体、手臂、抓点、局部长轴、避让点、搬箱夹点和落点。
target_region 是箱底中心在桌面的共用区，长边目标沿世界 X 轴，角度 0°。每次检查箱体和翻盖是否会压住物品。
如有一件占位，preview_pick_hold 为该物预演从开局抓取、试抬 55 mm 与持物避让。提交四件物品完整外轮廓、箱口实际内沿。
选择清晰可见、两边有空间的较平直可夹部位。有粗细两段的手柄只抓有防滑纹理的加粗握把，细杆与光滑连接段不适用，即使避障改点也保持在有纹理段内。锤柄开度检查为 10–19 mm。grasp_px 在该部位中心线上，length_axis_px 是沿该部位长轴的两个点，夹爪将横向夹持。
hold_grasp_px 是移开后夹持点正下方的桌面像素，应在本臂一侧、有足够空间、不挡箱沿和对侧进场，避开其他物体。
预演通过才能拿最新 plan_id 调 execute_pick_hold 的 previewed 抓取试抬。根据反馈、三路新图、夹爪开度和随腕证据，决定是否调用 lifted 持物移开。
空箱使用 preview_box_move。选择另一空手，近侧长壁内沿夹点距端部至少 35 mm。持物后只提交仍在桌面的三件物品完整轮廓，可用未移动前的清晰视图交叉核对遮挡。
预演只读，被拒绝时根据原因改抓点、避让点、箱壁夹点或落点。关节跳变时换同一段上离当前点足够远的可夹点。不能为通过缩小物品轮廓，不得凭空删除物体。
通过后仅用最新 plan_id 调 execute_box_move 的 previewed 夹壁试抬。结合三路图、开度和箱沿验证后，自行决定是否调用 lifted 继续搬运、松开箱壁并撤腕。
工具返回 halted 保持停止，不能重抓。verify 可用 measure_box_rim 复核。若不能安全推进，返回 hold 和原因。
完成时复核已移开的物品仍被持稳，另一手已退出，桌上物品未受压，箱心确在约定范围内。仅本子任务完成后返回 done。最多 15 次工具调用，用中文报告。"""
EXISTING = {"report_plan", "observe_scene", "measure_box_rim", "preview_box_move", "execute_box_move"}
ALLOWED = EXISTING | {"preview_pick_hold", "execute_pick_hold"}


def in_region(xy, region):
    return bool(np.all(abs(np.asarray(xy)*1000-region["center_xy_mm"]) <= region["half_extents_xy_mm"]))


class ClearRecorder(Recorder):
    hold = None
    dispatch = None

    def send_action(self, revision, *, joints=None, grippers=None, box_plan=None, hold_plan=None):
        ticket = box_plan if box_plan is not None else hold_plan
        if (self.phase_name != "planner" or ticket is None or ticket is not self.permit
                or ticket is not self.dispatch or ticket.stage != "running"
                or (hold_plan is not None and box_plan is not None)
                or set(joints or {}) != {"left", "right"} or set(grippers or {}) != {"left", "right"}):
            raise RuntimeError("No active slow-layer request for this action")
        if hold_plan is not None:
            if self.hold is not hold_plan or self.box_plan or self.held_objects.get(hold_plan.arm.name, hold_plan) is not hold_plan:
                raise RuntimeError("Stale object move")
            return Console.send_action(self, revision, joints=joints, grippers=grippers)
        if (self.hold is None or self.hold.stage != "transported" or box_plan.held is not self.hold
                or grippers[self.hold.arm.name] != self.hold.grip_command):
            raise RuntimeError("Missing active stationary grasp")
        obs = super().send_action(revision, joints=joints, grippers=grippers, box_plan=box_plan)
        # Never silently change the grip target to the measured opening.
        texture = self.hold.verify_grip(obs)
        log(self.out / "fixed.jsonl", step=self.step, **texture)
        return obs

    def next_action(self):
        reply = Console.next_action(self)
        for cmd in reply["actions"]:
            if self.actions_sent != self.step or self.dispatch is None or self.dispatch is not self.permit:
                raise RuntimeError("Unattributed action")
            log(self.out / "actions.jsonl", step=self.step, plan_id=self.dispatch.token, action=cmd)
            self.actions_sent += 1
        return reply


class LoggedDecision(OpenAIPlanner):
    allowed = ALLOWED
    max_requests = 16
    retry_delays = (0,)
    max_retries = 2

    def __init__(self, key, out, *, check_retry=None):
        super().__init__(key)
        self.check_retry = check_retry
        self.out = out
        self.count = self.retries = 0

    def _post(self, body):
        self.count += 1
        if self.count > self.max_requests or any(t["name"] not in self.allowed for t in body["tools"]):
            raise RuntimeError("Unexpected tools or too many requests")
        if body.get("model") != MODEL or body.get("reasoning", {}).get("effort") != DEFAULT_EFFORT:
            raise RuntimeError("Unexpected model or effort")
        if self.count == self.max_requests:
            body["tools"] = []
        # Record only the hashes of images actually attached to this request.
        latest = body["input"][-1]
        parts = latest.get("output", latest.get("content", []))
        frames = [digest(b64decode(x["image_url"].split(",", 1)[1])) for x in parts
                  if isinstance(x, dict) and x.get("type") == "input_image"]
        start = time.monotonic()
        # Retry only the stateless planner request, never a local action or a tool result.
        for attempt in range(len(self.retry_delays) + 1):
            try:
                response = super()._post(body)
                break
            except RuntimeError as exc:
                log(self.out / "errors.jsonl", n=self.count, attempt=attempt+1, error=str(exc))
                if (attempt >= len(self.retry_delays) or self.retries >= self.max_retries
                        or "连接超时、中断或未返回有效数据" not in str(exc)):
                    raise
                self.retries += 1
                if self.retry_delays[attempt]:
                    time.sleep(self.retry_delays[attempt])
                if self.check_retry is not None:
                    self.check_retry()
        out = [m for m in response["output"] if m["type"] in ("function_call", "message")]
        if sum(m["type"] == "function_call" for m in out) > 1:
            raise RuntimeError("Need one decision per observation")
        log(self.out / "responses.jsonl", n=self.count, model=response.get("model"), output=out,
            requested=body["model"], effort=body["reasoning"]["effort"],
            returned_effort=(response.get("reasoning") or {}).get("effort"),
            new_images=frames, usage=response.get("usage"), seconds=round(time.monotonic()-start, 3))
        if response.get("model") != MODEL:
            raise RuntimeError("Planner response model mismatch")
        return response


def pick_tools(tools):
    base = tools.tools["preview_box_move"][0]["inputSchema"]["properties"]
    px = base["wall_grasp_px"]
    point = dict(type="array", items=px["items"], minItems=2, maxItems=2)
    fields = dict(arm=base["arm"], item={"enum": list(pick.WIDTH_MM)},
                  box_rim_px=base["box_rim_px"], obstacles_px=base["obstacles_px"],
                  grasp_px=point, length_axis_px=dict(type="array", items=point, minItems=2, maxItems=2),
                  hold_grasp_px=point, hold_lift_mm=dict(type="number", minimum=90, maximum=150))

    def spec(name, text, params):
        return dict(name=name, description=text, inputSchema=dict(type="object", properties=params,
                    additionalProperties=False, required=list(params)))
    execute = tools.tools["execute_box_move"][0]["inputSchema"]["properties"]
    return [spec("preview_pick_hold", "仅预演。选当前要移开的物品、手臂和抓点。length_axis_px 沿可夹部位的长轴。"
                 "hold_grasp_px 为避让后夹持点正下方的桌面像素，hold_lift_mm 相对抓点的总抬升。提交全部物品轮廓。", fields),
            spec("execute_pick_hold", "执行已核对的持物动作。previewed 夹持试抬，lifted 持物移至模型选的避让位置，不松爪。", execute)]


def save_hold(c):
    h = c.hold
    write(c.out / f"hold_plan_{c.ik_count}.json", dict(token=h.token, item=h.item, arm=h.arm.name,
          joints=h.joints.tolist(), poses=h.poses.tolist(), phases=h.phases.tolist(),
          commands=h.commands.tolist(), payload=h.payload.tolist()))


def build_tools(c, revision, region):
    tools = c.tools(revision)
    base = {name: pair for name, pair in tools.tools.items() if name in EXISTING}
    for spec in pick_tools(tools):
        base[spec["name"]] = (spec, None)

    def dispatch(name, args, callback):
        if name == "preview_pick_hold":
            if "lift_only" in args:
                raise ValueError("不支持额外参数")
            return pick.preview(c, revision, **args)
        if name == "execute_pick_hold":
            c.dispatch = c.hold
            return pick.execute(c, revision, **args)
        if name == "preview_box_move":
            if c.step and (c.hold is None or c.hold.stage != "transported" or c.step != c.hold.step):
                raise ValueError("持物避让尚未完成或已开始搬箱")
            xy = unproject([args["target_center_px"]], TABLE_Z, (480, 640))[0, :2]
            if not in_region(xy, region):
                raise ValueError("箱底中心必须在指定范围内")
            if c.hold is not None and c.hold.stage == "transported":
                c.hold.verify_grip(c.fast.observe())
        if name == "execute_box_move":
            if c.hold is None or c.hold.stage != "transported" or c.box_plan is None or c.box_plan.held is not c.hold:
                raise ValueError("该试验只执行持物避让后的搬箱，请先判断占位并完成避让")
            c.dispatch = c.box_plan
        return callback(args)

    def wrap(name, callback):
        def invoke(args):
            c.check(revision)
            start = c.step
            log(c.out / "requests.jsonl", step=start, tool=name, arguments=args)
            print("request", start, name, args.get("item"), args.get("arm"), args.get("stage"), flush=True)
            if name.startswith("preview_"):
                c.permit = None
            try:
                result = dispatch(name, args, callback)
                if isinstance(result, VisualToolResult):
                    result = result.state
            except (KeyError, IndexError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
                c.check(revision)
                result = dict(ok=False, reason=str(exc), replan=c.step == start)
            finally:
                c.dispatch = None
            if result.get("ok") and name == "preview_pick_hold":
                save_hold(c)
                c.permit = c.hold
            if result.get("ok") and name == "preview_box_move":
                record_plan(c, "planner_plan_"+str(c.ik_count))
                c.permit = c.box_plan
            if name.startswith("execute_") and c.step > start and not result.get("ok"):
                c.permit = None
            state, frames, _ = c.read(revision)
            data = {**state, **result}
            if c.hold is not None:
                data["pick_hold"] = dict(stage=c.hold.stage, arm=c.hold.arm.name, item=c.hold.item)
            # The response is always bound to the actual images after the tool.
            log(c.out / "calls.jsonl", start=start, step=c.step, tool=name, arguments=args,
                result=data, frames=[digest(f) for f in frames])
            print("reply", c.step, name, result.get("ok"), result.get("reason", result.get("stage")), flush=True)
            return VisualToolResult(data, frames)
        return invoke

    tools.tools = {k: (spec, wrap(k, cb)) for k, (spec, cb) in base.items()}
    return tools


def run_planner(c, key):
    revision = c.fresh_revision("planner")
    state, frames, rubric = c.read(revision)
    if (state["held_objects"] or "box_move" in state or len(frames) != 3
            or c.ik_count != 0 or c.hold is not None or c.seed != 2):
        raise RuntimeError("Need a fresh seed-2 start without inherited actions")
    region = target_region(c.fast.observe()["rgb"]["cam_head"].shape)
    context = dict(operator=TASK, observation=state, official_description_and_scoring=rubric,
                   packing_demonstration=RoboDojoLearning.packing_demo(), target_region=region)
    if not context["packing_demonstration"]:
        raise RuntimeError("Missing curated packing demonstration")
    tools = build_tools(c, revision, region)
    write(c.out / "input.json", dict(seed=c.seed, context=context, frames=[digest(f) for f in frames],
          instructions=POLICY, tools=[s for s, _ in tools.tools.values()], model=MODEL, effort=DEFAULT_EFFORT))
    api = LoggedDecision(key, c.out)
    reply, stats = api.plan_stage(context, frames, tools, lambda: c.check(revision), model=MODEL,
                                  instructions=POLICY, schema=DECISION, effort=DEFAULT_EFFORT)
    write(c.out / "answer.json", dict(reply=reply, stats=stats))
    print("planner", reply, stats, flush=True)
    if not (reply["decision"] == "done" and c.hold and c.hold.stage == "transported"
            and c.box_plan and c.box_plan.stage == "done" and c.box_plan.held is c.hold
            and c.box_rim and in_region(c.box_rim["center_xy_m"], region)
            and c.step == c.actions_sent == len(c.hold.commands)+len(c.box_plan.commands)):
        return False
    obs = c.fast.observe()
    c.hold.verify_grip(obs)
    return pick.Arm.read(obs, c.box_plan.arm.name).width > .084


async def run(args, key, *, recorder=ClearRecorder, planner=run_planner, extra_sources=()):
    root = args.robodojo_root
    sys.path[:0] = [str(root), str(root / "XPolicyLab")]
    from XPolicyLab.client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from XPolicyLab.utils.process_data import encode_image_bit
    from robodojo_policy.rua_arx_x5.model import ArxX5FastLayer

    args.logs.mkdir(exist_ok=False, parents=True)
    sources = [Path(__file__), *extra_sources, HERE / "native_box_trial.py", HERE / "hold_clearance.py",
               HERE.parents[1] / "nero_api_planner.py", *sorted(HERE.parents[1].glob("robodojo_*.py"))]
    write(args.logs / "source_hashes.json", {p.name: digest(p.read_bytes()) for p in sources})
    c = recorder(ArxX5FastLayer("ee"), encode_image_bit, args)
    launch = asyncio.create_task(serve_scene(c, args, PolicyServer, PolicyServerConfig))
    t0 = time.monotonic()
    completed = False
    try:
        while not c.available():
            if launch.done():
                await launch
            if time.monotonic()-t0 > 480:
                raise TimeoutError("Native scene startup exceeded 480 seconds")
            await asyncio.sleep(.15)
        completed = await asyncio.to_thread(planner, c, key)
    finally:
        write(args.logs / "end.json", dict(seed=c.seed, layout=c.layout, completed=completed,
              step=c.step, issued=c.actions_sent, ik=c.ik_count, hold=c.hold.stage if c.hold else None,
              stage=c.box_plan.stage if c.box_plan else None, measurement=c.box_rim,
              seconds=round(time.monotonic()-t0, 3)))
        c.request_reset()
        try:
            await asyncio.wait_for(launch, timeout=105)
        except EpisodeEnded:
            pass
    return completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robodojo-root", type=Path, default=HERE.parents[1]/"pack-results/robodojo-official/upstream/RoboDojo")
    parser.add_argument("--logs", type=Path, required=True, help="New, unique trial folder")
    parser.add_argument("--policy-port", type=int, default=16170)
    parser.add_argument("--api-key-file", type=Path, default=Path(".env.local"))
    parser.add_argument("--execute", action="store_true", required=True)
    parser.set_defaults(seed=2, desktop="desktop-tailscale")
    args = parser.parse_args()
    key = load_api_key(args.api_key_file)
    if not key:
        raise ValueError("Missing configured planner credentials")
    cv2.setNumThreads(1)
    sys.exit(0 if asyncio.run(run(args, key)) else 1)
