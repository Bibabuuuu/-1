"""One independent RoboDojo X5 box trial. Default: a non-mutating native preflight.

The archived candidate is diagnostic only. No action can be emitted until a new
planner session has called preview_box_move using the three current RGB frames.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from nero_api_planner import OpenAIPlanner, VisualToolResult, load_api_key
from robodojo_box_vision import target_region
from robodojo_console import Console, DECISION, serve_scene
from robodojo_learning import RoboDojoLearning
from robodojo_models import DEFAULT_EFFORT, DEFAULT_MODEL as MODEL

ALLOWED = {"measure_box_rim", "preview_box_move", "execute_box_move", "observe_scene"}
MAX_REQUESTS = 12
TASK = "本次只搬一次空箱到双臂共用工作区，复测后停止。不要抓桌上物品，不执行后续装箱。"
POLICY = """你是 RoboDojo 双臂 ARX X5 仿真操控台的慢层，本次需要真实调用工具完成搬空箱。
每次三路 RGB 顺序为头部、左腕、右腕。像素标注在原始头图上，左上角为原点，横向朝右，纵向朝下。
你自己判断能否搬，选择搬箱臂和夹点、落点、必要时的中间路线。另一臂保持静止。先确认空箱与全部物品。
目标箱底中心在 target_region 给出的桌面四边形内，尽量留出跟踪误差，长边目标沿世界 X 轴，偏角 0°。
箱口四角取实际内沿，夹点在近侧长壁上沿，距两侧短边翻盖至少 35 mm。所有未持的物品都要提供完整轮廓。
调用 preview_box_move 检查整条路径。若被拒绝，根据原因自主改选夹点、落点或途经点再试。
不要为通过而删除或缩小障碍物。落点受阻应改落点或停止，不能仅绕行。视线不清或需要先清障则保持。
通过后仅用刚获得的 plan_id 调用 execute_box_move 的 previewed 阶段，执行夹壁和试抬。
确认该工具返回 ok、stage 为 lifted，结合箱沿、夹爪宽度、三路新图判断夹持与抬起是否可信，再决定是否请求 lifted 阶段转运和落箱。
若中止不自动重抓或松开。阶段 verify 可以用 measure_box_rim 复核桌上箱口。halted 时停止并报告。
结束时确认夹爪退出、空箱已放稳、桌面物品无明显受压和箱心落在范围内。只有完成后才能返回 done。
请用中文简述判断依据、工具反馈与仍不确定的部分。最多 11 次工具调用。"""


def write(path, value, *, append=False):
    with path.open("a" if append else "w", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def log(path, **fields):
    write(path, {"t": time.time(), "monotonic_ns": time.monotonic_ns(), **fields}, append=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class EpisodeEnded(Exception):
    pass


class Recorder(Console):
    def __init__(self, fast, encoder, args):
        super().__init__(fast, encoder, None, args.seed, trace=args.logs / "events.jsonl")
        self.robodojo_root = args.robodojo_root
        self.out = args.logs
        self.phase_name = "reference"
        self.actions_sent = self.ik_count = 0
        self.permit = None
        (self.out / "frames").mkdir()

    def wait_for_restart(self):
        # serve_scene normally restarts on user request. This benchmark stops after one client.
        raise EpisodeEnded()

    def update_obs(self, obs):
        with self.changed:
            super().update_obs(obs)
            if self.restart:
                return
            reading = self.fast.observe()
            dest = self.out / "frames"
            for name, jpeg in zip(reading["rgb"], self.frames, strict=True):
                (dest / f"{self.step:04d}-{name}.jpg").write_bytes(jpeg)
            rgb = reading["rgb"]["cam_head"]
            ok, raw = cv2.imencode(".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise RuntimeError("Cannot archive input")
            (dest / f"{self.step:04d}-head.png").write_bytes(raw.tobytes())
            log(self.out / "states.jsonl", step=self.step, state=reading["state"],
                head_sha256=digest(raw.tobytes()), layout=self.layout, scene=self.scene_version)
            if self.step % 40 == 0:
                print("observation", self.step, flush=True)

    def preview(self, revision, arm, path):
        self.ik_count += 1
        before = (self.step, self.preview_version, self.actions_sent)
        start = time.monotonic()
        result = super().preview(revision, arm, path)
        log(self.out / "ik.jsonl", phase=self.phase_name, index=self.ik_count, arm=arm, step=self.step,
            poses=np.asarray(path).tolist(), response=result, seconds=round(time.monotonic()-start, 3))
        if before != (self.step, self.preview_version, self.actions_sent):
            raise RuntimeError("Unexpected state change during native IK")
        print(self.phase_name, "cuRobo", len(path), result.get("ok"), result.get("index"), flush=True)
        return result

    def send_action(self, revision, *, joints=None, grippers=None, box_plan=None, **kw):
        if (self.phase_name != "planner" or self.permit is None or self.permit is not box_plan
                or self.box_plan is not box_plan or box_plan.stage != "running"
                or kw or joints is None or grippers is None):
            raise RuntimeError("Only a fresh plan selected by the slow layer may send actions")
        return super().send_action(revision, joints=joints, grippers=grippers, box_plan=box_plan)

    def next_action(self):
        reply = super().next_action()
        for cmd in reply["actions"]:
            if self.actions_sent != self.step:
                raise RuntimeError("Action/readback sequence mismatch")
            log(self.out / "actions.jsonl", step=self.step, plan_id=self.box_plan.token, action=cmd)
            self.actions_sent += 1
        return reply

    def fresh_revision(self, name):
        with self.changed:
            if self.pending or self.step != 0 or self.actions_sent or self.layout != 0 or not self.available():
                raise RuntimeError("Need fresh official layout 0 at step 0")
            self.box_plan = self.box_rim = self.permit = None
            self.paths.clear()
            self.phase_name = name
            self.revision += 1
            self.active = True
            return self.revision


class LoggedPlanner(OpenAIPlanner):
    def __init__(self, key, out):
        super().__init__(key)
        self.out = out
        self.calls = 0
        self.retries = 0

    def _post(self, body):
        self.calls += 1
        if self.calls > MAX_REQUESTS or any(t["name"] not in ALLOWED for t in body["tools"]):
            raise RuntimeError("Exceeded trial permissions")
        if self.calls == MAX_REQUESTS:
            body["tools"] = []
        start = time.monotonic()
        # The network operation itself cannot invoke local tools. Retry a lost
        # model response once without replaying any received calls or actions.
        for attempt in range(2):
            try:
                response = super()._post(body)
                break
            except RuntimeError as exc:
                if "连接超时、中断或未返回有效数据" not in str(exc):
                    raise
                log(self.out / "transmission_errors.jsonl", n=self.calls, attempt=attempt+1,
                    seconds=round(time.monotonic()-start, 3), error=str(exc))
                if attempt or self.retries >= 2:
                    raise
                self.retries += 1
                print("model connection interrupted, retrying request", self.calls, flush=True)
        outputs = [obj for obj in response["output"] if obj["type"] in ("function_call", "message")]
        log(self.out / "responses.jsonl", n=self.calls, model=response.get("model"), output=outputs,
            usage=response.get("usage"), seconds=round(time.monotonic()-start, 3))
        return response


def record_plan(c, name):
    plan = c.box_plan
    if plan is None or plan.stage != "previewed":
        raise ValueError("Missing plan after successful preview")
    write(c.out / (name + ".json"), dict(token=plan.token, arm=plan.arm.name, source=plan.source.describe((480, 640)),
          target=plan.target.describe((480, 640)), joints=plan.joints.tolist(), poses=plan.poses.tolist(),
          phases=plan.phases.tolist(), commands=plan.commands.tolist(), tolerance_m=plan.tolerance))


def preflight(c):
    rev = c.fresh_revision("reference")
    source = HERE / "box-previews-20261214/region-0.json"
    sample = json.loads(source.read_bytes())["calls"][-1]
    if not sample["result"]["ok"]:
        raise RuntimeError("Archived example changed")
    initial = c.read(rev)[0]
    result = c.tools(rev).invoke("preview_box_move", sample["arguments"]).state
    if c.actions_sent or c.step or initial["robot_state"] != c.read(rev)[0]["robot_state"]:
        raise RuntimeError("Native preflight mutated state")
    if result["ok"]:
        record_plan(c, "reference_plan")
    write(c.out / "reference.json", dict(archive=digest(source.read_bytes()), inputs=sample["arguments"],
          result=result, actions=c.actions_sent, preview_count=c.ik_count))
    print("preflight", result["ok"], result.get("reason", result.get("total_steps")), flush=True)
    return result["ok"] and c.ik_count == 1


def run_planner(c, key):
    revision = c.fresh_revision("planner")
    state, frames, rubric = c.read(revision)
    context = {"operator": TASK, "observation": state, "official_description_and_scoring": rubric,
               "packing_demonstration": RoboDojoLearning.packing_demo(),
               "target_region": target_region(c.fast.observe()["rgb"]["cam_head"].shape)}
    if len(frames) != 3 or "box_move" in state or not context["packing_demonstration"]:
        raise RuntimeError("Not an independent three-camera start")
    tools = c.tools(revision)

    def wrap(name, callback):
        def invoke(args):
            before = c.step
            log(c.out / "requests.jsonl", tool=name, arguments=args, step=before)
            print("request", name, args.get("arm"), args.get("stage"), flush=True)
            if name == "preview_box_move" and before:
                raise RuntimeError("This trial permits a single fresh box move")
            if name == "execute_box_move" and (c.box_plan is None or c.permit is not c.box_plan):
                raise RuntimeError("No independent planner preview")
            value = callback(args)
            result = value.state if isinstance(value, VisualToolResult) else value
            if name == "preview_box_move":
                c.permit = None
                if result.get("ok"):
                    record_plan(c, "planner_plan_"+str(c.ik_count))
                    c.permit = c.box_plan
            log(c.out / "calls.jsonl", tool=name, arguments=args, start=before, step=c.step, result=result)
            print("reply", name, c.step, result.get("ok"), result.get("reason", result.get("stage")), flush=True)
            return value
        return invoke

    tools.tools = {k: (spec, wrap(k, cb)) for k, (spec, cb) in tools.tools.items() if k in ALLOWED}
    write(c.out / "input.json", dict(context=context, frames=[digest(f) for f in frames], instructions=POLICY,
                                    tools=[s for s, _ in tools.tools.values()], model=MODEL, effort=DEFAULT_EFFORT))
    api = LoggedPlanner(key, c.out)
    reply, stats = api.plan_stage(context, frames, tools, lambda: c.check(revision), model=MODEL, instructions=POLICY,
                                  schema=DECISION, effort=DEFAULT_EFFORT)
    write(c.out / "answer.json", dict(reply=reply, stats=stats))
    print("planner", reply, stats, flush=True)
    return bool(reply["decision"] == "done" and c.box_plan is not None and c.box_plan.stage == "done"
                and c.step == c.actions_sent == len(c.box_plan.commands) and c.box_rim)


async def run(args, key):
    root = args.robodojo_root
    sys.path[:0] = [str(root), str(root / "XPolicyLab")]
    from XPolicyLab.client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from XPolicyLab.utils.process_data import encode_image_bit
    from robodojo_policy.rua_arx_x5.model import ArxX5FastLayer

    args.logs.mkdir(exist_ok=False, parents=True)
    sources = [Path(__file__), *sorted(HERE.parents[1].glob("robodojo_*.py"))]
    write(args.logs / "source_hashes.json", {p.name: digest(p.read_bytes()) for p in sources})
    c = Recorder(ArxX5FastLayer("ee"), encode_image_bit, args)
    launch = asyncio.create_task(serve_scene(c, args, PolicyServer, PolicyServerConfig))
    t0 = time.monotonic()
    passed = completed = False
    try:
        while not c.available():
            if launch.done():
                await launch
            if time.monotonic() - t0 > 480:
                raise TimeoutError("Native scene startup exceeded 480 seconds")
            await asyncio.sleep(.15)
        passed = await asyncio.to_thread(preflight, c)
        if passed and args.execute:
            completed = await asyncio.to_thread(run_planner, c, key)
    finally:
        write(args.logs / "end.json", dict(preflight=passed, requested=args.execute, completed=completed,
              step=c.step, issued=c.actions_sent, ik=c.ik_count, stage=c.box_plan.stage if c.box_plan else None,
              measurement=c.box_rim, seconds=round(time.monotonic()-t0, 3)))
        c.request_reset()
        try:
            await asyncio.wait_for(launch, timeout=105)
        except EpisodeEnded:
            pass
    return passed and (not args.execute or completed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robodojo-root", type=Path, default=HERE.parents[1]/"pack-results/robodojo-official/upstream/RoboDojo")
    parser.add_argument("--logs", type=Path, required=True, help="New, unique trial folder")
    parser.add_argument("--policy-port", type=int, default=16170)
    parser.add_argument("--api-key-file", type=Path, default=Path(".env.local"))
    parser.add_argument("--execute", action="store_true", help="After preflight, run a real planner-controlled box move")
    parser.set_defaults(seed=0, desktop="desktop-tailscale")
    args = parser.parse_args()
    key = load_api_key(args.api_key_file) if args.execute else None
    if args.execute and not key:
        raise ValueError("Missing configured planner credentials")
    sys.exit(0 if asyncio.run(run(args, key)) else 1)
