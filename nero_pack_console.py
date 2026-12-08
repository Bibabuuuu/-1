"""Local operator console for the NERO MuJoCo packing scene."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

import cv2
import mujoco

from codex_recovery_decision import configured_codex_model
from nero_api_planner import OpenAIPlanner, load_api_key
from nero_pack_arm import CAMERA_VIEWS, CAMERAS, CONTROL_SUBSTEPS
from nero_fast_tools import NeroFastTools
from nero_staged_workflow import NeroStagedJob
from packing_ik_mcp import write_json
from panda_cup_tray_scene import IMAGE_SIZE, view_options
from panda_pack_meshes import load_meshes
from panda_random_pack import (
    ITEMS, PackingJobState, RoboDojoPackProgress, execute_packing_job, make_pack, nero_arms_for_score,
)
from panda_rgbd import RGBD


PLANNER_MODELS = ("gpt-6.2-sol", "gpt-6.2-astra")
ITEM_NAMES = {"toy_car": "玩具车", "hammer": "锤子", "toothbrush": "牙刷", "shoe": "鞋子"}
STAGES = {
    "GPT planning from the scene and full task": "慢层根据当前画面规划",
    "Visually verify lift": "检查抓取",
    "Verified slot and transfer corridor": "移向落点",
    "Lower and recheck before release": "下降并复核",
    "Verify the release": "检查放置结果",
    "Clear the shared box approach": "腾出箱口附近的工作区",
    "Shift the wrist to recheck the placement": "调整腕部视角，复核放置",
}


class OperatorChange(Exception):
    """Leave the current job before the next move or while planning."""


class Console:
    def __init__(self, seed, *, tool_mode=False, model=None, api=None, schedule=None, trace_dir=None):
        self.seed = seed
        self.tool_mode = tool_mode
        self.model = model
        self.task_model = None
        self.response_model = None
        self.api = api
        self.schedule, self.trace_dir = schedule, trace_dir
        self.task_instructions = ()
        self.stage_state = self.benchmark = None
        self.shoe_tracking = {}
        self.lock = threading.Lock()
        self.camera = 0
        self.revision = 0
        self.task = None
        self.phase = "正在加载场景"
        self.active = False
        self.resetting = True
        self.scene_version = 0
        self.frame = None
        self.frame_version = 0
        self.frame_camera = 0
        self.previews = ()
        self.preview_version = 0
        self.step = 0
        self.sim_time = 0.
        self.events = deque(maxlen=100)
        self.next_event = 0

    def _append_event(self, kind, message):
        self.next_event += 1
        self.events.append({"id": self.next_event, "kind": kind, "message": message, "time": time.time()})

    def event(self, kind, message):
        with self.lock:
            if not self.resetting:
                self._append_event(kind, message)

    def submit(self, task):
        with self.lock:
            if self.resetting:
                return False
            self.revision += 1
            if self.schedule:
                if task is None:
                    self.task_instructions = ()
                else:
                    previous = self.task_instructions if self.active and self.task is not None else ()
                    self.task_instructions = (*previous, task)
                    self.stage_state = None
            self.task = task
            if task is not None:
                self.task_model = self.model
                self.response_model = None
            self._append_event("operator", task if task is not None else "请求停止当前任务")
            self.phase = "收到指令" if task is not None else "正在停止任务"
            if task is not None:
                self.active = True
            return True

    def reset(self):
        with self.lock:
            if self.resetting:
                return
            self.revision += 1
            self.task = None
            self.task_model = self.response_model = None
            self.task_instructions = ()
            self.stage_state = self.benchmark = None
            self.shoe_tracking = {}
            self.resetting = True
            self.phase = "正在重置场景"
            self.active = False
            self.frame = None
            self.previews = ()
            self.step = 0
            self.sim_time = 0.
            self.events.clear()

    def scene_ready(self):
        with self.lock:
            self.scene_version += 1
            self.resetting = False
            self.phase = "等待指令"
            if self.scene_version > 1:
                self._append_event("system", f"已重置种子 {self.seed} 的场景")
            return self.revision

    def status(self, phase, active, *, revision=None):
        with self.lock:
            if not self.resetting and (revision is None or self.revision == revision):
                self.phase, self.active = phase, active

    def snapshot(self):
        with self.lock:
            display_model = self.task_model if self.active else self.model
            if self.response_model and display_model == self.task_model:
                display_model = self.response_model
            return {"seed": self.seed, "phase": self.phase, "active": self.active, "step": self.step,
                    "tool_mode": self.tool_mode, "resetting": self.resetting, "scene_version": self.scene_version,
                    "camera": self.camera, "frame_camera": self.frame_camera,
                    "frame_version": self.frame_version, "preview_version": self.preview_version,
                    "model": display_model, "model_provider": "OpenAI API" if self.api else "ChatGPT 登录",
                    "selected_model": self.model, "next_model_pending": self.active and self.task_model != self.model,
                    "schedule": self.schedule, "stage_plan": self.stage_state, "benchmark": self.benchmark,
                    "shoe_tracking": self.shoe_tracking,
                    "sim_time": self.sim_time, "events": list(self.events)}


def request_handler(console):
    page = Path(__file__).with_suffix(".html")

    class Handler(BaseHTTPRequestHandler):
        def send(self, data, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def json(self, value, status=200):
            self.send(json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.send(page.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self.json(console.snapshot())
            elif path == "/frame.jpg" or path in preview_paths:
                with console.lock:
                    if path == "/frame.jpg":
                        frame = console.frame
                    else:
                        frame = console.previews[preview_paths[path]] if console.previews else None
                if frame is None:
                    self.json({"error": "正在准备画面"}, 503)
                else:
                    self.send(frame, "image/jpeg")
            else:
                self.json({"error": "页面不存在"}, 404)

        def do_POST(self):
            origin = self.headers.get("Origin")
            if origin not in (None, f"http://127.0.0.1:{self.server.server_port}",
                              f"http://localhost:{self.server.server_port}"):
                self.json({"error": "指令来自其他页面"}, 403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= 16000:
                    raise ValueError
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError
            except (ValueError, UnicodeError):
                self.json({"error": "指令格式无法读取"}, 400)
                return
            path = urlsplit(self.path).path
            if path == "/api/task":
                task = body.get("text")
                if not isinstance(task, str) or not task.strip():
                    self.json({"error": "请输入一条指令"}, 400)
                    return
                if not console.submit(task.strip()):
                    self.json({"error": "场景正在重置，请等待画面更新"}, 409)
                    return
            elif path == "/api/stop":
                console.submit(None)
            elif path == "/api/reset":
                console.reset()
            elif path == "/api/model":
                model = body.get("model")
                if not console.tool_mode or model not in PLANNER_MODELS:
                    self.json({"error": "这个模型当前不可选"}, 400)
                    return
                with console.lock:
                    console.model = model
            elif path == "/api/camera":
                index = body.get("index")
                if type(index) is not int or not 0 <= index < len(CAMERA_VIEWS):
                    self.json({"error": "相机视角不存在"}, 400)
                    return
                with console.lock:
                    console.camera = index
            else:
                self.json({"error": "页面不存在"}, 404)
                return
            self.json({"ok": True})

        def log_message(self, *_):
            pass

    preview_paths = {f"/camera/{index}.jpg": index for index in range(len(CAMERA_VIEWS))}
    return Handler


def run_scene(console):
    meshes = load_meshes()
    items = tuple(replace(item, mesh=meshes[item.name], half_size=meshes[item.name].half_size) for item in ITEMS)
    while True:
        run_round(console, items)


def run_round(console, items):
    env, _ = make_pack(console.seed, items=items, robot="nero", ready_pose=console.tool_mode)
    options = view_options()
    packing = PackingJobState()
    start_time = env.data.time
    last_frame = None
    last_preview_step = -1
    next_frame = next_preview = next_tick = 0.0
    staged_job = progress = None
    completed = []
    revision = None

    def update_progress(*, force=False):
        if progress is not None:
            progress.sample()
        with console.lock:
            if not console.resetting or force:
                console.step = env.timestep
                console.sim_time = round(env.data.time - start_time, 2)
                console.benchmark = progress.snapshot() if progress is not None else None
                console.shoe_tracking = fast_tools.shoe_readings.copy() if fast_tools is not None else {}

    def render_jpeg(camera_index, target, quality):
        target.update_scene(env.data, camera=CAMERA_VIEWS[camera_index][1], scene_option=options)
        bgr = cv2.cvtColor(target.render(), cv2.COLOR_RGB2BGR)
        _, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return jpeg.tobytes()

    def draw(*, force=False):
        nonlocal last_frame, last_preview_step, next_frame, next_preview
        with console.lock:
            if console.resetting and not force:
                return
            index = console.camera
        key = (index, env.timestep)
        now = time.monotonic()
        main_frame = None
        preview_frames = None
        if key != last_frame and (last_frame is None or index != last_frame[0] or now >= next_frame):
            main_frame = render_jpeg(index, renderer, 85)
            last_frame, next_frame = key, now + .075
        if last_preview_step != env.timestep and now >= next_preview:
            preview_frames = tuple(render_jpeg(i, thumbnails, 75) for i in range(len(CAMERA_VIEWS)))
            last_preview_step, next_preview = env.timestep, now + .24
        if main_frame is not None or preview_frames is not None:
            with console.lock:
                if console.resetting and not force:
                    return
                if main_frame is not None:
                    console.frame = main_frame
                    console.frame_camera = index
                    console.frame_version += 1
                if preview_frames is not None:
                    console.previews = preview_frames
                    console.preview_version += 1

    def record():
        nonlocal next_tick
        time.sleep(max(0., next_tick - time.monotonic()))
        next_tick = time.monotonic() + env.model.opt.timestep * CONTROL_SUBSTEPS
        update_progress()
        draw()
        if staged_job is not None:
            staged_job.control_step()

    def stage(phase):
        if phase.startswith("Approach "):
            name = phase.removeprefix("Approach ")
            phase = f"靠近{ITEM_NAMES.get(name, name)}"
        console.status(STAGES.get(phase, phase), True, revision=revision)
        draw()

    def publish_plan(value):
        with console.lock:
            if not console.resetting and revision == console.revision:
                console.stage_state = value
                console.phase = value["phase"]

    def on_event(kind, data):
        update_progress()
        if kind == "failure":
            reason = data.get("failure") or data.get("evidence", "执行状态变化")
            held = data.get("held_item")
            if held:
                reason += f"。当前夹持{ITEM_NAMES.get(held, held)}"
            console.event("fault", reason)
        elif kind == "plan":
            console.event("planner", data["reason"])
        elif kind == "model":
            with console.lock:
                if revision == console.revision:
                    console.response_model = data["name"]
        elif kind == "ik":
            item = ITEM_NAMES.get(data["item"], data["item"])
            message = "下降路径预演通过" if data["feasible"] else data["failure"]
            console.event("preview", f"{item} · {message}")
        elif kind == "success":
            item = ITEM_NAMES.get(data["item"], data["item"])
            destination = "箱内" if data["destination"] == "box" else "桌面"
            console.event("motion", f"{item}已放到{destination}，通过视觉复核")
        elif kind == "tool":
            tool, result = data["tool"], data["result"]
            labels = {"observe_nero": "读取场景", "preview_nero_move": "预演位姿",
                      "move_nero": "移动末端", "set_nero_gripper": "调整夹爪"}
            label = labels[tool]
            if not result["ok"]:
                console.event("fault", f"{label} · {result['failure']}")
            elif tool == "move_nero":
                console.event("motion", f"{label} · 到位误差 {result['servo_error_mm']} mm")
            elif tool == "set_nero_gripper":
                console.event("motion", f"{label} · 实测开度 {result['arm_state']['opening_mm']} mm")
            else:
                console.event("preview", f"{label} · 慢层已收到结果")

    try:
        with (mujoco.Renderer(env.model, height=450, width=720) as renderer,
              mujoco.Renderer(env.model, height=150, width=240) as thumbnails,
              mujoco.Renderer(env.model, height=IMAGE_SIZE, width=IMAGE_SIZE * 3 // 2) as sensing):
            views = (*[RGBD(env, sensing, name, robot_prefixes=("nero_",)) for name in CAMERAS], None)
            fast_tools = NeroFastTools(env, views, items, record, stage, on_event) if console.tool_mode else None
            update_progress(force=True)
            draw(force=True)
            seen = console.scene_ready()
            while True:
                draw()
                with console.lock:
                    if console.resetting:
                        return
                    revision, task, task_model = console.revision, console.task, console.task_model
                    instructions = console.task_instructions
                    scene = console.scene_version
                if revision == seen:
                    time.sleep(.05)
                    continue
                seen = revision
                if task is None:
                    console.status("等待指令", False, revision=revision)
                    continue

                def check_operator():
                    draw()
                    with console.lock:
                        if revision != console.revision:
                            raise OperatorChange

                events = []
                result = None

                def trace(name, **details):
                    row = {"event": name, "wall_s": time.perf_counter(), "step": env.timestep, **details}
                    events.append(row)
                    if name == "stage_verified":
                        console.event("motion", f"阶段已验收 · {details['goal']}")
                    elif name == "stage_rejected":
                        console.event("fault", f"阶段未通过 · {details['reason']}")
                    elif name == "plan_returned":
                        usage = details.get("usage", {})
                        if usage.get("model"):
                            on_event("model", {"name": usage["model"]})
                        overlap = details["overlap_motion_steps"]
                        if overlap:
                            console.event("preview", f"后台预案与 {overlap} 个运动步重叠")

                try:
                    if console.schedule:
                        if progress is None:
                            progress = RoboDojoPackProgress(env, items, lambda: nero_arms_for_score(env),
                                                           clock=lambda: env.action_time)
                        if len(instructions) <= 1:
                            completed = []
                        staged_job = NeroStagedJob(
                            fast_tools, console.api.plan_stage, task=instructions, model=task_model, scene=scene,
                            revision=revision, asynchronous=console.schedule == "async", record=record,
                            check_operator=check_operator, publish=publish_plan, trace=trace, completed=completed,
                        )
                        result = staged_job.run()
                        on_event("plan", result)
                    elif fast_tools is not None:
                        fast_tools.run(task, check_operator, model=task_model, api=console.api)
                    else:
                        _, requests, _, stopped = execute_packing_job(
                            env, views, items, "codex", record, stage,
                            lambda item: stage(f"准备移动{ITEM_NAMES.get(item, item)}"),
                            state=packing, task=task, check_operator=check_operator, on_event=on_event,
                        )
                        if stopped and (not requests or requests[-1].get("reply", {}).get("reason") != stopped):
                            console.event("fault", stopped)
                except OperatorChange:
                    if staged_job is not None:
                        env.stop_arm()
                        trace("task_interrupted", reason="operator revision changed")
                    console.event("motion", "已结束上一条指令")
                except RuntimeError as error:
                    trace("execution_error", reason=str(error))
                    console.event("fault", str(error))
                finally:
                    if staged_job is not None:
                        completed = list(staged_job.completed)
                        staged_job = None
                        update_progress()
                        if console.trace_dir is not None:
                            filename = f"seed{console.seed}-{console.schedule}-{uuid4().hex[:8]}.json"
                            try:
                                write_json(console.trace_dir / filename, {
                                    "seed": console.seed, "model": task_model, "schedule": console.schedule,
                                    "instructions": instructions, "scene": scene, "revision": revision,
                                    "result": result, "benchmark": progress.snapshot(),
                                    "completed": completed, "events": events,
                                })
                            except OSError as error:
                                console.event("fault", f"阶段记录未保存 · {error}")
                    del packing.failures[:-10]
                    console.status("等待指令", False, revision=revision)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--port", type=int, default=8877)
    parser.add_argument("--tools", action="store_true", help="let the slow layer call motion tools directly")
    parser.add_argument("--model", help="select the slow model for --tools")
    parser.add_argument("--api", type=Path, nargs="?", const=Path(".env.local"), metavar="ENV_FILE",
                        help="use OpenAI Responses API with OPENAI_API_KEY from the environment or ENV_FILE")
    parser.add_argument("--staged", choices=("serial", "async"), help="prepare and verify one stage at a time")
    parser.add_argument("--trace-dir", type=Path, help="save staged run evidence as JSON")
    args = parser.parse_args()
    if args.staged and not (args.tools and args.api):
        parser.error("--staged requires --tools and --api")
    if args.trace_dir and not args.staged:
        parser.error("--trace-dir requires --staged")
    if args.trace_dir:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
    if not args.tools and (args.model or args.api):
        parser.error("--model and --api require --tools")
    model = args.model or configured_codex_model()
    api = None
    if args.api:
        key = load_api_key(args.api)
        if not key:
            parser.error("OPENAI_API_KEY is required for --api")
        model = model or PLANNER_MODELS[0]
        api = OpenAIPlanner(key)
    console = Console(args.seed, tool_mode=args.tools, model=model, api=api,
                      schedule=args.staged, trace_dir=args.trace_dir)
    with ThreadingHTTPServer(("127.0.0.1", args.port), request_handler(console)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print(f"NERO console at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            run_scene(console)
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
