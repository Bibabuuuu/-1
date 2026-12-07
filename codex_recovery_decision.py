"""One high-level recovery decision using the existing Codex ChatGPT login."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request

import numpy as np
from PIL import Image

from panda_smoke import OPEN, hold

MODEL_TIMEOUT_S = 60
MODEL_TOOL_TIMEOUT_S = 150
DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["retry", "hold"]},
        "reason": {"type": "string"},
    },
    "required": ["decision", "reason"],
    "additionalProperties": False,
}


def configured_codex_model():
    """Read the global model the ephemeral Codex child would normally use."""
    try:
        import tomllib
    except ModuleNotFoundError:
        return None
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    try:
        with (home / "config.toml").open("rb") as config:
            model = tomllib.load(config).get("model")
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return model.strip() if isinstance(model, str) and model.strip() else None


def decision_schema(choices, fields=None):
    fields = fields or {}
    return {**DECISION_SCHEMA, "properties": {
        **DECISION_SCHEMA["properties"],
        "decision": {"type": "string", "enum": list(choices)},
        **fields,
    }, "required": [*DECISION_SCHEMA["required"], *fields]}


def codex_process_environment():
    child_env = os.environ.copy()
    child_env.pop("OPENAI_API_KEY", None)
    child_env.pop("CODEX_API_KEY", None)

    explicit = {key.lower() for key, value in child_env.items() if value}
    if "https_proxy" in explicit or "all_proxy" in explicit:
        return child_env, "process proxy"

    # The Windows desktop browser can use WinINET without setting shell variables.
    read_registry = getattr(urllib.request, "getproxies_registry", None)
    if read_registry is not None and not urllib.request.proxy_bypass("chatgpt.com"):
        configured = read_registry()
        https = configured.get("https") or configured.get("http")
        if https:
            child_env["HTTPS_PROXY"] = https
            if "http_proxy" not in explicit:
                child_env["HTTP_PROXY"] = configured.get("http") or https
            return child_env, "Windows system proxy"
    return child_env, "existing direct route"


class CodexRequest:
    """Run inference in a child process, optionally with a local planning tool."""

    def __init__(self, observation, frame, choices, instruction, *, response_fields=None, planning_tool=None,
                 model=None, limit_duration=True):
        self.choices = choices
        self.response_fields = response_fields or {}
        self.started = time.monotonic()
        self.process = None
        self.result = None
        self.directory = None
        self.route = None
        self.planning_tool = planning_tool
        self.timeout = None
        if limit_duration:
            self.timeout = MODEL_TIMEOUT_S if planning_tool is None else MODEL_TOOL_TIMEOUT_S
        cli = shutil.which("codex")
        if cli is None:
            self.cancel("Codex CLI is unavailable")
            return

        self.directory = tempfile.TemporaryDirectory(prefix="rua-recovery-decision-")
        request_dir = Path(self.directory.name)
        schema_file = request_dir / "schema.json"
        prompt_file = request_dir / "prompt.txt"
        self.reply_file = request_dir / "reply.json"
        frame_file = request_dir / "scene.png"
        self.events_file = request_dir / "events.jsonl"
        schema = decision_schema(choices, self.response_fields)
        try:
            schema_file.write_text(json.dumps(schema), encoding="utf-8")
            Image.fromarray(frame).save(frame_file)
            prompt = instruction + "\n" + json.dumps(observation)
            prompt_file.write_text(prompt, encoding="utf-8")
            tool_config = [] if planning_tool is None else planning_tool.configure(request_dir)
            command = [
                cli, "-a", "never", "exec", "--sandbox", "read-only", "--skip-git-repo-check",
                "--ephemeral", "-c", 'model_reasoning_effort="low"', "--json",
                *(["--model", model] if model else []), *tool_config,
                "--output-schema", str(schema_file), "--output-last-message", str(self.reply_file),
                "--image", str(frame_file), "--", "-",
            ]
            child_env, self.route = codex_process_environment()
            with (self.events_file.open("wb") as events, (request_dir / "stderr.log").open("wb") as errors,
                  prompt_file.open("rb") as prompt_input):
                self.started = time.monotonic()
                self.process = subprocess.Popen(
                    command, cwd=request_dir, env=child_env, stdin=prompt_input,
                    stdout=events, stderr=errors, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except OSError as error:
            self.cancel(f"Codex could not start ({type(error).__name__})")

    def cancel(self, reason):
        if self.result is not None:
            return self.result
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=5)
        self.result = {
            "decision": "hold",
            "reason": reason,
            "route": self.route,
            "wait_wall_s": round(time.monotonic() - self.started, 3),
            "codex_exit_code": None if self.process is None else self.process.returncode,
        }
        if self.planning_tool is not None:
            self.result[self.planning_tool.result_key] = self.planning_tool.calls
        return self.result

    def poll(self):
        if self.result is not None:
            return self.result
        if self.process.poll() is None:
            if self.timeout is not None and time.monotonic() - self.started >= self.timeout:
                return self.cancel("Codex decision timed out")
            if self.planning_tool is not None:
                self.planning_tool.poll()
            return None

        report = self.cancel("Codex returned no valid decision")
        if self.process.returncode != 0 or not self.reply_file.is_file():
            return report
        try:
            reply = json.loads(self.reply_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return report
        if (not isinstance(reply, dict) or reply.get("decision") not in self.choices
                or any(field not in reply for field in self.response_fields)):
            return report
        reason = reply.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return report
        report.update(decision=reply["decision"], reason=reason.strip())
        report.update({field: reply[field] for field in self.response_fields})
        for line in self.events_file.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
                report["usage"] = event["usage"]
        return report

    def close(self):
        try:
            self.cancel("decision superseded by executor")
        finally:
            if self.directory is not None:
                self.directory.cleanup()


def ask_codex(
    env, observation, frame, *, safe_work=None, observe_while_holding=None,
    choices=("retry", "hold"), task_prompt=None, on_hold_step=None,
):
    instruction = task_prompt or (
        "Make one recovery decision for a simulated Panda arm. Return retry only if the "
        "latest scene has a visible red cube at an in-bounds reachable-looking position. "
        "The executor will verify retreat, a fresh target and a collision preview before "
        "executing your proposal. Otherwise return hold. Explain the decision in "
        "one short sentence. Rely on the attached image and these executor observations. "
        "Use no tools. The local executor owns all motion commands."
    )
    site = env.robots[0].eef_site_id["right"]
    request = CodexRequest(observation, frame, choices, instruction)
    safe_work_steps = 0
    safe_work_overlapped = False
    observed_while_holding = 0
    peak_drift = 0.0

    try:
        report = request.poll()
        if safe_work is not None and report is None:
            before = env.timestep
            try:
                safe_work()
            except RuntimeError as error:
                request.cancel(f"safe recovery motion failed: {error}")
            safe_work_steps = env.timestep - before
            report = request.poll()
            safe_work_overlapped = safe_work_steps > 0 and report is None

        before_hold = env.timestep
        held_pose = env.sim.data.site_xpos[site].copy()
        next_tick = time.monotonic()
        while report is None:
            hold(env, OPEN, 1, after_step=on_hold_step)
            if observe_while_holding is not None and (env.timestep - before_hold) % 4 == 0:
                observed_while_holding += 1
                refusal = observe_while_holding()
                if refusal is not None:
                    request.cancel(refusal)
            drift = float(np.linalg.norm(env.sim.data.site_xpos[site] - held_pose))
            peak_drift = max(peak_drift, drift)
            next_tick = max(next_tick + env.control_timestep, time.monotonic())
            time.sleep(max(0.0, next_tick - time.monotonic()))
            report = request.poll()
        hold_steps = env.timestep - before_hold
    finally:
        request.close()

    return {**report,
        "safe_work_steps": safe_work_steps,
        "safe_work_overlapped": safe_work_overlapped,
        "hold_steps": hold_steps,
        "hold_sim_s": round(hold_steps * env.control_timestep, 3),
        "observation_checks_while_holding": observed_while_holding,
        "max_hold_drift_mm": round(peak_drift * 1000, 3),
    }
