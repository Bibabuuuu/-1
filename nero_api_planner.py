"""OpenAI Responses API for the NERO simulator's existing fast tools."""
from __future__ import annotations

from base64 import b64encode
from concurrent.futures import Future
from dataclasses import dataclass
from io import BytesIO
import json
import os
from threading import Thread
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

RESPONSES_URL = "https://api.openai.com/v1/responses"
NETWORK_TIMEOUT_S = 120


@dataclass(frozen=True)
class VisualToolResult:
    state: dict
    jpeg_frames: tuple[bytes, ...]


def image_input(frame):
    if not isinstance(frame, bytes):
        image = BytesIO()
        Image.fromarray(frame).save(image, "JPEG")
        frame = image.getvalue()
    return {"type": "input_image", "image_url": "data:image/jpeg;base64," + b64encode(frame).decode("ascii")}


def load_api_key(path):
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    try:
        with path.open(encoding="utf-8-sig") as file:
            for line in file:
                name, _, value = line.strip().removeprefix("export ").partition("=")
                if name.strip() == "OPENAI_API_KEY":
                    return value.strip().strip('"').strip("'") or None
    except FileNotFoundError:
        return None
    except OSError as error:
        raise RuntimeError("无法读取 OpenAI API 密钥文件") from error


class OpenAIPlanner:
    def __init__(self, api_key):
        self._api_key = api_key

    def list_model_ids(self):
        request = Request("https://api.openai.com/v1/models",
                          headers={"Authorization": "Bearer " + self._api_key})
        try:
            with urlopen(request, timeout=8) as response:
                return {entry["id"] for entry in json.load(response)["data"]}
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise RuntimeError("模型目录暂时不可用") from error

    def _post(self, body):
        request = Request(RESPONSES_URL, data=json.dumps(body, allow_nan=False).encode("utf-8"), headers={
            "Authorization": "Bearer " + self._api_key,
            "Content-Type": "application/json",
        })
        try:
            long_request = (body.get("reasoning", {}).get("effort") in ("xhigh", "max")
                            or body["model"].endswith("-pro"))
            with urlopen(request, timeout=600 if long_request else NETWORK_TIMEOUT_S) as response:
                return json.load(response)
        except HTTPError as error:
            try:
                code = json.load(error)["error"].get("code")
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                code = None
            known_codes = ("credit_balance_exhausted", "insufficient_quota", "rate_limit_exceeded",
                           "model_not_found", "invalid_api_key")
            detail = f" · {code}" if code in known_codes else ""
            raise RuntimeError(f"OpenAI API 返回 HTTP {error.code}{detail}") from None
        except (URLError, OSError, ValueError):
            raise RuntimeError("OpenAI API 连接超时、中断或未返回有效数据") from None

    def _response(self, body, check_operator):
        # The simulator owns all tools. A superseded network response never reaches them.
        pending = Future()

        def fetch():
            try:
                pending.set_result(self._post(body))
            except Exception as error:
                pending.set_exception(error)

        check_operator()
        Thread(target=fetch, daemon=True).start()
        while not pending.done():
            check_operator()
            time.sleep(.025)
        check_operator()
        return pending.result()

    @staticmethod
    def _body(task, frames, model, instructions, tools, schema, name, *, effort="low"):
        content = [{"type": "input_text", "text": task}, *(image_input(frame) for frame in frames)]
        return {
            "model": model, "instructions": instructions, "input": [{"role": "user", "content": content}],
            "store": False, "parallel_tool_calls": False,
            **({"reasoning": {"effort": effort}} if effort is not None else {}),
            "tools": [{"type": "function", "name": spec["name"], "description": spec["description"],
                       "parameters": spec["inputSchema"], "strict": False}
                      for spec, _ in tools.tools.values()] if tools is not None else [],
            "text": {"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}},
        }

    def _tool_loop(self, body, tools, receive, check, on_response):
        while True:
            check()
            response = receive(body)
            check()
            output = response.get("output") if isinstance(response, dict) else None
            if not isinstance(output, list) or response.get("status") != "completed":
                raise RuntimeError("OpenAI API 未完成本次响应")
            on_response(response)
            calls = [item for item in output if item["type"] == "function_call"]
            if not calls:
                reply_text = "".join(part["text"] for item in output if item["type"] == "message"
                                     for part in item["content"] if part["type"] == "output_text")
                try:
                    return json.loads(reply_text)
                except ValueError:
                    raise RuntimeError("OpenAI API 未返回有效的规划结果") from None

            if tools is None:
                raise RuntimeError("复盘响应包含工具调用")

            body["input"].extend(output)
            for call in calls:
                check()
                try:
                    arguments = json.loads(call["arguments"])
                except (TypeError, ValueError):
                    arguments = None
                result = tools.invoke(call["name"], arguments)
                if isinstance(result, VisualToolResult):
                    result = [{"type": "input_text",
                               "text": json.dumps(result.state, ensure_ascii=False, allow_nan=False)},
                              *(image_input(frame) for frame in result.jpeg_frames)]
                else:
                    result = json.dumps(result, ensure_ascii=False, allow_nan=False)
                body["input"].append({"type": "function_call_output", "call_id": call["call_id"],
                                      "output": result})

    def run(self, task, frame, choices, instructions, tools, check_operator, on_event, *, model):
        from codex_recovery_decision import decision_schema

        reply = self.run_tools(task, (frame,), instructions, tools, check_operator, on_event,
                               model=model, schema=decision_schema(choices), schema_name="nero_decision")
        if not isinstance(reply, dict) or reply.get("decision") not in choices or not reply.get("reason"):
            raise RuntimeError("OpenAI API 未返回有效的任务结束决定")
        return reply

    def run_tools(self, task, frames, instructions, tools, check_operator, on_event, *,
                  model, schema, schema_name="operator_decision", effort="low"):
        body = self._body(task, frames, model, instructions, tools, schema, schema_name, effort=effort)

        def on_response(response):
            model_name = response.get("model")
            if isinstance(model_name, str) and model_name:
                on_event("model", {"name": model_name})

        return self._tool_loop(body, tools, lambda payload: self._response(payload, check_operator),
                               check_operator, on_response)

    def plan_stage(self, context, images, tools, check_cancelled, *, model, instructions, schema, effort="low"):
        body = self._body(json.dumps(context, ensure_ascii=False, allow_nan=False), images, model,
                          instructions, tools, schema, "nero_stage", effort=effort)
        stats = {"model": model, "requests": 0, "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}

        def on_response(response):
            stats["model"] = response.get("model") or stats["model"]
            stats["requests"] += 1
            usage = response.get("usage") or {}
            for key in ("input_tokens", "output_tokens"):
                stats[key] += usage.get(key) or 0
            stats["cached_input_tokens"] += (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0

        proposal = self._tool_loop(body, tools, self._post, check_cancelled, on_response)
        return proposal, stats

    def review_run(self, context, images, *, model, instructions, schema, effort="low"):
        body = self._body(json.dumps(context, ensure_ascii=False, allow_nan=False), images, model,
                          instructions, None, schema, "robodojo_review", effort=effort)
        return self._tool_loop(body, None, self._post, lambda: None, lambda _: None)
