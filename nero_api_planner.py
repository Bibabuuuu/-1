"""OpenAI Responses API for the NERO simulator's existing fast tools."""
from __future__ import annotations

from base64 import b64encode
from concurrent.futures import Future
from io import BytesIO
import json
import os
from threading import Thread
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

from codex_recovery_decision import decision_schema


RESPONSES_URL = "https://api.openai.com/v1/responses"
NETWORK_TIMEOUT_S = 120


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

    def _post(self, body):
        request = Request(RESPONSES_URL, data=json.dumps(body, allow_nan=False).encode("utf-8"), headers={
            "Authorization": "Bearer " + self._api_key,
            "Content-Type": "application/json",
        })
        try:
            with urlopen(request, timeout=NETWORK_TIMEOUT_S) as response:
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

    def run(self, task, frame, choices, instructions, tools, check_operator, on_event, *, model):
        image = BytesIO()
        Image.fromarray(frame).save(image, "JPEG")
        input_items = [{"role": "user", "content": [
            {"type": "input_text", "text": task},
            {"type": "input_image", "image_url": "data:image/jpeg;base64," + b64encode(image.getvalue()).decode("ascii")},
        ]}]
        body = {
            "model": model, "instructions": instructions, "input": input_items, "store": False,
            "reasoning": {"effort": "low"}, "parallel_tool_calls": False,
            "tools": [{"type": "function", "name": spec["name"], "description": spec["description"],
                       "parameters": spec["inputSchema"], "strict": False} for spec, _ in tools.tools.values()],
            "text": {"format": {"type": "json_schema", "name": "nero_decision", "strict": True,
                                "schema": decision_schema(choices)}},
        }
        while True:
            response = self._response(body, check_operator)
            output = response.get("output") if isinstance(response, dict) else None
            if not isinstance(output, list) or response.get("status") != "completed":
                raise RuntimeError("OpenAI API 未完成本次响应")
            response_model = response.get("model")
            if isinstance(response_model, str) and response_model:
                on_event("model", {"name": response_model})
            calls = [item for item in output if item["type"] == "function_call"]
            if not calls:
                reply_text = "".join(part["text"] for item in output if item["type"] == "message"
                                     for part in item["content"] if part["type"] == "output_text")
                try:
                    reply = json.loads(reply_text)
                except ValueError:
                    raise RuntimeError("OpenAI API 未返回有效的任务结束决定") from None
                if not isinstance(reply, dict) or reply.get("decision") not in choices or not reply.get("reason"):
                    raise RuntimeError("OpenAI API 未返回有效的任务结束决定")
                return reply

            input_items.extend(output)
            for call in calls:
                check_operator()
                try:
                    arguments = json.loads(call["arguments"])
                except (TypeError, ValueError):
                    arguments = None
                result = tools.invoke(call["name"], arguments)
                input_items.append({"type": "function_call_output", "call_id": call["call_id"],
                                    "output": json.dumps(result, ensure_ascii=False, allow_nan=False)})
