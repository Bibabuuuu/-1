"""Expose one local, read-only packing preview to the Codex planning subprocess."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from uuid import uuid4


TOOL_NAME = "check_packing_ik"
SCHEMA_FILE = "packing-ik-tool.json"
QUERY_FILE = "packing-ik-query.json"
TOOL_TIMEOUT_S = 45


def write_json(path, payload):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    pending.replace(path)


class PackingIKTool:
    def __init__(self, input_schema, check):
        self.input_schema = input_schema
        self.check = check
        self.calls = []

    def configure(self, directory):
        self.directory = directory
        write_json(directory / SCHEMA_FILE, {
            "name": TOOL_NAME,
            "description": (
                "Check a candidate packing move against the latest NERO observations. Reports grasp and "
                "descent IK and descent-path preflight. Uses the same item, landing and approach fields as "
                "a plan move. This tool does not execute the move or advance the robot."
            ),
            "inputSchema": self.input_schema,
            "annotations": {"readOnlyHint": True},
        })
        args = ["-u", str(Path(__file__).resolve()), str(directory)]
        return ["-c", f"mcp_servers.rua_ik.command={json.dumps(sys.executable)}",
                "-c", f"mcp_servers.rua_ik.args={json.dumps(args)}",
                "-c", f"mcp_servers.rua_ik.tool_timeout_sec={TOOL_TIMEOUT_S}",
                "-c", 'mcp_servers.rua_ik.default_tools_approval_mode="approve"']

    def poll(self):
        path = self.directory / QUERY_FILE
        try:
            query = json.loads(path.read_text(encoding="utf-8"))
            path.unlink()
        except FileNotFoundError:
            return
        result = self.check(query["arguments"])
        self.calls.append({"arguments": query["arguments"], "result": result})
        reply_path = self.directory / f"packing-ik-reply-{query['id']}.json"
        write_json(reply_path, result)


def call_preview(directory, arguments):
    call_id = uuid4().hex
    write_json(directory / QUERY_FILE, {"id": call_id, "arguments": arguments})
    reply_path = directory / f"packing-ik-reply-{call_id}.json"
    deadline = time.monotonic() + TOOL_TIMEOUT_S - 1
    while time.monotonic() < deadline and directory.is_dir():
        try:
            reply = json.loads(reply_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            reply = None
        if reply is not None:
            reply_path.unlink(missing_ok=True)
            return reply
        time.sleep(.025)
    return {"feasible": False, "failure": "The local packing preview did not respond."}


def serve(directory):
    tool = json.loads((directory / SCHEMA_FILE).read_text(encoding="utf-8"))
    for line in sys.stdin.buffer:
        message = json.loads(line)
        if "id" not in message:
            continue
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        method = message["method"]
        params = message.get("params") or {}
        if method == "initialize":
            version = params.get("protocolVersion")
            supported = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
            reply["result"] = {"protocolVersion": version if version in supported else "2025-06-18",
                               "capabilities": {"tools": {}},
                               "serverInfo": {"name": "rua_ik", "version": "1.0.0"}}
        elif method == "tools/list":
            reply["result"] = {"tools": [tool]}
        elif method == "tools/call" and params.get("name") == TOOL_NAME:
            result = call_preview(directory, params.get("arguments", {}))
            reply["result"] = {"content": [{"type": "text", "text": json.dumps(result)}],
                               "structuredContent": result}
        elif method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": "Method not available"}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
