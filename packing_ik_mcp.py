"""Bridge Codex tool requests to the simulator process that owns the scene."""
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


class LocalPlanningTools:
    result_key = "tool_calls"

    def __init__(self, tools):
        self.tools = {spec["name"]: (spec, callback) for spec, callback in tools}
        self.calls = []

    def configure(self, directory):
        self.directory = directory
        write_json(directory / SCHEMA_FILE, [spec for spec, _ in self.tools.values()])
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
        except (FileNotFoundError, PermissionError):
            # A Windows share violation can occur just after the request is renamed into place.
            return
        name, arguments = query["name"], query["arguments"]
        reply_path = self.directory / f"packing-ik-reply-{query['id']}.json"
        write_json(reply_path, self.invoke(name, arguments))

    def invoke(self, name, arguments):
        if not isinstance(name, str) or name not in self.tools or not isinstance(arguments, dict):
            return {"ok": False, "failure": "Invalid tool name or arguments"}
        _, callback = self.tools[name]
        result = callback(arguments)
        self.calls.append({"tool": name, "arguments": arguments, "result": result})
        return result


class PackingIKTool(LocalPlanningTools):
    result_key = "ik_tool_calls"

    def __init__(self, input_schema, check):
        self.check = check
        super().__init__([({
            "name": TOOL_NAME,
            "description": (
                "Check a candidate packing move against the latest NERO observations. Reports grasp and "
                "descent IK and descent-path preflight. Uses the same item, landing and approach fields as "
                "a plan move. This tool does not execute the move or advance the robot."
            ),
            "inputSchema": input_schema,
            "annotations": {"readOnlyHint": True},
        }, check)])


def call_local_tool(directory, name, arguments):
    call_id = uuid4().hex
    write_json(directory / QUERY_FILE, {"id": call_id, "name": name, "arguments": arguments})
    reply_path = directory / f"packing-ik-reply-{call_id}.json"
    deadline = time.monotonic() + TOOL_TIMEOUT_S - 1
    while time.monotonic() < deadline and directory.is_dir():
        try:
            reply = json.loads(reply_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, PermissionError):
            reply = None
        if reply is not None:
            try:
                reply_path.unlink(missing_ok=True)
            except PermissionError:
                pass
            return reply
        time.sleep(.025)
    return {"feasible": False, "ok": False, "failure": "The simulator tool did not respond."}


def serve(directory):
    specs = json.loads((directory / SCHEMA_FILE).read_text(encoding="utf-8"))
    tool_names = {spec["name"] for spec in specs}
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
            reply["result"] = {"tools": specs}
        elif method == "tools/call" and params.get("name") in tool_names:
            result = call_local_tool(directory, params["name"], params.get("arguments", {}))
            reply["result"] = {"content": [{"type": "text", "text": json.dumps(result)}],
                               "structuredContent": result}
        elif method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": "Method not available"}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
