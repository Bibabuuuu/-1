"""Run the published MiBot policy against our installed RoboDojo simulator."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import secrets
import subprocess
import sys
import tarfile
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from nero_api_planner import RESPONSES_URL, load_api_key


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "pack-results" / "robodojo-official"
MIBOT_COMMIT = "5167d2dead6acb3fb20651b8789ac31103f8ac43"
KNOWLEDGE_SHA256 = "cfaaaabe5eb188f2aeb5056a066768f5fc852ebb918c0ba3e30c69c0e6337def"
REMOTE = '"$HOME/codex-work/rua-robodojo-official/mibot-reference"'
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes"]


def prepare(desktop, source, knowledge):
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != MIBOT_COMMIT:
        raise RuntimeError(f"Expected the published MiBot commit {MIBOT_COMMIT}")
    with knowledge.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    if digest != KNOWLEDGE_SHA256:
        raise RuntimeError("The MiBot packing archive does not match the verified release")

    with tempfile.TemporaryDirectory(prefix="mibot-reference-") as staging:
        stage = Path(staging)
        policy = stage / "Mibot_RUA"
        subprocess.run(
            [sys.executable, "-m", "submission.export", "policy", "--out", str(policy),
             "--knowledge", "submission/knowledge/eval.json", "--tag", "knowledge-eval"],
            cwd=source, check=True, stdout=subprocess.DEVNULL,
        )
        bundle = stage / "reference.tar.gz"
        runner = ROOT / "robodojo_policy" / "mibot_reference" / "run-desktop.sh"
        # Windows Git can check out shell scripts with CRLF.
        script = stage / "run-desktop.sh"
        script.write_bytes(runner.read_bytes().replace(b"\r\n", b"\n"))
        with tarfile.open(bundle, "w:gz") as archive:
            archive.add(policy, arcname=policy.name)
            archive.add(knowledge, arcname="pack_objects_into_box.tar.gz")
            archive.add(script, arcname=script.name)
        with bundle.open("rb") as stream:
            subprocess.run(
                [*SSH, desktop, f'mkdir -p {REMOTE} && tar -xzf - -C {REMOTE} && bash {REMOTE}/run-desktop.sh check'],
                stdin=stream, check=True,
            )


class Policy:
    """RoboDojo's handshake. MiBot supplies its own actions inside the evaluator."""

    def reset(self):
        return None


def responses_proxy(key, token):
    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, *_args):
            pass

        def do_POST(self):
            if self.path != "/v1/responses":
                self.send_error(404)
                return
            auth = self.headers.get("Authorization", "").encode("latin-1")
            if not hmac.compare_digest(auth, f"Bearer {token}".encode("ascii")):
                self.send_error(401)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= 64 * 1024 * 1024:
                self.send_error(413)
                return
            request = Request(
                RESPONSES_URL, data=self.rfile.read(size),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                method="POST",
            )
            try:
                reply = urlopen(request, timeout=610)
            except HTTPError as error:
                reply = error
            except (URLError, TimeoutError):
                self.send_error(502, "Could not reach the model endpoint")
                return
            with reply:
                body = reply.read().replace(key.encode("utf-8"), b"[redacted]")
                self.send_response(reply.code)
                self.send_header("Content-Type", reply.headers.get("Content-Type", "application/json"))
                if retry_after := reply.headers.get("Retry-After"):
                    self.send_header("Retry-After", retry_after)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


async def run(args, key):
    sys.path[:0] = [str(args.robodojo_root), str(args.robodojo_root / "XPolicyLab")]
    from XPolicyLab.client_server.ws.model_server import PolicyServer, PolicyServerConfig

    token = secrets.token_urlsafe(32)
    with responses_proxy(key, token) as proxy:
        worker = threading.Thread(target=proxy.serve_forever, daemon=True)
        worker.start()
        policy = PolicyServer(Policy(), PolicyServerConfig(host="127.0.0.1", port=0))
        process = None
        try:
            await policy.start()
            local_ws = urlsplit(policy.url).port
            process = await asyncio.create_subprocess_exec(
                *SSH, "-R", f"127.0.0.1:{args.policy_port}:127.0.0.1:{local_ws}",
                "-R", f"127.0.0.1:{args.api_port}:127.0.0.1:{proxy.server_port}",
                args.desktop, f"bash {REMOTE}/run-desktop.sh run {args.seed} {args.policy_port} {args.api_port}",
                stdin=asyncio.subprocess.PIPE,
            )
            await process.communicate((token + "\n").encode("ascii"))
            return process.returncode
        finally:
            if process is not None and process.returncode is None:
                process.terminate()
                await process.wait()
            await policy.stop()
            proxy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "run"))
    parser.add_argument("--desktop", default="desktop-tailscale")
    parser.add_argument("--source", type=Path, default=WORK / "upstream" / "Mibot-RUA-Preview")
    parser.add_argument("--knowledge", type=Path, default=WORK / "research-tracking" / "mibot-pack.tar.gz")
    parser.add_argument("--robodojo-root", type=Path, default=WORK / "upstream" / "RoboDojo")
    parser.add_argument("--api-key-file", type=Path, default=Path(".env.local"))
    parser.add_argument("--seed", type=int, choices=range(3), default=2)
    parser.add_argument("--policy-port", type=int, default=36170)
    parser.add_argument("--api-port", type=int, default=36171)
    args = parser.parse_args()
    if args.desktop.startswith("-"):
        parser.error("the desktop argument must be an SSH host alias")
    ports = {args.policy_port, args.api_port}
    if len(ports) != 2 or not all(0 < port <= 65535 for port in ports):
        parser.error("the policy and API ports must be distinct TCP ports")
    if args.mode == "prepare":
        prepare(args.desktop, args.source, args.knowledge)
    elif args.mode == "check":
        return subprocess.call([*SSH, args.desktop, f"bash {REMOTE}/run-desktop.sh check"])
    else:
        key = load_api_key(args.api_key_file)
        if not key:
            parser.error("Use the operator console's existing OpenAI API credential")
        return asyncio.run(run(args, key))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
