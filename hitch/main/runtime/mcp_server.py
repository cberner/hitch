"""Host-local Hitch tool service. Each request reaches the currently serving revision."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import select
import socketserver
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, override

from django.conf import settings
from django.core import signing
from django.db import connections

from hitch.main.models import CodexInstance
from hitch.main.runtime import codex_tools, shared


def socket_path() -> Path:
    deployment = hashlib.sha256(os.fsencode(settings.BASE_DIR)).hexdigest()[:12]
    return Path(settings.HITCH_HOME_DIR).absolute() / "mcp" / f"{deployment}.sock"


def _signer() -> signing.Signer:
    return signing.Signer(salt=f"hitch.mcp.{settings.HITCH_HOST_ID}.{settings.BASE_DIR}")


@contextlib.contextmanager
def worker_session(instance: CodexInstance) -> Iterator[str]:
    """Keep the worker alive until handlers on every serving revision have drained."""
    directory = socket_path().parent
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as lease:
        path = Path(lease.name)
        try:
            yield _signer().sign_object([instance.pk, instance.thread_id, path.name])
        finally:
            # Unlink cancels reads and prevents new calls. Existing handlers
            # hold shared locks through mutations and delivery callbacks.
            path.unlink(missing_ok=True)
            fcntl.flock(lease, fcntl.LOCK_EX)


def worker_config() -> str:
    args = ["-I", "-S", str(Path(__file__).with_name("mcp_stdio.py")), str(socket_path())]
    return (
        f"mcp_servers.hitch={{command={json.dumps(sys.executable)},args={json.dumps(args)},"
        'env_vars=["HITCH_MCP_TOKEN"],required=true,tool_timeout_sec=600,default_tools_approval_mode="approve"}'
    )


def _failure(message: str) -> dict[str, Any]:
    return {"isError": True, "content": [{"type": "text", "text": message}]}


class _Handler(socketserver.StreamRequestHandler):
    @override
    def handle(self) -> None:
        self.connection.settimeout(15)
        try:
            request = json.loads(self.rfile.readline(4 * 1024 * 1024))
            instance_id, thread_id, lease_name = _signer().unsign_object(request["token"])
            if request["method"] == "tools/list":
                self._respond({"tools": codex_tools.mcp_tools()})
            elif request["method"] == "tools/call":
                self._call(request, instance_id, thread_id, socket_path().parent / lease_name)
        except (signing.BadSignature, KeyError, ValueError, TypeError, OSError):
            return
        finally:
            connections.close_all()

    def _call(self, request: dict[str, Any], instance_id: int, thread_id: str, path: Path) -> None:
        unavailable = _failure("Hitch tool unavailable outside the owning turn.")
        try:
            lease = path.open("rb")
        except FileNotFoundError:
            self._respond(unavailable)
            return
        with lease:
            fcntl.flock(lease, fcntl.LOCK_SH)

            def cancelled() -> bool:
                # Check after locking in case shutdown raced open().
                return not os.fstat(lease.fileno()).st_nlink or bool(select.select([self.connection], [], [], 0)[0])

            instance = shared.find(instance_id, thread_id)
            if (
                instance is None or instance.status not in CodexInstance.ACTIVE_STATUSES
                or instance.interrupt_requested_at is not None or request["thread"] != thread_id or cancelled()
            ):
                self._respond(unavailable)
                return
            callbacks: list[Callable[[], None]] = []
            context = codex_tools.worker_context(instance, cancelled, callbacks.append)
            result = codex_tools.mcp_call(request["name"], request["arguments"], context)
            if not cancelled() and self._respond(result):
                for callback in callbacks:
                    callback()

    def _respond(self, result: dict[str, Any]) -> bool:
        self.wfile.write(json.dumps(result).encode() + b"\n")
        # The adapter confirms it flushed the response before a PR observation
        # can advance the delivery cursor.
        return self.rfile.read(1) == b"1"


def start() -> socketserver.ThreadingUnixStreamServer:
    path = socket_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Replace the listener atomically, leaving any in-flight calls on their
    # original connection. Reconnecting workers need no new configuration.
    pending = path.with_suffix(f".{os.getpid()}")
    pending.unlink(missing_ok=True)
    server = socketserver.ThreadingUnixStreamServer(str(pending), _Handler)
    server.daemon_threads = True
    pending.chmod(0o600)
    pending.replace(path)
    threading.Thread(target=server.serve_forever, name="hitch-mcp", daemon=True).start()
    return server
