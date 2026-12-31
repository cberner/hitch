"""Isolated stdio MCP adapter launched by Codex. Keep this process free of Django state."""

import contextlib
import json
import os
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeGuard

_write_lock = threading.Lock()


def _valid_id(value: object) -> TypeGuard[int | str]:
    # Python treats boolean keys as the integers 0 and 1.
    return isinstance(value, int | str) and not isinstance(value, bool)


def _send(**message: Any) -> None:
    with _write_lock:
        print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)


class Adapter:
    def __init__(self, path: Path, token: str) -> None:
        self.path = path
        self.token = token
        self.pending: dict[int | str, socket.socket] = {}
        self.lock = threading.Lock()

    def watch(self) -> None:
        previous = None
        while True:
            try:
                current = self.path.stat().st_ino
                if previous is not None and previous != current:
                    _send(method="notifications/tools/list_changed")
                previous = current
            except OSError:
                pass
            time.sleep(2)

    def cancel(self, key: int | str) -> None:
        with self.lock:
            peer = self.pending.pop(key, None)
            if peer is not None:
                with contextlib.suppress(OSError):
                    peer.shutdown(socket.SHUT_RDWR)
                peer.close()

    def _complete(self, key: int | str, peer: socket.socket) -> bool:
        # A cancelled or completed ID may already belong to another request.
        with self.lock:
            if self.pending.get(key) is not peer:
                return False
            del self.pending[key]
            return True

    def forward(self, key: int | str, peer: socket.socket, request: dict[str, Any]) -> None:
        try:
            with peer:
                peer.settimeout(15)
                peer.connect(str(self.path))
                peer.sendall(json.dumps({**request, "token": self.token}).encode() + b"\n")
                # Codex owns the full tool deadline, including PR observation
                # and Auto-pull. Cancellation shuts down this socket.
                peer.settimeout(None)
                with peer.makefile("rb") as source:
                    result = json.loads(source.readline())
                if not self._complete(key, peer):
                    return
                _send(id=key, result=result)
                peer.sendall(b"1")
        except (OSError, ValueError):
            if self._complete(key, peer):
                _send(id=key, error={"code": -32603, "message": "Hitch unavailable. Check state before retrying."})

    def receive(self, pool: ThreadPoolExecutor, message: Any) -> None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            _send(id=None, error={"code": -32600, "message": "Invalid request"})
            return
        method, params = message.get("method"), message.get("params", {})
        key = message.get("id")
        if "id" not in message:
            if (
                method == "notifications/cancelled" and isinstance(params, dict)
                and _valid_id(target := params.get("requestId"))
            ):
                self.cancel(target)
            return
        if not _valid_id(key) or not isinstance(method, str):
            _send(id=None, error={"code": -32600, "message": "Invalid request"})
        elif not isinstance(params, dict):
            _send(id=key, error={"code": -32602, "message": "Expected object parameters"})
        elif method == "initialize":
            version = params.get("protocolVersion")
            if version not in ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"):
                version = "2025-11-25"
            _send(id=key, result={
                "protocolVersion": version, "capabilities": {"tools": {"listChanged": True}},
                "serverInfo": {"name": "hitch", "version": "1"},
            })
        elif method == "ping":
            _send(id=key, result={})
        elif method in ("tools/list", "tools/call"):
            meta = params.get("_meta") or {}
            if not isinstance(meta, dict) or (method == "tools/call" and not isinstance(params.get("name"), str)):
                _send(id=key, error={"code": -32602, "message": "Invalid tool parameters"})
                return
            with self.lock:
                if key in self.pending:
                    _send(id=key, error={"code": -32600, "message": "Duplicate request"})
                    return
                peer = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.pending[key] = peer
            pool.submit(self.forward, key, peer, {
                "method": method, "name": params.get("name"), "arguments": params.get("arguments", {}),
                "thread": meta.get("threadId"),
            })
        else:
            _send(id=key, error={"code": -32601, "message": "Method not found"})

    def run(self) -> None:
        threading.Thread(target=self.watch, daemon=True).start()
        with ThreadPoolExecutor(max_workers=8) as pool:
            try:
                for line in sys.stdin.buffer:
                    try:
                        self.receive(pool, json.loads(line))
                    except ValueError:
                        _send(id=None, error={"code": -32700, "message": "Parse error"})
            finally:
                for key in list(self.pending):
                    self.cancel(key)


if __name__ == "__main__":
    Adapter(Path(sys.argv[1]), os.environ.pop("HITCH_MCP_TOKEN")).run()
