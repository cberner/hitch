"""Exercise the same stdio adapter and socket used by detached Codex workers."""

import contextlib
import io
import json
import os
import select
import socket
import subprocess
import tempfile
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, override
from unittest.mock import MagicMock, patch

from django.test import TransactionTestCase, override_settings
from openai_codex import Codex, CodexConfig

from hitch.main.models import CodexInstance, SessionMetadata
from hitch.main.runtime import codex_tools, mcp_server, mcp_stdio


class McpTests(TransactionTestCase):
    @override
    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(override_settings(HITCH_HOME_DIR=root))
        self.home = root
        self.start_service()

    def start_service(self) -> None:
        service = mcp_server.start()
        self.addCleanup(service.server_close)
        self.addCleanup(service.shutdown)

    def test_stdio_recovers_from_bad_requests_and_negotiates_version(self) -> None:
        adapter = mcp_stdio.Adapter(self.home, "test")
        messages = [
            'invalid',
            '{}',
            '{"jsonrpc":"2.0","id":true,"method":"ping"}',
            '{"jsonrpc":"2.0","id":1,"method":"ping","params":[]}',
            '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{}}',
            '{"jsonrpc":"2.0","id":3,"method":"unknown"}',
            '{"jsonrpc":"2.0","id":4,"method":"initialize","params":{"protocolVersion":"future"}}',
            '{"jsonrpc":"2.0","method":"notifications/initialized"}',
            '{"jsonrpc":"2.0","id":"ready","method":"ping"}',
        ]
        with (
            io.TextIOWrapper(io.BytesIO("\n".join(messages).encode())) as stream,
            patch("sys.stdin", stream),
            contextlib.redirect_stdout(io.StringIO()) as output,
            patch.object(adapter, "watch"),
        ):
            adapter.run()
        replies = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([r["error"]["code"] for r in replies[:-2]], [
            -32700, -32600, -32600, -32602, -32602, -32601,
        ])
        self.assertEqual(replies[-2]["result"]["protocolVersion"], "2025-11-25")
        self.assertEqual(replies[-1], {"jsonrpc": "2.0", "id": "ready", "result": {}})

    def test_failed_call_is_not_replayed_after_reconnect(self) -> None:
        instance = CodexInstance.objects.create(thread_id="owner", status="running", pid=os.getpid())
        token = self.enterContext(mcp_server.worker_session(instance))
        adapter = mcp_stdio.Adapter(mcp_server.socket_path(), "invalid")
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "status", "_meta": {"threadId": "owner"}, "arguments": {"bullets": ["lost"]},
        }}
        with patch.object(mcp_stdio, "_send") as send, patch.object(codex_tools, "mcp_call") as call:
            with ThreadPoolExecutor() as pool:
                adapter.receive(pool, request)
            self.assertEqual(send.call_args.kwargs["error"]["code"], -32603)
            adapter.token = token
            with ThreadPoolExecutor() as pool:
                adapter.receive(pool, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            self.assertEqual(send.call_count, 2)
            self.assertEqual(send.call_args.kwargs["result"]["tools"], codex_tools.mcp_tools())
            call.assert_not_called()

    def test_cancelled_request_cannot_drop_a_reused_id(self) -> None:
        adapter = mcp_stdio.Adapter(self.home, "test")
        previous, replacement = socket.socketpair()
        with previous, replacement, ThreadPoolExecutor() as pool, patch.object(mcp_stdio, "_send") as send:
            adapter.pending[1] = previous
            cancel = {"jsonrpc": "2.0", "method": "notifications/cancelled"}
            adapter.receive(pool, {**cancel, "params": {"requestId": True}})
            self.assertIs(adapter.pending.get(1), previous)
            adapter.receive(pool, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            self.assertEqual(send.call_args.kwargs["error"]["code"], -32600)
            adapter.receive(pool, {**cancel, "params": {"requestId": 1}})
            self.assertNotIn(1, adapter.pending)
            adapter.pending[1] = replacement
            self.assertFalse(adapter._complete(1, previous))
            self.assertTrue(adapter._complete(1, replacement))

    def test_adapter_defers_full_watch_deadline_to_codex(self) -> None:
        config = tomllib.loads(mcp_server.worker_config())["mcp_servers"]["hitch"]
        # One observation (60s), Auto-pull (120s) and local Git checks.
        self.assertGreater(config["tool_timeout_sec"], 180)
        peer = MagicMock(spec=socket.socket)
        source = peer.makefile.return_value.__enter__.return_value

        def read_response() -> bytes:
            peer.settimeout.assert_called_with(None)
            return b'{"content": []}\n'

        source.readline.side_effect = read_response
        adapter = mcp_stdio.Adapter(self.home, "test")
        adapter.pending[1] = peer
        with patch.object(mcp_stdio, "_send") as send:
            adapter.forward(1, peer, {"method": "tools/call"})
        send.assert_called_once_with(id=1, result={"content": []})
        peer.sendall.assert_called_with(b"1")

    def test_shutdown_cancels_and_drains_calls_across_service_replacement(self) -> None:
        instance = CodexInstance.objects.create(thread_id="owner", status="running", pid=os.getpid())
        worker = self.enterContext(contextlib.ExitStack())
        token = worker.enter_context(mcp_server.worker_session(instance))
        started, cancelled, finish, delivered = (threading.Event() for _ in range(4))

        def watch(name: str, args: Any, context: codex_tools.ToolContext) -> dict[str, Any]:
            assert context.on_response_sent is not None
            context.on_response_sent(delivered.set)
            started.set()
            while not finish.wait(0.01):
                if context.cancel_requested():
                    cancelled.set()
                    finish.wait(5)  # Already-started Auto-pull still owns the checkout.
                    break
            return {"content": []}

        request = json.dumps({
            "method": "tools/call", "name": "pr", "arguments": {"action": "watch"},
            "token": token, "thread": instance.thread_id,
        }).encode() + b"\n"
        with patch.object(codex_tools, "mcp_call", side_effect=watch) as call, ThreadPoolExecutor() as pool:
            with socket.socket(socket.AF_UNIX) as peer:
                peer.connect(str(mcp_server.socket_path()))
                peer.sendall(request)
                try:
                    self.assertTrue(started.wait(3))
                    self.start_service()
                    shutdown = pool.submit(worker.close)
                    self.assertTrue(cancelled.wait(3))
                    self.assertFalse(shutdown.done())
                finally:
                    finish.set()
            shutdown.result(timeout=3)
            with socket.socket(socket.AF_UNIX) as late:
                late.settimeout(3)
                late.connect(str(mcp_server.socket_path()))
                late.sendall(request)
                self.assertTrue(json.loads(late.recv(1024))["isError"])
            call.assert_called_once()
            self.assertFalse(delivered.is_set())

    def test_stdio_upgrade_and_ownership(self) -> None:
        instance = CodexInstance.objects.create(thread_id="owner", status="running", pid=os.getpid())
        session = SessionMetadata.objects.create(thread_id=instance.thread_id)
        config = tomllib.loads(mcp_server.worker_config())["mcp_servers"]["hitch"]
        client = self.enterContext(subprocess.Popen(
            [config["command"], *config["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            env={"HITCH_MCP_TOKEN": self.enterContext(mcp_server.worker_session(instance))},
        ))
        assert client.stdin and client.stdout
        incoming, outgoing = client.stdout, client.stdin

        def request(method: str, **params: Any) -> dict[str, Any]:
            outgoing.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
            outgoing.flush()
            self.assertTrue(select.select([incoming], [], [], 8)[0], method)
            message: dict[str, Any] = json.loads(incoming.readline())
            return message

        hello = request("initialize", protocolVersion="2025-06-18")
        self.assertTrue(hello["result"]["capabilities"]["tools"]["listChanged"])
        self.assertEqual(request("ping")["result"], {})
        self.assertEqual(request("unknown")["error"]["code"], -32601)
        names = {t["name"] for t in request("tools/list")["result"]["tools"]}
        self.assertEqual(names, {"session", "status", "pr", "dm", "message_board", "quota", "tools"})

        def call(name: str, args: dict[str, Any], thread: str = "owner") -> dict[str, Any]:
            response = request("tools/call", name=name, arguments=args, _meta={"threadId": thread})
            result: dict[str, Any] = response["result"]
            return result

        self.assertTrue(call("status", {"bullets": ["wrong"]}, "child")["isError"])
        self.assertTrue(call("status", {"bullets": [" "]})["isError"])
        self.assertFalse(call("status", {"bullets": ["waiting"]})["isError"])
        session.refresh_from_db()
        self.assertEqual(session.status_bullets, ["waiting"])
        delivered = threading.Event()

        def upgraded(args: dict[str, Any], context: codex_tools.ToolContext) -> str:
            assert context.on_response_sent is not None
            context.on_response_sent(delivered.set)
            return context.thread_id

        new = codex_tools.HitchTool("hitch", "new", "new tool", {"type": "object"}, upgraded)
        with patch.dict(codex_tools._TOOLS, {("hitch", "new"): new}):
            self.start_service()
            self.assertTrue(select.select([incoming], [], [], 8)[0], "Missing MCP catalog change")
            self.assertEqual(json.loads(incoming.readline())["method"], "notifications/tools/list_changed")
            self.assertIn("new", [t["name"] for t in request("tools/list")["result"]["tools"]])
            self.assertIn("new tool", call("tools", {})["content"][0]["text"])
            result = call("tools", {"name": "new", "arguments": {}})
            self.assertEqual(result["content"][0]["text"], "owner")
            self.assertTrue(delivered.wait(3))
        self.assertTrue(call("tools", {"name": "watch_pr", "arguments": {}})["isError"])
        instance.status = "completed"
        instance.save()
        self.assertTrue(call("status", {"bullets": []})["isError"])

    def test_codex_resumes_legacy_thread_with_mcp(self) -> None:
        env = {"CODEX_HOME": str(self.home), "HOME": str(self.home)}
        with Codex(config=CodexConfig(env=env)) as creator:
            thread = creator._client.thread_start({
                "cwd": str(self.home), "dynamicTools": [{
                    "namespace": "hitch", "name": "session", "description": "legacy",
                    "inputSchema": {"type": "object", "properties": {}},
                }],
            }).thread
            creator._client.thread_set_name(thread.id, "Legacy session")
            creator._client.thread_read(thread.id, include_turns=True)
        instance = CodexInstance.objects.create(thread_id=thread.id, status="running", pid=os.getpid())
        metadata = SessionMetadata.objects.create(thread_id=thread.id)
        env["HITCH_MCP_TOKEN"] = self.enterContext(mcp_server.worker_session(instance))
        config = CodexConfig(env=env, config_overrides=(mcp_server.worker_config(),))
        with Codex(config=config) as worker:
            worker.thread_resume(thread.id)
            result = worker._client._request_raw("mcpServer/tool/call", {
                "threadId": thread.id, "server": "hitch", "tool": "status", "arguments": {"bullets": ["ready"]},
            })
            self.assertIn("Status updated", str(result))
        metadata.refresh_from_db()
        self.assertEqual(metadata.status_bullets, ["ready"])
