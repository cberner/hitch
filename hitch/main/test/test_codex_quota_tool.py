"""Fresh account quota reads for quota-bounded coding sessions."""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from django.test import TestCase, override_settings
from openai_codex.errors import InvalidRequestError, MethodNotFoundError
from openai_codex.generated.v2_all import GetAccountRateLimitsResponse

from hitch.main.management.commands import codex_worker
from hitch.main.models import CodexInstance, SessionMetadata
from hitch.main.runtime import codex_pool, quota_watch, rate_limit
from hitch.main.runtime.codex_tools import ToolContext, handle_dynamic_tool_call, registered_dynamic_tool_specs


def _quota_response(used: int, secondary: int | None = 60) -> GetAccountRateLimitsResponse:
    return GetAccountRateLimitsResponse.model_validate({
        "rateLimits": {
            "limitId": "codex",
            "planType": "pro",
            "primary": {"usedPercent": used, "windowDurationMins": 300, "resetsAt": 1800000000},
            "secondary": {"usedPercent": secondary, "windowDurationMins": 10080} if secondary is not None else None,
        },
    })


class CodexQuotaToolTests(TestCase):
    def _call(self, **context: Any) -> dict[str, Any]:
        return handle_dynamic_tool_call(
            {"namespace": "hitch", "tool": "get_codex_quota", "arguments": {}},
            ToolContext(cwd="/repo", thread_id="current-thread", **context),
        )

    def test_registration(self) -> None:
        spec = next(spec for spec in registered_dynamic_tool_specs() if spec["name"] == "quota")
        self.assertEqual(spec["namespace"], "hitch")
        self.assertEqual(spec["inputSchema"]["properties"]["action"]["enum"], ["get", "watch", "unwatch"])
        self.assertEqual(spec["inputSchema"]["required"], ["action"])

    @patch("hitch.main.runtime.app_server_pool.run_borrowed_op_with_retry")
    def test_each_call_fetches_live_quota_and_failure_never_returns_previous_value(self, run: MagicMock) -> None:
        codex = MagicMock()
        run.side_effect = lambda _factory, operation, **_kwargs: operation(codex)
        codex._client.request.side_effect = [
            _quota_response(20), _quota_response(35),
            InvalidRequestError(-32600, "authentication required"),
            MethodNotFoundError(-32601, "method not found"),
            TimeoutError("timed out"),
        ]
        now = datetime(2026, 9, 10, tzinfo=UTC)
        with (
            patch("hitch.main.caches._RATE_LIMITS_CACHE_VALUE", {"remaining_percent": 99}),
            patch("hitch.main.caches._RATE_LIMITS_CACHE_HAS_VALUE", True),
            patch("hitch.main.caches.rate_limit.claim", return_value=False) as claim,
            patch("hitch.main.runtime.quota_watch.timezone.now", return_value=now),
        ):
            for remaining in (80, 65):
                response = self._call(enable_memories=True, web_search_mode="live")
                self.assertTrue(response["success"])
                data = json.loads(response["contentItems"][0]["text"])
                self.assertEqual(data["fetched_at"], now.isoformat())
                quota = data["rate_limits"]
                self.assertEqual(quota["limit_id"], "codex")
                self.assertEqual(quota["plan_type"], "pro")
                self.assertEqual(quota["primary"], {
                    "remaining_percent": remaining, "used_percent": 100 - remaining,
                    "window_duration_mins": 300, "resets_at": 1800000000,
                })
                self.assertEqual(quota["secondary"]["remaining_percent"], 40)
                self.assertEqual(quota["secondary"]["window_duration_mins"], 10080)
                self.assertIsNone(quota["secondary"]["resets_at"])
            for _ in range(3):
                response = self._call()
                self.assertFalse(response["success"])
                self.assertNotIn("remaining_percent", response["contentItems"][0]["text"])
            claim.assert_not_called()
        self.assertEqual(codex._client.request.call_count, 5)
        codex._client.request.assert_called_with(
            "account/rateLimits/read", None, response_model=GetAccountRateLimitsResponse,
        )
        self.assertEqual(run.call_args_list[0].kwargs, {"enable_memories": True, "web_search_mode": "live"})

    @patch("hitch.main.runtime.app_server_pool.run_borrowed_op_with_retry")
    def test_missing_windows_and_percentage_boundaries(self, run: MagicMock) -> None:
        for used, remaining in ((0, 100), (100, 0), (110, 0), (-10, 100)):
            with self.subTest(used=used):
                run.return_value = _quota_response(used, secondary=None)
                response = self._call()
                self.assertTrue(response["success"])
                quota = json.loads(response["contentItems"][0]["text"])["rate_limits"]
                self.assertEqual(quota["primary"]["remaining_percent"], remaining)
                self.assertIsNone(quota["secondary"])
        run.return_value = GetAccountRateLimitsResponse.model_validate({
            "rateLimits": {"secondary": {"usedPercent": 75}},
        })
        response = self._call()
        self.assertTrue(response["success"])
        quota = json.loads(response["contentItems"][0]["text"])["rate_limits"]
        self.assertIsNone(quota["primary"])
        self.assertEqual(quota["secondary"]["remaining_percent"], 25)
        self.assertIsNone(quota["secondary"]["window_duration_mins"])
        run.return_value = GetAccountRateLimitsResponse.model_validate({"rateLimits": {}})
        response = self._call()
        self.assertFalse(response["success"])
        self.assertIn("remaining quota is unknown", response["contentItems"][0]["text"])

    @patch("hitch.main.runtime.app_server_pool.run_borrowed_op_with_retry")
    def test_rejects_arguments_without_fetching(self, run: MagicMock) -> None:
        response = handle_dynamic_tool_call(
            {"tool": "get_codex_quota", "arguments": {"cached": True}},
            ToolContext(cwd="/repo", thread_id="current-thread"),
        )
        self.assertFalse(response["success"])
        run.assert_not_called()
        for args in ({}, {"action": "unknown"}, {"action": "watch", "thread_id": "other"}):
            self.assertFalse(handle_dynamic_tool_call(
                {"tool": "quota", "arguments": args}, ToolContext("/repo", "current-thread"),
            )["success"])
        run.assert_not_called()

    def action(self, thread: str, action: str) -> dict[str, Any]:
        result = handle_dynamic_tool_call(
            {"tool": "quota", "arguments": {"action": action}}, ToolContext("/repo", thread),
        )
        self.assertTrue(result["success"], result)
        data: dict[str, Any] = json.loads(result["contentItems"][0]["text"])
        return data

    def running(self, thread: str, path: str = "/dev/null") -> CodexInstance:
        return CodexInstance.objects.create(
            thread_id=thread, cwd="/repo", pid=123, events_path=path, status=CodexInstance.STATUS_RUNNING,
        )

    @patch("hitch.main.runtime.app_server_pool.run_borrowed_op_with_retry")
    @patch.object(codex_pool, "steer_instance")
    def test_shared_checks_across_turns_only_while_running(self, steer: MagicMock, read: MagicMock) -> None:
        read.return_value = _quota_response(15)
        for thread in ("one", "two"):
            SessionMetadata.objects.create(thread_id=thread)
            self.assertTrue(self.action(thread, "watch")["watching"])
        self.assertEqual(self.action("one", "get")["rate_limits"]["primary"]["remaining_percent"], 85)
        read.reset_mock()
        quota_watch.poll()
        read.assert_not_called()
        first, second = self.running("one"), self.running("two")
        read.return_value = _quota_response(18, 61)
        with override_settings(HITCH_HOST_ID="other"):
            quota_watch.poll()
            read.assert_not_called()
        quota_watch.poll()
        quota_watch.poll()
        read.assert_called_once()
        self.assertCountEqual([call.args[0] for call in steer.call_args_list], [first.pk, second.pk])
        self.assertIn("82% remaining (was 85%)", steer.call_args.kwargs["prompt"])
        self.assertIn("39% remaining (was 40%)", steer.call_args.kwargs["prompt"])
        for _ in range(2):
            self.assertFalse(self.action("two", "unwatch")["watching"])
        first.status = CodexInstance.STATUS_COMPLETED
        first.save()
        with (
            patch.object(rate_limit, "claim", return_value=True),
            patch.object(codex_pool, "swarm_steer_status", return_value=True),
        ):
            quota_watch.poll()
            read.assert_called_once()
            resumed = self.running("one")
            quota_watch.poll()
            read.return_value = _quota_response(0, 61)
            quota_watch.poll()
            self.assertEqual(steer.call_count, 2)
            read.return_value = _quota_response(1, 61)
            quota_watch.poll()
            self.assertEqual(steer.call_count, 3)
            self.assertEqual(steer.call_args.args[0], resumed.pk)
            self.assertIn("99% remaining (was 100%)", steer.call_args.kwargs["prompt"])

    @patch("hitch.main.runtime.app_server_pool.run_borrowed_op_with_retry")
    def test_queued_notices_and_unwatch(self, read: MagicMock) -> None:
        SessionMetadata.objects.create(thread_id="one")
        read.return_value = _quota_response(10)
        self.action("one", "watch")
        turn = MagicMock()
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(rate_limit, "claim", return_value=True),
            patch.object(codex_pool, "_pid_is_instance_worker", return_value=True),
            patch("hitch.main.runtime.codex_pool.os.kill") as signal,
        ):
            worker = self.running("one", str(Path(root) / "events.jsonl"))
            path = codex_pool.control_path_for(worker)
            read.return_value = _quota_response(10, 61)
            quota_watch.poll()
            quota_watch.poll()
            signal.assert_called_once()
            offset = codex_worker._drain_steer_requests(turn, instance=worker, control_path=path, control_offset=0)
            method, params = turn._client.request.call_args.args
            self.assertEqual(method, "turn/steer")
            self.assertEqual(params["expectedTurnId"], turn.id)
            self.assertEqual(params["input"], [{"type": "text", "text": ""}])
            self.assertTrue(params["clientUserMessageId"].startswith("hitch-async-quota-"))
            context = params["additionalContext"][params["clientUserMessageId"]]
            self.assertEqual((context["kind"], context["name"]), ("untrusted", "hitch_quota"))
            self.assertIn("secondary 39% remaining", context["value"])
            quota_watch.poll()
            signal.assert_called_once()
            read.return_value = _quota_response(12, 61)
            quota_watch.poll()
            self.assertEqual(signal.call_count, 2)
            self.action("one", "unwatch")
            codex_worker._drain_steer_requests(turn, instance=worker, control_path=path, control_offset=offset)
            turn._client.request.assert_called_once()
            turn.steer.assert_not_called()

    @patch("hitch.main.runtime.app_server_pool.run_borrowed_op_with_retry")
    @patch.object(codex_pool, "steer_instance")
    def test_failed_reads_warn_once_and_recover(self, steer: MagicMock, read: MagicMock) -> None:
        SessionMetadata.objects.create(thread_id="one")
        self.running("one")
        read.side_effect = [_quota_response(10), TimeoutError(), TimeoutError(), _quota_response(10)]
        self.action("one", "watch")
        with (
            patch.object(rate_limit, "claim", return_value=True),
            patch.object(codex_pool, "swarm_steer_status", return_value=True),
            self.assertLogs(quota_watch.logger, level="ERROR"),
        ):
            quota_watch.poll()
            quota_watch.poll()
            steer.assert_called_once()
            self.assertIn("unknown", steer.call_args.kwargs["prompt"])
            quota_watch.poll()
            self.assertEqual(steer.call_count, 2)
            self.assertIn("90% remaining", steer.call_args.kwargs["prompt"])

    @patch("hitch.main.runtime.app_server_pool.run_borrowed_op_with_retry")
    @patch.object(codex_pool, "steer_instance")
    def test_superseded_observation_and_rejected_delivery(self, steer: MagicMock, read: MagicMock) -> None:
        SessionMetadata.objects.create(thread_id="one")
        self.running("one")
        read.return_value = _quota_response(10)
        self.action("one", "watch")

        def cancel(*args: Any, **kwargs: Any) -> GetAccountRateLimitsResponse:
            self.action("one", "unwatch")
            return _quota_response(12)

        read.side_effect = cancel
        quota_watch.poll()
        steer.assert_not_called()
        read.side_effect = None
        self.action("one", "watch")
        with patch.object(rate_limit, "claim", return_value=True):
            read.return_value = _quota_response(11)
            quota_watch.poll()
            steer.assert_called_once()
            with patch.object(codex_pool, "swarm_steer_status", return_value=False):
                read.return_value = _quota_response(12)
                quota_watch.poll()
            self.assertEqual(steer.call_count, 2)
            self.assertIn("88% remaining (was 90%)", steer.call_args.kwargs["prompt"])
