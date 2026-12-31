"""Session detail page, plan state, transcript trimming, and SSE stream tests."""


import json
import os
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from django.http import StreamingHttpResponse
from django.test import (
    SimpleTestCase,
    TestCase,
)
from django.urls import reverse
from openai_codex.errors import InternalRpcError, InvalidRequestError

from hitch.main.models import (
    ApprovalRequest,
    CodexInstance,
    SessionMetadata,
    SessionPullRequest,
)
from hitch.main.runtime import rollout as rollout_module
from hitch.main.runtime import streaming
from hitch.main.sessions import (
    entry_render,
    session_entry_display,
    session_pr_plan,
    session_resume,
    session_stage_refresh,
)
from hitch.main.sessions.pr_prompts import PR_PUBLISH_PROMPT
from hitch.main.test.support import (
    _rollout_line,
    _seed_cookies,
    _setup_codex,
)
from hitch.main.test.views_helpers import (
    _basic_session_rollout_lines,
    _cache_token_usage,
    _make_rollout,
    _session,
    _token_count_line,
    _write_codex_home_rollout,
)
from hitch.main.views import common as common_views


class SessionDetailFastPathTests(TestCase):
    @patch.object(common_views, "_SESSION_HISTORY_MIN_BYTES", 1)
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True)
    def test_watch_markers_render_as_tools_and_keep_the_active_turn_boundary(self, *_mocks: MagicMock) -> None:
        active = CodexInstance.objects.create(
            pid=os.getpid(), thread_id="watch", prompt="Private PR notice", agent_kind="pr_watch",
            status=CodexInstance.STATUS_RUNNING,
        )
        path = _make_rollout(self, [
            _rollout_line("event_msg", {"type": "user_message", "message": "[Hitch quota] pasted by user"}),
            *(_rollout_line("event_msg", {"type": "item_completed", "item": {
                "type": "UserMessage", "client_id": client_id, "content": [{"type": "text", "text": ""}],
            }}, timestamp=active.started_at.isoformat())
              for client_id in ("hitch-async-quota-123", f"hitch-async-pr-instance-{active.pk}")),
        ])
        SessionMetadata.objects.create(thread_id=active.thread_id, codex_path=str(path))
        self.assertEqual([e["text"] for e in rollout_module.conversation_entries(path)],
                         ["[Hitch quota] pasted by user"])
        url = reverse("session", args=[active.thread_id])
        for running in (True, False):
            if not running:
                active.status = CodexInstance.STATUS_COMPLETED
                active.save()
            for query in ({}, {"history": "all"}):
                response = self.client.get(url, query)
                self.assertContains(response, "[Hitch quota] pasted by user")
                self.assertContains(response, '<span class="role">User</span>', count=1)
                self.assertNotContains(response, "Private PR notice")
                self.assertContains(response, "Hitch Async Toolcall", count=1 if running else 2)
                self.assertContains(response, '<span class="detail">hitch.quota</span>')
                self.assertContains(response, '<span class="detail">hitch.pr</span>', count=0 if running else 1)

    @patch.object(common_views, "_SESSION_HISTORY_MIN_BYTES", 1)
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True)
    @patch("hitch.main.runtime.streaming._is_done", return_value=True)
    def test_long_active_turn_replays_only_newer_items_and_restores_questions(self, *_mocks: MagicMock) -> None:
        replies = [
            _rollout_line("event_msg", {"type": "item_completed", "item": {
                "type": "AgentMessage", "id": str(i), "phase": "commentary",
                "content": [{"type": "Text", "text": f"Reply {i}"}],
            }}) for i in range(4)
        ]
        path = _make_rollout(self, [
            _rollout_line("event_msg", {"type": "user_message", "message": "Keep going"}), *replies,
        ])
        log = path.with_name("events.jsonl")
        active = CodexInstance.objects.create(
            pid=os.getpid(), thread_id="paged-questions", prompt="Keep going",
            events_path=str(log), status=CodexInstance.STATUS_RUNNING,
        )
        CodexInstance.objects.filter(pk=active.pk).update(started_at=datetime(2025, 1, 5, tzinfo=UTC))
        SessionMetadata.objects.create(thread_id=active.thread_id, codex_path=str(path))

        def append(method: str, **payload: Any) -> None:
            with log.open("a") as f:
                f.write(json.dumps({"method": method, "payload": payload}) + "\n")

        append("item/started", item={"type": "userMessage", "clientId": f"hitch-instance-{active.pk}"})
        append("input/requested", id=1)
        append("input/requested", id=2)
        append("turn/plan/updated", plan=[])
        url = reverse("session", args=[active.thread_id])
        self.assertNotIn("transcript_after", self.client.get(url).context["stream_url"])
        for i in range(4):
            append("item/completed", item={"type": "agentMessage", "id": str(i), "text": f"Reply {i}"})
        single_page = self.client.get(url)
        self.assertFalse(single_page.context["history_next_url"])
        self.assertNotContains(single_page, "data-pending-user")
        self.assertContains(single_page, "Keep going", count=1)
        self.assertContains(single_page, "Agent (thinking)", count=4)
        self.assertContains(single_page, "Reply 3", count=1)
        append("input/resolved", id=1, response={"answers": {"choice": "Done"}})
        # A tool-only tail can fill whole rollout pages and push the shared
        # completion far behind the end of the much larger worker log.
        with path.open("a") as f:
            for _ in range(4):
                f.write("\n" + _rollout_line("response_item", {"type": "function_call_output", "output": "tool"}))
        append("item/commandExecution/outputDelta", delta="x" * (2 * 1024 * 1024))
        with patch.object(rollout_module, "_HISTORY_SCAN_MAX_RECORDS", 2):
            page = self.client.get(url)
            self.assertContains(page, "Reply 3")
            self.assertNotContains(page, "Reply 0")
            self.assertNotContains(page, "data-pending-user")
            self.assertContains(self.client.get(page.context["history_next_url"]), "Reply 0")
        append("item/completed", item={"type": "agentMessage", "id": "4", "text": "New reply"})

        def replay(response: Any) -> list[dict[str, Any]]:
            stream = self.client.get(response.context["stream_url"])
            assert isinstance(stream, StreamingHttpResponse)
            return [json.loads(frame[6:]) for frame in stream.streaming_content if frame.startswith(b"data: ")]

        events = replay(page)
        self.assertEqual(replay(single_page), events)
        self.assertEqual([event["method"] for event in events], [
            "input/requested", "turn/plan/updated", "input/resolved", "item/completed",
        ])
        self.assertEqual(events[0]["payload"], {"id": 2})
        self.assertEqual(events[-1]["payload"]["item"]["text"], "New reply")
        append("input/resolved", id=2, cancelled=True)
        self.assertEqual([event["method"] for event in replay(page)], [
            "turn/plan/updated", "input/resolved", "item/completed", "input/resolved",
        ])
        full_page = self.client.get(url, {"history": "all"})
        self.assertNotContains(full_page, "Reply 0")
        full = replay(full_page)
        self.assertEqual(full[4]["payload"]["item"]["text"], "Reply 0")
        self.assertEqual(full[1]["payload"]["resolution"]["id"], 1)
        self.assertTrue(full[2]["payload"]["resolution"]["cancelled"])

    @patch("hitch.main.caches._start_models_refresh_thread")
    def test_completed_session_keeps_mcp_approval_history_without_worker_events(self, _refresh: MagicMock) -> None:
        path = _make_rollout(self, _basic_session_rollout_lines("Open a PR", "Done"))
        SessionMetadata.objects.create(thread_id="saved-approval", codex_path=str(path))
        instance = CodexInstance.objects.create(
            pid=12345, thread_id="saved-approval", status=CodexInstance.STATUS_COMPLETED,
            events_path="/missing/events.jsonl",
        )
        for decision in ("accept", "decline", ""):
            ApprovalRequest.objects.create(
                instance=instance, method="mcpServer/elicitation/request", decision=decision,
                params={"serverName": "GitHub", "message": "Allow tool?", "_meta": {
                    "tool_title": "Create pull request", "tool_params": {"title": "<script>unsafe</script>"},
                }},
            )
        other = CodexInstance.objects.create(
            pid=12346, thread_id="other-session", status=CodexInstance.STATUS_COMPLETED,
        )
        ApprovalRequest.objects.create(instance=other, method="mcpServer/elicitation/request", decision="cancel")
        for query in ({}, {"history": "all"}):
            response = self.client.get(reverse("session", args=[instance.thread_id]), query)
            self.assertContains(response, 'data-saved-approval-id="', count=2)
            self.assertContains(response, "Create pull request")
            self.assertContains(response, "Decision: accept")
            self.assertContains(response, "Decision: decline")
            self.assertNotContains(response, "Decision: cancel")
            self.assertNotContains(response, "<script>unsafe</script>")
            self.assertContains(response, "&lt;script&gt;unsafe&lt;/script&gt;")
            self.assertFalse(response.context["active_worker"])

    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True)
    @patch("hitch.main.views.common.Codex")
    def test_pending_mcp_approvals_load_without_events(self, mock_codex: MagicMock, *_mocks: MagicMock) -> None:
        path = _make_rollout(self, _basic_session_rollout_lines("Open a PR", "Preparing"))
        client = _setup_codex(mock_codex)
        client._client.thread_read.return_value = SimpleNamespace(thread=_session("pending-mcp", path=str(path)))
        SessionMetadata.objects.create(thread_id="pending-mcp", codex_path=str(path))
        instance = CodexInstance.objects.create(
            pid=os.getpid(), thread_id="pending-mcp", status=CodexInstance.STATUS_RUNNING,
            events_path="/missing/events.jsonl",
        )
        pending = ApprovalRequest.objects.create(
            instance=instance, method="mcpServer/elicitation/request",
            params={"message": "Allow <tool>?", "_meta": {"tool_params": {"title": "</script>"}}},
        )
        ApprovalRequest.objects.bulk_create([
            ApprovalRequest(instance=instance, method=pending.method, decision="accept") for _ in range(101)
        ])
        for status, thread_id in ((CodexInstance.STATUS_COMPLETED, instance.thread_id),
                                  (CodexInstance.STATUS_RUNNING, "other-session")):
            other = CodexInstance.objects.create(pid=os.getpid(), thread_id=thread_id, status=status)
            ApprovalRequest.objects.create(instance=other, method=pending.method)
        url = reverse("session", args=[instance.thread_id])
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["pending_mcp_approvals"], [
            {"id": pending.pk, "method": pending.method, "params": pending.params},
        ])
        self.assertEqual(len(response.context["mcp_approval_history"]), 100)
        self.assertContains(response, r"\u003C/script\u003E")
        answer = self.client.post(reverse("resolve_approval", args=[pending.pk]), {"decision": "accept"})
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(self.client.get(url).context["pending_mcp_approvals"], [])

    @patch.object(common_views, "_SESSION_HISTORY_MIN_BYTES", 1)
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True)
    @patch("hitch.main.views.common._active_stream_owns_turn", return_value=True)
    def test_oversized_image_snapshot_is_owned_by_active_stream(self, *_mocks: MagicMock) -> None:
        active = CodexInstance.objects.create(
            pid=os.getpid(),
            thread_id="active-image-snapshot",
            cwd="/repo",
            prompt="",
            input_image_paths=["/private/image.png"],
            status=CodexInstance.STATUS_RUNNING,
        )
        active.started_at = datetime(2025, 1, 5, 12, 0, 0, 500000, tzinfo=UTC)
        active.save(update_fields=["started_at"])
        lines = [
            _rollout_line(
                "event_msg",
                {
                    "type": "item_completed",
                    "item": {
                        "type": "UserMessage",
                        "client_id": client_id,
                        "content": [{"type": "image", "url": "data:image/png;base64," + "a" * 70000}],
                    },
                },
                timestamp=active.started_at.isoformat(),
            )
            for client_id in ("another-client", f"hitch-instance-{active.pk}")
        ]
        lines.append(
            _rollout_line(
                "event_msg",
                {
                    "type": "item_completed",
                    "item": {
                        "type": "AgentMessage",
                        "content": [{"type": "Text", "text": "Active reply"}],
                    },
                },
            )
        )
        path = _make_rollout(self, lines)
        SessionMetadata.objects.create(thread_id=active.thread_id, codex_path=str(path))

        for query in ({}, {"history": "all"}):
            with self.subTest(query=query):
                response = self.client.get(reverse("session", args=[active.thread_id]), query)
                self.assertContains(response, "data-live-root")
                self.assertNotContains(response, "Active reply")
                self.assertTrue(response.context["show_active_worker_transcript"])
                self.assertEqual(len(response.context["entries"]), 1)
                self.assertFalse(response.context["entries"][0]["_hitch_active_user"])

    @patch.object(common_views, "_SESSION_HISTORY_MIN_BYTES", 1)
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_completed_messages_in_preview_older_page_and_full_history(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        lines: list[str] = []
        for index in range(45):
            for role, text in (("User", f"Prompt {index}"), ("Agent", "Same reply")):
                payload: dict[str, Any] = {
                    "type": "item_completed",
                    "item": {
                        "type": f"{role}Message",
                        "content": [{"type": "text" if role == "User" else "Text", "text": text}],
                        "phase": "final_answer",
                    },
                }
                if index < 10:
                    payload = {"type": f"{role.lower()}_message", "message": text, "phase": "final_answer"}
                lines.append(_rollout_line("event_msg", payload))
                lines.append(
                    _rollout_line(
                        "response_item",
                        {
                            "type": "message",
                            "role": "user" if role == "User" else "assistant",
                            "content": [{"type": "output_text", "text": text}],
                            "phase": "final_answer",
                        },
                    )
                )
        path = _make_rollout(self, lines)
        metadata = SessionMetadata.objects.create(thread_id="completed-messages", codex_path=str(path))
        url = reverse("session", args=[metadata.thread_id])
        response = self.client.get(url)
        older = self.client.get(response.context["history_next_url"])
        full = self.client.get(url, {"history": "all"})

        self.assertContains(response, "Prompt 44")
        self.assertNotContains(response, "Prompt 0")
        self.assertNotContains(response, "No messages in this session yet.")
        self.assertContains(older, "Prompt 24")
        self.assertContains(full, "Prompt 0")
        self.assertEqual(
            [entry["text"] for entry in full.context["entries"]],
            [text for index in range(45) for text in (f"Prompt {index}", "Same reply")],
        )
        mock_codex.assert_not_called()


    @patch.object(common_views, "_SESSION_HISTORY_MIN_BYTES", 1)
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_large_session_without_metadata_uses_discovered_rollout_preview(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        session_id = "untracked-paged-session"
        lines: list[str] = []
        for index in range(45):
            if index == 44:
                lines.append(
                    _rollout_line(
                        "turn_context",
                        {"collaboration_mode": {"mode": "plan"}},
                    )
                )
            lines.extend(
                [
                    _rollout_line(
                        "event_msg",
                        {"type": "user_message", "message": f"Prompt {index}"},
                    ),
                    _rollout_line(
                        "event_msg",
                        {"type": "agent_message", "message": f"Answer {index}"},
                    ),
                ]
            )
        with tempfile.TemporaryDirectory() as codex_home:
            active_path = _write_codex_home_rollout(codex_home, session_id, lines)
            archived_path = Path(codex_home) / "archived_sessions" / active_path.name
            archived_path.parent.mkdir(parents=True)
            active_path.replace(archived_path)
            _cache_token_usage(
                session_id,
                input_tokens=100,
                cached_input_tokens=20,
                output_tokens=30,
                total_tokens=130,
                path=archived_path,
            )
            with (
                patch.dict(os.environ, {"CODEX_HOME": codex_home}),
                patch(
                    "hitch.main.runtime.rollout._load_rollout_lines",
                    wraps=rollout_module._load_rollout_lines,
                ) as load_rollout_lines,
            ):
                response = self.client.get(
                    reverse("session", kwargs={"session_id": session_id})
                )
                older = self.client.get(response.context["history_next_url"])
                self.assertEqual(load_rollout_lines.call_count, 0)
                full = self.client.get(
                    reverse("session", kwargs={"session_id": session_id}),
                    {"history": "all"},
                )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Prompt 44")
        self.assertNotContains(response, "Prompt 0")
        self.assertContains(response, "data-history-all")
        self.assertTrue(response.context["default_plan_mode"])
        self.assertContains(response, "data-next-message-value>medium</span>")
        self.assertEqual(
            response.context["token_usage"],
            {"input": "80", "cached": "20", "output": "30"},
        )
        self.assertEqual(older.status_code, 200)
        self.assertContains(older, "Prompt 24")
        self.assertEqual(full.status_code, 200)
        self.assertContains(full, "Prompt 0")
        self.assertGreater(load_rollout_lines.call_count, 0)
        self.assertFalse(SessionMetadata.objects.filter(thread_id=session_id).exists())
        mock_codex.assert_not_called()

    @patch.object(rollout_module, "_HISTORY_SCAN_MAX_RECORDS", 2)
    @patch.object(common_views, "_SESSION_HISTORY_MIN_BYTES", 1)
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_large_active_session_keeps_rollout_when_stream_never_claimed_turn(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        active_started = datetime(2025, 1, 5, 12, tzinfo=UTC)
        lines = [
            _rollout_line(
                "event_msg",
                {"type": "user_message", "message": "Queued active prompt"},
                timestamp="2025-01-05T12:00:01Z",
            ),
            *[
                _rollout_line(
                    "event_msg",
                    {
                        "type": "agent_message",
                        "message": f"Persisted active reply {index}",
                    },
                    timestamp=f"2025-01-05T12:00:0{index + 2}Z",
                )
                for index in range(4)
            ],
        ]
        rollout_path = _make_rollout(self, lines)
        events_path = rollout_path.with_name("events.jsonl")
        events_path.write_text(
            "\n".join(
                json.dumps(event)
                for event in (
                    {
                        "method": "thread/goal/updated",
                        "payload": {"goal": {"objective": "Keep proving"}},
                    },
                    {
                        "method": "turn/plan/updated",
                        "payload": {"steps": [{"step": "Check the ledger"}]},
                    },
                    {
                        "method": "approval/requested",
                        "payload": {"id": 17, "method": "requestApproval"},
                    },
                    {
                        "method": "input/requested",
                        "payload": {"id": 23, "method": "requestUserInput"},
                    },
                )
            )
            + "\n",
            encoding="utf-8",
        )
        SessionMetadata.objects.create(
            thread_id="paged-unclaimed-active",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_name="Paged unclaimed active",
            codex_created_at=active_started,
            codex_updated_at=active_started,
        )
        active = CodexInstance.objects.create(
            pid=os.getpid(),
            thread_id="paged-unclaimed-active",
            cwd="/repo",
            prompt="Queued active prompt",
            events_path=str(events_path),
            status=CodexInstance.STATUS_RUNNING,
        )
        CodexInstance.objects.filter(pk=active.pk).update(started_at=active_started)

        with patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True):
            response = self.client.get(
                reverse(
                    "session", kwargs={"session_id": "paged-unclaimed-active"}
                )
            )
            full = self.client.get(
                reverse(
                    "session", kwargs={"session_id": "paged-unclaimed-active"}
                ),
                {"history": "all"},
            )
            rollout_next_url = response.context["history_next_url"]
            with patch(
                "hitch.main.views.session_detail._active_stream_owns_turn",
                return_value=True,
            ) as fragment_owner:
                rollout_older = self.client.get(rollout_next_url)
            with patch(
                "hitch.main.views.common._active_stream_owns_turn",
                return_value=True,
            ):
                stream_response = self.client.get(
                    reverse(
                        "session", kwargs={"session_id": "paged-unclaimed-active"}
                    )
                )
            stream_next_url = stream_response.context["history_next_url"]
            with patch(
                "hitch.main.views.session_detail._active_stream_owns_turn",
                return_value=False,
            ) as stream_fragment_owner:
                stream_older = self.client.get(stream_next_url)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Persisted active reply 3")
        self.assertTrue(response.context["entries"])
        self.assertEqual(response.context["pending_user_prompt"], "")
        self.assertNotContains(response, "Queued active prompt")
        self.assertFalse(response.context["show_active_worker_transcript"])
        self.assertContains(response, 'data-hide-transcript="true"')
        self.assertNotIn("transcript_after", response.context["stream_url"])
        self.assertIn("transcript_owner=rollout", rollout_next_url)
        self.assertEqual(rollout_older.status_code, 200)
        self.assertContains(rollout_older, "Persisted active reply 1")
        self.assertIn(
            "transcript_owner=rollout", rollout_older.context["history_next_url"]
        )
        fragment_owner.assert_not_called()
        self.assertIn("transcript_owner=stream", stream_next_url)
        self.assertEqual(stream_older.status_code, 200)
        self.assertNotContains(stream_older, "Persisted active reply 1")
        stream_fragment_owner.assert_not_called()
        self.assertEqual(full.status_code, 200)
        self.assertContains(full, "Queued active prompt")
        self.assertContains(full, "Persisted active reply 3")
        self.assertEqual(full.context["pending_user_prompt"], "")
        self.assertFalse(full.context["show_active_worker_transcript"])
        self.assertContains(full, 'data-hide-transcript="true"')
        self.assertNotIn("transcript_after", full.context["stream_url"])

        with patch("hitch.main.runtime.streaming._is_done", return_value=True):
            stream_body = b"".join(streaming.stream_for_instance(active))
        self.assertIn(b"thread/goal/updated", stream_body)
        self.assertIn(b"turn/plan/updated", stream_body)
        self.assertIn(b"approval/requested", stream_body)
        self.assertIn(b"input/requested", stream_body)
        mock_codex.assert_not_called()

    @patch.object(rollout_module, "_HISTORY_SCAN_MAX_BYTES", 64)
    @patch.object(common_views, "_SESSION_HISTORY_MIN_BYTES", 1)
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_empty_initial_preview_keeps_history_loader(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        rollout_path = _make_rollout(
            self,
            [
                _rollout_line(
                    "event_msg",
                    {"type": "user_message", "message": "Old prompt"},
                ),
                _rollout_line(
                    "event_msg",
                    {"type": "agent_message", "message": "Old answer"},
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "function_call_output",
                        "call_id": "call-1",
                        "output": "tool output",
                    },
                ),
            ],
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        SessionMetadata.objects.create(
            thread_id="empty-preview",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_name="Empty preview",
            codex_created_at=now,
            codex_updated_at=now,
        )

        response = self.client.get(
            reverse("session", kwargs={"session_id": "empty-preview"})
        )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context["entries"])
        self.assertContains(response, "data-history-loader")
        script = self.client.get(reverse("session_asset", args=["session.js"]))
        self.assertContains(
            script,
            "const loadEarlierHistory = async (emptyPageBudget = 1) => {",
        )
        self.assertContains(
            script,
            "await loadEarlierHistory(emptyPageBudget - 1);",
        )
        next_url = response.context["history_next_url"]
        for _ in range(10):
            older = self.client.get(next_url)
            self.assertEqual(older.status_code, 200)
            if b"Old answer" in older.content:
                break
            next_url = older.context["history_next_url"]
        self.assertContains(older, "Old answer")
        mock_codex.assert_not_called()


    @patch.object(common_views, "_SESSION_HISTORY_MESSAGE_TARGET", 2)
    @patch.object(common_views, "_SESSION_HISTORY_MIN_BYTES", 1)
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_history_pages_keep_one_explicit_final_for_a_split_turn(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        rollout_path = _make_rollout(
            self,
            [
                _rollout_line(
                    "event_msg",
                    {"type": "user_message", "message": "Prompt"},
                ),
                _rollout_line(
                    "event_msg",
                    {
                        "type": "agent_message",
                        "message": "Canonical final",
                        "phase": "final_answer",
                    },
                ),
                _rollout_line(
                    "event_msg",
                    {"type": "agent_message", "message": "Postscript 0"},
                ),
                _rollout_line(
                    "event_msg",
                    {"type": "agent_message", "message": "Postscript 1"},
                ),
            ],
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        SessionMetadata.objects.create(
            thread_id="split-explicit-final",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_name="Split explicit final",
            codex_created_at=now,
            codex_updated_at=now,
            derived_stage="implementation",
            derived_stage_source_mtime_ns=rollout_path.stat().st_mtime_ns,
        )

        self.client.post(
            reverse("set_session_approval_mode", args=["split-explicit-final"]),
            {"approval_mode": ""},
        )

        response = self.client.get(
            reverse("session", kwargs={"session_id": "split-explicit-final"})
        )
        older = self.client.get(response.context["history_next_url"])

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '<span class="stage-badge" data-tone="active">Implementation</span>')
        self.assertEqual(
            [entry["kind"] for entry in response.context["entries"]],
            ["thinking", "thinking"],
        )
        self.assertNotContains(response, '<span class="role">Agent</span>')
        self.assertEqual(older.status_code, 200)
        self.assertContains(older, '<span class="role">Agent</span>')
        self.assertContains(older, "Canonical final")
        mock_codex.assert_not_called()
        for key, stamp in (
            ("implementation", rollout_path.stat().st_mtime_ns), ("", 0), ("plan", 1),
            ("done_closed", rollout_path.stat().st_mtime_ns),
        ):
            with self.subTest(cached_stage=key):
                SessionMetadata.objects.filter(thread_id="split-explicit-final").update(
                    derived_stage=key, derived_stage_source_mtime_ns=stamp,
                )
                rows: list[dict[str, Any]] = [{
                    "id": "split-explicit-final", "codex_path": str(rollout_path),
                    "stage_cache_key": key, "stage_cache_mtime_ns": stamp,
                }]
                with patch(
                    "hitch.main.runtime.rollout.session_stage_data", wraps=rollout_module.session_stage_data,
                ) as stage_read:
                    response = self.client.get(reverse("session", args=["split-explicit-final"]))
                    session_stage_refresh._attach_session_stage_context(rows)
                self.assertEqual(response.context["session_stage"]["key"], "implementation")
                self.assertEqual(rows[0]["stage"]["key"], "implementation")
                if key == "implementation":
                    stage_read.assert_not_called()
                else:
                    stage_read.assert_called_once()



    @patch("hitch.main.worktrees.discover_managed_worktrees")
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_session_detail_next_message_config_uses_managed_worktree_sandbox(
        self,
        mock_codex: MagicMock,
        _start_models_refresh: MagicMock,
        mock_managed_worktrees: MagicMock,
    ) -> None:
        worktree = "/repo-worktree"
        rollout_path = _make_rollout(
            self,
            _basic_session_rollout_lines("Edit the app", "Done."),
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        SessionMetadata.objects.create(
            thread_id="managed",
            cwd=worktree,
            codex_path=str(rollout_path),
            codex_name="Managed session",
            codex_preview="Edit the app",
            codex_created_at=now,
            codex_updated_at=now,
        )
        CodexInstance.objects.create(
            pid=1,
            thread_id="managed",
            cwd=worktree,
            prompt="done",
            developer_instructions="Personal and project guidance",
            hitch_extra_instructions="Recorded Hitch guidance <script>alert(1)</script>",
            events_path="/tmp/events.jsonl",
            status=CodexInstance.STATUS_COMPLETED,
        )
        mock_managed_worktrees.return_value = [Path(worktree)]

        response = self.client.get(reverse("session", kwargs={"session_id": "managed"}))

        self.assertEqual(response.status_code, 200)
        config = {
            item["label"]: item["value"]
            for item in response.context["next_message_config"]
        }
        self.assertEqual(config["sandbox"], "Workspace write")
        self.assertContains(response, "Instructions for the latest turn")
        self.assertContains(response, "Personal and project guidance")
        self.assertContains(response, "Recorded Hitch guidance &lt;script&gt;")
        self.assertNotContains(response, "<script>alert(1)</script>")
        mock_codex.assert_not_called()

    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_session_detail_uses_session_approval_mode_override(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        rollout_path = _make_rollout(
            self,
            _basic_session_rollout_lines("Edit the app", "Done."),
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        SessionMetadata.objects.create(
            thread_id="approval-session",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_name="Approval session",
            codex_preview="Edit the app",
            codex_created_at=now,
            codex_updated_at=now,
            approval_mode="prompt_user",
        )
        CodexInstance.objects.create(
            pid=1,
            thread_id="approval-session",
            cwd="/repo",
            prompt="done",
            events_path="/tmp/events.jsonl",
            status=CodexInstance.STATUS_COMPLETED,
        )
        _seed_cookies(self.client, hitch_approval_mode="deny_all")

        response = self.client.get(
            reverse("session", kwargs={"session_id": "approval-session"})
        )

        self.assertEqual(response.status_code, 200)
        config = {
            item["label"]: item["value"]
            for item in response.context["next_message_config"]
        }
        self.assertEqual(config["approval"], "Always prompt for approval")
        self.assertContains(response, "data-approval-mode-open")
        self.assertContains(
            response,
            f'action="{reverse("set_session_approval_mode", kwargs={"session_id": "approval-session"})}"',
        )
        self.assertContains(response, 'value="prompt_user" selected')
        self.assertContains(response, "Follow global (Deny all escalations)")
        mock_codex.assert_not_called()

    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_inactive_session_detail_uses_archived_rollout_for_stale_path(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        codex_home = Path(temp_dir.name) / ".codex"
        active_path = (
            codex_home
            / "sessions"
            / "2026"
            / "06"
            / "01"
            / "rollout-2026-06-01T12-00-00-stale.jsonl"
        )
        archived_path = codex_home / "archived_sessions" / active_path.name
        archived_path.parent.mkdir(parents=True)
        archived_path.write_text(
            "\n".join(
                [
                    _rollout_line(
                        "event_msg",
                        {"type": "user_message", "message": "Read archived rollout"},
                    ),
                    _rollout_line(
                        "response_item",
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "Archived rollout answer",
                                }
                            ],
                            "phase": "final_answer",
                        },
                    ),
                ]
            ),
            encoding="utf-8",
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        SessionMetadata.objects.create(
            thread_id="stale-archived-path",
            cwd="/repo",
            codex_path=str(active_path),
            codex_name="Archived fast path",
            codex_preview="Read archived rollout",
            codex_created_at=now,
            codex_updated_at=now,
        )

        response = self.client.get(
            reverse("session", kwargs={"session_id": "stale-archived-path"})
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Read archived rollout")
        self.assertContains(response, "Archived rollout answer")
        mock_codex.assert_not_called()


    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_inactive_session_detail_recovers_missing_rollout_path(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as codex_home:
            rollout_path = _write_codex_home_rollout(
                codex_home,
                "recovered-thread",
                _basic_session_rollout_lines(
                    "Recovered from disk", "Recovered answer"
                ),
            )
            now = datetime(2025, 1, 5, tzinfo=UTC)
            metadata = SessionMetadata.objects.create(
                thread_id="recovered-thread",
                cwd="/repo",
                codex_path="",
                codex_name="Recovered session",
                codex_preview="Recovered from disk",
                codex_created_at=now,
                codex_updated_at=now,
            )

            with patch.dict(os.environ, {"CODEX_HOME": codex_home}):
                response = self.client.get(
                    reverse("session", kwargs={"session_id": "recovered-thread"})
                )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Recovered from disk")
        self.assertContains(response, "Recovered answer")
        metadata.refresh_from_db()
        self.assertEqual(metadata.codex_path, str(rollout_path))
        mock_codex.assert_not_called()

    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_inactive_session_detail_falls_back_when_rollout_fast_path_raises(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        rollout_path = _make_rollout(
            self,
            [
                _rollout_line(
                    "event_msg",
                    {"type": "user_message", "message": "Schema drift"},
                ),
            ],
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        SessionMetadata.objects.create(
            thread_id="schema-drift",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_name="Schema drift",
            codex_preview="Fallback",
            codex_created_at=now,
            codex_updated_at=now,
        )
        resumed_thread = _session("schema-drift", path=str(rollout_path))
        codex = mock_codex.return_value.__enter__.return_value
        codex._client.thread_read.return_value = SimpleNamespace(thread=resumed_thread)
        sdk_entries = [
            {"kind": "user", "text": "SDK user"},
            {"kind": "agent", "text": "SDK answer"},
        ]

        with (
            patch(
                "hitch.main.runtime.rollout.session_detail_data",
                side_effect=ValueError("unexpected rollout shape"),
            ),
            patch("hitch.main.views.common._models_for_plan_mode_fallback", return_value=[]),
            patch(
                "hitch.main.views.common._entries_for_with_source",
                return_value=(sdk_entries, False),
            ),
        ):
            response = self.client.get(
                reverse("session", kwargs={"session_id": "schema-drift"})
            )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "SDK answer")
        codex._client.thread_read.assert_called_once_with("schema-drift", include_turns=True)

    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_inactive_session_detail_lazy_loads_intermediate_body(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        rollout_path = _make_rollout(
            self,
            [
                _rollout_line(
                    "event_msg",
                    {"type": "user_message", "message": "Run a command"},
                ),
                _rollout_line(
                    "event_msg",
                    {"type": "patch_apply_end", "success": True,
                     "changes": {"lazy-loaded-first.py": {"type": "update", "diff": ""}}},
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "function_call",
                        "name": "exec_command",
                        "arguments": json.dumps({"cmd": "printf lazy-loaded-latest"}),
                        "call_id": "call-lazy-latest",
                    },
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Done."}],
                        "phase": "final_answer",
                    },
                ),
            ],
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        SessionMetadata.objects.create(
            thread_id="lazy-intermediate",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_name="Lazy intermediate",
            codex_preview="Run a command",
            codex_created_at=now,
            codex_updated_at=now,
        )

        with patch(
            "hitch.main.runtime.rollout._load_rollout_lines",
            wraps=rollout_module._load_rollout_lines,
        ) as load_rollout_lines:
            response = self.client.get(
                reverse("session", kwargs={"session_id": "lazy-intermediate"})
            )
            fragment = self.client.get(
                reverse(
                    "session_intermediate",
                    kwargs={"session_id": "lazy-intermediate", "entry_index": 1},
                )
            )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "1 command message and 1 file change")
        self.assertContains(
            response, '<details class="intermediate" data-lazy-intermediate', html=False
        )
        self.assertContains(
            response,
            reverse(
                "session_intermediate",
                kwargs={"session_id": "lazy-intermediate", "entry_index": 1},
            ),
        )
        self.assertNotContains(response, "lazy-loaded-first.py")
        self.assertContains(response, "printf lazy-loaded-latest")
        self.assertEqual(fragment.status_code, 200)
        self.assertContains(fragment, "lazy-loaded-first.py")
        self.assertContains(fragment, "printf lazy-loaded-latest")
        self.assertEqual(load_rollout_lines.call_count, 1)
        mock_codex.assert_not_called()

    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_intermediate_cache_uses_pre_read_rollout_state(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        rollout_path = _make_rollout(
            self,
            [
                _rollout_line(
                    "event_msg", {"type": "user_message", "message": "Run it"}
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "function_call",
                        "name": "exec_command",
                        "arguments": json.dumps({"cmd": "printf first-command"}),
                        "call_id": "call-race-first",
                    },
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "function_call",
                        "name": "exec_command",
                        "arguments": json.dumps({"cmd": "printf second-command"}),
                        "call_id": "call-race-second",
                    },
                ),
            ],
        )
        pre_read_mtime_ns = rollout_path.stat().st_mtime_ns
        now = datetime(2025, 1, 5, tzinfo=UTC)
        SessionMetadata.objects.create(
            thread_id="intermediate-mtime-race",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_updated_at=now,
        )
        real_reader = session_resume._session_detail_data_for_metadata_resume

        def _append_during_read(path: Path) -> rollout_module.SessionDetailData | None:
            parsed = real_reader(path)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(
                    "\n"
                    + _rollout_line(
                        "response_item",
                        {
                            "type": "function_call",
                            "name": "exec_command",
                            "arguments": json.dumps(
                                {"cmd": "printf appended-command"}
                            ),
                            "call_id": "call-appended",
                        },
                    )
                )
            post_read_mtime_ns = pre_read_mtime_ns + 1_000_000_000
            os.utime(path, ns=(post_read_mtime_ns, post_read_mtime_ns))
            return parsed

        with patch(
            "hitch.main.sessions.session_resume._session_detail_data_for_metadata_resume",
            side_effect=_append_during_read,
        ):
            response = self.client.get(
                reverse(
                    "session", kwargs={"session_id": "intermediate-mtime-race"}
                )
            )

        fragment = self.client.get(
            reverse(
                "session_intermediate",
                kwargs={"session_id": "intermediate-mtime-race", "entry_index": 1},
            )
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(fragment, "first-command")
        self.assertContains(fragment, "second-command")
        self.assertContains(fragment, "appended-command")
        mock_codex.assert_not_called()

    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_active_session_keeps_sdk_fallback_intermediate_body_inline(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        rollout_path = _make_rollout(
            self,
            [_rollout_line("event_msg", {"type": "unsupported_rollout_shape"})],
        )
        SessionMetadata.objects.create(
            thread_id="active-sdk-fallback",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_updated_at=datetime(2025, 1, 5, tzinfo=UTC),
        )
        CodexInstance.objects.create(
            pid=os.getpid(),
            thread_id="active-sdk-fallback",
            cwd="/repo",
            prompt="Follow up",
            events_path="/tmp/events.jsonl",
            status=CodexInstance.STATUS_RUNNING,
        )
        client = _setup_codex(mock_codex)
        client._client.thread_read.return_value = SimpleNamespace(
            thread=_session("active-sdk-fallback")
        )
        sdk_entries = [
            {"kind": "user", "text": "Run a command"},
            {
                "kind": "intermediate",
                "summary": "2 command messages",
                "reasoning_count": 0,
                "command_count": 2,
                "item_count": 2,
                "items": [
                    {
                        "kind": "tool_call",
                        "type": "commandExecution",
                        "label": "Command",
                        "detail": "printf sdk-fallback-first",
                    },
                    {
                        "kind": "tool_call",
                        "type": "commandExecution",
                        "label": "Command",
                        "detail": "printf sdk-fallback-latest",
                    },
                ],
                "earlier_items": [
                    {
                        "kind": "tool_call",
                        "type": "commandExecution",
                        "label": "Command",
                        "detail": "printf sdk-fallback-first",
                    }
                ],
                "latest_item": {
                    "kind": "tool_call",
                    "type": "commandExecution",
                    "label": "Command",
                    "detail": "printf sdk-fallback-latest",
                },
            },
            {"kind": "agent", "text": "Done."},
        ]

        with (
            patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True),
            patch(
                "hitch.main.sessions.session_entry_display.rollout.iter_entries",
                side_effect=ValueError("unexpected rollout shape"),
            ),
            patch(
                "hitch.main.sessions.session_entry_display.render_entries",
                return_value=iter(sdk_entries),
            ),
        ):
            response = self.client.get(
                reverse("session", kwargs={"session_id": "active-sdk-fallback"})
            )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "printf sdk-fallback-first")
        self.assertContains(response, "printf sdk-fallback-latest")
        self.assertNotContains(
            response, '<details class="intermediate" data-lazy-intermediate', html=False
        )


    def test_stored_model_config_keeps_latest_partial_row_atomic(self) -> None:
        CodexInstance.objects.create(
            pid=1,
            thread_id="partial-config",
            cwd="/repo",
            prompt="older turn",
            events_path="/tmp/older-events.jsonl",
            status=CodexInstance.STATUS_COMPLETED,
            model="gpt-5.5",
            reasoning_effort="xhigh",
        )
        CodexInstance.objects.create(
            pid=2,
            thread_id="partial-config",
            cwd="/repo",
            prompt="newer turn",
            events_path="/tmp/newer-events.jsonl",
            status=CodexInstance.STATUS_COMPLETED,
            model="gpt-5.6-sol",
        )

        self.assertEqual(
            session_resume._stored_model_config_for_session("partial-config"),
            rollout_module.SessionModelConfig(
                model="gpt-5.6-sol",
                reasoning_effort="",
            ),
        )

    @patch("hitch.main.workflows.gh_cli._gh_pr_view_payload")
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_inactive_session_detail_does_not_refresh_registered_pr(
        self,
        mock_codex: MagicMock,
        _start_models_refresh: MagicMock,
        mock_gh_pr_view_payload: MagicMock,
    ) -> None:
        pr_url = "https://github.com/cberner/hitch/pull/344"
        rollout_path = _make_rollout(
            self,
            [
                _rollout_line(
                    "event_msg",
                    {"type": "user_message", "message": "Fix database locks"},
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Fixed."}],
                        "phase": "final_answer",
                    },
                ),
            ],
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        SessionMetadata.objects.create(
            thread_id="ready-pr-merged-detail",
            cwd=str(rollout_path.parent),
            codex_path=str(rollout_path),
            codex_name="Ready PR merged detail",
            codex_preview="Fix database locks",
            codex_created_at=now,
            codex_updated_at=now,
        )
        registered_pr = SessionPullRequest.objects.create(
            thread_id="ready-pr-merged-detail",
            cwd=str(rollout_path.parent),
            state={
                "pr_handoff": {
                    "url": pr_url,
                    "repository_full_name": "cberner/hitch",
                    "pr_number": 344,
                    "state": "open",
                },
            },
        )
        response = self.client.get(
            reverse("session", kwargs={"session_id": "ready-pr-merged-detail"})
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response,
            '<span class="stage-badge" data-tone="active">PR</span>',
        )
        registered_pr.refresh_from_db()
        self.assertEqual(registered_pr.state["pr_handoff"]["state"], "open")
        mock_gh_pr_view_payload.assert_not_called()
        mock_codex.assert_not_called()

        response = self.client.get(
            reverse("session", kwargs={"session_id": "ready-pr-merged-detail"})
        )
        self.assertContains(
            response, '<span class="stage-badge" data-tone="active">PR</span>'
        )
        mock_gh_pr_view_payload.assert_not_called()

    @patch.object(common_views, "_SESSION_HISTORY_MIN_BYTES", 1)
    @patch("hitch.main.workflows.gh_cli._gh_pr_view_payload")
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_paginated_detail_prefers_registered_pr_to_cached_stage(
        self,
        mock_codex: MagicMock,
        _start_models_refresh: MagicMock,
        mock_gh_pr_view_payload: MagicMock,
    ) -> None:
        pr_url = "https://github.com/cberner/hitch/pull/94"
        rollout_path = _make_rollout(
            self,
            [
                _rollout_line(
                    "event_msg",
                    {"type": "user_message", "message": PR_PUBLISH_PROMPT},
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "function_call",
                        "name": "github_fetch_pr",
                        "arguments": "{}",
                        "call_id": "call-pr",
                    },
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "function_call_output",
                        "call_id": "call-pr",
                        "output": json.dumps({"url": pr_url, "state": "open"}),
                    },
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Open."}],
                        "phase": "final_answer",
                    },
                ),
            ],
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        metadata = SessionMetadata.objects.create(
            thread_id="cached-pr-merged-detail",
            cwd=str(rollout_path.parent),
            codex_path=str(rollout_path),
            codex_name="Cached PR merged detail",
            codex_preview="Open a PR",
            codex_created_at=now,
            codex_updated_at=now,
            derived_stage="pr",
            derived_stage_source_mtime_ns=rollout_path.stat().st_mtime_ns,
        )
        registered_pr = SessionPullRequest.objects.create(
            thread_id=metadata.thread_id,
            cwd=metadata.cwd,
            state={
                "pr_handoff": {
                    "url": pr_url,
                    "repository_full_name": "cberner/hitch",
                    "pr_number": 94,
                    "state": "open",
                },
            },
        )
        response = self.client.get(
            reverse("session", kwargs={"session_id": "cached-pr-merged-detail"})
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response,
            '<span class="stage-badge" data-tone="active">PR</span>',
        )
        registered_pr.refresh_from_db()
        self.assertEqual(registered_pr.state["pr_handoff"]["state"], "open")
        metadata.refresh_from_db()
        self.assertEqual(metadata.derived_stage, "pr")
        mock_gh_pr_view_payload.assert_not_called()
        mock_codex.assert_not_called()

        response = self.client.get(
            reverse("session", kwargs={"session_id": "cached-pr-merged-detail"})
        )
        self.assertContains(
            response, '<span class="stage-badge" data-tone="active">PR</span>'
        )
        mock_gh_pr_view_payload.assert_not_called()

    @patch.object(common_views, "_SESSION_HISTORY_MIN_BYTES", 1)
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_active_paginated_detail_ignores_inactive_stage_cache(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        rollout_path = _make_rollout(
            self,
            _basic_session_rollout_lines("Previous prompt", "Previous answer"),
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        SessionMetadata.objects.create(
            thread_id="active-paged-stage",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_created_at=now,
            codex_updated_at=now,
            derived_stage="done_closed",
            derived_stage_source_mtime_ns=rollout_path.stat().st_mtime_ns,
        )
        CodexInstance.objects.create(
            pid=os.getpid(),
            thread_id="active-paged-stage",
            cwd="/repo",
            prompt="New active prompt",
            events_path="/tmp/events.jsonl",
            status=CodexInstance.STATUS_RUNNING,
        )

        with patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True):
            response = self.client.get(
                reverse("session", kwargs={"session_id": "active-paged-stage"})
            )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "data-history-all")
        self.assertContains(
            response,
            '<span class="stage-badge" data-tone="active">Implementation</span>',
        )
        self.assertNotContains(response, "Done: Closed")
        mock_codex.assert_not_called()


    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_inactive_session_detail_keeps_server_created_pr_handoff(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        pr_url = "https://github.com/cberner/hitch/pull/100"
        rollout_path = _make_rollout(
            self,
            [
                _rollout_line(
                    "event_msg",
                    {"type": "user_message", "message": PR_PUBLISH_PROMPT},
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Ready."}],
                        "phase": "final_answer",
                    },
                ),
            ],
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        metadata = SessionMetadata.objects.create(
            thread_id="server-created-pr-detail",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_name="Server-created PR detail",
            codex_preview="Open a PR",
            codex_created_at=now,
            codex_updated_at=now,
            derived_stage="done_closed",
            derived_stage_source_mtime_ns=rollout_path.stat().st_mtime_ns,
        )
        registered_pr = SessionPullRequest.objects.create(
            thread_id="server-created-pr-detail",
            cwd="/repo",
            state={
                "pr_handoff": {
                    "url": pr_url,
                    "repository_full_name": "cberner/hitch",
                    "pr_number": 100,
                    "state": "open",
                    "source_tool": "fetch_pr",
                },
            },
        )
        SessionPullRequest.objects.filter(pk=registered_pr.pk).update(
            updated_at=now + timedelta(minutes=1)
        )

        response = self.client.get(
            reverse("session", kwargs={"session_id": "server-created-pr-detail"})
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'href="{pr_url}"')
        self.assertContains(
            response,
            '<span class="stage-badge" data-tone="active">PR</span>',
        )
        metadata.refresh_from_db()
        self.assertEqual(metadata.derived_stage, "pr")
        mock_codex.assert_not_called()

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True)
    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_new_publication_hides_previous_pr_progress_until_registration(
        self,
        mock_codex: MagicMock,
        _start_models_refresh: MagicMock,
        _worker_is_alive: MagicMock,
    ) -> None:
        pr_url = "https://github.com/cberner/hitch/pull/100"
        rollout_path = _make_rollout(
            self,
            _basic_session_rollout_lines("Continue implementation", "Done."),
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        SessionMetadata.objects.create(
            thread_id="replacement-pr-detail",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_name="Replacement PR detail",
            codex_preview="Publish the replacement",
            codex_created_at=now,
            codex_updated_at=now,
        )
        SessionPullRequest.objects.create(
            thread_id="replacement-pr-detail",
            cwd="/repo",
            state={
                "pr_handoff": {
                    "url": pr_url,
                    "repository_full_name": "cberner/hitch",
                    "pr_number": 100,
                    "state": "open",
                },
                "pr_gates": [
                    {
                        "key": "ci",
                        "label": "Old CI",
                        "status": "blocked",
                        "summary": "Old failure",
                    }
                ],
            },
        )
        CodexInstance.objects.create(
            pid=os.getpid(),
            thread_id="replacement-pr-detail",
            cwd="/repo",
            prompt="Publish a new PR",
            events_path="/tmp/replacement-pr-events.jsonl",
            status=CodexInstance.STATUS_RUNNING,
            agent_kind="pr_publish",
        )

        response = self.client.get(
            reverse("session", kwargs={"session_id": "replacement-pr-detail"})
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["pr_watch_progress"], [])
        self.assertNotContains(response, f'href="{pr_url}"')
        self.assertNotContains(response, "Old CI")

    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_session_detail_does_not_resurrect_superseded_pr(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        pr_url = "https://github.com/cberner/hitch/pull/100"
        rollout_path = _make_rollout(
            self,
            _basic_session_rollout_lines("Continue implementation", "Done."),
        )
        now = datetime(2025, 1, 5, tzinfo=UTC)
        metadata = SessionMetadata.objects.create(
            thread_id="superseded-pr-detail",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_name="Superseded PR detail",
            codex_preview="Continue implementation",
            codex_created_at=now,
            codex_updated_at=now,
            derived_stage="done_closed",
            derived_stage_source_mtime_ns=rollout_path.stat().st_mtime_ns,
        )
        SessionPullRequest.objects.create(
            thread_id="superseded-pr-detail",
            cwd="/repo",
            state={
                "pr_handoff": {
                    "url": pr_url,
                    "repository_full_name": "cberner/hitch",
                    "pr_number": 100,
                    "state": "closed",
                },
                SessionPullRequest.SUPERSEDED_BY_INSTANCE_STATE_KEY: 9,
            },
        )

        for history in ("all", ""):
            with self.subTest(history=history), patch.object(common_views, "_SESSION_HISTORY_MIN_BYTES", 1):
                SessionMetadata.objects.filter(pk=metadata.pk).update(derived_stage="done_closed")
                response = self.client.get(
                    reverse("session", kwargs={"session_id": "superseded-pr-detail"}), {"history": history},
                )
                self.assertEqual(response.status_code, 200)
                self.assertContains(response, '<span class="stage-badge" data-tone="active">Implementation</span>')
                self.assertNotContains(response, f'href="{pr_url}"')
                self.assertNotContains(response, "Done: Closed")
                metadata.refresh_from_db()
                self.assertEqual(metadata.derived_stage, "implementation" if history else "done_closed")
        mock_codex.assert_not_called()

    @patch("hitch.main.views.common.Codex")
    def test_session_detail_falls_back_when_indexed_rollout_has_no_transcript(
        self, mock_codex: MagicMock
    ) -> None:
        rollout_path = _make_rollout(
            self,
            [
                _token_count_line(
                    input_tokens=10,
                    cached_input_tokens=2,
                    output_tokens=3,
                    total_tokens=13,
                )
            ],
        )
        SessionMetadata.objects.create(
            thread_id="indexed-empty",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_updated_at=datetime(2025, 1, 5, tzinfo=UTC),
        )
        client = _setup_codex(mock_codex)
        client._client.thread_read.return_value = SimpleNamespace(
            thread=_session("indexed-empty", name="Resumed session")
        )

        response = self.client.get(
            reverse("session", kwargs={"session_id": "indexed-empty"})
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Resumed session")
        client._client.thread_read.assert_called_once_with("indexed-empty", include_turns=True)

    @patch("hitch.main.views.common.Codex")
    def test_session_detail_falls_back_when_metadata_missing(
        self, mock_codex: MagicMock
    ) -> None:
        client = _setup_codex(mock_codex)
        client._client.thread_read.return_value = SimpleNamespace(
            thread=_session("missing", name="Missing metadata")
        )

        response = self.client.get(reverse("session", kwargs={"session_id": "missing"}))

        self.assertEqual(response.status_code, 200)
        client._client.thread_read.assert_called_once_with("missing", include_turns=True)

    @patch("hitch.main.views.common.Codex")
    def test_session_detail_falls_back_for_active_session(
        self, mock_codex: MagicMock
    ) -> None:
        rollout_path = _make_rollout(
            self,
            [
                _rollout_line(
                    "turn_context",
                    {"model": "gpt-5.6-sol", "effort": "xhigh"},
                ),
                _rollout_line(
                    "event_msg",
                    {"type": "user_message", "message": "Indexed active"},
                ),
            ],
        )
        SessionMetadata.objects.create(
            thread_id="active",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_updated_at=datetime(2025, 1, 5, tzinfo=UTC),
        )
        CodexInstance.objects.create(
            pid=1,
            thread_id="active",
            cwd="/repo",
            prompt="previous turn",
            events_path="/tmp/previous-events.jsonl",
            status=CodexInstance.STATUS_COMPLETED,
            model="gpt-5.5",
            reasoning_effort="high",
        )
        active_instance = CodexInstance.objects.create(
            pid=os.getpid(),
            thread_id="active",
            cwd="/repo",
            prompt="still running",
            events_path="/tmp/events.jsonl",
            status=CodexInstance.STATUS_RUNNING,
        )
        client = _setup_codex(mock_codex)
        client._client.thread_read.return_value = SimpleNamespace(
            model=None,
            reasoning_effort=None,
            thread=_session("active", name="Active session"),
        )

        with patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True):
            response = self.client.get(reverse("session", kwargs={"session_id": "active"}))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["session_model"], "gpt-5.6-sol")
        self.assertEqual(response.context["session_reasoning"], "xhigh")

        active_instance.reasoning_effort = "high"
        active_instance.save(update_fields=["reasoning_effort"])
        with patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True):
            response = self.client.get(
                reverse("session", kwargs={"session_id": "active"})
            )

        self.assertEqual(response.context["session_model"], "gpt-5.6-sol")
        self.assertEqual(response.context["session_reasoning"], "high")

        client._client.thread_read.return_value.model = "gpt-5.7"
        client._client.thread_read.return_value.reasoning_effort = "xhigh"
        with patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True):
            response = self.client.get(
                reverse("session", kwargs={"session_id": "active"})
            )

        next_message = {
            item["label"]: item["value"]
            for item in response.context["next_message_config"]
        }
        self.assertEqual(response.context["session_model"], "gpt-5.7")
        self.assertEqual(response.context["session_reasoning"], "high")
        self.assertEqual(next_message["model"], "gpt-5.7")
        self.assertEqual(next_message["reasoning"], "high")
        self.assertEqual(client._client.thread_read.call_count, 3)

    @patch("hitch.main.views.common.Codex")
    def test_active_plan_config_does_not_inherit_older_rollout_effort(
        self, mock_codex: MagicMock
    ) -> None:
        rollout_path = _make_rollout(
            self,
            [
                _rollout_line(
                    "turn_context",
                    {"model": "gpt-5.5", "effort": "xhigh"},
                ),
            ],
        )
        SessionMetadata.objects.create(
            thread_id="active-plan",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_updated_at=datetime(2025, 1, 5, tzinfo=UTC),
        )
        CodexInstance.objects.create(
            pid=os.getpid(),
            thread_id="active-plan",
            cwd="/repo",
            prompt="plan this",
            events_path="/tmp/active-plan-events.jsonl",
            status=CodexInstance.STATUS_RUNNING,
            model="gpt-5.6-sol",
            plan_mode=True,
        )
        client = _setup_codex(mock_codex)
        client._client.thread_read.return_value = SimpleNamespace(
            model=None,
            reasoning_effort=None,
            thread=_session("active-plan", name="Active plan"),
        )

        with patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True):
            response = self.client.get(
                reverse("session", kwargs={"session_id": "active-plan"})
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["session_model"], "gpt-5.6-sol")
        self.assertEqual(response.context["session_reasoning"], "medium")
        client._client.thread_read.assert_called_once_with("active-plan", include_turns=True)

    @patch("hitch.main.caches._start_models_refresh_thread")
    @patch("hitch.main.views.common.Codex")
    def test_active_session_detail_renders_pending_when_resume_unavailable(
        self, mock_codex: MagicMock, _start_models_refresh: MagicMock
    ) -> None:
        pr_url = "https://github.com/cberner/hitch/pull/94"
        rollout_path = _make_rollout(
            self,
            [
                *_basic_session_rollout_lines("Previous prompt", "Previous answer"),
                _rollout_line(
                    "event_msg",
                    {"type": "user_message", "message": PR_PUBLISH_PROMPT},
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "function_call",
                        "name": "github_fetch_pr",
                        "arguments": "{}",
                        "call_id": "call-pr",
                    },
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "function_call_output",
                        "call_id": "call-pr",
                        "output": json.dumps({"url": pr_url, "state": "open"}),
                    },
                ),
                _rollout_line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Opened."}],
                        "phase": "final_answer",
                    },
                ),
                _token_count_line(
                    input_tokens=100,
                    cached_input_tokens=20,
                    output_tokens=30,
                    total_tokens=130,
                ),
            ],
        )
        SessionMetadata.objects.create(
            thread_id="pending-rollout",
            cwd="/repo",
            codex_path=str(rollout_path),
            codex_preview="First prompt",
            codex_updated_at=datetime(2025, 1, 5, tzinfo=UTC),
        )
        SessionPullRequest.objects.create(
            thread_id="pending-rollout",
            cwd="/repo",
            state={
                "pr_handoff": {
                    "url": pr_url,
                    "repository_full_name": "cberner/hitch",
                    "pr_number": 94,
                    "state": "open",
                }
            },
        )
        CodexInstance.objects.create(
            pid=os.getpid(),
            thread_id="pending-rollout",
            cwd="/repo",
            prompt="First prompt",
            events_path="/tmp/events.jsonl",
            status=CodexInstance.STATUS_RUNNING,
            model="gpt-5.5",
            reasoning_effort="xhigh",
        )
        client = _setup_codex(mock_codex)
        errors = (
            InternalRpcError(
                -32603,
                "failed to read thread: thread-store internal error: failed to read "
                "thread /root/.codex/sessions/rollout-pending-rollout.jsonl: "
                "rollout at /root/.codex/sessions/rollout-pending-rollout.jsonl "
                "is empty",
                None,
            ),
            InvalidRequestError(
                -32600,
                "no rollout found for thread id pending-rollout",
                None,
            ),
            InvalidRequestError(
                -32600,
                "thread pending-rollout already has an active writer",
                None,
            ),
        )

        with patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True):
            for error in errors:
                with self.subTest(error=error.message):
                    client._client.thread_read.side_effect = error
                    response = self.client.get(
                        reverse("session", kwargs={"session_id": "pending-rollout"})
                    )

                    self.assertEqual(response.status_code, 200)
                    self.assertContains(response, "First prompt")
                    self.assertContains(response, "Previous prompt")
                    self.assertContains(response, "Previous answer")
                    self.assertContains(response, f'href="{pr_url}"')
                    self.assertContains(
                        response,
                        '<span class="usage-label">in</span>'
                        '<span class="usage-value">80</span>',
                    )
                    self.assertContains(
                        response,
                        '<span class="usage-label">out</span>'
                        '<span class="usage-value">30</span>',
                    )
                    self.assertContains(response, "data-live-root")
        self.assertEqual(client._client.thread_read.call_count, len(errors))

    @patch("hitch.main.views.common.Codex")
    def test_failed_start_without_rollout_displays_saved_prompt_and_error(
        self, mock_codex: MagicMock
    ) -> None:
        instance = CodexInstance.objects.create(
            thread_id="failed-start",
            pid=0,
            cwd="/repo",
            prompt="Continue the Chen proof",
            events_path="/tmp/missing-events.jsonl",
            status=CodexInstance.STATUS_FAILED,
            error="no rollout found for thread id failed-start",
        )
        client = _setup_codex(mock_codex)
        for message in (
            "no rollout found for thread id failed-start",
            "thread not loaded: failed-start",
            "invalid paginated history lineage for failed-start: missing source rollout",
        ):
            with self.subTest(message=message):
                client._client.thread_read.side_effect = InvalidRequestError(-32600, message, None)
                response = self.client.get(reverse("session", kwargs={"session_id": "failed-start"}))

                self.assertEqual(response.status_code, 200)
                self.assertContains(response, "Continue the Chen proof")
                self.assertContains(response, "no rollout found for thread id failed-start")
                self.assertFalse(response.context["active_worker"])
                self.assertEqual(
                    response.context["pending_user_timestamp"], int(instance.started_at.timestamp())
                )
        SessionMetadata.objects.create(thread_id="failed-start", cwd="/repo")
        client.thread_archive.side_effect = InvalidRequestError(
            -32600, "no rollout found for thread id failed-start"
        )
        client._client.thread_unarchive.side_effect = InvalidRequestError(
            -32600, "no archived rollout found for thread id failed-start"
        )
        for archived in (True, False):
            response = self.client.post(
                reverse("set_session_archived", kwargs={"session_id": "failed-start"}),
                data={"archived": str(archived).lower()},
            )
            self.assertEqual(response.status_code, 302)
            response = self.client.get(reverse("session", kwargs={"session_id": "failed-start"}))
            self.assertEqual(response.context["is_archived"], archived)
            self.assertContains(response, 'role="menuitem">Unarchive' if archived else 'role="menuitem">Archive')
        client._client.thread_resume.assert_not_called()


class PendingSessionResumeTests(SimpleTestCase):
    def test_requires_active_owner_and_cwd(self) -> None:
        metadata = SessionMetadata(thread_id="pending-rollout", cwd="/repo")

        self.assertIsNone(
            session_resume._pending_resume_for_active_session(
                "pending-rollout",
                metadata,
                active_instance=None,
            )
        )

        metadata.cwd = ""
        active_instance = CodexInstance(
            pid=1,
            thread_id="pending-rollout",
            cwd="",
            events_path="/tmp/events.jsonl",
        )
        self.assertIsNone(
            session_resume._pending_resume_for_active_session(
                "pending-rollout",
                metadata,
                active_instance=active_instance,
            )
        )

    def test_uses_active_instance_fallback_metadata(self) -> None:
        started_at = datetime(2025, 1, 5, tzinfo=UTC)
        metadata = SessionMetadata(
            thread_id="pending-rollout",
            cwd="/metadata",
            codex_path="/metadata/rollout.jsonl",
        )
        active_instance = CodexInstance(
            pid=1,
            thread_id="pending-rollout",
            cwd="",
            prompt="First prompt",
            events_path="/tmp/events.jsonl",
            started_at=started_at,
            model="gpt-5.5",
            reasoning_effort="xhigh",
        )

        resumed = session_resume._pending_resume_for_active_session(
            "pending-rollout",
            metadata,
            active_instance=active_instance,
        )

        self.assertIsNotNone(resumed)
        assert resumed is not None
        self.assertEqual(resumed.thread.cwd, "/metadata")
        self.assertEqual(resumed.thread.path, "/metadata/rollout.jsonl")
        self.assertEqual(resumed.thread.preview, "First prompt")
        self.assertEqual(resumed.thread.updated_at, started_at.timestamp())
        self.assertEqual(resumed.model, "gpt-5.5")
        self.assertEqual(resumed.reasoning_effort, "xhigh")


class PendingPlanStateTests(TestCase):
    def test_approval_declined_does_not_clear_pending_plan(self) -> None:
        entries = [
            {"kind": "user", "text": "Plan it"},
            {"kind": "plan", "text": "# Plan"},
            {"kind": "user", "text": "Try command"},
            {"kind": "approval_declined", "detail": "git push"},
        ]

        self.assertTrue(session_pr_plan._entries_await_plan_approval(entries))

    def test_only_latest_pending_plan_is_actionable(self) -> None:
        entries = [
            {"kind": "user", "text": "Plan it"},
            {"kind": "plan", "text": "# Old Plan"},
            {"kind": "user", "text": "Revise"},
            {"kind": "plan", "text": "# Current Plan"},
        ]

        session_pr_plan._mark_pending_plan_actions(entries)

        self.assertFalse(entries[1]["show_plan_actions"])
        self.assertTrue(entries[3]["show_plan_actions"])

    def test_agent_answer_clears_plan_actions(self) -> None:
        entries = [
            {"kind": "user", "text": "Plan it"},
            {"kind": "plan", "text": "# Plan"},
            {"kind": "user", "text": "Implement the plan"},
            {"kind": "agent", "text": "Done"},
        ]

        session_pr_plan._mark_pending_plan_actions(entries)

        self.assertFalse(entries[1]["show_plan_actions"])

class ActiveTurnTrimTests(TestCase):
    def test_active_stream_ownership_requires_a_user_message_item(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = Path(raw) / "events.jsonl"
            events_path.write_text(
                json.dumps({"method": "thread/goal/updated", "payload": {}}) + "\n",
                encoding="utf-8",
            )
            active = CodexInstance.objects.create(
                pid=1,
                thread_id="thread-1",
                cwd="/repo",
                prompt="active prompt",
                events_path=str(events_path),
                status=CodexInstance.STATUS_RUNNING,
            )

            self.assertTrue(session_entry_display._active_stream_owns_turn(active))

            CodexInstance.objects.filter(pk=active.pk).update(
                started_at=datetime(2025, 1, 5, tzinfo=UTC)
            )
            active.refresh_from_db()
            self.assertFalse(session_entry_display._active_stream_owns_turn(active))

            with events_path.open("a", encoding="utf-8") as events:
                events.write(
                    json.dumps(
                        {
                            "method": "item/started",
                            "payload": {
                                "item": {
                                    "type": "userMessage",
                                    "clientId": f"hitch-instance-{active.pk}",
                                    "content": [
                                        {"type": "text", "text": "active prompt"}
                                    ],
                                }
                            },
                        }
                    )
                    + "\n"
                )

            self.assertTrue(session_entry_display._active_stream_owns_turn(active))

    def test_active_stream_ownership_does_not_treat_later_steer_as_original(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = Path(raw) / "events.jsonl"
            events_path.write_text(
                json.dumps(
                    {
                        "method": "item/started",
                        "payload": {
                            "item": {
                                "type": "userMessage",
                                "clientId": None,
                                "content": [
                                    {"type": "text", "text": "later steer"}
                                ],
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            active = CodexInstance.objects.create(
                pid=1,
                thread_id="thread-1",
                cwd="/repo",
                prompt="missing original prompt",
                events_path=str(events_path),
                status=CodexInstance.STATUS_RUNNING,
            )
            CodexInstance.objects.filter(pk=active.pk).update(
                started_at=datetime(2025, 1, 5, tzinfo=UTC)
            )
            active.refresh_from_db()

            self.assertFalse(session_entry_display._active_stream_owns_turn(active))

    def test_event_log_ownership_scans_steers_from_single_pass_iterable(
        self,
    ) -> None:
        active = CodexInstance.objects.create(
            pid=1,
            thread_id="thread-1",
            cwd="/repo",
            prompt="missing original prompt",
            events_path="/tmp/events.jsonl",
            status=CodexInstance.STATUS_RUNNING,
        )
        lines = (
            (
                json.dumps(
                    {
                        "method": "item/started",
                        "payload": {
                            "item": {
                                "type": "userMessage",
                                "clientId": f"steer-{index}",
                                "content": [
                                    {"type": "text", "text": f"later steer {index}"}
                                ],
                            }
                        },
                    }
                )
                + "\n"
            ).encode()
            for index in range(100)
        )

        self.assertFalse(
            session_entry_display._event_log_contains_original_user(lines, active)
        )

    def test_active_stream_ownership_supports_matching_legacy_original(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = Path(raw) / "events.jsonl"
            events_path.write_text(
                json.dumps(
                    {
                        "method": "item/started",
                        "payload": {
                            "item": {
                                "type": "userMessage",
                                "clientId": None,
                                "content": [
                                    {"type": "text", "text": "legacy prompt"}
                                ],
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            active = CodexInstance.objects.create(
                pid=1,
                thread_id="thread-1",
                cwd="/repo",
                prompt="legacy prompt",
                events_path=str(events_path),
                status=CodexInstance.STATUS_RUNNING,
            )
            CodexInstance.objects.filter(pk=active.pk).update(
                started_at=datetime(2025, 1, 5, tzinfo=UTC)
            )
            active.refresh_from_db()

            self.assertTrue(session_entry_display._active_stream_owns_turn(active))

    def test_user_message_text_ignores_empty_text_parts_before_images(self) -> None:
        item = SimpleNamespace(
            content=[
                SimpleNamespace(root=SimpleNamespace(type="text", text="")),
                SimpleNamespace(
                    root=SimpleNamespace(
                        type="localImage",
                        path="/tmp/private/screen.png",
                    )
                ),
            ]
        )

        self.assertEqual(entry_render.user_message_text(item), "[image]")

    def test_steer_attachment_ledger_does_not_change_active_turn_marker(self) -> None:
        active = CodexInstance.objects.create(
            pid=1,
            thread_id="thread-1",
            cwd="/repo",
            prompt="initial prompt",
            events_path="/tmp/events.jsonl",
            status=CodexInstance.STATUS_RUNNING,
            input_attachment_paths=["/tmp/private/steer.png"],
        )
        entries = [
            {"kind": "user", "text": "before"},
            {"kind": "agent", "text": "before reply"},
            {"kind": "user", "text": "initial prompt"},
            {"kind": "agent", "text": "working"},
            {"kind": "user", "text": "[image]"},
            {"kind": "agent", "text": "working after steer"},
        ]

        trimmed = session_entry_display._trim_in_progress_turn(entries, active)

        self.assertEqual(
            trimmed,
            [
                {"kind": "user", "text": "before"},
                {"kind": "agent", "text": "before reply"},
            ],
        )
        self.assertEqual(
            session_entry_display._pending_user_prompt(active), "initial prompt"
        )

class SessionStreamViewTests(TestCase):
    """The SSE endpoint that mirrors a worker's events file to the browser."""

    def _make(self, **kwargs: Any) -> CodexInstance:
        defaults: dict[str, Any] = {
            "pid": 0,
            "thread_id": "thread-1",
            "cwd": "/repo",
            "prompt": "do work",
            "events_path": "/dev/null",
            "status": CodexInstance.STATUS_RUNNING,
        }
        defaults.update(kwargs)
        return CodexInstance.objects.create(**defaults)

    def test_preview_boundary_requires_a_complete_matching_event_in_the_search_window(self) -> None:
        def completion(item_id: str) -> bytes:
            item = {"type": "agentMessage", "id": item_id}
            return json.dumps({"method": "item/completed", "payload": {"item": item}}).encode()

        log = _make_rollout(self, [])
        active = self._make(events_path=str(log))
        entries = [{"history_item_id": "first"}, {"history_item_id": "last"}]
        first = completion("first") + b"\n"
        log.write_bytes(first + completion("unknown") + b"\n" + completion("last"))
        self.assertEqual(streaming.preview_boundary(active, entries), (0, len(first)))
        with patch.object(streaming, "_PREVIEW_SEARCH_BYTES", log.stat().st_size - 1):
            self.assertIsNone(streaming.preview_boundary(active, entries))

    def _stream_url(
        self,
        session_id: str,
        *,
        baseline: str = "",
        active: str = "",
        workflow: str = "",
        steering: str | None = None,
        demo: str = "",
    ) -> str:
        # Helper that builds the SSE URL with the page-render-time state
        # the view expects on every legitimate request. Tests that want
        # to exercise the stale-reload path pass an empty/wrong value.
        if steering is None:
            steering = "0" if workflow else ""
        return (
            reverse("session_stream", kwargs={"session_id": session_id})
            + f"?baseline={baseline}&active={active}&workflow={workflow}"
            + f"&steering={steering}&demo={demo}"
        )


    @patch("hitch.main.views.session_detail.reconciliation.reconcile_dead_if_due")
    @patch("hitch.main.views.session_detail.reconciliation.reconcile_dead_for_thread")
    def test_idle_reconnect_does_not_run_reconciliation(
        self,
        reconcile_thread: MagicMock,
        reconcile_global: MagicMock,
    ) -> None:
        response = self.client.get(self._stream_url("thread-idle"))
        body = b"".join(response.streaming_content)  # type: ignore[attr-defined]

        self.assertIn(b"event: reconnect", body)
        reconcile_thread.assert_not_called()
        reconcile_global.assert_not_called()


    @patch("hitch.main.runtime.streaming._POLL_INTERVAL", 0.01)
    def test_forwards_worker_events_through_view(self) -> None:
        # End-to-end through the URL routing: a RUNNING instance with
        # events on disk gets tailed, and once the status flips before the
        # response is iterated the stream drains and closes.
        with tempfile.TemporaryDirectory() as raw:
            events_path = str(Path(raw) / "events.jsonl")
            with open(events_path, "w", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({"method": "item/started", "payload": {"item": {"id": "a"}}})
                    + "\n"
                )
            instance = self._make(
                thread_id="thread-live",
                status=CodexInstance.STATUS_RUNNING,
                events_path=events_path,
            )
            response = self.client.get(
                self._stream_url(
                    "thread-live", baseline=str(instance.pk), active=str(instance.pk)
                )
            )
            # Flip the row terminal before iterating so the generator's
            # _is_done() check exits the read loop cleanly.
            instance.status = CodexInstance.STATUS_COMPLETED
            instance.save(update_fields=["status"])
            body = b"".join(response.streaming_content)  # type: ignore[attr-defined]

        self.assertIn(b"item/started", body)
        self.assertIn(b'"status": "completed"', body)


class SessionViewApprovalContextTests(TestCase):
    """The session detail view exposes POST URL templates for live
    browser prompts. Pin them so a URL refactor can't quietly break the
    streaming approval or structured-input loops."""

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True)
    def test_session_template_renders_prompt_url_templates(
        self, _mock_worker_alive: MagicMock, mock_codex: MagicMock
    ) -> None:
        ctx: MagicMock = mock_codex.return_value.__enter__.return_value
        ctx._client.thread_read.return_value = SimpleNamespace(
            thread=SimpleNamespace(
                id="thread-1",
                cwd="/repo",
                name="Sample",
                preview="",
                turns=[],
                path=None,
                updated_at=1,
            )
        )
        # The approval-url template only renders inside the
        # ``active_worker`` block (an idle session has no SSE stream and so
        # no client-side approval prompts to wire up).
        CodexInstance.objects.create(
            pid=1,
            thread_id="thread-1",
            cwd="/repo",
            prompt="hi",
            events_path="/dev/null",
            status=CodexInstance.STATUS_RUNNING,
        )

        response = self.client.get(
            reverse("session", kwargs={"session_id": "thread-1"})
        )

        self.assertEqual(response.status_code, 200)
        # The placeholder pk is ``0`` — the JS swaps it for the real
        # ApprovalRequest id when posting a decision.
        self.assertContains(
            response,
            'data-approval-url-template="' + reverse(
                "resolve_approval", kwargs={"approval_id": 0}
            ),
        )
        self.assertContains(
            response,
            'data-input-url-template="' + reverse(
                "resolve_input_request", kwargs={"input_id": 0}
            ),
        )
        script = self.client.get(reverse("session_asset", args=["session.js"]))
        self.assertContains(script, "requires_explicit_choice")
        self.assertContains(script, "requiredQuestionIds")
