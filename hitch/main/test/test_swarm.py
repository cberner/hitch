import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, override
from unittest.mock import MagicMock, patch

from django.test import TestCase, override_settings
from django.urls import reverse

from hitch.main.management.commands import codex_worker
from hitch.main.models import CodexInstance, Project, SessionMetadata, SessionPullRequest, SwarmMessage
from hitch.main.runtime import codex_pool, streaming, swarm_delivery
from hitch.main.runtime.codex_tools import ToolContext, handle_dynamic_tool_call, registered_dynamic_tool_specs
from hitch.main.sessions.session_index import update_cached_name
from hitch.main.test.support import _seed_cookies


class SwarmTests(TestCase):
    @override
    def setUp(self) -> None:
        self.project = Project.create_with_checkout(name="Main", repo_path="/repo")
        self.other = Project.create_with_checkout(name="Other", repo_path="/other")
        for name in ("alpha", "beta", "gamma", "outside"):
            project = self.other if name == "outside" else self.project
            SessionMetadata.objects.create(
                thread_id=name, codex_name=name.title(), project=project, cwd=project.repo_path,
            )
            CodexInstance.objects.create(
                thread_id=name, cwd=project.repo_path, pid=0, events_path="/dev/null",
                status=CodexInstance.STATUS_COMPLETED, model=name, approval_mode="deny_all",
                sandbox_policy="workspaceWrite", plan_mode=True,
            )

    def call(self, thread: str, tool: str, action: str, *, ok: bool = True, **kwargs: Any) -> dict[str, Any]:
        result = handle_dynamic_tool_call(
            {"tool": tool, "arguments": {"action": action, **kwargs}},
            ToolContext(thread_id=thread, cwd="/repo"),
        )
        body = result["contentItems"][0]["text"]
        self.assertEqual(result["success"], ok, body)
        data: dict[str, Any] = json.loads(body) if ok else {}
        return data

    def test_registration_and_validation(self) -> None:
        names = {tool["name"] for tool in registered_dynamic_tool_specs()}
        self.assertTrue({"message_board", "dm"} <= names)
        board = next(tool for tool in registered_dynamic_tool_specs() if tool["name"] == "message_board")
        self.assertTrue({"subscribe", "unsubscribe"} <= set(board["inputSchema"]["properties"]["action"]["enum"]))
        self.assertNotIn("propose_session", names)
        with patch("hitch.main.runtime.codex_tools.connection.close") as close:
            self.call("alpha", "dm", "list")
            close.assert_called_once_with()
        for params in (None, {"tool": 1}, {"tool": "dm", "arguments": []}):
            self.assertFalse(handle_dynamic_tool_call(params, ToolContext("/repo", "alpha"))["success"])
        self.call("missing", "dm", "sessions", ok=False)
        self.call("alpha", "message_board", "create", name="  ", ok=False)
        self.call("alpha", "message_board", "read", board_id=True, ok=False)
        self.call("alpha", "dm", "send", session_id="alpha", message="echo", ok=False)
        self.call("alpha", "dm", "send", session_id="beta", message="", ok=False)
        self.assertEqual(self.call("alpha", "dm", "list")["conversations"], [])
        SessionMetadata.objects.filter(thread_id="alpha").update(project=None)
        self.call("alpha", "message_board", "list", ok=False)

    def test_status_replaces_clears_and_follows_watch_across_surfaces(self) -> None:
        spec = next(tool for tool in registered_dynamic_tool_specs() if tool["name"] == "status")
        self.assertNotIn("maxItems", spec["inputSchema"]["properties"]["bullets"])
        context = ToolContext(thread_id="alpha", cwd="/repo")

        def update(bullets: Any, **extra: Any) -> bool:
            return bool(handle_dynamic_tool_call(
                {"tool": "status", "arguments": {"bullets": bullets, **extra}}, context,
            )["success"])

        self.assertTrue(update(["  first  ", *map(str, range(6))]))
        alpha = SessionMetadata.objects.get(thread_id="alpha")
        self.assertEqual(alpha.status_bullets, ["first", *map(str, range(6))])
        self.assertTrue(update(["<deploy>"]))
        for invalid in ("bad", [None], ["  "]):
            self.assertFalse(update(invalid))
        self.assertFalse(update([], session_id="beta"))
        self.assertFalse(handle_dynamic_tool_call(
            {"tool": "status", "threadId": "child", "arguments": {"bullets": []}}, context,
        )["success"])
        watch = SessionPullRequest.objects.create(thread_id="alpha", state={
            "watch_active": True, "watch_live": "live",
            "pr_handoff": {"pr_number": 12}, "last_pr_watch": {"status": "ready"},
        })
        ready = "PR #12 is ready to merge."
        self.assertIn(ready.encode(), b"".join(streaming.idle_stream("alpha")))
        _seed_cookies(self.client, hitch_selected_project_id=str(self.project.pk))
        SessionMetadata.objects.filter(thread_id="gamma").update(codex_thread_source="subagent")
        SessionMetadata.objects.filter(thread_id="beta").update(host_id="remote")
        CodexInstance.objects.filter(thread_id="beta").update(host_id="remote", status="running")
        response = self.client.get(reverse("swarm"))
        self.assertContains(response, ready)
        self.assertContains(response, "&lt;deploy&gt;")
        self.assertNotContains(response, "Outside")
        self.assertNotContains(response, "Gamma")
        self.assertLess(response.content.index(b"Beta"), response.content.index(b"Alpha"))
        watch.state["last_pr_watch"]["status"] = "pending"
        watch.save()
        fragment = self.client.get(reverse("swarm"), {"fragment": "1"})
        self.assertNotContains(fragment, ready)
        self.assertContains(fragment, "&lt;deploy&gt;")
        watch.state.update(watch_active=False, last_pr_watch={"status": "ready"})
        watch.save()
        self.assertNotIn(ready.encode(), b"".join(streaming.idle_stream("alpha")))
        self.assertTrue(update([]))
        self.assertNotIn(b"deploy", b"".join(streaming.idle_stream("alpha")))
        SessionMetadata.objects.filter(thread_id="alpha").update(codex_archived=True)
        self.assertFalse(update(["new"]))
        self.assertNotContains(self.client.get(reverse("swarm")), "Alpha")

    def test_project_boards_preserve_history_without_waking_sessions(self) -> None:
        board = self.call("alpha", "message_board", "create", name=" Updates ")
        self.assertEqual(board["name"], "Updates")
        key = board["board_id"]
        self.call("alpha", "message_board", "create", name="Updates", ok=False)
        self.assertEqual(self.call("beta", "message_board", "list")["boards"], [board])
        self.assertEqual(self.call("outside", "message_board", "list")["boards"], [])
        for action in ("post", "archive", "read", "subscribe", "unsubscribe"):
            self.call("outside", "message_board", action, board_id=key, message="no", ok=False)
        first = self.call("beta", "message_board", "post", board_id=key, message="first")
        self.call("alpha", "message_board", "post", board_id=key, message="next")
        self.call("beta", "message_board", "archive", board_id=key)
        self.call("beta", "message_board", "post", board_id=key, message="late", ok=False)
        history = self.call("gamma", "message_board", "read", board_id=key, after_id=first["message_id"])
        self.assertTrue(history["archived"])
        self.assertEqual([row["message"] for row in history["messages"]], ["next"])
        self.assertFalse(SwarmMessage.objects.filter(recipient__isnull=False).exists())

    def test_subscription_wakes_idle_once_with_paginated_read(self) -> None:
        key = self.call("alpha", "message_board", "create", name="Updates")["board_id"]

        def board(thread: str, action: str, **kwargs: Any) -> dict[str, Any]:
            return self.call(thread, "message_board", action, board_id=key, **kwargs)

        old = board("alpha", "post", message="old")["message_id"]
        self.assertEqual(board("beta", "subscribe")["after_id"], old)
        self.assertTrue(self.call("beta", "message_board", "list")["boards"][0]["subscribed"])
        self.assertFalse(self.call("alpha", "message_board", "list")["boards"][0]["subscribed"])
        own = board("beta", "post", message="own")["message_id"]
        with (
            patch.object(swarm_delivery, "_is_allowed_session_cwd", return_value=True),
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_EVENTS_DIR=Path(raw)),
            patch.object(codex_pool, "_launch_worker_process", return_value=SimpleNamespace(pid=0)) as spawn,
        ):
            swarm_delivery.deliver_pending()
            spawn.assert_not_called()
            for i in range(51):
                board("alpha", "post", message=f"update {i}")
            self.assertEqual(board("beta", "subscribe")["after_id"], own)
            swarm_delivery.deliver_pending()
            swarm_delivery.deliver_pending()
            spawn.assert_called_once()
        worker = CodexInstance.objects.get(pk=spawn.call_args.kwargs["instance_id"])
        self.assertEqual((worker.thread_id, worker.agent_kind, worker.model), ("beta", "swarm_board", "beta"))
        self.assertTrue(worker.plan_mode)
        self.assertNotIn("update 0", worker.prompt)
        args = {"action": "read", "board_id": key, "after_id": own}
        self.assertIn(json.dumps(args), worker.prompt)
        page = self.call("beta", "message_board", **args)
        self.assertTrue(page["has_more"])
        self.assertEqual(page["messages"][0]["message"], "update 0")
        last = board("beta", "read", after_id=page["messages"][-1]["id"])
        self.assertFalse(last["has_more"])
        self.assertEqual([row["message"] for row in last["messages"]], ["update 50"])

    def test_notice_waits_for_ack_and_keeps_posts_during_delivery(self) -> None:
        key = self.call("alpha", "message_board", "create", name="Release")["board_id"]
        self.call("beta", "message_board", "subscribe", board_id=key)
        first = self.call("alpha", "message_board", "post", board_id=key, message="one")["message_id"]
        worker = CodexInstance.objects.get(thread_id="beta")
        worker.status = CodexInstance.STATUS_RUNNING
        worker.save()
        responses = [codex_pool.PendingSteer(worker, "id"), True]
        with (
            patch.object(codex_pool, "steer_instance", side_effect=responses) as send,
            patch.object(codex_pool, "swarm_steer_status", side_effect=[None, True]) as ack,
        ):
            swarm_delivery.deliver_pending()
            self.assertIn('"after_id": 0', send.call_args.kwargs["prompt"])
            self.call("gamma", "message_board", "post", board_id=key, message="two")
            swarm_delivery.deliver_pending()
            swarm_delivery.deliver_pending()
            send.assert_called_once()
            ack.assert_called_with(worker, send.call_args.kwargs["swarm_id"])
            swarm_delivery.deliver_pending()
            swarm_delivery.deliver_pending()
            self.assertEqual(send.call_count, 2)
            self.assertIn(f'"after_id": {first}', send.call_args.kwargs["prompt"])
        self.assertEqual(len(self.call("beta", "message_board", "read", board_id=key, after_id=0)["messages"]), 2)

    def test_worker_skips_cancelled_notices_already_in_control_file(self) -> None:
        worker = CodexInstance.objects.get(thread_id="beta")
        turn = MagicMock()
        with (
            tempfile.TemporaryDirectory() as raw,
            patch.object(codex_pool, "_pid_is_instance_worker", return_value=True),
            patch("hitch.main.runtime.codex_pool.os.kill") as signal_worker,
        ):
            worker.status = CodexInstance.STATUS_RUNNING
            worker.pid = 123
            worker.events_path = str(Path(raw) / "events.jsonl")
            worker.save()
            boards = []
            for name in ("unsubscribe", "archive", "keep"):
                key = self.call("alpha", "message_board", "create", name=name)["board_id"]
                boards.append(key)
                self.call("beta", "message_board", "subscribe", board_id=key)
                self.call("alpha", "message_board", "post", board_id=key, message="new")
            swarm_delivery.deliver_pending()
            self.assertEqual(signal_worker.call_count, 3)
            self.call("beta", "message_board", "unsubscribe", board_id=boards[0])
            self.call("alpha", "message_board", "archive", board_id=boards[1])
            codex_worker._drain_steer_requests(
                turn, instance=worker, control_path=codex_pool.control_path_for(worker), control_offset=0,
            )
            turn.steer.assert_called_once()
            self.assertIn(f'"board_id": {boards[2]}', turn.steer.call_args.args[0].text)
            swarm_delivery.deliver_pending()
            self.assertEqual(signal_worker.call_count, 3)

    def test_notice_scope_and_cancellation(self) -> None:
        key = self.call("alpha", "message_board", "create", name="Changes")["board_id"]
        recipient = SessionMetadata.all_hosts.filter(thread_id="beta")
        recipient.update(host_id="other")
        CodexInstance.objects.filter(thread_id="beta").update(host_id="other", status="running")
        with override_settings(HITCH_HOST_ID="other"):
            self.call("beta", "message_board", "subscribe", board_id=key)
        with patch.object(codex_pool, "steer_instance", return_value=True) as steer:
            for action in ("read", "unsubscribe", "deliver", "archive"):
                self.call("alpha", "message_board", "post", board_id=key, message="new")
                swarm_delivery.deliver_pending()
                with override_settings(HITCH_HOST_ID="other"):
                    recipient.update(project=self.other)
                    swarm_delivery.deliver_pending()
                    steer.assert_not_called()
                    recipient.update(project=self.project)
                    if action == "deliver":
                        swarm_delivery.deliver_pending()
                        steer.assert_called_once()
                        self.assertEqual(steer.call_args.kwargs["expected_thread_id"], "beta")
                        steer.reset_mock()
                        continue
                    self.call("beta", "message_board", action, board_id=key)
                    swarm_delivery.deliver_pending()
                    self.call("beta", "message_board", "subscribe", board_id=key, ok=action != "archive")
            steer.assert_not_called()

    def test_private_pair_and_discovery(self) -> None:
        SessionMetadata.objects.filter(thread_id="gamma").update(codex_archived=True)
        self.assertEqual(self.call("alpha", "dm", "sessions")["sessions"], [{"session_id": "beta", "name": "Beta"}])
        for peer in ("outside", "gamma"):
            self.call("alpha", "dm", "send", session_id=peer, message="hello", ok=False)
        SessionMetadata.objects.filter(thread_id="gamma").update(codex_archived=False)
        first = self.call("beta", "dm", "send", session_id="alpha", message="hello")
        reply = self.call("alpha", "dm", "send", session_id="beta", message="hi")
        self.assertEqual(first["board_id"], reply["board_id"])
        self.assertEqual(self.call("beta", "dm", "list")["conversations"][0]["session_id"], "alpha")
        history = self.call("alpha", "dm", "read", session_id="beta")
        self.assertEqual(history["name"], "Beta to Alpha")
        self.assertEqual([row["message"] for row in history["messages"]], ["hello", "hi"])
        self.assertEqual(self.call("gamma", "dm", "list")["conversations"], [])
        self.call("gamma", "dm", "read", session_id="alpha", ok=False)
        self.assertEqual(self.call("alpha", "message_board", "list")["boards"], [])
        self.call("gamma", "message_board", "read", board_id=first["board_id"], ok=False)
        self.call("alpha", "message_board", "subscribe", board_id=first["board_id"], ok=False)

    def test_dm_titles_follow_renames_without_changing_the_pair(self) -> None:
        dm = self.call("beta", "dm", "send", session_id="alpha", message="hello")
        self.assertEqual(dm["name"], "Beta to Alpha")
        update_cached_name("beta", "Gamma")
        update_cached_name("alpha", "New recipient")
        reply = self.call("alpha", "dm", "send", session_id="beta", message="hi")
        self.assertEqual(reply["board_id"], dm["board_id"])
        self.assertEqual(reply["name"], "Gamma to New recipient")
        other = self.call("gamma", "dm", "send", session_id="alpha", message="separate")
        self.assertEqual(other["name"], reply["name"])
        self.assertNotEqual(other["board_id"], dm["board_id"])
        listed = self.call("alpha", "dm", "list")["conversations"]
        self.assertEqual([(row["session_id"], row["name"]) for row in listed], [
            ("gamma", "Gamma to New recipient"), ("beta", "Gamma to New recipient"),
        ])
        history = self.call("alpha", "dm", "read", session_id="beta")
        self.assertEqual(history["name"], reply["name"])
        self.assertEqual([row["message"] for row in history["messages"]], ["hello", "hi"])
        SessionMetadata.objects.filter(thread_id="beta").update(project=self.other, codex_name="Private")
        self.assertNotIn("Private", self.call("alpha", "dm", "read", session_id="beta")["name"])

    def test_cross_host_swarm_uses_recipient_daemon(self) -> None:
        SessionMetadata.objects.filter(thread_id="beta").update(host_id="other")
        CodexInstance.objects.filter(thread_id="beta").update(host_id="other", status="running")
        board = self.call("alpha", "message_board", "create", name="Release")
        self.call("beta", "dm", "list", ok=False)
        self.assertIn({"name": "Beta", "session_id": "beta"}, self.call("alpha", "dm", "sessions")["sessions"])
        dm = self.call("alpha", "dm", "send", session_id="beta", message="ready")
        with patch.object(codex_pool, "steer_instance", return_value=True) as steer:
            swarm_delivery.deliver_pending()
            steer.assert_not_called()
            self.assertIsNone(SwarmMessage.objects.get().delivered_at)
            with override_settings(HITCH_HOST_ID="other"):
                self.assertEqual(self.call("beta", "message_board", "list")["boards"], [board])
                self.assertEqual(self.call("beta", "dm", "read", session_id="alpha")["board_id"], dm["board_id"])
                swarm_delivery.deliver_pending()
                swarm_delivery.deliver_pending()
                steer.assert_called_once()
                self.assertEqual(steer.call_args.kwargs["expected_thread_id"], "beta")
                reply = self.call("beta", "dm", "send", session_id="alpha", message="ack")
                self.assertEqual(reply["board_id"], dm["board_id"])
        self.assertEqual(SwarmMessage.objects.filter(delivered_at=None).get().recipient_id,
                         SessionMetadata.objects.get(thread_id="alpha").pk)

    def test_steer_retries_then_delivers_once_in_order(self) -> None:
        for body in ("one", "two"):
            self.call("alpha", "dm", "send", session_id="beta", message=body)
        workers = CodexInstance.objects.filter(thread_id="beta")
        workers.update(status=CodexInstance.STATUS_STARTING)
        with patch.object(codex_pool, "steer_instance", side_effect=[None, True, True]) as steer:
            swarm_delivery.deliver_pending()
            steer.assert_not_called()
            workers.update(status=CodexInstance.STATUS_RUNNING)
            for _ in range(4):
                swarm_delivery.deliver_pending()
        self.assertEqual([call.kwargs["prompt"] for call in steer.call_args_list], [
            f"[Swarm DM from session Alpha (alpha)]\n\n{text}" for text in ("one", "one", "two")
        ])
        self.assertFalse(SwarmMessage.objects.filter(delivered_at=None).exists())

    def test_unacknowledged_dm_waits_for_ack_or_worker_exit(self) -> None:
        worker = CodexInstance.objects.get(thread_id="beta")
        for body in ("delayed", "stopped"):
            self.call("alpha", "dm", "send", session_id="beta", message=body)
        with (
            tempfile.TemporaryDirectory() as raw,
            patch.object(codex_pool, "_pid_is_instance_worker", return_value=True),
            patch("hitch.main.runtime.codex_pool.os.kill") as signal_worker,
            patch.object(swarm_delivery, "_is_allowed_session_cwd", return_value=True),
            patch.object(codex_pool, "_spawn_turn") as spawn,
        ):
            worker.status = CodexInstance.STATUS_RUNNING
            worker.pid = 123
            worker.events_path = str(Path(raw) / "events.jsonl")
            worker.save()
            for _ in range(3):
                swarm_delivery.deliver_pending()
            signal_worker.assert_called_once()
            self.assertFalse(SwarmMessage.objects.filter(delivered_at__isnull=False).exists())
            request = json.loads(codex_pool.control_path_for(worker).read_text())
            ack = {"op": "steer_ack", "id": request["id"], "delivered": False}
            codex_pool._append_control_request(worker, ack)
            swarm_delivery.deliver_pending()
            swarm_delivery.deliver_pending()
            self.assertEqual(signal_worker.call_count, 2)
            codex_pool._append_control_request(worker, {**ack, "delivered": True})
            swarm_delivery.deliver_pending()
            self.assertIsNotNone(SwarmMessage.objects.get(body="delayed").delivered_at)
            swarm_delivery.deliver_pending()
            self.assertEqual(signal_worker.call_count, 3)
            self.assertIsNone(SwarmMessage.objects.get(body="stopped").delivered_at)
            worker.status = CodexInstance.STATUS_COMPLETED
            worker.save()
            swarm_delivery.deliver_pending()
            swarm_delivery.deliver_pending()
            spawn.assert_called_once()
            self.assertIn("stopped", spawn.call_args.kwargs["prompt"])
            self.assertIsNotNone(SwarmMessage.objects.get(body="stopped").delivered_at)

    def test_idle_delivery_rechecks_project_and_uses_recipient_settings(self) -> None:
        self.call("alpha", "dm", "send", session_id="beta", message="Ready?")
        recipient = SessionMetadata.objects.filter(thread_id="beta")
        with (
            patch.object(swarm_delivery, "_is_allowed_session_cwd", return_value=True),
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_EVENTS_DIR=Path(raw)),
            patch.object(codex_pool, "_launch_worker_process", return_value=SimpleNamespace(pid=0)) as spawn,
        ):
            recipient.update(project=self.other)
            swarm_delivery.deliver_pending()
            recipient.update(project=self.project, codex_archived=True)
            swarm_delivery.deliver_pending()
            spawn.assert_not_called()
            recipient.update(codex_archived=False)
            swarm_delivery.deliver_pending()
            swarm_delivery.deliver_pending()
        spawn.assert_called_once()
        worker = CodexInstance.objects.get(pk=spawn.call_args.kwargs["instance_id"])
        self.assertEqual(worker.thread_id, "beta")
        self.assertEqual(worker.agent_kind, "swarm_dm")
        self.assertEqual(worker.model, "beta")
        self.assertEqual(worker.approval_mode, "deny_all")
        self.assertEqual(worker.sandbox_policy, "workspaceWrite")
        self.assertTrue(worker.plan_mode)
        self.assertEqual(worker.prompt, "[Swarm DM from session Alpha (alpha)]\n\nReady?")
        self.assertIsNotNone(SwarmMessage.objects.get().delivered_at)

    def test_archive_dm_requires_both_sessions_and_next_send_reopens_history(self) -> None:
        key = self.call("alpha", "dm", "send", session_id="beta", message="original")["board_id"]
        url = reverse("archive_swarm_board", args=[key])
        tab = reverse("swarm", query={"board": key})
        self.assertEqual(self.client.get(url).status_code, 405)
        SessionMetadata.objects.filter(thread_id="alpha").update(codex_archived=True)
        self.assertContains(self.client.get(tab), 'disabled aria-describedby="archive-hint"')
        self.client.post(url)
        SessionMetadata.objects.filter(thread_id="beta").update(codex_archived=True)
        fragment = self.client.get(tab + "&fragment=1")
        self.assertContains(fragment, f'formaction="{url}"')
        self.assertNotContains(fragment, "disabled")
        archived = self.client.post(url, follow=True)
        self.assertContains(archived, "Archived Direct messages")
        self.assertContains(archived, "original")
        self.assertNotContains(archived, 'formaction=')
        self.assertContains(archived, f'href="?board={key}#conversation"', count=1)

        SessionMetadata.objects.filter(project=self.project).update(codex_archived=False)
        with patch("hitch.main.runtime.swarm_delivery.turn_startup.claim_or_active") as claim:
            swarm_delivery.deliver_pending()
            claim.assert_not_called()
        self.assertTrue(self.call("beta", "dm", "read", session_id="alpha")["archived"])
        reply = self.call("beta", "dm", "send", session_id="alpha", message="reply")
        self.assertEqual(reply["board_id"], key)
        self.assertFalse(reply["archived"])
        history = self.call("alpha", "dm", "read", session_id="beta")
        self.assertEqual([row["message"] for row in history["messages"]], ["original", "reply"])

    def test_archive_board_checks_all_posters_and_current_watchers_on_submit(self) -> None:
        key = self.call("gamma", "message_board", "create", name="Updates")["board_id"]
        url = reverse("archive_swarm_board", args=[key])
        tab = reverse("swarm", query={"board": key})
        self.call("alpha", "message_board", "post", board_id=key, message="first")
        self.call("beta", "message_board", "post", board_id=key, message="last")
        SessionMetadata.objects.filter(thread_id="beta").update(codex_archived=True)
        self.assertContains(self.client.get(tab), "disabled aria-describedby")
        self.client.post(url)
        SessionMetadata.objects.filter(thread_id="alpha").update(codex_archived=True)
        self.assertNotContains(self.client.get(tab), "disabled aria-describedby")
        self.call("gamma", "message_board", "subscribe", board_id=key)
        self.assertContains(self.client.post(url, follow=True), "disabled aria-describedby")
        self.call("gamma", "message_board", "unsubscribe", board_id=key)
        self.assertNotContains(self.client.get(tab), "disabled aria-describedby")
        self.call("gamma", "message_board", "subscribe", board_id=key)
        SessionMetadata.objects.filter(thread_id="gamma").update(codex_archived=True)
        archived = self.client.post(url, follow=True)
        self.assertContains(archived, "Archived Message board")
        self.assertContains(archived, "first")
        self.assertFalse(archived.context["selected"].subscriptions.exists())

    def test_project_filtered_tab(self) -> None:
        url = reverse("swarm")
        self.assertContains(self.client.get(url), "Ask a session")
        self.assertEqual(self.client.get("/inbox/").status_code, 404)
        self.assertEqual(self.client.post(url).status_code, 405)
        board = self.call("alpha", "message_board", "create", name="Announcements")
        self.call("alpha", "message_board", "archive", board_id=board["board_id"])
        hidden = self.call("outside", "message_board", "create", name="Hidden")
        dm = self.call("alpha", "dm", "send", session_id="beta", message="<script>bad()</script>")
        _seed_cookies(self.client, hitch_selected_project_id=str(self.project.pk))
        response = self.client.get(url, {"board": dm["board_id"]})
        for text in ("Announcements", "Queued", "&lt;script&gt;", "/sessions/alpha/", "/sessions/beta/"):
            self.assertContains(response, text)
        self.assertNotContains(response, "Hidden")
        self.assertEqual(self.client.get(url, {"board": hidden["board_id"]}).status_code, 404)
        self.assertEqual(self.client.post(reverse("archive_swarm_board", args=[hidden["board_id"]])).status_code, 404)
        self.call("beta", "dm", "send", session_id="alpha", message="Reply")
        update_cached_name("alpha", "Build & test")
        SessionMetadata.objects.filter(thread_id="beta").update(codex_name="", codex_display_title="Review")
        fragment = self.client.get(url, {"board": dm["board_id"], "fragment": "1"})
        self.assertNotContains(fragment, "Alpha")
        self.assertNotContains(fragment, "Beta")
        for thread, title in (("alpha", "Build &amp; test"), ("beta", "Review")):
            self.assertContains(fragment, f'<span class="channel-title" title="{title}">')
            self.assertContains(fragment, f'href="/sessions/{thread}/" title="{thread}">{title}</a>', count=2)
        self.assertNotContains(fragment, "<html")
        self.assertContains(fragment, "Reply")
        self.assertLess(fragment.content.index(b"Reply"), fragment.content.index(b"bad()"))
