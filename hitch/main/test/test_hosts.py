import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from queue import Empty
from types import SimpleNamespace
from typing import override
from unittest.mock import MagicMock, patch

from django.contrib.auth import get_user_model
from django.contrib.auth.models import AnonymousUser
from django.core.exceptions import ImproperlyConfigured
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import IntegrityError, OperationalError, connection
from django.http import StreamingHttpResponse
from django.test import LiveServerTestCase, RequestFactory, TestCase, TransactionTestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.utils import timezone

from hitch.main import swarm
from hitch.main.management.commands import codex_worker, hitch_daemon
from hitch.main.models import ApprovalRequest, CodexInstance, Project, SessionMetadata, UserSettings
from hitch.main.runtime import (
    api,
    app_server_pool,
    codex_events,
    daemon_client,
    host_refresh,
    host_tasks,
    quota_watch,
    rate_limit,
    reconciliation,
    routing,
    shared,
    streaming,
)
from hitch.main.sessions import (
    agent_status,
    execution_settings,
    session_index,
    session_settings,
    session_stage_refresh,
    token_usage,
    turn_startup,
)
from hitch.main.sessions.session_metadata_display import _session_row_for_metadata
from hitch.main.test.support import _git, _init_repo, _make_model, _make_project, _seed_cookies
from hitch.main.views import common
from hitch.main.views import settings as settings_views
from hitch.main.workflows import pr_tracking
from hitch.settings.hosts import host_tokens

_HOSTS = ["a", "b"]
_KEY = "x" * 48


@override_settings(HITCH_DAEMONS={"b": _KEY})
class DaemonTests(TransactionTestCase):
    @override_settings(HITCH_SERVER_URL="https://example.test")
    def test_daemon_renews_long_polls_immediately_and_throttles_fast_empty_replies(self) -> None:
        with (
            patch.object(hitch_daemon, "post", side_effect=[b"", b"", KeyboardInterrupt]),
            patch.object(hitch_daemon, "time") as clock,
            self.assertRaises(KeyboardInterrupt),
        ):
            clock.monotonic.side_effect = [0, 5, 5, 5.125, 5.25]
            hitch_daemon.Command().handle()
        clock.sleep.assert_called_once_with(0.125)

    def test_long_poll_wakes_only_the_latest_poll_for_the_owner(self) -> None:
        registered = threading.Event()

        def condition(lock: threading.Lock) -> threading.Condition:
            # Registration and enqueue both hold the queue lock.
            registered.set()
            return threading.Condition(lock)

        request = RequestFactory().post(
            "/_hitch/v1/poll/", HTTP_X_HITCH_HOST="b", HTTP_AUTHORIZATION=f"Bearer {_KEY}",
        )
        with (
            patch.dict(routing._seen),
            patch.dict(routing._jobs),
            patch.object(routing, "Condition", side_effect=condition),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            first = pool.submit(routing._poll, "b")
            self.assertTrue(registered.wait(2))
            self.assertTrue(routing.online("b"))
            registered.clear()
            current = pool.submit(routing.daemon_api, request, "poll")
            self.assertTrue(registered.wait(2))
            self.assertEqual(first.result(timeout=2), b"")
            routing._enqueue(routing.Job("c", b"other"))
            self.assertEqual(routing._poll("c"), b"other")
            routing._enqueue(routing.Job("b", b"mine"))
            self.assertEqual(current.result(timeout=2).content, b"mine")
            self.assertFalse(routing._waiters)
            with patch.object(routing, "_POLL_SECONDS", 0):
                self.assertEqual(routing._poll("b"), b"")
            self.assertFalse(routing._waiters)
            routing._seen["b"] -= routing._OFFLINE_SECONDS
            self.assertFalse(routing.online("b"))

    def test_poll_at_stream_capacity_still_claims_queued_work(self) -> None:
        with (
            patch.dict(routing._seen),
            patch.dict(routing._jobs),
            patch("hitch.main.runtime.streaming.LONG_REQUEST_SLOTS", threading.BoundedSemaphore(0)),
            patch.object(routing, "Condition") as condition,
        ):
            self.assertEqual(routing._poll("b"), b"")
            routing._enqueue(routing.Job("b", b"work"))
            self.assertEqual(routing._poll("b"), b"work")
            condition.assert_not_called()

    def test_daemon_rejects_non_session_pages_and_reports_task_errors(self) -> None:
        handler = MagicMock()
        info = {
            "id": "job", "path": "/sessions/new/", "method": "GET", "scheme": "https",
            "headers": {}, "settings": {}, "guest_model_unset": False, "offline": [],
        }
        with patch.object(hitch_daemon, "post") as send:
            hitch_daemon._serve(handler, info, b"")
            self.assertIn(b'"status": 503', send.call_args.args[1])
            hitch_daemon._serve(handler, {**info, "task": "projects/destination", "arguments": {"name": ".."}}, b"")
            self.assertIn(b"ProjectSyncError", send.call_args.args[1])
            with self.assertLogs(hitch_daemon.logger, "ERROR"):
                hitch_daemon._serve(handler, {**info, "task": "account/cleanup", "arguments": {"extra": 1}}, b"")
            self.assertIn(b'"failed": true', send.call_args.args[1])
        handler.get_response.assert_not_called()

    def test_api_contract(self) -> None:
        for handler in [*api._handlers.values(), *host_tasks._handlers.values()]:
            api._schema(handler)
        for operation in ("workers/find", "poll", "reply", "session"):
            self.assertEqual(self.client.post(f"/_hitch/v1/{operation}/").status_code, 403)
        headers = {"X-Hitch-Host": "b", "Authorization": f"Bearer {_KEY}"}
        raw = {"op": "execute", "sql": "SELECT 1", "params": []}
        for endpoint in ("daemon/state", "v1/state", "v1/transactions/begin"):
            response = self.client.post(f"/_hitch/{endpoint}/", raw, content_type="application/json", headers=headers)
            self.assertEqual(response.status_code, 404)
        url = "/_hitch/v1/workers/find/"
        self.assertEqual(self.client.post(url, raw, headers=headers).status_code, 415)
        for payload in (raw, {"instance_id": True}, {"instance_id": 1, "host": "a"}):
            response = self.client.post(url, payload, content_type="application/json", headers=headers)
            self.assertEqual(response.status_code, 400)

        response = self.client.post(
            "/_hitch/v1/usage/checked-batch/", {"thread_ids": ["ok", 42]},
            content_type="application/json", headers=headers,
        )
        self.assertEqual(response.status_code, 400)

    @override_settings(HITCH_SERVER_URL="https://example.test")
    def test_lost_write_response_is_not_replayed(self) -> None:
        with (
            patch.object(daemon_client, "post", side_effect=OSError) as post,
            self.assertRaises(OperationalError),
        ):
            shared.claim(42, 1234)
        post.assert_called_once()
        operation, body = post.call_args.args
        self.assertEqual(operation, "workers/claim")
        self.assertEqual(json.loads(body), {"instance_id": 42, "pid": 1234})

    def _send_from_b(self, operation: str, body: bytes) -> bytes:
        with override_settings(HITCH_SERVER_URL=""):
            response = self.client.post(
                f"/_hitch/v1/{operation}/", body, content_type="application/json",
                HTTP_X_HITCH_HOST="b", HTTP_AUTHORIZATION=f"Bearer {_KEY}",
            )
            self.assertIn(response.status_code, (200, 409, 422), operation)
            return response.content

    def test_remote_status_and_cached_pane(self) -> None:
        SessionMetadata.objects.create(thread_id="local", status_bullets=["private"])
        SessionMetadata.all_hosts.create(thread_id="remote", host_id="b")
        SessionMetadata.all_hosts.create(thread_id="archived", host_id="b", codex_archived=True)
        worker = CodexInstance.all_hosts.create(thread_id="remote", host_id="b", pid=42, status="running")
        with override_settings(HITCH_SERVER_URL="https://example.test"), patch.object(
            daemon_client, "post", side_effect=self._send_from_b,
        ):
            self.assertFalse(agent_status.replace("local", ["wrong host"]))
            self.assertEqual(agent_status.for_thread("local"), [])
            self.assertFalse(agent_status.replace("archived", ["stale"]))
            self.assertTrue(agent_status.replace("remote", ["  Shipping  "]))
            with self.assertRaises(ValueError):
                agent_status.replace("remote", ["   "])
            self.assertEqual(agent_status.for_thread("remote"), ["Shipping"])
            for method, payload in (
                (codex_events.GOAL_UPDATED_METHOD, {"goal": {"objective": "Ship", "tokensUsed": 12}}),
                (codex_events.TASK_PLAN_UPDATED_METHOD, {"plan": [{"step": "Test"}]}),
            ):
                codex_events.cache_pane_event(worker, {
                    "method": method, "payload": {"threadId": worker.thread_id, **payload},
                })
            worker.status = CodexInstance.STATUS_COMPLETED
            worker.ended_at = timezone.now()
            codex_worker._commit_terminal_status(worker)
            self.assertFalse(shared.finish(worker.pk, "failed", timezone.now(), "late", pane_events={}))
            goal, plan = codex_events.cached_pane("remote")
            self.assertEqual(goal and goal.tokens_used, 12)
            self.assertEqual(plan and plan.steps[0].step, "Test")
            self.assertTrue(agent_status.replace("remote", []))
            self.assertEqual(agent_status.for_thread("remote"), [])
        self.assertEqual(agent_status.for_thread("local"), ["private"])
        self.assertEqual(codex_events.cached_pane("remote"), (None, None))

    def test_remote_operations_use_authenticated_host(self) -> None:
        local = CodexInstance.objects.create(thread_id="local", pid=0)
        user = get_user_model().objects.create_user("viewer")
        remote = CodexInstance.all_hosts.create(thread_id="remote", host_id="b", pid=0, status="starting")
        with override_settings(HITCH_SERVER_URL="https://example.test"), patch.object(
            daemon_client, "post", side_effect=self._send_from_b,
        ):
            settings_views._create_project("original", "/repo", "")
            with self.assertRaises(IntegrityError):
                settings_views._create_project("duplicate", "/repo", "")
            self.assertEqual([p.name for p in shared.projects()], ["original"])
            self.assertIsNone(shared.find(local.pk))
            self.assertFalse(shared.claim(local.pk, 123))
            session = session_index.upsert_local_session(thread_id="remote", cwd="/repo")
            self.assertEqual(session.host_id, "b")
            self.assertEqual(shared.session("remote"), session)
            self.assertTrue(shared.claim(remote.pk, 321))
            self.assertEqual(shared.worker(remote.pk).pid, 321)
            approval = codex_worker._create_pending_approval(instance_id=remote.pk, method="test", params={})
            self.assertEqual(codex_worker._read_decision(approval), ("", None))
            codex_worker._record_live_approval_decision(approval, "decline")
            self.assertEqual(codex_worker._read_decision(approval), ("decline", None))
            self.assertTrue(shared.finish(remote.pk, "completed", timezone.now(), ""))
            self.assertFalse(shared.finish(remote.pk, "failed", timezone.now(), "late"))
            self.assertEqual(shared.worker(remote.pk).status, "completed")
            self.assertTrue(rate_limit.claim("test", min_interval=timedelta(seconds=30), now=timezone.now()))
            self.assertFalse(rate_limit.claim("test"))
            self.assertEqual(quota_watch._watchers(), [])
            self.assertEqual(session_stage_refresh._thread_ids_awaiting_input(["remote"]), set())
            preflight = pr_tracking.ordinary_pr_watch_preflight(thread_id="remote", requested_pr={})
            self.assertTrue(preflight.requires_checkout_validation)
            watch, _ = pr_tracking.begin_pr_watch_invocation(
                thread_id="remote", cwd="/repo", instance_id=remote.pk, user_message_index=1,
                agent_kind="", requested_pr={"url": "https://github.com/org/repo/pull/1"},
                ordinary_preflight=preflight,
            )
            self.assertIsNotNone(watch)
            self.assertFalse(pr_tracking.watch_registration_cancelled(watch))
            resolved = execution_settings.save_session_approval(
                "remote", cwd="/repo", override="", defaults=execution_settings.RequestApproval("prompt_user"),
            )
            self.assertEqual(resolved.mode, "prompt_user")
            values = session_settings._settings_values_for_user(session_settings._settings_for_user(user.pk))
            session_settings._save_user_settings(user, values._replace(model="remote"))
            self.assertEqual(session_settings._settings_for_user(user.pk).model, "remote")
            with self.assertRaises(swarm.SwarmError):
                swarm.dm("remote", {"action": "sessions"})
        self.assertFalse(SessionMetadata.objects.filter(thread_id="remote").exists())


@override_settings(HITCH_HOSTS=["a", "b", "c"], HITCH_HOST_ID="a", HITCH_DAEMONS={"b": _KEY, "c": "y" * 48})
class SessionRoutingTests(LiveServerTestCase):
    def test_only_the_selected_host_can_reply_to_a_worker(self) -> None:
        project = _make_project()
        SessionMetadata.objects.create(thread_id="caller", project=project)
        SessionMetadata.all_hosts.create(thread_id="target", project=project, host_id="b")
        body = json.dumps({"caller": "caller", "args": {"action": "read", "session_id": "target"}}).encode()
        with (
            patch.dict(os.environ, HITCH_BIND=self.live_server_url.removeprefix("http://")),
            patch.dict(routing._seen, {"b": time.monotonic()}),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            response = pool.submit(daemon_client.post, "session", body)
            header, _, payload = routing._poll("b").partition(b"\n")
            info = json.loads(header)
            self.assertEqual(info["session_caller_host"], "a")
            self.assertEqual(payload, body)
            reply = json.dumps({"id": info["id"], "done": True}).encode()
            for host, key, status in (("c", "y" * 48, 410), ("b", _KEY, 200)):
                result = self.client.post(
                    "/_hitch/v1/reply/", reply + b"\n" + json.dumps({"host": host}).encode(),
                    content_type="application/octet-stream",
                    HTTP_X_HITCH_HOST=host, HTTP_AUTHORIZATION=f"Bearer {key}",
                )
                self.assertEqual(result.status_code, status)
            data = response.result(timeout=2)
            pool.submit(lambda: daemon_client._local.connection.close()).result(timeout=2)
            self.assertEqual(json.loads(data), {"host": "b"})
            self.assertNotIn(info["id"], routing._jobs)


@override_settings(HITCH_HOSTS=_HOSTS, HITCH_HOST_ID="a")
class HostTests(TestCase):
    @override
    def setUp(self) -> None:
        self.project = _make_project()
        with override_settings(HITCH_HOST_ID="b"):
            session_index.mark_synced(archived=False, complete=True)
            self.remote = SessionMetadata.objects.create(
                thread_id="remote", project=self.project, cwd="/work", codex_path="/same/file",
                codex_updated_at=timezone.now(), derived_stage="qa", derived_stage_source_mtime_ns=123,
            )
            self.worker = CodexInstance.objects.create(
                thread_id="remote", pid=999999, cwd="/work", events_path="/same/events",
                status="running", approval_mode="prompt_user", approval_mode_live_editable=True,
            )

    def test_host_configuration_and_unavailable_owner(self) -> None:
        raw = json.dumps({"b": _KEY})
        self.assertEqual(host_tokens(raw, "a", "", ""), {"b": _KEY})
        for config in ((raw, "", ""), ("", "http://host", _KEY), ("", "https://host", "short")):
            with self.assertRaises(ImproperlyConfigured):
                host_tokens(config[0], "b", config[1], config[2])
        self.assertEqual(self.client.post("/sessions/remote/stop/?host=a").status_code, 503)
        self.assertEqual(self.client.get("/sessions/new/?host=unknown").status_code, 503)
        self.assertEqual(self.client.get("/sessions/remote/").status_code, 503)
        self.assertTrue(self.worker.is_active)

    def test_auto_select_by_active_turns_and_override(self) -> None:
        factory = RequestFactory()
        request = factory.get("/sessions/new/")
        request.user = AnonymousUser()
        with patch.dict(routing._seen, {"b": time.monotonic()}):
            self.assertEqual(routing._owner(request), "a")
            CodexInstance.all_hosts.update(host_id="a", status=CodexInstance.STATUS_STARTING)
            self.assertEqual(routing._owner(request), "b")
            self.assertEqual(routing._owner(factory.get(f"/sessions/new/?project={self.project.pk}")), "a")
            self.assertEqual(routing._owner(factory.get("/sessions/new/?host=a")), "a")
            self.assertEqual(routing._owner(factory.get("/sessions/remote/?host=a")), "b")
            routing._seen["b"] -= 11
            self.assertEqual(routing._owner(request), "a")

    def test_offline_project_does_not_default_to_another_repository(self) -> None:
        with override_settings(HITCH_HOST_ID="b"):
            remote = _make_project("Remote", "/remote")
        _seed_cookies(self.client, hitch_selected_project_id=str(remote.pk))
        self.assertContains(self.client.get("/sessions/new/"), "Choose another project", status_code=503)
        with (
            patch("hitch.main.repos.discover_repos", return_value=["/repo"]),
            patch("hitch.main.caches._start_models_refresh_thread"),
        ):
            page = self.client.get("/sessions/new/?host=a")
            self.assertLess(page.content.index(b"data-new-session-project"), page.content.index(b'id="execution-host"'))
            self.assertContains(page, f'value="{remote.pk}" selected')
            self.assertContains(page, 'data-sync-project="/projects/sync/?host=a">Sync')
            self.assertContains(page, "data-new-session-submit disabled")
            self.assertNotContains(page, f'value="{self.project.pk}" selected')
            self.assertNotContains(page, 'value="__bare_repo__" selected')
            page = self.client.get(f"/sessions/new/?host=a&project={self.project.pk}")
            self.assertContains(page, f'value="{self.project.pk}" selected')
            self.assertContains(page, f'value="{remote.pk}"')
            self.assertContains(page, 'data-sync-project="/projects/sync/?host=a" hidden')
            self.assertNotContains(page, "data-new-session-submit disabled")
            _seed_cookies(self.client, hitch_selected_project_id=str(self.project.pk), hitch_last_selected_repo="/repo")
            page = self.client.get("/sessions/new/?host=a&project=__bare_repo__")
            self.assertContains(page, 'value="__bare_repo__" selected')
            self.assertContains(page, 'value="" selected disabled>Choose a repository on this host')
            self.assertNotContains(page, 'value="/repo" selected')
            self.assertNotContains(page, f'value="{self.project.pk}" selected')
        user = get_user_model().objects.create_user("viewer")
        UserSettings.objects.create(user=user, selected_project=remote)
        self.client.force_login(user)
        _seed_cookies(self.client, hitch_selected_project_id=str(self.project.pk))
        self.assertEqual(self.client.get("/sessions/new/").status_code, 503)

    @override_settings(HITCH_DAEMONS={"b": _KEY})
    def test_central_new_session_uses_host_data_and_warns_about_versions(self) -> None:
        url = f"/sessions/new/?host=b&project={self.project.pk}"
        with (
            patch.dict(routing._seen, {"b": time.monotonic()}),
            patch.dict(routing._versions, {}, clear=True),
            patch.object(routing, "_forward", side_effect=AssertionError("forwarded browser request")),
            patch("hitch.main.views.new_session.server_git_hash", return_value="abc123"),
            patch("hitch.main.context_processors.server_git_hash", return_value="abc123"),
            patch("hitch.main.repos.discover_repos", side_effect=AssertionError("local discovery")),
        ):
            page = self.client.get(url)
            self.assertContains(page, "Update and restart")
            self.assertContains(page, "data-new-session-submit disabled")
            self.assertEqual(self.client.post(url, {"cwd": "/repo", "prompt": "start"}).status_code, 503)

            def respond(job: routing.Job) -> None:
                info = json.loads(job.payload)
                self.assertEqual(job.host, "b")
                self.assertEqual(info["task"], "sessions/options")
                self.assertNotIn("headers", info)
                job.replies.put(({"done": True}, b'[["/remote"], [{"id": "host-model"}]]'))

            with patch.object(routing, "_enqueue", respond):
                with patch.object(routing, "_POLL_SECONDS", 0):
                    self.client.post(
                        "/_hitch/v1/poll/", HTTP_X_HITCH_HOST="b", HTTP_AUTHORIZATION=f"Bearer {_KEY}",
                        HTTP_X_HITCH_TASKS="1", HTTP_X_HITCH_REVISION="def456",
                    )
                page = self.client.get(url)
                self.assertContains(page, "b runs Hitch def456. The server runs abc123.")
                self.assertContains(page, 'value="host-model"')
                self.assertContains(page, 'value="/remote"')
                self.assertContains(page, 'data-sync-project="/projects/sync/?host=b">Sync')
                self.assertContains(page, 'action="/sessions/new/?host=b"')
                self.assertContains(page, "data-new-session-submit disabled")
                routing._versions["b"] = "abc123"
                self.assertNotContains(self.client.get(url), "data-version-warning")
            self.assertEqual(self.project.repo_path, "/repo")

    @override_settings(HITCH_DAEMONS={"b": _KEY})
    def test_launch_sends_resolved_settings_and_binary_images_only_once(self) -> None:
        user = get_user_model().objects.create_user("viewer")
        saved = UserSettings.objects.create(
            user=user, model="worker-model", reasoning_effort="high", sandbox_policy="readOnly",
            extra_system_prompt="Personal guidance", hitch_extra_instructions="Custom guidance",
        )
        self.client.force_login(user)
        tasks = []

        def execute(job: routing.Job) -> None:
            header, _, body = job.payload.partition(b"\n")
            info = json.loads(header)
            tasks.append(info["task"])
            self.assertNotIn("headers", info)
            with patch.object(hitch_daemon, "post") as send, patch.object(hitch_daemon, "close_old_connections"):
                hitch_daemon._serve(MagicMock(), info, body)
                send.assert_called_once()
                reply, _, data = send.call_args.args[1].partition(b"\n")
                job.replies.put((json.loads(reply), data))

        with (
            tempfile.TemporaryDirectory() as raw,
            patch.dict(routing._seen, {"b": time.monotonic()}),
            patch.dict(routing._versions, {"b": "def456"}),
            patch.object(routing, "_enqueue", execute),
            patch("hitch.main.repos.discover_repos", return_value=["/remote"]),
            patch("hitch.main.views.new_session._start_models", return_value=[_make_model("worker-model")]),
            patch("hitch.main.runtime.codex_pool.input_attachments_dir", return_value=Path(raw)),
            patch("hitch.main.runtime.codex_pool.thread_path_for_instance", return_value=None),
            patch("hitch.main.runtime.codex_pool.spawn_new_session") as spawn,
        ):
            spawn.return_value.thread_id = "started"
            images = [b"GIF89a\x00\n", b"\x89PNG\r\n\x1a\n"]
            post = {"project": "__bare_repo__", "cwd": "/remote", "prompt": "start", "web_search_mode": "cached"}
            response = self.client.post("/sessions/new/?host=b", {
                **post, "input_images": [SimpleUploadedFile("image", data) for data in images],
            })
            self.assertEqual(response.status_code, 302)
            self.assertEqual(tasks, ["sessions/preflight", "sessions/start"])
            spawn.assert_called_once()
            args = spawn.call_args.kwargs
            self.assertEqual([Path(path).read_bytes() for path in args["input_image_paths"]], images)
            self.assertEqual(args["model"], "worker-model")
            self.assertEqual(args["sandbox_policy"], "readOnly")
            self.assertEqual(args["developer_instructions"], "Personal guidance")
            self.assertIn("Custom guidance", args["hitch_extra_instructions"])
            self.assertEqual(args["web_search_mode"], "cached")
            saved.refresh_from_db()
            self.assertEqual(saved.last_selected_repo, "/remote")
            self.assertEqual(SessionMetadata.all_hosts.get(thread_id="started").host_id, "b")

            def lose_launch_response(job: routing.Job) -> tuple[dict[str, object], bytes]:
                if tasks[-1] == "sessions/start":
                    raise Empty
                return job.replies.get_nowait()

            spawn.return_value.thread_id = "lost"
            with patch.object(routing.Job, "receive", lose_launch_response):
                self.assertEqual(self.client.post("/sessions/new/?host=b", post).status_code, 503)
            self.assertEqual(tasks, ["sessions/preflight", "sessions/start"] * 2)
            self.assertFalse(routing._jobs)

    def test_usage_on_another_host_preserves_model_preferences(self) -> None:
        user = get_user_model().objects.create_user("viewer")
        saved = UserSettings.objects.create(user=user, model="remote-model", reasoning_effort="high")
        _seed_cookies(self.client, hitch_model="remote-model", hitch_reasoning_effort="high")
        with (
            patch("hitch.main.caches._cached_models_data", return_value=[_make_model("local-model")]),
            patch("hitch.main.caches._schedule_models_refresh"),
            patch("hitch.main.caches._rate_limits_for_usage_context") as quota,
            patch.object(common, "_usage_refresh_state", return_value={"usage_should_poll": False}),
        ):
            quota.return_value.refresh_pending = False
            for viewer in (AnonymousUser(), user):
                request = RequestFactory().get("/usage/refresh/?host=a")
                request.COOKIES = {name: cookie.value for name, cookie in self.client.cookies.items()}
                request.user = viewer
                self.assertEqual(common._usage_context(request).cookie_updates, {})
        saved.refresh_from_db()
        self.assertEqual((saved.model, saved.reasoning_effort), ("remote-model", "high"))

    def test_forwarded_images_never_receive_event_stream_retries(self) -> None:
        slots = threading.BoundedSemaphore(1)
        content_type = "image/png"

        def reply(job: routing.Job) -> None:
            info = json.loads(job.payload.partition(b"\n")[0])
            self.assertEqual(info["user"], [7, "viewer"])
            with override_settings(HITCH_SERVER_URL="https://example.test"):
                forwarded = hitch_daemon._request(info, b"")
                self.assertEqual(session_settings._stored_settings(forwarded).model, "master-model")
            self.assertEqual(info["headers"]["Cookie"].strip(), "csrftoken=keep")
            headers = [("Content-Type", content_type), ("Content-Length", "3")]
            job.replies.put(({"done": False, "status": 200, "headers": headers, "cookies": []}, b""))
            job.replies.put(({"done": False}, b"png"))
            job.replies.put(({"done": True}, b""))

        request = RequestFactory().get("/image/", HTTP_COOKIE="sessionid=private; csrftoken=keep; hitch_model=private")
        request.user = get_user_model().objects.create_user(pk=7, username="viewer")
        UserSettings.objects.create(user=request.user, model="master-model")
        with patch.object(streaming, "LONG_REQUEST_SLOTS", slots), patch.object(routing, "_enqueue", reply):
            image = routing._forward(request, "b")
            assert isinstance(image, StreamingHttpResponse)
            self.assertEqual(routing._forward(request, "b").status_code, 503)
            content_type = "text/event-stream; charset=utf-8"
            events = routing._forward(request, "b")
            assert isinstance(events, StreamingHttpResponse)
            self.assertIn(b"event: reconnect", b"".join(events))
            events.close()
            self.assertEqual(b"".join(image), b"png")
            image.close()
            content_type = "image/png"
            unopened = routing._forward(request, "b")
            self.assertEqual(unopened.status_code, 200)
            unopened.close()
            self.assertTrue(slots.acquire(blocking=False))

    def test_daemon_continues_each_index_source_after_a_capped_refresh(self) -> None:
        for archived in (False, True):
            session_index.mark_synced(archived=archived, complete=True)
        with (
            patch.object(app_server_pool, "borrow_codex") as borrow,
            patch.object(session_index, "should_refresh", return_value=True) as stale,
        ):
            pages = borrow.return_value.__enter__.return_value.thread_list
            pages.side_effect = [
                SimpleNamespace(data=[], next_cursor="active-2"),
                SimpleNamespace(data=[], next_cursor="archived-2"),
                SimpleNamespace(data=[SimpleNamespace(id="older")], next_cursor=None),
                SimpleNamespace(data=[], next_cursor=None),
            ]
            host_refresh._refresh_index()
            stale.return_value = False
            host_refresh._refresh_index()
            self.assertEqual([call.kwargs.get("cursor") for call in pages.call_args_list],
                             [None, None, "active-2", "archived-2"])
        self.assertEqual(SessionMetadata.objects.get().thread_id, "older")
        for archived in (False, True):
            self.assertFalse(session_index.has_pending_pages(archived=archived))

    def test_session_ownership_and_rollout_isolation(self) -> None:
        self.assertFalse(session_index.is_complete(archived=False))
        self.assertFalse(CodexInstance.objects.exists())
        with turn_startup.claim("remote") as startup:
            self.assertIsNone(startup)
        session_index._invalidate_absent_source_rows(archived=False, seen_thread_ids=set())
        reconciliation.reconcile_dead()
        self.worker.refresh_from_db()
        self.assertTrue(self.worker.is_active)
        with (
            patch.object(reconciliation, "_iter_running_worker_pids", return_value=[(111, self.worker.pk)]),
            patch.object(reconciliation, "_kill_orphaned_worker") as kill,
        ):
            reconciliation.reconcile_orphaned_workers()
            kill.assert_not_called()
        self.assertEqual(session_index.indexed_sessions().get(), self.remote)
        self.assertEqual(token_usage._usage_token_refresh_candidates(common._metadata_rows_for_usage()), [])
        with patch.object(session_stage_refresh, "_rollout_file_state_from_value") as stat:
            row = _session_row_for_metadata(self.remote)
            session_stage_refresh._attach_session_stage_context([row])
            self.assertTrue(row["stage"]["executing"])
            CodexInstance.all_hosts.update(status="completed")
            session_stage_refresh._attach_session_stage_context([row])
            self.assertEqual(row["stage"]["key"], "qa")
            host_refresh._publish_snapshots()
            stat.assert_not_called()

    def test_global_approvals_reach_remote_worker_without_writing_local_file(self) -> None:
        approval = ApprovalRequest.objects.create(instance=self.worker, method="item/commandExecution/requestApproval")
        with patch.object(codex_events, "append_event") as append:
            settings_views._apply_live_global_approval_mode("approve_all")
            append.assert_not_called()
        approval.refresh_from_db()
        self.assertEqual(approval.decision, ApprovalRequest.DECISION_ACCEPT)

    def test_association_fetches_the_checkout_once_for_all_threads(self) -> None:
        request = RequestFactory().get("/")
        request.user = AnonymousUser()
        threads = [SimpleNamespace(id=str(i), cwd="/other") for i in range(100)]
        with (
            patch.object(app_server_pool, "borrow_codex"),
            patch.object(common, "_all_threads", side_effect=[threads, []]),
            patch.object(settings_views, "same_repo_or_worktree", return_value=False) as match,
            self.assertNumQueries(1),
        ):
            settings_views._associate_existing_sessions_with_project(self.project, request)
        self.assertEqual(match.call_count, 100)
        SessionMetadata.objects.create(thread_id="0", cwd="/old")
        assigned = SessionMetadata.objects.create(thread_id="1", cwd="/old", project=_make_project("Other", "/other"))
        threads[-1].id = "remote"
        with (
            patch.object(app_server_pool, "borrow_codex"),
            patch.object(common, "_all_threads", side_effect=[threads, []]),
            patch.object(settings_views, "same_repo_or_worktree", return_value=True),
            CaptureQueriesContext(connection) as queries,
        ):
            settings_views._associate_existing_sessions_with_project(self.project, request)
        self.assertLessEqual(len(queries), 10)
        self.assertEqual(SessionMetadata.objects.filter(project=self.project, cwd="/other").count(), 98)
        saved_project = assigned.project_id
        assigned.refresh_from_db()
        self.assertEqual(assigned.project_id, saved_project)
        self.remote.refresh_from_db()
        self.assertEqual(self.remote.cwd, "/work")

    def test_imported_sessions_respect_discovery_visibility_before_indexing(self) -> None:
        request = RequestFactory().get("/")
        request.user = AnonymousUser()
        active = [
            SimpleNamespace(id="visible", cwd="/repo"),
            SimpleNamespace(id="hidden", cwd="/repo", thread_source=SimpleNamespace(root="subagent")),
        ]
        archived = [SimpleNamespace(id="old", cwd="/repo")]
        SessionMetadata.objects.create(thread_id="hidden", cwd="/repo")
        with (
            patch.object(app_server_pool, "borrow_codex"),
            patch.object(common, "_all_threads", side_effect=[active, archived]),
            patch.object(settings_views, "same_repo_or_worktree", return_value=True),
        ):
            settings_views._associate_existing_sessions_with_project(self.project, request)
        self.assertTrue(SessionMetadata.objects.get(thread_id="old").codex_archived)
        self.assertEqual(set(swarm.project_sessions().values_list("thread_id", flat=True)), {"visible", "remote"})

    def test_sync_project_requires_a_valid_source_and_pinned_target(self) -> None:
        data = {"project": self.project.pk}
        with override_settings(HITCH_HOST_ID="b"):
            self.assertEqual(self.client.get("/projects/sync/?host=b").status_code, 405)
            self.assertEqual(self.client.post("/projects/sync/", data).status_code, 400)
            self.assertEqual(self.client.post("/projects/sync/?host=b", {"project": "unknown"}).status_code, 400)
            self.assertContains(self.client.post("/projects/sync/?host=b", data), "origin", status_code=400)
            self.assertIsNone(Project.objects.get().local_checkout)

    @override_settings(HITCH_DAEMONS={"b": _KEY})
    def test_sync_uses_project_name_and_preserves_existing_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            home = Path(raw)
            source = home / "different-name"
            _init_repo(source)
            origin = "https://example.org/team/repo.git"
            _git(source, "remote", "add", "origin", origin)
            with override_settings(HITCH_HOST_ID="b"):
                project = _make_project("My project", str(source))
            destination = home / ".hitch/projects/My project"
            data = {"project": project.pk}

            def forward(job: routing.Job) -> None:
                self.assertEqual(job.host, "b")
                self.assertEqual(json.loads(job.payload)["source_checkout"], str(source))
                job.replies.put(({}, origin.encode()))

            with (
                patch.dict(os.environ, HOME=raw, GIT_CONFIG_COUNT="1",
                           GIT_CONFIG_KEY_0=f"url.{source.as_uri()}.insteadOf", GIT_CONFIG_VALUE_0=origin),
                patch.dict(routing._seen, {"b": time.monotonic()}),
                patch.object(routing, "_enqueue", side_effect=forward),
            ):
                response = self.client.post("/projects/sync/?host=a", data)
                self.assertEqual(response.json(), {"repo": str(destination)})
                self.assertEqual((destination / "README.md").read_text(), "hello\n")
                (destination / "local").touch()
                self.assertEqual(self.client.post("/projects/sync/?host=a", data).status_code, 200)
                self.assertTrue((destination / "local").exists())
                self.assertEqual(Project.objects.get(pk=project.pk).repo_path, str(destination))
                self.assertEqual(routing.project_clone_origin(project.pk), origin)

    def test_link_project_on_second_host(self) -> None:
        with (
            override_settings(HITCH_HOST_ID="b"),
            patch("hitch.main.repos.discover_repos", return_value=["/work"]),
            patch.object(settings_views, "_associate_existing_sessions_with_project"),
        ):
            self.assertEqual(self.project.repo_path, "")
            self.assertContains(self.client.get("/projects/new/?host=b"), "Link to Hitch")
            start = self.client.post("/sessions/new/?host=b", {"project": self.project.pk, "prompt": "start"})
            self.assertContains(start, "no checkout", status_code=400)
            data = {"link_project": self.project.pk, "repo_path": "/work"}
            self.assertEqual(self.client.post("/projects/new/?host=b", data).status_code, 302)
            self.assertEqual(self.client.post("/projects/new/?host=b", data).status_code, 400)
            self.assertEqual(Project.objects.get().repo_path, "/work")
        self.assertEqual(Project.objects.get().repo_path, "/repo")
