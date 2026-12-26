import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import override
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.contrib.auth.models import AnonymousUser
from django.core.exceptions import ImproperlyConfigured
from django.db import connection
from django.http import StreamingHttpResponse
from django.test import LiveServerTestCase, RequestFactory, TestCase, TransactionTestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.utils import timezone

from hitch.main import swarm
from hitch.main.management.commands import hitch_daemon
from hitch.main.models import ApprovalRequest, CodexInstance, Project, SessionMetadata, UserSettings
from hitch.main.remote_db.base import RemoteConnection, RemoteCursor
from hitch.main.runtime import (
    app_server_pool,
    codex_events,
    daemon_client,
    daemon_state,
    host_refresh,
    reconciliation,
    routing,
    streaming,
)
from hitch.main.sessions import session_index, session_stage_refresh, token_usage, turn_startup
from hitch.main.sessions.session_metadata_display import _session_row_for_metadata
from hitch.main.test.support import _make_model, _make_project, _seed_cookies
from hitch.main.views import common
from hitch.main.views import settings as settings_views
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
            "/_hitch/daemon/poll/", HTTP_X_HITCH_HOST="b", HTTP_AUTHORIZATION=f"Bearer {_KEY}",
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

    def test_state_auth_and_transactions(self) -> None:
        def send(operation: str, body: bytes) -> bytes:
            return self.client.post(
                f"/_hitch/daemon/{operation}/", body, content_type="application/octet-stream",
                HTTP_X_HITCH_HOST="b", HTTP_AUTHORIZATION=f"Bearer {_KEY}",
            ).content

        for operation in ("state", "poll", "reply", "session"):
            self.assertEqual(self.client.post(f"/_hitch/daemon/{operation}/").status_code, 403)
        with patch("hitch.main.remote_db.base.post", side_effect=send):
            conn = RemoteConnection()
            cursor = RemoteCursor(conn)
            conn.begin()
            self.assertEqual(daemon_state._transactions.handle("other", {
                "op": "commit", "transaction": conn.transaction,
            }).content, b'{"error": "expired"}')
            insert = "INSERT INTO main_recentprompt (prompt) VALUES (%s)"
            cursor.execute(insert, ["rollback"])
            conn.rollback()
            conn.begin()
            cursor.execute(insert, ["commit"])
            conn.commit()
            cursor.execute("SELECT prompt FROM main_recentprompt")
            self.assertEqual(cursor.fetchall(), [["commit"]])
            with self.assertRaises(sqlite3.OperationalError):
                cursor.execute("DROP TABLE main_recentprompt")
            with patch.object(daemon_state, "_transactions", daemon_state.Transactions()):
                conn.begin()
                cursor.execute(insert, ["abandoned"])
                daemon_state._transactions.deadline = 0
                daemon_state._transactions._expire()
                with self.assertRaises(sqlite3.OperationalError):
                    conn.commit()
                cursor.execute("SELECT prompt FROM main_recentprompt")
                self.assertEqual(cursor.fetchall(), [["commit"]])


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
                    "/_hitch/daemon/reply/", reply + b"\n" + json.dumps({"host": host}).encode(),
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
                codex_updated_at=timezone.now(), derived_stage="plan", derived_stage_source_mtime_ns=123,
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
            self.assertContains(page, 'value="" selected disabled>Remote unavailable')
            self.assertNotContains(page, f'value="{self.project.pk}" selected')
            self.assertNotContains(page, 'value="__bare_repo__" selected')
            page = self.client.get(f"/sessions/new/?host=a&project={self.project.pk}")
            self.assertContains(page, f'value="{self.project.pk}" selected')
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
            headers = [("Content-Type", content_type), ("Content-Length", "3")]
            job.replies.put(({"done": False, "status": 200, "headers": headers, "cookies": []}, b""))
            job.replies.put(({"done": False}, b"png"))
            job.replies.put(({"done": True}, b""))

        request = RequestFactory().get("/image/")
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
            self.assertEqual(row["stage"]["key"], "plan")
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
