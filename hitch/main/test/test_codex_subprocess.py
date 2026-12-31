"""Coverage for the detached Codex worker plumbing: spawning, launching the
subprocess, the worker management command, and the bookkeeping that keeps
the CodexInstance row in sync with the OS process.
"""

import dataclasses
import importlib.metadata
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, override
from unittest.mock import MagicMock, call, create_autospec, patch

from django.conf import settings
from django.contrib.staticfiles.handlers import StaticFilesHandler
from django.core.management import call_command
from django.test import RequestFactory, SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone
from openai_codex import ApprovalMode, Codex, Sandbox, Thread, TransportClosedError, TurnHandle
from openai_codex._message_router import MessageRouter
from openai_codex.client import CodexClient
from openai_codex.generated.notification_registry import NOTIFICATION_MODELS
from openai_codex.generated.v2_all import (
    ApprovalsReviewer,
    AskForApprovalValue,
    CodexErrorInfo,
    ErrorNotification,
    ItemStartedNotification,
    ReasoningEffort,
    ThreadGoal,
    ThreadGoalClearedNotification,
    ThreadGoalStatus,
    ThreadGoalUpdatedNotification,
    ThreadItem,
    Turn,
    TurnCompletedNotification,
    TurnError,
    TurnStartedNotification,
    TurnStartParams,
    TurnStartResponse,
    TurnStatus,
    UserMessageThreadItem,
)
from openai_codex.models import Notification
from pydantic import BaseModel

from hitch.main import formatting
from hitch.main.management.commands import codex_worker as codex_worker_module
from hitch.main.management.commands.codex_worker import (
    _bind_submitted_turn_handle,
    _forward_goal_notifications,
    _install_notification_sequencer,
    _make_approval_handler,
    _serialize_event,
)
from hitch.main.models import (
    ApprovalRequest,
    CodexInstance,
    SessionMetadata,
    UserInputRequest,
)
from hitch.main.runtime import codex_events, codex_pool, reconciliation, streaming, systemd_isolation


def _events_dir() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory()


def _stub_codex_thread_start(
    mock_codex: MagicMock, thread_id: str = "t", thread_path: str = ""
) -> MagicMock:
    codex: MagicMock = mock_codex.return_value.__enter__.return_value
    codex.thread_start.return_value = SimpleNamespace(id=thread_id)
    codex._client.thread_start.return_value = SimpleNamespace(
        thread=SimpleNamespace(id=thread_id, path=thread_path)
    )
    return codex


def _thread_start_payload(codex: MagicMock) -> dict[str, Any]:
    codex._client.thread_start.assert_called_once()
    payload = codex._client.thread_start.call_args.args[0]
    assert isinstance(payload, dict)
    return payload


def _completed_event(
    turn_id: str,
    status: TurnStatus,
    error_message: str | None = None,
    error_info: str | None = None,
) -> SimpleNamespace:
    """Build a turn/completed event whose payload is a real
    TurnCompletedNotification — the worker's status logic narrows on the
    SDK type, not on duck-typed shapes, so the test must use the real model.
    """
    return SimpleNamespace(
        method="turn/completed",
        payload=TurnCompletedNotification(
            thread_id="thread-1",
            turn=Turn(
                id=turn_id,
                items=[],
                status=status,
                error=(
                    TurnError(
                        message=error_message,
                        codex_error_info=(
                            CodexErrorInfo.model_validate(error_info)
                            if error_info
                            else None
                        ),
                    )
                    if error_message
                    else None
                ),
            ),
        ),
    )


def _submitted_message_event(
    *, thread_id: str, turn_id: str, client_message_id: str
) -> Notification:
    return Notification(
        method="item/started",
        payload=cast(
            Any,
            ItemStartedNotification(
                thread_id=thread_id,
                turn_id=turn_id,
                started_at_ms=1,
                item=ThreadItem(
                    root=UserMessageThreadItem(
                        id=f"user-{turn_id}",
                        type="userMessage",
                        client_id=client_message_id,
                        content=[],
                    )
                ),
            ),
        ),
    )


def _turn_started_event(*, thread_id: str, turn_id: str) -> Notification:
    return Notification(
        method="turn/started",
        payload=cast(
            Any,
            TurnStartedNotification(
                thread_id=thread_id,
                turn=Turn(
                    id=turn_id,
                    items=[],
                    status=TurnStatus.in_progress,
                ),
            ),
        ),
    )


def _turn_completed_event(
    *,
    thread_id: str,
    turn_id: str,
    status: TurnStatus = TurnStatus.completed,
) -> Notification:
    return Notification(
        method="turn/completed",
        payload=cast(
            Any,
            TurnCompletedNotification(
                thread_id=thread_id,
                turn=Turn(
                    id=turn_id,
                    items=[],
                    status=status,
                ),
            ),
        ),
    )


def _turn_error_event(
    *,
    thread_id: str,
    turn_id: str,
    message: str,
    will_retry: bool,
) -> Notification:
    return Notification(
        method="error",
        payload=cast(
            Any,
            ErrorNotification(
                error=TurnError(message=message),
                thread_id=thread_id,
                turn_id=turn_id,
                will_retry=will_retry,
            ),
        ),
    )


def _stub_thread_resume(events: list[SimpleNamespace], turn_id: str = "turn-1") -> object:
    """Return an object shaped like ``thread_resume(...).turn(...).stream()``."""
    return SimpleNamespace(
        turn=lambda _input: SimpleNamespace(id=turn_id, stream=lambda: iter(events)),
    )


def _linux_proc_state(pid: int) -> str | None:
    """Return Linux's one-letter process state, or None when unavailable.

    ``""`` means /proc exists but the specific pid disappeared between
    ``kill(pid, 0)`` and the stat read.
    """
    proc_root = Path("/proc")
    if not proc_root.exists():
        return None
    try:
        # The comm field holds the raw executable basename and may contain
        # arbitrary non-UTF-8 bytes (pids are recycled, so this can be a
        # foreign process). Decode tolerantly: the state char we want sits
        # after the final ')', which is always ASCII.
        stat = (proc_root / str(pid) / "stat").read_bytes().decode(
            "utf-8", errors="replace"
        )
    except FileNotFoundError:
        return ""
    except OSError:
        return None
    end = stat.rfind(")")
    if end < 0 or end + 2 >= len(stat):
        return None
    return stat[end + 2]


def _wait_for_linux_proc_state(pid: int, state: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _linux_proc_state(pid) == state:
            return
        time.sleep(0.01)
    raise AssertionError(f"pid {pid} did not reach Linux process state {state!r}")


def _wait_for_process_exit(
    proc: subprocess.Popen[bytes], timeout: float = 5.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.returncode is not None:
            return
        time.sleep(0.01)
    raise AssertionError(f"pid {proc.pid} was not reaped")


def _forget_worker_pid(pid: int) -> None:
    with codex_pool._TRACKED_WORKER_PROCS_LOCK:
        codex_pool._TRACKED_WORKER_PROCS.pop(pid, None)
        codex_pool._REAPED_WORKERS.difference_update(
            {worker for worker in codex_pool._REAPED_WORKERS if worker[0] == pid}
        )


class SpawnNewSessionTests(TestCase):
    @override
    def setUp(self) -> None:
        codex_pool._newer_system_codex_bin.cache_clear()
        super().setUp()

    @override
    def tearDown(self) -> None:
        codex_pool._newer_system_codex_bin.cache_clear()
        super().tearDown()

    @patch(
        "hitch.main.runtime.codex_pool.importlib.metadata.version",
        return_value="0.144.4",
    )
    @patch("hitch.main.runtime.codex_pool.subprocess.run")
    @patch(
        "hitch.main.runtime.codex_pool.shutil.which",
        return_value="/usr/local/bin/codex",
    )
    def test_app_server_prefers_newer_astra_capable_system_codex(
        self,
        _mock_which: MagicMock,
        mock_run: MagicMock,
        _mock_package_version: MagicMock,
    ) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="codex-cli 0.153.3\n", stderr=""
        )

        config = codex_pool.app_server_config()

        self.assertEqual(config.codex_bin, "/usr/local/bin/codex")

    @patch("hitch.main.runtime.codex_pool.importlib.metadata.version")
    @patch("hitch.main.runtime.codex_pool.subprocess.run")
    @patch(
        "hitch.main.runtime.codex_pool.shutil.which",
        return_value="/usr/local/bin/codex",
    )
    def test_app_server_keeps_bundle_when_system_codex_is_not_newer(
        self,
        _mock_which: MagicMock,
        mock_run: MagicMock,
        mock_package_version: MagicMock,
    ) -> None:
        for system_version, bundled_version in (
            ("0.153.0", "0.144.4"),
            ("0.153.3", "0.154.0"),
        ):
            with self.subTest(
                system_version=system_version, bundled_version=bundled_version
            ):
                codex_pool._newer_system_codex_bin.cache_clear()
                mock_run.return_value = subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=f"codex-cli {system_version}\n",
                    stderr="",
                )
                mock_package_version.return_value = bundled_version

                config = codex_pool.app_server_config()

                self.assertIsNone(config.codex_bin)

    @patch(
        "hitch.main.runtime.codex_pool.importlib.metadata.version",
        return_value="0.144.4",
    )
    @patch("hitch.main.runtime.codex_pool.subprocess.run")
    @patch(
        "hitch.main.runtime.codex_pool.shutil.which",
        return_value="/usr/local/bin/codex",
    )
    def test_app_server_ignores_unusable_system_codex(
        self,
        _mock_which: MagicMock,
        mock_run: MagicMock,
        _mock_package_version: MagicMock,
    ) -> None:
        for result in (
            OSError("cannot execute"),
            subprocess.CompletedProcess(
                args=[], returncode=0, stdout="unknown version\n", stderr=""
            ),
        ):
            with self.subTest(result=result):
                codex_pool._newer_system_codex_bin.cache_clear()
                mock_run.side_effect = result if isinstance(result, OSError) else None
                mock_run.return_value = None if isinstance(result, OSError) else result

                self.assertIsNone(codex_pool.app_server_config().codex_bin)

    @patch(
        "hitch.main.runtime.codex_pool.importlib.metadata.version",
        side_effect=importlib.metadata.PackageNotFoundError,
    )
    @patch("hitch.main.runtime.codex_pool.subprocess.run")
    @patch(
        "hitch.main.runtime.codex_pool.shutil.which",
        return_value="/usr/local/bin/codex",
    )
    def test_app_server_accepts_astra_system_codex_without_bundle_metadata(
        self,
        _mock_which: MagicMock,
        mock_run: MagicMock,
        _mock_package_version: MagicMock,
    ) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="codex-cli 0.153.3\n", stderr=""
        )

        self.assertEqual(
            codex_pool.app_server_config().codex_bin, "/usr/local/bin/codex"
        )

    def test_stamps_deployment_marker_for_nuke_scoping(self) -> None:
        config = codex_pool.app_server_config()

        self.assertEqual(
            config.env,
            {
                reconciliation._APP_SERVER_DEPLOYMENT_ENV: (
                    reconciliation._app_server_deployment_id()
                )
            },
        )

    def test_app_server_config_rejects_invalid_web_search_mode(self) -> None:
        with self.assertRaises(ValueError):
            codex_pool.app_server_config(
                web_search_mode='live"\napproval_policy="never'
            )

    @patch("hitch.main.runtime.codex_pool._launch_worker_process")
    @patch("hitch.main.runtime.codex_pool.Codex")
    def test_creates_thread_then_spawns_worker(
        self, mock_codex: MagicMock, mock_launch: MagicMock
    ) -> None:
        thread_path = "/root/.codex/sessions/rollout-thread-abc.jsonl"
        codex = _stub_codex_thread_start(
            mock_codex, "thread-abc", thread_path=thread_path
        )
        mock_launch.return_value = SimpleNamespace(pid=4242)

        with (
            _events_dir() as events_dir,
            override_settings(CODEX_EVENTS_DIR=Path(events_dir)),
        ):
            instance = codex_pool.spawn_new_session(cwd="/repo", prompt="hi")

        self.assertEqual(instance.thread_id, "thread-abc")
        self.assertEqual(instance.cwd, "/repo")
        self.assertEqual(instance.prompt, "hi")
        self.assertEqual(instance.developer_instructions, "")
        self.assertEqual(instance.pid, 4242)
        self.assertEqual(instance.status, CodexInstance.STATUS_STARTING)
        self.assertTrue(instance.events_path.endswith(f"{instance.pk}.jsonl"))
        self.assertEqual(codex_pool.thread_path_for_instance(instance), thread_path)
        # ``model=None`` means "fall back to whatever Codex's config picks".
        payload = _thread_start_payload(codex)
        self.assertEqual(payload["cwd"], "/repo")
        self.assertIsNone(payload["developerInstructions"])
        self.assertIsNone(payload["model"])
        self.assertEqual(payload["dynamicTools"][0]["namespace"], "hitch")
        self.assertEqual(payload["dynamicTools"][0]["name"], "message_board")
        codex._client.thread_set_name.assert_called_once_with("thread-abc", "hi")
        codex._client.thread_read.assert_called_once_with("thread-abc", include_turns=True)
        # Worker subprocess only receives the row id and (when set) the
        # reasoning effort, sandbox policy, and approval mode; the prompt is
        # read from the row to avoid argparse misinterpreting prompts that
        # begin with '-'.
        mock_launch.assert_called_once_with(
            instance_id=instance.pk,
            reasoning_effort=None,
            sandbox_policy=None,
            approval_mode=None,
        )

    @override_settings(CODEX_WORKER_ISOLATION="systemd")
    @patch("hitch.main.runtime.systemd_isolation._systemd_run_for_isolation", return_value="systemd-run")
    @patch("hitch.main.runtime.systemd_isolation._launch_systemd_worker")
    @patch("hitch.main.runtime.codex_pool.Codex")
    def test_scope_saved_before_launch_and_parent_preserves_worker_pid(
        self, mock_codex: MagicMock, mock_launch: MagicMock, _systemd: MagicMock,
    ) -> None:
        _stub_codex_thread_start(mock_codex, "thread-scoped")

        def launch(*, scope_unit: str, **_kwargs: object) -> codex_pool.WorkerLaunch:
            worker = CodexInstance.objects.get(thread_id="thread-scoped")
            self.assertEqual(worker.systemd_scope_unit, scope_unit)
            # Simulate the worker winning the PID handshake race.
            CodexInstance.objects.filter(pk=worker.pk).update(pid=4242, status=CodexInstance.STATUS_RUNNING)
            return codex_pool.WorkerLaunch(pid=999, scope_unit=scope_unit)

        mock_launch.side_effect = launch
        with _events_dir() as events_dir, override_settings(CODEX_EVENTS_DIR=Path(events_dir)):
            instance = codex_pool.spawn_new_session(cwd="/repo", prompt="hi")

        self.assertEqual(instance.pid, 4242)
        instance.refresh_from_db()
        self.assertEqual(instance.pid, 4242)
        self.assertEqual(instance.systemd_scope_unit, codex_pool._scope_unit_for_instance(instance.pk))

    @patch("hitch.main.runtime.codex_pool._launch_worker_process")
    @patch("hitch.main.runtime.codex_pool.Codex")
    def test_persistence_failure_does_not_launch_worker(
        self, mock_codex: MagicMock, mock_launch: MagicMock
    ) -> None:
        codex = _stub_codex_thread_start(mock_codex)
        codex._client.thread_read.side_effect = RuntimeError("rollout unavailable")

        with self.assertRaisesMessage(RuntimeError, "rollout unavailable"):
            codex_pool.spawn_new_session(cwd="/repo", prompt="hi")

        mock_launch.assert_not_called()
        self.assertFalse(CodexInstance.objects.exists())

    @patch("hitch.main.runtime.codex_pool._launch_worker_process")
    @patch("hitch.main.runtime.codex_pool.Codex")
    def test_forwards_model_effort_sandbox_and_approval(
        self, mock_codex: MagicMock, mock_launch: MagicMock
    ) -> None:
        """The settings dialog's model selector flows into
        ``thread_start`` alongside effort and sandbox; all settings also flow
        into the worker as CLI args. Pin every wiring so a refactor can't
        quietly drop one of them.
        """
        codex = _stub_codex_thread_start(mock_codex)
        mock_launch.return_value = SimpleNamespace(pid=1)

        with (
            _events_dir() as events_dir,
            override_settings(CODEX_EVENTS_DIR=Path(events_dir)),
        ):
            instance = codex_pool.spawn_new_session(
                cwd="/repo",
                prompt="hi",
                developer_instructions="Prefer small, typed changes.",
                hitch_extra_instructions="Review before finishing.",
                model="gpt-5.6-sol",
                reasoning_effort="max",
                sandbox_policy="workspaceWrite",
                approval_mode="auto_review",
            )

        payload = _thread_start_payload(codex)
        self.assertEqual(payload["cwd"], "/repo")
        self.assertEqual(
            payload["developerInstructions"], "Prefer small, typed changes.\n\nReview before finishing."
        )
        self.assertEqual(payload["model"], "gpt-5.6-sol")
        self.assertEqual(payload["config"], {"model_reasoning_effort": "max"})
        self.assertEqual(payload["sandbox"], "workspace-write")
        self.assertEqual(payload["approvalPolicy"], "on-request")
        self.assertEqual(payload["approvalsReviewer"], "auto_review")
        self.assertEqual(instance.developer_instructions, "Prefer small, typed changes.")
        self.assertEqual(instance.hitch_extra_instructions, "Review before finishing.")
        self.assertEqual(instance.prompt, "hi")
        mock_launch.assert_called_once_with(
            instance_id=instance.pk,
            model="gpt-5.6-sol",
            reasoning_effort="max",
            sandbox_policy="workspaceWrite",
            approval_mode="auto_review",
        )

    @patch("hitch.main.runtime.codex_pool._launch_worker_process")
    @patch("hitch.main.runtime.codex_pool.Codex")
    def test_enable_memories_sets_config_override_and_worker_flag(
        self, mock_codex: MagicMock, mock_launch: MagicMock
    ) -> None:
        _stub_codex_thread_start(mock_codex)
        mock_launch.return_value = SimpleNamespace(pid=1)

        with (
            _events_dir() as events_dir,
            override_settings(CODEX_EVENTS_DIR=Path(events_dir)),
        ):
            instance = codex_pool.spawn_new_session(
                cwd="/repo",
                prompt="hi",
                enable_memories=True,
            )

        self.assertTrue(instance.enable_memories)
        mock_codex.assert_called_once()
        config = mock_codex.call_args.kwargs["config"]
        self.assertEqual(
            config.config_overrides,
            ("features.memories=true", "features.default_mode_request_user_input=true"),
        )
        mock_launch.assert_called_once_with(
            instance_id=instance.pk,
            reasoning_effort=None,
            sandbox_policy=None,
            approval_mode=None,
            enable_memories=True,
        )

    @patch("hitch.main.runtime.codex_pool._launch_worker_process")
    @patch("hitch.main.runtime.codex_pool.Codex")
    def test_web_search_mode_sets_config_override_and_worker_flag(
        self, mock_codex: MagicMock, mock_launch: MagicMock
    ) -> None:
        _stub_codex_thread_start(mock_codex)
        mock_launch.return_value = SimpleNamespace(pid=1)

        with (
            _events_dir() as events_dir,
            override_settings(CODEX_EVENTS_DIR=Path(events_dir)),
        ):
            instance = codex_pool.spawn_new_session(
                cwd="/repo",
                prompt="hi",
                web_search_mode="live",
            )

        self.assertEqual(instance.web_search_mode, "live")
        config = mock_codex.call_args.kwargs["config"]
        self.assertEqual(
            config.config_overrides,
            ('features.memories=false', 'features.default_mode_request_user_input=true', 'web_search="live"'),
        )
        mock_launch.assert_called_once_with(
            instance_id=instance.pk,
            reasoning_effort=None,
            sandbox_policy=None,
            approval_mode=None,
            web_search_mode="live",
        )


class SqliteHomeTests(SimpleTestCase):
    """Per-role ``sqlite_home`` isolation (openai/codex#20213 mitigation)."""

    def test_concurrent_leases_fan_out_across_pool(self) -> None:
        with (
            tempfile.TemporaryDirectory() as base,
            override_settings(
                CODEX_SQLITE_HOME_BASE=Path(base),
                CODEX_WORKER_SQLITE_POOL_SIZE=2,
            ),
        ):
            # Hold the first lease while taking the second: the flock on
            # worker-0 forces the second worker onto worker-1.
            lease0 = codex_pool.acquire_worker_sqlite_home(10)
            lease1 = codex_pool.acquire_worker_sqlite_home(11)
            try:
                self.assertEqual(lease0.home.name, "worker-0")
                self.assertEqual(lease1.home.name, "worker-1")
                self.assertFalse(lease0.overflow)
                self.assertFalse(lease1.overflow)
                self.assertTrue(lease0.home.is_dir())
                self.assertTrue(lease1.home.is_dir())
            finally:
                lease0.release()
                lease1.release()

    def test_released_slot_is_reused(self) -> None:
        with (
            tempfile.TemporaryDirectory() as base,
            override_settings(
                CODEX_SQLITE_HOME_BASE=Path(base),
                CODEX_WORKER_SQLITE_POOL_SIZE=2,
            ),
        ):
            first = codex_pool.acquire_worker_sqlite_home(1)
            first.release()
            # With the slot free again, the next lease takes worker-0, not a
            # fresh slot -- keeping the backfilled home reused.
            second = codex_pool.acquire_worker_sqlite_home(2)
            try:
                self.assertEqual(first.home.name, "worker-0")
                self.assertEqual(second.home.name, "worker-0")
            finally:
                second.release()

    def test_overflow_home_when_pool_exhausted(self) -> None:
        with (
            tempfile.TemporaryDirectory() as base,
            override_settings(
                CODEX_SQLITE_HOME_BASE=Path(base),
                CODEX_WORKER_SQLITE_POOL_SIZE=1,
            ),
        ):
            slot = codex_pool.acquire_worker_sqlite_home(5)
            overflow = codex_pool.acquire_worker_sqlite_home(6)
            try:
                self.assertEqual(slot.home.name, "worker-0")
                self.assertFalse(slot.overflow)
                self.assertTrue(overflow.overflow)
                self.assertEqual(overflow.home.name, "worker-overflow-6")
                self.assertTrue(overflow.home.is_dir())
            finally:
                slot.release()
                overflow.release()
            # The private overflow home is removed on release; the reused
            # slot home is left in place.
            self.assertFalse(overflow.home.exists())
            self.assertTrue(slot.home.is_dir())

    def test_web_home_is_distinct_and_created(self) -> None:
        with (
            tempfile.TemporaryDirectory() as base,
            override_settings(CODEX_SQLITE_HOME_BASE=Path(base)),
        ):
            web = codex_pool.web_sqlite_home()
            lease = codex_pool.acquire_worker_sqlite_home(0)
            try:
                self.assertEqual(web.name, "web")
                self.assertTrue(web.is_dir())
                self.assertNotEqual(web, lease.home)
            finally:
                lease.release()


class PruneWorkerLogsDbTests(SimpleTestCase):
    def _write(self, path: Path, size: int) -> None:
        path.write_bytes(b"\0" * size)

    def test_keeps_log_db_under_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            logs = Path(home) / "logs_2.sqlite"
            self._write(logs, 50)

            freed = codex_pool.prune_worker_logs_db(home, max_bytes=100)

            self.assertEqual(freed, 0)
            self.assertTrue(logs.exists())

    def test_uses_settings_default_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            logs = Path(home) / "logs_2.sqlite"
            self._write(logs, 200)
            with override_settings(CODEX_WORKER_LOGS_DB_MAX_BYTES=100):
                freed = codex_pool.prune_worker_logs_db(home)
            self.assertEqual(freed, 200)
            self.assertFalse(logs.exists())


class SpawnFailureTests(TestCase):
    @patch(
        "hitch.main.runtime.codex_pool.session_index.record_turn_activity",
        side_effect=RuntimeError("database is locked"),
    )
    def test_session_activity_failure_is_best_effort(
        self, mock_record_activity: MagicMock
    ) -> None:
        ended_at = timezone.now()
        instance = CodexInstance.objects.create(
            pid=0,
            thread_id="t",
            cwd="/repo",
            events_path="/dev/null",
            status=CodexInstance.STATUS_FAILED,
            ended_at=ended_at,
        )

        with self.assertLogs("hitch.main.runtime.codex_pool", level="ERROR"):
            codex_pool._record_session_activity(instance)

        mock_record_activity.assert_called_once_with("t", updated_at=ended_at)

    @patch("hitch.main.runtime.codex_pool._launch_worker_process")
    def test_marks_instance_failed_when_launch_raises(
        self, mock_launch: MagicMock
    ) -> None:
        mock_launch.side_effect = OSError("boom")
        stale = timezone.now() - timedelta(days=3)
        metadata = SessionMetadata.objects.create(
            thread_id="t",
            cwd="/repo",
            codex_created_at=stale,
            codex_updated_at=stale,
            codex_last_synced_at=stale,
        )

        with (
            _events_dir() as events_dir,
            override_settings(CODEX_EVENTS_DIR=Path(events_dir)),
        ):
            image_path = codex_pool.input_attachments_dir() / "req" / "1.png"
            image_path.parent.mkdir(parents=True)
            image_path.write_bytes(b"image")
            with self.assertRaises(OSError):
                codex_pool._spawn_turn(
                    thread_id="t",
                    cwd="/repo",
                    prompt="hi",
                    input_image_paths=[str(image_path)],
                )
            self.assertFalse(image_path.exists())

            # The exception propagates to the caller, but the row is left in a
            # terminal state so it isn't treated as forever-pending.
        instance = CodexInstance.objects.latest("started_at")
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertEqual(instance.pid, 0)
        self.assertIn("boom", instance.error)
        self.assertIsNotNone(instance.ended_at)
        self.assertEqual(instance.input_image_paths, [])
        self.assertEqual(instance.input_attachment_paths, [])
        metadata.refresh_from_db()
        self.assertEqual(metadata.codex_updated_at, instance.ended_at)

    @patch("hitch.main.runtime.codex_pool._launch_worker_process", return_value=SimpleNamespace(pid=0))
    @patch("hitch.main.runtime.codex_pool.Codex")
    def test_hitch_guidance_preserves_configured_developer_instructions(
        self, mock_codex: MagicMock, _launch: MagicMock,
    ) -> None:
        codex = _stub_codex_thread_start(mock_codex)
        codex._client.request.return_value = SimpleNamespace(
            config=SimpleNamespace(developer_instructions="Codex project instructions"),
        )
        with _events_dir() as root, override_settings(CODEX_EVENTS_DIR=Path(root)):
            instance = codex_pool.spawn_new_session(
                cwd="/repo", prompt="hi", hitch_extra_instructions="Hitch guidance",
            )
            self.assertEqual(instance.developer_instructions, "Codex project instructions")
            payload = _thread_start_payload(codex)
            self.assertNotIn("baseInstructions", payload)
            self.assertEqual(payload["developerInstructions"], "Codex project instructions\n\nHitch guidance")
            with patch("hitch.main.runtime.app_server_pool.borrow_codex") as borrowed:
                borrowed.return_value.__enter__.return_value = codex
                manual = codex_pool._spawn_turn(
                    thread_id="new-manual", cwd="/repo", prompt="Review", new_thread=True,
                    hitch_extra_instructions="Hitch guidance",
                )
            self.assertEqual(manual.developer_instructions, "Codex project instructions")

    @patch("hitch.main.runtime.codex_pool._launch_worker_process", return_value=SimpleNamespace(pid=0))
    def test_imported_instruction_baseline_is_saved_and_reused(self, _launch: MagicMock) -> None:
        with _events_dir() as root, override_settings(CODEX_EVENTS_DIR=Path(root)):
            path = Path(root) / "rollout.jsonl"
            for index, baseline in enumerate(("Imported instructions", "", None)):
                thread_id = f"imported-{index}"
                path.write_text(json.dumps({"type": "response_item", "payload": {
                    "type": "message", "role": "developer", "content": [{"type": "input_text", "text": baseline}],
                    "internal_chat_message_metadata_passthrough": {
                        "content_item_kinds": ["generic.developer_instructions"],
                    },
                }}) + "\n")
                SessionMetadata.objects.create(thread_id=thread_id, cwd="/repo", codex_path=str(path))
                instance = codex_pool._spawn_turn(
                    thread_id=thread_id, cwd="/repo", prompt="Follow up", hitch_extra_instructions="Hitch guidance",
                )
                self.assertEqual(instance.developer_instructions, baseline or "")
                self.assertEqual(instance.hitch_extra_instructions, None if baseline is None else "Hitch guidance")
                if baseline is not None:
                    path.write_text("history no longer needed")
                    cleared = codex_pool._spawn_turn(
                        thread_id=thread_id, cwd="/repo", prompt="Follow up", hitch_extra_instructions="",
                    )
                    self.assertEqual(cleared.developer_instructions, baseline)
                    self.assertEqual(cleared.hitch_extra_instructions, "")

    @patch("hitch.main.runtime.codex_pool._launch_worker_process")
    def test_spawn_turn_marks_only_user_reviewer_approval_modes_live_editable(
        self, mock_launch: MagicMock
    ) -> None:
        mock_launch.return_value = SimpleNamespace(pid=1234)

        for approval_mode, expected in (
            ("prompt_user", True),
            ("approve_all", True),
            ("auto_review", False),
            ("deny_all", False),
            (None, False),
        ):
            with self.subTest(approval_mode=approval_mode):
                with (
                    _events_dir() as events_dir,
                    override_settings(CODEX_EVENTS_DIR=Path(events_dir)),
                ):
                    instance = codex_pool._spawn_turn(
                        thread_id=f"thread-{approval_mode or 'default'}",
                        cwd="/repo",
                        prompt="follow-up",
                        approval_mode=approval_mode,
                    )

                self.assertEqual(instance.approval_mode_live_editable, expected)

    @patch("hitch.main.runtime.codex_pool._launch_worker_process")
    def test_plan_mode_turn_forwards_model_and_plan_flag(
        self, mock_launch: MagicMock
    ) -> None:
        mock_launch.return_value = SimpleNamespace(pid=1234)

        with (
            _events_dir() as events_dir,
            override_settings(CODEX_EVENTS_DIR=Path(events_dir)),
        ):
            instance = codex_pool._spawn_turn(
                thread_id="thread-xyz",
                cwd="/repo",
                prompt="make a plan",
                model="gpt-5.4",
                plan_mode=True,
            )

        mock_launch.assert_called_once_with(
            instance_id=instance.pk,
            model="gpt-5.4",
            reasoning_effort=None,
            sandbox_policy=None,
            approval_mode=None,
            plan_mode=True,
        )

    @patch("hitch.main.runtime.codex_pool._launch_worker_process")
    def test_explicit_blank_web_search_mode_clears_previous_turn(
        self, mock_launch: MagicMock
    ) -> None:
        mock_launch.return_value = SimpleNamespace(pid=1234)
        CodexInstance.objects.create(
            pid=999,
            thread_id="thread-xyz",
            cwd="/repo",
            prompt="first",
            web_search_mode="live",
            events_path="/dev/null",
            status=CodexInstance.STATUS_COMPLETED,
        )

        with (
            _events_dir() as events_dir,
            override_settings(CODEX_EVENTS_DIR=Path(events_dir)),
        ):
            instance = codex_pool._spawn_turn(
                thread_id="thread-xyz",
                cwd="/repo",
                prompt="follow-up",
                web_search_mode="",
            )

        self.assertEqual(instance.web_search_mode, "")
        mock_launch.assert_called_once_with(
            instance_id=instance.pk,
            reasoning_effort=None,
            sandbox_policy=None,
            approval_mode=None,
        )

    @unittest.skipUnless(Path("/proc").exists(), "requires Linux /proc")
    @patch("hitch.main.runtime.codex_pool._launch_worker_process")
    def test_tracks_real_popen_handles_for_reaping(
        self, mock_launch: MagicMock
    ) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        mock_launch.return_value = proc
        try:
            with (
                _events_dir() as events_dir,
                override_settings(CODEX_EVENTS_DIR=Path(events_dir)),
            ):
                instance = codex_pool._spawn_turn(
                    thread_id="thread-xyz", cwd="/repo", prompt="follow-up"
                )

            self.assertEqual(instance.pid, proc.pid)
            with codex_pool._TRACKED_WORKER_PROCS_LOCK:
                self.assertEqual(
                    codex_pool._TRACKED_WORKER_PROCS[proc.pid],
                    (instance.pk, proc),
                )
        finally:
            if proc.returncode is None:
                proc.kill()
                proc.wait(timeout=5)
            _forget_worker_pid(proc.pid)


class LaunchWorkerProcessTests(TestCase):
    @override_settings(CODEX_WORKER_ISOLATION="direct")
    def test_log_close_error_does_not_undo_launch(self) -> None:
        with (
            patch.object(codex_pool, "_open_worker_log_file") as open_log,
            patch.object(codex_pool, "_popen_detached", return_value=SimpleNamespace(pid=42)),
        ):
            open_log.return_value.close.side_effect = OSError("close failed")
            self.assertEqual(codex_pool._launch_worker_process(instance_id=7).pid, 42)
            open_log.return_value.close.assert_called_once()

    @override_settings(CODEX_WORKER_ISOLATION="direct")
    @patch("hitch.main.runtime.codex_pool.subprocess.Popen")
    def test_direct_launches_manage_command_in_new_session(self, mock_popen: MagicMock) -> None:
        mock_popen.return_value = SimpleNamespace(pid=999)

        with (
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_WORKER_LOG_DIR=Path(raw)),
        ):
            launch = codex_pool._launch_worker_process(instance_id=7)

            args, kwargs = mock_popen.call_args
            argv = args[0]
            self.assertEqual(launch.pid, 999)
            self.assertEqual(launch.scope_unit, "")
            self.assertEqual(argv[1].endswith("manage.py"), True)
            self.assertEqual(argv[2], "codex_worker")
            self.assertIn("--instance-id", argv)
            self.assertEqual(argv[argv.index("--instance-id") + 1], "7")
            # The prompt is *not* passed on the command line — it lives on the
            # CodexInstance row so a leading '-' can't be reinterpreted as an
            # argparse option.
            self.assertNotIn("--prompt", argv)
            # The worker must outlive the Django process, so it gets its own
            # session; stderr is kept in a per-worker log for crash forensics.
            self.assertTrue(kwargs["start_new_session"])
            from subprocess import DEVNULL

            self.assertEqual(kwargs["stdin"], DEVNULL)
            self.assertEqual(kwargs["stdout"], DEVNULL)
            self.assertEqual(Path(kwargs["stderr"].name), Path(raw) / "7.log")
            self.assertTrue(kwargs["stderr"].closed)
            self.assertTrue(kwargs["close_fds"])
            self.assertEqual(
                kwargs["env"]["DJANGO_SETTINGS_MODULE"],
                "hitch.settings.dev",
            )
            # No effort passed → no --reasoning-effort on the CLI; Codex's own
            # default takes over inside the worker.
            self.assertNotIn("--reasoning-effort", argv)


class SystemdInstallRecipeTests(SimpleTestCase):
    def test_systemd_deployment_forces_systemd_worker_isolation(self) -> None:
        justfile = (Path(settings.BASE_DIR) / "justfile").read_text()

        self.assertIn("Environment=HITCH_CODEX_WORKER_ISOLATION=systemd", justfile)

    def test_systemd_deployment_ignores_only_git_pull_failures(self) -> None:
        justfile = (Path(settings.BASE_DIR) / "justfile").read_text()

        self.assertEqual(
            [
                line.strip()
                for line in justfile.splitlines()
                if line.strip().startswith("ExecStartPre=")
            ],
            [
                'ExecStartPre=-${GIT_BIN} -C "${REPO_DIR}" pull --ff-only origin '
                "${BRANCH}",
                'ExecStartPre="${UV_BIN}" run ./manage.py migrate '
                "--settings hitch.settings.prod",
            ],
        )

    def test_systemd_deployment_runs_one_high_capacity_gunicorn_worker(self) -> None:
        justfile = (Path(settings.BASE_DIR) / "justfile").read_text()

        self.assertIn(
            'ExecStart="${UV_BIN}" run gunicorn --workers 1 --threads 64 '
            "--timeout 300 --bind 127.0.0.1:8000 hitch.static_wsgi:application",
            justfile,
        )
        self.assertNotIn("Environment=HITCH_AUTO_PROPOSAL_SCHEDULER", justfile)

    @override_settings(DEBUG=False)
    def test_static_wsgi_serves_admin_static_with_debug_off(self) -> None:
        from hitch.static_wsgi import application

        self.assertIsInstance(application, StaticFilesHandler)
        response = application.get_response(
            RequestFactory().get("/static/admin/css/base.css")
        )
        self.addCleanup(response.close)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "text/css")

    def test_test_recipes_run_in_podman_with_isolated_state(self) -> None:
        justfile = (Path(settings.BASE_DIR) / "justfile").read_text()
        containerfile = (Path(settings.BASE_DIR) / "Containerfile.test").read_text()
        test_wrapper = (
            Path(settings.BASE_DIR) / "scripts" / "test-in-podman"
        ).read_text()

        self.assertIn(
            "HITCH_TEST_IMAGE_READY=1 scripts/test-in-podman test", justfile
        )
        self.assertIn(
            "HITCH_TEST_IMAGE_READY=1 scripts/test-in-podman test-integration",
            justfile,
        )
        self.assertIn(
            "HITCH_TEST_IMAGE_READY=1 scripts/test-in-podman coverage", justfile
        )
        self.assertIn("scripts/test-in-podman pre", justfile)
        self.assertIn(
            "FROM docker.io/library/python:3.13-slim-trixie", containerfile
        )
        self.assertIn("ca-certificates git libatomic1", containerfile)
        self.assertNotIn("library/node", containerfile)
        self.assertNotIn("npm", containerfile)
        self.assertIn("--read-only", test_wrapper)
        self.assertIn('--network "${network}"', test_wrapper)
        self.assertIn('network="none"', test_wrapper)
        self.assertIn('network="host"', test_wrapper)
        self.assertIn("--tmpfs /home/hitch:rw,nosuid,nodev,mode=0700", test_wrapper)
        self.assertIn("--env HITCH_CODEX_WORKER_ISOLATION=direct", test_wrapper)
        self.assertIn("--env PYTHONPATH=/workspace", test_wrapper)
        self.assertIn("--env HITCH_HOME_DIR=/home/hitch/.hitch", test_wrapper)
        self.assertIn("--env CODEX_HOME=/home/hitch/.codex", test_wrapper)
        self.assertIn('${HITCH_TEST_IMAGE_READY:-0}', test_wrapper)

    def test_global_worker_isolation_default_stays_auto(self) -> None:
        common_settings = (
            Path(settings.BASE_DIR) / "hitch" / "settings" / "common.py"
        ).read_text()
        default_line = (
            'CODEX_WORKER_ISOLATION = os.environ.get('
            '"HITCH_CODEX_WORKER_ISOLATION", "auto")'
        )

        self.assertIn(default_line, common_settings)
        self.assertNotIn("_CODEX_WORKER_ISOLATION_DEFAULT", common_settings)

    def test_default_memory_limits_allow_native_builds(self) -> None:
        common_settings = (
            Path(settings.BASE_DIR) / "hitch" / "settings" / "common.py"
        ).read_text()

        self.assertIn(
            '"HITCH_CODEX_WORKER_SLICE_MEMORY_HIGH", ""', common_settings
        )
        self.assertIn(
            'os.environ.get("HITCH_CODEX_WORKER_MEMORY_HIGH", "")', common_settings
        )
        self.assertIn(
            '"HITCH_CODEX_WORKER_SLICE_MEMORY_MAX", "65%"', common_settings
        )
        self.assertIn(
            'os.environ.get("HITCH_CODEX_WORKER_MEMORY_MAX", "40%")',
            common_settings,
        )


class LaunchWorkerProcessSystemdTests(TestCase):
    @classmethod
    @override
    def setUpTestData(cls) -> None:
        CodexInstance.objects.create(
            pk=7, pid=0, thread_id="scoped", cwd="/repo", events_path="", status=CodexInstance.STATUS_STARTING,
        )

    @override_settings(CODEX_WORKER_ISOLATION="systemd")
    @patch("hitch.main.runtime.systemd_isolation._systemd_run_for_isolation", return_value="systemd-run")
    def test_systemd_does_not_launch_without_starting_row(self, _systemd: MagicMock) -> None:
        with patch.object(systemd_isolation, "_launch_systemd_worker") as launch:
            with self.assertRaisesRegex(RuntimeError, "no longer starting"):
                codex_pool._launch_worker_process(instance_id=8)
            launch.assert_not_called()

    @override_settings(
        CODEX_WORKER_ISOLATION="systemd",
        CODEX_WORKER_MEMORY_HIGH="4G",
        CODEX_WORKER_MEMORY_MAX="12G",
        CODEX_WORKER_MEMORY_SWAP_MAX="0",
        CODEX_WORKER_SLICE="hitch-codex-workers.slice",
    )
    @patch("hitch.main.runtime.codex_pool._ensure_systemd_worker_slice")
    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value="/usr/bin/systemd-run")
    @patch("hitch.main.runtime.codex_pool.subprocess.Popen")
    def test_systemd_launches_worker_in_memory_capped_service(
        self,
        mock_popen: MagicMock,
        mock_which: MagicMock,
        mock_ensure_slice: MagicMock,
    ) -> None:
        proc = MagicMock()
        proc.pid = 999
        proc.wait.return_value = 0
        mock_popen.return_value = proc
        expected_scope = codex_pool._scope_unit_for_instance(7)

        with (
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_WORKER_LOG_DIR=Path(raw)),
        ):
            launch = codex_pool._launch_worker_process(instance_id=7)

        args, kwargs = mock_popen.call_args
        argv = args[0]
        self.assertEqual(launch.pid, 0)
        self.assertIsNone(launch.proc)
        self.assertEqual(launch.scope_unit, expected_scope)
        self.assertEqual(
            argv[:5],
            [
                "/usr/bin/systemd-run",
                "--user",
                "--quiet",
                "--collect",
                "--service-type=exec",
            ],
        )
        self.assertNotIn("--pipe", argv)
        self.assertIn(f"--unit={expected_scope.removesuffix('.service')}", argv)
        self.assertIn("--slice=hitch-codex-workers.slice", argv)
        self.assertIn("--setenv=DJANGO_SETTINGS_MODULE", argv)
        self.assertIn("--property=StandardOutput=null", argv)
        self.assertIn(
            f"--property=StandardError=append:{Path(raw) / '7.log'}", argv
        )
        # An OOM-killed child should fail without systemd tearing down a
        # surviving Codex process and losing the entire turn.
        self.assertIn("--property=OOMPolicy=continue", argv)
        # MemoryHigh/MemoryMax are silently ignored on hosts that do not
        # default to memory accounting, so the service must opt in explicitly —
        # otherwise the per-worker cap would not actually bound the worker.
        self.assertIn("--property=MemoryAccounting=yes", argv)
        self.assertIn("--property=MemoryHigh=4G", argv)
        self.assertIn("--property=MemoryMax=12G", argv)
        # Cap swap so MemoryMax is a true ceiling that OOM-kills a runaway
        # worker instead of letting it thrash swap forever.
        self.assertIn("--property=MemorySwapMax=0", argv)
        separator = argv.index("--")
        worker_argv = argv[separator + 1 :]
        self.assertEqual(worker_argv[1].endswith("manage.py"), True)
        self.assertEqual(worker_argv[2], "codex_worker")
        self.assertEqual(worker_argv[worker_argv.index("--instance-id") + 1], "7")
        self.assertTrue(kwargs["start_new_session"])
        self.assertEqual(
            kwargs["env"]["DJANGO_SETTINGS_MODULE"],
            "hitch.settings.dev",
        )
        proc.wait.assert_called_once_with(timeout=0.25)
        mock_which.assert_called_once_with("systemd-run")
        mock_ensure_slice.assert_called_once_with()

    @override_settings(CODEX_WORKER_ISOLATION="systemd")
    @patch("hitch.main.runtime.codex_pool._ensure_systemd_worker_slice")
    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value="/usr/bin/systemd-run")
    @patch("hitch.main.runtime.codex_pool.subprocess.Popen")
    def test_systemd_launch_keeps_slow_client_pending(
        self,
        mock_popen: MagicMock,
        _mock_which: MagicMock,
        _mock_ensure_slice: MagicMock,
    ) -> None:
        proc = MagicMock()
        proc.pid = 999
        proc.wait.side_effect = subprocess.TimeoutExpired("systemd-run", 0.25)
        mock_popen.return_value = proc
        expected_scope = codex_pool._scope_unit_for_instance(7)

        launch = codex_pool._launch_worker_process(instance_id=7)

        self.assertEqual(launch.pid, 0)
        self.assertIs(launch.proc, proc)
        self.assertEqual(launch.scope_unit, expected_scope)
        proc.wait.assert_called_once_with(timeout=0.25)
        proc.kill.assert_not_called()

    @override_settings(
        CODEX_WORKER_SLICE="hitch-codex-workers.slice",
        CODEX_WORKER_SLICE_MEMORY_HIGH="",
        CODEX_WORKER_SLICE_MEMORY_MAX="65%",
        CODEX_WORKER_SLICE_MEMORY_SWAP_MAX="0",
        CODEX_PARENT_SLICE="",
    )
    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value="/usr/bin/systemctl")
    @patch("hitch.main.runtime.codex_pool.subprocess.run")
    def test_worker_slice_disables_soft_throttle_but_keeps_hard_cap(
        self, mock_run: MagicMock, _mock_which: MagicMock
    ) -> None:
        mock_run.return_value = SimpleNamespace(returncode=0, stderr=b"")

        codex_pool._ensure_systemd_worker_slice()

        argv = mock_run.call_args.args[0]
        self.assertIn("MemoryAccounting=yes", argv)
        self.assertIn("MemoryHigh=infinity", argv)
        self.assertIn("MemoryMax=65%", argv)
        self.assertIn("MemorySwapMax=0", argv)

    @override_settings(CODEX_WORKER_SLICE="", CODEX_PARENT_SLICE="hitch.slice")
    @patch("hitch.main.runtime.codex_pool.shutil.which")
    @patch("hitch.main.runtime.codex_pool.subprocess.run")
    def test_skips_all_slice_configuration_when_worker_slice_disabled(
        self, mock_run: MagicMock, mock_which: MagicMock
    ) -> None:
        # Without a worker slice, workers are not placed under the parent slice
        # (`_systemd_scope_argv` omits `--slice`), so the parent-slice bias is
        # skipped too even though CODEX_PARENT_SLICE is set — it could not reach
        # those workers, and a failure on that unrelated slice would needlessly
        # abort every launch.
        codex_pool._ensure_systemd_worker_slice()

        mock_run.assert_not_called()
        mock_which.assert_not_called()

    @override_settings(
        CODEX_WORKER_SLICE="hitch-codex-workers.slice",
        CODEX_WORKER_SLICE_MEMORY_HIGH="8G",
        CODEX_WORKER_SLICE_MEMORY_MAX="10G",
    )
    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value="/usr/bin/systemctl")
    @patch("hitch.main.runtime.codex_pool.subprocess.run")
    def test_worker_slice_configuration_failure_is_fatal(
        self, mock_run: MagicMock, _mock_which: MagicMock
    ) -> None:
        mock_run.return_value = SimpleNamespace(
            returncode=1,
            stderr=b"Failed to connect to bus\n",
        )

        with self.assertRaisesRegex(RuntimeError, "Failed to connect to bus"):
            codex_pool._ensure_systemd_worker_slice()

    @override_settings(CODEX_PARENT_SLICE_CPU_WEIGHT="")
    def test_parent_slice_properties_cleared_resets_to_default(self) -> None:
        # A cleared weight must render declaratively as the cgroup-v2 default so
        # a previously-applied --runtime weight doesn't linger on the slice.
        self.assertEqual(
            codex_pool._systemd_parent_slice_properties(), ["CPUWeight=100"]
        )

    @override_settings(CODEX_PARENT_SLICE_CPU_WEIGHT="20000")
    def test_parent_slice_properties_drops_out_of_range_weight(self) -> None:
        # Out of the cgroup-v2 1..10000 range: dropped (slice keeps its current
        # weight) with a loud warning rather than failing every worker spawn.
        with self.assertLogs("hitch.main.runtime.codex_pool", level="WARNING"):
            self.assertEqual(codex_pool._systemd_parent_slice_properties(), [])

    @override_settings(CODEX_PARENT_SLICE_CPU_WEIGHT="heavy")
    def test_parent_slice_properties_drops_non_integer_weight(self) -> None:
        with self.assertLogs("hitch.main.runtime.codex_pool", level="WARNING"):
            self.assertEqual(codex_pool._systemd_parent_slice_properties(), [])

    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value=None)
    def test_apply_slice_properties_requires_systemctl(
        self, _mock_which: MagicMock
    ) -> None:
        with self.assertRaisesRegex(RuntimeError, "systemctl is required"):
            codex_pool._apply_slice_properties("hitch.slice", ["CPUWeight=20"])

    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value="/usr/bin/systemctl")
    @patch("hitch.main.runtime.codex_pool.subprocess.run", side_effect=OSError("boom"))
    def test_apply_slice_properties_wraps_exec_failure(
        self, _mock_run: MagicMock, _mock_which: MagicMock
    ) -> None:
        with self.assertRaisesRegex(
            RuntimeError, "failed to configure Codex slice hitch.slice"
        ):
            codex_pool._apply_slice_properties("hitch.slice", ["CPUWeight=20"])

    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value="/usr/bin/systemctl")
    @patch("hitch.main.runtime.codex_pool.subprocess.run")
    def test_apply_slice_properties_reports_status_without_detail(
        self, mock_run: MagicMock, _mock_which: MagicMock
    ) -> None:
        # A non-zero exit with no stderr still surfaces a fatal error naming the
        # exit status rather than failing silently.
        mock_run.return_value = SimpleNamespace(returncode=2, stderr=b"")

        with self.assertRaisesRegex(RuntimeError, "exited with status 2"):
            codex_pool._apply_slice_properties("hitch.slice", ["CPUWeight=20"])

    @override_settings(CODEX_WORKER_ISOLATION="systemd")
    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value=None)
    def test_systemd_launch_fails_closed_when_systemd_run_missing(
        self, mock_which: MagicMock
    ) -> None:
        with self.assertRaisesRegex(RuntimeError, "systemd-run is required"):
            codex_pool._launch_worker_process(instance_id=7)

        mock_which.assert_called_once_with("systemd-run")

    @override_settings(CODEX_WORKER_ISOLATION="auto")
    @patch("hitch.main.runtime.systemd_isolation._systemd_user_manager_available", return_value=False)
    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value="/usr/bin/systemd-run")
    @patch("hitch.main.runtime.codex_pool.subprocess.Popen")
    def test_auto_launch_falls_back_to_direct_when_user_manager_unavailable(
        self,
        mock_popen: MagicMock,
        mock_which: MagicMock,
        mock_user_manager: MagicMock,
    ) -> None:
        mock_popen.return_value = SimpleNamespace(pid=999)

        launch = codex_pool._launch_worker_process(instance_id=7)

        argv = mock_popen.call_args.args[0]
        self.assertEqual(launch.pid, 999)
        self.assertEqual(launch.scope_unit, "")
        self.assertEqual(argv[2], "codex_worker")
        mock_which.assert_called_once_with("systemd-run")
        mock_user_manager.assert_called_once_with()

    @override_settings(CODEX_WORKER_ISOLATION="auto")
    @patch("hitch.main.runtime.systemd_isolation._systemd_user_manager_available", return_value=True)
    @patch("hitch.main.runtime.codex_pool._ensure_systemd_worker_slice")
    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value="/usr/bin/systemd-run")
    @patch("hitch.main.runtime.codex_pool.subprocess.Popen")
    def test_auto_launch_fails_closed_when_systemd_run_fails(
        self,
        mock_popen: MagicMock,
        _mock_which: MagicMock,
        _mock_ensure_slice: MagicMock,
        _mock_user_manager: MagicMock,
    ) -> None:
        failed_proc = MagicMock()
        failed_proc.wait.return_value = 1

        def popen_side_effect(*_args: object, **kwargs: object) -> object:
            stderr = cast(Any, kwargs["stderr"])
            stderr.write(b"Failed to connect to bus\n")
            stderr.flush()
            return failed_proc

        mock_popen.side_effect = popen_side_effect

        with self.assertRaisesRegex(RuntimeError, "Failed to connect to bus"):
            codex_pool._launch_worker_process(instance_id=7)

        self.assertEqual(mock_popen.call_count, 1)

    @override_settings(CODEX_WORKER_ISOLATION="bogus")
    def test_rejects_unknown_worker_isolation(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid CODEX_WORKER_ISOLATION"):
            codex_pool._launch_worker_process(instance_id=7)

    @override_settings(CODEX_WORKER_ISOLATION="direct")
    @patch("hitch.main.runtime.codex_pool.subprocess.Popen")
    def test_forwards_optional_cli_args(
        self, mock_popen: MagicMock
    ) -> None:
        cases: list[tuple[dict[str, Any], list[tuple[str, str | None]]]] = [
            ({"reasoning_effort": "high"}, [("--reasoning-effort", "high")]),
            (
                {"sandbox_policy": "workspaceWrite"},
                [("--sandbox-policy", "workspaceWrite")],
            ),
            ({"approval_mode": "deny_all"}, [("--approval-mode", "deny_all")]),
            ({"web_search_mode": "live"}, [("--web-search-mode", "live")]),
            ({"enable_memories": True}, [("--enable-memories", None)]),
            (
                {"collaboration_mode": "default"},
                [("--collaboration-mode", "default")],
            ),
            ({"model": "gpt-5.6-sol"}, [("--model", "gpt-5.6-sol")]),
            (
                {"model": "gpt-5.4", "plan_mode": True},
                [("--model", "gpt-5.4"), ("--plan-mode", None)],
            ),
        ]
        for kwargs, expected_args in cases:
            with self.subTest(kwargs=kwargs):
                mock_popen.reset_mock()
                mock_popen.return_value = SimpleNamespace(pid=999)
                codex_pool._launch_worker_process(instance_id=7, **kwargs)

                argv = mock_popen.call_args.args[0]
                for flag, expected_value in expected_args:
                    self.assertIn(flag, argv)
                    if expected_value is not None:
                        self.assertEqual(argv[argv.index(flag) + 1], expected_value)


class SwapCapHierarchyWarningTests(TestCase):
    """The per-worker swap cushion is meaningless if the parent slice forbids
    swap: cgroup v2 swap limits are hierarchical, so a worker can never exceed
    its enclosing slice's MemorySwapMax. Raising only the worker setting is a
    silent no-op, so _warn_on_swap_cap_hierarchy surfaces the mismatch.
    """

    BASE = {
        "CODEX_WORKER_MEMORY_MAX": "4G",
        "CODEX_WORKER_SLICE_MEMORY_MAX": "10G",
    }

    @override_settings(
        CODEX_WORKER_MEMORY_SWAP_MAX="", CODEX_WORKER_SLICE_MEMORY_SWAP_MAX="0"
    )
    def test_warns_when_worker_opts_out_but_slice_still_caps(self) -> None:
        # Clearing the worker swap cap (with a hard MemoryMax still set) reads
        # as opting the worker out of a per-scope cap, but the slice still
        # enforces MemorySwapMax=0, so the worker gets no swap regardless. Warn
        # rather than letting the cleared setting silently do nothing.
        with (
            override_settings(**self.BASE),
            self.assertLogs("hitch.main.runtime.codex_pool", level="WARNING") as logs,
        ):
            codex_pool._warn_on_swap_cap_hierarchy()
        self.assertTrue(
            any("uncapped" in line and "hierarchical" in line for line in logs.output),
            logs.output,
        )

    @override_settings(
        CODEX_WORKER_MEMORY_SWAP_MAX="1G", CODEX_WORKER_SLICE_MEMORY_SWAP_MAX=""
    )
    def test_silent_when_slice_swap_is_unlimited(self) -> None:
        # An empty slice cap leaves the parent's swap unlimited, so the worker
        # cushion applies unhindered and there is nothing to warn about.
        with (
            override_settings(**self.BASE),
            self.assertNoLogs("hitch.main.runtime.codex_pool", level="WARNING"),
        ):
            codex_pool._warn_on_swap_cap_hierarchy()

    @override_settings(
        CODEX_WORKER_MEMORY_SWAP_MAX="0", CODEX_WORKER_SLICE_MEMORY_SWAP_MAX="0"
    )
    def test_silent_for_fail_fast_defaults(self) -> None:
        # The shipped 0/0 default forbids swap everywhere by design; there is no
        # cushion to defend, so it must not warn.
        with (
            override_settings(**self.BASE),
            self.assertNoLogs("hitch.main.runtime.codex_pool", level="WARNING"),
        ):
            codex_pool._warn_on_swap_cap_hierarchy()

    def test_parse_memory_bytes_handles_units_and_rejects_ambiguous(self) -> None:
        self.assertEqual(codex_pool._parse_memory_bytes("0"), 0)
        self.assertEqual(codex_pool._parse_memory_bytes("1024"), 1024)
        self.assertEqual(codex_pool._parse_memory_bytes("2G"), 2 * 1024**3)
        self.assertEqual(codex_pool._parse_memory_bytes("512m"), 512 * 1024**2)
        # Decimals, percentages, infinity, and empty are not comparable.
        for ambiguous in ("", "1.5G", "20%", "infinity"):
            self.assertIsNone(codex_pool._parse_memory_bytes(ambiguous), ambiguous)

    @override_settings(
        CODEX_WORKER_SLICE="hitch-codex-workers.slice",
        CODEX_WORKER_MEMORY_MAX="4G",
        CODEX_WORKER_SLICE_MEMORY_MAX="10G",
        CODEX_WORKER_MEMORY_SWAP_MAX="1G",
        CODEX_WORKER_SLICE_MEMORY_SWAP_MAX="0",
    )
    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value="/usr/bin/systemctl")
    @patch("hitch.main.runtime.codex_pool.subprocess.run")
    def test_ensure_slice_warns_once_per_process(
        self, mock_run: MagicMock, _mock_which: MagicMock
    ) -> None:
        mock_run.return_value = SimpleNamespace(returncode=0, stderr=b"")
        original = codex_pool._swap_hierarchy_warned
        codex_pool._swap_hierarchy_warned = False
        try:
            with self.assertLogs("hitch.main.runtime.codex_pool", level="WARNING") as logs:
                codex_pool._ensure_systemd_worker_slice()
                # A second launch must not re-emit the same warning.
                codex_pool._ensure_systemd_worker_slice()
                # assertLogs fails if nothing is logged, so emit a sentinel to
                # assert against rather than relying on the warning count alone.
                codex_pool.logger.warning("sentinel")
        finally:
            codex_pool._swap_hierarchy_warned = original
        hierarchy_warnings = [
            line for line in logs.output if "hierarchical" in line
        ]
        self.assertEqual(len(hierarchy_warnings), 1, logs.output)


    def test_worker_is_alive_handles_unset_pid_and_tracked_running_process(self) -> None:
        self.assertFalse(codex_pool.worker_is_alive(CodexInstance(pid=0)))

        pid = 98767
        instance = CodexInstance.objects.create(
            pid=pid,
            thread_id="t",
            cwd="/r",
            events_path="/dev/null",
            status=CodexInstance.STATUS_RUNNING,
        )
        proc = MagicMock()
        proc.wait.side_effect = subprocess.TimeoutExpired(cmd="worker", timeout=0)
        try:
            with codex_pool._TRACKED_WORKER_PROCS_LOCK:
                codex_pool._TRACKED_WORKER_PROCS[pid] = (
                    instance.pk,
                    cast(subprocess.Popen[bytes], proc),
                )

            self.assertTrue(codex_pool.worker_is_alive(instance))

            proc.wait.assert_called_once_with(timeout=0)
        finally:
            _forget_worker_pid(pid)


class CodexInstanceModelTests(TestCase):
    def test_str_includes_pid_thread_and_status(self) -> None:
        instance = CodexInstance(
            pid=42,
            thread_id="abc",
            cwd="/r",
            events_path="/dev/null",
            status=CodexInstance.STATUS_RUNNING,
        )
        rendered = str(instance)
        self.assertIn("pid=42", rendered)
        self.assertIn("thread_id=abc", rendered)
        self.assertIn("status=running", rendered)


class ApprovalRequestModelTests(TestCase):
    def test_str_surfaces_method_and_pending_state(self) -> None:
        instance = CodexInstance.objects.create(
            pid=1,
            thread_id="t",
            cwd="/r",
            events_path="/dev/null",
            status=CodexInstance.STATUS_RUNNING,
        )
        approval = ApprovalRequest.objects.create(
            instance=instance,
            method="item/commandExecution/requestApproval",
            params={"item": {"command": "ls"}},
        )
        rendered = str(approval)
        self.assertIn(f"pk={approval.pk}", rendered)
        self.assertIn("method=item/commandExecution/requestApproval", rendered)
        # Empty decision renders as "pending" so a glance at logs/admin
        # makes the row's open state obvious.
        self.assertIn("decision=pending", rendered)

        approval.decision = "accept"
        approval.save(update_fields=["decision"])
        self.assertIn("decision=accept", str(approval))


class ReconcileAndLookupTests(TestCase):
    def _make(
        self,
        *,
        pid: int = 1,
        thread_id: str = "t",
        status: str | None = None,
        events_path: str = "/dev/null",
    ) -> CodexInstance:
        return CodexInstance.objects.create(
            pid=pid,
            thread_id=thread_id,
            cwd="/r",
            events_path=events_path,
            status=status or CodexInstance.STATUS_COMPLETED,
        )

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_dead_records_last_auto_approval_timeout(
        self, _mock_worker_alive: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = Path(raw) / "events.jsonl"
            events_path.write_text(
                json.dumps(
                    {
                        "method": "item/autoApprovalReview/completed",
                        "payload": {
                            "action": {"command": "pkill -f target/release/bench"},
                            "review": {
                                "status": "timedOut",
                                "rationale": (
                                    "Automatic approval review timed out while "
                                    "evaluating the requested approval."
                                ),
                            },
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            instance = self._make(
                pid=13,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(events_path),
            )

            n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertIn(
            "worker process exited before reporting completion", instance.error
        )
        self.assertIn("auto-approval review timed out", instance.error)
        self.assertIn("pkill -f target/release/bench", instance.error)

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_dead_records_pending_auto_approval(
        self, _mock_worker_alive: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = Path(raw) / "events.jsonl"
            events_path.write_text(
                json.dumps(
                    {
                        "method": "item/started",
                        "payload": {
                            "item": {
                                "type": "commandExecution",
                                "status": "inProgress",
                                "command": "/bin/bash -lc 'just test'",
                            },
                        },
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "method": "item/autoApprovalReview/started",
                        "payload": {
                            "action": {"command": "/bin/bash -lc 'just test'"},
                            "review": {"status": "inProgress"},
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            instance = self._make(
                pid=14,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(events_path),
            )

            n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertIn(
            "worker process exited before reporting completion", instance.error
        )
        self.assertIn("auto-approval review in progress", instance.error)
        self.assertIn("/bin/bash -lc 'just test'", instance.error)

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_dead_ignores_completed_auto_approval_start(
        self, _mock_worker_alive: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = Path(raw) / "events.jsonl"
            action = {"command": "/bin/bash -lc 'just test'"}
            events_path.write_text(
                json.dumps(
                    {
                        "method": "item/autoApprovalReview/started",
                        "payload": {
                            "action": action,
                            "review": {"status": "inProgress"},
                        },
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "method": "item/autoApprovalReview/completed",
                        "payload": {
                            "action": action,
                            "review": {"status": "approved"},
                        },
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "method": "item/completed",
                        "payload": {
                            "item": {
                                "type": "agentMessage",
                                "text": "Continuing after approved command.",
                            },
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            instance = self._make(
                pid=15,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(events_path),
            )

            n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertIn("agent last said: Continuing after approved command.", instance.error)
        self.assertNotIn("auto-approval review in progress", instance.error)

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_dead_adds_newer_retryable_context_to_error_detail(
        self, _mock_worker_alive: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = Path(raw) / "events.jsonl"
            events_path.write_text(
                json.dumps(
                    {
                        "method": "error",
                        "payload": {
                            "error": {
                                "message": "turn failed",
                                "additionalDetails": "executor exited",
                            },
                        },
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "method": "error",
                        "payload": {
                            "error": {
                                "message": "Reconnecting... 4/5",
                                "additionalDetails": "request timed out",
                            },
                            "willRetry": True,
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            instance = self._make(
                pid=20,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(events_path),
            )

            n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertIn("last event: turn failed: executor exited", instance.error)
        self.assertIn(
            "last retryable error: Reconnecting... 4/5: request timed out",
            instance.error,
        )

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_dead_uses_recorded_order_for_retryable_progress(
        self, _mock_worker_alive: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = Path(raw) / "events.jsonl"
            events_path.write_text(
                json.dumps(
                    {
                        "method": "error",
                        "payload": {
                            "error": {
                                "message": "Reconnecting... 4/5",
                                "additionalDetails": "request timed out",
                            },
                            "willRetry": True,
                        },
                        "recordedAt": 200,
                        "eventSeq": 2,
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "method": "thread/goal/updated",
                        "payload": {"threadId": "t", "objective": "older goal"},
                        "recordedAt": 100,
                        "eventSeq": 1,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            instance = self._make(
                pid=22,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(events_path),
            )

            n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertIn(
            "last event: retryable error: Reconnecting... 4/5: request timed out",
            instance.error,
        )

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_dead_keeps_retryable_error_after_malformed_event_method(
        self, _mock_worker_alive: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = Path(raw) / "events.jsonl"
            events_path.write_text(
                json.dumps(
                    {
                        "method": "error",
                        "payload": {
                            "error": {
                                "message": "Reconnecting... 4/5",
                                "additionalDetails": "request timed out",
                            },
                            "willRetry": True,
                        },
                    }
                )
                + "\n"
                + json.dumps({"method": 123, "payload": {}})
                + "\n",
                encoding="utf-8",
            )
            instance = self._make(
                pid=21,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(events_path),
            )

            n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertIn(
            "last event: retryable error: Reconnecting... 4/5: request timed out",
            instance.error,
        )

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_dead_drops_stale_retryable_error_after_progress(
        self, _mock_worker_alive: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = Path(raw) / "events.jsonl"
            events_path.write_text(
                json.dumps(
                    {
                        "method": "error",
                        "payload": {
                            "error": {
                                "message": "Reconnecting... 2/5",
                                "additionalDetails": "request timed out",
                            },
                            "willRetry": True,
                        },
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "method": "item/completed",
                        "payload": {
                            "item": {
                                "type": "commandExecution",
                                "status": "completed",
                                "command": "/bin/bash -lc 'just test'",
                            },
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            instance = self._make(
                pid=17,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(events_path),
            )

            n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertIn("command completed:", instance.error)
        self.assertIn("/bin/bash -lc 'just test'", instance.error)
        self.assertNotIn("last retryable error", instance.error)
        self.assertNotIn("Reconnecting... 2/5", instance.error)

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_dead_treats_approved_auto_approval_as_progress(
        self, _mock_worker_alive: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = Path(raw) / "events.jsonl"
            action = {"command": "/bin/bash -lc 'just test'"}
            events_path.write_text(
                json.dumps(
                    {
                        "method": "error",
                        "payload": {
                            "error": {
                                "message": "Reconnecting... 2/5",
                                "additionalDetails": "request timed out",
                            },
                            "willRetry": True,
                        },
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "method": "item/autoApprovalReview/completed",
                        "payload": {
                            "action": action,
                            "review": {"status": "approved"},
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            instance = self._make(
                pid=18,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(events_path),
            )

            n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertEqual(
            instance.error,
            "worker process exited before reporting completion",
        )

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_dead_records_worker_log_tail(
        self, _mock_worker_alive: MagicMock
    ) -> None:
        with (
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_WORKER_LOG_DIR=Path(raw) / "logs"),
        ):
            instance = self._make(
                pid=16,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(Path(raw) / "missing.jsonl"),
            )
            log_path = codex_pool.worker_log_path(instance.pk)
            log_path.parent.mkdir(parents=True)
            log_path.write_text(
                "worker starting\n"
                "Traceback (most recent call last):\n"
                "SystemExit: transport closed\n",
                encoding="utf-8",
            )

            n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertIn(
            "worker process exited before reporting completion", instance.error
        )
        self.assertIn("worker log:", instance.error)
        self.assertIn("SystemExit: transport closed", instance.error)

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_cancels_pending_requests_of_dead_worker(
        self, _mock_alive: MagicMock
    ) -> None:
        # A worker that dies mid-approval leaves the ApprovalRequest/UserInputRequest
        # rows pending. Nothing alive will ever consume them, so the reconcile sweep
        # must cancel them — otherwise the browser keeps an actionable card for a
        # dead turn and a click returns 200 while the decision is silently dropped.
        instance = self._make(pid=30, status=CodexInstance.STATUS_RUNNING)
        approval = ApprovalRequest.objects.create(
            instance=instance,
            method="item/commandExecution/requestApproval",
            params={},
        )
        input_request = UserInputRequest.objects.create(
            instance=instance,
            method="item/userInput/request",
            params={},
        )

        n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        instance.refresh_from_db()
        approval.refresh_from_db()
        input_request.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertEqual(approval.decision, ApprovalRequest.DECISION_CANCEL)
        self.assertIsNotNone(approval.decided_at)
        self.assertEqual(input_request.response, {"answers": {}})
        self.assertIsNotNone(input_request.responded_at)

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_preserves_row_that_completed_during_sweep(
        self, _mock_alive: MagicMock
    ) -> None:
        # The worker can write its terminal status in the gap between the
        # pending-row read and the failed-marking write; the conditional UPDATE
        # must not retroactively rewrite that completed turn as failed.
        instance = self._make(pid=20, status=CodexInstance.STATUS_RUNNING)
        pending = list(CodexInstance.objects.filter(pk=instance.pk))
        CodexInstance.objects.filter(pk=instance.pk).update(
            status=CodexInstance.STATUS_COMPLETED
        )

        n = reconciliation._mark_dead_instances_failed(pending)

        instance.refresh_from_db()
        self.assertEqual(n, 0)
        self.assertEqual(instance.status, CodexInstance.STATUS_COMPLETED)
        self.assertEqual(instance.error, "")
        self.assertIsNone(instance.ended_at)

    def test_reconcile_fails_stale_unassigned_pid_after_grace_window(self) -> None:
        # The pid=0 reprieve must be bounded: if the Django parent crashed
        # between row commit and pid assignment, the orphaned row would
        # otherwise pin the session in ``starting`` forever. After the launch
        # grace window expires, reconcile_dead reclaims it.
        instance = self._make(pid=0, status=CodexInstance.STATUS_STARTING)
        CodexInstance.objects.filter(pk=instance.pk).update(
            started_at=timezone.now() - timedelta(minutes=10)
        )

        n = reconciliation.reconcile_dead()

        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertEqual(n, 1)


    def test_cleanup_keeps_attachment_ledger_for_unlink_failures(self) -> None:
        with (
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_EVENTS_DIR=Path(raw)),
        ):
            image_path = codex_pool.input_attachments_dir() / "busy" / "1.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(b"image")
            instance = self._make(status=CodexInstance.STATUS_FAILED)
            CodexInstance.objects.filter(pk=instance.pk).update(
                input_image_paths=[str(image_path)],
                input_attachment_paths=[str(image_path)],
            )

            with patch.object(Path, "unlink", side_effect=OSError("busy")):
                codex_pool.cleanup_input_images_for(instance)

            instance.refresh_from_db()
            self.assertEqual(instance.input_image_paths, [])
            self.assertEqual(instance.input_attachment_paths, [str(image_path)])
            self.assertTrue(instance.input_attachment_cleanup_requested)
            self.assertTrue(image_path.exists())

    def test_cleanup_preserves_concurrently_added_attachment(self) -> None:
        # A steer image can land between the candidate read and the ledger
        # write; the locked read-modify-write must not clobber it.
        with (
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_EVENTS_DIR=Path(raw)),
        ):
            attachments = codex_pool.input_attachments_dir()
            path_a = attachments / "a" / "1.png"
            path_b = attachments / "b" / "1.png"
            for path in (path_a, path_b):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"image")
            instance = self._make(status=CodexInstance.STATUS_FAILED)
            CodexInstance.objects.filter(pk=instance.pk).update(
                input_attachment_paths=[str(path_a)],
            )

            injected = {"done": False}

            def _inject_concurrent_add(*args: Any, **kwargs: Any) -> None:
                if not injected["done"]:
                    injected["done"] = True
                    CodexInstance.objects.filter(pk=instance.pk).update(
                        input_attachment_paths=[str(path_a), str(path_b)],
                    )
                return

            with patch.object(Path, "unlink", side_effect=_inject_concurrent_add):
                codex_pool.cleanup_input_images_for(instance)

            instance.refresh_from_db()
            self.assertEqual(instance.input_attachment_paths, [str(path_b)])
            self.assertTrue(instance.input_attachment_cleanup_requested)

    def test_retry_failed_input_image_cleanups_retries_requested_rows(self) -> None:
        with (
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_EVENTS_DIR=Path(raw)),
        ):
            retry_path = codex_pool.input_attachments_dir() / "retry" / "1.png"
            retained_path = codex_pool.input_attachments_dir() / "retained" / "1.png"
            for path in (retry_path, retained_path):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"image")
            retry_instance = self._make(status=CodexInstance.STATUS_FAILED)
            retained_instance = self._make(status=CodexInstance.STATUS_COMPLETED)
            CodexInstance.objects.filter(pk=retry_instance.pk).update(
                input_attachment_paths=[str(retry_path)],
                input_attachment_cleanup_requested=True,
            )
            CodexInstance.objects.filter(pk=retained_instance.pk).update(
                input_image_paths=[str(retained_path)],
                input_attachment_paths=[str(retained_path)],
            )

            retried = codex_pool.retry_failed_input_image_cleanups()

            self.assertEqual(retried, 1)
            self.assertFalse(retry_path.exists())
            self.assertTrue(retained_path.exists())
            retry_instance.refresh_from_db()
            retained_instance.refresh_from_db()
            self.assertEqual(retry_instance.input_attachment_paths, [])
            self.assertFalse(retry_instance.input_attachment_cleanup_requested)
            self.assertEqual(
                retained_instance.input_attachment_paths, [str(retained_path)]
            )


    def test_cleanup_keeps_attachment_ledger_for_paths_outside_root(self) -> None:
        outside_path = "/tmp/not-hitch-input.png"
        instance = self._make(
            status=CodexInstance.STATUS_FAILED,
        )
        CodexInstance.objects.filter(pk=instance.pk).update(
            input_image_paths=[outside_path],
            input_attachment_paths=[outside_path],
        )

        with tempfile.TemporaryDirectory() as raw, override_settings(
            CODEX_EVENTS_DIR=Path(raw)
        ):
            codex_pool.cleanup_input_images_for(instance)

        instance.refresh_from_db()
        self.assertEqual(instance.input_image_paths, [])
        self.assertEqual(instance.input_attachment_paths, [outside_path])
        self.assertTrue(instance.input_attachment_cleanup_requested)

    @patch("hitch.main.workflows.pr_tracking.supersede_pr_after_turn")
    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_updates_pr_state_for_dead_workers(
        self, _mock_worker_alive: MagicMock, mock_notify: MagicMock
    ) -> None:
        instance = self._make(
            pid=10,
            status=CodexInstance.STATUS_RUNNING,
        )

        n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        mock_notify.assert_called_once()
        notified = mock_notify.call_args.args[0]
        self.assertEqual(notified.pk, instance.pk)
        self.assertEqual(notified.status, CodexInstance.STATUS_FAILED)

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=False)
    def test_reconcile_marks_recycled_pid_failed(
        self, mock_identity: MagicMock
    ) -> None:
        instance = self._make(pid=4321, status=CodexInstance.STATUS_RUNNING)

        n = reconciliation.reconcile_dead()

        self.assertEqual(n, 1)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertIn("exited", instance.error)
        mock_identity.assert_called_once_with(4321, instance.pk)

    def test_reconcile_sweeps_finished_tracked_workers(self) -> None:
        pid = 98768
        instance = self._make(pid=pid, status=CodexInstance.STATUS_RUNNING)
        proc = MagicMock()
        proc.wait.return_value = 0
        try:
            with codex_pool._TRACKED_WORKER_PROCS_LOCK:
                codex_pool._TRACKED_WORKER_PROCS[pid] = (
                    instance.pk,
                    cast(subprocess.Popen[bytes], proc),
                )

            n = reconciliation.reconcile_dead()

            self.assertEqual(n, 1)
            proc.wait.assert_called_once_with(timeout=0)
            instance.refresh_from_db()
            self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
            with codex_pool._TRACKED_WORKER_PROCS_LOCK:
                self.assertNotIn(pid, codex_pool._TRACKED_WORKER_PROCS)
                self.assertNotIn((pid, instance.pk), codex_pool._REAPED_WORKERS)
        finally:
            _forget_worker_pid(pid)

    @patch("hitch.main.runtime.codex_pool.threading.Thread")
    def test_reaper_thread_start_failure_keeps_worker_tracked_for_sweep(
        self, thread_cls: MagicMock
    ) -> None:
        pid = 98769
        instance = self._make(pid=pid, status=CodexInstance.STATUS_RUNNING)
        proc = MagicMock(pid=pid)
        thread_cls.return_value.start.side_effect = RuntimeError("thread limit")

        try:
            codex_pool._track_worker_process(
                instance.pk,
                cast(subprocess.Popen[bytes], proc),
            )

            with codex_pool._TRACKED_WORKER_PROCS_LOCK:
                self.assertEqual(
                    codex_pool._TRACKED_WORKER_PROCS[pid],
                    (instance.pk, proc),
                )
        finally:
            _forget_worker_pid(pid)


class ReapScopeCgroupTests(TestCase):
    def _make(self, *, systemd_scope_unit: str = "", pid: int = 7) -> CodexInstance:
        return CodexInstance.objects.create(
            pid=pid,
            thread_id="t",
            cwd="/r",
            events_path="/dev/null",
            status=CodexInstance.STATUS_FAILED,
            systemd_scope_unit=systemd_scope_unit,
        )

    @patch("hitch.main.runtime.systemd_isolation._scope_has_live_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool._force_kill_instance")
    def test_skips_scope_reused_by_a_live_worker(
        self, mock_force_kill: MagicMock, _mock_live: MagicMock
    ) -> None:
        # Scope names are not deployment-unique. Our worker is already dead, so a
        # live worker now in the scope means another checkout reused the name --
        # signaling it would kill that launch, so skip.
        instance = self._make(systemd_scope_unit="hitch-codex-worker-7.service")

        systemd_isolation._reap_scope_cgroup(instance)

        mock_force_kill.assert_not_called()

    @patch("hitch.main.runtime.systemd_isolation._scope_has_live_worker", return_value=False)
    @patch("hitch.main.runtime.codex_pool._force_kill_instance")
    def test_swallows_missing_scope(
        self, mock_force_kill: MagicMock, _mock_live: MagicMock
    ) -> None:
        # An already empty/collected scope reports ProcessLookupError; that is the
        # success case (nothing left to reap), not an error to propagate.
        mock_force_kill.side_effect = ProcessLookupError
        instance = self._make(systemd_scope_unit="hitch-codex-worker-7.service")

        systemd_isolation._reap_scope_cgroup(instance)  # must not raise

    @patch("hitch.main.runtime.systemd_isolation._scope_has_live_worker", return_value=False)
    @patch("hitch.main.runtime.codex_pool._force_kill_instance")
    def test_swallows_kill_failure(
        self, mock_force_kill: MagicMock, _mock_live: MagicMock
    ) -> None:
        mock_force_kill.side_effect = OSError("boom")
        instance = self._make(systemd_scope_unit="hitch-codex-worker-7.service")

        systemd_isolation._reap_scope_cgroup(instance)  # best-effort: must not raise

    @patch("hitch.main.runtime.systemd_isolation._scope_has_live_worker", return_value=False)
    @patch("hitch.main.runtime.codex_pool._force_kill_instance")
    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=False)
    def test_reconcile_reaps_dead_systemd_worker_cgroup(
        self,
        _mock_alive: MagicMock,
        mock_force_kill: MagicMock,
        _mock_live: MagicMock,
    ) -> None:
        # A wedged/OOM-killed systemd worker reaped by the reconcile sweep has its
        # cgroup swept so a reparented grandchild can't keep holding memory.
        scoped = CodexInstance.objects.create(
            pid=10,
            thread_id="t",
            cwd="/r",
            events_path="/dev/null",
            status=CodexInstance.STATUS_RUNNING,
            systemd_scope_unit="hitch-codex-worker-10.service",
        )
        direct = CodexInstance.objects.create(
            pid=11,
            thread_id="t",
            cwd="/r",
            events_path="/dev/null",
            status=CodexInstance.STATUS_RUNNING,
        )

        reconciliation._mark_dead_instances_failed(
            list(CodexInstance.objects.filter(pk__in=[scoped.pk, direct.pk]))
        )

        scoped.refresh_from_db()
        self.assertEqual(scoped.status, CodexInstance.STATUS_FAILED)
        # Only the systemd worker's cgroup is swept; the direct worker is skipped.
        mock_force_kill.assert_called_once()
        self.assertEqual(mock_force_kill.call_args.args[0].pk, scoped.pk)


class ScopeHasLiveWorkerTests(SimpleTestCase):
    def _proc(self, entries: dict[str, dict[str, bytes]]) -> MagicMock:
        # Build a fake /proc whose iterdir yields entries; each entry exposes
        # ``cmdline``/``cgroup`` files via the ``/`` operator.
        def make_entry(name: str, files: dict[str, bytes]) -> MagicMock:
            entry = MagicMock()
            entry.name = name

            def child(fname: str) -> MagicMock:
                f = MagicMock()
                if fname in files:
                    f.read_bytes.return_value = files[fname]
                else:
                    f.read_bytes.side_effect = FileNotFoundError
                return f

            entry.__truediv__.side_effect = child
            return entry

        proc_root = MagicMock()
        proc_root.exists.return_value = True
        proc_root.iterdir.return_value = [
            make_entry(name, files) for name, files in entries.items()
        ]
        return proc_root

    def test_true_when_worker_runs_in_systemd_service(self) -> None:
        proc_root = self._proc(
            {
                "100": {
                    "cmdline": b"python\x00manage.py\x00codex_worker\x00",
                    "cgroup": b"0::/u.slice/hitch-codex-worker-7.service\n",
                },
            }
        )
        self.assertTrue(
            systemd_isolation._scope_has_live_worker(
                "hitch-codex-worker-7.service", proc_root=proc_root
            )
        )

    def test_false_when_only_a_grandchild_runs_in_scope(self) -> None:
        # A leaked ``cargo bench`` is not a codex_worker, so the unit is still
        # ours to reap.
        proc_root = self._proc(
            {
                "200": {
                    "cmdline": b"cargo\x00bench\x00",
                    "cgroup": b"0::/u.slice/hitch-codex-worker-7.service\n",
                },
            }
        )
        self.assertFalse(
            systemd_isolation._scope_has_live_worker(
                "hitch-codex-worker-7.service", proc_root=proc_root
            )
        )

    def test_false_without_proc(self) -> None:
        proc_root = MagicMock()
        proc_root.exists.return_value = False
        self.assertFalse(
            systemd_isolation._scope_has_live_worker(
                "hitch-codex-worker-7.service", proc_root=proc_root
            )
        )

    def test_skips_non_numeric_and_unreadable_entries(self) -> None:
        # Non-pid entries are ignored, and a pid whose cmdline or cgroup file
        # vanishes mid-scan is skipped rather than raising.
        proc_root = self._proc(
            {
                "cpuinfo": {},  # not a pid
                "400": {},  # cmdline read fails
                "500": {  # worker, but cgroup read fails
                    "cmdline": b"python\x00manage.py\x00codex_worker\x00",
                },
            }
        )
        self.assertFalse(
            systemd_isolation._scope_has_live_worker(
                "hitch-codex-worker-7.service", proc_root=proc_root
            )
        )

    def test_worker_unit_from_pid_cgroup_returns_service(self) -> None:
        with tempfile.TemporaryDirectory() as proc_root:
            pid_dir = Path(proc_root) / "700"
            pid_dir.mkdir()
            (pid_dir / "cgroup").write_bytes(
                b"0::/user.slice/hitch-codex-worker-7.service\n"
            )

            unit = systemd_isolation._worker_unit_from_pid_cgroup(
                700, 7, proc_root=Path(proc_root)
            )

        self.assertEqual(unit, "hitch-codex-worker-7.service")

    def test_worker_unit_from_pid_cgroup_ignores_wrong_instance(self) -> None:
        with tempfile.TemporaryDirectory() as proc_root:
            pid_dir = Path(proc_root) / "702"
            pid_dir.mkdir()
            (pid_dir / "cgroup").write_bytes(
                b"0::/user.slice/hitch-codex-worker-99.scope\n"
            )

            unit = systemd_isolation._worker_unit_from_pid_cgroup(
                702, 7, proc_root=Path(proc_root)
            )

        self.assertIsNone(unit)


class ReconcileOrphanedWorkersTests(TestCase):
    def _make(
        self,
        *,
        pid: int = 1,
        status: str = CodexInstance.STATUS_RUNNING,
    ) -> CodexInstance:
        return CodexInstance.objects.create(
            pid=pid,
            thread_id="t",
            cwd="/r",
            events_path="/dev/null",
            status=status,
        )

    @patch("hitch.main.runtime.codex_pool._force_kill_instance")
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.systemd_isolation._worker_unit_from_pid_cgroup", return_value=None)
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker")
    @patch("hitch.main.runtime.reconciliation._iter_running_worker_pids")
    def test_kills_systemd_worker_with_no_instance_row(
        self,
        mock_iter: MagicMock,
        mock_identity: MagicMock,
        _mock_cgroup_unit: MagicMock,
        mock_killpg: MagicMock,
        mock_force_kill: MagicMock,
    ) -> None:
        # Row gone (reset DB) but a systemd worker is still alive: it is not a
        # session leader, so the killpg path would skip it. Reap it through its
        # derived unit instead so its app-server / DB lock is released.
        mock_identity.side_effect = (
            lambda pid, iid, require_session_leader=True: not require_session_leader
        )
        mock_iter.return_value = [(5002, 999999)]

        killed = reconciliation.reconcile_orphaned_workers()

        self.assertEqual(killed, 1)
        mock_killpg.assert_not_called()
        mock_force_kill.assert_called_once()
        target = mock_force_kill.call_args.args[0]
        self.assertEqual(
            target.systemd_scope_unit, codex_pool._scope_unit_for_instance(999999)
        )

    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.reconciliation._iter_running_worker_pids")
    def test_reaps_only_the_orphan_among_a_mix(
        self, mock_iter: MagicMock, _mock_identity: MagicMock, mock_killpg: MagicMock
    ) -> None:
        live = self._make(pid=5006, status=CodexInstance.STATUS_RUNNING)
        leaked = self._make(pid=5007, status=CodexInstance.STATUS_FAILED)
        mock_iter.return_value = [(5006, live.pk), (5007, leaked.pk)]

        killed = reconciliation.reconcile_orphaned_workers()

        self.assertEqual(killed, 1)
        mock_killpg.assert_called_once_with(5007, signal.SIGKILL)

    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=False)
    @patch("hitch.main.runtime.reconciliation._iter_running_worker_pids")
    def test_does_not_kill_when_identity_recheck_fails(
        self, mock_iter: MagicMock, _mock_identity: MagicMock, mock_killpg: MagicMock
    ) -> None:
        # The pid was recycled between the /proc scan and the kill: never signal.
        done = self._make(pid=5008, status=CodexInstance.STATUS_COMPLETED)
        mock_iter.return_value = [(5008, done.pk)]

        killed = reconciliation.reconcile_orphaned_workers()

        self.assertEqual(killed, 0)
        mock_killpg.assert_not_called()

    @patch("hitch.main.runtime.codex_pool._force_kill_instance")
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.reconciliation._iter_running_worker_pids")
    def test_scoped_worker_killed_via_force_kill_instance(
        self,
        mock_iter: MagicMock,
        mock_identity: MagicMock,
        mock_killpg: MagicMock,
        mock_force_kill: MagicMock,
    ) -> None:
        scoped = self._make(pid=5009, status=CodexInstance.STATUS_COMPLETED)
        scoped.systemd_scope_unit = "codex-worker-5009.scope"
        scoped.save(update_fields=["systemd_scope_unit"])
        mock_iter.return_value = [(5009, scoped.pk)]

        killed = reconciliation.reconcile_orphaned_workers()

        self.assertEqual(killed, 1)
        # Scoped workers are killed through systemctl, not a raw killpg -- but
        # only after reverifying the scanned pid belongs to this deployment.
        mock_identity.assert_called_once_with(5009, scoped.pk, require_session_leader=False)
        mock_force_kill.assert_called_once()
        mock_killpg.assert_not_called()

    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.reconciliation._iter_running_worker_pids")
    def test_spares_terminal_worker_within_grace(
        self, mock_iter: MagicMock, _mock_identity: MagicMock, mock_killpg: MagicMock
    ) -> None:
        # Just reached a terminal status: the worker is still running its
        # post-terminal hooks (notify system agents, image cleanup), so it must
        # not be killed yet.
        done = self._make(pid=5011, status=CodexInstance.STATUS_COMPLETED)
        done.ended_at = timezone.now()
        done.save(update_fields=["ended_at"])
        mock_iter.return_value = [(5011, done.pk)]

        killed = reconciliation.reconcile_orphaned_workers()

        self.assertEqual(killed, 0)
        mock_killpg.assert_not_called()

    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.reconciliation._iter_running_worker_pids")
    def test_kills_terminal_worker_past_grace(
        self, mock_iter: MagicMock, _mock_identity: MagicMock, mock_killpg: MagicMock
    ) -> None:
        done = self._make(pid=5012, status=CodexInstance.STATUS_COMPLETED)
        done.ended_at = timezone.now() - reconciliation._ORPHAN_REAP_GRACE - timedelta(
            seconds=5
        )
        done.save(update_fields=["ended_at"])
        mock_iter.return_value = [(5012, done.pk)]

        killed = reconciliation.reconcile_orphaned_workers()

        self.assertEqual(killed, 1)
        mock_killpg.assert_called_once_with(5012, signal.SIGKILL)

    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.reconciliation._iter_running_worker_pids")
    def test_spares_supervised_worker_mid_terminal_commit(
        self, mock_iter: MagicMock, _mock_identity: MagicMock, mock_killpg: MagicMock
    ) -> None:
        # Terminal status but no ended_at recorded yet and still supervised by
        # this process: it is mid terminal-commit, not leaked.
        done = self._make(pid=5013, status=CodexInstance.STATUS_COMPLETED)
        self.assertIsNone(done.ended_at)
        mock_iter.return_value = [(5013, done.pk)]
        with codex_pool._TRACKED_WORKER_PROCS_LOCK:
            codex_pool._TRACKED_WORKER_PROCS[5013] = (done.pk, cast(Any, MagicMock()))
        self.addCleanup(_forget_worker_pid, 5013)

        killed = reconciliation.reconcile_orphaned_workers()

        self.assertEqual(killed, 0)
        mock_killpg.assert_not_called()

    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.reconciliation._iter_running_worker_pids")
    def test_reaps_supervised_worker_wedged_past_grace(
        self, mock_iter: MagicMock, _mock_identity: MagicMock, mock_killpg: MagicMock
    ) -> None:
        # A worker this process spawned that is terminal and hung past the grace
        # is the exact same-process process holding the lock: it MUST be killed,
        # not exempted forever by the tracked check.
        done = self._make(pid=5015, status=CodexInstance.STATUS_COMPLETED)
        done.ended_at = timezone.now() - reconciliation._ORPHAN_REAP_GRACE - timedelta(
            seconds=5
        )
        done.save(update_fields=["ended_at"])
        mock_iter.return_value = [(5015, done.pk)]
        with codex_pool._TRACKED_WORKER_PROCS_LOCK:
            codex_pool._TRACKED_WORKER_PROCS[5015] = (done.pk, cast(Any, MagicMock()))
        self.addCleanup(_forget_worker_pid, 5015)

        killed = reconciliation.reconcile_orphaned_workers()

        self.assertEqual(killed, 1)
        mock_killpg.assert_called_once_with(5015, signal.SIGKILL)

    @patch("hitch.main.runtime.codex_pool.os.killpg", side_effect=ProcessLookupError)
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.reconciliation._iter_running_worker_pids")
    def test_kill_already_gone_counts_as_not_killed(
        self, mock_iter: MagicMock, _mock_identity: MagicMock, _mock_killpg: MagicMock
    ) -> None:
        # The leaked process exited between scan and signal: not counted, no raise.
        done = self._make(pid=5014, status=CodexInstance.STATUS_COMPLETED)
        mock_iter.return_value = [(5014, done.pk)]

        self.assertEqual(reconciliation.reconcile_orphaned_workers(), 0)

    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.reconciliation._iter_running_worker_pids")
    def test_kills_nothing_when_expected_set_unreadable(
        self, mock_iter: MagicMock, mock_killpg: MagicMock
    ) -> None:
        done = self._make(pid=5010, status=CodexInstance.STATUS_COMPLETED)
        mock_iter.return_value = [(5010, done.pk)]

        with patch.object(
            CodexInstance.all_hosts,
            "filter",
            side_effect=Exception("db down"),
        ):
            killed = reconciliation.reconcile_orphaned_workers()

        # Never act on incomplete information.
        self.assertEqual(killed, 0)
        mock_killpg.assert_not_called()
class IterRunningWorkerPidsTests(SimpleTestCase):
    def _write_cmdline(self, proc_root: Path, pid: int, argv: list[bytes]) -> None:
        pid_dir = proc_root / str(pid)
        pid_dir.mkdir()
        (pid_dir / "cmdline").write_bytes(b"\0".join(argv) + b"\0")

    def test_matches_our_worker_and_scopes_out_other_deployments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            ours = "/srv/hitch/manage.py"
            # Our worker.
            self._write_cmdline(
                proc_root,
                100,
                [b"python", ours.encode(), b"codex_worker", b"--instance-id", b"7"],
            )
            # Another Hitch checkout under the same user: same codex_worker marker
            # but a different manage.py path -- must be ignored.
            self._write_cmdline(
                proc_root,
                101,
                [
                    b"python",
                    b"/other/hitch/manage.py",
                    b"codex_worker",
                    b"--instance-id",
                    b"7",
                ],
            )
            # Unrelated process.
            self._write_cmdline(proc_root, 102, [b"bash", b"-l"])
            # A non-pid entry must be skipped without error.
            (proc_root / "not-a-pid").mkdir()
            # A pid dir whose cmdline cannot be read is skipped, not fatal.
            (proc_root / "104").mkdir()

            found = sorted(
                reconciliation._iter_running_worker_pids(
                    proc_root=proc_root, manage_py=ours
                )
            )

        self.assertEqual(found, [(100, 7)])

    def test_skips_malformed_instance_id_and_missing_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            ours = "/srv/hitch/manage.py"
            self._write_cmdline(
                proc_root,
                200,
                [b"python", ours.encode(), b"codex_worker", b"--instance-id", b"x"],
            )
            self._write_cmdline(
                proc_root,
                201,
                [b"python", ours.encode(), b"codex_worker"],
            )

            found = list(
                reconciliation._iter_running_worker_pids(
                    proc_root=proc_root, manage_py=ours
                )
            )

        self.assertEqual(found, [])

    def test_no_proc_root_yields_nothing(self) -> None:
        missing = Path(tempfile.gettempdir()) / "definitely-not-here-12345"
        self.assertEqual(
            list(
                reconciliation._iter_running_worker_pids(
                    proc_root=missing, manage_py="/srv/hitch/manage.py"
                )
            ),
            [],
        )


class IterCodexAppServerPidsTests(SimpleTestCase):
    _DEPLOYMENT = "/srv/hitch"
    _MARKER = f"{reconciliation._APP_SERVER_DEPLOYMENT_ENV}={_DEPLOYMENT}".encode()
    _APP_SERVER_ARGV = [
        b"/usr/local/bin/codex",
        b"--config",
        b"features.memories=false",
        b"app-server",
        b"--listen",
        b"stdio://",
    ]

    def _write_proc(
        self,
        proc_root: Path,
        pid: int,
        argv: list[bytes],
        environ: list[bytes] | None = None,
        ppid: int | None = None,
    ) -> None:
        pid_dir = proc_root / str(pid)
        pid_dir.mkdir()
        (pid_dir / "cmdline").write_bytes(b"\0".join(argv) + b"\0")
        if environ is not None:
            (pid_dir / "environ").write_bytes(b"\0".join(environ) + b"\0")
        if ppid is not None:
            # Minimal /proc/<pid>/stat: "pid (comm) state ppid ...". The comm is
            # deliberately given spaces and a ")" to exercise the parser.
            (pid_dir / "stat").write_text(f"{pid} (codex app) S {ppid} 0 0\n")

    def test_matches_our_app_server_and_scopes_out_others(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            # Our app-server: SDK invocation + our deployment marker.
            self._write_proc(
                proc_root, 100, self._APP_SERVER_ARGV, [b"PATH=/usr/bin", self._MARKER]
            )
            # Another checkout's app-server: identical command line, but its
            # environ carries a different deployment id -- must be ignored.
            self._write_proc(
                proc_root,
                101,
                self._APP_SERVER_ARGV,
                [
                    f"{reconciliation._APP_SERVER_DEPLOYMENT_ENV}=/other/hitch".encode(),
                ],
            )
            # An app-server with no marker at all (e.g. pre-upgrade) -- ignored.
            self._write_proc(proc_root, 102, self._APP_SERVER_ARGV, [b"PATH=/usr/bin"])
            # An interactive codex TUI -- no app-server stdio markers -- ignored
            # even though it carries our marker.
            self._write_proc(
                proc_root, 103, [b"/usr/local/bin/codex", b"chat"], [self._MARKER]
            )
            # Unrelated process.
            self._write_proc(proc_root, 104, [b"bash", b"-l"], [self._MARKER])
            # Non-pid entry and an unreadable pid dir are skipped, not fatal.
            (proc_root / "not-a-pid").mkdir()
            (proc_root / "105").mkdir()

            found = sorted(
                reconciliation._iter_codex_app_server_pids(
                    proc_root=proc_root, deployment_id=self._DEPLOYMENT
                )
            )

        self.assertEqual(found, [100])

    def test_unreadable_environ_is_not_matched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            # cmdline matches but environ is missing -- cannot confirm ownership.
            self._write_proc(proc_root, 200, self._APP_SERVER_ARGV)

            found = list(
                reconciliation._iter_codex_app_server_pids(
                    proc_root=proc_root, deployment_id=self._DEPLOYMENT
                )
            )

        self.assertEqual(found, [])

    def test_defaults_deployment_id_from_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            marker = (
                f"{reconciliation._APP_SERVER_DEPLOYMENT_ENV}="
                f"{reconciliation._app_server_deployment_id()}"
            ).encode()
            self._write_proc(proc_root, 300, self._APP_SERVER_ARGV, [marker])

            found = list(
                reconciliation._iter_codex_app_server_pids(proc_root=proc_root)
            )

        self.assertEqual(found, [300])


class NukeCodexAppServersTests(SimpleTestCase):
    _DEPLOYMENT = "/srv/hitch"

    def _proc_root(self, tmp: str) -> Path:
        return Path(tmp)

    def _write_app_server(
        self, proc_root: Path, pid: int, ppid: int | None = None
    ) -> None:
        marker = (
            f"{reconciliation._APP_SERVER_DEPLOYMENT_ENV}="
            f"{reconciliation._app_server_deployment_id()}"
        ).encode()
        pid_dir = proc_root / str(pid)
        pid_dir.mkdir()
        (pid_dir / "cmdline").write_bytes(
            b"\0".join(
                [b"/usr/local/bin/codex", b"app-server", b"--listen", b"stdio://"]
            )
            + b"\0"
        )
        (pid_dir / "environ").write_bytes(marker + b"\0")
        if ppid is not None:
            (pid_dir / "stat").write_text(f"{pid} (codex) S {ppid} 0 0\n")

    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_recycled_pid_failing_recheck_is_not_signaled(
        self, mock_kill: MagicMock
    ) -> None:
        # The pid matched during the scan but its /proc entry no longer looks
        # like our app-server at signal time (recycled): it must not be killed.
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            self._write_app_server(proc_root, 111)

            with patch(
                "hitch.main.runtime.reconciliation._iter_codex_app_server_pids",
                return_value=iter([111, 999]),
            ):
                killed = reconciliation.nuke_codex_app_servers(proc_root=proc_root)

        self.assertEqual(killed, 1)
        mock_kill.assert_called_once_with(111, signal.SIGKILL)

    @patch("hitch.main.runtime.codex_pool.os.kill", side_effect=ProcessLookupError)
    def test_already_gone_pid_is_not_counted(self, _mock_kill: MagicMock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            self._write_app_server(proc_root, 111)

            self.assertEqual(
                reconciliation.nuke_codex_app_servers(proc_root=proc_root), 0
            )

    @patch("hitch.main.runtime.codex_pool.os.kill", side_effect=PermissionError)
    def test_unsignalable_pid_is_skipped(self, _mock_kill: MagicMock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            self._write_app_server(proc_root, 333)

            self.assertEqual(
                reconciliation.nuke_codex_app_servers(proc_root=proc_root), 0
            )


class ReapOrphanedAppServersTests(TestCase):
    def _write_app_server(
        self, proc_root: Path, pid: int, *, ppid: int
    ) -> None:
        marker = (
            f"{reconciliation._APP_SERVER_DEPLOYMENT_ENV}="
            f"{reconciliation._app_server_deployment_id()}"
        ).encode()
        pid_dir = proc_root / str(pid)
        pid_dir.mkdir()
        (pid_dir / "cmdline").write_bytes(
            b"\0".join(
                [b"/usr/local/bin/codex", b"app-server", b"--listen", b"stdio://"]
            )
            + b"\0"
        )
        (pid_dir / "environ").write_bytes(marker + b"\0")
        (pid_dir / "stat").write_text(f"{pid} (codex) S {ppid} 0 0\n")

    def _write_owner_proc(self, proc_root: Path, pid: int, *, cwd: Path) -> None:
        pid_dir = proc_root / str(pid)
        pid_dir.mkdir()
        (pid_dir / "cmdline").write_bytes(b"python\0manage.py\0runserver\0")
        (pid_dir / "stat").write_text(f"{pid} (python) S 1 0 0\n")
        (pid_dir / "cwd").symlink_to(cwd)

    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_kills_orphaned_legacy_wrapper_and_native_pair(
        self, mock_kill: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            # Wrapper reparented to init; native child still parented to the
            # wrapper. Both halves are ownerless and must die.
            self._write_app_server(proc_root, 111, ppid=1)
            self._write_app_server(proc_root, 112, ppid=111)

            killed = reconciliation.reap_orphaned_app_servers(proc_root=proc_root)

        self.assertEqual(killed, 2)
        self.assertEqual(
            sorted(call.args[0] for call in mock_kill.call_args_list), [111, 112]
        )

    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_keeps_server_owned_by_live_worker(self, mock_kill: MagicMock) -> None:
        instance = CodexInstance.objects.create(
            pid=4242,
            thread_id="thread-1",
            cwd="/repo",
            prompt="p",
            events_path="/dev/null",
            status=CodexInstance.STATUS_RUNNING,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "hitch.main.runtime.codex_pool.worker_is_alive", return_value=True
            ) as alive,
        ):
            proc_root = Path(tmp)
            # Wrapper parented to the live worker; native child to the wrapper.
            self._write_app_server(proc_root, 111, ppid=4242)
            self._write_app_server(proc_root, 112, ppid=111)

            killed = reconciliation.reap_orphaned_app_servers(proc_root=proc_root)

        self.assertEqual(killed, 0)
        mock_kill.assert_not_called()
        self.assertEqual(alive.call_args[0][0].pk, instance.pk)

    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_keeps_server_owned_by_deployment_process(
        self, mock_kill: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            # A sibling server process of this checkout (cwd == BASE_DIR) owns
            # a pooled app-server; it must survive the sweep.
            self._write_owner_proc(
                proc_root, 900, cwd=Path(settings.BASE_DIR)
            )
            self._write_app_server(proc_root, 111, ppid=900)

            killed = reconciliation.reap_orphaned_app_servers(proc_root=proc_root)

        self.assertEqual(killed, 0)
        mock_kill.assert_not_called()

    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_kills_server_whose_dead_worker_left_a_terminal_row(
        self, mock_kill: MagicMock
    ) -> None:
        CodexInstance.objects.create(
            pid=4242,
            thread_id="thread-1",
            cwd="/repo",
            prompt="p",
            events_path="/dev/null",
            status=CodexInstance.STATUS_FAILED,
        )
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            # The worker died (row terminal, process gone); its app-server was
            # reparented and must be reaped.
            self._write_app_server(proc_root, 111, ppid=4242)

            killed = reconciliation.reap_orphaned_app_servers(proc_root=proc_root)

        self.assertEqual(killed, 1)
        mock_kill.assert_called_once()


class InterruptActiveTests(TestCase):
    def _make(
        self,
        *,
        pid: int = 1,
        thread_id: str = "t",
        status: str = CodexInstance.STATUS_RUNNING,
        systemd_scope_unit: str = "",
    ) -> CodexInstance:
        return CodexInstance.objects.create(
            pid=pid,
            systemd_scope_unit=systemd_scope_unit,
            thread_id=thread_id,
            cwd="/r",
            events_path="/dev/null",
            status=status,
        )

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_first_stop_sends_sigterm_and_records_timestamp(
        self,
        mock_kill: MagicMock,
        mock_killpg: MagicMock,
        mock_identity: MagicMock,
    ) -> None:
        # Polite interrupt: SIGTERM is sent to the worker pid alone (not
        # the group) so the worker's handler can call the SDK's
        # ``turn.interrupt()``. The row's status is left for the worker
        # to update — flipping it here would be overwritten when the
        # worker's stream loop finishes and saves its own terminal state.
        instance = self._make(pid=4321, status=CodexInstance.STATUS_RUNNING)

        result = codex_pool.interrupt_active("t")

        self.assertIsNotNone(result)
        mock_kill.assert_called_once_with(4321, signal.SIGTERM)
        mock_killpg.assert_not_called()
        mock_identity.assert_called_once_with(4321, instance.pk)
        instance.refresh_from_db()
        # Status untouched — worker writes it when the SDK interrupt
        # surfaces as a turn/completed event with status=interrupted.
        self.assertEqual(instance.status, CodexInstance.STATUS_RUNNING)
        self.assertEqual(instance.error, "")
        # Timestamp recorded so the next click can detect "polite
        # already issued" and escalate to SIGKILL.
        self.assertIsNotNone(instance.interrupt_requested_at)

    @patch("hitch.main.runtime.disk_cleanup.run_finished_session_disk_cleanup")
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_force_stop_does_not_fan_out_disk_cleanup(
        self,
        _mock_kill: MagicMock,
        _mock_killpg: MagicMock,
        _mock_identity: MagicMock,
        mock_disk_cleanup: MagicMock,
    ) -> None:
        # Flipping a row to FAILED via _mark_failed must not trigger the
        # recursive ~/.hitch disk walk on every worker death.
        instance = self._make(pid=4321, status=CodexInstance.STATUS_RUNNING)
        CodexInstance.objects.filter(pk=instance.pk).update(
            interrupt_requested_at=timezone.now()
        )

        codex_pool.interrupt_active("t")

        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        mock_disk_cleanup.assert_not_called()

    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value="/usr/bin/systemctl")
    @patch("hitch.main.runtime.codex_pool.subprocess.run")
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_second_stop_escalates_systemd_worker_to_systemctl_kill(
        self,
        mock_kill: MagicMock,
        mock_killpg: MagicMock,
        mock_identity: MagicMock,
        mock_run: MagicMock,
        mock_which: MagicMock,
    ) -> None:
        instance = self._make(
            pid=4321,
            status=CodexInstance.STATUS_RUNNING,
            systemd_scope_unit="hitch-codex-worker-7.service",
        )
        CodexInstance.objects.filter(pk=instance.pk).update(
            interrupt_requested_at=timezone.now()
        )
        mock_run.return_value = subprocess.CompletedProcess(
            args=["systemctl", "kill"], returncode=0
        )

        result = codex_pool.interrupt_active("t")

        self.assertIsNotNone(result)
        mock_kill.assert_not_called()
        mock_killpg.assert_not_called()
        mock_identity.assert_called_once_with(
            4321, instance.pk, require_session_leader=False
        )
        mock_which.assert_called_once_with("systemctl")
        mock_run.assert_called_once_with(
            [
                "/usr/bin/systemctl",
                "--user",
                "kill",
                "--kill-whom=all",
                "--signal=SIGKILL",
                "hitch-codex-worker-7.service",
            ],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=5,
        )
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertEqual(instance.error, "forcibly stopped by user")

    @patch("hitch.main.runtime.codex_pool.shutil.which", return_value="/usr/bin/systemctl")
    @patch("hitch.main.runtime.codex_pool.subprocess.run")
    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_second_stop_treats_vanished_systemd_unit_as_stopped(
        self,
        mock_kill: MagicMock,
        mock_killpg: MagicMock,
        mock_identity: MagicMock,
        mock_run: MagicMock,
        _mock_which: MagicMock,
    ) -> None:
        instance = self._make(
            pid=4321,
            status=CodexInstance.STATUS_RUNNING,
            systemd_scope_unit="hitch-codex-worker-7.service",
        )
        CodexInstance.objects.filter(pk=instance.pk).update(
            interrupt_requested_at=timezone.now()
        )
        mock_run.side_effect = [
            subprocess.CompletedProcess(
                args=["systemctl", "kill"], returncode=1, stderr=b"Unit not loaded\n"
            ),
            subprocess.CompletedProcess(
                args=["systemctl", "show"], returncode=0, stdout=b"not-found\n"
            ),
        ]

        result = codex_pool.interrupt_active("t")

        self.assertIsNotNone(result)
        mock_kill.assert_not_called()
        mock_killpg.assert_not_called()
        mock_identity.assert_called_once_with(
            4321, instance.pk, require_session_leader=False
        )
        self.assertEqual(mock_run.call_count, 2)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertEqual(instance.error, "forcibly stopped by user")

    @patch("hitch.main.runtime.codex_pool.os.kill")
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    def test_no_active_worker_is_a_noop(
        self, mock_killpg: MagicMock, mock_kill: MagicMock
    ) -> None:
        # An already-completed turn must not 500 the stop endpoint; the user
        # may have raced the agent finishing.
        self._make(pid=99, status=CodexInstance.STATUS_COMPLETED)

        self.assertIsNone(codex_pool.interrupt_active("t"))
        mock_kill.assert_not_called()
        mock_killpg.assert_not_called()

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=False)
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_dead_or_recycled_pid_skips_signal_but_marks_row_failed(
        self,
        mock_kill: MagicMock,
        mock_killpg: MagicMock,
        mock_identity: MagicMock,
    ) -> None:
        # Identity check rejects the pid: no safe target for SIGTERM or
        # SIGKILL, but the leftover RUNNING row is still flipped to
        # failed so the UI exits streaming mode.
        instance = self._make(pid=12345, status=CodexInstance.STATUS_RUNNING)

        result = codex_pool.interrupt_active("t")

        self.assertIsNotNone(result)
        mock_kill.assert_not_called()
        mock_killpg.assert_not_called()
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertEqual(instance.error, "interrupted by user")

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_worker_exit_between_identity_and_sigterm_marks_failed(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        # TOCTOU: worker exited between the cmdline check and the signal.
        # ESRCH is tolerated and the leftover row is flipped to failed.
        mock_kill.side_effect = ProcessLookupError
        instance = self._make(pid=4321, status=CodexInstance.STATUS_RUNNING)

        result = codex_pool.interrupt_active("t")

        self.assertIsNotNone(result)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_eperm_from_sigterm_leaves_row_active(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        # Real signal failure: the worker is still running. Don't claim
        # the turn was stopped — leave the row active so the user can
        # retry rather than seeing a phantom "failed" state.
        mock_kill.side_effect = PermissionError
        instance = self._make(pid=4321, status=CodexInstance.STATUS_RUNNING)

        result = codex_pool.interrupt_active("t")

        self.assertIsNone(result)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_RUNNING)
        self.assertEqual(instance.error, "")
        self.assertIsNone(instance.interrupt_requested_at)

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    def test_completed_status_under_race_is_preserved_on_sigkill(
        self, mock_killpg: MagicMock, mock_identity: MagicMock
    ) -> None:
        # Escalation path: worker raced to completion between the row
        # read and the killpg. ``_mark_failed`` uses a conditional
        # UPDATE so the genuine completed status is preserved and the
        # helper returns None rather than rewriting it.
        instance = self._make(pid=4321, status=CodexInstance.STATUS_RUNNING)
        CodexInstance.objects.filter(pk=instance.pk).update(
            interrupt_requested_at=timezone.now()
        )

        def flip_to_completed(*_args: object, **_kwargs: object) -> None:
            CodexInstance.objects.filter(pk=instance.pk).update(
                status=CodexInstance.STATUS_COMPLETED
            )

        mock_killpg.side_effect = flip_to_completed

        result = codex_pool.interrupt_active("t")

        self.assertIsNone(result)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_COMPLETED)

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    def test_eperm_from_sigkill_leaves_row_active(
        self, mock_killpg: MagicMock, mock_identity: MagicMock
    ) -> None:
        # Same as above, but on the escalation path (second click): a
        # SIGKILL that we can't deliver must not flip the row to
        # failed, because the worker is still running.
        mock_killpg.side_effect = PermissionError
        instance = self._make(pid=4321, status=CodexInstance.STATUS_RUNNING)
        CodexInstance.objects.filter(pk=instance.pk).update(
            interrupt_requested_at=timezone.now()
        )

        result = codex_pool.interrupt_active("t")

        self.assertIsNone(result)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_RUNNING)
        self.assertEqual(instance.error, "")

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_completed_status_under_race_is_preserved_on_first_stop(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        # The worker can legitimately finish in the window between the
        # row read and the signal. The first-click path no longer
        # writes a terminal status, but it does record a timestamp;
        # the timestamp write must not resurrect an already-terminal
        # row by re-enabling the Stop button.
        instance = self._make(pid=4321, status=CodexInstance.STATUS_RUNNING)

        def flip_to_completed(*_args: object, **_kwargs: object) -> None:
            CodexInstance.objects.filter(pk=instance.pk).update(
                status=CodexInstance.STATUS_COMPLETED
            )

        mock_kill.side_effect = flip_to_completed

        result = codex_pool.interrupt_active("t")

        # Helper returns the refreshed instance (with whatever state
        # the DB now reflects); the test cares that ``status`` is
        # preserved.
        self.assertIsNotNone(result)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_COMPLETED)
        self.assertEqual(instance.error, "")

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker")
    @patch("hitch.main.runtime.codex_pool.os.kill")
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    def test_unset_pid_is_noop(
        self,
        mock_killpg: MagicMock,
        mock_kill: MagicMock,
        mock_identity: MagicMock,
    ) -> None:
        # The codex_worker subprocess may already be alive and will set
        # status=RUNNING any moment now. Flipping the row to failed
        # here would be silently undone, so the helper refuses.
        instance = self._make(pid=0, status=CodexInstance.STATUS_STARTING)

        result = codex_pool.interrupt_active("t")

        self.assertIsNone(result)
        mock_kill.assert_not_called()
        mock_killpg.assert_not_called()
        mock_identity.assert_not_called()
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_STARTING)
        self.assertEqual(instance.error, "")


class InterruptInstanceTests(TestCase):
    """Targeted-interrupt entry point used by the Stop button.

    ``interrupt_instance`` differs from ``interrupt_active`` by stopping
    the *specific* worker the page is showing, not "whichever worker is
    latest at click time" — protecting against a stale tab aborting an
    overlapping newer turn.
    """

    def _make(
        self,
        *,
        pid: int = 1,
        thread_id: str = "t",
        status: str = CodexInstance.STATUS_RUNNING,
    ) -> CodexInstance:
        return CodexInstance.objects.create(
            pid=pid,
            thread_id=thread_id,
            cwd="/r",
            events_path="/dev/null",
            status=status,
        )

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_internal_force_interrupt_skips_graceful_signal(
        self,
        mock_kill: MagicMock,
        mock_killpg: MagicMock,
        _mock_identity: MagicMock,
    ) -> None:
        instance = self._make(pid=4321, status=CodexInstance.STATUS_RUNNING)

        result = codex_pool.interrupt_instance(
            instance.pk,
            expected_thread_id="t",
            force=True,
            error="superseded by steering",
        )

        self.assertIsNotNone(result)
        mock_kill.assert_not_called()
        mock_killpg.assert_called_once_with(4321, signal.SIGKILL)
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertEqual(instance.error, "superseded by steering")

    def test_unknown_instance_returns_none(self) -> None:
        # A stale form value for a row that's been deleted (or never
        # existed) must not 500 the stop endpoint.
        self.assertIsNone(
            codex_pool.interrupt_instance(99999, expected_thread_id="t")
        )

    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_thread_id_mismatch_refuses(
        self, mock_kill: MagicMock, mock_killpg: MagicMock
    ) -> None:
        # A tampered/stale form post that targets a worker belonging to
        # a different thread must not stop it.
        instance = self._make(thread_id="other", status=CodexInstance.STATUS_RUNNING)

        result = codex_pool.interrupt_instance(instance.pk, expected_thread_id="t")

        self.assertIsNone(result)
        mock_kill.assert_not_called()
        mock_killpg.assert_not_called()
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_RUNNING)

    @patch("hitch.main.runtime.codex_pool.os.killpg")
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_already_terminal_returns_none(
        self, mock_kill: MagicMock, mock_killpg: MagicMock
    ) -> None:
        # The page may be stale; clicking Stop on a worker that already
        # finished must be a clean no-op, not an overwrite.
        instance = self._make(
            pid=4321, thread_id="t", status=CodexInstance.STATUS_COMPLETED
        )

        result = codex_pool.interrupt_instance(instance.pk, expected_thread_id="t")

        self.assertIsNone(result)
        mock_kill.assert_not_called()
        mock_killpg.assert_not_called()
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_COMPLETED)


class SteerInstanceTests(TestCase):
    """Targeted-steer entry point used by active composer submissions."""

    @override
    def setUp(self) -> None:
        # Steers now wait for the worker's delivery ack; with no worker in
        # these tests the wait would only end at the timeout, so zero it and
        # let individual tests write explicit acks where the outcome matters.
        patcher = patch.object(codex_pool, "_STEER_ACK_TIMEOUT_SECONDS", 0.0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _make(
        self,
        *,
        pid: int = 1,
        thread_id: str = "t",
        status: str = CodexInstance.STATUS_RUNNING,
        events_path: str,
    ) -> CodexInstance:
        return CodexInstance.objects.create(
            pid=pid,
            thread_id=thread_id,
            cwd="/r",
            events_path=events_path,
            status=status,
        )

    def _ack_after_append(self, *, delivered: bool) -> Any:
        """Patch the control append so the worker's ack lands immediately."""
        original_append = codex_pool._append_control_request

        def append_and_ack(instance: CodexInstance, payload: dict[str, Any]) -> None:
            original_append(instance, payload)
            original_append(
                instance,
                {"op": "steer_ack", "id": payload["id"], "delivered": delivered},
            )

        return patch(
            "hitch.main.runtime.codex_pool._append_control_request",
            side_effect=append_and_ack,
        )


    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_queues_image_only_steer(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            target = self._make(
                pid=4321,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(Path(raw) / "target.jsonl"),
            )

            result = codex_pool.steer_instance(
                target.pk,
                expected_thread_id="t",
                prompt="",
                input_image_paths=["/tmp/screen.png"],
            )

            self.assertIsInstance(result, codex_pool.PendingSteer)
            mock_kill.assert_called_once_with(4321, signal.SIGUSR1)
            line = codex_pool.control_path_for(target).read_text(encoding="utf-8")
            payload = json.loads(line)
            self.assertTrue(payload.pop("id"))
            self.assertEqual(
                payload,
                {
                    "op": "steer",
                    "input": "",
                    "inputImagePaths": ["/tmp/screen.png"],
                },
            )

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_steer_returns_instance_on_delivered_ack(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            target = self._make(
                pid=4321,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(Path(raw) / "target.jsonl"),
            )

            with self._ack_after_append(delivered=True):
                result = codex_pool.steer_instance(
                    target.pk,
                    expected_thread_id="t",
                    prompt="also update the tests",
                )

            self.assertIsNotNone(result)

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_steer_falls_back_when_worker_reports_failed_delivery(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        # The worker acks delivered=false when the SDK refuses to steer a
        # finished turn; the caller must report failure so the view preserves
        # the message as a follow-up turn instead of silently dropping it.
        with tempfile.TemporaryDirectory() as raw:
            target = self._make(
                pid=4321,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(Path(raw) / "target.jsonl"),
            )

            with self._ack_after_append(delivered=False):
                result = codex_pool.steer_instance(
                    target.pk,
                    expected_thread_id="t",
                    prompt="also update the tests",
                )

            self.assertIsNone(result)

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_starting_instance_queues_without_signal(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make(
                pid=4321,
                status=CodexInstance.STATUS_STARTING,
                events_path=str(Path(raw) / "events.jsonl"),
            )

            result = codex_pool.steer_instance(
                instance.pk,
                expected_thread_id="t",
                prompt="also inspect migrations",
            )

            self.assertIsInstance(result, codex_pool.PendingSteer)
            mock_identity.assert_called_once_with(4321, instance.pk)
            mock_kill.assert_not_called()
            self.assertTrue(codex_pool.control_path_for(instance).exists())

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_terminal_after_image_tracking_rolls_back_steer_ledger(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        original_add = codex_pool._add_input_attachment_paths

        def add_and_finish(instance: CodexInstance, paths: list[str]) -> None:
            original_add(instance, paths)
            CodexInstance.objects.filter(pk=instance.pk).update(
                status=CodexInstance.STATUS_FAILED
            )

        with tempfile.TemporaryDirectory() as raw:
            image_path = Path(raw) / "screen.png"
            image_path.write_bytes(b"image")
            instance = self._make(
                pid=4321,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(Path(raw) / "events.jsonl"),
            )

            with patch(
                "hitch.main.runtime.codex_pool._add_input_attachment_paths",
                side_effect=add_and_finish,
            ):
                result = codex_pool.steer_instance(
                    instance.pk,
                    expected_thread_id="t",
                    prompt="use this",
                    input_image_paths=[str(image_path)],
                )

            self.assertIsNone(result)
            mock_kill.assert_not_called()
            instance.refresh_from_db()
            self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
            self.assertEqual(instance.input_attachment_paths, [])
            self.assertTrue(image_path.exists())

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_image_steer_rejects_aggregate_attachment_over_cap(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make(
                pid=4321,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(Path(raw) / "events.jsonl"),
            )
            existing_paths = [
                f"/tmp/screen-{index}.png"
                for index in range(codex_pool._MAX_INPUT_ATTACHMENT_PATHS_PER_INSTANCE)
            ]
            CodexInstance.objects.filter(pk=instance.pk).update(
                input_attachment_paths=existing_paths
            )

            with self.assertRaises(codex_pool.InputAttachmentLimitExceededError):
                codex_pool.steer_instance(
                    instance.pk,
                    expected_thread_id="t",
                    prompt="use one more",
                    input_image_paths=["/tmp/too-many.png"],
                )

            mock_identity.assert_called_once_with(4321, instance.pk)
            mock_kill.assert_not_called()
            self.assertFalse(codex_pool.control_path_for(instance).exists())
            instance.refresh_from_db()
            self.assertEqual(instance.input_attachment_paths, existing_paths)

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_image_steer_rejects_thread_attachment_over_cap(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            active = self._make(
                pid=4321,
                thread_id="t",
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(Path(raw) / "active.jsonl"),
            )
            existing = self._make(
                pid=0,
                thread_id="t",
                status=CodexInstance.STATUS_COMPLETED,
                events_path=str(Path(raw) / "done.jsonl"),
            )
            existing_paths = [
                f"/tmp/thread-{index}.png"
                for index in range(codex_pool._MAX_INPUT_ATTACHMENT_PATHS_PER_THREAD)
            ]
            CodexInstance.objects.filter(pk=existing.pk).update(
                input_attachment_paths=existing_paths
            )

            with self.assertRaises(codex_pool.InputAttachmentLimitExceededError):
                codex_pool.steer_instance(
                    active.pk,
                    expected_thread_id="t",
                    prompt="use one more",
                    input_image_paths=["/tmp/too-many.png"],
                )

            mock_identity.assert_called_once_with(4321, active.pk)
            mock_kill.assert_not_called()
            active.refresh_from_db()
            self.assertEqual(active.input_attachment_paths, [])

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_starting_image_steer_rolls_back_if_terminal_after_append(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        original_append = codex_pool._append_control_request

        def append_and_finish(
            instance: CodexInstance,
            payload: dict[str, Any],
        ) -> None:
            original_append(instance, payload)
            CodexInstance.objects.filter(pk=instance.pk).update(
                status=CodexInstance.STATUS_FAILED
            )

        with tempfile.TemporaryDirectory() as raw:
            image_path = Path(raw) / "screen.png"
            image_path.write_bytes(b"image")
            instance = self._make(
                pid=4321,
                status=CodexInstance.STATUS_STARTING,
                events_path=str(Path(raw) / "events.jsonl"),
            )
            with patch(
                "hitch.main.runtime.codex_pool._append_control_request",
                side_effect=append_and_finish,
            ):
                result = codex_pool.steer_instance(
                    instance.pk,
                    expected_thread_id="t",
                    prompt="use this",
                    input_image_paths=[str(image_path)],
                )

            self.assertIsNone(result)
            mock_identity.assert_called_once_with(4321, instance.pk)
            mock_kill.assert_not_called()
            instance.refresh_from_db()
            self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
            self.assertEqual(instance.input_attachment_paths, [])
            self.assertTrue(image_path.exists())

    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_thread_id_mismatch_refuses(self, mock_kill: MagicMock) -> None:
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make(
                thread_id="other",
                events_path=str(Path(raw) / "events.jsonl"),
            )

            result = codex_pool.steer_instance(
                instance.pk,
                expected_thread_id="t",
                prompt="also do this",
            )

            self.assertIsNone(result)
            mock_kill.assert_not_called()
            self.assertFalse(codex_pool.control_path_for(instance).exists())

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=False)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_dead_pid_marks_failed_but_reports_not_steered(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make(
                pid=4321,
                events_path=str(Path(raw) / "events.jsonl"),
            )

            result = codex_pool.steer_instance(
                instance.pk,
                expected_thread_id="t",
                prompt="also do this",
            )

            self.assertIsNone(result)
            mock_identity.assert_called_once_with(4321, instance.pk)
            mock_kill.assert_not_called()
            instance.refresh_from_db()
            self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
            self.assertEqual(instance.error, "worker process unavailable for steer")

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_process_lookup_error_marks_failed_but_reports_not_steered(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        mock_kill.side_effect = ProcessLookupError
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make(
                pid=4321,
                events_path=str(Path(raw) / "events.jsonl"),
            )

            result = codex_pool.steer_instance(
                instance.pk,
                expected_thread_id="t",
                prompt="also do this",
            )

            self.assertIsNone(result)
            mock_identity.assert_called_once_with(4321, instance.pk)
            mock_kill.assert_called_once_with(4321, signal.SIGUSR1)
            instance.refresh_from_db()
            self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
            self.assertEqual(instance.error, "worker process exited before steer")

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_image_steer_retains_ledger_when_signal_fails(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        mock_kill.side_effect = OSError("interrupted")
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make(
                pid=4321,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(Path(raw) / "events.jsonl"),
            )

            result = codex_pool.steer_instance(
                instance.pk,
                expected_thread_id="t",
                prompt="also do this",
                input_image_paths=["/tmp/screen.png"],
            )

            self.assertIsInstance(result, codex_pool.PendingSteer)
            mock_identity.assert_called_once_with(4321, instance.pk)
            mock_kill.assert_called_once_with(4321, signal.SIGUSR1)
            self.assertTrue(codex_pool.control_path_for(instance).exists())
            instance.refresh_from_db()
            self.assertEqual(instance.input_attachment_paths, ["/tmp/screen.png"])

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_image_steer_rolls_back_ledger_when_terminal_after_signal(
        self, mock_kill: MagicMock, mock_identity: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make(
                pid=4321,
                status=CodexInstance.STATUS_RUNNING,
                events_path=str(Path(raw) / "events.jsonl"),
            )

            def finish_after_signal(_pid: int, _signal: int) -> None:
                CodexInstance.objects.filter(pk=instance.pk).update(
                    status=CodexInstance.STATUS_COMPLETED
                )

            mock_kill.side_effect = finish_after_signal

            result = codex_pool.steer_instance(
                instance.pk,
                expected_thread_id="t",
                prompt="also do this",
                input_image_paths=["/tmp/screen.png"],
            )

            self.assertIsNone(result)
            mock_identity.assert_called_once_with(4321, instance.pk)
            mock_kill.assert_called_once_with(4321, signal.SIGUSR1)
            instance.refresh_from_db()
            self.assertEqual(instance.input_attachment_paths, [])

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker", return_value=True)
    @patch("hitch.main.runtime.codex_pool.os.kill")
    @patch("hitch.main.runtime.codex_pool._append_control_request")
    def test_control_file_write_error_rolls_back_image_ledger(
        self,
        mock_append: MagicMock,
        mock_kill: MagicMock,
        mock_identity: MagicMock,
    ) -> None:
        mock_append.side_effect = OSError("disk full")
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make(
                pid=4321,
                events_path=str(Path(raw) / "events.jsonl"),
            )

            result = codex_pool.steer_instance(
                instance.pk,
                expected_thread_id="t",
                prompt="also do this",
                input_image_paths=["/tmp/screen.png"],
            )

            self.assertIsNone(result)
            mock_identity.assert_called_once_with(4321, instance.pk)
            mock_kill.assert_not_called()
            instance.refresh_from_db()
            self.assertEqual(instance.input_attachment_paths, [])

    @patch("hitch.main.runtime.codex_pool._pid_is_our_worker")
    @patch("hitch.main.runtime.codex_pool.os.kill")
    def test_unset_pid_refuses(self, mock_kill: MagicMock, mock_identity: MagicMock) -> None:
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make(
                pid=0,
                status=CodexInstance.STATUS_STARTING,
                events_path=str(Path(raw) / "events.jsonl"),
            )

            result = codex_pool.steer_instance(
                instance.pk,
                expected_thread_id="t",
                prompt="also do this",
            )

            self.assertIsNone(result)
            mock_identity.assert_not_called()
            mock_kill.assert_not_called()
            self.assertFalse(codex_pool.control_path_for(instance).exists())


class PidIsOurWorkerTests(TestCase):
    """The cmdline-based identity guard that protects against PID reuse."""

    @patch("hitch.main.runtime.codex_pool.Path")
    @patch("hitch.main.runtime.codex_pool.os.getsid")
    def test_matches_when_cmdline_carries_instance_id(
        self, mock_getsid: MagicMock, mock_path: MagicMock
    ) -> None:
        mock_getsid.return_value = 4321
        marker = codex_pool._our_manage_py().encode()
        cmdline = (
            b"/usr/bin/python\x00" + marker + b"\x00codex_worker\x00"
            b"--instance-id\x0042\x00"
        )
        mock_path.return_value.__truediv__.return_value.__truediv__.return_value.read_bytes.return_value = cmdline

        self.assertTrue(codex_pool._pid_is_our_worker(4321, 42))

    @patch("hitch.main.runtime.codex_pool.Path")
    @patch("hitch.main.runtime.codex_pool.os.getsid")
    def test_rejects_when_cmdline_lacks_our_manage_py(
        self, mock_getsid: MagicMock, mock_path: MagicMock
    ) -> None:
        # Another Hitch checkout under the same user: same codex_worker marker
        # and even the same instance id, but a different manage.py path. Killing
        # it would terminate the other deployment's process group.
        mock_getsid.return_value = 4321
        mock_path.return_value.__truediv__.return_value.__truediv__.return_value.read_bytes.return_value = (
            b"/usr/bin/python\x00/other/hitch/manage.py\x00codex_worker\x00"
            b"--instance-id\x0042\x00"
        )

        self.assertFalse(codex_pool._pid_is_our_worker(4321, 42))

    @patch("hitch.main.runtime.codex_pool.Path")
    @patch("hitch.main.runtime.codex_pool.os.getsid")
    def test_rejects_when_cmdline_lacks_codex_worker(
        self, mock_getsid: MagicMock, mock_path: MagicMock
    ) -> None:
        # An unrelated session leader has inherited the recycled pid:
        # session-leader check passes, cmdline check rules it out.
        mock_getsid.return_value = 4321
        mock_path.return_value.__truediv__.return_value.__truediv__.return_value.read_bytes.return_value = (
            b"/usr/bin/bash\x00-l\x00"
        )

        self.assertFalse(codex_pool._pid_is_our_worker(4321, 42))

    @patch("hitch.main.runtime.codex_pool.Path")
    @patch("hitch.main.runtime.codex_pool.os.getsid")
    def test_rejects_when_instance_id_flag_missing(
        self, mock_getsid: MagicMock, mock_path: MagicMock
    ) -> None:
        # Defensive: ``codex_worker`` is always invoked with
        # ``--instance-id`` today, but a malformed cmdline (truncated,
        # different worker variant) must not pass identity.
        mock_getsid.return_value = 4321
        marker = codex_pool._our_manage_py().encode()
        mock_path.return_value.__truediv__.return_value.__truediv__.return_value.read_bytes.return_value = (
            b"python\x00" + marker + b"\x00codex_worker\x00"
        )

        self.assertFalse(codex_pool._pid_is_our_worker(4321, 42))

    @patch("hitch.main.runtime.codex_pool.os.getsid")
    def test_rejects_when_not_session_leader(
        self, mock_getsid: MagicMock
    ) -> None:
        mock_getsid.return_value = 999  # different from pid

        self.assertFalse(codex_pool._pid_is_our_worker(4321, 42))

    @patch("hitch.main.runtime.codex_pool.Path")
    @patch("hitch.main.runtime.codex_pool.os.getsid")
    def test_cmdline_read_failures(
        self, mock_getsid: MagicMock, mock_path: MagicMock
    ) -> None:
        cases = (
            ("host_without_proc", False, FileNotFoundError, True, True),
            ("scoped_host_without_proc", False, FileNotFoundError, False, False),
            ("pid_vanished", True, FileNotFoundError, True, False),
            ("permission_denied", True, PermissionError, True, False),
        )
        proc_pid = mock_path.return_value.__truediv__.return_value
        cmdline = proc_pid.__truediv__.return_value

        for name, proc_exists, error, require_leader, expected in cases:
            with self.subTest(name=name):
                mock_getsid.reset_mock()
                mock_getsid.return_value = 4321
                mock_path.return_value.exists.return_value = proc_exists
                cmdline.read_bytes.side_effect = error

                self.assertEqual(
                    codex_pool._pid_is_our_worker(
                        4321, 42, require_session_leader=require_leader
                    ),
                    expected,
                )
                self.assertEqual(mock_getsid.called, require_leader)


class EventsDirTests(TestCase):
    def test_falls_back_to_home_dir(self) -> None:
        with override_settings(CODEX_EVENTS_DIR=None):
            self.assertEqual(
                codex_pool.events_dir(),
                Path.home() / ".hitch" / "codex_events",
            )

    def test_worker_logs_dir_falls_back_under_hitch_home(self) -> None:
        with (
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_WORKER_LOG_DIR=None, HITCH_HOME_DIR=Path(raw)),
        ):
            self.assertEqual(codex_pool.worker_logs_dir(), Path(raw) / "worker_logs")
            self.assertEqual(
                codex_pool.worker_log_path(7), Path(raw) / "worker_logs" / "7.log"
            )


class _FakePayload(BaseModel):
    method_kind: str = "sample"
    detail: str


class SerializeEventTests(TestCase):
    def test_serializes_payload_shapes(self) -> None:
        @dataclasses.dataclass
        class Params:
            params: dict[str, str]

        # pydantic, dataclass, plain dict all flatten to a JSON payload field.
        cases = [
            (_FakePayload(detail="hello"), {"method_kind": "sample", "detail": "hello"}),
            (Params(params={"k": "v"}), {"params": {"k": "v"}}),
            ({"k": 1}, {"k": 1}),
        ]
        for payload, expected in cases:
            with self.subTest(payload=type(payload).__name__):
                parsed = json.loads(
                    _serialize_event("m", payload, recorded_at=11, event_seq=7)
                )
                self.assertEqual(parsed["recordedAt"], 11)
                self.assertEqual(parsed["eventSeq"], 7)
                self.assertEqual(parsed["method"], "m")
                self.assertEqual(parsed["payload"], expected)

    def test_omits_order_metadata_when_absent(self) -> None:
        parsed = json.loads(_serialize_event("m", {"k": 1}))

        self.assertNotIn("recordedAt", parsed)
        self.assertNotIn("eventSeq", parsed)

    def test_redacts_local_image_paths(self) -> None:
        parsed = json.loads(
            _serialize_event(
                "turn/item",
                {
                    "local_images": ["/tmp/private/from-array.png"],
                    "content": [
                        {"type": "text", "text": "see attached"},
                        {"type": "localImage", "path": "/tmp/private/screen.png"},
                    ]
                },
            )
        )

        self.assertEqual(parsed["payload"]["content"][1]["path"], "[redacted]")
        self.assertEqual(parsed["payload"]["local_images"], ["[redacted]"])
        self.assertNotIn("/tmp/private", json.dumps(parsed))


class _FakeNotificationSource:
    def __init__(self, events: list[Any]) -> None:
        self.events = events

    def next_notification(self) -> Any:
        if not self.events:
            raise RuntimeError("transport closed")
        return self.events.pop(0)


class GoalNotificationForwarderTests(TestCase):
    def test_sdk_start_preserves_early_events_and_correlates_goal_execution(self) -> None:
        events = [
            _turn_started_event(thread_id="thread-1", turn_id="execution-1"),
            _submitted_message_event(thread_id="thread-1", turn_id="execution-1", client_message_id="client-1"),
            _turn_completed_event(thread_id="thread-1", turn_id="execution-1"),
        ]
        for approval_mode, collaboration_mode, plan_mode in (
            (None, None, False), ("approve_all", None, False),
            (None, "default", False), (None, None, True),
        ):
            with self.subTest(approval=approval_mode, collaboration=collaboration_mode, plan=plan_mode):
                client = CodexClient()
                codex = cast(Codex, SimpleNamespace(_client=client))
                sequencer = _install_notification_sequencer(codex)
                submission = sequencer.begin_submission("thread-1", "client-1")

                def start(
                    _method: str, params: Any, client: CodexClient = client, **_kwargs: Any,
                ) -> TurnStartResponse:
                    self.assertEqual(params["clientUserMessageId"], "client-1")
                    for event in events:
                        client._router.route_notification(event)
                    return TurnStartResponse(turn=Turn(id="submission-1", items=[], status=TurnStatus.in_progress))

                with patch.object(client, "request", side_effect=start):
                    turn = codex_worker_module._start_turn(
                        codex, Thread(client, "thread-1"), prompt="hello", input_image_paths=None,
                        model="gpt-5.4", effort=None, sandbox_policy=None, approval_mode=approval_mode,
                        collaboration_mode=collaboration_mode, plan_mode=plan_mode,
                        client_user_message_id="client-1", submission=submission, notification_sequencer=sequencer,
                    )
                _bind_submitted_turn_handle(turn, submission, sequencer)
                sequencer.finish_submission(submission)
                self.assertEqual(turn.id, "execution-1")
                self.assertEqual(list(turn.stream()), events)
                self.assertEqual(client._router._turn_states, {})

    def test_pr_watch_start_sends_tool_output_with_correlated_empty_input(self) -> None:
        client = CodexClient()
        codex = cast(Codex, SimpleNamespace(_client=client))
        response = TurnStartResponse(turn=Turn(id="turn", items=[], status=TurnStatus.in_progress))
        client_id = "hitch-async-pr-instance-42"
        with patch.object(client, "request", return_value=response) as request:
            codex_worker_module._start_turn(
                codex, Thread(client, "thread-1"), prompt="PR updated", input_image_paths=None,
                model="gpt-5.4", effort=None, sandbox_policy=None, approval_mode="prompt_user",
                collaboration_mode=None, plan_mode=False, client_user_message_id=client_id,
            )
        method, params = request.call_args.args
        self.assertEqual(method, "turn/start")
        self.assertEqual(params["clientUserMessageId"], client_id)
        self.assertEqual(params["input"], [{"type": "text", "text": ""}])
        self.assertEqual(params["additionalContext"], {
            client_id: {"kind": "untrusted", "name": "hitch_pr", "value": "PR updated"},
        })
        self.assertEqual(params["approvalsReviewer"], "user")

    def test_forwards_only_goal_notifications_for_current_thread(self) -> None:
        written: list[tuple[str, object]] = []
        discarded: list[Notification] = []
        matching_update = Notification(
            method=codex_events.GOAL_UPDATED_METHOD,
            payload=cast(
                Any,
                ThreadGoalUpdatedNotification(
                    thread_id="thread-1",
                    turn_id=None,
                    goal=ThreadGoal(
                        thread_id="thread-1",
                        objective="Implement goal status",
                        status=ThreadGoalStatus.active,
                        token_budget=None,
                        tokens_used=10,
                        time_used_seconds=2,
                        created_at=1,
                        updated_at=2,
                    ),
                ),
            ),
        )
        account_updated = Notification(
            method="account/updated",
            payload=cast(Any, _FakePayload(detail="x")),
        )
        other_thread_clear = Notification(
            method=codex_events.GOAL_CLEARED_METHOD,
            payload=cast(
                Any,
                ThreadGoalClearedNotification(thread_id="other-thread"),
            ),
        )
        matching_clear = Notification(
            method=codex_events.GOAL_CLEARED_METHOD,
            payload=cast(Any, ThreadGoalClearedNotification(thread_id="thread-1")),
        )

        _forward_goal_notifications(
            source=_FakeNotificationSource(
                [
                    matching_update,
                    account_updated,
                    other_thread_clear,
                    matching_clear,
                ]
            ),
            thread_id="thread-1",
            write_notification=lambda event: written.append((event.method, event.payload)),
            discard_notification=discarded.append,
        )

        self.assertEqual(
            [method for method, _payload in written],
            [codex_events.GOAL_UPDATED_METHOD, codex_events.GOAL_CLEARED_METHOD],
        )
        self.assertEqual(discarded, [account_updated, other_thread_clear])

    def test_forwarder_discards_order_for_skipped_notifications(self) -> None:
        class Router:
            def __init__(self) -> None:
                self.routed: list[Notification] = []

            def route_notification(self, notification: Notification) -> None:
                self.routed.append(notification)

        router = Router()
        codex = SimpleNamespace(_client=SimpleNamespace(_router=router))
        skipped = Notification(
            method="account/updated",
            payload=cast(Any, _FakePayload(detail="x")),
        )
        written: list[Notification] = []
        discarded_orders: list[tuple[int, int]] = []

        with patch(
            "hitch.main.management.commands.codex_worker.time.time_ns",
            side_effect=[2_000_000, 3_000_000],
        ):
            order_for = _install_notification_sequencer(cast(Any, codex))
            router.route_notification(skipped)

            _forward_goal_notifications(
                source=_FakeNotificationSource([skipped]),
                thread_id="thread-1",
                write_notification=written.append,
                discard_notification=lambda event: discarded_orders.append(order_for(event)),
            )

            self.assertEqual(written, [])
            self.assertEqual(discarded_orders, [(2_000, 1)])
            self.assertEqual(order_for(skipped), (3_000, 2))

    def test_submission_wait_is_woken_by_transport_failure(self) -> None:
        router = MessageRouter()
        codex = SimpleNamespace(_client=SimpleNamespace(_router=router))
        sequencer = _install_notification_sequencer(cast(Any, codex))
        submission = sequencer.begin_submission("thread-1", "client-1")
        router.register_turn("submission-1")
        client = SimpleNamespace(_router=router, _subscribe_turn_notifications=router.subscribe_turn)
        turn = TurnHandle(cast(Any, client), "thread-1", "submission-1")
        transport_error = RuntimeError("transport closed while queued")

        router.fail_all(transport_error)

        with self.assertRaisesRegex(RuntimeError, "transport closed while queued"):
            _bind_submitted_turn_handle(turn, submission, sequencer)

    def test_returned_submission_terminal_notification_wakes_waiter(self) -> None:
        notifications = (
            (
                _turn_error_event(
                    thread_id="thread-1",
                    turn_id="submission-1",
                    message="input rejected",
                    will_retry=False,
                ),
                "rejected.*input rejected",
            ),
            (
                _turn_completed_event(
                    thread_id="thread-1", turn_id="submission-1"
                ),
                "completed before",
            ),
        )

        for notification, expected in notifications:
            for arrives_early in (False, True):
                with self.subTest(
                    method=notification.method,
                    arrives_early=arrives_early,
                ):
                    router = MessageRouter()
                    codex = SimpleNamespace(_client=SimpleNamespace(_router=router))
                    sequencer = _install_notification_sequencer(cast(Any, codex))
                    submission = sequencer.begin_submission(
                        "thread-1", "client-1"
                    )
                    sequencer.send_submission(lambda: None)
                    if arrives_early:
                        router.route_notification(notification)
                    sequencer.register_returned_turn(submission, "submission-1")
                    if not arrives_early:
                        router.route_notification(notification)

                    with self.assertRaisesRegex(RuntimeError, expected):
                        submission.wait()

    def test_retrying_returned_submission_error_keeps_waiting(self) -> None:
        router = MessageRouter()
        codex = SimpleNamespace(_client=SimpleNamespace(_router=router))
        sequencer = _install_notification_sequencer(cast(Any, codex))
        submission = sequencer.begin_submission("thread-1", "client-1")
        sequencer.send_submission(lambda: None)
        sequencer.register_returned_turn(submission, "submission-1")

        router.route_notification(
            _turn_error_event(
                thread_id="thread-1",
                turn_id="submission-1",
                message="retrying",
                will_retry=True,
            )
        )
        self.assertFalse(submission._wakeup.is_set())
        router.route_notification(
            _submitted_message_event(
                thread_id="thread-1",
                turn_id="execution-1",
                client_message_id="client-1",
            )
        )

        self.assertEqual(submission.wait(), "execution-1")

    def test_cancelled_submission_tracks_goal_rollover_until_acceptance(self) -> None:
        router = MessageRouter()
        codex = SimpleNamespace(_client=SimpleNamespace(_router=router))
        sequencer = _install_notification_sequencer(cast(Any, codex))
        stale_started = _turn_started_event(
            thread_id="thread-1", turn_id="persisted-goal-turn"
        )
        router.route_notification(stale_started)
        submission = sequencer.begin_submission("thread-1", "client-1")
        sequencer.send_submission(lambda: None)
        router.register_turn("submission-1")
        stale_interrupted = threading.Event()
        accepting_interrupted = threading.Event()

        def observe_interrupt(_thread_id: str, turn_id: str) -> None:
            if turn_id == "persisted-goal-turn":
                stale_interrupted.set()
            if turn_id == "accepting-turn":
                accepting_interrupted.set()

        interrupt = MagicMock()
        interrupt.side_effect = observe_interrupt
        client = SimpleNamespace(
            _router=router,
            _subscribe_turn_notifications=router.subscribe_turn,
            turn_interrupt=interrupt,
        )
        turn = TurnHandle(cast(Any, client), "thread-1", "submission-1")
        failures: list[BaseException] = []

        def bind() -> None:
            try:
                _bind_submitted_turn_handle(turn, submission, sequencer)
            except BaseException as exc:  # pragma: no cover - asserted below
                failures.append(exc)

        with patch.object(codex_worker_module, "_cancel_requested", True):
            forwarder = codex_worker_module._start_interrupt_forwarder(
                turn,
                target_turn_ids=lambda: sequencer.interrupt_turn_ids(submission),
            )
            try:
                waiter = threading.Thread(target=bind)
                waiter.start()
                self.assertTrue(stale_interrupted.wait(timeout=1))

                stale_completed = _turn_completed_event(
                    thread_id="thread-1", turn_id="persisted-goal-turn"
                )
                accepting_started = _turn_started_event(
                    thread_id="thread-1", turn_id="accepting-turn"
                )
                submitted = _submitted_message_event(
                    thread_id="thread-1",
                    turn_id="accepting-turn",
                    client_message_id="client-1",
                )
                router.route_notification(stale_completed)
                router.route_notification(accepting_started)
                self.assertTrue(accepting_interrupted.wait(timeout=1))
                router.route_notification(submitted)
                waiter.join(timeout=1)
            finally:
                codex_worker_module._stop_interrupt_forwarder(forwarder)

        sequencer.finish_submission(submission)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(turn.id, "accepting-turn")
        self.assertEqual(
            interrupt.call_args_list,
            [
                call("thread-1", "persisted-goal-turn"),
                call("thread-1", "accepting-turn"),
            ],
        )

        completed = _turn_completed_event(
            thread_id="thread-1",
            turn_id="accepting-turn",
            status=TurnStatus.interrupted,
        )
        router.route_notification(completed)
        self.assertEqual(
            list(turn.stream()),
            [accepting_started, submitted, completed],
        )

    def test_interrupt_targets_prefer_bound_completed_turn(self) -> None:
        router = MessageRouter()
        codex = SimpleNamespace(_client=SimpleNamespace(_router=router))
        sequencer = _install_notification_sequencer(cast(Any, codex))
        submission = sequencer.begin_submission("thread-1", "client-1")
        sequencer.send_submission(lambda: None)
        router.register_turn("submission-1")
        started = _turn_started_event(
            thread_id="thread-1", turn_id="execution-1"
        )
        submitted = _submitted_message_event(
            thread_id="thread-1",
            turn_id="execution-1",
            client_message_id="client-1",
        )
        completed = _turn_completed_event(
            thread_id="thread-1", turn_id="execution-1"
        )
        router.route_notification(started)
        router.route_notification(submitted)
        router.route_notification(completed)
        client = SimpleNamespace(
            _router=router,
            _subscribe_turn_notifications=router.subscribe_turn,
        )
        turn = TurnHandle(cast(Any, client), "thread-1", "submission-1")

        self.assertEqual(
            sequencer.interrupt_turn_ids(submission),
            ("execution-1",),
        )
        _bind_submitted_turn_handle(turn, submission, sequencer)
        sequencer.finish_submission(submission)

        self.assertEqual(turn.id, "execution-1")
        self.assertEqual(list(turn.stream()), [started, submitted, completed])


class _BrokenStderr:
    def write(self, _value: str) -> int:
        raise OSError("stderr unavailable")

    def flush(self) -> None:
        raise OSError("stderr unavailable")


class CodexWorkerCommandTests(TestCase):
    def _make_instance(
        self,
        events_dir: Path,
        *,
        prompt: str = "hi",
        developer_instructions: str = "",
        enable_memories: bool = False,
        web_search_mode: str = "",
    ) -> CodexInstance:
        return CodexInstance.objects.create(
            pid=12345,
            thread_id="thread-1",
            cwd="/repo",
            prompt=prompt,
            developer_instructions=developer_instructions,
            enable_memories=enable_memories,
            web_search_mode=web_search_mode,
            events_path=str(events_dir / "events.jsonl"),
            status=CodexInstance.STATUS_STARTING,
        )

    def _attach_input_image(self, instance: CodexInstance, name: str = "1.png") -> Path:
        image_path = codex_pool.input_attachments_dir() / f"req-{instance.pk}" / name
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(b"image")
        instance.input_image_paths = [str(image_path)]
        instance.input_attachment_paths = [str(image_path)]
        instance.save(update_fields=["input_image_paths", "input_attachment_paths"])
        return image_path

    def _make_pending_requests(
        self, instance: CodexInstance
    ) -> tuple[ApprovalRequest, UserInputRequest]:
        approval = ApprovalRequest.objects.create(
            instance=instance,
            method="item/commandExecution/requestApproval",
            params={},
        )
        input_request = UserInputRequest.objects.create(
            instance=instance,
            method="request_user_input",
            params={},
        )
        return approval, input_request

    def _assert_requests_cancelled(
        self, approval: ApprovalRequest, input_request: UserInputRequest
    ) -> None:
        approval.refresh_from_db()
        input_request.refresh_from_db()
        self.assertEqual(approval.decision, ApprovalRequest.DECISION_CANCEL)
        self.assertIsNotNone(approval.decided_at)
        self.assertEqual(input_request.response, {"answers": {}})
        self.assertIsNotNone(input_request.responded_at)

    @override_settings(CODEX_WORKER_OOM_SCORE_ADJ=1000)
    def test_apply_worker_oom_score_adjust_writes_configured_score(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "oom_score_adj"

            codex_worker_module._apply_worker_oom_score_adjust(path)

            self.assertEqual(path.read_text(encoding="utf-8"), "1000\n")

    @override_settings(CODEX_WORKER_OOM_SCORE_ADJ="not-an-int")
    @patch("hitch.main.management.commands.codex_worker.logger.warning")
    def test_apply_worker_oom_score_adjust_ignores_invalid_score(
        self, mock_warning: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "oom_score_adj"

            codex_worker_module._apply_worker_oom_score_adjust(path)

            self.assertFalse(path.exists())
        mock_warning.assert_called_once_with(
            "invalid CODEX_WORKER_OOM_SCORE_ADJ: %r",
            "not-an-int",
        )

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_worker_exits_when_row_already_terminal(
        self, mock_codex: MagicMock
    ) -> None:
        # reconcile_dead can fail a slow-starting row (pid grace expiry) and
        # route the failure to system agents before the worker gets going; an
        # unconditional first save would resurrect the row to RUNNING and run
        # the turn anyway, double-driving the workflow.
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(Path(raw))
            CodexInstance.objects.filter(pk=instance.pk).update(
                status=CodexInstance.STATUS_FAILED,
                error="worker process exited before reporting completion",
            )

            call_command("codex_worker", "--instance-id", str(instance.pk))

            instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        mock_codex.assert_not_called()

    def test_ordinary_start_serializes_submission_write(self) -> None:
        router = MessageRouter()
        client = MagicMock(_router=router)
        codex = cast(Codex, SimpleNamespace(_client=client))
        thread = Thread(cast(Any, client), "thread-1")
        sequencer = _install_notification_sequencer(codex)
        submission = sequencer.begin_submission("thread-1", "client-1")
        sequenced_during_write: list[bool] = []
        client._write_message.side_effect = lambda _message: (
            sequenced_during_write.append(sequencer._lock.locked())
        )

        def turn_start(*_args: Any, **_kwargs: Any) -> tuple[SimpleNamespace, Any]:
            client._write_message({"method": "turn/start"})
            return SimpleNamespace(turn=SimpleNamespace(id="turn-1")), MagicMock()

        client._start_turn.side_effect = turn_start

        handle = codex_worker_module._start_turn(
            codex,
            thread,
            prompt="hello",
            input_image_paths=None,
            model=None,
            effort=None,
            sandbox_policy=None,
            approval_mode=None,
            collaboration_mode=None,
            plan_mode=False,
            client_user_message_id="client-1",
            submission=submission,
            notification_sequencer=sequencer,
        )

        self.assertEqual(handle.id, "turn-1")
        self.assertEqual(sequenced_during_write, [True])


    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_worker_enables_default_mode_user_input(
        self, mock_codex: MagicMock
    ) -> None:
        codex_ctx = mock_codex.return_value.__enter__.return_value
        thread = MagicMock()
        thread.turn.return_value = SimpleNamespace(
            id="turn-1",
            stream=lambda: iter(
                [_completed_event("turn-1", TurnStatus.completed)]
            ),
        )
        codex_ctx.thread_resume.return_value = thread

        with tempfile.TemporaryDirectory() as raw:
            thread.turn.reset_mock()
            codex_ctx.thread_resume.reset_mock()
            instance = self._make_instance(Path(raw), prompt="Apply the review fix")
            with patch.dict(os.environ, clear=True):
                call_command("codex_worker", "--instance-id", str(instance.pk))
                hitch_env = {key: value for key, value in os.environ.items() if key.startswith("HITCH_")}
                self.assertEqual(hitch_env, {"HITCH_THREAD_ID": instance.thread_id})

            thread.turn.assert_called_once()
            codex_ctx._client.request.assert_not_called()
            codex_ctx.thread_resume.assert_called_once_with("thread-1")
            config = mock_codex.call_args.kwargs["config"]
            self.assertEqual(
                config.config_overrides,
                ("features.memories=false", "features.default_mode_request_user_input=true",
                 "features.step_model_switching=true"),
            )

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_diff_updates_are_not_persisted(self, mock_codex: MagicMock) -> None:
        codex_ctx = mock_codex.return_value.__enter__.return_value
        thread = MagicMock()
        thread.turn.return_value = SimpleNamespace(
            id="turn-1",
            stream=lambda: iter(
                [
                    SimpleNamespace(
                        method=codex_events.TURN_DIFF_UPDATED_METHOD,
                        payload={"diff": "old diff"},
                    ),
                    SimpleNamespace(
                        method=codex_events.TURN_DIFF_UPDATED_METHOD,
                        payload={"diff": "latest diff"},
                    ),
                    _completed_event("turn-1", TurnStatus.completed),
                ]
            ),
        )
        codex_ctx.thread_resume.return_value = thread

        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(Path(raw))
            call_command("codex_worker", "--instance-id", str(instance.pk))
            events_text = Path(instance.events_path).read_text(encoding="utf-8")
            methods = [
                json.loads(line)["method"] for line in events_text.splitlines()
            ]

        self.assertNotIn(codex_events.TURN_DIFF_UPDATED_METHOD, methods)
        self.assertNotIn("old diff", events_text)
        self.assertNotIn("latest diff", events_text)

    @patch("hitch.main.management.commands.codex_worker._update_completed_turn_pr")
    @patch("hitch.main.management.commands.codex_worker._run_turn")
    def test_worker_completed_save_does_not_resurrect_parent_forced_stop(
        self, mock_run_turn: MagicMock, _mock_notify: MagicMock
    ) -> None:
        # A forced Stop (``_force_kill_instance``/``_mark_failed``) or a
        # ``reconcile_dead`` sweep flips the row to FAILED with a conditional
        # UPDATE while the turn is mid-flight. The worker's own end-of-turn save
        # must honour that terminal state rather than resurrecting the row as
        # COMPLETED -- which would silently drop the user's Stop.
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(Path(raw))

            def _forced_stop_then_complete(*args: object, **kwargs: object) -> SimpleNamespace:
                CodexInstance.objects.filter(pk=instance.pk).update(
                    status=CodexInstance.STATUS_FAILED,
                    ended_at=timezone.now(),
                    error="forcibly stopped by user",
                )
                return SimpleNamespace(status=TurnStatus.completed)

            mock_run_turn.side_effect = _forced_stop_then_complete
            call_command("codex_worker", "--instance-id", str(instance.pk))

        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertEqual(instance.error, "forcibly stopped by user")

    @patch(
        "hitch.main.management.commands.codex_worker.disk_cleanup"
        ".run_finished_session_disk_cleanup"
    )
    @patch("hitch.main.management.commands.codex_worker._update_completed_turn_pr")
    @patch("hitch.main.management.commands.codex_worker._run_turn")
    @patch("hitch.main.management.commands.codex_worker.acquire_worker_sqlite_home")
    def test_worker_leases_and_releases_sqlite_home(
        self,
        mock_acquire: MagicMock,
        mock_run_turn: MagicMock,
        _mock_notify: MagicMock,
        _mock_cleanup: MagicMock,
    ) -> None:
        mock_run_turn.return_value = SimpleNamespace(status=TurnStatus.completed)
        with tempfile.TemporaryDirectory() as raw:
            home = Path(raw) / "worker-0"
            home.mkdir()
            lease = MagicMock()
            lease.home = home
            mock_acquire.return_value = lease
            instance = self._make_instance(Path(raw))
            # TESTING=False takes the real lease path (the app-server is still
            # mocked, and disk cleanup is patched out).
            with override_settings(TESTING=False):
                call_command("codex_worker", "--instance-id", str(instance.pk))

        mock_acquire.assert_called_once_with(instance.pk)
        lease.release.assert_called_once_with()
        self.assertEqual(mock_run_turn.call_args.kwargs.get("sqlite_home"), str(home))

    @patch(
        "hitch.main.management.commands.codex_worker.disk_cleanup"
        ".run_finished_session_disk_cleanup"
    )
    @patch("hitch.main.management.commands.codex_worker._update_completed_turn_pr")
    @patch("hitch.main.management.commands.codex_worker._run_turn")
    @patch("hitch.main.management.commands.codex_worker.acquire_worker_sqlite_home")
    def test_worker_inherits_codex_home_when_lease_fails(
        self,
        mock_acquire: MagicMock,
        mock_run_turn: MagicMock,
        _mock_notify: MagicMock,
        _mock_cleanup: MagicMock,
    ) -> None:
        # A broken state-dir filesystem degrades to $CODEX_HOME, not the web home
        # under the same (just-failed) base.
        mock_acquire.side_effect = OSError("read-only file system")
        mock_run_turn.return_value = SimpleNamespace(status=TurnStatus.completed)
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(Path(raw))
            with override_settings(TESTING=False):
                call_command("codex_worker", "--instance-id", str(instance.pk))

        self.assertEqual(
            mock_run_turn.call_args.kwargs.get("sqlite_home"),
            str(codex_pool.codex_home_dir()),
        )

    @patch("hitch.main.management.commands.codex_worker.sys.stderr", new_callable=_BrokenStderr)
    @patch("hitch.main.management.commands.codex_worker._update_completed_turn_pr")
    @patch("hitch.main.management.commands.codex_worker._run_turn")
    def test_worker_stderr_errors_do_not_skip_failed_status(
        self,
        mock_run_turn: MagicMock,
        _mock_notify: MagicMock,
        _stderr: _BrokenStderr,
    ) -> None:
        mock_run_turn.side_effect = RuntimeError("boom")
        with (
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_WORKER_LOG_DIR=Path(raw) / "worker-logs"),
        ):
            instance = self._make_instance(Path(raw))

            with self.assertRaises(RuntimeError):
                call_command("codex_worker", "--instance-id", str(instance.pk))

        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
        self.assertEqual(instance.error, "RuntimeError('boom')")

    def test_disconnected_worker_reports_oom_only_for_its_own_unit(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            instance = self._make_instance(root)
            unit = root / f"hitch-codex-worker-8db3e65423fd-{instance.pk}.service"
            unit.mkdir()
            membership = root / "cgroup"
            membership.write_text(f"0::/{unit.name}\n")

            def context(pk: int) -> systemd_isolation.WorkerOom | None:
                return systemd_isolation.worker_oom_context(pk, membership=membership, cgroup_root=root)

            self.assertIsNone(context(instance.pk))
            events = unit / "memory.events"
            events.write_text("max 7\noom_kill 0\n")
            self.assertIsNone(context(instance.pk))
            events.write_text("max 8\noom_kill 1\n")
            self.assertIsNone(context(instance.pk + 1))
            oom = context(instance.pk)
            assert oom is not None
            self.assertIn("out-of-memory kill", oom.message)
            (unit / "memory.max").write_text("max\n")
            oom = context(instance.pk)
            assert oom is not None
            self.assertIn("no local memory cap", oom.message)
            (unit / "memory.max").write_text("4294967296\n")
            oom = context(instance.pk)
            assert oom is not None
            self.assertIn("4.00 GiB (4294967296 bytes)", oom.message)
            with (
                patch.object(codex_worker_module, "worker_oom_context", side_effect=context),
                patch.object(codex_worker_module, "_run_turn", side_effect=TransportClosedError("closed stdout")),
                self.assertRaises(TransportClosedError),
            ):
                call_command("codex_worker", "--instance-id", str(instance.pk))
            instance.refresh_from_db()
            self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
            self.assertIn("out-of-memory kill", instance.error)
            self.assertIn("closed stdout", instance.error)

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_oom_disconnect_resumes_on_fresh_server_with_limit(self, mock_codex: MagicMock) -> None:
        first, second = MagicMock(), MagicMock()
        mock_codex.side_effect = [first, second]
        disconnected = first.__enter__.return_value.thread_resume.return_value.turn.return_value
        disconnected.id = "turn-1"
        disconnected.stream.side_effect = TransportClosedError("closed stdout")
        recovered = second.__enter__.return_value.thread_resume.return_value.turn.return_value
        recovered.id = "turn-2"
        recovered.stream.return_value = [_completed_event("turn-2", TurnStatus.completed)]
        with (
            tempfile.TemporaryDirectory() as raw,
            patch.object(codex_worker_module, "_start_turn", wraps=codex_worker_module._start_turn) as start,
        ):
            root = Path(raw)
            instance = self._make_instance(root, prompt="Original request", developer_instructions="guidance")
            instance.input_image_paths = ["/tmp/input.png"]
            instance.save(update_fields=["input_image_paths"])
            pending = self._make_pending_requests(instance)
            unit = root / f"hitch-codex-worker-{instance.pk}.service"
            unit.mkdir()
            membership = root / "cgroup"
            membership.write_text(f"0::/{unit.name}\n")
            (unit / "memory.events").write_text("oom_kill 1\n")
            (unit / "memory.max").write_text("8589934592\n")

            def context(pk: int) -> systemd_isolation.WorkerOom | None:
                return systemd_isolation.worker_oom_context(pk, membership=membership, cgroup_root=root)

            with patch.object(codex_worker_module, "worker_oom_context", side_effect=context):
                call_command("codex_worker", "--instance-id", str(instance.pk), "--model", "test-model")
            instance.refresh_from_db()
            self.assertEqual(instance.status, CodexInstance.STATUS_COMPLETED)
            self._assert_requests_cancelled(*pending)
            notice, completion = map(json.loads, Path(instance.events_path).read_text().splitlines())
        self.assertTrue(notice["payload"]["willRetry"])
        self.assertEqual(notice["payload"]["turnId"], "turn-1")
        self.assertEqual(completion["method"], "turn/completed")
        for server in (first, second):
            server.__exit__.assert_called_once()
            server.__enter__.return_value.thread_resume.assert_called_once_with(
                instance.thread_id, developer_instructions="guidance",
            )
        initial, retry = [invocation.kwargs for invocation in start.call_args_list]
        self.assertNotEqual(initial["client_user_message_id"], retry["client_user_message_id"])
        self.assertIsNone(retry["input_image_paths"])
        self.assertEqual(retry["model"], "test-model")
        self.assertNotIn(instance.prompt, retry["prompt"])
        self.assertIn("8.00 GiB", retry["prompt"])
        self.assertIn("Reduce concurrent", retry["prompt"])
        self.assertIn("Continue the interrupted task", retry["prompt"])

    def test_oom_retry_requires_new_evidence_and_stops_on_cancel_or_budget(self) -> None:
        oom = systemd_isolation.WorkerOom
        for evidence, stopped, attempts in (
            ([None, None], False, 1),
            ([oom(1, "OOM")], True, 1),
            ([oom(1, "OOM")] * 3, False, 2),
            ([oom(n, "OOM") for n in (1, 2, 3, 3)], False, 3),
        ):
            with (
                self.subTest(evidence=evidence, stopped=stopped),
                tempfile.TemporaryDirectory() as raw,
                patch.object(codex_worker_module, "Codex") as factory,
                patch.object(codex_worker_module, "worker_oom_context", side_effect=evidence),
                patch.object(codex_worker_module, "_cancel_requested", stopped),
            ):
                instance = self._make_instance(Path(raw))
                turn = factory.return_value.__enter__.return_value.thread_resume.return_value.turn.return_value
                turn.id = "turn-1"
                turn.stream.side_effect = [TransportClosedError("closed stdout") for _ in range(attempts)]
                with self.assertRaises(TransportClosedError):
                    call_command("codex_worker", "--instance-id", str(instance.pk))
                self.assertEqual(factory.call_count, attempts)
                instance.refresh_from_db()
                self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
                self.assertIn("closed stdout", instance.error)

    def test_oom_window_counts_last_ten_user_and_agent_messages_across_workers(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            previous = self._make_instance(root)
            (root / "next").mkdir()
            current = self._make_instance(root / "next")
            for attempt in (1, 2):
                codex_events.append_event(previous.events_path, "error", {
                    "threadId": previous.thread_id, "willRetry": True, "hitchOomRetry": True,
                })
                codex_events.append_event(previous.events_path, "item/completed", {
                    "threadId": previous.thread_id,
                    "item": {"type": "userMessage", "clientId": f"hitch-instance-{previous.pk}-oom-retry-{attempt}"},
                })
            for kind in ["userMessage", "agentMessage", "reasoning", "commandExecution"] * 4:
                codex_events.append_event(current.events_path, "item/completed", {
                    "threadId": current.thread_id, "item": {"type": kind},
                })
            codex_events.append_event(current.events_path, "item/completed", {
                "threadId": "other", "item": {"type": "agentMessage"},
            })
            self.assertEqual(codex_events.recent_oom_retries(current, messages=10), 2)
            codex_events.append_event(current.events_path, "item/completed", {
                "threadId": current.thread_id, "item": {"type": "agentMessage"},
            })
            self.assertEqual(codex_events.recent_oom_retries(current, messages=10), 1)

    def test_stop_while_closing_oom_server_cancels_recovery(self) -> None:
        with (
            tempfile.TemporaryDirectory() as raw,
            patch.object(codex_worker_module, "Codex") as factory,
            patch.object(codex_worker_module, "worker_oom_context", return_value=systemd_isolation.WorkerOom(1, "OOM")),
            patch.object(codex_worker_module, "_cancel_requested", False),
        ):
            instance = self._make_instance(Path(raw))
            server = factory.return_value
            turn = server.__enter__.return_value.thread_resume.return_value.turn.return_value
            turn.id = "turn-1"
            turn.stream.side_effect = TransportClosedError("closed stdout")
            server.__exit__.side_effect = lambda *_: codex_worker_module._on_sigterm(signal.SIGTERM, None)
            call_command("codex_worker", "--instance-id", str(instance.pk))
            factory.assert_called_once()
            instance.refresh_from_db()
            self.assertIn("interrupted", instance.error)

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_enable_memories_row_sets_app_server_override(
        self, mock_codex: MagicMock
    ) -> None:
        events = [_completed_event("turn-1", TurnStatus.completed)]
        codex_ctx = mock_codex.return_value.__enter__.return_value
        codex_ctx.thread_resume.return_value = _stub_thread_resume(events)

        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(Path(raw), enable_memories=True)
            call_command("codex_worker", "--instance-id", str(instance.pk))

        config = mock_codex.call_args.kwargs["config"]
        self.assertEqual(config.config_overrides[:1], ("features.memories=true",))

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_web_search_cli_flag_sets_app_server_override(
        self, mock_codex: MagicMock
    ) -> None:
        events = [_completed_event("turn-1", TurnStatus.completed)]
        codex_ctx = mock_codex.return_value.__enter__.return_value
        codex_ctx.thread_resume.return_value = _stub_thread_resume(events)

        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(Path(raw), web_search_mode="live")
            call_command(
                "codex_worker",
                "--instance-id",
                str(instance.pk),
                "--web-search-mode",
                "cached",
            )

        config = mock_codex.call_args.kwargs["config"]
        self.assertEqual(
            config.config_overrides[:3],
            ('features.memories=false', 'features.default_mode_request_user_input=true', 'web_search="cached"'),
        )

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_forwards_developer_instructions_on_resume(
        self, mock_codex: MagicMock
    ) -> None:
        """Developer instructions originate at thread creation, but each
        worker starts from a fresh app-server and must re-supply them when
        resuming the thread before the turn starts."""
        events = [_completed_event("turn-1", TurnStatus.completed)]
        codex_ctx = mock_codex.return_value.__enter__.return_value
        codex_ctx.thread_resume.return_value = _stub_thread_resume(events)

        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(
                Path(raw),
                developer_instructions="Prefer small, typed changes.",
            )
            call_command("codex_worker", "--instance-id", str(instance.pk))

        codex_ctx.thread_resume.assert_called_once_with(
            "thread-1",
            developer_instructions="Prefer small, typed changes.",
        )
        config = mock_codex.call_args.kwargs["config"]
        self.assertEqual(
            config.config_overrides,
            ("features.memories=false", "features.default_mode_request_user_input=true",
             "features.step_model_switching=true"),
        )

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_separate_hitch_instructions_are_replaced_or_cleared_on_resume(
        self, mock_codex: MagicMock,
    ) -> None:
        codex = mock_codex.return_value.__enter__.return_value
        for personal, hitch, expected in (
            ("Personal", "Custom Hitch", "Personal\n\nCustom Hitch"),
            ("Personal", "", "Personal"),
            ("", "", ""),
        ):
            with self.subTest(personal=personal, hitch=hitch), tempfile.TemporaryDirectory() as raw:
                codex.thread_resume.reset_mock()
                codex.thread_resume.return_value = _stub_thread_resume([
                    _completed_event("turn-1", TurnStatus.completed),
                ])
                instance = self._make_instance(Path(raw), developer_instructions=personal)
                instance.hitch_extra_instructions = hitch
                instance.save(update_fields=["hitch_extra_instructions"])
                call_command("codex_worker", "--instance-id", str(instance.pk))
                codex.thread_resume.assert_called_once_with("thread-1", developer_instructions=expected)

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_terminal_worker_cleans_images_when_archive_requested(
        self, mock_codex: MagicMock
    ) -> None:
        events = [_completed_event("turn-1", TurnStatus.completed)]
        codex_ctx = mock_codex.return_value.__enter__.return_value
        codex_ctx.thread_resume.return_value = _stub_thread_resume(events)

        with (
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_EVENTS_DIR=Path(raw)),
        ):
            image_path = codex_pool.input_attachments_dir() / "req" / "1.png"
            image_path.parent.mkdir(parents=True)
            image_path.write_bytes(b"image")
            instance = self._make_instance(Path(raw), prompt="use this")
            instance.input_image_paths = [str(image_path)]
            instance.input_attachment_paths = [str(image_path)]
            instance.input_attachment_cleanup_requested = True
            instance.save(
                update_fields=[
                    "input_image_paths",
                    "input_attachment_paths",
                    "input_attachment_cleanup_requested",
                ]
            )

            call_command("codex_worker", "--instance-id", str(instance.pk))

            self.assertFalse(image_path.exists())
            instance.refresh_from_db()
            self.assertEqual(instance.input_image_paths, [])
            self.assertEqual(instance.input_attachment_paths, [])
            self.assertFalse(instance.input_attachment_cleanup_requested)

    @patch("hitch.main.management.commands.codex_worker._wait_for_capacity_retry", return_value=True)
    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_capacity_retries_back_off_and_continue_without_repeating_input(
        self, mock_codex: MagicMock, wait: MagicMock,
    ) -> None:
        thread = MagicMock()
        mock_codex.return_value.__enter__.return_value.thread_resume.return_value = thread
        events = [
            _completed_event(
                f"turn-{i}", TurnStatus.failed,
                "Selected model is at capacity. Please try a different model.", "serverOverloaded",
            )
            for i in range(8)
        ]
        events.append(_completed_event("turn-8", TurnStatus.completed))
        thread.turn.side_effect = [
            SimpleNamespace(id=event.payload.turn.id, stream=lambda event=event: iter([event]))
            for event in events
        ]
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(Path(raw), prompt="Keep working on the proof")
            instance.input_image_paths = ["/tmp/input.png"]
            instance.save(update_fields=["input_image_paths"])

            def waiting(_delay: int) -> bool:
                instance.refresh_from_db()
                self.assertEqual(instance.status, CodexInstance.STATUS_RUNNING)
                self.assertIsNone(instance.ended_at)
                return True

            wait.side_effect = waiting
            with patch.object(codex_worker_module, "_start_turn", wraps=codex_worker_module._start_turn) as start:
                call_command("codex_worker", "--instance-id", str(instance.pk), "--model", "test-model",
                             "--reasoning-effort", "high", "--sandbox-policy", "readOnly")
            instance.refresh_from_db()
            self.assertEqual(instance.status, CodexInstance.STATUS_COMPLETED)
            self.assertIsNone(instance.codex_error_info)
            self.assertEqual(instance.error, "")
            notices = [json.loads(line) for line in Path(instance.events_path).read_text().splitlines()
                       if json.loads(line)["method"] == "error"]
        delays = [60, 120, 240, 480, 960, 1800, 1800, 1800]
        self.assertEqual(wait.call_args_list, [call(delay) for delay in delays])
        self.assertEqual(len(notices), len(delays))
        for notice, delay in zip(notices, delays, strict=True):
            self.assertTrue(notice["payload"]["willRetry"])
            self.assertIn(f"{delay // 60} minute", notice["payload"]["error"]["message"])
        starts = [invocation.kwargs for invocation in start.call_args_list]
        self.assertEqual(starts[0]["prompt"], instance.prompt)
        self.assertEqual(starts[0]["input_image_paths"], ["/tmp/input.png"])
        self.assertEqual(len({args["client_user_message_id"] for args in starts}), 9)
        for args in starts[1:]:
            self.assertEqual(args["prompt"], codex_worker_module._CAPACITY_RETRY_PROMPT)
            self.assertIsNone(args["input_image_paths"])
            self.assertEqual(args["model"], "test-model")
            self.assertEqual(args["effort"], ReasoningEffort.high)
            self.assertEqual(args["sandbox_policy"].root.type, "readOnly")

    @patch("hitch.main.management.commands.codex_worker._wait_for_capacity_retry")
    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_high_demand_disconnect_retries_only_without_model_recovery(
        self, mock_codex: MagicMock, wait: MagicMock,
    ) -> None:
        def event(method: str, **payload: Any) -> Notification:
            return Notification(method=method, payload=cast(Any, NOTIFICATION_MODELS[method].model_validate({
                "threadId": "thread-1", "turnId": "turn-1", **payload,
            })))

        demand = event("error", willRetry=True, error={
            "message": "Reconnecting... 5/5",
            "additionalDetails": "We\u2019re currently experiencing high demand, which may cause temporary errors.",
            "codexErrorInfo": {"responseStreamDisconnected": {"httpStatusCode": None}},
        })
        disconnected = "stream disconnected before completion: An error occurred while processing your request."
        retry = event("error", willRetry=True, error={
            "message": "Reconnecting... 1/5", "additionalDetails": disconnected,
            "codexErrorInfo": {"responseStreamDisconnected": {"httpStatusCode": None}},
        })
        terminal = event("error", willRetry=False, error={"message": disconnected, "codexErrorInfo": "other"})
        failed = _completed_event("turn-1", TurnStatus.failed, disconnected, "other")
        recovered = _completed_event("turn-2", TurnStatus.completed)
        # Match the production sequence: demand warning, generic reconnects, then `other`.
        quiet = event("item/commandExecution/outputDelta", itemId="cmd", delta="still running")
        for name, intermediate, outcome, should_retry in (
            ("unresolved", [quiet], failed, True),
            ("child output", [event("item/agentMessage/delta", threadId="child", itemId="msg", delta="hi")],
             failed, True),
            ("other turn", [event("item/agentMessage/delta", turnId="other", itemId="msg", delta="hi")], failed, True),
            ("reasoning", [event("item/reasoning/textDelta", itemId="r", contentIndex=0, delta="hi")], failed, False),
            ("message", [event("item/agentMessage/delta", itemId="msg", delta="hi")], failed, False),
            ("tool call", [event("item/started", startedAtMs=1,
                                 item={"id": "w", "type": "webSearch", "query": "proof"})],
             failed, False),
            ("policy", [], _completed_event("turn-1", TurnStatus.failed, disconnected, "cyberPolicy"), False),
            ("unknown error", [], _completed_event("turn-1", TurnStatus.failed, "Unknown error", "other"), False),
            ("interrupted", [], _completed_event("turn-1", TurnStatus.interrupted), False),
            ("completed", [], _completed_event("turn-1", TurnStatus.completed), False),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as raw:
                thread = mock_codex.return_value.__enter__.return_value.thread_resume.return_value
                thread.turn.reset_mock()
                # A second disconnect without demand must stop; never carry capacity
                # evidence across attempts, even when Codex reuses an execution ID.
                attempt_events = [demand, *intermediate, retry, terminal, outcome]
                thread.turn.side_effect = [
                    SimpleNamespace(id="turn-1", stream=lambda events=attempt_events: iter(events)),
                    SimpleNamespace(id="turn-1", stream=lambda: iter([failed])),
                    SimpleNamespace(id="turn-2", stream=lambda: iter([recovered])),
                ]
                wait.reset_mock()
                wait.return_value = True
                instance = self._make_instance(Path(raw))
                call_command("codex_worker", "--instance-id", str(instance.pk))
                instance.refresh_from_db()
                self.assertEqual(thread.turn.call_count, 2 if should_retry else 1)
                self.assertEqual(wait.call_args_list, [call(60)] if should_retry else [])
                if should_retry:
                    notices = [json.loads(line) for line in Path(instance.events_path).read_text().splitlines()]
                    notice = next(n for n in notices if n["method"] == "error"
                                  and n["payload"]["error"]["codexErrorInfo"] == "serverOverloaded")
                    self.assertIn("high demand", notice["payload"]["error"]["additionalDetails"])
                    self.assertIn(disconnected, notice["payload"]["error"]["additionalDetails"])
                    self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
                    self.assertEqual(instance.error, disconnected)

    @patch("hitch.main.management.commands.codex_worker._wait_for_capacity_retry")
    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_capacity_retry_stops_on_cancellation_or_a_different_failure(
        self, mock_codex: MagicMock, wait: MagicMock,
    ) -> None:
        thread = MagicMock()
        mock_codex.return_value.__enter__.return_value.thread_resume.return_value = thread
        capacity = _completed_event("turn-1", TurnStatus.failed, "At capacity", "serverOverloaded")
        for outcome in ("cancelled", "other_error", "missing_completion"):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as raw:
                instance = self._make_instance(Path(raw))
                other = _completed_event("turn-2", TurnStatus.failed, "Policy failure", "cyberPolicy")
                thread.turn.reset_mock()
                thread.turn.side_effect = [
                    SimpleNamespace(id="turn-1", stream=lambda: iter([capacity])),
                    SimpleNamespace(id="turn-2", stream=lambda outcome=outcome, other=other: iter(
                        [] if outcome == "missing_completion" else [other],
                    )),
                ]
                wait.reset_mock()
                wait.return_value = outcome != "cancelled"
                call_command("codex_worker", "--instance-id", str(instance.pk))
                instance.refresh_from_db()
                self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
                self.assertIn({"cancelled": "interrupted", "other_error": "Policy failure",
                               "missing_completion": "stream ended"}[outcome], instance.error)
                self.assertEqual(thread.turn.call_count, 1 if outcome == "cancelled" else 2)
                wait.assert_called_once_with(60)

    @patch("hitch.main.management.commands.codex_worker._wait_for_capacity_retry")
    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_capacity_backoff_queues_messages_and_reloads_saved_model(
        self, mock_codex: MagicMock, wait: MagicMock,
    ) -> None:
        thread = mock_codex.return_value.__enter__.return_value.thread_resume.return_value
        failed = MagicMock(id="turn-1")
        failed.stream.return_value = iter([
            _completed_event("turn-1", TurnStatus.failed, "At capacity", "serverOverloaded"),
        ])
        recovered = MagicMock(id="turn-2")
        recovered.stream.return_value = iter([_completed_event("turn-2", TurnStatus.completed)])
        thread.turn.side_effect = [failed, recovered]
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(Path(raw))
            metadata = SessionMetadata.objects.create(
                thread_id=instance.thread_id, model="old-model", reasoning_effort="high",
            )
            control_path = codex_pool.control_path_for(instance)

            def while_waiting(_delay: int) -> bool:
                self.assertIsNone(codex_worker_module._steer_wakeup)
                control_path.write_text(json.dumps({
                    "op": "steer", "id": "during-backoff", "input": "Updated instructions",
                }) + "\n")
                metadata.model, metadata.reasoning_effort = "new-model", "low"
                metadata.save(update_fields=["model", "reasoning_effort"])
                return True

            wait.side_effect = while_waiting
            call_command("codex_worker", "--instance-id", str(instance.pk))
            instance.refresh_from_db()
            self.assertEqual(instance.status, CodexInstance.STATUS_COMPLETED)
            self.assertEqual((instance.model, instance.reasoning_effort), ("new-model", "low"))
            self.assertTrue(codex_pool._read_steer_ack(control_path, "during-backoff"))
        failed.steer.assert_not_called()
        recovered.steer.assert_called_once()
        self.assertEqual(recovered.steer.call_args.args[0].text, "Updated instructions")
        self.assertEqual(thread.turn.call_args.kwargs["model"], "new-model")
        self.assertEqual(thread.turn.call_args.kwargs["effort"], ReasoningEffort.low)

    def test_capacity_wait_observes_deadline_and_stop(self) -> None:
        with (
            patch.object(codex_worker_module, "_cancel_requested", False),
            patch("hitch.main.management.commands.codex_worker.time.monotonic", side_effect=[0, 0, 60]),
            patch("hitch.main.management.commands.codex_worker.time.sleep") as sleep,
        ):
            self.assertTrue(codex_worker_module._wait_for_capacity_retry(60))
            sleep.assert_called_once_with(codex_worker_module._CANCELLATION_POLL_INTERVAL)
        with (
            patch.object(codex_worker_module, "_cancel_requested", False),
            patch("hitch.main.management.commands.codex_worker.time.sleep", side_effect=lambda _: (
                codex_worker_module._on_sigterm(signal.SIGTERM, None)
            )),
        ):
            self.assertFalse(codex_worker_module._wait_for_capacity_retry(1800))

    def test_capacity_retry_control_cursor_does_not_replay_steering(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(Path(raw))
            control_path = codex_pool.control_path_for(instance)
            control_path.write_text(json.dumps({"op": "steer", "id": "s1", "input": "New direction"}) + "\n")
            cursor = codex_worker_module._SteerControlCursor()
            stop = threading.Event()
            stop.set()
            with patch.object(codex_worker_module, "_try_steer", return_value=True) as steer:
                for _ in range(2):
                    codex_worker_module._forward_steer_requests(
                        turn=MagicMock(), instance=instance, control_path=control_path,
                        wakeup=threading.Event(), stop=stop, cursor=cursor,
                    )
                steer.assert_called_once()

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_marks_failed_for_non_completed_outcomes(self, mock_codex: MagicMock) -> None:
        """Failed / interrupted turn statuses and a stream that ends without
        a turn/completed event all leave the row in STATUS_FAILED with a
        human-readable error blurb."""
        codex_ctx = mock_codex.return_value.__enter__.return_value

        cases = [
            (
                [
                    _completed_event(
                        "turn-1",
                        TurnStatus.failed,
                        error_message="model said no",
                        error_info="cyberPolicy",
                    )
                ],
                "model said no",
                "cyberPolicy",
            ),
            (
                [_completed_event("turn-1", TurnStatus.interrupted)],
                "interrupted",
                None,
            ),
            ([], "turn/completed", None),
        ]
        for events, expected_in_error, expected_error_info in cases:
            with self.subTest(case=expected_in_error):
                codex_ctx.thread_resume.reset_mock()
                codex_ctx.thread_resume.return_value = _stub_thread_resume(events)
                with (
                    tempfile.TemporaryDirectory() as raw,
                    override_settings(CODEX_EVENTS_DIR=Path(raw)),
                ):
                    instance = self._make_instance(Path(raw))
                    approval, input_request = self._make_pending_requests(instance)
                    image_path = self._attach_input_image(instance)
                    call_command("codex_worker", "--instance-id", str(instance.pk))
                    self.assertTrue(image_path.exists())
                    instance.refresh_from_db()
                self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
                self.assertIn(expected_in_error, instance.error)
                self.assertEqual(instance.codex_error_info, expected_error_info)
                self.assertIsNotNone(instance.ended_at)
                self.assertEqual(instance.input_image_paths, [str(image_path)])
                self.assertEqual(instance.input_attachment_paths, [str(image_path)])
                self._assert_requests_cancelled(approval, input_request)

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_typed_cli_args_round_trip_to_turn_kwargs(self, mock_codex: MagicMock) -> None:
        """Known CLI values reach ``Thread.turn`` as SDK types; stale values
        are dropped so Codex's own defaults take over."""
        captured: dict[str, object] = {}

        def _assert_value(key: str, expected: object) -> Callable[[dict[str, object]], None]:
            def _assert(capture: dict[str, object]) -> None:
                self.assertEqual(capture.get(key), expected)

            return _assert

        def _assert_absent(key: str) -> Callable[[dict[str, object]], None]:
            def _assert(capture: dict[str, object]) -> None:
                self.assertNotIn(key, capture)

            return _assert

        def _assert_sandbox_preset(
            expected: Sandbox,
        ) -> Callable[[dict[str, object]], None]:
            def _assert(capture: dict[str, object]) -> None:
                self.assertEqual(capture.get("sandbox"), expected)

            return _assert

        def _capture_turn(input_obj: object, **kwargs: object) -> object:
            captured.update(kwargs)
            return SimpleNamespace(
                id="turn-1",
                stream=lambda: iter([_completed_event("turn-1", TurnStatus.completed)]),
            )

        codex_ctx = mock_codex.return_value.__enter__.return_value
        thread = create_autospec(Thread, instance=True)
        thread.turn.side_effect = _capture_turn
        codex_ctx.thread_resume.return_value = thread

        cases: list[tuple[str, str, Callable[[dict[str, object]], None]]] = [
            ("--reasoning-effort", "high", _assert_value("effort", ReasoningEffort.high)),
            (
                "--sandbox-policy",
                "readOnly",
                _assert_sandbox_preset(Sandbox.read_only),
            ),
            (
                "--sandbox-policy",
                "workspaceWrite",
                _assert_sandbox_preset(Sandbox.workspace_write),
            ),
            (
                "--sandbox-policy",
                "dangerFullAccess",
                _assert_sandbox_preset(Sandbox.full_access),
            ),
            ("--sandbox-policy", "phantomPolicy", _assert_absent("sandbox")),
            ("--approval-mode", "deny_all", _assert_value("approval_mode", ApprovalMode.deny_all)),
            (
                "--approval-mode",
                "auto_review",
                _assert_value("approval_mode", ApprovalMode.auto_review),
            ),
            ("--approval-mode", "phantom_mode", _assert_absent("approval_mode")),
        ]
        for flag, cli_value, assert_capture in cases:
            with self.subTest(flag=flag, cli_value=cli_value):
                captured.clear()
                with tempfile.TemporaryDirectory() as raw:
                    instance = self._make_instance(Path(raw))
                    call_command(
                        "codex_worker",
                        "--instance-id",
                        str(instance.pk),
                        flag,
                        cli_value,
                    )
                assert_capture(captured)

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_sdk_unknown_reasoning_effort_uses_typed_turn(
        self, mock_codex: MagicMock
    ) -> None:
        unknown_effort = "future_effort"
        self.assertNotIn(unknown_effort, {item.value for item in ReasoningEffort})
        codex_ctx = mock_codex.return_value.__enter__.return_value
        turn = codex_ctx.thread_resume.return_value.turn.return_value
        turn.stream.return_value = [_completed_event("turn-1", TurnStatus.completed)]

        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(Path(raw))
            call_command(
                "codex_worker",
                "--instance-id",
                str(instance.pk),
                "--model",
                "gpt-5.6-sol",
                "--reasoning-effort",
                unknown_effort,
            )

        typed_turn = codex_ctx.thread_resume.return_value.turn
        typed_turn.assert_called_once()
        self.assertEqual(typed_turn.call_args.kwargs["model"], "gpt-5.6-sol")
        self.assertEqual(typed_turn.call_args.kwargs["effort"].value, unknown_effort)

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_user_reviewer_modes_bypass_thread_turn(
        self, mock_codex: MagicMock
    ) -> None:
        """Custom user-reviewer modes are not in the SDK's ``ApprovalMode``
        enum, so the worker has to bypass ``Thread.turn(approval_mode=)``
        and post wire-level ``TurnStartParams`` directly: an on-request
        approval policy paired with ``ApprovalsReviewer.user`` routes every
        escalation to the client transport. Pin the wire call so a refactor
        cannot quietly downgrade these modes to one of the typed SDK values,
        or drop the explicit reviewer (which would let server-side routing
        send approvals to the auto-reviewer instead of the client)."""
        captured_params: dict[str, object] = {}
        codex_ctx = mock_codex.return_value.__enter__.return_value

        def _capture_turn_start(
            _thread_id: str, _input: object, *, params: object, for_handle: bool
        ) -> object:
            captured_params["input"] = _input
            captured_params["params"] = params
            return SimpleNamespace(turn=SimpleNamespace(id="turn-1")), subscription

        codex_ctx._client._start_turn.side_effect = _capture_turn_start
        subscription = MagicMock()
        subscription.next.return_value = _completed_event(
            "turn-1", TurnStatus.completed
        )
        codex_ctx.thread_resume.return_value = SimpleNamespace(
            id="thread-1", turn=MagicMock()
        )

        for mode in ("prompt_user", "approve_all"):
            with self.subTest(mode=mode):
                captured_params.clear()
                codex_ctx.thread_resume.return_value.turn.reset_mock()
                with (
                    tempfile.TemporaryDirectory() as raw,
                    override_settings(CODEX_EVENTS_DIR=Path(raw)),
                ):
                    image_path = codex_pool.input_attachments_dir() / "req" / "1.png"
                    image_path.parent.mkdir(parents=True)
                    image_path.write_bytes(b"image")
                    instance = self._make_instance(Path(raw))
                    instance.input_image_paths = [str(image_path)]
                    instance.input_attachment_paths = [str(image_path)]
                    instance.save(
                        update_fields=["input_image_paths", "input_attachment_paths"]
                    )
                    call_command(
                        "codex_worker",
                        "--instance-id",
                        str(instance.pk),
                        "--approval-mode",
                        mode,
                    )

                # ``Thread.turn`` (the typed SDK entry point) must NOT be
                # used — otherwise the call routes through ``ApprovalMode``
                # and the user-reviewer pairing is unreachable.
                codex_ctx.thread_resume.return_value.turn.assert_not_called()
                params = captured_params["params"]
                assert isinstance(params, TurnStartParams)
                self.assertEqual(
                    params.client_user_message_id,
                    f"hitch-instance-{instance.pk}",
                )
                wire_input = captured_params["input"]
                assert isinstance(wire_input, list)
                assert isinstance(wire_input[0], dict)
                assert isinstance(wire_input[1], dict)
                self.assertEqual(wire_input[0]["type"], "text")
                self.assertEqual(wire_input[0]["text"], "hi")
                self.assertEqual(wire_input[1]["type"], "localImage")
                self.assertEqual(wire_input[1]["path"], str(image_path))
                typed_input = params.input
                assert typed_input is not None
                self.assertEqual(typed_input[0].root.type, "text")
                self.assertEqual(typed_input[1].root.type, "localImage")
                self.assertEqual(getattr(typed_input[1].root, "path", None), str(image_path))
                # On-request approval policy + ``user`` reviewer means every
                # escalation is routed to the client transport. ``reviewer=None``
                # would defer to server-side routing and is NOT a safe substitute.
                approval_policy = params.approval_policy
                assert approval_policy is not None
                self.assertEqual(approval_policy.root, AskForApprovalValue.on_request)
                self.assertEqual(params.approvals_reviewer, ApprovalsReviewer.user)

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_collaboration_modes_require_a_model_before_turn_start(self, mock_codex: MagicMock) -> None:
        codex = mock_codex.return_value.__enter__.return_value
        for args, mode in (
            (["--plan-mode"], "plan"),
            (["--collaboration-mode", "default"], "default collaboration"),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as raw:
                instance = self._make_instance(Path(raw))
                with self.assertRaisesMessage(ValueError, f"{mode} mode requires a model"):
                    call_command("codex_worker", "--instance-id", str(instance.pk), *args)
                instance.refresh_from_db()
                self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
                codex._client._start_turn.assert_not_called()

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_collaboration_modes_post_raw_turn_params(self, mock_codex: MagicMock) -> None:
        """Collaboration mode is exposed as a raw turn-start field, so these
        modes use the raw params path instead of the typed ``Thread.turn``."""
        captured_params: dict[str, object] = {}
        codex_ctx = mock_codex.return_value.__enter__.return_value

        def _capture_turn_start(
            _thread_id: str, _input: object, *, params: object, for_handle: bool
        ) -> object:
            captured_params["input"] = _input
            captured_params["params"] = params
            return SimpleNamespace(turn=SimpleNamespace(id="turn-1")), subscription

        codex_ctx._client._start_turn.side_effect = _capture_turn_start
        subscription = MagicMock()
        subscription.next.return_value = _completed_event(
            "turn-1", TurnStatus.completed
        )
        codex_ctx.thread_resume.return_value = SimpleNamespace(
            id="thread-1", turn=MagicMock()
        )

        cases = [
            (
                ["--plan-mode", "--model", "gpt-5.4"],
                {
                    "mode": "plan",
                    "settings": {
                        "developer_instructions": None,
                        "reasoning_effort": "medium",
                        "model": "gpt-5.4",
                    },
                },
            ),
            (
                ["--collaboration-mode", "default", "--model", "gpt-5.4"],
                {
                    "mode": "default",
                    "settings": {
                        "developer_instructions": None,
                        "reasoning_effort": None,
                        "model": "gpt-5.4",
                    },
                },
            ),
            (
                [
                    "--collaboration-mode",
                    "default",
                    "--model",
                    "gpt-5.4",
                    "--reasoning-effort",
                    "high",
                ],
                {
                    "mode": "default",
                    "settings": {
                        "developer_instructions": None,
                        "reasoning_effort": "high",
                        "model": "gpt-5.4",
                    },
                },
            ),
        ]
        for extra_args, expected in cases:
            with self.subTest(mode=expected["mode"]):
                captured_params.clear()
                codex_ctx.thread_resume.return_value.turn.reset_mock()
                with (
                    tempfile.TemporaryDirectory() as raw,
                    override_settings(CODEX_EVENTS_DIR=Path(raw)),
                ):
                    image_path = codex_pool.input_attachments_dir() / "req" / "1.png"
                    image_path.parent.mkdir(parents=True)
                    image_path.write_bytes(b"image")
                    instance = self._make_instance(Path(raw))
                    instance.input_image_paths = [str(image_path)]
                    instance.input_attachment_paths = [str(image_path)]
                    instance.save(
                        update_fields=["input_image_paths", "input_attachment_paths"]
                    )
                    call_command(
                        "codex_worker",
                        "--instance-id",
                        str(instance.pk),
                        *extra_args,
                    )

                codex_ctx.thread_resume.return_value.turn.assert_not_called()
                params = captured_params["params"]
                assert isinstance(params, dict)
                self.assertEqual(
                    params["clientUserMessageId"],
                    f"hitch-instance-{instance.pk}",
                )
                wire_input = captured_params["input"]
                params_input = params["input"]
                assert isinstance(wire_input, list)
                assert isinstance(params_input, list)
                for input_value in (wire_input, params_input):
                    assert isinstance(input_value[0], dict)
                    assert isinstance(input_value[1], dict)
                    self.assertEqual(input_value[0]["type"], "text")
                    self.assertEqual(input_value[0]["text"], "hi")
                    self.assertEqual(input_value[1]["type"], "localImage")
                    self.assertEqual(input_value[1]["path"], str(image_path))
                self.assertEqual(params["collaborationMode"], expected)

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_plan_mode_forwards_sandbox_and_approval_overrides(
        self, mock_codex: MagicMock
    ) -> None:
        SessionMetadata.objects.create(thread_id="thread-1", model="session-model", reasoning_effort="high")
        captured_params: dict[str, object] = {}
        codex_ctx = mock_codex.return_value.__enter__.return_value

        def _capture_turn_start(
            _thread_id: str, _input: object, *, params: object, for_handle: bool
        ) -> object:
            captured_params["params"] = params
            return SimpleNamespace(turn=SimpleNamespace(id="turn-1")), subscription

        codex_ctx._client._start_turn.side_effect = _capture_turn_start
        subscription = MagicMock()
        subscription.next.return_value = _completed_event(
            "turn-1", TurnStatus.completed
        )
        codex_ctx.thread_resume.return_value = SimpleNamespace(
            id="thread-1", turn=MagicMock()
        )

        cases = [
            ("auto_review", "on-request", "auto_review"),
            ("deny_all", "never", None),
            ("prompt_user", "on-request", "user"),
            ("approve_all", "on-request", "user"),
        ]
        for mode, approval_policy, approvals_reviewer in cases:
            with self.subTest(mode=mode):
                captured_params.clear()
                codex_ctx.thread_resume.return_value.turn.reset_mock()
                with tempfile.TemporaryDirectory() as raw:
                    instance = self._make_instance(Path(raw))
                    call_command(
                        "codex_worker",
                        "--instance-id",
                        str(instance.pk),
                        "--plan-mode",
                        "--model",
                        "gpt-5.4",
                        "--sandbox-policy",
                        "workspaceWrite",
                        "--approval-mode",
                        mode,
                    )

                codex_ctx.thread_resume.return_value.turn.assert_not_called()
                params = captured_params["params"]
                assert isinstance(params, dict)
                self.assertEqual(params["collaborationMode"]["settings"], {
                    "developer_instructions": None, "model": "session-model", "reasoning_effort": "high",
                })
                self.assertEqual(params["approvalPolicy"], approval_policy)
                if approvals_reviewer is None:
                    self.assertNotIn("approvalsReviewer", params)
                else:
                    self.assertEqual(params["approvalsReviewer"], approvals_reviewer)
                sandbox_policy = params["sandboxPolicy"]
                assert isinstance(sandbox_policy, dict)
                self.assertEqual(sandbox_policy["type"], "workspaceWrite")

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_installs_interactive_approval_handler_before_streaming(
        self, mock_codex: MagicMock
    ) -> None:
        """The handler must be hooked onto ``_client._approval_handler``
        *before* ``thread_resume`` runs, otherwise an early in-stream
        approval request would still hit the SDK's default rubber-stamp
        handler instead of surfacing Hitch's interactive prompt."""
        observed_handler: dict[str, object] = {}
        codex_ctx = mock_codex.return_value.__enter__.return_value

        def _capture_thread_resume(*_args: object, **_kwargs: object) -> object:
            observed_handler["value"] = codex_ctx._client._approval_handler
            return _stub_thread_resume([_completed_event("turn-1", TurnStatus.completed)])

        codex_ctx.thread_resume.side_effect = _capture_thread_resume

        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(Path(raw))
            call_command("codex_worker", "--instance-id", str(instance.pk))

        handler = observed_handler["value"]
        # The handler is a closure (callable but not bound to the SDK's
        # default rubber-stamp method). Unrecognised methods short-circuit
        # to ``{}`` per the SDK's previous default-handler contract.
        assert callable(handler)
        self.assertEqual(handler("custom/method", None), {})


class ApprovalHandlerTests(TestCase):
    """``_make_approval_handler`` produces the closure the worker installs on
    ``CodexClient._approval_handler``. The closure is called from the
    SDK's reader thread when codex escalates a command/file action.

    These tests exercise the closure directly rather than running a full
    worker turn — the surrounding worker plumbing is covered in
    ``CodexWorkerCommandTests``. Patching the polling sleep keeps the wait
    loop tight enough for unit tests.
    """

    def _make_instance(self) -> CodexInstance:
        return CodexInstance.objects.create(
            pid=12345,
            thread_id="thread-approval",
            cwd="/repo",
            prompt="hi",
            events_path="/dev/null",
            status=CodexInstance.STATUS_RUNNING,
        )

    def test_mcp_tool_confirmation_uses_live_mode_and_wire_action(self) -> None:
        instance = self._make_instance()
        params = {
            "threadId": instance.thread_id, "turnId": "turn", "serverName": "codex_apps",
            "mode": "form", "message": "Allow GitHub to create the pull request?",
            "requestedSchema": {"type": "object", "properties": {}},
            "_meta": {"codex_approval_kind": "mcp_tool_call", "persist": ["session", "always"],
                      "tool_title": "Create pull request", "tool_params": {"repository_full_name": "cberner/hitch"}},
        }
        events: list[tuple[str, Any]] = []
        handler = _make_approval_handler(
            instance=instance, write_event=lambda method, payload: events.append((method, payload)),
            approval_mode="prompt_user",
        )
        for mode, decision in (("approve_all", "accept"), ("deny_all", "decline")):
            instance.approval_mode = mode
            instance.save(update_fields=["approval_mode"])
            self.assertEqual(handler("mcpServer/elicitation/request", params), {
                "action": decision, "content": {} if decision == "accept" else None, "_meta": None,
            })
        self.assertEqual(list(ApprovalRequest.objects.order_by("pk").values_list("decision", flat=True)),
                         ["accept", "decline"])
        self.assertFalse(ApprovalRequest.objects.filter(decision="").exists())
        self.assertEqual([event[0] for event in events], ["approval/resolved", "approval/resolved"])
        self.assertTrue(all(event[1]["automatic"] and event[1]["params"] == params for event in events))
        with patch("hitch.main.management.commands.codex_worker._current_approval_mode",
                   side_effect=["prompt_user", "approve_all"]):
            self.assertEqual(handler("mcpServer/elicitation/request", params)["action"], "accept")
        self.assertEqual(ApprovalRequest.objects.count(), 3)
        self.assertFalse(ApprovalRequest.objects.filter(decision="").exists())
        self.assertTrue(events[-1][1]["automatic"])

        for mode in ("prompt_user", "auto_review"):
            instance.approval_mode = mode
            instance.save(update_fields=["approval_mode"])
            for decision in ("accept", "decline", "cancel"):
                def answer(request_id: int, decision: str = decision, **_kwargs: Any) -> str:
                    row = ApprovalRequest.objects.get(pk=request_id)
                    self.assertEqual(row.params, params)
                    self.assertEqual(row.method, "mcpServer/elicitation/request")
                    url = reverse("resolve_approval", kwargs={"approval_id": request_id})
                    self.assertEqual(self.client.post(url, {"decision": decision}).status_code, 200)
                    self.assertEqual(self.client.post(url, {"decision": "accept"}).status_code, 409)
                    row.refresh_from_db()
                    return row.decision

                with patch("hitch.main.management.commands.codex_worker._wait_for_decision", side_effect=answer):
                    self.assertEqual(handler("mcpServer/elicitation/request", params), {
                        "action": decision, "content": {} if decision == "accept" else None, "_meta": None,
                    })
                self.assertEqual([event[0] for event in events[-2:]], ["approval/requested", "approval/resolved"])

    def test_mcp_data_and_auth_elicitations_are_not_automatically_approved(self) -> None:
        handler = _make_approval_handler(
            instance=self._make_instance(), write_event=lambda _method, _payload: None,
            approval_mode="approve_all",
        )
        for params in (None, {"mode": "url", "url": "https://example.com/auth"}, {
            "mode": "form", "_meta": {"codex_approval_kind": "mcp_tool_call"},
            "requestedSchema": {"type": "object", "properties": {"password": {"type": "string"}}},
        }, {"mode": "form", "requestedSchema": {"type": "object", "properties": {}}}):
            self.assertEqual(handler("mcpServer/elicitation/request", params), {
                "action": "decline", "content": None, "_meta": None,
            })
        self.assertEqual(ApprovalRequest.objects.filter(decision="decline").count(), 4)
        self.assertFalse(ApprovalRequest.objects.filter(decision="").exists())

    def test_mcp_confirmation_cancellation_resolves_pending_row(self) -> None:
        instance = self._make_instance()
        handler = _make_approval_handler(
            instance=instance, write_event=lambda _method, _payload: None,
            approval_mode="prompt_user", question_cancelled=lambda: True,
        )
        self.assertEqual(handler("mcpServer/elicitation/request", {
            "mode": "form", "_meta": {"codex_approval_kind": "mcp_tool_call"},
            "requestedSchema": {"type": "object", "properties": {}},
        }), {"action": "decline", "content": None, "_meta": None})
        self.assertEqual(ApprovalRequest.objects.get(instance=instance).decision, "decline")

    def test_approve_all_handler_rubber_stamps_known_methods(self) -> None:
        """``approve_all`` must keep its "approve everything" promise even
        though we replaced the SDK's default handler. Crucially the wire
        value is the current app-server response value, ``accept``."""
        instance = self._make_instance()
        events: list[tuple[str, object]] = []

        def _record(method: str, payload: object) -> None:
            events.append((method, payload))

        handler = _make_approval_handler(
            instance=instance, write_event=_record, approval_mode="approve_all"
        )

        self.assertEqual(
            handler(
                "item/commandExecution/requestApproval",
                {"item": {"command": "ls"}},
            ),
            {"decision": "accept"},
        )
        self.assertEqual(
            handler("item/fileChange/requestApproval", {"item": {"changes": []}}),
            {"decision": "accept"},
        )
        # Unknown methods fall through to ``{}`` — the SDK uses that for
        # any server-to-client call we don't explicitly handle.
        self.assertEqual(handler("item/something/else", None), {})
        # Rubber-stamp mode emits no synthetic events; the UI doesn't
        # need an approval prompt to render in this mode.
        self.assertEqual(events, [])
        self.assertFalse(ApprovalRequest.objects.exists())

    def test_handler_routes_dynamic_tool_calls(self) -> None:
        instance = self._make_instance()
        instance.enable_memories = True
        instance.web_search_mode = "live"
        instance.save(update_fields=["enable_memories", "web_search_mode"])
        handler = _make_approval_handler(
            instance=instance,
            write_event=lambda _method, _payload: None,
            approval_mode="prompt_user",
        )

        with (
            patch(
                "hitch.main.management.commands.codex_worker.is_dynamic_tool_call",
                return_value=True,
            ),
            patch(
                "hitch.main.management.commands.codex_worker.handle_dynamic_tool_call",
                return_value={"result": "ok"},
            ) as handle_dynamic_tool_call,
        ):
            result = handler("tool/dynamic", {"args": {"name": "value"}})

        self.assertEqual(result, {"result": "ok"})
        handle_dynamic_tool_call.assert_called_once()
        params, context = handle_dynamic_tool_call.call_args.args
        self.assertEqual(params, {"args": {"name": "value"}})
        self.assertEqual(context.cwd, "/repo")
        self.assertEqual(context.thread_id, "thread-approval")
        self.assertTrue(context.enable_memories)
        self.assertEqual(context.web_search_mode, "live")

    def test_dynamic_tool_call_contains_handler_exceptions(self) -> None:
        # Tool handlers run on the SDK reader thread; an escaping exception
        # kills the reader loop and tears down the whole turn, so any internal
        # failure must come back as a failed tool response instead.
        from hitch.main.runtime.codex_tools import ToolContext, handle_dynamic_tool_call

        with patch(
            "hitch.main.runtime.codex_tools.swarm.message_board",
            side_effect=RuntimeError("database is locked"),
        ):
            response = handle_dynamic_tool_call(
                {
                    "tool": "message_board",
                    "arguments": {"action": "list"},
                },
                ToolContext(cwd="/repo", thread_id="thread-approval"),
            )

        self.assertFalse(response["success"])
        self.assertIn("failed internally", response["contentItems"][0]["text"])

    def test_handler_observes_live_approve_all_mode_change(self) -> None:
        instance = self._make_instance()
        events: list[tuple[str, object]] = []
        handler = _make_approval_handler(
            instance=instance,
            write_event=lambda method, payload: events.append((method, payload)),
            approval_mode="auto_review",
        )
        CodexInstance.objects.filter(pk=instance.pk).update(approval_mode="approve_all")

        self.assertEqual(
            handler(
                "item/commandExecution/requestApproval",
                {"item": {"command": "ls"}},
            ),
            {"decision": "accept"},
        )
        self.assertEqual(events, [])
        self.assertFalse(ApprovalRequest.objects.exists())

    def test_handler_rechecks_live_mode_after_creating_approval_row(self) -> None:
        def _recorder(events: list[tuple[str, object]]) -> Callable[[str, Any], None]:
            def _record(method: str, payload: Any) -> None:
                events.append((method, payload))

            return _record

        cases = [
            ("approve_all", "accept"),
            ("deny_all", "decline"),
        ]
        for mode, decision in cases:
            with self.subTest(mode=mode):
                instance = self._make_instance()
                events: list[tuple[str, object]] = []
                handler = _make_approval_handler(
                    instance=instance,
                    write_event=_recorder(events),
                    approval_mode="prompt_user",
                )

                with (
                    patch(
                        "hitch.main.management.commands.codex_worker."
                        "_current_approval_mode",
                        side_effect=["prompt_user", mode],
                    ),
                    patch(
                        "hitch.main.management.commands.codex_worker."
                        "_wait_for_decision"
                    ) as wait_for_decision,
                ):
                    result = handler(
                        "item/commandExecution/requestApproval",
                        {"item": {"command": "ls"}},
                    )

                self.assertEqual(result, {"decision": decision})
                wait_for_decision.assert_not_called()
                row = ApprovalRequest.objects.get(instance=instance)
                self.assertEqual(row.decision, decision)
                self.assertIsNotNone(row.decided_at)
                self.assertEqual(events, [])

    def test_record_live_approval_decision_preserves_existing_payload(self) -> None:
        instance = self._make_instance()
        payload = {"decision": "accept", "execPolicy": {"mode": "workspace-write"}}
        approval = ApprovalRequest.objects.create(
            instance=instance,
            method="item/commandExecution/requestApproval",
            params={"item": {"command": "ls"}},
            decision=ApprovalRequest.DECISION_ACCEPT,
            decision_payload=payload,
            decided_at=timezone.now(),
        )

        result = codex_worker_module._record_live_approval_decision(
            approval.pk,
            ApprovalRequest.DECISION_DECLINE,
        )

        self.assertEqual(result, payload)
        approval.refresh_from_db()
        self.assertEqual(approval.decision, ApprovalRequest.DECISION_ACCEPT)

    def test_record_live_approval_decision_handles_deleted_row(self) -> None:
        self.assertEqual(
            codex_worker_module._record_live_approval_decision(
                999_999,
                ApprovalRequest.DECISION_DECLINE,
            ),
            ApprovalRequest.DECISION_DECLINE,
        )

    def test_current_approval_mode_uses_fallback_for_missing_instance(self) -> None:
        instance = self._make_instance()
        pk = instance.pk
        instance.delete()

        self.assertEqual(
            codex_worker_module._current_approval_mode(
                instance=CodexInstance(pk=pk),
                fallback="prompt_user",
            ),
            "prompt_user",
        )

    def test_interactive_handler_creates_row_and_emits_events(self) -> None:
        """The interactive handler creates an ApprovalRequest row, emits an
        ``approval/requested`` event so the SSE stream surfaces the prompt,
        blocks until the row's ``decision`` is set, then emits an
        ``approval/resolved`` event with the chosen wire value.

        The polling wait is mocked because the production handler runs in
        the SDK reader thread while the view writes the decision from a
        request handler — sqlite under the test runner can't cleanly model
        that cross-thread race, so we exercise the orchestration directly
        and cover the polling loop in a separate test."""

        def _recorder(
            events: list[tuple[str, dict[str, Any]]],
        ) -> Callable[[str, Any], None]:
            def _record(method: str, payload: Any) -> None:
                assert isinstance(payload, dict)
                events.append((method, payload))

            return _record

        for approval_mode in ("auto_review", "prompt_user"):
            with self.subTest(approval_mode=approval_mode):
                instance = self._make_instance()
                events: list[tuple[str, dict[str, Any]]] = []

                handler = _make_approval_handler(
                    instance=instance,
                    write_event=_recorder(events),
                    approval_mode=approval_mode,
                )

                with patch(
                    "hitch.main.management.commands.codex_worker._wait_for_decision",
                    return_value="accept",
                ):
                    result = handler(
                        "item/commandExecution/requestApproval",
                        {"item": {"command": "rm -rf /"}},
                    )

                self.assertEqual(result, {"decision": "accept"})
                row = ApprovalRequest.objects.get(instance=instance)
                self.assertEqual(row.method, "item/commandExecution/requestApproval")
                self.assertEqual(row.params, {"item": {"command": "rm -rf /"}})
                # The pk is the link between the SSE event and the
                # ``POST /approval/<id>/`` URL the browser POSTs to.
                methods_to_payload = dict(events)
                self.assertIn("approval/requested", methods_to_payload)
                self.assertIn("approval/resolved", methods_to_payload)
                self.assertEqual(methods_to_payload["approval/requested"]["id"], row.pk)
                self.assertEqual(
                    methods_to_payload["approval/requested"]["method"], row.method
                )
                self.assertEqual(
                    methods_to_payload["approval/resolved"]["decision"], "accept"
                )

    def test_interactive_handler_round_trips_structured_decision(self) -> None:
        instance = self._make_instance()
        events: list[tuple[str, dict[str, Any]]] = []
        payload = {
            "acceptWithExecpolicyAmendment": {
                "execpolicy_amendment": ["just", "test"]
            }
        }

        def _record(method: str, event_payload: Any) -> None:
            assert isinstance(event_payload, dict)
            events.append((method, event_payload))

        handler = _make_approval_handler(
            instance=instance,
            write_event=_record,
            approval_mode="auto_review",
        )

        with patch(
            "hitch.main.management.commands.codex_worker._wait_for_decision",
            return_value=payload,
        ):
            result = handler(
                "item/commandExecution/requestApproval",
                {"item": {"command": "just test"}},
            )

        self.assertEqual(result, {"decision": payload})
        methods_to_payload = dict(events)
        self.assertEqual(
            methods_to_payload["approval/resolved"]["decision"], payload
        )

    def test_handler_creates_user_input_row_and_emits_events(self) -> None:
        """Plan-mode ``request_user_input`` calls use the same durable
        browser handoff shape as approvals, even in ``approve_all`` mode:
        there is no safe response to rubber-stamp because the request asks
        for structured human input."""

        def _recorder(
            events: list[tuple[str, dict[str, Any]]],
        ) -> Callable[[str, Any], None]:
            def _record(method: str, payload: Any) -> None:
                assert isinstance(payload, dict)
                events.append((method, payload))

            return _record

        params = {
            "questions": [
                {
                    "id": "trigger_surface",
                    "header": "Trigger",
                    "question": "How should the loop start?",
                    "options": [{"label": "Management command"}],
                }
            ]
        }
        response = {"answers": {"trigger_surface": {"answers": ["Management command"]}}}
        for approval_mode in ("auto_review", "approve_all"):
            for request_method in (
                "request_user_input",
                "requestUserInput",
                "item/tool/request_user_input",
                "item/tool/requestUserInput",
            ):
                with self.subTest(
                    approval_mode=approval_mode,
                    request_method=request_method,
                ):
                    instance = self._make_instance()
                    events: list[tuple[str, dict[str, Any]]] = []
                    handler = _make_approval_handler(
                        instance=instance,
                        write_event=_recorder(events),
                        approval_mode=approval_mode,
                    )

                    with patch(
                        "hitch.main.management.commands.codex_worker."
                        "_wait_for_user_input_response",
                        return_value=response,
                    ):
                        result = handler(request_method, params)

                    self.assertEqual(result, response)
                    row = UserInputRequest.objects.get(instance=instance)
                    self.assertEqual(row.method, request_method)
                    self.assertEqual(row.params, params)
                    methods_to_payload = dict(events)
                    self.assertIn("input/requested", methods_to_payload)
                    self.assertIn("input/resolved", methods_to_payload)
                    self.assertEqual(
                        methods_to_payload["input/requested"]["id"], row.pk
                    )
                    self.assertEqual(
                        methods_to_payload["input/requested"]["method"], row.method
                    )
                    self.assertEqual(
                        methods_to_payload["input/resolved"]["response"], response
                    )

    def test_wait_for_decision_declines_when_row_deleted(self) -> None:
        # The wait runs on the SDK reader thread: a DoesNotExist escaping it
        # would kill the reader loop and fail the whole turn instead of just
        # this one approval.
        from hitch.main.management.commands.codex_worker import _wait_for_decision

        self.assertEqual(
            _wait_for_decision(987654321), ApprovalRequest.DECISION_DECLINE
        )

    @patch(
        "hitch.main.management.commands.codex_worker._APPROVAL_POLL_INTERVAL", 0.001
    )
    def test_wait_for_decision_normalizes_legacy_recorded_decision(self) -> None:
        """A worker may observe an old-page POST that wrote pre-v2 decision
        strings. Normalize before answering app-server."""
        from hitch.main.management.commands.codex_worker import _wait_for_decision

        approval = ApprovalRequest.objects.create(
            instance=self._make_instance(),
            method="item/commandExecution/requestApproval",
            params={},
            decision="approved",
        )

        self.assertEqual(_wait_for_decision(approval.pk), "accept")

    @patch(
        "hitch.main.management.commands.codex_worker._APPROVAL_POLL_INTERVAL", 0.001
    )
    @patch(
        "hitch.main.management.commands.codex_worker._APPROVAL_WAIT_SECONDS", 0.02
    )
    def test_wait_for_decision_defaults_to_decline_on_timeout(self) -> None:
        """A stuck approval (browser tab closed, user away) must release the
        worker rather than hang the turn forever. The timeout writes
        ``decline`` to the row so the UI doesn't show a perpetually-pending
        prompt after the next page reload."""
        from hitch.main.management.commands.codex_worker import _wait_for_decision

        approval = ApprovalRequest.objects.create(
            instance=self._make_instance(),
            method="item/fileChange/requestApproval",
            params={},
        )

        self.assertEqual(_wait_for_decision(approval.pk), "decline")
        approval.refresh_from_db()
        self.assertEqual(approval.decision, "decline")
        self.assertIsNotNone(approval.decided_at)

    @patch("hitch.main.management.commands.codex_worker._APPROVAL_POLL_INTERVAL", 0.001)
    @patch("hitch.main.management.commands.codex_worker._cancel_requested", True)
    def test_wait_for_decision_declines_on_cancellation(self) -> None:
        """A Stop click sets ``_cancel_requested``; the main stream loop can't
        act on it while blocked awaiting this reply, so the wait itself must
        decline the pending action and return — letting codex unblock and the
        loop interrupt — instead of hanging until a second (SIGKILL) click."""
        from hitch.main.management.commands.codex_worker import _wait_for_decision

        approval = ApprovalRequest.objects.create(
            instance=self._make_instance(),
            method="item/commandExecution/requestApproval",
            params={},
        )

        self.assertEqual(_wait_for_decision(approval.pk), "decline")
        approval.refresh_from_db()
        self.assertEqual(approval.decision, "decline")
        self.assertIsNotNone(approval.decided_at)

    @patch(
        "hitch.main.management.commands.codex_worker._APPROVAL_POLL_INTERVAL", 0.001
    )
    @patch(
        "hitch.main.management.commands.codex_worker._APPROVAL_WAIT_SECONDS", 0.0
    )
    def test_wait_for_decision_honours_user_pick_at_timeout_boundary(self) -> None:
        """When a user click lands in the window between the last empty
        read and the timeout's conditional UPDATE, the UPDATE matches
        zero rows. The handler must round-trip the user's recorded
        decision rather than overwriting it with ``decline`` (which
        would diverge the executed action from the click)."""
        from hitch.main.management.commands.codex_worker import _wait_for_decision

        approval = ApprovalRequest.objects.create(
            instance=self._make_instance(),
            method="item/commandExecution/requestApproval",
            params={},
        )

        # Simulate the race: the user POSTs the decision after the
        # initial values_list() read sees an empty decision but before
        # the timeout UPDATE runs. Patching ``values_list().get`` to
        # return ``""`` once and then handing control to the UPDATE
        # path with the real ``accept`` row already written is what
        # the production race looks like.
        original_values_list = ApprovalRequest.objects.values_list
        call_count = {"n": 0}

        def _values_list(*args: Any, **kwargs: Any) -> Any:
            call_count["n"] += 1
            if call_count["n"] == 1:
                # First read: row is still pending — flip it to
                # ``accept`` *after* we hand the empty value back, so
                # the timeout UPDATE will see ``decision != ""`` and
                # match zero rows.
                qs = original_values_list(*args, **kwargs)

                class _Wrap:
                    def get(self, **q: Any) -> tuple[str, Any]:
                        result: tuple[str, Any] = qs.get(**q)
                        ApprovalRequest.objects.filter(pk=approval.pk).update(
                            decision="accept"
                        )
                        return result

                return _Wrap()
            return original_values_list(*args, **kwargs)

        with patch.object(
            ApprovalRequest.objects, "values_list", side_effect=_values_list
        ):
            self.assertEqual(_wait_for_decision(approval.pk), "accept")
        approval.refresh_from_db()
        self.assertEqual(approval.decision, "accept")

    def test_wait_for_user_input_response_defaults_to_empty_for_missing_row(self) -> None:
        from hitch.main.management.commands.codex_worker import (
            _wait_for_user_input_response,
        )

        self.assertEqual(_wait_for_user_input_response(999_999), {"answers": {}})

    @patch("hitch.main.management.commands.codex_worker._APPROVAL_WAIT_SECONDS", 0.0)
    def test_user_question_waits_past_approval_timeout_for_browser_answer(self) -> None:
        instance = self._make_instance()
        response = {"answers": {"surface": {"answers": ["Session status"]}}}
        events: list[str] = []

        def record(method: str, payload: Any) -> None:
            events.append(method)

        def answer(_interval: float) -> None:
            row = UserInputRequest.objects.get(instance=instance)
            self.assertIsNone(row.response)
            self.assertIsNone(row.responded_at)
            self.assertEqual(events, ["input/requested"])
            result = self.client.post(
                f"/input/{row.pk}/",
                data={"answers": json.dumps(response["answers"])},
            )
            self.assertEqual(result.status_code, 200)

        handler = _make_approval_handler(
            instance=instance, write_event=record, approval_mode="approve_all",
        )
        with patch("hitch.main.management.commands.codex_worker.time.sleep", side_effect=answer) as sleep:
            self.assertEqual(handler("item/tool/requestUserInput", {
                "questions": [{"id": "surface", "question": "Which information has looked wrong?"}],
            }), response)
        sleep.assert_called_once()
        self.assertEqual(events, ["input/requested", "input/resolved"])

    @patch("hitch.main.management.commands.codex_worker._cancel_requested", True)
    def test_wait_for_user_input_response_cancellation_preserves_answer(self) -> None:
        from hitch.main.management.commands.codex_worker import _wait_for_user_input_response

        for response in (None, {"answers": {"scope": {"answers": ["UI"]}}}):
            with self.subTest(response=response):
                input_request = UserInputRequest.objects.create(
                    instance=self._make_instance(),
                    method="request_user_input",
                    params={},
                    response=response,
                )
                expected = response if response is not None else {"answers": {}}
                self.assertEqual(_wait_for_user_input_response(input_request.pk), expected)
                input_request.refresh_from_db()
                self.assertEqual(input_request.response, expected)
                if response is None:
                    self.assertIsNotNone(input_request.responded_at)


class WorkerCancellationTests(TestCase):
    """The worker's control paths: SIGTERM interrupt and SIGUSR1 steer.

    The stop endpoint signals the worker with SIGTERM; the worker turns that
    into the SDK's ``turn.interrupt()`` without waiting for another stream
    event. Active composer submissions append steer payloads to the worker's
    control file and nudge it with SIGUSR1; the worker control forwarder drains
    those payloads and calls ``turn.steer(...)``.
    """

    @override
    def setUp(self) -> None:
        # Module-level control state persists across tests; reset to a known
        # state so previous tests don't bleed into this one.
        codex_worker_module._cancel_requested = False
        codex_worker_module._steer_wakeup = None

    @override
    def tearDown(self) -> None:
        codex_worker_module._cancel_requested = False
        codex_worker_module._steer_wakeup = None

    def _make_instance(self, raw: str | Path) -> CodexInstance:
        return CodexInstance.objects.create(
            pid=4321,
            thread_id="t",
            cwd="/r",
            events_path=str(Path(raw) / "events.jsonl"),
            status=CodexInstance.STATUS_RUNNING,
        )

    def test_sigterm_handler_sets_flag(self) -> None:
        self.assertFalse(codex_worker_module._cancel_requested)
        codex_worker_module._on_sigterm(15, None)
        self.assertTrue(codex_worker_module._cancel_requested)

    def test_actual_sigterm_preserves_submission_correlation(self) -> None:
        script = """
import os
import signal
import threading
import django

django.setup()
from hitch.main.management.commands import codex_worker as worker

worker._cancel_requested = False
signal.signal(signal.SIGTERM, worker._on_sigterm)
submission = worker._TurnSubmission("thread-1", "client-1")
delivery = threading.Timer(
    0.05,
    lambda: os.kill(os.getpid(), signal.SIGTERM),
)
acceptance = threading.Timer(
    0.1,
    lambda: submission.bind("execution-1"),
)
delivery.start()
acceptance.start()
if submission.wait() != "execution-1":
    raise AssertionError("SIGTERM changed submission ownership")
delivery.join()
acceptance.join()
"""

        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            check=False,
            env=os.environ.copy(),
            text=True,
            timeout=5,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_sigusr1_handler_wakes_control_forwarder(self) -> None:
        wakeup = threading.Event()
        codex_worker_module._steer_wakeup = wakeup

        self.assertFalse(wakeup.is_set())
        codex_worker_module._on_sigusr1(signal.SIGUSR1, None)
        self.assertTrue(wakeup.is_set())

    def test_interrupt_forwarder_fires_while_turn_stream_is_silent(self) -> None:
        turn = MagicMock()
        interrupted = threading.Event()
        turn.interrupt.side_effect = interrupted.set
        forwarder = codex_worker_module._start_interrupt_forwarder(turn)
        try:
            codex_worker_module._on_sigterm(signal.SIGTERM, None)
            self.assertTrue(interrupted.wait(timeout=1))
        finally:
            codex_worker_module._stop_interrupt_forwarder(forwarder)

        turn.interrupt.assert_called_once_with()

    def test_drain_steer_requests_consumes_complete_jsonl_only(self) -> None:
        turn = MagicMock()
        with tempfile.TemporaryDirectory() as raw:
            control_path = Path(raw) / "worker.control.jsonl"
            control_path.write_bytes(
                b'{"op":"steer","input":"also run tests"}\n'
                b'{"op":"ignore","input":"ignored"}\n'
                b'{"op":"steer","input":"wait for newline"}'
            )

            offset = codex_worker_module._drain_steer_requests(
                turn,
                instance=self._make_instance(raw),
                control_path=control_path,
                control_offset=0,
            )

            turn.steer.assert_called_once()
            self.assertEqual(turn.steer.call_args.args[0].text, "also run tests")
            self.assertLess(offset, control_path.stat().st_size)

            with control_path.open("ab") as fh:
                fh.write(b"\n")
            offset = codex_worker_module._drain_steer_requests(
                turn,
                instance=self._make_instance(raw),
                control_path=control_path,
                control_offset=offset,
            )

            self.assertEqual(turn.steer.call_count, 2)
            self.assertEqual(turn.steer.call_args.args[0].text, "wait for newline")
            self.assertEqual(offset, control_path.stat().st_size)

    def test_drain_steer_requests_ignores_malformed_json(self) -> None:
        turn = MagicMock()
        with tempfile.TemporaryDirectory() as raw:
            control_path = Path(raw) / "worker.control.jsonl"
            control_path.write_bytes(
                b"{not-json}\n"
                b'{"op":"steer","input":"valid after malformed"}\n'
            )

            offset = codex_worker_module._drain_steer_requests(
                turn,
                instance=self._make_instance(raw),
                control_path=control_path,
                control_offset=0,
            )
            expected_size = control_path.stat().st_size

        self.assertEqual(offset, expected_size)
        turn.steer.assert_called_once()
        self.assertEqual(
            turn.steer.call_args.args[0].text,
            "valid after malformed",
        )

    def test_drain_steer_requests_discards_failed_image_steer(self) -> None:
        turn = MagicMock()
        turn.steer.side_effect = RuntimeError("rejected")
        with (
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_EVENTS_DIR=Path(raw)),
        ):
                image_path = codex_pool.input_attachments_dir() / "steer" / "1.png"
                image_path.parent.mkdir(parents=True)
                image_path.write_bytes(b"image")
                instance = self._make_instance(raw)
                instance.input_attachment_paths = [str(image_path)]
                instance.save(update_fields=["input_attachment_paths"])
                control_path = Path(raw) / "worker.control.jsonl"
                control_path.write_text(
                    json.dumps(
                        {
                            "op": "steer",
                            "input": "use this",
                            "inputImagePaths": [str(image_path)],
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )

                offset = codex_worker_module._drain_steer_requests(
                    turn,
                    instance=instance,
                    control_path=control_path,
                    control_offset=0,
                )

                self.assertEqual(offset, control_path.stat().st_size)
                self.assertFalse(image_path.exists())
                instance.refresh_from_db()
                self.assertEqual(instance.input_attachment_paths, [])

    def test_drain_steer_requests_acks_delivery_outcomes(self) -> None:
        # ``steer_instance`` waits on these acks to distinguish a delivered
        # steer from one the SDK rejected (turn already finished), so both
        # outcomes must be recorded against the request id.
        turn = MagicMock()
        turn.steer.side_effect = [None, RuntimeError("turn finished")]
        with tempfile.TemporaryDirectory() as raw:
            control_path = Path(raw) / "worker.control.jsonl"
            control_path.write_text(
                json.dumps({"op": "steer", "id": "ok-1", "input": "first"})
                + "\n"
                + json.dumps({"op": "steer", "id": "late-2", "input": "second"})
                + "\n",
                encoding="utf-8",
            )

            codex_worker_module._drain_steer_requests(
                turn,
                instance=self._make_instance(raw),
                control_path=control_path,
                control_offset=0,
            )

            records = [
                json.loads(line)
                for line in control_path.read_text(encoding="utf-8").splitlines()
            ]
        acks = [record for record in records if record.get("op") == "steer_ack"]
        self.assertEqual(
            acks,
            [
                {"op": "steer_ack", "id": "ok-1", "delivered": True},
                {"op": "steer_ack", "id": "late-2", "delivered": False},
            ],
        )

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_interrupt_forwarder_stops_when_steer_startup_fails(
        self, mock_codex: MagicMock
    ) -> None:
        turn = MagicMock(id="turn-1")
        codex_ctx = mock_codex.return_value.__enter__.return_value
        codex_ctx.thread_resume.return_value = SimpleNamespace(
            turn=lambda _input: turn
        )

        with tempfile.TemporaryDirectory() as raw:
            instance = self._make_instance(raw)
            with (
                patch.object(
                    codex_worker_module,
                    "_start_steer_control_forwarder",
                    side_effect=RuntimeError("steer startup failed"),
                ),
                patch.object(
                    codex_worker_module,
                    "_stop_interrupt_forwarder",
                    wraps=codex_worker_module._stop_interrupt_forwarder,
                ) as stop_interrupt,
                self.assertRaisesRegex(RuntimeError, "steer startup failed"),
            ):
                call_command("codex_worker", "--instance-id", str(instance.pk))

        stop_interrupt.assert_called_once()

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_queued_steer_file_drained_after_turn_handle_exists(
        self, mock_codex: MagicMock
    ) -> None:
        completion = _completed_event("turn-1", TurnStatus.completed)
        captured: dict[str, Any] = {}

        def thread_resume_side_effect(*_args: object, **_kwargs: object) -> object:
            turn_mock = MagicMock()
            turn_mock.id = "turn-1"
            turn_mock.stream.return_value = iter([completion])
            captured["turn"] = turn_mock
            return SimpleNamespace(turn=lambda _input: turn_mock)

        codex_ctx = mock_codex.return_value.__enter__.return_value
        codex_ctx.thread_resume.side_effect = thread_resume_side_effect

        with tempfile.TemporaryDirectory() as raw:
            instance = CodexInstance.objects.create(
                pid=12345,
                thread_id="thread-1",
                cwd="/repo",
                prompt="hi",
                events_path=str(Path(raw) / "events.jsonl"),
                status=CodexInstance.STATUS_STARTING,
            )
            codex_pool.control_path_for(instance).write_text(
                json.dumps({"op": "steer", "input": "also check docs"}) + "\n",
                encoding="utf-8",
            )

            call_command("codex_worker", "--instance-id", str(instance.pk))

        captured["turn"].steer.assert_called_once()
        self.assertEqual(captured["turn"].steer.call_args.args[0].text, "also check docs")

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_interrupt_called_exactly_once_when_flag_stays_set(
        self, mock_codex: MagicMock
    ) -> None:
        # If multiple SIGTERMs arrive (or the flag was never cleared),
        # the loop must not re-send ``turn.interrupt()`` on every event.
        # The escalation lever is SIGKILL via a fresh click, not
        # spamming the SDK with cancellation requests.
        events = [
            SimpleNamespace(
                method="item/agentMessage/delta",
                payload=_FakePayload(detail="a"),
            ),
            SimpleNamespace(
                method="item/agentMessage/delta",
                payload=_FakePayload(detail="b"),
            ),
            _completed_event("turn-1", TurnStatus.completed),
        ]

        # Set the flag before the worker starts so it observes on the
        # initial pre-loop check; then more events arrive — interrupt
        # must not be re-called on each.
        codex_worker_module._cancel_requested = True

        captured: dict[str, Any] = {}

        def thread_resume_side_effect(*_args: object, **_kwargs: object) -> object:
            turn_mock = MagicMock()
            turn_mock.id = "turn-1"
            turn_mock.stream.return_value = iter(events)
            captured["turn"] = turn_mock
            return SimpleNamespace(turn=lambda _input: turn_mock)

        codex_ctx = mock_codex.return_value.__enter__.return_value
        codex_ctx.thread_resume.side_effect = thread_resume_side_effect

        with tempfile.TemporaryDirectory() as raw:
            instance = CodexInstance.objects.create(
                pid=12345,
                thread_id="thread-1",
                cwd="/repo",
                prompt="hi",
                events_path=str(Path(raw) / "events.jsonl"),
                status=CodexInstance.STATUS_STARTING,
            )
            call_command("codex_worker", "--instance-id", str(instance.pk))

        captured["turn"].interrupt.assert_called_once_with()

    @patch("hitch.main.management.commands.codex_worker.Codex")
    def test_no_interrupt_when_flag_never_set(
        self, mock_codex: MagicMock
    ) -> None:
        # Sanity check: the normal turn flow doesn't call interrupt.
        completion = _completed_event("turn-1", TurnStatus.completed)

        captured: dict[str, Any] = {}

        def thread_resume_side_effect(*_args: object, **_kwargs: object) -> object:
            turn_mock = MagicMock()
            turn_mock.id = "turn-1"
            turn_mock.stream.return_value = iter([completion])
            captured["turn"] = turn_mock
            return SimpleNamespace(turn=lambda _input: turn_mock)

        codex_ctx = mock_codex.return_value.__enter__.return_value
        codex_ctx.thread_resume.side_effect = thread_resume_side_effect

        with tempfile.TemporaryDirectory() as raw:
            instance = CodexInstance.objects.create(
                pid=12345,
                thread_id="thread-1",
                cwd="/repo",
                prompt="hi",
                events_path=str(Path(raw) / "events.jsonl"),
                status=CodexInstance.STATUS_STARTING,
            )
            call_command("codex_worker", "--instance-id", str(instance.pk))

        captured["turn"].interrupt.assert_not_called()


# A pid we know exists (this Python process). Tests that need it to represent
# a Codex worker patch ``worker_is_alive`` because worker liveness now verifies
# process identity, not just pid existence.
_LIVE_PID = os.getpid()


def _make_streaming_instance(
    events_path: str,
    *,
    thread_id: str = "thread-1",
    status: str = CodexInstance.STATUS_RUNNING,
    prompt: str = "do work",
    pid: int = 0,
) -> CodexInstance:
    return CodexInstance.objects.create(
        pid=pid,
        thread_id=thread_id,
        cwd="/repo",
        prompt=prompt,
        events_path=events_path,
        status=status,
    )


class StreamForInstanceTests(TestCase):
    """The SSE generator that re-emits a worker's JSONL events file frame-by-
    frame. Pairs with ``streaming.stream_for_instance`` / ``empty_stream``.
    """

    @patch("hitch.main.runtime.streaming.LONG_REQUEST_SLOTS")
    def test_active_stream_capacity_reconnects_without_consuming_source(
        self, slots: MagicMock
    ) -> None:
        slots.acquire.return_value = False
        source = MagicMock()

        frames = list(streaming.capacity_limited_stream(source))

        self.assertTrue(frames[-1].startswith(b"event: reconnect"))
        source.__next__.assert_not_called()
        slots.release.assert_not_called()

    @patch("hitch.main.runtime.streaming.LONG_REQUEST_SLOTS")
    def test_active_stream_capacity_releases_slot(self, slots: MagicMock) -> None:
        slots.acquire.return_value = True

        frames = list(streaming.capacity_limited_stream(iter([b"frame"])))

        self.assertEqual(frames, [b"frame"])
        slots.release.assert_called_once_with()

    def test_initial_backlog_keeps_only_latest_diff_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = str(Path(raw) / "events.jsonl")
            with open(events_path, "w", encoding="utf-8") as fh:
                for diff in ("old diff", "current diff"):
                    fh.write(
                        json.dumps(
                            {
                                "method": "turn/diff/updated",
                                "payload": {"diff": diff},
                            }
                        )
                        + "\n"
                    )

            instance = _make_streaming_instance(
                events_path, status=CodexInstance.STATUS_COMPLETED
            )
            frames = list(streaming.stream_for_instance(instance))

        body = b"".join(frames)
        self.assertNotIn(b"old diff", body)
        self.assertIn(b"current diff", body)

    def test_initial_backlog_preserves_partial_agent_deltas(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = str(Path(raw) / "events.jsonl")
            with open(events_path, "w", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "method": "item/started",
                            "payload": {
                                "item": {
                                    "id": "msg-1",
                                    "text": "",
                                    "type": "agentMessage",
                                }
                            },
                        }
                    )
                    + "\n"
                )
                fh.write(
                    json.dumps(
                        {
                            "method": "item/agentMessage/delta",
                            "payload": {"itemId": "msg-1", "delta": "Hel"},
                        }
                    )
                    + "\n"
                )
                fh.write(
                    json.dumps(
                        {
                            "method": "item/agentMessage/delta",
                            "payload": {"itemId": "msg-1", "delta": "lo"},
                        }
                    )
                    + "\n"
                )

            instance = _make_streaming_instance(
                events_path, status=CodexInstance.STATUS_COMPLETED
            )
            frames = list(streaming.stream_for_instance(instance))

        body = b"".join(frames)
        self.assertIn(b"item/started", body)
        self.assertIn(b'"delta": "Hel"', body)
        self.assertIn(b'"delta": "lo"', body)
        self.assertNotIn(b'"text":"Hello"', body)

    def test_initial_backlog_skips_completed_reasoning_deltas(self) -> None:
        events = [
            {
                "method": "item/started",
                "payload": {
                    "item": {
                        "id": "reasoning-1",
                        "summary": [],
                        "content": [],
                        "type": "reasoning",
                    }
                },
            },
            {
                "method": "item/reasoning/summaryTextDelta",
                "payload": {
                    "itemId": "reasoning-1",
                    "summaryIndex": 0,
                    "delta": "Checking ",
                },
            },
            {
                "method": "item/reasoning/textDelta",
                "payload": {
                    "itemId": "reasoning-1",
                    "contentIndex": 0,
                    "delta": "the implementation",
                },
            },
            {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "id": "reasoning-1",
                        "summary": ["Checking the implementation"],
                        "content": ["The final reasoning content"],
                        "type": "reasoning",
                    }
                },
            },
        ]
        with tempfile.TemporaryDirectory() as raw:
            events_path = str(Path(raw) / "events.jsonl")
            with open(events_path, "w", encoding="utf-8") as fh:
                fh.writelines(json.dumps(event) + "\n" for event in events)

            instance = _make_streaming_instance(
                events_path, status=CodexInstance.STATUS_COMPLETED
            )
            frames = list(streaming.stream_for_instance(instance))

        body = b"".join(frames)
        self.assertNotIn(b"item/started", body)
        self.assertNotIn(b"item/reasoning/summaryTextDelta", body)
        self.assertNotIn(b"item/reasoning/textDelta", body)
        self.assertIn(b"item/completed", body)
        self.assertIn(b"Checking the implementation", body)

    def test_warning_replay_keeps_item_starts_but_compacts_text(self) -> None:
        for warning in ("error", "model/safetyBuffering/updated"):
            with self.subTest(warning=warning), tempfile.TemporaryDirectory() as raw:
                events_path = str(Path(raw) / "events.jsonl")
                item = {"id": "reply", "type": "agentMessage", "text": "Done"}
                events = [
                    {"method": warning, "payload": {"turnId": "turn"}},
                    {"method": "item/started", "payload": {"item": item}},
                    {"method": "item/agentMessage/delta", "payload": {"itemId": "reply", "delta": "Done"}},
                    {"method": "item/completed", "payload": {"item": item}},
                ]
                Path(events_path).write_text("".join(json.dumps(event) + "\n" for event in events))
                instance = _make_streaming_instance(events_path, status=CodexInstance.STATUS_COMPLETED)
                body = b"".join(streaming.stream_for_instance(instance))
                self.assertLess(body.index(warning.encode()), body.index(b"item/started"))
                self.assertLess(body.index(b"item/started"), body.index(b"item/completed"))
                self.assertNotIn(b"item/agentMessage/delta", body)

    def test_initial_backlog_skips_only_method_output_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            events_path = str(Path(raw) / "events.jsonl")
            with open(events_path, "w", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "method": "item/started",
                            "payload": {
                                "item": {
                                    "id": "cmd-1",
                                    "command": "rg outputDelta",
                                    "status": "inProgress",
                                    "type": "commandExecution",
                                }
                            },
                        }
                    )
                    + "\n"
                )
                fh.write(
                    json.dumps(
                        {
                            "method": "item/commandExecution/outputDelta",
                            "payload": {"itemId": "cmd-1", "delta": "ignored\n"},
                        }
                    )
                    + "\n"
                )
                fh.write(
                    json.dumps(
                        {
                            "method": "item/completed",
                            "payload": {
                                "item": {
                                    "id": "cmd-1",
                                    "command": "rg outputDelta",
                                    "status": "completed",
                                    "type": "commandExecution",
                                }
                            },
                        }
                    )
                    + "\n"
                )

            instance = _make_streaming_instance(
                events_path, status=CodexInstance.STATUS_COMPLETED
            )
            frames = list(streaming.stream_for_instance(instance))

        body = b"".join(frames)
        self.assertIn(b"item/started", body)
        self.assertIn(b"item/completed", body)
        self.assertIn(b"rg outputDelta", body)
        self.assertNotIn(b"item/commandExecution/outputDelta", body)
        self.assertNotIn(b"ignored", body)


    def test_compact_token_count_formatter(self) -> None:
        self.assertEqual(formatting.format_token_count(-1), "0")
        self.assertEqual(formatting.format_token_count(999), "999")
        self.assertEqual(formatting.format_token_count(1200), "1.2K")
        self.assertEqual(formatting.format_token_count(1250), "1.3K")
        self.assertEqual(formatting.format_token_count(10_500), "11K")
        self.assertEqual(formatting.format_token_count(999_950), "1M")
        self.assertEqual(formatting.format_token_count(1_500_000), "1.5M")
        self.assertEqual(formatting.format_token_count(13_000_000), "13M")
        self.assertEqual(formatting.format_token_count(1_000_000_000), "1B")

    @patch("hitch.main.runtime.streaming._POLL_INTERVAL", 0.01)
    def test_missing_events_file_with_dead_worker_ends_promptly(self) -> None:
        # If the events file never appears but the worker process is also
        # gone, the tailer must bail rather than wait the full appearance
        # timeout. ``pid=99999999`` is well above the kernel's pid_max so
        # ``os.kill(pid, 0)`` raises ProcessLookupError → is_alive False.
        with tempfile.TemporaryDirectory() as raw:
            events_path = str(Path(raw) / "never-created.jsonl")
            instance = _make_streaming_instance(
                events_path, status=CodexInstance.STATUS_RUNNING, pid=99999999
            )
            frames = list(streaming.stream_for_instance(instance))

        self.assertTrue(frames[-1].startswith(b"event: end"))
        self.assertNotIn(b'"missing"', frames[-1])

    @patch("hitch.main.runtime.streaming._POLL_INTERVAL", 0.001)
    @patch("hitch.main.runtime.streaming._HEARTBEAT_INTERVAL", 0.0)
    @patch("hitch.main.runtime.streaming._FILE_APPEAR_TIMEOUT", 0.02)
    @patch("hitch.main.runtime.streaming.codex_pool.worker_is_alive", return_value=True)
    def test_heartbeat_yielded_while_waiting_for_events_file(
        self, _mock_worker_alive: MagicMock
    ) -> None:
        # The pre-file-open wait loop also has to refresh the heartbeat so
        # the page's connection indicator stays green during a worker's
        # startup latency, not just once the file is being tailed.
        instance = _make_streaming_instance(
            "/tmp/hitch-test-startup-heartbeat.jsonl",
            status=CodexInstance.STATUS_RUNNING,
            pid=_LIVE_PID,
        )
        frames = list(streaming.stream_for_instance(instance))
        heartbeats = [f for f in frames if f.startswith(b"event: heartbeat")]
        # One initial heartbeat plus at least one from the appearance wait.
        self.assertGreaterEqual(len(heartbeats), 2)
        for frame in heartbeats:
            self.assertIn(b'"working": true', frame)
        self.assertIn(b'"missing"', frames[-1])

    @patch("hitch.main.runtime.streaming._POLL_INTERVAL", 0.005)
    @patch("hitch.main.runtime.streaming._MAX_STREAM_SECONDS", 0.001)
    @patch("hitch.main.runtime.streaming.codex_pool.worker_is_alive", return_value=True)
    def test_read_loop_hits_stream_timeout(
        self, _mock_worker_alive: MagicMock
    ) -> None:
        # A live worker that goes silent for longer than the per-stream cap
        # must release the request thread; the browser's EventSource will
        # reconnect if the user is still on the page.
        with tempfile.TemporaryDirectory() as raw:
            events_path = str(Path(raw) / "events.jsonl")
            Path(events_path).touch()
            instance = _make_streaming_instance(
                events_path, status=CodexInstance.STATUS_RUNNING, pid=_LIVE_PID
            )
            frames = list(streaming.stream_for_instance(instance))
        self.assertIn(b'"timeout"', frames[-1])

    @patch("hitch.main.runtime.streaming._POLL_INTERVAL", 0.001)
    @patch("hitch.main.runtime.streaming._HEARTBEAT_INTERVAL", 0.0)
    def test_heartbeat_yielded_while_worker_is_idle(self) -> None:
        # Idle SSE connections get periodic heartbeat events so the page's
        # connection indicator can refresh and the channel stays open past
        # idle proxies. Force _is_done False on the first poll and True on
        # the second so we observe at least one heartbeat frame past the
        # initial one before the stream finishes cleanly.
        with tempfile.TemporaryDirectory() as raw:
            events_path = str(Path(raw) / "events.jsonl")
            Path(events_path).touch()
            instance = _make_streaming_instance(
                events_path, status=CodexInstance.STATUS_RUNNING, pid=_LIVE_PID
            )

            done_calls = [0]

            def fake_is_done(_pk: int) -> bool:
                done_calls[0] += 1
                return done_calls[0] >= 2

            with patch("hitch.main.runtime.streaming._is_done", side_effect=fake_is_done):
                frames = list(streaming.stream_for_instance(instance))

        heartbeats = [f for f in frames if f.startswith(b"event: heartbeat")]
        # One initial heartbeat plus at least one from the idle poll loop.
        self.assertGreaterEqual(len(heartbeats), 2)
        for frame in heartbeats:
            self.assertIn(b'"working": true', frame)
        self.assertTrue(frames[-1].startswith(b"event: end"))

    def test_late_flush_after_status_flip_is_picked_up(self) -> None:
        # The worker's status transition and its final file write are not
        # atomic: a turn/completed event can land on disk *after* the row
        # already shows COMPLETED. The post-done re-read catches that line.
        fake_file = MagicMock()
        fake_file.__enter__.return_value = fake_file
        fake_file.__exit__.return_value = False
        fake_file.read.side_effect = [
            b"",
            (json.dumps({"method": "turn/completed", "payload": {}}) + "\n").encode("utf-8"),
            b"",
        ]

        instance = _make_streaming_instance(
            "/tmp/hitch-test-late.jsonl", status=CodexInstance.STATUS_COMPLETED
        )

        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(Path, "open", return_value=fake_file),
        ):
            frames = list(streaming.stream_for_instance(instance))

        data_frames = [f for f in frames if f.startswith(b"data: ")]
        self.assertEqual(len(data_frames), 1)
        self.assertIn(b"turn/completed", data_frames[0])

    def test_is_done_treats_missing_instance_as_terminal(self) -> None:
        # A row deleted out from under the tailer (cleanup race) ends the
        # stream rather than crashing the generator with DoesNotExist.
        self.assertTrue(streaming._is_done(99999999))

    def test_current_status_returns_unknown_for_missing_instance(self) -> None:
        # Symmetric to _is_done: the end-frame status falls back to a
        # stable sentinel when the row is gone.
        self.assertEqual(streaming._current_status(99999999), "unknown")

    @patch("hitch.main.runtime.streaming._POLL_INTERVAL", 0.01)
    def test_running_instance_with_dead_pid_terminates(self) -> None:
        # The events file exists but the worker died before flipping its
        # status; ``is_alive`` short-circuits the otherwise-infinite read.
        with tempfile.TemporaryDirectory() as raw:
            events_path = str(Path(raw) / "events.jsonl")
            with open(events_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"method": "item/started", "payload": {}}) + "\n")

            instance = _make_streaming_instance(
                events_path, status=CodexInstance.STATUS_RUNNING, pid=99999999
            )
            frames = list(streaming.stream_for_instance(instance))

        data_frames = [f for f in frames if f.startswith(b"data: ")]
        self.assertEqual(len(data_frames), 1)
        self.assertTrue(frames[-1].startswith(b"event: end"))
        self.assertIn(b'"failed"', frames[-1])
        instance.refresh_from_db()
        self.assertEqual(instance.status, CodexInstance.STATUS_FAILED)
