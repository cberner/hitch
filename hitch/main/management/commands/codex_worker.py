"""Detached worker that runs one Codex turn and streams events to disk.

Invoked by ``codex_pool._launch_worker_process`` as a fresh-session Django
``manage.py`` subprocess. The lifecycle is:

  1. Mark the CodexInstance as ``running`` and open its JSONL events file
     for line-buffered append.
  2. Start a Codex app-server, resume the thread by id, and submit ``prompt``
     as a single turn.
  3. Stream every notification produced by that turn into the events file.
  4. On success mark the row ``completed``; on any exception mark ``failed``
     and write the exception message to ``error``.

The events file plus the status transitions on the row are the primary output;
the parent also redirects stderr to a durable per-worker log for crash
forensics.

Browser handoffs create durable rows and synthetic SSE events. Questions wait
on independent handlers so the SDK can keep receiving progress and additional
questions. Only Codex decides whether an unanswered question blocks generation.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import json
import logging
import os
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import IO, Any, Protocol, TypedDict, cast, override

from django.conf import settings
from django.core.management.base import BaseCommand, CommandParser
from django.utils import timezone
from openai_codex import (
    ApprovalMode,
    Input,
    LocalImageInput,
    Sandbox,
    TextInput,
    Thread,
    TransportClosedError,
    TurnHandle,
)
from openai_codex._message_router import MessageRouter, _TurnSubscription
from openai_codex.api import Codex as CodexApi
from openai_codex.generated.v2_all import (
    ApprovalsReviewer,
    AskForApproval,
    AskForApprovalValue,
    CollaborationMode,
    DangerFullAccessSandboxPolicy,
    ErrorNotification,
    LocalImageUserInput,
    ModeKind,
    ReadOnlySandboxPolicy,
    ReasoningEffort,
    SandboxPolicy,
    TextUserInput,
    Turn,
    TurnCompletedNotification,
    TurnError,
    TurnStartParams,
    TurnStatus,
    TurnSteerResponse,
    UserInput,
    WorkspaceWriteSandboxPolicy,
)
from openai_codex.generated.v2_all import (
    Settings as CodexModeSettings,
)
from openai_codex.models import JsonObject, Notification
from pydantic import BaseModel

from hitch.main import swarm
from hitch.main.models import ApprovalRequest, CodexInstance, SessionMetadata, SessionPullRequest, UserInputRequest
from hitch.main.runtime import disk_cleanup
from hitch.main.runtime.app_server_pool import open_codex_resumed
from hitch.main.runtime.codex_events import (
    GOAL_METHODS,
    TASK_PLAN_UPDATED_METHOD,
    TURN_DIFF_UPDATED_METHOD,
    cache_pane_event,
    recent_oom_retries,
)
from hitch.main.runtime.codex_pool import (
    WorkerSqliteHome,
    _record_session_activity,
    acquire_worker_sqlite_home,
    app_server_config,
    cleanup_requested_input_images_for,
    codex_home_dir,
    control_path_for,
    discard_input_attachment_paths,
    prune_worker_logs_db,
    resolve_dangling_requests_for_instance,
    worker_log_io_enabled,
)
from hitch.main.runtime.codex_tools import (
    ToolContext,
    handle_dynamic_tool_call,
    is_dynamic_tool_call,
)
from hitch.main.runtime.mcp_approval import (
    MCP_ELICITATION_METHOD,
    elicitation_response,
    is_tool_confirmation,
)
from hitch.main.runtime.question_transport import QuestionClient, is_user_input_request
from hitch.main.runtime.question_transport import QuestionCodex as Codex
from hitch.main.runtime.systemd_isolation import worker_oom_context
from hitch.main.runtime.turn_errors import CapacityFailureTracker
from hitch.main.sessions.agent_tasks import SWARM_AGENT_KINDS, async_watch_tool, initial_message_id
from hitch.main.sessions.hitch_instructions import combined_developer_instructions
from hitch.main.sessions.session_images import render_shared_images
from hitch.main.sessions.session_settings import _PLAN_MODE_REASONING_EFFORT
from hitch.main.sessions.user_input import wire_user_input_response as _wire_user_input_response

logger = logging.getLogger(__name__)

# JSON-RPC method names the SDK invokes on the client transport when codex's
# auto-reviewer escalates an action. Custom user-reviewer worker modes also
# route through these methods, so the same handler covers both interactive
# and rubber-stamp policies.
_APPROVAL_METHODS = frozenset(
    {
        "item/commandExecution/requestApproval",
        "item/fileChange/requestApproval",
    }
)
# How long the worker waits on a single approval before defaulting to
# ``decline``. 30 minutes leaves plenty of slack for a user who stepped
# away without holding a worker forever; ``decline`` is the safer
# no-answer fallback because the agent keeps running but the
# specific action is refused.
_APPROVAL_WAIT_SECONDS = 60 * 30

# Cadence at which the approval handler polls the row for a recorded
# decision. Short enough that a click feels immediate; long enough not to
# pin a CPU per pending approval.
_APPROVAL_POLL_INTERVAL = 0.2

# Cadence for the steer control thread's fallback poll. SIGUSR1 sets its
# wakeup event for prompt delivery; the poll catches queued payloads from
# STARTING-state races where the request process intentionally skipped signal.
_STEER_CONTROL_POLL_INTERVAL = 0.2

# Custom approval mode names not in ``ApprovalMode``. The SDK enum exposes
# only ``auto_review`` and ``deny_all``; these are wired through by
# bypassing ``thread.turn(approval_mode=)`` and posting an on-request
# policy with ``ApprovalsReviewer.user`` so every escalation reaches the
# client transport.
_PROMPT_USER = "prompt_user"
_APPROVE_ALL = "approve_all"
_DENY_ALL = "deny_all"
_USER_REVIEWER_APPROVAL_MODES = frozenset({_PROMPT_USER, _APPROVE_ALL})
_CANCELLATION_POLL_INTERVAL = 0.1
_OOM_RETRY_LIMIT = 2
_OOM_MESSAGE_WINDOW = 10
_CAPACITY_RETRY_INITIAL_SECONDS = 60
_CAPACITY_RETRY_MAX_SECONDS = 30 * 60
_CAPACITY_RETRY_PROMPT = (
    "Continue the interrupted task from where you stopped. "
    "The previous turn ended because the model was temporarily at capacity."
)

# Set by the SIGTERM handler so the turn-control paths know to call
# ``turn.interrupt()``. Plain module-level bool is fine — CPython makes
# single-attribute reads/writes atomic, and the signal handler is intentionally
# minimal (it must not make a blocking JSON-RPC call itself).
_cancel_requested = False

# Set by the active turn so the SIGUSR1 handler can wake the control-file
# forwarder without doing blocking JSON-RPC work from inside the handler.
_steer_wakeup: threading.Event | None = None


def _worker_log(instance_id: int, message: str) -> None:
    if not _worker_stderr_logging_enabled():
        return
    with contextlib.suppress(Exception):
        print(
            f"{timezone.now().isoformat()} codex_worker[{os.getpid()}] "
            f"instance={instance_id} {message}",
            file=sys.stderr,
            flush=True,
        )


def _worker_stderr_logging_enabled() -> bool:
    return worker_log_io_enabled()


def _worker_log_exception(exc: BaseException) -> None:
    if not _worker_stderr_logging_enabled():
        return
    with contextlib.suppress(Exception):
        traceback.print_exception(
            type(exc),
            exc,
            exc.__traceback__,
            file=sys.stderr,
        )


def _on_sigterm(_signum: int, _frame: Any) -> None:
    """Mark the active turn for graceful cancellation.

    Defers the actual SDK ``turn.interrupt()`` call to normal Python threads so
    we don't issue a blocking JSON-RPC request from inside a signal handler.
    The Django stop endpoint sends SIGTERM here; a follow-up click escalates to
    SIGKILL, which has no Python-level handler and tears the worker down
    immediately.
    """
    global _cancel_requested
    _cancel_requested = True


def _on_sigusr1(_signum: int, _frame: Any) -> None:
    """Mark the active turn for a control-file drain."""
    if _steer_wakeup is not None:
        _steer_wakeup.set()

# Map the cookie/CLI policy strings onto factories for the discriminated
# SandboxPolicy variants the SDK expects. Lookup misses (unknown / stale
# value) are treated as "no override" by ``_build_sandbox_policy``.
_SANDBOX_POLICY_BUILDERS: dict[str, Callable[[], SandboxPolicy]] = {
    "readOnly": lambda: SandboxPolicy(root=ReadOnlySandboxPolicy(type="readOnly")),
    "workspaceWrite": lambda: SandboxPolicy(
        root=WorkspaceWriteSandboxPolicy(type="workspaceWrite")
    ),
    "dangerFullAccess": lambda: SandboxPolicy(
        root=DangerFullAccessSandboxPolicy(type="dangerFullAccess")
    ),
}


class Command(BaseCommand):
    help = "Run one Codex turn for an existing CodexInstance and stream events to disk."

    @override
    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("--instance-id", type=int, required=True)
        # The settings dialog stores reasoning effort in a cookie; the spawner
        # forwards it here so the detached worker doesn't have to reach back
        # into the parent process or any shared store.
        parser.add_argument("--reasoning-effort", type=str, default=None)
        parser.add_argument("--model", type=str, default=None)
        parser.add_argument("--sandbox-policy", type=str, default=None)
        parser.add_argument("--approval-mode", type=str, default=None)
        parser.add_argument("--web-search-mode", type=str, default=None)
        parser.add_argument("--enable-memories", action="store_true")
        parser.add_argument("--collaboration-mode", type=str, default=None)
        parser.add_argument("--plan-mode", action="store_true")

    @override
    def handle(self, *args: Any, **options: Any) -> None:
        instance_id: int = options["instance_id"]
        reasoning_effort: str | None = options.get("reasoning_effort")
        model: str | None = options.get("model")
        sandbox_policy: str | None = options.get("sandbox_policy")
        approval_mode: str | None = options.get("approval_mode")
        web_search_mode: str | None = options.get("web_search_mode")
        enable_memories: bool = options.get("enable_memories", False)
        collaboration_mode: str | None = options.get("collaboration_mode")
        plan_mode: bool = options.get("plan_mode", False)
        instance = CodexInstance.objects.get(pk=instance_id)
        # Lease an exclusive Codex sqlite_home so this worker does not share a
        # SQLite writer lock with the web pool or any sibling worker (the lease
        # is released, and the OS drops the flock, when this process exits).
        # Skipped under tests, where the app-server is mocked and a real home
        # would only create stray state directories.
        sqlite_lease: WorkerSqliteHome | None = None
        sqlite_home: str | None = None
        if not getattr(settings, "TESTING", False):
            try:
                sqlite_lease = acquire_worker_sqlite_home(instance_id)
                sqlite_home = str(sqlite_lease.home)
            except OSError:
                # A broken state-dir filesystem should degrade to Codex's default
                # $CODEX_HOME, not the web home (which lives under the same base
                # that just failed). Pass it explicitly so it overrides any
                # CODEX_SQLITE_HOME the deployment exported.
                _worker_log(instance_id, "failed to lease sqlite_home; using CODEX_HOME")
                sqlite_home = str(codex_home_dir())

        # Install the signal handlers before flipping to RUNNING so a Stop or
        # Steer request that lands the instant we transition can still be
        # observed by the stream loop.
        signal.signal(signal.SIGTERM, _on_sigterm)
        signal.signal(signal.SIGUSR1, _on_sigusr1)

        _apply_worker_oom_score_adjust()
        # Conditional on the row still being active: an unconditional save
        # here would resurrect a row that reconcile_dead already marked FAILED
        # after a slow systemd start past the pid-assignment grace.
        claimed = CodexInstance.objects.filter(
            pk=instance.pk,
            status__in=CodexInstance.ACTIVE_STATUSES,
        ).update(pid=os.getpid(), status=CodexInstance.STATUS_RUNNING)
        if not claimed:
            _worker_log(
                instance_id,
                "row was already terminal before the turn started; exiting",
            )
            return
        instance.pid = os.getpid()
        instance.status = CodexInstance.STATUS_RUNNING
        _worker_log(
            instance_id,
            f"started thread_id={instance.thread_id} events_path={instance.events_path}",
        )

        try:
            with open(instance.events_path, "a", buffering=1, encoding="utf-8") as events_file:
                final_turn = _run_turn(
                    instance=instance,
                    prompt=instance.prompt,
                    events_file=events_file,
                    model=model,
                    reasoning_effort=reasoning_effort,
                    sandbox_policy=sandbox_policy,
                    approval_mode=approval_mode,
                    web_search_mode=(
                        web_search_mode
                        if web_search_mode is not None
                        else instance.web_search_mode or None
                    ),
                    enable_memories=enable_memories or instance.enable_memories,
                    collaboration_mode=collaboration_mode,
                    plan_mode=plan_mode,
                    sqlite_home=sqlite_home,
                )
        except BaseException as exc:  # noqa: BLE001 - record any failure, then re-raise
            _worker_log(instance_id, f"failed with {type(exc).__name__}: {exc!r}")
            _worker_log_exception(exc)
            instance.status = CodexInstance.STATUS_FAILED
            instance.ended_at = timezone.now()
            instance.error = repr(exc)
            if isinstance(exc, TransportClosedError) and (context := worker_oom_context(instance.pk)):
                instance.error = f"{context.message}\n\n{exc!r}"
            _commit_terminal_status(instance)
            if instance.status == CodexInstance.STATUS_FAILED:
                resolve_dangling_requests_for_instance(instance.pk)
            _update_completed_turn_pr(instance)
            cleanup_requested_input_images_for(instance)
            disk_cleanup.run_finished_session_disk_cleanup()
            raise
        finally:
            # Worker turns write thread metadata to an isolated home the web
            # index never reads, so bump the session's recency directly to keep
            # the list ordered by real activity. Best-effort: a failed bump must
            # not fail an already-finished turn.
            _record_session_activity(instance)
            # _run_turn has closed the app-server (and its log-DB handle) by the
            # time it returns or raises, so pruning only unlinks a released file;
            # releasing then frees the leased slot (or removes an overflow home).
            if sqlite_lease is not None:
                with contextlib.suppress(Exception):
                    prune_worker_logs_db(sqlite_lease.home)
                sqlite_lease.release()

        instance.ended_at = timezone.now()
        instance.codex_error_info = None
        # The TurnCompletedNotification carries the actual outcome — including
        # ``interrupted`` and ``failed`` terminal states the SDK does not
        # raise on — so map it through rather than blanket-marking completed.
        if final_turn is None:
            instance.status = CodexInstance.STATUS_FAILED
            instance.error = "stream ended without a turn/completed notification"
        elif final_turn.status == TurnStatus.completed:
            instance.status = CodexInstance.STATUS_COMPLETED
        else:
            instance.status = CodexInstance.STATUS_FAILED
            error = final_turn.error
            instance.codex_error_info = _serialized_codex_error_info(error)
            instance.error = (
                error.message
                if error is not None and error.message
                else f"turn ended with status {final_turn.status.value}"
            )
        _worker_log(
            instance_id,
            f"finished status={instance.status} error={instance.error!r}",
        )
        _commit_terminal_status(instance)
        if instance.status == CodexInstance.STATUS_FAILED:
            resolve_dangling_requests_for_instance(instance.pk)
        _update_completed_turn_pr(instance)
        cleanup_requested_input_images_for(instance)
        disk_cleanup.run_finished_session_disk_cleanup()


def _commit_terminal_status(instance: CodexInstance) -> None:
    """Persist the worker's terminal status without clobbering a parent write.

    The parent (a forced Stop in ``_force_kill_instance``/``_mark_failed`` or a
    ``reconcile_dead`` sweep) flips a row to a terminal state with a conditional
    ``UPDATE ... WHERE status IN (starting, running)`` so an already-terminal row
    is preserved. The worker's own end-of-turn save must use the same guard: an
    unconditional save that lands just after the parent forced the row to FAILED
    would resurrect it as COMPLETED, silently dropping the user's Stop and
    leaving the cancelled approval/input prompts inconsistent with the status.
    If the guarded update matches no row, the parent already wrote a terminal
    state; adopt it rather than overwriting it.
    """
    updated = CodexInstance.objects.filter(
        pk=instance.pk,
        status__in=CodexInstance.ACTIVE_STATUSES,
    ).update(
        status=instance.status,
        ended_at=instance.ended_at,
        error=instance.error,
        codex_error_info=instance.codex_error_info,
        pane_events=instance.pane_events,
    )
    if updated == 0:
        instance.refresh_from_db()


def _serialized_codex_error_info(error: TurnError | None) -> Any:
    if error is None or error.codex_error_info is None:
        return None
    return error.codex_error_info.model_dump(mode="json", by_alias=True)


def _update_completed_turn_pr(instance: CodexInstance) -> None:
    try:
        from hitch.main.workflows import pr_tracking

        pr_tracking.supersede_pr_after_turn(instance)
    except Exception:
        logger.exception("failed to update PR state for completed worker %s", instance.pk)


def _apply_worker_oom_score_adjust(
    path: Path = Path("/proc/self/oom_score_adj"),
) -> None:
    """Prefer this worker and its descendants during global OOM selection."""
    raw_score = getattr(settings, "CODEX_WORKER_OOM_SCORE_ADJ", 0)
    try:
        score = int(raw_score)
    except (TypeError, ValueError):
        logger.warning("invalid CODEX_WORKER_OOM_SCORE_ADJ: %r", raw_score)
        return
    if score == 0:
        return
    score = max(-1000, min(1000, score))
    try:
        path.write_text(f"{score}\n", encoding="utf-8")
    except FileNotFoundError:
        return
    except OSError:
        logger.exception("failed to set worker oom_score_adj")


def _run_turn(
    *,
    instance: CodexInstance,
    prompt: str,
    events_file: IO[str],
    model: str | None = None,
    reasoning_effort: str | None = None,
    sandbox_policy: str | None = None,
    approval_mode: str | None = None,
    web_search_mode: str | None = None,
    enable_memories: bool = False,
    collaboration_mode: str | None = None,
    plan_mode: bool = False,
    sqlite_home: str | None = None,
) -> Turn | None:
    from hitch.main.sessions.model_settings import session_model_override

    os.environ["HITCH_THREAD_ID"] = instance.thread_id
    config = app_server_config(
        enable_memories=enable_memories,
        enable_user_input=True,
        web_search_mode=web_search_mode,
        sqlite_home=sqlite_home,
    )
    config = dataclasses.replace(
        config, config_overrides=(*config.config_overrides, "features.step_model_switching=true"),
    )
    normalized_effort = reasoning_effort.strip() if reasoning_effort else None
    effort = ReasoningEffort(normalized_effort) if normalized_effort else None
    policy = _build_sandbox_policy(sandbox_policy)
    # Serialise approval, question, and streamed-turn writes so concurrent
    # handlers cannot interleave partial JSON lines into the events file.
    write_lock = threading.Lock()

    def _write_event(
        method: str,
        payload: Any,
        *,
        recorded_at: int | None = None,
        event_seq: int | None = None,
    ) -> None:
        line = (
            _serialize_event(
                method,
                payload,
                instance=instance,
                recorded_at=recorded_at,
                event_seq=event_seq,
            )
            + "\n"
        )
        with write_lock:
            events_file.write(line)
            if method in GOAL_METHODS or method == TASK_PLAN_UPDATED_METHOD:
                cache_pane_event(instance, json.loads(line))

    def _write_notification(event: Notification) -> None:
        recorded_at, event_seq = notification_order(event)
        # The active session UI intentionally does not render diffs and rebuilds
        # its stable preview from the worktree after the turn. Codex sends each
        # update as a complete cumulative snapshot, so persisting these unused
        # notifications makes event logs grow quadratically with edit volume.
        if event.method == TURN_DIFF_UPDATED_METHOD:
            return
        # Per-chunk command output is never rendered (the completed item carries
        # the aggregated output) and can dominate the log for chatty commands.
        if event.method.startswith("item/") and event.method.endswith("/outputDelta"):
            return
        _write_event(
            event.method,
            event.payload,
            recorded_at=recorded_at,
            event_seq=event_seq,
        )

    def _discard_notification(event: Notification) -> None:
        notification_order(event)

    final_turn: Turn | None = None
    interrupt_forwarder: _InterruptForwarder | None = None
    goal_forwarder: threading.Thread | None = None
    steer_forwarder: _SteerControlForwarder | None = None
    notification_order: NotificationOrdering = _fallback_notification_order
    notification_sequencer: _NotificationSequencer | None = None
    control_path = control_path_for(instance)
    resume_kwargs: dict[str, Any] = {}
    if instance.hitch_extra_instructions is not None or instance.developer_instructions:
        # An explicit empty value clears guidance persisted by an earlier turn.
        resume_kwargs["developer_instructions"] = combined_developer_instructions(
            instance.developer_instructions, instance.hitch_extra_instructions,
        )
    def _configure(codex: CodexApi) -> None:
        # Runs once per app-server open attempt (``open_codex_resumed`` retries
        # the whole open+configure+resume when the resume races the CODEX_HOME
        # state-DB migration). All three steps are safe to redo against a fresh
        # server: the first two only mutate the client, and a goal forwarder
        # left over from a discarded attempt exits cleanly once its transport
        # closes.
        nonlocal notification_order, notification_sequencer, goal_forwarder
        notification_sequencer = _install_notification_sequencer(codex)
        notification_order = notification_sequencer
        # The Codex top-level class instantiates its own CodexClient
        # without an ``approval_handler`` argument, so the only way to wire
        # an interactive callback is to swap the bound method on the client
        # after construction. The SDK's default handler unconditionally
        # rubber-stamps, so we always install our own — either
        # the interactive one that opens an ``ApprovalRequest`` row, or
        # (only under ``approve_all``) a rubber-stamp that uses the
        # current ``accept`` wire value.
        codex._client._approval_handler = _make_approval_handler(
            instance=instance,
            write_event=_write_event,
            approval_mode=approval_mode,
            question_cancelled=(
                codex._client.question_cancelled
                if isinstance(codex._client, QuestionClient) else lambda: False
            ),
            on_response_sent=(
                codex._client.on_response_sent
                if isinstance(codex._client, QuestionClient) else None
            ),
            on_async_answer_settled=(
                codex._client.on_async_answer_settled
                if isinstance(codex._client, QuestionClient) else None
            ),
        )
        goal_forwarder = _start_goal_event_forwarder(
            codex._client,
            thread_id=instance.thread_id,
            write_notification=_write_notification,
            discard_notification=_discard_notification,
        )

    try:
        with contextlib.ExitStack() as server:
            session = None
            turn: TurnHandle | None = None
            handled_oom_kills = 0
            retry_kind = ""
            retry_delay = _CAPACITY_RETRY_INITIAL_SECONDS
            control_cursor = _SteerControlCursor()
            for attempt in itertools.count():
                if session is None:
                    session = server.enter_context(open_codex_resumed(
                        lambda: Codex(config=config),
                        thread_id=instance.thread_id,
                        resume_kwargs=resume_kwargs,
                        configure=_configure,
                    ))
                codex, thread = session
                if turn is not None:
                    if _cancel_requested:
                        return Turn(id=turn.id, items=[], status=TurnStatus.interrupted)
                    # Live model edits apply to subsequent attempts as well.
                    model = instance.model or model
                    effort = ReasoningEffort(instance.reasoning_effort) if instance.reasoning_effort else effort
                override = session_model_override(instance.thread_id)
                if override is not None:
                    model, reasoning_effort = override
                    effort = ReasoningEffort(reasoning_effort) if reasoning_effort else None
                    instance.model, instance.reasoning_effort = override
                    instance.save(update_fields=["model", "reasoning_effort"])
                final_turn = None
                client_message_id = initial_message_id(instance.pk, instance.agent_kind)
                if attempt:
                    client_message_id = f"hitch-instance-{instance.pk}-{retry_kind}-retry-{attempt}"
                submission = (
                    notification_sequencer.begin_submission(
                        instance.thread_id,
                        client_message_id,
                    )
                    if notification_sequencer is not None and client_message_id is not None
                    else None
                )
                try:
                    turn = _start_turn(
                        codex,
                        thread,
                        prompt=prompt,
                        input_image_paths=_instance_input_image_paths(instance) if attempt == 0 else None,
                        model=model,
                        effort=effort,
                        sandbox_policy=policy,
                        approval_mode=approval_mode,
                        collaboration_mode=collaboration_mode,
                        plan_mode=plan_mode,
                        client_user_message_id=client_message_id,
                        submission=submission,
                        notification_sequencer=notification_sequencer,
                    )
                    if submission is not None:
                        assert notification_sequencer is not None
                        returned_turn_id = turn.id
                        if _supports_submission_binding(turn):
                            interrupt_forwarder = _start_interrupt_forwarder(
                                turn,
                                target_turn_ids=partial(notification_sequencer.interrupt_turn_ids, submission),
                            )
                        _bind_submitted_turn_handle(
                            turn,
                            submission,
                            notification_sequencer,
                        )
                        if turn.id != returned_turn_id:
                            _worker_log(
                                instance.pk,
                                "bound submitted message from turn/start id "
                                f"{returned_turn_id} to execution id {turn.id}",
                            )
                finally:
                    if submission is not None and notification_sequencer is not None:
                        notification_sequencer.finish_submission(submission)
                if interrupt_forwarder is None:
                    interrupt_forwarder = _start_interrupt_forwarder(turn)
                steer_forwarder = _start_steer_control_forwarder(
                    turn,
                    instance=instance,
                    control_path=control_path,
                    cursor=control_cursor,
                )
                capacity_failure = CapacityFailureTracker(instance.thread_id, turn.id)
                oom_context = None
                try:
                    # A Stop click that landed before the turn handle existed sets the
                    # flag without us being able to call interrupt yet; act on it now
                    # that the handle is ready.
                    _forward_interrupt_if_requested(
                        turn,
                        target_turn_ids=interrupt_forwarder.target_turn_ids,
                        sent_turn_ids=interrupt_forwarder.sent_turn_ids,
                        send_lock=interrupt_forwarder.send_lock,
                    )
                    for event in turn.stream():
                        _write_notification(event)
                        capacity_failure.observe(event)
                        payload = event.payload
                        if (
                            isinstance(payload, TurnCompletedNotification)
                            and payload.turn.id == turn.id
                        ):
                            final_turn = payload.turn
                        if _cancel_requested:
                            # SDK-level interrupt is the graceful cancellation path:
                            # the app-server stops the model, emits the remaining
                            # events (including a turn/completed with status=interrupted),
                            # and the worker's normal status-update code at the end
                            # records that as a failed turn. SIGKILL is the next
                            # escalation if the user clicks Stop again.
                            _forward_interrupt_if_requested(
                                turn,
                                target_turn_ids=interrupt_forwarder.target_turn_ids,
                                sent_turn_ids=interrupt_forwarder.sent_turn_ids,
                                send_lock=interrupt_forwarder.send_lock,
                            )
                except TransportClosedError:
                    # Only continue an accepted turn that lost its stream before completion.
                    if final_turn is not None or _cancel_requested:
                        raise
                    oom_context = worker_oom_context(instance.pk)
                    if oom_context is None or oom_context.kills <= handled_oom_kills:
                        raise
                    if recent_oom_retries(instance, messages=_OOM_MESSAGE_WINDOW) >= _OOM_RETRY_LIMIT:
                        raise
                finally:
                    if steer_forwarder is not None:
                        _stop_steer_control_forwarder(steer_forwarder)
                        steer_forwarder = None
                    if interrupt_forwarder is not None:
                        _stop_interrupt_forwarder(interrupt_forwarder)
                        interrupt_forwarder = None
                if oom_context is not None:
                    handled_oom_kills = oom_context.kills
                    retry_kind = "oom"
                    server.close()
                    session = None
                    if goal_forwarder is not None:
                        goal_forwarder.join(timeout=0.5)
                        goal_forwarder = None
                    resolve_dangling_requests_for_instance(instance.pk)
                    if _cancel_requested:
                        return Turn(id=turn.id, items=[], status=TurnStatus.interrupted)
                    _worker_log(instance.pk, f"resuming after OOM: {oom_context.message}")
                    _write_event("error", {
                        "threadId": instance.thread_id,
                        "turnId": turn.id,
                        "willRetry": True,
                        "hitchOomRetry": True,
                        "error": {"message": oom_context.message},
                    })
                    prompt = f"{oom_context.message} Continue the interrupted task from where you stopped."
                    continue
                if not capacity_failure.is_capacity_failure(final_turn) or _cancel_requested:
                    break
                assert final_turn is not None
                _write_event("error", {
                    "threadId": instance.thread_id,
                    "turnId": final_turn.id,
                    "willRetry": True,
                    "error": {
                        "codexErrorInfo": "serverOverloaded",
                        "message": f"Model at capacity. Retrying in {retry_delay // 60} minute(s).",
                        "additionalDetails": "\n\n".join(filter(None, (
                            capacity_failure.details,
                            final_turn.error.message if final_turn.error else None,
                        ))),
                    },
                })
                if not _wait_for_capacity_retry(retry_delay):
                    return Turn(id=final_turn.id, items=[], status=TurnStatus.interrupted)
                retry_delay = min(retry_delay * 2, _CAPACITY_RETRY_MAX_SECONDS)
                retry_kind = "capacity"
                prompt = _CAPACITY_RETRY_PROMPT
    finally:
        if steer_forwarder is not None:
            _stop_steer_control_forwarder(steer_forwarder)
        if interrupt_forwarder is not None:
            _stop_interrupt_forwarder(interrupt_forwarder)
        if goal_forwarder is not None:
            goal_forwarder.join(timeout=0.5)
    return final_turn


def _wait_for_capacity_retry(delay: int) -> bool:
    deadline = time.monotonic() + delay
    while not _cancel_requested:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return True
        time.sleep(min(remaining, _CANCELLATION_POLL_INTERVAL))
    return False


def _try_interrupt(turn: TurnHandle) -> bool:
    """Send a single SDK-level interrupt; report whether it was sent.

    Returning True even on SDK errors prevents a re-attempt loop when
    the turn has already ended (or the app-server rejected the call) —
    a hard-kill via SIGKILL is the user's next lever, not retries.
    """
    with contextlib.suppress(Exception):
        turn.interrupt()
    return True


@dataclasses.dataclass(slots=True)
class _InterruptForwarder:
    thread: threading.Thread
    stop: threading.Event
    target_turn_ids: Callable[[], tuple[str, ...]] | None
    sent_turn_ids: set[str]
    send_lock: threading.Lock


def _start_interrupt_forwarder(
    turn: TurnHandle,
    *,
    target_turn_ids: Callable[[], tuple[str, ...]] | None = None,
) -> _InterruptForwarder:
    """Forward SIGTERM cancellation even while the turn stream is silent."""
    stop = threading.Event()
    sent_turn_ids: set[str] = set()
    send_lock = threading.Lock()
    forwarder = _InterruptForwarder(
        thread=threading.Thread(
            target=_forward_interrupt_requests,
            kwargs={
                "turn": turn,
                "stop": stop,
                "target_turn_ids": target_turn_ids,
                "sent_turn_ids": sent_turn_ids,
                "send_lock": send_lock,
            },
            daemon=True,
        ),
        stop=stop,
        target_turn_ids=target_turn_ids,
        sent_turn_ids=sent_turn_ids,
        send_lock=send_lock,
    )
    forwarder.thread.start()
    return forwarder


def _stop_interrupt_forwarder(forwarder: _InterruptForwarder) -> None:
    forwarder.stop.set()
    forwarder.thread.join(timeout=0.5)


def _forward_interrupt_requests(
    *,
    turn: TurnHandle,
    stop: threading.Event,
    target_turn_ids: Callable[[], tuple[str, ...]] | None,
    sent_turn_ids: set[str],
    send_lock: threading.Lock,
) -> None:
    while not stop.is_set():
        _forward_interrupt_if_requested(
            turn,
            target_turn_ids=target_turn_ids,
            sent_turn_ids=sent_turn_ids,
            send_lock=send_lock,
        )
        stop.wait(timeout=_CANCELLATION_POLL_INTERVAL)


def _forward_interrupt_if_requested(
    turn: TurnHandle,
    *,
    target_turn_ids: Callable[[], tuple[str, ...]] | None = None,
    sent_turn_ids: set[str],
    send_lock: threading.Lock,
) -> bool:
    """Interrupt each physical turn observed while cancellation is pending."""
    if not _cancel_requested:
        return False
    candidates = target_turn_ids() if target_turn_ids is not None else ("",)
    forwarded = False
    for turn_id in candidates:
        with send_lock:
            if turn_id in sent_turn_ids:
                continue
            # Claim each physical turn before the blocking SDK call. If it
            # wedges, a second Stop still escalates to SIGKILL instead of
            # piling up callers.
            sent_turn_ids.add(turn_id)
        if target_turn_ids is None:
            _try_interrupt(turn)
        else:
            with contextlib.suppress(Exception):
                turn._client.turn_interrupt(turn.thread_id, turn_id)
        forwarded = True
    return forwarded


@dataclasses.dataclass(slots=True)
class _SteerControlCursor:
    # A worker may span several retries. Never replay delivered input.
    offset: int = 0


@dataclasses.dataclass(slots=True)
class _SteerControlForwarder:
    thread: threading.Thread
    wakeup: threading.Event
    stop: threading.Event


def _start_steer_control_forwarder(
    turn: TurnHandle,
    *,
    instance: CodexInstance,
    control_path: Path,
    cursor: _SteerControlCursor | None = None,
) -> _SteerControlForwarder:
    """Start a side drain for per-turn steer payloads."""
    global _steer_wakeup
    wakeup = threading.Event()
    stop = threading.Event()
    forwarder = _SteerControlForwarder(
        thread=threading.Thread(
            target=_forward_steer_requests,
            kwargs={
                "turn": turn,
                "instance": instance,
                "control_path": control_path,
                "wakeup": wakeup,
                "stop": stop,
                "cursor": cursor,
            },
            daemon=True,
        ),
        wakeup=wakeup,
        stop=stop,
    )
    _steer_wakeup = wakeup
    forwarder.thread.start()
    return forwarder


def _stop_steer_control_forwarder(forwarder: _SteerControlForwarder) -> None:
    """Stop the steer forwarder after waking it for one final drain."""
    global _steer_wakeup
    forwarder.stop.set()
    forwarder.wakeup.set()
    forwarder.thread.join(timeout=0.5)
    if _steer_wakeup is forwarder.wakeup:
        _steer_wakeup = None


def _forward_steer_requests(
    *,
    turn: TurnHandle,
    instance: CodexInstance,
    control_path: Path,
    wakeup: threading.Event,
    stop: threading.Event,
    cursor: _SteerControlCursor | None = None,
) -> None:
    """Forward complete JSONL steer requests into the active turn.

    The initial drain catches requests queued while the worker was still
    STARTING. The final drain catches requests appended after the last stream
    event but before the worker records a terminal row status.
    """
    if cursor is None:
        cursor = _SteerControlCursor()
    while not stop.is_set():
        cursor.offset = _drain_steer_requests(
            turn,
            instance=instance,
            control_path=control_path,
            control_offset=cursor.offset,
        )
        wakeup.wait(_STEER_CONTROL_POLL_INTERVAL)
        wakeup.clear()
    cursor.offset = _drain_steer_requests(
        turn,
        instance=instance,
        control_path=control_path,
        control_offset=cursor.offset,
    )


def _drain_steer_requests(
    turn: TurnHandle,
    *,
    instance: CodexInstance,
    control_path: Path,
    control_offset: int,
) -> int:
    """Read new complete control-file lines and apply steer requests.

    The control file is append-only JSONL. Incomplete trailing bytes are left
    for the next drain so a concurrent writer cannot produce a corrupt request.
    """
    try:
        with control_path.open("rb") as fh:
            fh.seek(control_offset)
            chunk = fh.read()
    except FileNotFoundError:
        return control_offset
    if not chunk:
        return control_offset
    newline = chunk.rfind(b"\n")
    if newline < 0:
        return control_offset
    complete = chunk[: newline + 1]
    # Split only on "\n" to match the byte-offset accounting above; bytes.splitlines()
    # would also break on \r, \v, \f, \x1c-\x1e, \x85, ... and could tear a record.
    for raw in complete.split(b"\n"):
        if not raw:
            continue
        try:
            request = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(request, dict):
            continue
        if request.get("op") == "model_settings":
            applied = _apply_turn_model_settings(turn, instance, request)
            _append_steer_ack(
                control_path, request.get("id"), delivered=applied,
                op="model_settings_ack",
            )
            continue
        if request.get("op") != "steer":
            continue
        text = request.get("input")
        input_image_paths = _control_input_image_paths(request.get("inputImagePaths"))
        if isinstance(text, str) and (text.strip() or input_image_paths):
            steer_id = request.get("id")
            if (
                isinstance(steer_id, str) and steer_id.startswith(("board-", "quota-", "pr-"))
                and not _notice_pending(instance, steer_id)
            ):
                _append_steer_ack(control_path, steer_id, delivered=False)
                continue
            sent = _try_steer(turn, text, input_image_paths=input_image_paths, steer_id=steer_id)
            if not sent:
                discard_input_attachment_paths(instance, input_image_paths)
            _append_steer_ack(control_path, request.get("id"), delivered=sent)
    return control_offset + len(complete)


def _notice_pending(instance: CodexInstance, steer_id: str) -> bool:
    """A subscription can be cancelled while its notice waits in the control file."""
    from django.db import connection

    try:
        if steer_id.startswith("pr-"):
            return SessionPullRequest.objects.filter(
                thread_id=instance.thread_id,
                state__watch_notice__id=steer_id, state__watch_notice__worker=instance.pk,
            ).exists()
        if steer_id.startswith("quota-"):
            return SessionMetadata.objects.filter(
                thread_id=instance.thread_id, codex_archived=False,
                quota_watch__pending__id=steer_id, quota_watch__pending__worker=instance.pk,
            ).exists()
        _, subscription_id, through = steer_id.split("-")
        return swarm.pending_board_notices().filter(
            pk=int(subscription_id), recipient__thread_id=instance.thread_id, steer_instance=instance,
            steer_through_id=int(through), after_id__lt=int(through),
        ).exists()
    except Exception as exc:
        _worker_log(instance.pk, f"Cannot verify notice {steer_id}: {exc}")
        return False
    finally:
        connection.close()


def _apply_turn_model_settings(
    turn: TurnHandle, instance: CodexInstance, request: dict[str, Any],
) -> bool:
    model, effort = request.get("model"), request.get("effort")
    # Null effort means "unchanged" on this API, so never claim a reset applied.
    if not isinstance(model, str) or not model or not isinstance(effort, str) or not effort:
        return False
    try:
        response = turn._client._request_raw("turn/settings/update", {
            "threadId": turn.thread_id, "turnId": turn.id,
            "model": model, "effort": effort,
        })
        if not isinstance(response, dict) or response.get("status") != "applied":
            return False
        CodexInstance.objects.filter(pk=instance.pk).update(
            model=model, reasoning_effort=effort,
        )
        instance.model, instance.reasoning_effort = model, effort
    except Exception as exc:
        _worker_log(instance.pk, f"live model settings unavailable: {exc}")
        return False
    return True


def _append_steer_ack(
    control_path: Path, steer_id: Any, *, delivered: bool, op: str = "steer_ack",
) -> None:
    """Record a steer's delivery outcome for the requesting process.

    ``steer_instance`` waits on this ack: a failed delivery (the SDK refuses
    to steer a finished turn) tells it to fall back to spawning a follow-up
    turn instead of silently dropping the user's message.
    """
    if not isinstance(steer_id, str) or not steer_id:
        return
    line = (
        json.dumps(
            {"op": op, "id": steer_id, "delivered": delivered},
            separators=(",", ":"),
        )
        + "\n"
    )
    with contextlib.suppress(OSError), control_path.open("ab") as fh:
        fh.write(line.encode("utf-8"))


def _instance_input_image_paths(instance: CodexInstance) -> list[str]:
    return _control_input_image_paths(instance.input_image_paths)


def _control_input_image_paths(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [path for path in value if isinstance(path, str) and path.strip()]


def _turn_input(prompt: str, input_image_paths: list[str] | None = None) -> Input:
    image_paths = _control_input_image_paths(input_image_paths)
    if not image_paths:
        return TextInput(prompt)
    input_items: list[Any] = []
    if prompt:
        input_items.append(TextInput(prompt))
    input_items.extend(LocalImageInput(path=path) for path in image_paths)
    return input_items


def _typed_turn_input(
    prompt: str, input_image_paths: list[str] | None = None
) -> list[UserInput]:
    input_items: list[UserInput] = []
    if prompt:
        input_items.append(UserInput(root=TextUserInput(type="text", text=prompt)))
    input_items.extend(
        UserInput(root=LocalImageUserInput(type="localImage", path=path))
        for path in _control_input_image_paths(input_image_paths)
    )
    return input_items


def _watch_input(client_id: str, tool: str, text: str) -> JsonObject:
    # Codex renders untrusted context as function_call_output. Steering requires
    # an input item, and its echoed ID binds idle starts to the physical turn.
    # Each delivery needs its own key even when the output text repeats.
    return {
        "clientUserMessageId": client_id,
        "input": [{"type": "text", "text": ""}],
        "additionalContext": {client_id: {"kind": "untrusted", "name": f"hitch_{tool}", "value": text}},
    }


def _try_steer(
    turn: TurnHandle, text: str, input_image_paths: list[str] | None = None, *, steer_id: str | None = None,
) -> bool:
    """Send one SDK-level steer request; report whether it was accepted."""
    try:
        client_id = f"hitch-async-{steer_id}"
        if tool := async_watch_tool(client_id):
            turn._client.request(
                "turn/steer",
                {"threadId": turn.thread_id, "expectedTurnId": turn.id, **_watch_input(client_id, tool, text)},
                response_model=TurnSteerResponse,
            )
        else:
            turn.steer(_turn_input(text, input_image_paths))
    except Exception:
        return False
    else:
        return True


def _sandbox_preset(sandbox_policy: SandboxPolicy) -> Sandbox:
    """Translate Hitch's wire policy to the SDK's public turn preset."""
    if isinstance(sandbox_policy.root, ReadOnlySandboxPolicy):
        return Sandbox.read_only
    if isinstance(sandbox_policy.root, WorkspaceWriteSandboxPolicy):
        return Sandbox.workspace_write
    if isinstance(sandbox_policy.root, DangerFullAccessSandboxPolicy):
        return Sandbox.full_access
    raise ValueError(f"unsupported sandbox policy: {sandbox_policy.root!r}")


class _ThreadTurnKwargs(TypedDict, total=False):
    approval_mode: ApprovalMode
    effort: ReasoningEffort
    model: str
    sandbox: Sandbox


def _start_turn(
    codex: CodexApi,
    thread: Thread,
    *,
    prompt: str,
    input_image_paths: list[str] | None,
    model: str | None,
    effort: ReasoningEffort | None,
    sandbox_policy: SandboxPolicy | None,
    approval_mode: str | None,
    collaboration_mode: str | None,
    plan_mode: bool,
    client_user_message_id: str | None = None,
    submission: _TurnSubmission | None = None,
    notification_sequencer: _NotificationSequencer | None = None,
) -> TurnHandle:
    """Start a turn under the requested approval policy.

    Every ordinary start carries ``client_user_message_id``. App-server copies
    it to the user-message item notification, giving the worker an exact
    submission-to-execution correlation even when an active persisted goal
    causes ``turn/start`` to return a submission id instead of a turn id.
    """
    if client_user_message_id is None:
        raise ValueError("ordinary turn start requires a client user message id")
    client = codex._client
    turn_start = client._start_turn
    write_message = client._write_message

    def correlated_turn_start(
        thread_id: str,
        input_items: Any,
        params: TurnStartParams | dict[str, Any] | None = None,
        for_handle: bool = False,
    ) -> Any:
        if tool := async_watch_tool(client_user_message_id):
            watch = _watch_input(client_user_message_id, tool, prompt)
            input_items = watch["input"]
            if isinstance(params, TurnStartParams):
                params = params.model_dump(mode="json", by_alias=True, exclude_none=True)
            params = {**(params or {}), **watch}
        elif isinstance(params, TurnStartParams):
            params = params.model_copy(
                update={"client_user_message_id": client_user_message_id}
            )
        else:
            params = {
                **(params or {}),
                "clientUserMessageId": client_user_message_id,
            }
        return turn_start(thread_id, input_items, params=params, for_handle=for_handle)

    def correlated_write_message(payload: JsonObject) -> None:
        if (
            payload.get("method") == "turn/start"
            and submission is not None
            and notification_sequencer is not None
        ):
            notification_sequencer.send_submission(
                lambda: write_message(payload),
            )
            return
        write_message(payload)

    client._start_turn = correlated_turn_start  # type: ignore[method-assign]
    client._write_message = correlated_write_message  # type: ignore[method-assign]
    try:
        return _start_ordinary_turn(
            codex,
            thread,
            prompt=prompt,
            input_image_paths=input_image_paths,
            model=model,
            effort=effort,
            sandbox_policy=sandbox_policy,
            approval_mode=approval_mode,
            collaboration_mode=collaboration_mode,
            plan_mode=plan_mode,
        )
    finally:
        client._start_turn = turn_start  # type: ignore[method-assign]
        client._write_message = write_message  # type: ignore[method-assign]


def _start_ordinary_turn(
    codex: CodexApi,
    thread: Thread,
    *,
    prompt: str,
    input_image_paths: list[str] | None,
    model: str | None,
    effort: ReasoningEffort | None,
    sandbox_policy: SandboxPolicy | None,
    approval_mode: str | None,
    collaboration_mode: str | None,
    plan_mode: bool,
) -> TurnHandle:
    if plan_mode or collaboration_mode == ModeKind.default.value:
        if not model:
            mode_name = "plan" if plan_mode else "default collaboration"
            raise ValueError(f"{mode_name} mode requires a model")
        if plan_mode and effort is None:
            effort = _PLAN_MODE_REASONING_EFFORT
        return _start_collaboration_turn(
            codex,
            thread,
            prompt=prompt,
            input_image_paths=input_image_paths,
            collaboration_mode=CollaborationMode(
                mode=ModeKind.plan if plan_mode else ModeKind.default,
                settings=CodexModeSettings(
                    # Null asks the app-server for its current preset, including on Plan exit.
                    developer_instructions=None,
                    model=model,
                    reasoning_effort=effort,
                ),
            ),
            sandbox_policy=sandbox_policy,
            approval_mode=approval_mode,
        )
    if collaboration_mode:
        raise ValueError(f"unsupported collaboration mode: {collaboration_mode}")

    if approval_mode in _USER_REVIEWER_APPROVAL_MODES:
        typed_input = _typed_turn_input(prompt, input_image_paths)
        params = TurnStartParams(
            thread_id=thread.id,
            input=typed_input,
            approval_policy=AskForApproval(root=AskForApprovalValue.on_request),
            approvals_reviewer=ApprovalsReviewer.user,
            effort=effort,
            model=model,
            sandbox_policy=sandbox_policy,
        )
        # ``_client.turn_start`` requires the input again as its second
        # positional arg; the value in ``params.input`` is overwritten by
        # the normalized form of this argument in the JSON-RPC payload.
        wire_input = [item.model_dump(mode="json", by_alias=True) for item in typed_input]
        response, subscription = codex._client._start_turn(thread.id, wire_input, params=params, for_handle=True)
        return TurnHandle(codex._client, thread.id, response.turn.id, _subscription=subscription)

    turn_kwargs = _ThreadTurnKwargs()
    mode = _build_approval_mode(approval_mode)
    if mode is not None:
        turn_kwargs["approval_mode"] = mode
    if effort is not None:
        turn_kwargs["effort"] = effort
    if model is not None:
        turn_kwargs["model"] = model
    if sandbox_policy is not None:
        turn_kwargs["sandbox"] = _sandbox_preset(sandbox_policy)
    return thread.turn(_turn_input(prompt, input_image_paths), **turn_kwargs)


def _start_collaboration_turn(
    codex: CodexApi,
    thread: Thread,
    *,
    prompt: str,
    input_image_paths: list[str] | None,
    collaboration_mode: CollaborationMode,
    sandbox_policy: SandboxPolicy | None,
    approval_mode: str | None,
) -> TurnHandle:
    typed_input = _typed_turn_input(prompt, input_image_paths)
    wire_input = [item.model_dump(mode="json", by_alias=True) for item in typed_input]
    params: dict[str, Any] = {
        "threadId": thread.id,
        "input": wire_input,
        "collaborationMode": collaboration_mode.model_dump(mode="json", by_alias=True),
    }
    if sandbox_policy is not None:
        params["sandboxPolicy"] = sandbox_policy.model_dump(mode="json", by_alias=True)
    if approval_mode in _USER_REVIEWER_APPROVAL_MODES:
        params["approvalPolicy"] = AskForApproval(
            root=AskForApprovalValue.on_request
        ).model_dump(mode="json", by_alias=True)
        params["approvalsReviewer"] = ApprovalsReviewer.user.value
    else:
        mode = _build_approval_mode(approval_mode)
        if mode is not None:
            approval_policy, approvals_reviewer = _approval_mode_params(mode)
            params["approvalPolicy"] = approval_policy
            if approvals_reviewer is not None:
                params["approvalsReviewer"] = approvals_reviewer
    response, subscription = codex._client._start_turn(thread.id, wire_input, params=params, for_handle=True)
    return TurnHandle(codex._client, thread.id, response.turn.id, _subscription=subscription)


def _approval_mode_params(
    mode: ApprovalMode,
) -> tuple[str, str | None]:
    if mode == ApprovalMode.auto_review:
        return AskForApprovalValue.on_request.value, ApprovalsReviewer.auto_review.value
    if mode == ApprovalMode.deny_all:
        return AskForApprovalValue.never.value, None
    raise AssertionError(f"Unhandled approval mode: {mode!r}")


def _build_sandbox_policy(value: str | None) -> SandboxPolicy | None:
    """Construct a SandboxPolicy from the CLI string, or None to skip.

    Unknown strings (stale cookie after an SDK upgrade, manual edit) return
    None so the turn runs under Codex's default policy rather than crashing.
    """
    if not value:
        return None
    builder = _SANDBOX_POLICY_BUILDERS.get(value)
    if builder is None:
        return None
    return builder()


def _build_approval_mode(value: str | None) -> ApprovalMode | None:
    """Map the CLI string onto ``ApprovalMode``, or None to leave it unset.

    Unknown strings (stale cookie after an SDK upgrade, manual edit) return
    None so the turn falls back to the SDK default rather than crashing the
    worker over a value that no longer maps to an enum member.
    """
    if not value:
        return None
    try:
        return ApprovalMode(value)
    except ValueError:
        return None


def _serialize_event(
    method: str,
    payload: Any,
    *,
    recorded_at: int | None = None,
    event_seq: int | None = None,
    instance: CodexInstance | None = None,
) -> str:
    if isinstance(payload, BaseModel):
        payload_data: Any = payload.model_dump(mode="json", by_alias=True)
    elif dataclasses.is_dataclass(payload) and not isinstance(payload, type):
        payload_data = dataclasses.asdict(payload)
    else:
        payload_data = payload
    payload_data = _redact_local_image_paths(payload_data)
    event: dict[str, Any] = {"method": method, "payload": payload_data}
    if method in {"item/started", "item/completed"} and isinstance(payload_data, dict):
        item = payload_data.get("item")
        if (isinstance(item, dict) and item.get("type") == "userMessage"
                and (tool := async_watch_tool(item.get("clientId")))):
            event["hitchAsyncTool"] = tool
        if (instance and method == "item/completed" and isinstance(item, dict) and item.get("type") == "agentMessage"
                and isinstance(item.get("text"), str) and "![" in item["text"]
                and isinstance(item.get("id"), str)
                and payload_data.get("threadId", instance.thread_id) == instance.thread_id):
            try:
                html = render_shared_images(
                    item["text"], instance.thread_id, item["id"], capture_cwd=instance.cwd,
                )
                if html:
                    event["imageHtml"] = html
            except Exception:
                logger.exception("Could not capture shared images for %s", instance.thread_id)
    if recorded_at is not None:
        event["recordedAt"] = recorded_at
    if event_seq is not None:
        event["eventSeq"] = event_seq
    return json.dumps(event)


def _redact_local_image_paths(value: Any) -> Any:
    if isinstance(value, dict):
        is_local_image = value.get("type") == "localImage"
        return {
            key: (
                "[redacted]"
                if is_local_image and key == "path"
                else ["[redacted]" for _item in child]
                if key == "local_images" and isinstance(child, list)
                else _redact_local_image_paths(child)
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_redact_local_image_paths(child) for child in value]
    return value


WriteEvent = Callable[[str, Any], None]
WriteNotification = Callable[[Notification], None]
DiscardNotification = Callable[[Notification], None]
NotificationOrder = tuple[int, int]
NotificationOrdering = Callable[[Notification], NotificationOrder]


class _NotificationSource(Protocol):
    def next_notification(self) -> Notification: ...


def _fallback_notification_order(_event: Notification) -> NotificationOrder:
    return (time.time_ns() // 1_000, 0)


@dataclasses.dataclass(slots=True)
class _TurnSubmission:
    """Own one submission until an event scoped to that submission resolves it."""

    thread_id: str
    client_message_id: str
    _wakeup: threading.Event = dataclasses.field(default_factory=threading.Event)
    _lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    _turn_id: str | None = None
    _failure: BaseException | None = None
    _returned_turn_id: str | None = None
    _subscriptions: dict[str, _TurnSubscription] = dataclasses.field(default_factory=dict)

    def bind(self, turn_id: str, *, wake: bool = True) -> None:
        with self._lock:
            if self._turn_id is None:
                self._turn_id = turn_id
        if wake:
            self._wakeup.set()

    def wake(self) -> None:
        self._wakeup.set()

    def fail(self, exc: BaseException) -> None:
        with self._lock:
            self._failure = exc
        self._wakeup.set()

    def set_returned_turn_id(self, turn_id: str) -> None:
        with self._lock:
            self._returned_turn_id = turn_id

    def bound_turn_id(self) -> str | None:
        with self._lock:
            return self._turn_id

    def reject_if_unaccepted(self, exc: BaseException) -> None:
        with self._lock:
            if self._turn_id is not None or self._failure is not None:
                return
            self._failure = exc
        self._wakeup.set()

    def wait(self) -> str:
        self._wakeup.wait()
        with self._lock:
            failure = self._failure
            turn_id = self._turn_id
        if turn_id is not None:
            return turn_id
        if failure is not None:
            raise failure
        raise RuntimeError("turn submission woke without an execution id")


class _NotificationSequencer:
    """Preserve arrival order and own submission/turn lifecycle transitions."""

    def __init__(self, router: Any) -> None:
        self._router = router
        self._route_notification = router.route_notification
        self._fail_all = getattr(router, "fail_all", None)
        self._lock = threading.Lock()
        self._counter = itertools.count(1)
        self._order_by_id: dict[int, NotificationOrder] = {}
        self._last_recorded_at = 0
        self._submissions: dict[str, _TurnSubmission] = {}
        self._submissions_by_returned_turn_id: dict[str, _TurnSubmission] = {}
        self._unclaimed_turn_failures: dict[str, BaseException] = {}
        self._active_turn_ids: dict[str, set[str]] = {}

    def _next_order(self) -> NotificationOrder:
        recorded_at = max(time.time_ns() // 1_000, self._last_recorded_at)
        self._last_recorded_at = recorded_at
        return (recorded_at, next(self._counter))

    def _notification_turn_id(self, notification: Notification) -> str | None:
        get_turn_id = getattr(self._router, "_notification_turn_id", None)
        if get_turn_id is not None:
            return cast(str | None, get_turn_id(notification))
        turn_id = getattr(notification.payload, "turn_id", None)
        if not isinstance(turn_id, str):
            turn_id = getattr(getattr(notification.payload, "turn", None), "id", None)
        return turn_id if isinstance(turn_id, str) else None

    def route_notification(self, notification: Notification) -> None:
        with self._lock:
            self._order_by_id[id(notification)] = self._next_order()
            self._observe_turn_started(notification)
            accepted_submission = self._accept_submission(notification)
            self._observe_submission_terminal(notification)
            self._observe_turn_completed(notification)
            # Retain events while app-server decides which physical turn will
            # accept this submission. SDK 0.154 consumers otherwise start at
            # attachment time and cannot replay an earlier accepting turn.
            if isinstance(self._router, MessageRouter):
                turn_id = self._notification_turn_id(notification)
                thread_id = _notification_thread_id(notification.payload)
                if turn_id is not None:
                    for submission in self._submissions.values():
                        if submission.thread_id == thread_id and turn_id not in submission._subscriptions:
                            submission._subscriptions[turn_id] = self._router.subscribe_turn(turn_id)

        self._route_notification(notification)

        if accepted_submission is not None:
            accepted_submission.wake()

    def _accept_submission(
        self,
        notification: Notification,
    ) -> _TurnSubmission | None:
        item = getattr(notification.payload, "item", None)
        item = getattr(item, "root", item)
        client_message_id = getattr(item, "client_id", None)
        if not isinstance(client_message_id, str):
            return None
        turn_id = self._notification_turn_id(notification)
        if turn_id is None:
            return None
        submission = self._submissions.get(client_message_id)
        if submission is not None:
            # Claim ownership at reader-thread arrival order, but wake only
            # after the router has made the execution queue visible.
            submission.bind(turn_id, wake=False)
        return submission

    def _observe_submission_terminal(self, notification: Notification) -> None:
        failure = self._submission_terminal_failure(notification)
        if failure is None:
            return
        turn_id, exc = failure
        submission = self._submissions_by_returned_turn_id.get(turn_id)
        if submission is None:
            self._unclaimed_turn_failures[turn_id] = exc
            return
        submission.reject_if_unaccepted(exc)

    def _submission_terminal_failure(
        self,
        notification: Notification,
    ) -> tuple[str, RuntimeError] | None:
        turn_id = self._notification_turn_id(notification)
        if turn_id is None:
            return None
        if notification.method == "error":
            payload = notification.payload
            if not isinstance(payload, ErrorNotification) or payload.will_retry:
                return None
            return (
                turn_id,
                RuntimeError(
                    f"turn/start submission {turn_id!r} was rejected before its "
                    f"message was accepted: {payload.error.message}"
                ),
            )
        if notification.method == "turn/completed":
            return (
                turn_id,
                RuntimeError(
                    f"turn/start submission {turn_id!r} completed before its "
                    "message was accepted"
                ),
            )
        return None

    def _observe_turn_started(self, notification: Notification) -> None:
        if notification.method != "turn/started":
            return
        thread_id = _notification_thread_id(notification.payload)
        turn_id = self._notification_turn_id(notification)
        if thread_id is None or turn_id is None:
            return
        self._active_turn_ids.setdefault(thread_id, set()).add(turn_id)

    def _observe_turn_completed(self, notification: Notification) -> None:
        if notification.method != "turn/completed":
            return
        thread_id = _notification_thread_id(notification.payload)
        turn_id = self._notification_turn_id(notification)
        if thread_id is None or turn_id is None:
            return
        active_turn_ids = self._active_turn_ids.get(thread_id)
        if active_turn_ids is not None:
            active_turn_ids.discard(turn_id)
            if not active_turn_ids:
                self._active_turn_ids.pop(thread_id, None)

    def __call__(self, notification: Notification) -> NotificationOrder:
        with self._lock:
            order = self._order_by_id.pop(id(notification), None)
            if order is None:
                order = self._next_order()
        return order

    def begin_submission(
        self,
        thread_id: str,
        client_message_id: str,
    ) -> _TurnSubmission:
        submission = _TurnSubmission(thread_id, client_message_id)
        with self._lock:
            if client_message_id in self._submissions:
                raise RuntimeError(f"duplicate turn submission {client_message_id!r}")
            self._submissions[client_message_id] = submission
        return submission

    def register_returned_turn(
        self,
        submission: _TurnSubmission,
        turn_id: str,
    ) -> None:
        with self._lock:
            existing = self._submissions_by_returned_turn_id.get(turn_id)
            if existing is not None and existing is not submission:
                raise RuntimeError(f"duplicate returned turn id {turn_id!r}")
            submission.set_returned_turn_id(turn_id)
            self._submissions_by_returned_turn_id[turn_id] = submission
            failure = self._unclaimed_turn_failures.pop(turn_id, None)
            if failure is not None:
                submission.reject_if_unaccepted(failure)

    def interrupt_turn_ids(
        self,
        submission: _TurnSubmission,
    ) -> tuple[str, ...]:
        """Return interrupt candidates without assigning submission ownership."""
        bound_turn_id = submission.bound_turn_id()
        if bound_turn_id is not None:
            return (bound_turn_id,)
        with self._lock:
            active_turn_ids = self._active_turn_ids.get(submission.thread_id)
            if active_turn_ids:
                return tuple(sorted(active_turn_ids))
        return ()

    def send_submission(
        self,
        write: Callable[[], None],
    ) -> None:
        """Write turn/start within the same ordering boundary as notifications."""
        with self._lock:
            write()

    def finish_submission(self, submission: _TurnSubmission) -> None:
        with self._lock:
            for subscription in submission._subscriptions.values():
                subscription.close()
            submission._subscriptions.clear()
            if self._submissions.get(submission.client_message_id) is submission:
                self._submissions.pop(submission.client_message_id)
            returned_turn_id = submission._returned_turn_id
            if (
                returned_turn_id is not None
                and self._submissions_by_returned_turn_id.get(returned_turn_id)
                is submission
            ):
                self._submissions_by_returned_turn_id.pop(returned_turn_id)

    def fail_all(self, exc: BaseException) -> None:
        with self._lock:
            submissions = list(self._submissions.values())
        for submission in submissions:
            submission.fail(exc)
        if self._fail_all is not None:
            self._fail_all(exc)


def _install_notification_sequencer(codex: CodexApi) -> _NotificationSequencer:
    """Tag SDK notifications in reader-thread arrival order before routing.

    The SDK splits notifications into turn-specific and global queues. Hitch
    consumes those queues from separate threads, so write time cannot be used
    to recover the original arrival order later. Recording the timestamp and
    sequence at the router boundary preserves that order across the split.
    """
    router = codex._client._router
    sequencer = _NotificationSequencer(router)
    router.route_notification = sequencer.route_notification  # type: ignore[method-assign]
    if sequencer._fail_all is not None:
        router.fail_all = sequencer.fail_all  # type: ignore[method-assign]
    return sequencer


def _bind_submitted_turn_handle(
    turn: TurnHandle,
    submission: _TurnSubmission,
    notification_sequencer: _NotificationSequencer,
) -> None:
    """Bind a turn handle to the execution that accepted its user message.

    When a Codex thread goal is active, app-server can return the
    submission id from ``turn/start``. The matching user-message item's
    ``clientId`` proves which physical turn accepted this submission; unrelated
    goal continuations cannot claim the worker merely by starting later.
    """
    if not _supports_submission_binding(turn):
        return
    returned_turn_id = turn.id
    notification_sequencer.register_returned_turn(submission, returned_turn_id)
    execution_turn_id = submission.wait()

    with notification_sequencer._lock:
        subscription = submission._subscriptions.pop(execution_turn_id)
        turn._subscription.close()
        turn._subscription = subscription
        turn.id = execution_turn_id


def _supports_submission_binding(turn: Any) -> bool:
    return isinstance(turn, TurnHandle) and isinstance(
        turn._client._router,
        MessageRouter,
    )


def _start_goal_event_forwarder(
    source: _NotificationSource,
    *,
    thread_id: str,
    write_notification: WriteNotification,
    discard_notification: DiscardNotification,
) -> threading.Thread:
    """Forward global thread-goal notifications into the worker event log."""
    thread = threading.Thread(
        target=_forward_goal_notifications,
        kwargs={
            "source": source,
            "thread_id": thread_id,
            "write_notification": write_notification,
            "discard_notification": discard_notification,
        },
        daemon=True,
    )
    thread.start()
    return thread


def _forward_goal_notifications(
    *,
    source: _NotificationSource,
    thread_id: str,
    write_notification: WriteNotification,
    discard_notification: DiscardNotification,
) -> None:
    """Drain global notifications until the SDK transport closes.

    ``TurnHandle.stream()`` only yields notifications routed to the active
    turn. ``thread/goal/cleared`` has no turn id, and ``thread/goal/updated``
    may also be global, so those events need this side drain to reach the
    same SSE log as turn-scoped events.
    """
    while True:
        try:
            event = source.next_notification()
        except Exception:
            return
        if not isinstance(event, Notification):
            return
        if event.method not in GOAL_METHODS:
            discard_notification(event)
            continue
        if _notification_thread_id(event.payload) != thread_id:
            discard_notification(event)
            continue
        write_notification(event)


def _notification_thread_id(payload: Any) -> str | None:
    thread_id = getattr(payload, "thread_id", None)
    if isinstance(thread_id, str):
        return thread_id
    if isinstance(payload, dict):
        raw = payload.get("threadId") or payload.get("thread_id")
        if isinstance(raw, str):
            return raw
    return None


def _make_approval_handler(
    *,
    instance: CodexInstance,
    write_event: WriteEvent,
    approval_mode: str | None,
    question_cancelled: Callable[[], bool] = lambda: False,
    on_response_sent: Callable[[Callable[[], None]], None] | None = None,
    on_async_answer_settled: Callable[[Callable[[str | None], None]], None] | None = None,
) -> Callable[[str, dict[str, Any] | None], dict[str, Any]]:
    """Return an approval-handler closure bound to a single CodexInstance.

    ``approve_all`` mode auto-answers command/file and MCP tool escalations with
    ``accept``. Any other mode creates an ``ApprovalRequest`` row, emits an
    ``approval/requested`` event so the SSE stream surfaces it, and blocks
    polling the row until the Django view records a decision via
    ``POST /approval/<id>/``.

    The approval mode can be changed from the session UI while this worker is
    already running, so approval handling reads the current
    ``CodexInstance.approval_mode`` instead of relying solely on the mode
    captured at worker startup.

    The handler runs on the SDK reader thread for approvals and independent
    transport threads for questions and dynamic tools, so it must:

    * Be safe to call from a non-Django-request thread — Django's ORM is
      thread-safe but does not auto-cleanup connections; we close after each
      ORM call so the per-thread connection doesn't leak across the long
      polling wait.
    * Block synchronously: the SDK is waiting on the return value to write
      the JSON-RPC response back to codex.

    Unknown methods other than MCP elicitations fall through to an empty object,
    matching the SDK's previous default-handler behaviour for unknown
    server-to-client requests.
    """

    def _handler(
        method: str, params: dict[str, Any] | None
    ) -> dict[str, Any]:
        if is_dynamic_tool_call(method):
            return handle_dynamic_tool_call(
                params,
                ToolContext(
                    cwd=instance.cwd,
                    thread_id=instance.thread_id,
                    instance_id=instance.pk,
                    # Swarm turns use the ordinary session's tool permissions.
                    agent_kind="" if instance.agent_kind in SWARM_AGENT_KINDS else instance.agent_kind,
                    user_message_index=instance.user_message_index,
                    cancel_requested=lambda: _cancel_requested or question_cancelled(),
                    on_response_sent=on_response_sent,
                    enable_memories=instance.enable_memories,
                    web_search_mode=instance.web_search_mode or None,
                ),
            )
        if _is_user_input_request_method(method):
            return _handle_user_input_request(
                instance=instance,
                write_event=write_event,
                method=method,
                params=params or {},
                cancelled=question_cancelled,
                on_async_answer_settled=on_async_answer_settled,
            )
        is_mcp = method == MCP_ELICITATION_METHOD

        def automatic_mcp_response(decision: str, request_id: int | None = None) -> dict[str, Any]:
            from django.db import connection

            if request_id is None:
                try:
                    request_id = ApprovalRequest.objects.create(
                        instance_id=instance.pk, method=method, params=params or {},
                        decision=decision, decided_at=timezone.now(),
                    ).pk
                finally:
                    connection.close()
                recorded: str | dict[str, Any] = decision
            else:
                recorded = _record_live_approval_decision(request_id, decision)
            write_event("approval/resolved", {
                "id": request_id, "method": method, "params": params or {},
                "decision": recorded, "automatic": True,
            })
            return elicitation_response(recorded)

        if is_mcp and not is_tool_confirmation(params or {}):
            logger.warning("Declining unsupported MCP elicitation for instance %s", instance.pk)
            return automatic_mcp_response("decline")
        if not is_mcp and method not in _APPROVAL_METHODS:
            return {}

        def response(decision: Any) -> dict[str, Any]:
            return elicitation_response(decision) if is_mcp else {"decision": decision}

        current_approval_mode = _current_approval_mode(
            instance=instance,
            fallback=approval_mode,
        )
        live_decision = _approval_decision_for_mode(current_approval_mode)
        if live_decision is not None:
            if is_mcp:
                return automatic_mcp_response(live_decision)
            return response(live_decision)
        request_id = _create_pending_approval(
            instance_id=instance.pk,
            method=method,
            params=params or {},
        )
        live_decision = _approval_decision_for_mode(
            _current_approval_mode(instance=instance, fallback=approval_mode)
        )
        if live_decision is not None:
            if is_mcp:
                return automatic_mcp_response(live_decision, request_id)
            return response(_record_live_approval_decision(request_id, live_decision))
        # Surface the pending approval through the events file so the SSE
        # stream pushes it to the browser without a separate transport.
        # The ``id`` we emit is the row pk the POST endpoint expects.
        write_event(
            "approval/requested",
            {
                "id": request_id,
                "method": method,
                "params": params or {},
            },
        )
        decision = _wait_for_decision(request_id, cancelled=question_cancelled)
        write_event(
            "approval/resolved",
            {"id": request_id, "method": method, "decision": decision},
        )
        return response(decision)

    return _handler


def _approval_decision_for_mode(approval_mode: str | None) -> str | None:
    if approval_mode == _APPROVE_ALL:
        return ApprovalRequest.DECISION_ACCEPT
    if approval_mode == _DENY_ALL:
        return ApprovalRequest.DECISION_DECLINE
    return None


def _record_live_approval_decision(
    request_id: int, decision: str
) -> str | dict[str, Any]:
    from django.db import connection
    from django.utils import timezone as tz

    try:
        updated = ApprovalRequest.objects.filter(pk=request_id, decision="").update(
            decision=decision,
            decided_at=tz.now(),
        )
        if updated:
            return decision
        stored_decision, payload = ApprovalRequest.objects.values_list(
            "decision", "decision_payload"
        ).get(pk=request_id)
        return _stored_approval_decision(stored_decision, payload)
    except ApprovalRequest.DoesNotExist:
        return decision
    finally:
        connection.close()


def _current_approval_mode(
    *, instance: CodexInstance, fallback: str | None
) -> str | None:
    """Return the live approval mode for ``instance``.

    Called from the SDK reader thread, so release the per-thread Django
    connection immediately after the short query.
    """
    from django.db import connection

    try:
        value = (
            CodexInstance.objects.values_list("approval_mode", flat=True)
            .filter(pk=instance.pk)
            .first()
        )
        return value or fallback
    finally:
        connection.close()


def _is_user_input_request_method(method: str) -> bool:
    return is_user_input_request(method)


def _handle_user_input_request(
    *,
    instance: CodexInstance,
    write_event: WriteEvent,
    method: str,
    params: dict[str, Any],
    cancelled: Callable[[], bool] = lambda: False,
    on_async_answer_settled: Callable[[Callable[[str | None], None]], None] | None = None,
) -> dict[str, Any]:
    request_id = _create_pending_user_input(
        instance_id=instance.pk,
        method=method,
        params=params,
    )
    write_event(
        "input/requested",
        {
            "id": request_id,
            "method": method,
            "params": params,
        },
    )
    response = _wait_for_user_input_response(request_id, cancelled=cancelled)

    def resolve(error: str | None) -> None:
        payload = {
            "id": request_id, "method": method, "response": response,
            "cancelled": cancelled() or _cancel_requested,
        }
        if error is not None:
            payload["error"] = error
        write_event("input/resolved", payload)

    if params.get("delivery") == "async" and on_async_answer_settled is not None:
        on_async_answer_settled(resolve)
    else:
        resolve(None)
    return _wire_user_input_response(response)


def _create_pending_approval(
    *, instance_id: int, method: str, params: dict[str, Any]
) -> int:
    """Insert a pending ApprovalRequest row and return its primary key.

    Wrapped so the reader thread releases its database connection right
    after the insert — the worker holds approvals open for up to
    ``_APPROVAL_WAIT_SECONDS`` and we don't want the per-thread Django
    connection to stay checked out for that whole window.
    """
    from django.db import connection

    try:
        approval = ApprovalRequest.objects.create(
            instance_id=instance_id, method=method, params=params
        )
        return approval.pk
    finally:
        connection.close()


def _create_pending_user_input(
    *, instance_id: int, method: str, params: dict[str, Any]
) -> int:
    from django.db import connection

    try:
        input_request = UserInputRequest.objects.create(
            instance_id=instance_id,
            method=method,
            params=params,
        )
        return input_request.pk
    finally:
        connection.close()


def _wait_for_user_input_response(
    request_id: int, *, cancelled: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    # Settle cancelled requests without leaving a pending form behind. The
    # conditional UPDATE preserves a real answer submitted at the boundary.
    while not _cancel_requested and not cancelled():
        response = _user_input_response_value(request_id)
        if isinstance(response, dict):
            return response
        time.sleep(_APPROVAL_POLL_INTERVAL)

    return _record_default_user_input_response(request_id, {"answers": {}})


def _user_input_response_value(request_id: int) -> Any:
    from django.db import connection

    try:
        return UserInputRequest.objects.values_list("response", flat=True).get(
            pk=request_id
        )
    except UserInputRequest.DoesNotExist:
        return {"answers": {}}
    finally:
        connection.close()


def _record_default_user_input_response(
    request_id: int, response: dict[str, Any]
) -> dict[str, Any]:
    """Record the no-answer fallback and return the response codex must see.

    The conditional ``response__isnull=True`` UPDATE serialises against a
    user who submits during cancellation: if it matches zero rows the
    row already carries the user's real answer, so round-trip that back to
    codex instead of clobbering it with the empty fallback. Mirrors the
    ``decision=""`` guard in ``_wait_for_decision``.
    """
    from django.db import connection

    try:
        updated = UserInputRequest.objects.filter(
            pk=request_id, response__isnull=True
        ).update(
            response=response,
            responded_at=timezone.now(),
        )
        if updated:
            return response
        stored = (
            UserInputRequest.objects.values_list("response", flat=True)
            .filter(pk=request_id)
            .first()
        )
        return stored if isinstance(stored, dict) else response
    finally:
        connection.close()


def _stored_approval_decision(decision: str, payload: Any) -> str | dict[str, Any]:
    if isinstance(payload, dict):
        return cast(dict[str, Any], payload)
    return ApprovalRequest.normalize_decision(decision)


def _wait_for_decision(
    request_id: int, *, cancelled: Callable[[], bool] = lambda: False,
) -> str | dict[str, Any]:
    """Poll the row for a recorded decision; default to ``decline`` on timeout.

    Polling (rather than a Postgres ``LISTEN``/``NOTIFY``-style wakeup)
    matches the rest of the project: the streaming layer also short-polls
    the events file, and the parent process is sqlite. The timeout exists
    so a worker doesn't sit forever if the user closed the browser tab —
    ``decline`` is the safest no-answer fallback (refuse the action, but
    let the agent keep running so a follow-up turn can recover).

    On the timeout path the conditional ``decision=""`` UPDATE is what
    serialises against a user who clicks at the deadline boundary: if
    that UPDATE matches zero rows, the row already carries a real
    decision and we round-trip it back to codex instead of clobbering
    the user's pick with ``decline``.
    """
    from django.db import connection
    from django.utils import timezone as tz

    deadline = time.monotonic() + _APPROVAL_WAIT_SECONDS
    while True:
        try:
            decision, payload = ApprovalRequest.objects.values_list(
                "decision", "decision_payload"
            ).get(pk=request_id)
        except ApprovalRequest.DoesNotExist:
            # The row was deleted out from under the wait (e.g. an admin or
            # cascade delete). This handler runs on the SDK reader thread, so
            # letting the exception escape would tear down the entire turn;
            # decline just this action instead, like the timeout path.
            return ApprovalRequest.DECISION_DECLINE
        finally:
            connection.close()
        if decision:
            return _stored_approval_decision(decision, payload)
        # A Stop click (SIGTERM) can't be acted on by the main stream loop while
        # it is blocked here awaiting the JSON-RPC reply, so honour cancellation
        # in this wait: decline the pending action and return so codex unblocks
        # and the main loop can issue turn.interrupt(). Without this the first
        # Stop click is a silent no-op until a second click escalates to SIGKILL.
        if _cancel_requested or cancelled() or time.monotonic() >= deadline:
            try:
                updated = ApprovalRequest.objects.filter(
                    pk=request_id, decision=""
                ).update(
                    decision=ApprovalRequest.DECISION_DECLINE,
                    decided_at=tz.now(),
                )
                if updated:
                    return ApprovalRequest.DECISION_DECLINE
                # Zero rows matched → the user wrote a real decision in
                # the window between the last read and this UPDATE.
                # Honour it rather than overwriting with ``decline``.
                final_decision, final_payload = ApprovalRequest.objects.values_list(
                    "decision", "decision_payload"
                ).get(pk=request_id)
                return _stored_approval_decision(final_decision, final_payload)
            finally:
                connection.close()
        time.sleep(_APPROVAL_POLL_INTERVAL)
