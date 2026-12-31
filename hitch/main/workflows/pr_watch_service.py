"""Continue registered PR watches during and between visible coding turns."""

from __future__ import annotations

import hashlib
import logging
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from django.conf import settings
from django.utils import timezone

from hitch.main.models import CodexInstance, RefreshThrottle, SessionMetadata, SessionPullRequest
from hitch.main.runtime import codex_pool, rate_limit, server_lifecycle, shared
from hitch.main.runtime.api import operation
from hitch.main.sessions import agent_tasks, turn_startup
from hitch.main.sessions.execution_settings import PreviousTurnApproval
from hitch.main.sessions.session_settings import _is_allowed_session_cwd
from hitch.main.workflows import pr_tracking, pr_watch

logger = logging.getLogger(__name__)
_SCHEDULER_SECONDS = 60
_scheduler = server_lifecycle.SchedulerHandle(
    thread_name="hitch-pr-watch",
)


def start_pr_watch_scheduler() -> bool:
    """Called by the enabled maintenance owner; GitHub reads run separately."""
    return _scheduler.start(_scheduler_loop)


def _scheduler_loop() -> None:
    stop = threading.Event()
    while True:
        _scheduler.run_tick(poll_registered_prs)
        stop.wait(_SCHEDULER_SECONDS)


def poll_registered_prs() -> None:
    groups: dict[str, list[SessionPullRequest]] = {}
    for record in _watches():
        if not _can_notify_running(record) and _thread_is_busy(record.thread_id):
            continue
        url = pr_tracking.pr_handoff_for_record(record)["url"].lower()
        groups.setdefault(url, []).append(record)
    for url, records in groups.items():
        try:
            key = "pr-watch:" + hashlib.sha256(url.encode()).hexdigest()
            attempted = timezone.now()
            if rate_limit.claim(key, now=attempted):
                # The full PR URL also works outside a checkout.
                cwd = next((row.cwd for row in records if row.cwd and Path(row.cwd).is_dir()), ".")
                observation = pr_watch.read_once(cwd=cwd, url=url)
                if settings.HITCH_HOSTS:
                    _publish_observation(key, attempted, observation)
            elif settings.HITCH_HOSTS:
                # One GitHub read per URL, but each daemon delivers its own registrations.
                cached = _cached_observation(key)
                if not cached or not cached.pr_observation:
                    continue
                observation = cached.pr_observation
                records = [record for record in records if record.updated_at < cached.attempted_at]
            else:
                continue
        except Exception:
            logger.exception("PR watch poll failed for %s; will retry", url)
            continue
        for record in records:
            try:
                _record_observation(record, observation)
            except Exception:
                logger.exception("PR watch delivery failed for %s; will retry", record.thread_id)
    for record in _watches(terminal=True):
        try:
            _deliver_terminal(record)
        except Exception:
            logger.exception("PR terminal delivery failed for %s; will retry", record.thread_id)


@operation("pull-requests/busy")
def _thread_is_busy(thread_id: str) -> bool:
    return CodexInstance.objects.filter(thread_id=thread_id, status__in=CodexInstance.ACTIVE_STATUSES).exists()


def _can_notify_running(record: SessionPullRequest) -> bool:
    mode = record.state.get(pr_tracking.WATCH_LIVE_STATE_KEY)
    # Give the initial tool response priority, but recover after a failed read or write.
    return mode == "live" or (
        mode == "starting" and timezone.now() - record.updated_at >= rate_limit.DEFAULT_MIN_INTERVAL
    )


def _prepare_delivery(
    record: SessionPullRequest, registration: pr_tracking.PrWatchRegistration, required_flag: str,
) -> bool:
    """Reconcile any queued notice before replacing the snapshot it refers to."""
    _refresh(record)
    if not pr_tracking._registration_owns_record(record, registration) or not record.state.get(required_flag):
        return False
    pending = record.state.get(pr_tracking.WATCH_NOTICE_STATE_KEY)
    if not pending:
        return True
    worker = shared.find(pending["worker"], record.thread_id)
    delivered = codex_pool.swarm_steer_status(worker, pending["id"]) if worker else False
    if delivered is None:
        return False
    if delivered:
        pr_tracking.acknowledge_pr_watch_result(registration, record.state[pr_watch.PR_WATCH_RESULT_STATE_KEY])
        _refresh(record)
        return pr_tracking._registration_owns_record(record, registration) and bool(record.state.get(required_flag))
    return True


def _notify(
    record: SessionPullRequest, target: turn_startup.TurnStartup | CodexInstance,
    registration: pr_tracking.PrWatchRegistration, result: dict[str, Any],
) -> None:
    if result["status"] == "terminal":
        changes = ["merged" if pr_tracking._pr_handoff_is_merged(result["pr"]) else "closed without merging"]
    else:
        previous = record.state.get(pr_watch.PR_WATCH_RESULT_STATE_KEY, {})
        # A failed delivery may have replaced the last acknowledged snapshot.
        if pr_watch.event_fingerprint(previous) != record.state.get(pr_tracking.WATCH_DELIVERED_STATE_KEY):
            previous = {}
        changes = pr_watch.notice_changes(result, previous)
    task = agent_tasks.pr_notice(result["pr"]["url"], result["status"], changes)
    if isinstance(target, turn_startup.TurnStartup):
        if _resume_watch(record, task, target):
            pr_tracking.acknowledge_pr_watch_result(registration, result)
        return
    if target.status != CodexInstance.STATUS_RUNNING or target.interrupt_requested_at:
        return
    # Bind the queued control to the exact snapshot. Replacement and unwatch
    # invalidate it before the worker can consume it.
    _refresh(record)
    if not pr_tracking._registration_owns_record(record, registration):
        return
    notice_id = f"pr-{uuid.uuid4().hex}"
    if _queue_notice(record.pk, record.state, target.pk, notice_id):
        codex_pool.steer_instance(
            target.pk, expected_thread_id=record.thread_id, prompt=task.prompt, swarm_id=notice_id,
        )


def _record_observation(record: SessionPullRequest, observation: dict[str, Any]) -> None:
    registration = pr_tracking.registration_for_record(record)
    with turn_startup.claim_or_active(record.thread_id, blocking=False) as startup:
        if startup is None or (isinstance(startup, CodexInstance) and not _can_notify_running(record)):
            return
        if not _prepare_delivery(record, registration, pr_tracking.WATCH_ACTIVE_STATE_KEY):
            return
        if pr_tracking.WATCH_LIVE_STATE_KEY in record.state:
            snapshot = pr_watch.snapshot(
                observation, previous_feedback_fingerprint=pr_tracking._previous_feedback_fingerprint(record),
            )
            pr_tracking.record_pr_watch_result(registration, snapshot, delivered=False)
            if (
                snapshot["status"] != "terminal"
                and pr_watch.event_fingerprint(snapshot) != record.state.get(pr_tracking.WATCH_DELIVERED_STATE_KEY)
            ):
                _notify(record, startup, registration, snapshot)
            return
        assert isinstance(startup, turn_startup.TurnStartup)
        result = pr_watch._watch_result(
            observation,
            previous_feedback_fingerprint=pr_tracking._previous_feedback_fingerprint(record),
            previous_event_fingerprint=str(record.state.get(pr_tracking.WATCH_DELIVERED_STATE_KEY, "")),
        )
        snapshot = result or pr_watch._result_from_observation("pending", observation)
        pr_tracking.record_pr_watch_result(registration, snapshot, delivered=False)
        if result is None or result["status"] not in {"attention", "action_required"}:
            return
        if pr_watch.event_fingerprint(result) == record.state.get(pr_tracking.WATCH_DELIVERED_STATE_KEY):
            return
        _resume_watch(record, agent_tasks.watch_pr_task(pr_tracking.pr_handoff_for_record(record)["url"]), startup)


def _deliver_terminal(record: SessionPullRequest) -> None:
    registration = pr_tracking.registration_for_record(record)
    with turn_startup.claim_or_active(record.thread_id, blocking=False) as startup:
        if startup is None or (isinstance(startup, CodexInstance) and not _can_notify_running(record)):
            return
        if not _prepare_delivery(record, registration, pr_tracking.WATCH_TERMINAL_PENDING_STATE_KEY):
            return
        newer = _newer_turn(
            record.thread_id,
            record.state.get(pr_tracking.WATCH_TERMINAL_INSTANCE_STATE_KEY, registration.owner_instance_id),
        )
        if newer is not None:
            pr_tracking.supersede_pr_after_turn(newer)
            return
        result = record.state[pr_watch.PR_WATCH_RESULT_STATE_KEY]
        if pr_tracking.WATCH_LIVE_STATE_KEY in record.state:
            _notify(record, startup, registration, result)
            return
        assert isinstance(startup, turn_startup.TurnStartup)
        handoff = pr_tracking.pr_handoff_for_record(record)
        task = agent_tasks.terminal_pr_task(handoff["url"], merged=pr_tracking._pr_handoff_is_merged(handoff))
        if _resume_watch(record, task, startup):
            pr_tracking.acknowledge_pr_watch_result(registration, result)


def _resume_watch(
    record: SessionPullRequest, task: agent_tasks.AgentTask, startup: turn_startup.TurnStartup,
) -> bool:
    previous = _previous_turn(record.thread_id)
    if previous is None:
        return False
    if not _is_allowed_session_cwd(record.cwd):
        logger.warning("PR watch cannot resume %s: checkout is no longer allowed", record.thread_id)
        return False
    kwargs: dict[str, Any] = {
        key: getattr(previous, key)
        for key in (
            "model",
            "reasoning_effort",
            "sandbox_policy",
            "web_search_mode",
            "enable_memories",
            "developer_instructions",
            "hitch_extra_instructions",
        )
    }
    startup.spawn(
        approval=PreviousTurnApproval(previous.pk, previous.approval_mode),
        cwd=record.cwd,
        prompt=task.prompt,
        agent_kind=task.agent_kind,
        **kwargs,
    )
    return True


@operation("pull-requests/watches")
def _watches(terminal: bool = False) -> list[SessionPullRequest]:
    if terminal:
        return list(SessionPullRequest.objects.filter(state__watch_terminal_pending=True))
    return list(SessionPullRequest.objects.filter(state__watch_active=True))


@operation("pull-requests/publish")
def _publish_observation(key: str, attempted: datetime, observation: dict[str, Any]) -> None:
    RefreshThrottle.objects.filter(key=key, attempted_at=attempted).update(pr_observation=observation)


@operation("pull-requests/observation")
def _cached_observation(key: str) -> RefreshThrottle | None:
    return RefreshThrottle.objects.filter(key=key).first()


def _refresh(record: SessionPullRequest) -> None:
    latest = pr_tracking._watch_record(record.pk)
    if latest is None:
        raise SessionPullRequest.DoesNotExist
    record.state, record.cwd, record.updated_at = latest.state, latest.cwd, latest.updated_at


@operation("pull-requests/queue-notice")
def _queue_notice(pk: int, previous: dict[str, Any], worker: int, notice_id: str) -> int:
    state = {**previous, pr_tracking.WATCH_NOTICE_STATE_KEY: {"worker": worker, "id": notice_id}}
    return SessionPullRequest.objects.filter(pk=pk, state=previous).update(state=state)


@operation("pull-requests/newer-turn")
def _newer_turn(thread_id: str, after: int) -> CodexInstance | None:
    return CodexInstance.objects.filter(thread_id=thread_id, pk__gt=after).exclude(
        agent_kind__in=agent_tasks.BACKGROUND_AGENT_KINDS,
    ).order_by("-pk").first()


@operation("pull-requests/previous-turn")
def _previous_turn(thread_id: str) -> CodexInstance | None:
    if SessionMetadata.objects.filter(thread_id=thread_id, codex_archived=True).exists():
        return None
    return CodexInstance.objects.filter(thread_id=thread_id).order_by("-pk").first()
