"""Continue registered PR watches between visible coding turns."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from pathlib import Path
from typing import Any

from django.conf import settings
from django.utils import timezone

from hitch.main.models import CodexInstance, RefreshThrottle, SessionMetadata, SessionPullRequest
from hitch.main.runtime import rate_limit, server_lifecycle
from hitch.main.sessions import agent_tasks, turn_startup
from hitch.main.sessions.execution_settings import PreviousTurnApproval
from hitch.main.sessions.session_settings import _is_allowed_session_cwd
from hitch.main.workflows import pr_tracking, pr_watch

logger = logging.getLogger(__name__)
_OBSERVATION_SECONDS = 60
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
    for record in SessionPullRequest.objects.filter(state__watch_active=True):
        if _thread_is_busy(record.thread_id):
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
                observation = pr_watch.observe_pr(
                    cwd=cwd,
                    url=url,
                    command_timeout_seconds=pr_watch._command_timeout_provider(
                        deadline=time.monotonic() + _OBSERVATION_SECONDS,
                        monotonic=time.monotonic,
                        cancel_requested=lambda: False,
                    ),
                )
                if settings.HITCH_HOSTS:
                    RefreshThrottle.objects.filter(key=key, attempted_at=attempted).update(pr_observation=observation)
            elif settings.HITCH_HOSTS:
                # One GitHub read per URL, but each daemon delivers its own registrations.
                cached = RefreshThrottle.objects.filter(key=key).first()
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
    for record in SessionPullRequest.objects.filter(state__watch_terminal_pending=True):
        try:
            _deliver_terminal(record)
        except Exception:
            logger.exception("PR terminal delivery failed for %s; will retry", record.thread_id)


def _thread_is_busy(thread_id: str) -> bool:
    return CodexInstance.objects.filter(thread_id=thread_id, status__in=CodexInstance.ACTIVE_STATUSES).exists()


def _record_observation(record: SessionPullRequest, observation: dict[str, Any]) -> None:
    registration = pr_tracking.registration_for_record(record)
    with turn_startup.claim(record.thread_id, blocking=False) as startup:
        if startup is None:
            return
        record.refresh_from_db()
        if (
            not pr_tracking._registration_owns_record(record, registration)
            or record.state.get(pr_tracking.WATCH_ACTIVE_STATE_KEY) is not True
        ):
            return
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
    with turn_startup.claim(record.thread_id, blocking=False) as startup:
        if startup is None:
            return
        record.refresh_from_db()
        if (
            not pr_tracking._registration_owns_record(record, registration)
            or record.state.get(pr_tracking.WATCH_TERMINAL_PENDING_STATE_KEY) is not True
        ):
            return
        newer = CodexInstance.objects.filter(
            thread_id=record.thread_id,
            pk__gt=record.state.get(pr_tracking.WATCH_TERMINAL_INSTANCE_STATE_KEY, registration.owner_instance_id),
        ).exclude(agent_kind__in=agent_tasks.BACKGROUND_AGENT_KINDS).order_by("-pk").first()
        if newer is not None:
            pr_tracking.supersede_pr_after_turn(newer)
            return
        result = record.state[pr_watch.PR_WATCH_RESULT_STATE_KEY]
        handoff = pr_tracking.pr_handoff_for_record(record)
        task = agent_tasks.terminal_pr_task(handoff["url"], merged=pr_tracking._pr_handoff_is_merged(handoff))
        if _resume_watch(record, task, startup):
            pr_tracking.acknowledge_pr_watch_result(registration, result)


def _resume_watch(
    record: SessionPullRequest, task: agent_tasks.AgentTask, startup: turn_startup.TurnStartup,
) -> bool:
    if SessionMetadata.objects.filter(thread_id=record.thread_id, codex_archived=True).exists():
        return False
    previous = CodexInstance.objects.filter(
        thread_id=record.thread_id,
    ).order_by("-pk").first()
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
