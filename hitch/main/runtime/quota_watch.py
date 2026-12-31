"""Share account quota observations across running sessions on this host."""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import timedelta
from typing import Any

from django.utils import timezone
from openai_codex import Codex
from openai_codex.errors import CodexError
from openai_codex.generated.v2_all import GetAccountRateLimitsResponse

from hitch.main.models import CodexInstance, SessionMetadata, current_host
from hitch.main.runtime import rate_limit, server_lifecycle, shared
from hitch.main.runtime.api import operation
from hitch.main.sessions import lifecycle

logger = logging.getLogger(__name__)
_scheduler = server_lifecycle.SchedulerHandle(thread_name="hitch-quota-watch")
_INTERVAL = timedelta(seconds=60)
_WINDOWS = ("primary", "secondary")


class QuotaError(RuntimeError):
    pass


def fetch(*, enable_memories: bool = False, web_search_mode: str | None = None) -> dict[str, Any]:
    from hitch.main.runtime import app_server_pool

    # Dynamic tool calls must not re-enter the worker's reader transport.
    try:
        response = app_server_pool.run_borrowed_op_with_retry(
            Codex,
            lambda codex: codex._client.request(
                "account/rateLimits/read",
                None,
                response_model=GetAccountRateLimitsResponse,
            ),
            enable_memories=enable_memories,
            web_search_mode=web_search_mode,
        )
    except (CodexError, TimeoutError) as exc:
        raise QuotaError(
            "Could not fetch fresh Codex quota; no cached value was returned. Try again later."
        ) from exc

    snapshot = response.rate_limits
    if snapshot.primary is None and snapshot.secondary is None:
        raise QuotaError("Codex returned no quota windows; remaining quota is unknown.")
    data = snapshot.model_dump(mode="json")
    for name in _WINDOWS:
        window = data[name]
        if window is not None:
            window["remaining_percent"] = max(0, min(100, 100 - window["used_percent"]))
    return {"fetched_at": timezone.now().isoformat(), "rate_limits": data}


def _remaining(snapshot: dict[str, Any]) -> dict[str, int]:
    return {
        name: window["remaining_percent"]
        for name in _WINDOWS
        if (window := snapshot["rate_limits"][name]) is not None
    }


def set_watch(thread_id: str, snapshot: dict[str, Any] | None) -> None:
    state = None if snapshot is None else {"id": uuid.uuid4().hex, "remaining": _remaining(snapshot)}
    with lifecycle.hold(thread_id) as acquired:
        if not acquired or not _subscribe(thread_id, state):
            raise QuotaError("Quota watches require a local, unarchived session.")


def start_scheduler() -> None:
    _scheduler.start(_loop)


def _loop() -> None:
    stop = threading.Event()
    while True:
        _scheduler.run_tick(poll)
        stop.wait(_INTERVAL.total_seconds())


def poll() -> None:
    watchers = _watchers()
    if not watchers or not rate_limit.claim(f"quota-watch:{current_host()}", min_interval=_INTERVAL):
        return
    try:
        snapshot = fetch()
    except Exception:
        logger.exception("Quota watch failed to read account limits")
        snapshot = None
    remaining = _remaining(snapshot) if snapshot else {}
    for session in watchers:
        state = session.quota_watch
        if state is None or ("pending" not in state and state["remaining"] == remaining):
            continue
        try:
            with lifecycle.hold(session.thread_id, blocking=False) as acquired:
                if acquired:
                    _observe(session, state, remaining, snapshot)
        except Exception:
            logger.exception("Failed to deliver quota observation to %s", session.thread_id)


def _observe(
    session: SessionMetadata, state: dict[str, Any], remaining: dict[str, int], snapshot: dict[str, Any] | None,
) -> None:
    from hitch.main.runtime import codex_pool

    # A subscription can be replaced or cancelled during the shared backend read.
    worker = codex_pool.latest_active_for_thread(session.thread_id)
    if not worker or worker.status != CodexInstance.STATUS_RUNNING or worker.interrupt_requested_at:
        return

    previous = state["remaining"]
    if pending := state.get("pending"):
        target = shared.find(pending["worker"], session.thread_id)
        if target:
            delivered = codex_pool.swarm_steer_status(target, pending["id"])
            if delivered is None:
                return
            if delivered:
                previous = pending["remaining"]

    if previous.keys() != remaining.keys() or any(remaining[k] < v for k, v in previous.items()):
        # Record the control ID before enqueueing. A delayed acknowledgement must
        # neither duplicate the notice nor prevent retry after a rejected steer.
        notice_id = f"quota-{uuid.uuid4().hex}"
        queued = {
            "id": state["id"], "remaining": previous,
            "pending": {"id": notice_id, "worker": worker.pk, "remaining": remaining},
        }
        if _advance(session.pk, state, queued):
            codex_pool.steer_instance(
                worker.pk, expected_thread_id=session.thread_id, swarm_id=notice_id,
                prompt=_notice(previous, remaining, snapshot),
            )
    else:
        _advance(session.pk, state, {"id": state["id"], "remaining": remaining})


def _notice(previous: dict[str, int], remaining: dict[str, int], snapshot: dict[str, Any] | None) -> str:
    if not snapshot:
        return "[Hitch quota] Read failed. Remaining quota is unknown. Pause quota-bounded work until verified."
    parts = []
    for name in _WINDOWS:
        if name in remaining:
            value = f"{remaining[name]}% remaining"
            if name in previous and remaining[name] != previous[name]:
                value += f" (was {previous[name]}%)"
            parts.append(f"{name} {value}")
        elif name in previous:
            parts.append(f"{name} unknown")
    return f"[Hitch quota] {', '.join(parts)} at {snapshot['fetched_at']}. Stop at the user's quota threshold."


@operation("quota/watchers")
def _watchers() -> list[SessionMetadata]:
    running = CodexInstance.objects.filter(status=CodexInstance.STATUS_RUNNING, interrupt_requested_at=None)
    return list(SessionMetadata.objects.filter(
        thread_id__in=running.values("thread_id"), codex_archived=False, quota_watch__isnull=False,
    ).only("thread_id", "quota_watch"))


@operation("quota/subscribe")
def _subscribe(thread_id: str, state: dict[str, Any] | None) -> int:
    return SessionMetadata.objects.filter(thread_id=thread_id, codex_archived=False).update(quota_watch=state)


@operation("quota/advance")
def _advance(session_id: int, previous: dict[str, Any], state: dict[str, Any]) -> int:
    return SessionMetadata.objects.filter(pk=session_id, codex_archived=False, quota_watch=previous).update(
        quota_watch=state,
    )
