"""Deliver durable DMs independently of the sending worker's tool transport."""

import logging
import threading

from django.db.models import F, Min
from django.utils import timezone

from hitch.main.models import CodexInstance, SwarmMessage, current_host
from hitch.main.runtime import codex_pool, server_lifecycle
from hitch.main.sessions import agent_tasks, turn_startup
from hitch.main.sessions.execution_settings import PreviousTurnApproval
from hitch.main.sessions.session_settings import _is_allowed_session_cwd

logger = logging.getLogger(__name__)
_scheduler = server_lifecycle.SchedulerHandle(thread_name="hitch-swarm")


def start_scheduler() -> None:
    _scheduler.start(_loop)


def _loop() -> None:
    stop = threading.Event()
    while True:
        _scheduler.run_tick(deliver_pending)
        stop.wait(2)


def deliver_pending() -> None:
    # Preserve order per recipient while retrying busy sessions independently.
    pending = SwarmMessage.objects.filter(
        delivered_at__isnull=True, recipient__host_id=current_host(), recipient__codex_archived=False,
        recipient__project_id=F("board__project_id"), sender__project_id=F("board__project_id"),
    )
    queue = pending.values("recipient__thread_id").annotate(oldest=Min("pk"))
    for item in queue:
        thread_id = item["recipient__thread_id"]
        try:
            with turn_startup.claim_or_active(thread_id, blocking=False) as target:
                if target is None:
                    continue
                message = pending.select_related("sender", "recipient").filter(pk=item["oldest"]).first()
                if message and _deliver(message, target):
                    message.delivered_at = timezone.now()
                    message.save(update_fields=["delivered_at"])
        except Exception:
            logger.exception("Will retry Swarm delivery to %s", thread_id)


def _deliver(message: SwarmMessage, target: turn_startup.TurnStartup | CodexInstance) -> bool:
    recipient = message.recipient
    assert recipient is not None
    prompt = f"[Swarm DM from session {message.sender_name} ({message.sender.thread_id})]\n\n{message.body}"
    if isinstance(target, CodexInstance):
        if target.status != CodexInstance.STATUS_RUNNING or target.interrupt_requested_at is not None:
            return False
        return codex_pool.steer_instance(
            target.pk, expected_thread_id=recipient.thread_id, prompt=prompt,
        ) is not None

    previous = codex_pool.latest_for_thread(recipient.thread_id)
    if previous is None or not _is_allowed_session_cwd(recipient.cwd):
        return False
    target.spawn(
        agent_kind=agent_tasks.SWARM_DM_AGENT_KIND,
        approval=PreviousTurnApproval(previous.pk, previous.approval_mode),
        cwd=recipient.cwd,
        prompt=prompt,
        model=previous.model,
        reasoning_effort=previous.reasoning_effort,
        plan_mode=previous.plan_mode,
        sandbox_policy=previous.sandbox_policy,
        web_search_mode=previous.web_search_mode,
        enable_memories=previous.enable_memories,
        hitch_extra_instructions=previous.hitch_extra_instructions,
    )
    return True
