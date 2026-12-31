"""Current handoff notes shared by the session pane and Swarm."""

from django.db.models import Exists, IntegerField, OuterRef, Q, QuerySet, Subquery

from hitch.main.models import CodexInstance, SessionMetadata, SessionPullRequest


def _ready_pr() -> Subquery:
    # Keep readiness tied to the watch, even when no agent is running to retract it.
    ready = SessionPullRequest.all_hosts.filter(
        Q(state__watch_live__isnull=True) | Q(state__watch_live="live"),
        thread_id=OuterRef("thread_id"), host_id=OuterRef("host_id"),
        state__watch_active=True, state__last_pr_watch__status="ready",
    )
    return Subquery(
        ready.values("state__pr_handoff__pr_number")[:1], output_field=IntegerField(),
    )


def for_thread(thread_id: str) -> list[str]:
    row = SessionMetadata.objects.filter(thread_id=thread_id).annotate(ready_pr=_ready_pr()).values_list(
        "status_bullets", "ready_pr",
    ).first()
    if not row:
        return []
    bullets, number = row
    if number:
        return [f"PR #{number} is ready to merge.", *bullets]
    return list(bullets)


def for_swarm(rows: QuerySet[SessionMetadata]) -> QuerySet[SessionMetadata]:
    running = CodexInstance.all_hosts.filter(
        host_id=OuterRef("host_id"), thread_id=OuterRef("thread_id"),
        status__in=CodexInstance.ACTIVE_STATUSES,
    )
    return rows.select_related("project").annotate(
        running=Exists(running), ready_pr=_ready_pr(),
    ).order_by("-running", "-codex_updated_at", "-pk")
