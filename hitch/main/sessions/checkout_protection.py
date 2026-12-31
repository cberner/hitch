"""Shared retention policy and leased protection checks for checkout removal."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta

from django.db import models
from django.utils import timezone

from hitch.main import checkouts
from hitch.main.models import CodexInstance, SessionMetadata, SessionPullRequest
from hitch.main.runtime.api import operation

ARCHIVED_USER_SESSION_MIN_AGE = timedelta(hours=1)
_PR_DONE_STAGE_KEYS = frozenset({"done_merged", "done_closed"})


def removal_reason(metadata: SessionMetadata, *, now: datetime) -> str | None:
    if metadata.codex_thread_source == "subagent" and not metadata.promoted:
        return "subagent"
    if not metadata.codex_archived:
        return None
    if metadata.derived_stage in _PR_DONE_STAGE_KEYS:
        return "archived_pr"
    if metadata.codex_archived_at is not None and metadata.codex_archived_at <= now - ARCHIVED_USER_SESSION_MIN_AGE:
        return "archived_old"
    return None


@dataclass(frozen=True)
class ProtectionSnapshot:
    active_thread_ids: frozenset[str]
    protected_worktree_paths: frozenset[str]

    def protects(self, metadata: SessionMetadata) -> bool:
        if metadata.thread_id in self.active_thread_ids:
            return True
        key = checkouts.managed_key(metadata.cwd)
        return key is None or key in self.protected_worktree_paths


@contextmanager
def removal_lease(cwd: str, *, aliases: Iterable[str], changed_since: datetime) -> Iterator[bool]:
    """Recheck protection under a nonblocking checkout lease before removal."""
    with checkouts.hold(cwd, blocking=False) as acquired:
        yield acquired and not _has_current_protection(cwd, aliases=aliases, changed_since=changed_since)


def _has_current_protection(cwd: str, *, aliases: Iterable[str], changed_since: datetime) -> bool:
    normalized = checkouts.managed_key(cwd)
    if normalized is None:
        return True
    active, watched_paths, rows = _recheck([*aliases, cwd, normalized], changed_since)
    if any(checkouts.managed_key(path) == normalized for _, path in active if path) or any(
        checkouts.managed_key(path) == normalized for path in watched_paths if path
    ):
        return True
    metadata_rows = [row for row in rows if row.cwd and checkouts.managed_key(row.cwd) == normalized]
    active_thread_ids = {thread_id for thread_id, _ in active}
    if any(row.thread_id in active_thread_ids for row in metadata_rows):
        return True
    now = timezone.now()
    return any(removal_reason(row, now=now) is None for row in metadata_rows)


def snapshot(*, now: datetime) -> ProtectionSnapshot:
    active_thread_ids, protected_paths = _protection(now)
    return ProtectionSnapshot(
        active_thread_ids=active_thread_ids,
        protected_worktree_paths=frozenset(_normalized_managed_paths(path for path in protected_paths if path)),
    )


def _protected_visible_user_worktree_paths(*, now: datetime) -> set[str]:
    paths: set[str] = set()
    rows = (
        SessionMetadata.objects.exclude(cwd="")
        .only(
            "thread_id",
            "cwd",
            "codex_archived",
            "codex_archived_at",
            "derived_stage",
            "promoted",
            "codex_thread_source",
        )
    )
    for metadata in rows:
        if removal_reason(metadata, now=now) is None:
            paths.add(metadata.cwd)
    return paths


def _normalized_managed_paths(paths: Iterable[str]) -> set[str]:
    normalized: set[str] = set()
    for path in paths:
        normalized_path = checkouts.managed_key(path)
        if normalized_path is not None:
            normalized.add(normalized_path)
    return normalized


@operation("checkouts/recheck")
def _recheck(
    aliases: list[str], changed_since: datetime,
) -> tuple[list[tuple[str, str]], list[str], list[SessionMetadata]]:
    active = list(CodexInstance.objects.filter(
        status__in=CodexInstance.ACTIVE_STATUSES,
    ).values_list("thread_id", "cwd"))
    matching_paths = models.Q(cwd__in=aliases)
    watched_paths = SessionPullRequest.objects.filter(
        matching_paths | models.Q(updated_at__gte=changed_since),
        models.Q(state__watch_active=True) | models.Q(state__watch_terminal_pending=True),
    ).values_list("cwd", flat=True)
    # Retain known aliases, and resolve only metadata changed since the snapshot
    # to catch newly registered aliases without rescanning the full session index.
    rows = SessionMetadata.objects.filter(
        matching_paths | models.Q(updated_at__gte=changed_since)
    ).only(
        "thread_id", "cwd", "codex_archived", "codex_archived_at", "derived_stage", "promoted", "codex_thread_source",
    )
    return active, list(watched_paths), list(rows)


@operation("checkouts/protection")
def _protection(now: datetime) -> tuple[frozenset[str], set[str]]:
    active_thread_ids = frozenset(
        CodexInstance.objects.filter(status__in=CodexInstance.ACTIVE_STATUSES)
        .exclude(thread_id="")
        .values_list("thread_id", flat=True)
    )
    active_codex_paths = set(
        CodexInstance.objects.filter(status__in=CodexInstance.ACTIVE_STATUSES)
        .exclude(cwd="")
        .values_list("cwd", flat=True)
    )
    watched_paths = set(
        SessionPullRequest.objects.filter(
            models.Q(state__watch_active=True) | models.Q(state__watch_terminal_pending=True),
        )
        .exclude(cwd="")
        .values_list("cwd", flat=True)
    )
    protected_paths = active_codex_paths | watched_paths | _protected_visible_user_worktree_paths(now=now)
    return active_thread_ids, protected_paths
