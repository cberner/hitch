"""Publish local session snapshots even when all browsers use a different daemon."""

import threading

from django.apps import apps
from openai_codex import Codex

from hitch.main.models import SessionMetadata
from hitch.main.runtime import app_server_pool, server_lifecycle, shared
from hitch.main.runtime.api import operation
from hitch.main.sessions import session_index, token_usage
from hitch.main.sessions.session_metadata_display import _session_row_for_metadata
from hitch.main.sessions.session_stage_refresh import _attach_session_stage_context

_scheduler = server_lifecycle.SchedulerHandle(thread_name="hitch-host-refresh")


def start_host_refresh() -> None:
    _scheduler.start(_loop)


def _loop() -> None:
    apps.ready_event.wait()
    stop = threading.Event()
    while True:
        _scheduler.run_tick(_refresh_index)
        _scheduler.run_tick(_publish_snapshots)
        stop.wait(30)


def _refresh_index() -> None:
    active = session_index.should_refresh(archived=False) or session_index.has_pending_pages(archived=False)
    archived = session_index.should_refresh(archived=True) or session_index.has_pending_pages(archived=True)
    if active or archived:
        with app_server_pool.borrow_codex(Codex, enable_memories=False) as codex:
            complete = session_index.is_complete(archived=False) and session_index.is_complete(archived=True)
            session_index.refresh_from_codex(
                codex, projects=shared.projects(), include_active=active,
                include_archived=archived, max_pages=1 if complete else None,
            )


def _publish_snapshots() -> None:
    token_usage._schedule_usage_token_refresh(_usage_candidates())
    after = 0
    while batch := _stage_candidates(after):
        after = batch[-1].pk
        _attach_session_stage_context([_session_row_for_metadata(row) for row in batch])


@operation("index/usage-candidates")
def _usage_candidates() -> list[SessionMetadata]:
    return list(SessionMetadata.objects.exclude(codex_updated_at=None).only(
        "thread_id", "host_id", "codex_path", "usage_last_checked_at",
    ))


@operation("index/stage-candidates")
def _stage_candidates(after: int) -> list[SessionMetadata]:
    return list(SessionMetadata.objects.filter(pk__gt=after).exclude(codex_updated_at=None).exclude(
        codex_thread_source="subagent", promoted=False,
    ).select_related("project").prefetch_related("project__checkouts").order_by("pk")[:100])
