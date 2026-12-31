"""Reading a session's persisted metadata and resuming archived sessions.

Owns reading a session's persisted Codex metadata plus the archived-session
resume/unarchive/re-archive helpers used when a turn touches an inactive or
archived thread.
"""

from __future__ import annotations

import glob
import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from django.utils import timezone
from openai_codex import Codex
from openai_codex.errors import InvalidRequestError

from hitch.main.models import (
    ArchivedSessionTokenUsage,
    CodexInstance,
    SessionMetadata,
)
from hitch.main.runtime import app_server_pool, codex_pool, rollout, shared
from hitch.main.runtime.api import operation
from hitch.main.runtime.rollout_state import (
    _ARCHIVED_SESSIONS_DIR,
    _rollout_path_from_value,
    _rollout_path_is_archived,
)
from hitch.main.runtime.sdk_values import updated_at_seconds
from hitch.main.sessions import session_index, token_usage
from hitch.main.sessions.entry_render import collapse_flat_entries
from hitch.main.sessions.settings_cookies import SettingsValues

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _MetadataThread:
    id: str
    cwd: str
    path: str
    name: str
    preview: str
    created_at: float | None
    updated_at: float | None
    archived: bool
    thread_source: str
    turns: tuple[Any, ...] = ()


@dataclass(frozen=True)
class _MetadataResume:
    thread: _MetadataThread
    entries: tuple[dict[str, Any], ...]
    model: str = ""
    reasoning_effort: str = ""
    model_config: rollout.SessionModelConfig | None = None
    rollout_data: rollout.SessionDetailData | None = None
    history_page: rollout.SessionHistoryPage | None = None


_ROLLOUT_FILENAME_RE = re.compile(
    r"^rollout-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-(?P<thread_id>.+)\.jsonl$"
)


def _metadata_indicates_archived(metadata: SessionMetadata | None) -> bool:
    return metadata is not None and metadata.codex_archived


def _metadata_rollout_path_indicates_archived(
    metadata: SessionMetadata | None,
) -> bool:
    if metadata is None:
        return False
    rollout_path = _rollout_path_from_value(metadata.codex_path)
    return rollout_path is not None and _rollout_path_is_archived(rollout_path)


def _locally_archived_active_rollout(metadata: SessionMetadata | None) -> Path | None:
    if metadata is None or not metadata.codex_archived or not metadata.archive_local_only:
        return None
    path = _rollout_path_from_value(metadata.codex_path)
    if path is None or not path.is_file():
        path = _stored_rollout_path_for_thread(metadata.thread_id)
    if path is not None and not _rollout_path_is_archived(path):
        return path
    return None


def _thread_resume_archived_error(exc: InvalidRequestError) -> bool:
    message = str(exc).lower()
    return " is archived" in message and "unarchive" in message


def _record_session_unarchived(session_id: str, *, thread: Any | None = None) -> None:
    session_index.update_cached_archived(
        session_id, archived=False, thread=thread
    )
    clear_rollout_cache(session_id)


def _record_session_rearchived_after_rejected_turn(session_id: str) -> None:
    session_index.update_cached_archived(session_id, archived=True)
    clear_rollout_cache(session_id)


def _unarchive_session_for_turn(
    session_id: str, settings: SettingsValues, *, codex: Codex | None = None
) -> None:
    if codex is None:
        with app_server_pool.borrow_codex(
            Codex, enable_memories=settings.enable_memories
        ) as borrowed:
            borrowed.thread_unarchive(session_id)
    else:
        codex.thread_unarchive(session_id)


def _archive_session_for_turn(session_id: str, settings: SettingsValues) -> None:
    with app_server_pool.borrow_codex(
        Codex, enable_memories=settings.enable_memories
    ) as codex:
        codex.thread_archive(session_id)


def _restore_archived_session_for_rejected_turn(
    session_id: str, settings: SettingsValues
) -> None:
    try:
        _archive_session_for_turn(session_id, settings)
        _record_session_rearchived_after_rejected_turn(session_id)
    except Exception:
        logger.warning(
            "failed to restore archived session after rejected follow-up: %s",
            session_id,
            exc_info=True,
        )


def _session_detail_metadata(session_id: str) -> SessionMetadata | None:
    metadata = shared.detail(session_id)
    if metadata is None or metadata.codex_path:
        return metadata
    rollout_path = _stored_rollout_path_for_thread(session_id)
    if rollout_path is None:
        return metadata
    metadata.codex_path = str(rollout_path)
    metadata.codex_archived = metadata.codex_archived or _rollout_path_is_archived(
        rollout_path
    )
    _remember_path(metadata.pk, metadata.codex_path, metadata.codex_archived)
    return metadata


def _stored_rollout_path_for_thread(
    session_id: str, *, archived: bool | None = None
) -> Path | None:
    if not session_id:
        return None
    codex_home = codex_pool.codex_home_dir()
    pattern = f"rollout-*-{glob.escape(session_id)}.jsonl"
    base_names = (
        (_ARCHIVED_SESSIONS_DIR, "sessions")
        if archived
        else ("sessions", _ARCHIVED_SESSIONS_DIR)
    )
    for base_name in base_names:
        base = codex_home / base_name
        if not base.is_dir():
            continue
        try:
            for path in sorted(base.rglob(pattern), reverse=True):
                if path.is_file() and _rollout_filename_matches_thread_id(
                    path, session_id
                ):
                    return path
        except OSError:
            logger.warning("failed to search Codex rollout directory: %s", base)
    return None


def thread_has_dynamic_tool(
    thread_id: str, *, namespace: str, name: str
) -> bool:
    """Check the immutable dynamic-tool registration in a thread rollout."""
    metadata_path = _recorded_path(thread_id)
    rollout_path = _rollout_path_from_value(metadata_path)
    if rollout_path is None or not rollout_path.is_file():
        rollout_path = _stored_rollout_path_for_thread(thread_id)
    return bool(
        rollout_path is not None
        and rollout.has_dynamic_tool(
            rollout_path,
            namespace=namespace,
            name=name,
        )
    )


def _rollout_path_for_session_detail(
    session_id: str, metadata: SessionMetadata | None
) -> Path | None:
    if metadata is not None:
        return _rollout_path_from_value(metadata.codex_path)
    return _stored_rollout_path_for_thread(session_id)


def _rollout_filename_matches_thread_id(path: Path, session_id: str) -> bool:
    match = _ROLLOUT_FILENAME_RE.fullmatch(path.name)
    return match is not None and match.group("thread_id") == session_id


def _metadata_resume_for_inactive_session(
    session_id: str,
    metadata: SessionMetadata | None,
    *,
    active_instance: CodexInstance | None,
    history_message_target: int | None = None,
    allow_active_rollout: bool = False,
    active_user_identity: rollout.SessionHistoryUserIdentity | None = None,
) -> _MetadataResume | None:
    if metadata is None:
        return None
    archived = (
        _metadata_indicates_archived(metadata)
        or _metadata_rollout_path_indicates_archived(metadata)
    )
    # Archived Codex threads cannot be resumed. Their rollout remains the
    # authoritative detail source even if a stale worker row is still active.
    if (
        history_message_target is None
        and not archived
        and not allow_active_rollout
        and active_instance is not None
    ):
        return None
    rollout_path = _rollout_path_from_value(metadata.codex_path)
    if rollout_path is None:
        return None
    history_page: rollout.SessionHistoryPage | None = None
    rollout_data: rollout.SessionDetailData | None
    if history_message_target is not None:
        # Tool output can fill several pages after the last agent message.
        # Find a candidate for live replay without scanning the entire rollout.
        page_limit = 4 if active_instance is not None else 1
        for _ in range(page_limit):
            history_page = rollout.session_history_page(
                rollout_path,
                before_offset=history_page.start_offset if history_page else None,
                partial_record_end=history_page.partial_record_end if history_page else None,
                message_target=history_message_target,
                active_user_identity=active_user_identity,
            )
            if history_page is None or history_page.flat_entries or not history_page.has_older:
                break
        if history_page is None:
            return None
        rollout_data = rollout.SessionDetailData(
            flat_entries=history_page.flat_entries,
            latest_token_usage=token_usage._cached_token_usage_numbers_for_rollout(
                session_id, rollout_path
            ),
            latest_collaboration_mode=rollout.latest_collaboration_mode_bounded(
                rollout_path
            ),
            latest_model_config=rollout.latest_model_config(rollout_path),
        )
    else:
        rollout_data = _session_detail_data_for_metadata_resume(rollout_path)
        if rollout_data is None:
            return None
    assert rollout_data is not None
    thread = _metadata_thread(metadata, rollout_path=rollout_path)
    entries = tuple(
        collapse_flat_entries(
            list(rollout_data.flat_entries),
            session_id=session_id,
            leading_turn_continues=bool(
                history_page is not None
                and history_page.has_older
                and history_page.flat_entries
                and history_page.flat_entries[0].get("kind") != "user"
            ),
        )
    )
    if (
        history_page is None
        and not archived
        and not _entries_include_transcript(entries)
    ):
        return None
    model_config = rollout_data.latest_model_config or _stored_model_config_for_session(
        session_id
    )
    return _MetadataResume(
        thread=thread,
        entries=entries,
        model=model_config.model if model_config is not None else "",
        reasoning_effort=(
            model_config.reasoning_effort if model_config is not None else ""
        ),
        model_config=model_config,
        rollout_data=rollout_data,
        history_page=history_page,
    )


def _pending_resume_for_active_session(
    session_id: str,
    metadata: SessionMetadata | None,
    *,
    active_instance: CodexInstance | None,
) -> _MetadataResume | None:
    if active_instance is None:
        return None
    cwd = ""
    if active_instance.cwd:
        cwd = active_instance.cwd
    elif metadata is not None:
        cwd = metadata.cwd
    if not cwd:
        return None
    updated_at = (
        updated_at_seconds(metadata.codex_updated_at)
        if metadata is not None and metadata.codex_updated_at is not None
        else None
    )
    if updated_at is None:
        updated_at = active_instance.started_at.timestamp()
    preview = ""
    if metadata is not None and metadata.codex_preview:
        preview = metadata.codex_preview
    else:
        preview = active_instance.prompt
    thread = _MetadataThread(
        id=session_id,
        cwd=cwd,
        path=metadata.codex_path if metadata is not None else "",
        name=metadata.codex_name if metadata is not None else "",
        preview=preview,
        created_at=(
            updated_at_seconds(metadata.codex_created_at)
            if metadata is not None
            else None
        ),
        updated_at=updated_at,
        archived=False,
        thread_source=metadata.codex_thread_source if metadata is not None else "",
    )
    model_config = rollout.SessionModelConfig(
        model=active_instance.model,
        reasoning_effort=active_instance.reasoning_effort,
    )
    return _MetadataResume(
        thread=thread,
        entries=(),
        model=model_config.model,
        reasoning_effort=model_config.reasoning_effort,
        model_config=model_config,
    )


def _metadata_thread(
    metadata: SessionMetadata, *, rollout_path: Path | None = None
) -> _MetadataThread:
    path = str(rollout_path) if rollout_path is not None else metadata.codex_path
    return _MetadataThread(
        id=metadata.thread_id,
        cwd=metadata.cwd,
        path=path,
        name=metadata.codex_name,
        preview=metadata.codex_preview,
        created_at=updated_at_seconds(metadata.codex_created_at),
        updated_at=updated_at_seconds(metadata.codex_updated_at),
        archived=metadata.codex_archived
        or (rollout_path is not None and _rollout_path_is_archived(rollout_path)),
        thread_source=metadata.codex_thread_source,
    )


def _session_detail_data_for_metadata_resume(
    rollout_path: Path,
) -> rollout.SessionDetailData | None:
    try:
        return rollout.session_detail_data(rollout_path)
    except Exception:
        logger.exception(
            "failed to parse rollout %s for metadata resume; falling back to SDK turns",
            rollout_path,
        )
        return None


def _entries_include_transcript(entries: Iterable[Mapping[str, Any]]) -> bool:
    return any(entry.get("kind") in {"user", "agent"} for entry in entries)


@operation("sessions/last-model")
def _stored_model_config_for_session(
    session_id: str,
) -> rollout.SessionModelConfig | None:
    """Return the latest worker row's atomic model configuration."""
    row = (
        CodexInstance.objects.filter(thread_id=session_id)
        .order_by("-started_at", "-pk")
        .values_list("model", "reasoning_effort")
        .first()
    )
    if row is None:
        return None
    model, reasoning_effort = row
    return rollout.SessionModelConfig(
        model=model,
        reasoning_effort=reasoning_effort,
    )


@operation("sessions/clear-rollout")
def clear_rollout_cache(session_id: str) -> None:
    if SessionMetadata.objects.filter(thread_id=session_id).update(codex_path=""):
        ArchivedSessionTokenUsage.objects.filter(thread_id=session_id).delete()


@operation("sessions/remember-rollout")
def _remember_path(pk: int, path: str, archived: bool) -> None:
    SessionMetadata.objects.filter(pk=pk, codex_path="").update(
        codex_path=path, codex_archived=archived, codex_last_synced_at=timezone.now(),
    )


@operation("sessions/rollout-path")
def _recorded_path(thread_id: str) -> str | None:
    return SessionMetadata.objects.filter(thread_id=thread_id).values_list("codex_path", flat=True).first()
