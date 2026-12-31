"""The session detail page, SSE stream, and intermediate-entry endpoint."""
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from django.http import (
    FileResponse,
    Http404,
    HttpRequest,
    HttpResponse,
    JsonResponse,
    StreamingHttpResponse,
)
from django.shortcuts import render
from django.template.loader import render_to_string
from django.urls import reverse
from django.views.decorators.http import require_http_methods
from openai_codex import CodexError
from openai_codex.errors import InvalidRequestError

from hitch.main.diffs import build_worktree_diff
from hitch.main.runtime import app_server_pool, codex_pool, reconciliation, rollout, streaming
from hitch.main.runtime.input_images import image_type
from hitch.main.runtime.rollout_state import (
    _rollout_file_state_from_value,
    _RolloutFileState,
)
from hitch.main.sessions import session_images, subagents
from hitch.main.sessions.entry_render import (
    collapse_flat_entries,
)
from hitch.main.sessions.project_visibility import (
    _metadata_by_thread_id as _metadata_by_thread_id,
)
from hitch.main.sessions.session_entry_display import (
    _active_history_user_identity,
    _active_instance_for,
    _active_stream_owns_turn,
    _trim_in_progress_turn,
)
from hitch.main.sessions.session_resume import (
    _entries_include_transcript,
    _rollout_path_for_session_detail,
    _session_detail_metadata,
    _stored_rollout_path_for_thread,
)
from hitch.main.sessions.session_settings import _stored_settings
from hitch.main.views import common

logger = logging.getLogger(__name__)


def session(request: HttpRequest, session_id: str) -> HttpResponse:
    return common._render_session_detail(request, session_id)


@require_http_methods(["GET"])
def session_image(request: HttpRequest, session_id: str, key: str) -> FileResponse:
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise Http404
    try:
        image = session_images.snapshot_path(session_id, key).open("rb")
    except OSError as exc:
        raise Http404 from exc
    content_type = image_type(image.read(12))
    if not content_type:
        image.close()
        raise Http404
    image.seek(0)
    response = FileResponse(image, content_type=content_type)
    response["Content-Security-Policy"] = "default-src 'none'; sandbox"
    response["Cross-Origin-Resource-Policy"] = "same-origin"
    response["X-Content-Type-Options"] = "nosniff"
    response["Cache-Control"] = "no-store"
    return response


@require_http_methods(["GET"])
def session_diff(request: HttpRequest, session_id: str) -> HttpResponse:
    reconciliation.reconcile_dead_for_thread(session_id)
    if _active_instance_for(session_id) is not None:
        return common._prevent_stale_cache(HttpResponse(
            "The diff is available after the running turn finishes.", status=409,
        ))
    metadata = _session_detail_metadata(session_id)
    cwd: str | None
    if metadata is not None:
        cwd = metadata.cwd
    else:
        try:
            resumed = app_server_pool.run_borrowed_op_with_retry(
                common.Codex,
                lambda codex: codex._client.thread_read(session_id, include_turns=False),
                enable_memories=_stored_settings(request).enable_memories,
            )
        except InvalidRequestError as exc:
            raise Http404("session not found") from exc
        cwd = common._thread_cwd(resumed.thread)
    diff_view = build_worktree_diff(cwd)
    if diff_view.error:
        return common._prevent_stale_cache(HttpResponse(diff_view.error, status=503))
    return common._prevent_stale_cache(render(
        request, "_session_diff.html", {"diff_view": diff_view},
    ))


@require_http_methods(["GET"])
def session_agents(request: HttpRequest, session_id: str) -> HttpResponse:
    try:
        agents = subagents.list_subagents(session_id)
    except (CodexError, OSError, ValueError):
        logger.exception("failed to list subagents for %s", session_id)
        return common._prevent_stale_cache(JsonResponse({"error": "Unable to load agents. Try again."}, status=503))
    data: dict[str, Any] = {
        "agents": [
            {"id": agent.id, "name": agent.name, "role": agent.role, "parent_id": agent.parent_id}
            for agent in agents
        ],
    }
    selected = request.GET.get("agent", "")
    if selected:
        agent = next((agent for agent in agents if agent.id == selected), None)
        if agent is None:
            raise Http404("subagent not found")
        path = Path(agent.path) if agent.path else None
        if path is None or not path.is_file():
            path = _stored_rollout_path_for_thread(agent.id)
        before: int | None = None
        record_end: int | None = None
        try:
            if "before" in request.GET:
                before = int(request.GET["before"])
            if "record_end" in request.GET:
                record_end = int(request.GET["record_end"])
        except ValueError as exc:
            raise Http404("history page not found") from exc
        if (before is not None and before < 0) or (
            record_end is not None and (before is None or record_end <= before)
        ):
            raise Http404("history page not found")
        page = None
        flat_entries: list[dict[str, Any]] = []
        if path is not None:
            try:
                size = path.stat().st_size
                if (before is not None and before > size) or (record_end is not None and record_end > size):
                    raise Http404("history page not found")
                if before is None and (
                    request.GET.get("history") == "all" or size < common._SESSION_HISTORY_MIN_BYTES
                ):
                    detail = rollout.session_stage_data(path)
                    if detail is None:
                        raise OSError("Unable to read subagent transcript")
                    flat_entries = list(detail.entries)
                else:
                    page = rollout.session_history_page(
                        path, before_offset=before, partial_record_end=record_end,
                        message_target=common._SESSION_HISTORY_MESSAGE_TARGET,
                    )
                    if page is None:
                        raise OSError("Unable to read subagent history")
                    flat_entries = list(page.flat_entries)
            except OSError:
                return common._prevent_stale_cache(JsonResponse({"error": "Unable to read subagent."}, status=503))
        if page is None and before is not None:
            raise Http404("history page not found")
        next_url = ""
        if page is not None and page.has_older:
            params: dict[str, str | int] = {"agent": agent.id, "before": page.start_offset}
            if page.partial_record_end is not None:
                params["record_end"] = page.partial_record_end
            next_url = f"{reverse('session_agents', args=[session_id])}?{urlencode(params)}"
        # Subagent activity groups stay inline; their commands use the same
        # stable source identities as the main transcript.
        entries = [
            common._lazy_command_preview(entry, agent.id)
            for entry in collapse_flat_entries(flat_entries, session_id=agent.id)
        ]
        data.update(
            selected=agent.id,
            name=agent.name,
            role=agent.role,
            next_url=next_url,
            partial=page is not None,
            html=render_to_string(
                "_session_entries.html",
                {"entries": entries},
                request=request,
            ),
        )
    return common._prevent_stale_cache(JsonResponse(data))


@require_http_methods(["GET"])
def session_history(request: HttpRequest, session_id: str) -> HttpResponse:
    """Return one older, bounded conversation-preview fragment."""
    metadata = _session_detail_metadata(session_id)
    rollout_path = _rollout_path_for_session_detail(session_id, metadata)
    rollout_state = _rollout_file_state_from_value(
        str(rollout_path) if rollout_path is not None else None
    )
    if rollout_state is None:
        raise Http404("session not found")
    try:
        before_offset = int(request.GET.get("before", ""))
        raw_record_end = request.GET.get("record_end", "")
        partial_record_end = int(raw_record_end) if raw_record_end else None
    except ValueError as exc:
        raise Http404("history page not found") from exc
    active_instance = _active_instance_for(session_id)
    active_user_identity = _active_history_user_identity(active_instance)
    # The parent page selects one transcript source for its whole lifecycle.
    # Fragments inherit that choice; only direct or legacy fragment URLs need
    # to detect ownership from the current worker state.
    raw_transcript_owner = request.GET.get("transcript_owner", "")
    if raw_transcript_owner == common._ACTIVE_TRANSCRIPT_OWNER_STREAM:
        active_stream_owns_turn = True
        active_transcript_owner = raw_transcript_owner
    elif raw_transcript_owner == common._ACTIVE_TRANSCRIPT_OWNER_ROLLOUT:
        active_stream_owns_turn = False
        active_transcript_owner = raw_transcript_owner
    else:
        active_stream_owns_turn = _active_stream_owns_turn(active_instance)
        if active_instance is None:
            active_transcript_owner = ""
        elif active_stream_owns_turn:
            active_transcript_owner = common._ACTIVE_TRANSCRIPT_OWNER_STREAM
        else:
            active_transcript_owner = common._ACTIVE_TRANSCRIPT_OWNER_ROLLOUT
    page = rollout.session_history_page(
        rollout_state.path,
        before_offset=before_offset,
        partial_record_end=partial_record_end,
        message_target=common._SESSION_HISTORY_MESSAGE_TARGET,
        active_user_identity=active_user_identity if active_stream_owns_turn else None,
    )
    if page is None:
        raise Http404("history page not found")
    newer_turn_continues = request.GET.get("newer_turn") == "continued"
    leading_turn_continues = bool(
        page.has_older
        and page.flat_entries
        and page.flat_entries[0].get("kind") != "user"
    )
    entries = list(
        collapse_flat_entries(
            list(page.flat_entries),
            session_id=session_id,
            leading_turn_continues=leading_turn_continues,
            trailing_turn_continues=newer_turn_continues,
        )
    )
    entries = _trim_in_progress_turn(
        entries,
        active_instance,
        active_turn_unresolved=page.active_turn_unresolved,
        active_stream_owns_turn=active_stream_owns_turn,
    )
    response = render(
        request,
        "_session_history_page.html",
        {
            "entries": entries,
            "history_next_url": (
                common._session_history_url(
                    session_id,
                    before_offset=page.start_offset,
                    partial_record_end=page.partial_record_end,
                    newer_turn_continues=(
                        page.flat_entries[0].get("kind") != "user"
                        if page.flat_entries
                        else newer_turn_continues
                    ),
                    active_transcript_owner=active_transcript_owner,
                )
                if page.has_older
                else ""
            ),
        },
    )
    return common._prevent_stale_cache(response)


def _cached_intermediate_detail(
    *,
    session_id: str,
    rollout_state: _RolloutFileState,
    entry_index: int,
) -> dict[str, Any] | None:
    key = common._intermediate_detail_cache_key(
        session_id=session_id,
        rollout_state=rollout_state,
        entry_index=entry_index,
    )
    with common._INTERMEDIATE_DETAIL_CACHE_LOCK:
        entry = common._INTERMEDIATE_DETAIL_CACHE.get(key)
        if entry is not None:
            common._INTERMEDIATE_DETAIL_CACHE.move_to_end(key)
        return entry

@require_http_methods(["GET"])
def session_intermediate(
    request: HttpRequest, session_id: str, entry_index: int
) -> HttpResponse:
    if entry_index < 0:
        raise Http404("intermediate entry not found")
    entry = _rollout_entry_for_detail(
        request, session_id,
        entry_index=entry_index,
    )
    if entry.get("kind") != "intermediate":
        raise Http404("intermediate entry not found")
    response = render(request, "_session_intermediate_body.html", {
        "entry": common._lazy_command_preview(entry, session_id),
    })
    # The body depends on the current rollout contents; with no validators a
    # browser may heuristically cache this lazily-fetched fragment and show a
    # stale block after the rollout entry changes.
    return common._prevent_stale_cache(response)


@require_http_methods(["GET"])
def session_command(request: HttpRequest, session_id: str) -> HttpResponse:
    command_id = request.GET.get("id", "")
    if not command_id:
        raise Http404("command not found")
    state = _detail_rollout_state(request, session_id)
    data = rollout.session_stage_data(state.path)
    if data is not None:
        for entry in data.entries:
            if entry.get("type") == "commandExecution" and entry.get("command_id") == command_id:
                return common._prevent_stale_cache(HttpResponse(
                    entry["detail"], content_type="text/plain; charset=utf-8",
                ))
    raise Http404("command not found")


def _detail_rollout_state(request: HttpRequest, session_id: str) -> _RolloutFileState:
    metadata = _session_detail_metadata(session_id)
    path = _rollout_path_for_session_detail(session_id, metadata)
    state = _rollout_file_state_from_value(str(path) if path is not None else None)
    if state is None:
        try:
            snapshot = app_server_pool.run_borrowed_op_with_retry(
                common.Codex,
                lambda codex: codex._client.thread_read(session_id, include_turns=False),
                enable_memories=_stored_settings(request).enable_memories,
            )
        except InvalidRequestError as exc:
            raise Http404("session not found") from exc
        state = _rollout_file_state_from_value(getattr(snapshot.thread, "path", None))
    if state is None:
        raise Http404("session not found")
    return state


def _rollout_entry_for_detail(
    request: HttpRequest, session_id: str, *, entry_index: int
) -> dict[str, Any]:
    rollout_state = _detail_rollout_state(request, session_id)
    cached = _cached_intermediate_detail(
        session_id=session_id,
        rollout_state=rollout_state,
        entry_index=entry_index,
    )
    if cached is not None:
        return cached
    try:
        rollout_data = rollout.session_detail_data(rollout_state.path)
    except Exception as exc:
        common.logger.exception(
            "failed to parse rollout %s for intermediate detail", rollout_state.path
        )
        raise Http404("intermediate entry not found") from exc
    if rollout_data is None:
        raise Http404("session not found")
    entries = list(collapse_flat_entries(list(rollout_data.flat_entries)))
    if not _entries_include_transcript(entries):
        raise Http404("session not found")
    if entry_index < 0 or entry_index >= len(entries):
        raise Http404("intermediate entry not found")
    entry = entries[entry_index]
    if entry.get("kind") == "intermediate":
        common._cache_intermediate_detail(
            session_id=session_id,
            rollout_state=rollout_state,
            entry_index=entry_index,
            entry=entry,
        )
    return entry

@require_http_methods(["GET"])
def session_stream(request: HttpRequest, session_id: str) -> StreamingHttpResponse:
    """SSE endpoint that mirrors the active worker's events file to the browser.

    When no worker is active the connection emits one heartbeat and asks the
    client to reconnect after a short delay. This shows ``connected, idle``
    without consuming a blocking WSGI thread for the lifetime of every tab.

    The page passes its render-time view of the session state on the URL
    (``baseline`` = latest ``CodexInstance.pk``, ``active`` = the active
    worker's pk if any). If either differs from what the database shows
    when SSE opens, the page is by definition stale (e.g. a worker was
    spawned/completed in the gap, or has already finished by the time
    the browser opens SSE) — we force an immediate reload so the DOM
    matches reality before any item events start flowing.
    """
    baseline_param = request.GET.get("baseline", "")
    active_param = request.GET.get("active", "")
    active = _active_instance_for(session_id)
    # Idle clients reconnect frequently to detect state changes. Keep unchanged
    # idle probes read-only; active streams still reconcile before routing so a
    # a dead worker cannot leave the page stuck in working state.
    if active is not None:
        reconciliation.reconcile_dead_for_thread(session_id)
        reconciliation.reconcile_dead_if_due()
        active = _active_instance_for(session_id)

    current_latest = codex_pool.latest_id_for_thread(session_id)
    current_latest_str = str(current_latest) if current_latest is not None else ""
    current_active_str = str(active.pk) if active is not None else ""
    if (
        baseline_param != current_latest_str
        or active_param != current_active_str
    ):
        response = StreamingHttpResponse(
            streaming.reload_stream(), content_type="text/event-stream"
        )
    elif active is not None:
        try:
            transcript_after = int(request.GET.get("transcript_after", "0"))
        except ValueError:
            transcript_after = 0
        response = StreamingHttpResponse(
            streaming.capacity_limited_stream(
                streaming.stream_for_instance(active, transcript_after=transcript_after),
            ),
            content_type="text/event-stream",
        )
    else:
        response = StreamingHttpResponse(
            streaming.idle_stream(session_id),
            content_type="text/event-stream",
        )
    # Discourage proxies from buffering: SSE depends on every frame reaching
    # the client immediately, not coalesced into a single response body.
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    return response
