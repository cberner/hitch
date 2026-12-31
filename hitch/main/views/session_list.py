"""Session list pages: index, swarm, and usage."""
from dataclasses import dataclass
from typing import Any, NamedTuple

from django.core.paginator import Paginator
from django.db import transaction
from django.db.models import Count, Max, Q, QuerySet
from django.http import (
    Http404,
    HttpRequest,
    HttpResponse,
    JsonResponse,
)
from django.shortcuts import get_object_or_404, redirect, render
from django.template.loader import render_to_string
from django.urls import reverse
from django.views.decorators.http import require_http_methods
from openai_codex import CodexError

from hitch.main.models import (
    Project,
    SessionMetadata,
    SwarmBoard,
)
from hitch.main.runtime import app_server_pool, reconciliation
from hitch.main.sessions import agent_status, session_index
from hitch.main.sessions.project_visibility import (
    _filter_session_metadata_by_project_visibility,
    _session_list_title,
    _session_project_visibility_context,
)
from hitch.main.sessions.project_visibility import (
    _metadata_by_thread_id as _metadata_by_thread_id,
)
from hitch.main.sessions.session_cursor import (
    _index_cursor_sort_key,
    _is_index_cursor,
)
from hitch.main.sessions.session_metadata_display import (
    _index_cursor_for_session,
    _non_negative_int,
    _session_index_sort_key,
    _session_row_for_metadata,
    _sorted_visible_index_rows,
)
from hitch.main.sessions.session_settings import (
    _cached_models_and_settings,
    _selected_project_for_settings,
    _session_project_visibility_for_settings,
    _stored_settings,
)
from hitch.main.sessions.session_stage_refresh import (
    _attach_session_stage_context,
)
from hitch.main.sessions.settings_cookies import (
    SessionProjectVisibility,
    SettingsValues,
    _apply_cookie_updates,
)
from hitch.main.views import common


class SessionListPage(NamedTuple):
    sessions: list[dict[str, Any]]
    next_cursor: str
    next_offset: int
    next_done: bool
    include_archived_source: bool
    archived_next_cursor: str
    archived_next_offset: int
    archived_next_done: bool

@dataclass
class _SessionListQuery:
    """Project filters for one session-list page."""

    current_project: Project | None
    project_visibility: SessionProjectVisibility | None

_SESSION_PAGE_SIZE = 50

def _session_list_page(
    codex: common.Codex,
    request: HttpRequest,
    *,
    current_settings: SettingsValues,
    projects: list[Project],
    current_project: Project | None,
    project_visibility: SessionProjectVisibility | None,
) -> SessionListPage:
    query = _SessionListQuery(current_project, project_visibility)
    required_archived = current_settings.show_archived_sessions
    active_complete = session_index.is_complete(archived=False)
    archived_complete = (
        not required_archived or session_index.is_complete(archived=True)
    )
    if not active_complete or not archived_complete:
        try:
            session_index.refresh_from_codex(
                codex,
                projects=projects,
                include_active=not active_complete,
                include_archived=required_archived and not archived_complete,
                max_pages=None,
            )
        except CodexError:
            common.logger.warning(
                "failed to initialize the session index; rendering indexed sessions"
            )
    request_uses_index_cursor = _request_uses_index_cursor(request)
    refresh_active = (
        not request_uses_index_cursor
        and (
            session_index.should_refresh(archived=False)
            or session_index.has_pending_pages(archived=False)
        )
    )
    refresh_archived = (
        not request_uses_index_cursor
        and current_settings.show_archived_sessions
        and (
            session_index.should_refresh(archived=True)
            or session_index.has_pending_pages(archived=True)
        )
    )
    if refresh_active or refresh_archived:
        try:
            refresh_result = session_index.refresh_from_codex(
                codex,
                projects=projects,
                include_active=refresh_active,
                include_archived=refresh_archived,
                max_pages=1,
            )
        except CodexError:
            common.logger.warning(
                "failed to refresh the session index; rendering indexed sessions"
            )
            refresh_result = None
        if (
            refresh_result is not None
            and (
                refresh_result.active_next_cursor
                or (required_archived and refresh_result.archived_next_cursor)
            )
        ):
            common._schedule_session_index_refresh(
                enable_memories=current_settings.enable_memories,
                include_active=bool(refresh_result.active_next_cursor),
                include_archived=bool(
                    required_archived and refresh_result.archived_next_cursor
                ),
            )
    return _session_list_page_from_index(
        request, query, show_archived=current_settings.show_archived_sessions
    )

def _request_uses_index_cursor(request: HttpRequest) -> bool:
    return _is_index_cursor(request.GET.get("cursor", ""))

def _session_index_sources_complete(*, include_archived: bool) -> bool:
    if not session_index.is_complete(archived=False):
        return False
    return not include_archived or session_index.is_complete(archived=True)

def _session_list_page_from_warm_index(
    request: HttpRequest,
    *,
    current_settings: SettingsValues,
    projects: list[Project],
    current_project: Project | None,
    project_visibility: SessionProjectVisibility | None,
    allow_refresh_needed: bool = False,
) -> SessionListPage | None:
    required_archived = current_settings.show_archived_sessions
    if not _session_index_sources_complete(include_archived=required_archived):
        return None

    query = _SessionListQuery(current_project, project_visibility)
    request_uses_index_cursor = _request_uses_index_cursor(request)
    refresh_active = (
        not request_uses_index_cursor
        and (
            session_index.should_refresh(archived=False)
            or session_index.has_pending_pages(archived=False)
        )
    )
    refresh_archived = (
        not request_uses_index_cursor
        and required_archived
        and (
            session_index.should_refresh(archived=True)
            or session_index.has_pending_pages(archived=True)
        )
    )
    if (refresh_active or refresh_archived) and not allow_refresh_needed:
        common._schedule_session_index_refresh(
            enable_memories=current_settings.enable_memories,
            include_active=refresh_active,
            include_archived=refresh_archived,
        )
    return _session_list_page_from_index(
        request, query, show_archived=current_settings.show_archived_sessions
    )

def _session_list_page_from_index(
    request: HttpRequest,
    query: _SessionListQuery,
    *,
    show_archived: bool,
) -> SessionListPage:
    rows = session_index.indexed_sessions()
    if query.project_visibility is not None:
        rows = _filter_session_metadata_by_project_visibility(
            rows, query.project_visibility
        )
    elif query.current_project is not None:
        rows = rows.filter(project=query.current_project)
    if not show_archived:
        rows = rows.filter(codex_archived=False)
    rows = rows.filter(~Q(codex_thread_source="subagent") | Q(promoted=True))
    sessions = _sorted_visible_index_rows(rows)
    index_cursor = _index_cursor_sort_key(request.GET.get("cursor", ""))
    if index_cursor is not None:
        sessions = [
            session
            for session in sessions
            if _session_index_sort_key(session) < index_cursor
        ]
        offset = 0
    else:
        offset = _non_negative_int(request.GET.get("offset", ""))
    page_sort_rows = sessions[offset : offset + _SESSION_PAGE_SIZE]
    page_thread_ids = [str(session["id"]) for session in page_sort_rows]
    metadata_by_thread_id = {metadata.thread_id: metadata for metadata in rows.filter(thread_id__in=page_thread_ids)}
    page = [
        _session_row_for_metadata(metadata)
        for thread_id in page_thread_ids
        if (metadata := metadata_by_thread_id.get(thread_id)) is not None
    ]
    next_offset = offset + len(page_sort_rows)
    done = next_offset >= len(sessions)
    next_cursor = "" if done or not page else _index_cursor_for_session(page[-1])
    return SessionListPage(
        sessions=page,
        next_cursor=next_cursor,
        next_offset=0 if next_cursor else (next_offset if not done else 0),
        next_done=done,
        include_archived_source=False,
        archived_next_cursor="",
        archived_next_offset=0,
        archived_next_done=True,
    )

def _next_sessions_url(request: HttpRequest, page: SessionListPage) -> str:
    if (
        page.next_done
        and (not page.include_archived_source or page.archived_next_done)
    ):
        return ""
    params = request.GET.copy()
    _set_cursor_params(
        params, "cursor", page.next_cursor, page.next_offset, page.next_done
    )
    if page.include_archived_source:
        _set_cursor_params(
            params,
            "archived_cursor",
            page.archived_next_cursor,
            page.archived_next_offset,
            page.archived_next_done,
        )
    else:
        _clear_cursor_params(params, "archived_cursor")
    return f"{request.path}?{params.urlencode()}"

def _set_cursor_params(
    params: Any, cursor_param: str, cursor: str, offset: int, done: bool
) -> None:
    offset_param = _cursor_offset_param(cursor_param)
    done_param = _cursor_done_param(cursor_param)
    if done:
        params.pop(cursor_param, None)
        params.pop(offset_param, None)
        params[done_param] = "1"
        return
    params.pop(done_param, None)
    if cursor:
        params[cursor_param] = cursor
        if offset > 0:
            params[offset_param] = str(offset)
        else:
            params.pop(offset_param, None)
        return
    params.pop(cursor_param, None)
    if offset > 0:
        params[offset_param] = str(offset)
    else:
        params.pop(offset_param, None)

def _clear_cursor_params(params: Any, cursor_param: str) -> None:
    params.pop(cursor_param, None)
    params.pop(_cursor_offset_param(cursor_param), None)
    params.pop(_cursor_done_param(cursor_param), None)

def _cursor_offset_param(cursor_param: str) -> str:
    if cursor_param == "cursor":
        return "offset"
    return f"{cursor_param.removesuffix('_cursor')}_offset"

def _cursor_done_param(cursor_param: str) -> str:
    if cursor_param == "cursor":
        return "done"
    return f"{cursor_param.removesuffix('_cursor')}_done"

def _session_list_page_from_codex_or_warm_index(
    request: HttpRequest,
    *,
    current_settings: SettingsValues,
    projects: list[Project],
    current_project: Project | None,
    project_visibility: SessionProjectVisibility | None,
) -> SessionListPage:
    try:
        with app_server_pool.borrow_codex(
            common.Codex, enable_memories=current_settings.enable_memories
        ) as codex:
            return _session_list_page(
                codex,
                request,
                current_settings=current_settings,
                projects=projects,
                current_project=current_project,
                project_visibility=project_visibility,
            )
    except CodexError:
        fallback = _session_list_page_from_warm_index(
            request,
            current_settings=current_settings,
            projects=projects,
            current_project=current_project,
            project_visibility=project_visibility,
            allow_refresh_needed=True,
        )
        if fallback is None:
            raise
        common.logger.warning("failed to open live session list; rendering cached sessions")
        return fallback

def index(request: HttpRequest) -> HttpResponse:
    # Sweep workers whose pid is gone: a Popen that crashed before a worker
    # could record its terminal status (or a row stuck in ``starting``)
    # otherwise stays pending forever, since we don't run a periodic task.
    reconciliation.reconcile_dead_if_due()
    models_data, resolved_settings = _cached_models_and_settings(request)
    current_settings = resolved_settings.values
    cookie_updates = resolved_settings.cookie_updates
    projects = list(Project.objects.all())
    current_project = _selected_project_for_settings(current_settings, projects)
    session_project_visibility = _session_project_visibility_for_settings(
        current_settings, projects
    )
    session_page = _session_list_page_from_warm_index(
        request,
        current_settings=current_settings,
        projects=projects,
        current_project=current_project,
        project_visibility=session_project_visibility,
    )
    if session_page is None:
        session_page = _session_list_page_from_codex_or_warm_index(
            request,
            current_settings=current_settings,
            projects=projects,
            current_project=current_project,
            project_visibility=session_project_visibility,
        )
    _attach_session_stage_context(session_page.sessions)
    settings_context = common._settings_context(current_settings, models_data)
    response = render(
        request,
        "_session_list_content.html" if request.headers.get("X-Hitch-Refresh") == "sessions" else "index.html",
        {
            "sessions": session_page.sessions,
            "next_sessions_url": _next_sessions_url(request, session_page),
            "has_projects": bool(projects),
            "archived_visibility_url": reverse("update_archived_session_visibility"),
            "login_url": reverse("login"),
            "register_url": reverse("register"),
            "current_show_archived_sessions": current_settings.show_archived_sessions,
            "current_project": current_project,
            "session_list_title": _session_list_title(
                session_project_visibility, projects
            ),
            "name_max_len": common._NAME_MAX_LEN,
            "display_title_max_len": session_index.DISPLAY_TITLE_MAX_LEN,
            "show_new_session_controls": True,
            **settings_context,
            **_session_project_visibility_context(
                session_project_visibility, projects
            ),
        },
    )
    _apply_cookie_updates(response, cookie_updates)
    return common._prevent_stale_cache(response)

@require_http_methods(["GET"])
def usage(request: HttpRequest) -> HttpResponse:
    usage_context = common._usage_context(request)
    response = render(request, "usage.html", usage_context.template_context)
    _apply_cookie_updates(response, usage_context.cookie_updates)
    return common._prevent_stale_cache(response)


@require_http_methods(["GET"])
def usage_refresh(request: HttpRequest) -> HttpResponse:
    usage_context = common._usage_context(request)
    context = usage_context.template_context
    context["show_project_usage_summary"] = request.GET.get("profile") == "1"
    response = JsonResponse({
        "html": render_to_string("_usage_sections.html", context, request=request),
        "should_poll": context["usage_should_poll"],
        "cursor": context["usage_cursor"],
    })
    _apply_cookie_updates(response, usage_context.cookie_updates)
    return common._prevent_stale_cache(response)

def _visible_swarm_boards(visibility: SessionProjectVisibility) -> QuerySet[SwarmBoard]:
    boards = SwarmBoard.with_participants()
    if visibility.project_ids is not None:
        boards = boards.filter(project_id__in=visibility.project_ids)
    return boards


@require_http_methods(["POST"])
@transaction.atomic
def archive_swarm_board(request: HttpRequest, board_id: int) -> HttpResponse:
    visibility = _session_project_visibility_for_settings(_stored_settings(request), list(Project.objects.all()))
    board = get_object_or_404(_visible_swarm_boards(visibility), pk=board_id)
    if board.can_archive_from_page:
        board.archive()
    return redirect(reverse("swarm", query={"board": board.pk}, fragment="conversation"))


@require_http_methods(["GET"])
def swarm(request: HttpRequest) -> HttpResponse:
    visibility = _session_project_visibility_for_settings(_stored_settings(request), list(Project.objects.all()))
    sessions = SessionMetadata.all_hosts.filter(
        Q(promoted=True) | ~Q(codex_thread_source="subagent"), codex_archived=False,
    )
    sessions = _filter_session_metadata_by_project_visibility(sessions, visibility)
    boards = _visible_swarm_boards(visibility).select_related("project").annotate(
        latest=Max("messages__created_at"), total=Count("messages"),
    ).order_by("-latest", "-pk")
    channels = list(boards)
    selected = next((row for row in channels if str(row.pk) == request.GET.get("board")), None)
    if "board" in request.GET and selected is None:
        raise Http404
    if selected is None and channels:
        selected = next((row for row in channels if not row.archived), channels[0])
    page = None
    if selected:
        messages = selected.messages.select_related("sender").order_by("-pk")
        page = Paginator(messages, 50).get_page(request.GET.get("page"))
    template = "_swarm_conversations.html" if request.GET.get("fragment") == "1" else "swarm.html"
    return common._prevent_stale_cache(render(request, template, {
        "settings_url": reverse("update_settings"),
        "active_sessions": agent_status.for_swarm(sessions),
        "groups": [
            ("Message boards", [row for row in channels if not row.first_id and not row.archived]),
            ("Direct messages", [row for row in channels if row.first_id and not row.archived]),
            ("Archived conversations", [row for row in channels if row.archived]),
        ],
        "selected": selected,
        "page": page,
    }))
