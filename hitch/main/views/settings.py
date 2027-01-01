"""Settings and project management endpoints."""
import logging
import math
import re
from collections.abc import Iterable
from itertools import batched
from pathlib import Path
from typing import Any

from django.conf import settings as django_settings
from django.db import IntegrityError, transaction
from django.http import (
    HttpRequest,
    HttpResponse,
    HttpResponseBadRequest,
    JsonResponse,
)
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_http_methods
from openai_codex import CodexError

from hitch.main import caches
from hitch.main import repos as repos_module
from hitch.main.models import (
    CodexInstance,
    GlobalSettings,
    Project,
    ProjectCheckout,
    SessionMetadata,
    current_host,
)
from hitch.main.repos import same_repo_or_worktree
from hitch.main.runtime import app_server_pool, host_tasks, routing, shared, systemd_isolation
from hitch.main.runtime.api import operation
from hitch.main.sessions import session_index
from hitch.main.sessions.hitch_instructions import DEFAULT_HITCH_EXTRA_INSTRUCTIONS
from hitch.main.sessions.project_visibility import (
    _metadata_by_thread_id as _metadata_by_thread_id,
)
from hitch.main.sessions.project_visibility import (
    _settings_with_visible_selected_project,
)
from hitch.main.sessions.session_settings import (
    _authenticated_user,
    _cached_models_and_stored_settings,
    _posted_model_settings_are_unchanged,
    _reasoning_effort_values,
    _reconciled_settings,
    _rendered_settings_with_guest_effort_default,
    _save_user_settings,
    _stored_settings,
    _validate_model_and_effort_against_models,
)
from hitch.main.sessions.settings_cookies import (
    _DEFAULT_APPROVAL_MODE,
    _EXTRA_SYSTEM_PROMPT_MAX_LEN,
    _HITCH_EXTRA_INSTRUCTIONS_MAX_LEN,
    _MODEL_MAX_LEN,
    _REASONING_EFFORT_MAX_LEN,
    _VALID_APPROVAL_MODES,
    _VALID_SANDBOX_POLICIES,
    _VALID_WEB_SEARCH_MODES,
    SettingsValues,
    _apply_cookie_updates,
    _extra_system_prompt_cookie_fits,
    _hitch_extra_instructions_cookie_fits,
    _settings_cookie_updates,
    _visible_session_project_ids_cookie_fits,
)
from hitch.main.views import common

logger = logging.getLogger(__name__)

_VALID_PROJECT_AUTO_PR_MODES = {value for value, _label in Project.AUTO_PR_CHOICES}

_WORKER_MEMORY_PATTERN = r"(?:[1-9][0-9]?|100)%|[1-9][0-9]{0,6}[MmGgTt]"


def _fresh_models_data(*, enable_memories: bool) -> list[Any]:
    return caches._fetch_models_data(
        enable_memories=enable_memories, codex_cls=common.Codex
    )

def _apply_live_global_approval_mode(effective_approval_mode: str) -> None:
    explicit_override_thread_ids = SessionMetadata.all_hosts.filter(
        approval_mode__in=_VALID_APPROVAL_MODES
    ).values("thread_id")
    common._apply_live_approval_mode_to_instances(
        CodexInstance.all_hosts.filter(
            status__in=CodexInstance.ACTIVE_STATUSES,
        ).exclude(thread_id__in=explicit_override_thread_ids),
        effective_approval_mode,
    )

def _parse_disk_usage_max_percent(raw: str) -> tuple[float | None, str | None]:
    value = raw.strip()
    if not value:
        return None, "disk usage limit is required"
    try:
        percent = float(value)
    except ValueError:
        return None, "invalid disk usage limit"
    if not math.isfinite(percent) or percent < 0.1 or percent > 100:
        return None, "invalid disk usage limit"
    rounded_tenths = round(percent * 10)
    if not math.isclose(percent * 10, rounded_tenths, abs_tol=1e-9):
        return None, "invalid disk usage limit"
    return rounded_tenths / 10, None

def _associate_existing_sessions_with_project(project: Project, request: HttpRequest) -> None:
    checkout = project.local_checkout
    if checkout:
        host_tasks.run(
            current_host(), _associate_checkout, project.pk, checkout.repo_path, checkout.git_common_dir,
            _stored_settings(request).enable_memories,
        )


@host_tasks.task("projects/associate")
def _associate_checkout(project_id: int, path: str, common_dir: str, enable_memories: bool) -> None:
    try:
        with app_server_pool.borrow_codex(
            common.Codex, enable_memories=enable_memories
        ) as codex:
            threads = common._all_threads(codex)
            archived_threads = []
            try:
                archived_threads = common._all_threads(codex, archived=True)
            except CodexError:
                common.logger.warning("failed to list archived sessions while creating project")
    except CodexError:
        common.logger.warning("failed to list sessions while creating project")
        return
    matches: dict[str, tuple[str, bool, str]] = {}
    archived_ids = {getattr(thread, "id", None) for thread in archived_threads}
    for thread in [*threads, *archived_threads]:
        thread_id = getattr(thread, "id", None)
        if not isinstance(thread_id, str) or not thread_id or thread_id in matches:
            continue
        cwd = common._thread_cwd(thread)
        if not cwd or not same_repo_or_worktree(cwd, path, common_dir):
            continue
        matches[thread_id] = (
            cwd, thread_id in archived_ids or session_index._thread_is_archived(thread),
            session_index._metadata_value(getattr(thread, "thread_source", None)),
        )

    # Keep the shared SQLite writer free during discovery and between batches.
    for batch in batched(matches, 100, strict=False):
        _associate_batch(project_id, {key: matches[key] for key in batch})


def _matching_project_exists(
    repo_path: str,
    repo_common_dir: str,
    *,
    projects: Iterable[Project] | None = None,
) -> bool:
    candidates = projects if projects is not None else shared.projects()
    for project in candidates:
        if not project.repo_path:
            continue
        if project.repo_path == repo_path:
            return True
        if repo_common_dir and project.git_common_dir == repo_common_dir:
            return True
        if same_repo_or_worktree(repo_path, project.repo_path, project.git_common_dir):
            return True
    return False

def _creatable_project_repos(discovered_repos: list[str]) -> list[str]:
    creatable: list[str] = []
    projects = tuple(shared.projects())
    for repo_path in discovered_repos:
        repo_common_dir = str(common.git_common_dir(repo_path) or "")
        if _matching_project_exists(
            repo_path,
            repo_common_dir,
            projects=projects,
        ):
            continue
        creatable.append(repo_path)
    return creatable

@require_http_methods(["GET", "POST"])
def update_settings(request: HttpRequest) -> HttpResponse:
    if request.method == "GET":
        models_data, stored_settings = _cached_models_and_stored_settings(request)
        rendered_settings = _rendered_settings_with_guest_effort_default(
            request,
            stored_settings,
        )
        next_url = common._safe_next_url(request) or reverse("index")
        return render(
            request,
            "settings.html",
            {
                "settings_next_url": next_url,
                "settings_cancel_url": next_url,
                "current_worker_memory_max": systemd_isolation.saved_worker_memory_max(),
                "default_worker_memory_max": systemd_isolation.default_worker_memory_max() or "Unlimited",
                "worker_memory_pattern": _WORKER_MEMORY_PATTERN,
                **common._settings_context(
                    rendered_settings,
                    models_data,
                    preserve_current_choices=True,
                ),
            },
        )

    model = request.POST.get("model", "").strip()
    effort = request.POST.get("reasoning_effort", "").strip()
    sandbox = request.POST.get("sandbox_policy", "").strip()
    approval = request.POST.get("approval_mode", "").strip()
    extra_system_prompt = request.POST.get("extra_system_prompt", "").strip()
    posted_hitch_extra_instructions = request.POST.get("hitch_extra_instructions")
    hitch_extra_instructions = posted_hitch_extra_instructions
    if hitch_extra_instructions is not None:
        # Browsers submit textarea line endings as CRLF.
        hitch_extra_instructions = hitch_extra_instructions.replace("\r\n", "\n")
        if hitch_extra_instructions == DEFAULT_HITCH_EXTRA_INSTRUCTIONS:
            hitch_extra_instructions = None
    use_worktrees = request.POST.get("use_worktrees", "").strip()
    auto_pr = request.POST.get("auto_pr", "").strip()
    web_search_mode = request.POST.get("web_search_mode", "").strip()
    posted_disk_usage_max_percent = request.POST.get("disk_usage_max_percent")
    posted_initial_disk_usage_max_percent = request.POST.get(
        "initial_disk_usage_max_percent"
    )
    posted_show_archived = request.POST.get("show_archived_sessions")
    show_archived = (
        posted_show_archived.strip() if posted_show_archived is not None else None
    )
    selected_project, selected_project_error = common._posted_project(
        request.POST.get("selected_project", "")
    )
    if selected_project_error is not None:
        return HttpResponseBadRequest(selected_project_error)
    enable_memories = request.POST.get("enable_memories", "").strip()
    user = _authenticated_user(request)
    if len(model) > _MODEL_MAX_LEN:
        return HttpResponseBadRequest("model id is too long")
    if len(effort) > _REASONING_EFFORT_MAX_LEN:
        return HttpResponseBadRequest("invalid reasoning effort")
    if len(extra_system_prompt) > _EXTRA_SYSTEM_PROMPT_MAX_LEN:
        return HttpResponseBadRequest("extra system prompt is too long")
    if hitch_extra_instructions is not None and (
        len(hitch_extra_instructions) > _HITCH_EXTRA_INSTRUCTIONS_MAX_LEN
        or (user is None and not _hitch_extra_instructions_cookie_fits(hitch_extra_instructions))
    ):
        return HttpResponseBadRequest("Hitch extra instructions are too long")
    # The character cap above does not bound the encoded cookie size, so a
    # multibyte prompt can still overflow the browser cookie limit and be
    # silently dropped. For anonymous users the cookie is the only store, so
    # that means the setting is lost — reject it up front. Authenticated users
    # persist to the DB (the cookie is just a best-effort mirror), so a value
    # too big for the cookie still saves correctly; don't block them on it.
    if user is None and not _extra_system_prompt_cookie_fits(extra_system_prompt):
        return HttpResponseBadRequest("extra system prompt is too long")
    if sandbox and sandbox not in _VALID_SANDBOX_POLICIES:
        return HttpResponseBadRequest("invalid sandbox policy")
    # Approval mode always carries one of the dialog's values. An empty
    # form post is treated as "user picked nothing", which we snap to the
    # safe default.
    if approval and approval not in _VALID_APPROVAL_MODES:
        return HttpResponseBadRequest("invalid approval mode")
    if not approval:
        approval = _DEFAULT_APPROVAL_MODE
    if use_worktrees not in {"", "true"}:
        return HttpResponseBadRequest("invalid worktree setting")
    use_worktrees = "true" if use_worktrees == "true" else "false"
    if auto_pr not in {"", "true"}:
        return HttpResponseBadRequest("invalid auto-PR setting")
    auto_pr = "true" if auto_pr == "true" else "false"
    if web_search_mode and web_search_mode not in _VALID_WEB_SEARCH_MODES:
        return HttpResponseBadRequest("invalid web search setting")
    global_updates: dict[str, str | float] = {}
    worker_memory_max = request.POST.get("worker_memory_max")
    if worker_memory_max is not None:
        worker_memory_max = worker_memory_max.strip().upper()
        if worker_memory_max and not re.fullmatch(_WORKER_MEMORY_PATTERN, worker_memory_max):
            return HttpResponseBadRequest("invalid worker memory limit")
        if worker_memory_max != request.POST.get("initial_worker_memory_max"):
            global_updates["worker_memory_max"] = worker_memory_max
    if posted_disk_usage_max_percent is not None:
        disk_usage_max_percent, disk_usage_error = _parse_disk_usage_max_percent(
            posted_disk_usage_max_percent
        )
        if disk_usage_error is not None:
            return HttpResponseBadRequest(disk_usage_error)
        if posted_initial_disk_usage_max_percent is not None:
            initial_disk_usage_max_percent, initial_disk_usage_error = (
                _parse_disk_usage_max_percent(posted_initial_disk_usage_max_percent)
            )
            if initial_disk_usage_error is not None:
                return HttpResponseBadRequest(initial_disk_usage_error)
            if disk_usage_max_percent == initial_disk_usage_max_percent:
                disk_usage_max_percent = None
        if disk_usage_max_percent is not None:
            global_updates["disk_usage_max_percent"] = disk_usage_max_percent
    if show_archived is not None and show_archived not in {"", "true"}:
        return HttpResponseBadRequest("invalid archived sessions visibility")
    if enable_memories not in {"", "true"}:
        return HttpResponseBadRequest("invalid memories setting")
    enable_memories = "true" if enable_memories == "true" else "false"
    model_settings_unchanged = _posted_model_settings_are_unchanged(
        request,
        model=model,
        reasoning_effort=effort,
    )
    if model or effort:
        # Cross-check the posted (model, effort) pair against what Codex
        # actually offers so a malformed POST (typo, stale model id, effort
        # the chosen model doesn't support) gets a clean 400 instead of
        # quietly poisoning every subsequent turn at runtime.
        enable_memories_value = enable_memories == "true"
        catalog_is_fresh = False
        try:
            models_data = _fresh_models_data(enable_memories=enable_memories_value)
            catalog_is_fresh = True
        except Exception:
            logger.exception("failed to fetch fresh models for settings validation")
            models_data = caches._cached_models_data(
                enable_memories=enable_memories_value
            )
        if model_settings_unchanged and catalog_is_fresh:
            fresh_settings = _reconciled_settings(request, models_data).values
            model = fresh_settings.model
            effort = fresh_settings.reasoning_effort
            validate_model_settings = True
        elif model_settings_unchanged:
            # A fallback catalog cannot authoritatively reject an unchanged
            # stored choice. Preserve it until fresh metadata is available.
            validate_model_settings = False
        else:
            validate_model_settings = True
        if validate_model_settings:
            valid_efforts = set(_reasoning_effort_values(models_data))
            if effort and effort not in valid_efforts:
                return HttpResponseBadRequest("invalid reasoning effort")
            compat_error = _validate_model_and_effort_against_models(
                model, effort, models_data
            )
            if compat_error:
                return HttpResponseBadRequest(compat_error)
    stored = _stored_settings(request)
    values = SettingsValues(
        model=model,
        reasoning_effort=effort,
        sandbox_policy=sandbox,
        approval_mode=approval,
        extra_system_prompt=extra_system_prompt,
        use_worktrees=use_worktrees == "true",
        auto_pr_enabled=auto_pr == "true",
        web_search_mode=web_search_mode,
        show_archived_sessions=(
            stored.show_archived_sessions
            if show_archived is None
            else show_archived == "true"
        ),
        last_selected_repo=stored.last_selected_repo,
        selected_project_id=selected_project.pk if selected_project is not None else None,
        visible_session_project_ids=stored.visible_session_project_ids,
        show_no_project_sessions=stored.show_no_project_sessions,
        enable_memories=enable_memories == "true",
        hitch_extra_instructions=(
            stored.hitch_extra_instructions
            if posted_hitch_extra_instructions is None
            else hitch_extra_instructions
        ),
    )
    values = _settings_with_visible_selected_project(
        values, selected_project, cookie_required=user is None
    )
    if global_updates:
        GlobalSettings.objects.update_or_create(
            pk=GlobalSettings.SINGLETON_PK, defaults=global_updates
        )
    if user is not None:
        _save_user_settings(user, values)
    _apply_live_global_approval_mode(values.approval_mode)
    response = redirect(common._safe_next_url(request) or "index")
    _apply_cookie_updates(response, _settings_cookie_updates(values))
    return response

@require_http_methods(["POST"])
def update_archived_session_visibility(request: HttpRequest) -> HttpResponse:
    show_archived = request.POST.get("show_archived_sessions", "").strip()
    if show_archived not in {"", "true"}:
        return HttpResponseBadRequest("invalid archived sessions visibility")
    stored = _stored_settings(request)
    values = stored._replace(show_archived_sessions=show_archived == "true")
    user = _authenticated_user(request)
    if user is not None:
        _save_user_settings(user, values)
    response = redirect("index")
    _apply_cookie_updates(response, _settings_cookie_updates(values))
    return response

@require_http_methods(["POST"])
def update_visible_session_projects(request: HttpRequest) -> HttpResponse:
    projects = shared.projects()
    valid_project_ids = {project.pk for project in projects}
    posted_project_ids: set[int] = set()
    for raw_project_id in request.POST.getlist("visible_project"):
        try:
            project_id = int(raw_project_id)
        except ValueError:
            return HttpResponseBadRequest("invalid visible project")
        if project_id not in valid_project_ids:
            return HttpResponseBadRequest("invalid visible project")
        posted_project_ids.add(project_id)
    show_no_project = request.POST.get("show_no_project_sessions", "").strip()
    if show_no_project not in {"", "true"}:
        return HttpResponseBadRequest("invalid no repo visibility")
    visible_project_ids = tuple(
        project.pk for project in projects if project.pk in posted_project_ids
    )
    user = _authenticated_user(request)
    if user is None and not _visible_session_project_ids_cookie_fits(
        visible_project_ids
    ):
        return HttpResponseBadRequest("visible project selection is too large")
    stored = _stored_settings(request)
    values = stored._replace(
        visible_session_project_ids=visible_project_ids,
        show_no_project_sessions=show_no_project == "true",
    )
    if user is not None:
        _save_user_settings(user, values)
    response = redirect(common._safe_next_url(request) or "index")
    _apply_cookie_updates(response, _settings_cookie_updates(values))
    return response

@host_tasks.task("projects/available")
def _available_repos() -> list[str]:
    return _creatable_project_repos([str(p) for p in repos_module.discover_repos()])


@host_tasks.task("projects/inspect")
def _inspect_repo(path: str) -> tuple[str, str]:
    if path not in {str(p) for p in repos_module.discover_repos()}:
        return "", "repository must be a discovered repository"
    common_dir = str(common.git_common_dir(path) or "")
    if _matching_project_exists(path, common_dir):
        return "", "project already exists for repository"
    return common_dir, ""


@require_http_methods(["GET", "POST"])
def new_project(request: HttpRequest) -> HttpResponse:
    if request.method == "GET":
        repos = host_tasks.run(current_host(), _available_repos)
        return render(
            request,
            "project_form.html",
            {
                "repos": repos,
                "unlinked": (
                    [p for p in shared.projects() if not p.local_checkout] if django_settings.HITCH_HOSTS else []
                ),
                "name_max_len": common._PROJECT_NAME_MAX_LEN,
                "index_url": reverse("index"),
            },
        )

    name = request.POST.get("name", "").strip()
    repo_path = request.POST.get("repo_path", "").strip()
    link = request.POST.get("link_project", "")
    if name and link:
        return HttpResponseBadRequest("Choose an existing project or enter a new name")
    if not name and not link:
        return HttpResponseBadRequest("project name is required")
    if len(name) > common._PROJECT_NAME_MAX_LEN:
        return HttpResponseBadRequest("project name is too long")
    if not repo_path:
        return HttpResponseBadRequest("repository is required")
    repo_common_dir, repo_error = host_tasks.run(current_host(), _inspect_repo, repo_path)
    if repo_error:
        return HttpResponseBadRequest(repo_error)

    try:
        if link:
            project, error = common._posted_project(link)
            if not django_settings.HITCH_HOSTS or error or project is None or project.repo_path:
                return HttpResponseBadRequest("Choose an unlinked project")
            project = _link_checkout(project.pk, repo_path, repo_common_dir)
        else:
            project = _create_project(name, repo_path, repo_common_dir)
    except IntegrityError:
        return HttpResponseBadRequest("Project or repository already linked on this host")
    _associate_existing_sessions_with_project(project, request)

    stored = _stored_settings(request)
    values = stored._replace(selected_project_id=project.pk, last_selected_repo=repo_path)
    user = _authenticated_user(request)
    values = _settings_with_visible_selected_project(
        values, project, cookie_required=user is None
    )
    if user is not None:
        _save_user_settings(user, values)
    response = redirect("index")
    _apply_cookie_updates(response, _settings_cookie_updates(values))
    return response


@require_http_methods(["POST"])
def sync_project(request: HttpRequest) -> JsonResponse:
    if not django_settings.HITCH_HOSTS or request.GET.get("host") != current_host():
        return JsonResponse({"error": "Select an execution host."}, status=400)
    project, error = common._posted_project(request.POST.get("project"))
    if not project:
        return JsonResponse({"error": error or "Choose a project."}, status=400)
    host = current_host()
    if project.repo_path and host_tasks.run(host, _has_checkout, project.repo_path):
        return JsonResponse({"repo": project.repo_path})
    try:
        destination = host_tasks.run(host, _sync_destination, project.name)
        if project.local_checkout and project.repo_path != destination:
            return JsonResponse({"error": "This project is linked to a different path on this host."}, status=409)
        if any(p.pk != project.pk and p.repo_path == destination for p in shared.projects()):
            return JsonResponse({"error": "Another project is linked to this path on this host."}, status=409)
        origin = routing.project_clone_origin(project.pk)
        if not origin:
            return JsonResponse({"error": "No online checkout with a usable SSH or HTTPS origin."}, status=400)
        checkout, common_dir = host_tasks.run(host, _clone, origin, project.name)
        if not project.local_checkout:
            _link_checkout(project.pk, checkout, common_dir)
    except repos_module.ProjectSyncError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except IntegrityError:
        return JsonResponse({"error": "Project or checkout already linked. Reload to check the link."}, status=409)
    return JsonResponse({"repo": checkout})


@host_tasks.task("projects/exists")
def _has_checkout(path: str) -> bool:
    return Path(path) in repos_module.discover_repos()


@host_tasks.task("projects/destination")
def _sync_destination(name: str) -> str:
    return str(repos_module.sync_destination(name))


@host_tasks.task("projects/clone")
def _clone(origin: str, name: str) -> tuple[str, str]:
    checkout = repos_module.clone_project(origin, name)
    return str(checkout), str((checkout / ".git").resolve())


@require_http_methods(["POST"])
def edit_project(request: HttpRequest) -> HttpResponse:
    project, project_error = common._posted_project(request.POST.get("project", ""))
    if project_error is not None:
        return HttpResponseBadRequest(project_error)
    if project is None:
        return HttpResponseBadRequest("project is required")
    name = request.POST.get("name", "").strip()
    extra_system_prompt = request.POST.get("extra_system_prompt", "").strip()
    auto_pr_mode = request.POST.get("auto_pr_mode", "").strip()
    auto_pull = request.POST.get("auto_pull", "").strip()
    if not name:
        return HttpResponseBadRequest("project name is required")
    if len(name) > common._PROJECT_NAME_MAX_LEN:
        return HttpResponseBadRequest("project name is too long")
    if len(extra_system_prompt) > _EXTRA_SYSTEM_PROMPT_MAX_LEN:
        return HttpResponseBadRequest("extra system prompt is too long")
    if auto_pr_mode not in _VALID_PROJECT_AUTO_PR_MODES:
        return HttpResponseBadRequest("invalid project auto-PR setting")
    if auto_pull not in {"", "true"}:
        return HttpResponseBadRequest("invalid project auto-pull setting")
    auto_pull_enabled = auto_pull == "true"

    updates: list[str] = []
    if project.name != name:
        project.name = name
        updates.append("name")
    if project.extra_system_prompt != extra_system_prompt:
        project.extra_system_prompt = extra_system_prompt
        updates.append("extra_system_prompt")
    if project.auto_pr_mode != auto_pr_mode:
        project.auto_pr_mode = auto_pr_mode
        updates.append("auto_pr_mode")
    if project.auto_pull_enabled != auto_pull_enabled:
        project.auto_pull_enabled = auto_pull_enabled
        updates.append("auto_pull_enabled")
    if updates:
        project.save(update_fields=[*updates, "updated_at"])
    return redirect(common._safe_next_url(request) or "index")


@operation("projects/associate")
@transaction.atomic
def _associate_batch(project_id: int, matches: dict[str, tuple[str, bool, str]]) -> None:
    batch = tuple(matches)
    existing = SessionMetadata.all_hosts.only(
        "thread_id", "host_id", "project_id", "project_cleared",
        "codex_archived", "codex_archived_at", "codex_thread_source",
    ).in_bulk(batch, field_name="thread_id")
    new_rows = []
    updates = []
    for thread_id in batch:
        row = existing.get(thread_id)
        if row and (row.host_id != current_host() or row.project_id is not None or row.project_cleared):
            continue
        if row is None:
            row = SessionMetadata(thread_id=thread_id)
            new_rows.append(row)
        else:
            updates.append(row)
        cwd, archived, source = matches[thread_id]
        row.cwd = cwd
        row.project_id = project_id
        row.updated_at = timezone.now()
        if archived:
            row.codex_archived = True
            row.codex_archived_at = row.codex_archived_at or row.updated_at
        if source:
            row.codex_thread_source = source
    SessionMetadata.objects.bulk_create(new_rows)
    SessionMetadata.objects.bulk_update(updates, [
        "cwd", "project", "updated_at", "codex_archived", "codex_archived_at", "codex_thread_source",
    ])


@operation("projects/link")
@transaction.atomic
def _link_checkout(project_id: int, path: str, common_dir: str) -> Project:
    ProjectCheckout.objects.create(project_id=project_id, repo_path=path, git_common_dir=common_dir)
    return Project.objects.get(pk=project_id)


@operation("projects/create")
def _create_project(name: str, path: str, common_dir: str) -> Project:
    return Project.create_with_checkout(name=name, repo_path=path, git_common_dir=common_dir)
