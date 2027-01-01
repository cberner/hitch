"""The new-session page and start flow."""

from pathlib import Path
from typing import Any, NamedTuple

from django.conf import settings as django_settings
from django.core.files.uploadedfile import SimpleUploadedFile, UploadedFile
from django.http import (
    Http404,
    HttpRequest,
    HttpResponse,
    HttpResponseBadRequest,
)
from django.shortcuts import redirect, render
from django.urls import reverse
from django.views.decorators.http import require_http_methods
from pydantic import BaseModel, ConfigDict

from hitch.main import caches
from hitch.main import repos as repos_module
from hitch.main.context_processors import server_git_hash
from hitch.main.models import (
    Project,
    RecentPrompt,
    current_host,
)
from hitch.main.runtime import codex_pool, host_tasks, reconciliation, routing, shared
from hitch.main.runtime.api import operation
from hitch.main.runtime.input_images import (
    _limit_input_image_uploads,
)
from hitch.main.sessions import agent_tasks, session_index
from hitch.main.sessions.hitch_instructions import hitch_instructions_for_turn
from hitch.main.sessions.project_visibility import (
    _metadata_by_thread_id as _metadata_by_thread_id,
)
from hitch.main.sessions.prompt_history import remember_initial_prompt
from hitch.main.sessions.session_settings import (
    _BARE_REPO_PROJECT_VALUE,
    _authenticated_user,
    _cached_models_and_settings,
    _effective_auto_pr_enabled,
    _effective_sandbox_policy,
    _effort_option_value,
    _is_managed_session_cwd,
    _model_default_effort,
    _new_session_form_context,
    _reasoning_effort_values,
    _rendered_settings_with_guest_effort_default,
    _resolved_settings,
    _save_user_settings,
    _selected_project_for_settings,
    _stored_settings,
    _validate_model_and_effort_against_models,
)
from hitch.main.sessions.settings_cookies import (
    _LAST_SELECTED_REPO_COOKIE,
    _MANAGED_WORKTREE_DEFAULT_SANDBOX_POLICY,
    _MODEL_MAX_LEN,
    _REASONING_EFFORT_MAX_LEN,
    _VALID_WEB_SEARCH_MODES,
    SettingsValues,
    _apply_cookie_updates,
    _settings_cookie_updates,
)
from hitch.main.views import common
from hitch.main.worktrees import (
    ManagedWorktree,
    WorktreeCleanupError,
    WorktreeCreationError,
)


class _NewSessionTarget(NamedTuple):
    cwd: str
    project: Project | None
    project_cleared: bool
    requires_discovered_repo: bool


@host_tasks.task("sessions/options")
def _session_options(enable_memories: bool) -> tuple[list[str], list[dict[str, Any]]]:
    reconciliation.reconcile_dead_if_due()
    return [str(p) for p in repos_module.discover_repos()], _model_catalog(enable_memories, fresh=False)


def _model_catalog(enable_memories: bool, fresh: bool) -> list[dict[str, Any]]:
    models = _start_models(enable_memories) if fresh else caches._cached_models_for_session_detail(
        enable_memories=enable_memories
    )
    return [
        {
            "id": m.id, "display_name": m.display_name, "is_default": m.is_default,
            "default_reasoning_effort": _model_default_effort(m),
            "supported_reasoning_efforts": [
                _effort_option_value(option) for option in m.supported_reasoning_efforts or []
            ],
        }
        for m in models
    ]


def _start_models(enable_memories: bool) -> list[Any]:
    if caches._models_cache_has_value(enable_memories=enable_memories) and not caches._models_refresh_needed(
        enable_memories=enable_memories
    ):
        models_data = caches._cached_models_data(enable_memories=enable_memories)
        if models_data:
            return models_data

    return caches._fetch_models_data(enable_memories=enable_memories, codex_cls=common.Codex)


class _Preflight(BaseModel):
    available: bool
    managed: bool = False
    inferred_project_id: int | None = None
    models: list[dict[str, Any]] = []


@host_tasks.task("sessions/preflight")
def _preflight(cwd: str, discover: bool, infer_project: bool, enable_memories: bool) -> _Preflight:
    # Only raw paths require a discovery scan. Project paths come from the server.
    if discover:
        if cwd not in {str(p) for p in repos_module.discover_repos()}:
            return _Preflight(available=False)
    elif django_settings.HITCH_HOSTS and not (Path(cwd) / ".git").exists():
        return _Preflight(available=False)
    project = common._project_for_cwd(cwd, shared.projects()) if infer_project else None
    return _Preflight(
        available=True, managed=_is_managed_session_cwd(cwd),
        inferred_project_id=project.pk if project else None,
        models=_model_catalog(enable_memories, fresh=True),
    )


def _posted_new_session_target(request: HttpRequest) -> tuple[_NewSessionTarget | None, str | None]:
    raw_project = request.POST.get("project")
    if raw_project is None or raw_project.strip() == _BARE_REPO_PROJECT_VALUE:
        cwd = request.POST.get("cwd", "").strip()
        return _NewSessionTarget(cwd, None, raw_project is not None, True), None

    value = raw_project.strip()
    if not value:
        return None, "project is required"

    project, error = common._posted_project(value)
    if error is not None or project is None:
        return None, error or "invalid project"
    if not project.repo_path:
        return None, "project has no checkout on this host"
    return _NewSessionTarget(project.repo_path, project, False, False), None


def _posted_bool_override(raw: str | None, *, default: bool, error: str) -> tuple[bool, str | None]:
    """Parse an optional posted checkbox override: absent keeps the default,
    ""/"false" disables, "true" enables, anything else is rejected."""
    if raw is None:
        return default, None
    value = raw.strip().lower()
    if value in {"", "false"}:
        return False, None
    if value == "true":
        return True, None
    return False, error


def _posted_web_search_override(raw: str | None, *, default: str) -> tuple[str, str | None]:
    if raw is None:
        return default, None
    value = raw.strip()
    if not value:
        return default, None
    if value in _VALID_WEB_SEARCH_MODES:
        return value, None
    return "", "invalid web search setting"


def _posted_model_settings_override(
    request: HttpRequest,
    *,
    default: SettingsValues,
    models_data: list[Any],
) -> tuple[SettingsValues, str | None]:
    raw_model = request.POST.get("model")
    raw_effort = request.POST.get("reasoning_effort")
    if raw_model is None and raw_effort is None:
        return default, None

    posted_model = None if raw_model is None else raw_model.strip()
    posted_effort = None if raw_effort is None else raw_effort.strip()
    rendered_model = request.POST.get("rendered_model")
    rendered_effort = request.POST.get("rendered_reasoning_effort")
    rendered_model_value = None if rendered_model is None else rendered_model.strip()
    rendered_effort_value = None if rendered_effort is None else rendered_effort.strip()
    has_rendered_snapshot = rendered_model_value is not None and rendered_effort_value is not None
    model_changed = posted_model is not None and (rendered_model_value is None or posted_model != rendered_model_value)
    effort_changed = posted_effort is not None and (
        rendered_effort_value is None or posted_effort != rendered_effort_value
    )
    if has_rendered_snapshot and not model_changed and not effort_changed:
        return default, None

    model = posted_model if model_changed and posted_model is not None else default.model
    # A changed model makes its accompanying effort an
    # explicit pair, even when it matches the rendered snapshot or is blank.
    effort_is_explicit = effort_changed or (model_changed and posted_effort is not None)
    effort = default.reasoning_effort
    if effort_is_explicit and posted_effort is not None:
        effort = posted_effort
    if len(model) > _MODEL_MAX_LEN:
        return default, "model id is too long"
    if len(effort) > _REASONING_EFFORT_MAX_LEN:
        return default, "invalid reasoning effort"
    valid_efforts = set(
        _reasoning_effort_values(
            models_data,
            current_effort=default.reasoning_effort,
        )
    )
    if effort and effort not in valid_efforts:
        return default, "invalid reasoning effort"
    compatibility_error = _validate_model_and_effort_against_models(model, effort, models_data)
    if compatibility_error is not None:
        return default, compatibility_error
    return default._replace(model=model, reasoning_effort=effort), None


def _prefill_project_for_new_session_page(
    request: HttpRequest, projects: list[Project], *, repo_set: set[str]
) -> Project | None:
    raw_project_id = request.GET.get("project")
    if raw_project_id is None:
        return None
    raw_project_id = raw_project_id.strip()
    if not raw_project_id or raw_project_id == _BARE_REPO_PROJECT_VALUE:
        return None
    try:
        project_id = int(raw_project_id)
    except ValueError as exc:
        raise Http404("project not found") from exc
    project = next((project for project in projects if project.pk == project_id), None)
    if project is None or (project.repo_path not in repo_set and not django_settings.HITCH_HOSTS):
        raise Http404("project not found")
    return project


def _prefill_bare_repo_cwd_for_new_session_page(request: HttpRequest, *, repo_set: set[str]) -> str:
    cwd = request.GET.get("cwd", "").strip()
    if not cwd:
        return ""
    if cwd not in repo_set:
        raise Http404("repository not found")
    return cwd


def _render_new_session_page(request: HttpRequest) -> HttpResponse:
    host = current_host()
    remote = host != django_settings.HITCH_HOST_ID
    unavailable = remote and not routing.supports_tasks(host)
    revision = request.META.get("hitch.revision")
    if unavailable:
        repos: list[str] = []
        models_data: list[Any] = []
        resolved_settings = _resolved_settings(request, models_data)
    elif remote:
        repos, raw = host_tasks.run(host, _session_options, _stored_settings(request).enable_memories)
        models_data = caches._models_data_from_raw_response({"data": raw})
        resolved_settings = _resolved_settings(request, models_data)
    else:
        reconciliation.reconcile_dead_if_due()
        repos = [str(p) for p in repos_module.discover_repos()]
        models_data, resolved_settings = _cached_models_and_settings(request)
    repo_set = set(repos)
    current_settings = resolved_settings.values
    rendered_settings = _rendered_settings_with_guest_effort_default(
        request,
        current_settings,
    )
    cookie_updates = resolved_settings.cookie_updates
    projects = shared.projects()
    current_project = _selected_project_for_settings(current_settings, projects)
    bare_repo_requested = request.GET.get("project") == _BARE_REPO_PROJECT_VALUE
    prefill_bare_repo_cwd = ""
    prefill_project = _prefill_project_for_new_session_page(request, projects, repo_set=repo_set)
    if prefill_project is not None:
        current_project = prefill_project
    else:
        if not unavailable:
            prefill_bare_repo_cwd = _prefill_bare_repo_cwd_for_new_session_page(request, repo_set=repo_set)
        if prefill_bare_repo_cwd or bare_repo_requested:
            current_project = None
    settings_context = common._settings_context(rendered_settings, models_data)
    new_session_context = _new_session_form_context(
        current_settings,
        current_project,
        settings_context["projects"],
        initial_prompt=request.GET.get("prompt", ""),
        prefill_bare_repo_cwd=prefill_bare_repo_cwd,
        require_repo_selection=bare_repo_requested and not prefill_bare_repo_cwd,
        repos=repos,
    )
    btw = request.GET.get("btw", "")
    if btw and "/" not in btw:
        question = request.GET.get("question", "")
        new_session_context.update(
            btw=True,
            btw_needs_question=not question,
            initial_new_session_prompt=new_session_context["initial_new_session_prompt"] + question,
            current_new_session_auto_pr=False,
            new_session_cancel_url=reverse("session", args=[btw]),
        )
    response = render(
        request,
        "new_session.html",
        {
            "login_url": reverse("login"),
            "register_url": reverse("register"),
            "recent_prompts": _recent_prompts(),
            "host_unavailable": unavailable,
            "host_revision": revision,
            "version_warning": remote and (not revision or revision != server_git_hash()),
            **settings_context,
            **new_session_context,
        },
    )
    _apply_cookie_updates(response, cookie_updates)
    return response


def _cleanup_worktree_quietly(managed_worktree: ManagedWorktree | None) -> None:
    if managed_worktree is None:
        return
    try:
        common.cleanup_worktree(managed_worktree)
    except WorktreeCleanupError:
        common.logger.exception("failed to clean up managed worktree %s", managed_worktree.path)


def _remember_repo_and_redirect(
    request: HttpRequest,
    cookie_updates: dict[str, str],
    *,
    cwd: str,
    thread_id: str,
) -> HttpResponse:
    """Persist the chosen repo as the last-selected one and redirect to the
    new session. Authenticated users get it saved on their settings row;
    anonymous users get the signed cookie."""
    user = _authenticated_user(request)
    if user is not None:
        # Re-read the persisted defaults so one-off new-session choices do not
        # become account-wide while remembering the repository.
        remembered_values = _stored_settings(request)._replace(last_selected_repo=cwd)
        _save_user_settings(user, remembered_values)
        cookie_updates = _settings_cookie_updates(remembered_values)
    else:
        cookie_updates = {**cookie_updates, _LAST_SELECTED_REPO_COOKIE: cwd}
    remember_initial_prompt(request.POST.get("prompt", ""), thread_id)
    response = redirect("session", session_id=thread_id)
    _apply_cookie_updates(response, cookie_updates)
    return response


def _post_new_session(request: HttpRequest) -> HttpResponse:
    if common._is_retired_plan_submission(request):
        return HttpResponseBadRequest("Plan mode has been removed. Reload the page before sending.")
    prompt = request.POST.get("prompt", "").strip()
    has_input_images = common._has_input_image_uploads(request)
    target, target_error = _posted_new_session_target(request)
    if target_error is not None or target is None:
        return HttpResponseBadRequest(target_error or "invalid project")
    cwd = target.cwd
    if not prompt and not has_input_images:
        return HttpResponseBadRequest("prompt is required")
    if not cwd:
        return HttpResponseBadRequest("cwd is required")
    preflight = host_tasks.run(
        current_host(), _preflight, cwd, discover=target.requires_discovered_repo,
        infer_project=request.POST.get("project") is None, enable_memories=_stored_settings(request).enable_memories,
    )
    if not preflight.available:
        if target.requires_discovered_repo:
            return HttpResponseBadRequest("cwd must be a discovered repository")
        return HttpResponseBadRequest("project has no checkout on this host")
    # A long-lived form may carry a model no longer available on this host.
    models_data = caches._models_data_from_raw_response({"data": preflight.models})
    resolved_settings = _resolved_settings(request, models_data)
    default_settings = resolved_settings.values
    if request.POST.get("rendered_model") is not None and request.POST.get("rendered_reasoning_effort") is not None:
        default_settings = _rendered_settings_with_guest_effort_default(
            request,
            default_settings,
        )
    settings, model_settings_error = _posted_model_settings_override(
        request,
        default=default_settings,
        models_data=models_data,
    )
    if model_settings_error is not None:
        return HttpResponseBadRequest(model_settings_error)
    use_worktrees, use_worktrees_error = _posted_bool_override(
        request.POST.get("use_worktrees"),
        default=settings.use_worktrees,
        error="invalid worktree setting",
    )
    if use_worktrees_error is not None:
        return HttpResponseBadRequest(use_worktrees_error)
    cookie_updates = resolved_settings.cookie_updates
    source_project = target.project
    if target.requires_discovered_repo and not target.project_cleared and preflight.inferred_project_id:
        source_project = shared.project(preflight.inferred_project_id)
    default_auto_pr_enabled = _effective_auto_pr_enabled(
        None if target.project_cleared else source_project,
        global_enabled=settings.auto_pr_enabled,
    )
    auto_pr_enabled, auto_pr_error = _posted_bool_override(
        request.POST.get("auto_pr"),
        default=default_auto_pr_enabled,
        error="invalid auto-PR setting",
    )
    if auto_pr_error is not None:
        return HttpResponseBadRequest(auto_pr_error)
    web_search_mode, web_search_error = _posted_web_search_override(
        request.POST.get("web_search_mode"),
        default=settings.web_search_mode,
    )
    if web_search_error is not None:
        return HttpResponseBadRequest(web_search_error)
    sandbox = _effective_sandbox_policy(settings)
    if not sandbox and (use_worktrees or preflight.managed):
        sandbox = _MANAGED_WORKTREE_DEFAULT_SANDBOX_POLICY
    launch = _Launch(
        cwd=cwd, prompt=prompt, project_id=source_project.pk if source_project else None,
        project_cleared=target.project_cleared, auto_pull=bool(source_project and source_project.auto_pull_enabled),
        use_worktrees=use_worktrees, auto_pr=auto_pr_enabled,
        developer_instructions=common._developer_instructions_for_project(settings, source_project),
        hitch_extra_instructions=hitch_instructions_for_turn(
            settings.hitch_extra_instructions, auto_pr_enabled=auto_pr_enabled,
        ),
        model=settings.model, reasoning_effort=settings.reasoning_effort, sandbox_policy=sandbox,
        approval_mode=settings.approval_mode, web_search_mode=web_search_mode,
        enable_memories=settings.enable_memories,
    )
    uploads = common._posted_input_image_uploads(request)
    if current_host() == django_settings.HITCH_HOST_ID:
        thread_id, error = _launch(launch, uploads)
    else:
        for upload in uploads:
            _, image_error = common._uploaded_input_image_extension(upload)
            if image_error:
                return HttpResponseBadRequest(image_error)
        thread_id, error = host_tasks.run(current_host(), _remote_launch, launch, [file.read() for file in uploads])
    if error:
        return HttpResponseBadRequest(error)
    return _remember_repo_and_redirect(request, cookie_updates, cwd=cwd, thread_id=thread_id)


class _Launch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    cwd: str
    prompt: str
    project_id: int | None
    project_cleared: bool
    auto_pull: bool
    use_worktrees: bool
    auto_pr: bool
    developer_instructions: str
    hitch_extra_instructions: str
    model: str
    reasoning_effort: str
    sandbox_policy: str
    approval_mode: str
    web_search_mode: str
    enable_memories: bool


@host_tasks.task("sessions/start")
def _remote_launch(launch: _Launch, images: list[bytes]) -> tuple[str, str]:
    return _launch(launch, [SimpleUploadedFile("image", data) for data in images])


def _launch(launch: _Launch, uploads: list[UploadedFile]) -> tuple[str, str]:
    project = shared.project(launch.project_id) if launch.project_id else None
    if launch.project_id and (not project or not project.repo_path):
        return "", "project has no checkout on this host"
    if project and launch.auto_pull:
        try:
            repos_module.pull_default_branch_from_origin(project.repo_path)
        except repos_module.AutoPullError as exc:
            return "", f"could not update project before session: {exc}"

    session_cwd = launch.cwd
    managed_worktree: ManagedWorktree | None = None
    if launch.use_worktrees:
        try:
            managed_worktree = common.create_worktree_for_session(launch.cwd)
        except WorktreeCreationError as exc:
            return "", str(exc)
        session_cwd = str(managed_worktree.path)
    input_image_paths, input_image_error = common._save_input_images(uploads)
    if input_image_error is not None:
        _cleanup_worktree_quietly(managed_worktree)
        return "", input_image_error

    # Detach a worker subprocess so the initial turn keeps running past a
    # Django restart. The thread itself is created synchronously to give the
    # caller a stable id to redirect to.
    spawn_kwargs: dict[str, Any] = {
        "cwd": session_cwd,
        "prompt": launch.prompt,
        "developer_instructions": launch.developer_instructions or None,
        "hitch_extra_instructions": launch.hitch_extra_instructions,
        "model": launch.model or None,
        "reasoning_effort": launch.reasoning_effort or None,
        "sandbox_policy": launch.sandbox_policy or None,
        "approval_mode": launch.approval_mode,
    }
    if input_image_paths:
        spawn_kwargs["input_image_paths"] = input_image_paths
    if launch.web_search_mode:
        spawn_kwargs["web_search_mode"] = launch.web_search_mode
    if launch.enable_memories:
        spawn_kwargs["enable_memories"] = True
    if launch.auto_pr and spawn_kwargs["hitch_extra_instructions"]:
        spawn_kwargs["agent_kind"] = agent_tasks.PR_PUBLISH_AGENT_KIND
        spawn_kwargs["user_message_index"] = 0
    try:
        instance = codex_pool.spawn_new_session(**spawn_kwargs)
    except Exception:
        common._cleanup_saved_input_images(input_image_paths)
        _cleanup_worktree_quietly(managed_worktree)
        raise
    session_index.upsert_local_session(
        thread_id=instance.thread_id,
        cwd=session_cwd,
        project=project,
        project_cleared=launch.project_cleared,
        preview=launch.prompt,
        auto_pr_enabled=launch.auto_pr,
        codex_path=codex_pool.thread_path_for_instance(instance),
    )
    return instance.thread_id, ""


@_limit_input_image_uploads
@require_http_methods(["GET", "POST"])
def new_session(request: HttpRequest) -> HttpResponse:
    if request.method == "GET":
        return _render_new_session_page(request)
    return _post_new_session(request)


@operation("prompts/recent")
def _recent_prompts() -> list[dict[str, Any]]:
    return [dict(row) for row in RecentPrompt.objects.order_by("-pk").values("prompt", "project_id")]
