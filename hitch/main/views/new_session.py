"""The new-session page and start flow."""

from typing import Any, NamedTuple

from django.conf import settings as django_settings
from django.http import (
    Http404,
    HttpRequest,
    HttpResponse,
    HttpResponseBadRequest,
)
from django.shortcuts import redirect, render
from django.urls import reverse
from django.views.decorators.http import require_http_methods

from hitch.main import caches
from hitch.main import repos as repos_module
from hitch.main.models import (
    Project,
    RecentPrompt,
)
from hitch.main.runtime import codex_pool, reconciliation, shared
from hitch.main.runtime.api import operation
from hitch.main.runtime.input_images import (
    _limit_input_image_uploads,
)
from hitch.main.sessions import agent_tasks, session_index
from hitch.main.sessions.hitch_instructions import hitch_instructions_for_turn
from hitch.main.sessions.message_intent import (
    _message_intent,
)
from hitch.main.sessions.project_visibility import (
    _metadata_by_thread_id as _metadata_by_thread_id,
)
from hitch.main.sessions.prompt_history import remember_initial_prompt
from hitch.main.sessions.session_settings import (
    _BARE_REPO_PROJECT_VALUE,
    _PLAN_MODE_REASONING_EFFORT,
    _authenticated_user,
    _cached_models_and_settings,
    _effective_auto_pr_enabled,
    _effective_sandbox_policy_for_cwd,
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
    _MODEL_MAX_LEN,
    _REASONING_EFFORT_MAX_LEN,
    _VALID_WEB_SEARCH_MODES,
    ResolvedSettings,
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


def _new_session_post_models_and_settings(
    request: HttpRequest,
) -> tuple[list[Any], ResolvedSettings]:
    stored_settings = _stored_settings(request)
    enable_memories = stored_settings.enable_memories
    if caches._models_cache_has_value(enable_memories=enable_memories) and not caches._models_refresh_needed(
        enable_memories=enable_memories
    ):
        models_data = caches._cached_models_data(enable_memories=enable_memories)
        if models_data:
            return models_data, _resolved_settings(request, models_data)

    models_data = caches._fetch_models_data(enable_memories=enable_memories, codex_cls=common.Codex)
    return models_data, _resolved_settings(request, models_data)


def _posted_new_session_target(
    request: HttpRequest, projects: list[Project]
) -> tuple[_NewSessionTarget | None, str | None]:
    raw_project = request.POST.get("project")
    if raw_project is None:
        cwd = request.POST.get("cwd", "").strip()
        return (
            _NewSessionTarget(
                cwd,
                common._project_for_cwd(cwd, projects),
                False,
                True,
            ),
            None,
        )

    value = raw_project.strip()
    if value == _BARE_REPO_PROJECT_VALUE:
        cwd = request.POST.get("cwd", "").strip()
        return _NewSessionTarget(cwd, None, True, True), None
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
    plan_mode: bool,
) -> tuple[SettingsValues, str | None]:
    raw_model = request.POST.get("model")
    raw_effort = request.POST.get("reasoning_effort")
    if raw_model is None and raw_effort is None and not plan_mode:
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
    if has_rendered_snapshot and not model_changed and not effort_changed and not plan_mode:
        return default, None

    model = posted_model if model_changed and posted_model is not None else default.model
    # Outside Plan mode, a changed model makes its accompanying effort an
    # explicit pair, even when it matches the rendered snapshot or is blank.
    effort_is_explicit = effort_changed or (model_changed and posted_effort is not None)
    effort = default.reasoning_effort
    if not plan_mode and effort_is_explicit and posted_effort is not None:
        effort = posted_effort
    effective_effort = _PLAN_MODE_REASONING_EFFORT.value if plan_mode else effort
    if len(model) > _MODEL_MAX_LEN:
        return default, "model id is too long"
    if len(effective_effort) > _REASONING_EFFORT_MAX_LEN:
        return default, "invalid reasoning effort"
    valid_efforts = set(
        _reasoning_effort_values(
            models_data,
            current_effort=default.reasoning_effort,
        )
    )
    if effective_effort and effective_effort not in valid_efforts:
        return default, "invalid reasoning effort"
    compatibility_error = _validate_model_and_effort_against_models(model, effective_effort, models_data)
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
    reconciliation.reconcile_dead_if_due()
    repos = [str(p) for p in repos_module.discover_repos()]
    repo_set = set(repos)
    models_data, resolved_settings = _cached_models_and_settings(request)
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
    intent = _message_intent(request)
    prompt = intent.prompt
    plan_mode = intent.plan_mode
    has_input_images = common._has_input_image_uploads(request)
    projects = shared.projects()
    target, target_error = _posted_new_session_target(request, projects)
    if target_error is not None or target is None:
        return HttpResponseBadRequest(target_error or "invalid project")
    cwd = target.cwd
    if not prompt and not has_input_images:
        return HttpResponseBadRequest("prompt is required")
    if not cwd:
        return HttpResponseBadRequest("cwd is required")
    # Raw cwd posts still need discovery validation. Project-id posts use the
    # server-side Project.repo_path, so they do not need a home-directory scan
    # on the hot Start path.
    if target.requires_discovered_repo:
        allowed = {str(p) for p in repos_module.discover_repos()}
        if cwd not in allowed:
            return HttpResponseBadRequest("cwd must be a discovered repository")

    # Re-reconcile the cookies against Codex's current model list before
    # spawning. A long-lived tab might still be carrying a model the index
    # render would have snapped away from; without this, a stale value
    # would ride straight into ``thread_start(model=...)`` and 500 the
    # new-session click.
    models_data, resolved_settings = _new_session_post_models_and_settings(request)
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
        plan_mode=plan_mode,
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
    if plan_mode and not settings.model:
        return HttpResponseBadRequest("plan mode requires a model")
    if source_project is not None and source_project.auto_pull_enabled:
        try:
            repos_module.pull_default_branch_from_origin(source_project.repo_path)
        except repos_module.AutoPullError as exc:
            return HttpResponseBadRequest(f"could not update project before session: {exc}")

    session_cwd = cwd
    managed_worktree: ManagedWorktree | None = None
    if use_worktrees:
        try:
            managed_worktree = common.create_worktree_for_session(cwd)
        except WorktreeCreationError as exc:
            return HttpResponseBadRequest(str(exc))
        session_cwd = str(managed_worktree.path)
    sandbox_policy = _effective_sandbox_policy_for_cwd(
        settings,
        session_cwd,
        managed_worktree=managed_worktree is not None,
    )
    session_project = (
        None if target.project_cleared else common._project_for_cwd(session_cwd, projects) or source_project
    )
    developer_instructions = common._developer_instructions_for_project(settings, session_project)
    input_image_paths, input_image_error = common._save_posted_input_images(request)
    if input_image_error is not None:
        _cleanup_worktree_quietly(managed_worktree)
        return HttpResponseBadRequest(input_image_error)

    # Detach a worker subprocess so the initial turn keeps running past a
    # Django restart. The thread itself is created synchronously to give the
    # caller a stable id to redirect to.
    spawn_kwargs: dict[str, Any] = {
        "cwd": session_cwd,
        "prompt": prompt,
        "developer_instructions": developer_instructions or None,
        "hitch_extra_instructions": hitch_instructions_for_turn(
            settings.hitch_extra_instructions,
            auto_pr_enabled=auto_pr_enabled,
            plan_mode=plan_mode,
        ),
        "model": settings.model or None,
        "reasoning_effort": None if plan_mode else settings.reasoning_effort or None,
        "sandbox_policy": sandbox_policy or None,
        "approval_mode": settings.approval_mode,
    }
    if input_image_paths:
        spawn_kwargs["input_image_paths"] = input_image_paths
    if web_search_mode:
        spawn_kwargs["web_search_mode"] = web_search_mode
    if settings.enable_memories:
        spawn_kwargs["enable_memories"] = True
    if plan_mode:
        spawn_kwargs["plan_mode"] = True
    if auto_pr_enabled and not plan_mode and spawn_kwargs["hitch_extra_instructions"]:
        spawn_kwargs["agent_kind"] = agent_tasks.PR_PUBLISH_AGENT_KIND
        spawn_kwargs["user_message_index"] = 0
    input_images_owned = False
    try:
        instance = codex_pool.spawn_new_session(**spawn_kwargs)
        input_images_owned = True
    except Exception:
        if not input_images_owned:
            common._cleanup_saved_input_images(input_image_paths)
        _cleanup_worktree_quietly(managed_worktree)
        raise
    session_index.upsert_local_session(
        thread_id=instance.thread_id,
        cwd=session_cwd,
        project=session_project,
        project_cleared=target.project_cleared,
        preview=prompt,
        auto_pr_enabled=auto_pr_enabled,
        codex_path=codex_pool.thread_path_for_instance(instance),
    )
    return _remember_repo_and_redirect(request, cookie_updates, cwd=cwd, thread_id=instance.thread_id)


@_limit_input_image_uploads
@require_http_methods(["GET", "POST"])
def new_session(request: HttpRequest) -> HttpResponse:
    if request.method == "GET":
        return _render_new_session_page(request)
    return _post_new_session(request)


@operation("prompts/recent")
def _recent_prompts() -> list[dict[str, Any]]:
    return [dict(row) for row in RecentPrompt.objects.order_by("-pk").values("prompt", "project_id")]
