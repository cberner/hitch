"""Per-session action endpoints: rename, archive, project, and approval mode."""

from pathlib import Path

from django.contrib import messages
from django.db import transaction
from django.http import (
    HttpRequest,
    HttpResponse,
    HttpResponseBadRequest,
    JsonResponse,
)
from django.shortcuts import redirect
from django.views.decorators.http import require_http_methods
from openai_codex.errors import InvalidRequestError

from hitch.main import caches
from hitch.main.models import (
    ArchivedSessionTokenUsage,
    CodexInstance,
    SessionMetadata,
)
from hitch.main.runtime import app_server_pool, codex_pool, reconciliation
from hitch.main.runtime.db import run_ignoring_database_locks
from hitch.main.sessions import lifecycle as session_lifecycle
from hitch.main.sessions import session_index
from hitch.main.sessions.execution_settings import RequestApproval, save_session_approval
from hitch.main.sessions.project_visibility import (
    _metadata_by_thread_id as _metadata_by_thread_id,
)
from hitch.main.sessions.session_resume import (
    _locally_archived_active_rollout,
    _stored_rollout_path_for_thread,
)
from hitch.main.sessions.session_settings import (
    _model_default_effort,
    _reasoning_effort_values,
    _stored_settings,
    _validate_model_and_effort_against_models,
)
from hitch.main.sessions.settings_cookies import (
    _VALID_APPROVAL_MODES,
)
from hitch.main.views import common

_ARCHIVE_ACTIVE_WORK_MESSAGE = (
    "Stop the active turn before archiving this session."
)
_ARCHIVE_BUSY_MESSAGE = "This session is changing. Try archiving again."
_ARCHIVE_WRITER_MESSAGE = (
    "Another Codex process has this session open. Close the session in that "
    "process, then try again."
)


def _archive_conflict_response(
    request: HttpRequest, session_id: str, message: str
) -> HttpResponse:
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return HttpResponse(message, status=409, content_type="text/plain")
    messages.error(request, message)
    return redirect("session", session_id=session_id)


def _apply_live_session_approval_mode(
    session_id: str, effective_approval_mode: str
) -> None:
    common._apply_live_approval_mode_to_instances(
        CodexInstance.objects.filter(
            thread_id=session_id,
            status__in=CodexInstance.ACTIVE_STATUSES,
        ),
        effective_approval_mode,
    )


def _read_thread_cwd(request: HttpRequest, session_id: str) -> str | None:
    """Read a session's cwd without taking its writer lease; None if unavailable."""
    settings = _stored_settings(request)
    try:
        snapshot = app_server_pool.run_borrowed_op_with_retry(
            common.Codex,
            lambda codex: codex._client.thread_read(session_id),
            enable_memories=settings.enable_memories,
        )
    except InvalidRequestError:
        return None
    return common._thread_cwd(snapshot.thread) or ""

@require_http_methods(["POST"])
def set_session_project(request: HttpRequest, session_id: str) -> HttpResponse:
    project, error = common._posted_project(request.POST.get("project", ""))
    if error is not None:
        return HttpResponseBadRequest(error)
    # Project reassignment must not race the final eligibility check for a DM.
    with session_lifecycle.hold(session_id):
        metadata = SessionMetadata.objects.filter(thread_id=session_id).first()
        cwd = metadata.cwd if metadata is not None and metadata.cwd else ""
        if not cwd:
            stored_cwd = _read_thread_cwd(request, session_id)
            if stored_cwd is None:
                return HttpResponseBadRequest("session is archived or unknown")
            cwd = stored_cwd
        SessionMetadata.objects.update_or_create(
            thread_id=session_id,
            defaults={
                "cwd": cwd,
                "project": project,
                "project_cleared": project is None,
            },
        )
    return redirect("session", session_id=session_id)

@require_http_methods(["POST"])
def set_session_approval_mode(request: HttpRequest, session_id: str) -> HttpResponse:
    approval_mode = request.POST.get("approval_mode", "").strip()
    if approval_mode and approval_mode not in _VALID_APPROVAL_MODES:
        return HttpResponseBadRequest("invalid approval mode")
    with session_lifecycle.hold(session_id):
        metadata = SessionMetadata.objects.filter(thread_id=session_id).first()
        cwd = metadata.cwd if metadata is not None and metadata.cwd else ""
        if not cwd:
            stored_cwd = _read_thread_cwd(request, session_id)
            if stored_cwd is None:
                return HttpResponseBadRequest("session is archived or unknown")
            cwd = stored_cwd
        effective_approval_mode = save_session_approval(
            session_id, cwd=cwd, override=approval_mode,
            defaults=RequestApproval(_stored_settings(request).approval_mode),
        ).mode
        _apply_live_session_approval_mode(session_id, effective_approval_mode)
    return redirect("session", session_id=session_id)

@require_http_methods(["POST"])
def set_session_model(request: HttpRequest, session_id: str) -> HttpResponse:
    model = request.POST.get("model", "").strip()
    effort = request.POST.get("reasoning_effort", "").strip()
    if not model or len(model) > 256 or len(effort) > 32:
        return HttpResponseBadRequest("Choose a model and a valid reasoning effort.")
    settings = _stored_settings(request)
    try:
        models_data = caches._fetch_models_data(enable_memories=settings.enable_memories)
    except Exception:
        models_data = caches._cached_models_data(enable_memories=settings.enable_memories)
    if not models_data:
        return HttpResponse("Model list unavailable. Try again shortly.", status=503)
    error = _validate_model_and_effort_against_models(model, effort, models_data)
    if error or (effort and effort not in _reasoning_effort_values(models_data)):
        return HttpResponseBadRequest(error or "Invalid reasoning effort.")
    selected = next(item for item in models_data if item.id == model)
    effort = effort or _model_default_effort(selected)
    with session_lifecycle.hold(session_id):
        metadata = SessionMetadata.objects.filter(thread_id=session_id).first()
        cwd = metadata.cwd if metadata is not None and metadata.cwd else _read_thread_cwd(request, session_id)
        if cwd is None:
            return HttpResponseBadRequest("Session is unknown.")
        SessionMetadata.objects.update_or_create(
            thread_id=session_id,
            defaults={"cwd": cwd, "model": model, "reasoning_effort": effort},
        )
        instances = list(CodexInstance.objects.filter(
            thread_id=session_id,
            status__in=CodexInstance.ACTIVE_STATUSES,
        ))
        results = [codex_pool.update_instance_model(
            instance, model=model, reasoning_effort=effort,
        ) for instance in instances]
    pending = bool(instances) and not all(results)
    message = (
        "Saved for the next turn. The running turn has not confirmed the change."
        if pending else
        "Model and effort updated for subsequent model calls and future turns."
        if instances else "Model and effort saved for this session."
    )
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return JsonResponse({
            "model": model, "effort": effort or "Model default",
            "pending": pending, "message": message,
        })
    messages.info(request, message)
    return redirect("session", session_id=session_id)


@require_http_methods(["POST"])
def set_session_name(request: HttpRequest, session_id: str) -> HttpResponse:
    name = request.POST.get("name", "").strip()
    if not name:
        return HttpResponseBadRequest("name is required")
    if len(name) > common._NAME_MAX_LEN:
        return HttpResponseBadRequest("name is too long")
    settings = _stored_settings(request)
    try:
        with app_server_pool.borrow_codex(
            common.Codex, enable_memories=settings.enable_memories
        ) as codex:
            codex._client.thread_set_name(session_id, name)
    except InvalidRequestError:
        # The app-server raises this for archived/nonexistent threads (e.g. a
        # rename from a stale tab, or right after archiving). Like the sibling
        # endpoints, answer 400 instead of 500ing on an expected state.
        return HttpResponseBadRequest("session is archived or unknown")
    session_index.update_cached_name(session_id, name)
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return HttpResponse(status=204)
    if request.POST.get("next", "").strip() == "index":
        return redirect("index")
    return redirect("session", session_id=session_id)

@require_http_methods(["POST"])
def set_session_archived(request: HttpRequest, session_id: str) -> HttpResponse:
    archived = request.POST.get("archived", "").strip()
    if archived not in {"true", "false"}:
        return HttpResponseBadRequest("archived must be true or false")
    with session_lifecycle.hold(session_id, blocking=False) as acquired:
        if not acquired:
            return _archive_conflict_response(
                request, session_id, _ARCHIVE_BUSY_MESSAGE
            )
        if archived == "true":
            run_ignoring_database_locks(
                lambda: reconciliation.reconcile_dead_for_thread(session_id),
                description="archive dead-worker reconcile",
            )
            if session_lifecycle.archive_has_active_work(session_id):
                return _archive_conflict_response(
                    request, session_id, _ARCHIVE_ACTIVE_WORK_MESSAGE
                )
        settings = _stored_settings(request)
        is_archived = archived == "true"
        metadata = SessionMetadata.objects.filter(thread_id=session_id).first()
        if not is_archived and _locally_archived_active_rollout(metadata) is not None:
            session_index.update_cached_archived(session_id, archived=False)
            return _archive_success_response(request, session_id, archived=False)
        local_only = False
        thread_for_metadata = None
        with app_server_pool.borrow_codex(
            common.Codex, enable_memories=settings.enable_memories
        ) as codex:
            try:
                if metadata is None and is_archived:
                    thread_for_metadata = codex._client.thread_read(session_id).thread
                if is_archived:
                    codex.thread_archive(session_id)
                else:
                    thread_for_metadata = codex._client.thread_unarchive(session_id).thread
            except InvalidRequestError as exc:
                # CLI sessions can own a writer lease without a Hitch worker row.
                if "already has an active writer" in exc.message:
                    return _archive_conflict_response(
                        request, session_id, _ARCHIVE_WRITER_MESSAGE
                    )
                missing_rollout = exc.message in {
                    f"no rollout found for thread id {session_id}",
                    f"no archived rollout found for thread id {session_id}",
                }
                if (
                    not missing_rollout
                    or metadata is None
                    or (metadata.codex_path and Path(metadata.codex_path).is_file())
                    or _stored_rollout_path_for_thread(session_id) is not None
                ):
                    raise
                local_only = True
            rollout_path = (
                None if local_only else _stored_rollout_path_for_thread(
                    session_id, archived=is_archived
                )
            )
            try:
                with transaction.atomic():
                    session_index.update_cached_archived(
                        session_id,
                        archived=is_archived,
                        thread=thread_for_metadata,
                        local_only=local_only,
                    )
                    if not local_only:
                        SessionMetadata.objects.filter(thread_id=session_id).update(
                            codex_path=str(rollout_path) if rollout_path is not None else ""
                        )
            except Exception:
                if local_only:
                    raise
                # Keep Codex and local metadata on the same side when a
                # transient database failure follows the RPC.
                try:
                    if is_archived:
                        codex.thread_unarchive(session_id)
                    else:
                        codex.thread_archive(session_id)
                except Exception:
                    common.logger.exception(
                        "failed to restore archive state for session %s",
                        session_id,
                    )
                raise
        if rollout_path is not None:
            # This thread's rollout moved, so only its file-keyed cache is stale.
            ArchivedSessionTokenUsage.objects.filter(thread_id=session_id).delete()
    return _archive_success_response(request, session_id, archived=is_archived)


def _archive_success_response(request: HttpRequest, session_id: str, *, archived: bool) -> HttpResponse:
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return HttpResponse(status=204)
    if request.POST.get("next", "").strip() == "index":
        return redirect("index")
    if archived:
        return redirect("index")
    return redirect("session", session_id=session_id)
