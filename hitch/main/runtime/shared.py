"""Shared operations used from several owner-side services."""

from datetime import datetime
from pathlib import Path
from typing import Any

from django.conf import settings
from django.db import transaction

from hitch.main.models import CodexInstance, Project, SessionMetadata, current_host
from hitch.main.runtime.api import operation


@operation("projects/list")
def projects() -> list[Project]:
    return list(Project.objects.all())


@operation("projects/get")
def project(project_id: int) -> Project | None:
    return Project.objects.filter(pk=project_id).first()


@operation("sessions/metadata")
def session(thread_id: str) -> SessionMetadata | None:
    return SessionMetadata.objects.filter(thread_id=thread_id).first()


@operation("sessions/detail")
def detail(thread_id: str) -> SessionMetadata | None:
    return SessionMetadata.objects.select_related("project").filter(thread_id=thread_id).first()


@operation("workers/active")
def active(thread_id: str | None = None) -> list[CodexInstance]:
    rows = CodexInstance.objects.filter(status__in=CodexInstance.ACTIVE_STATUSES)
    return list(rows if thread_id is None else rows.filter(thread_id=thread_id))


@operation("workers/find")
def find(instance_id: int, thread_id: str | None = None) -> CodexInstance | None:
    rows = CodexInstance.objects.filter(pk=instance_id)
    return (rows if thread_id is None else rows.filter(thread_id=thread_id)).first()


def worker(instance_id: int) -> CodexInstance:
    instance = find(instance_id)
    if instance is None:
        raise CodexInstance.DoesNotExist
    return instance


def refresh(instance: CodexInstance) -> None:
    if not settings.HITCH_SERVER_URL:
        instance.refresh_from_db()
        return
    instance.__dict__.update(vars(worker(instance.pk)))


@operation("workers/start")
@transaction.atomic
def start(
    thread_id: str, cwd: str, prompt: str, image_paths: list[str], developer_instructions: str,
    hitch_extra_instructions: str | None, enable_memories: bool, model: str, reasoning_effort: str,
    sandbox_policy: str, approval_mode: str, web_search_mode: str, plan_mode: bool, agent_kind: str,
    user_message_index: int | None, events_dir: str,
) -> CodexInstance:
    if (
        SessionMetadata.all_hosts.filter(thread_id=thread_id).exclude(host_id=current_host()).exists()
        or CodexInstance.all_hosts.filter(thread_id=thread_id).exclude(host_id=current_host()).exists()
    ):
        raise ValueError("Session belongs to another host")
    instance = CodexInstance.objects.create(
        thread_id=thread_id, cwd=cwd, prompt=prompt, input_image_paths=image_paths, input_attachment_paths=image_paths,
        developer_instructions=developer_instructions, hitch_extra_instructions=hitch_extra_instructions,
        enable_memories=enable_memories, model=model, reasoning_effort=reasoning_effort,
        sandbox_policy=sandbox_policy, approval_mode=approval_mode,
        approval_mode_live_editable=approval_mode in CodexInstance.LIVE_EDITABLE_APPROVAL_MODES,
        web_search_mode=web_search_mode, plan_mode=plan_mode, events_path="", status=CodexInstance.STATUS_STARTING,
        pid=0, agent_kind=agent_kind, user_message_index=user_message_index,
    )
    instance.events_path = str(Path(events_dir) / f"{instance.pk}.jsonl")
    instance.save(update_fields=["events_path"])
    return instance


@operation("workers/claim")
def claim(instance_id: int, pid: int) -> int:
    return CodexInstance.objects.filter(pk=instance_id, status__in=CodexInstance.ACTIVE_STATUSES).update(
        pid=pid, status=CodexInstance.STATUS_RUNNING,
    )


@operation("workers/launch")
def launch(instance_id: int, pid: int) -> int:
    return CodexInstance.objects.filter(pk=instance_id, pid=0).update(pid=pid)


@operation("workers/scope")
def scope(instance_id: int, unit: str) -> int:
    return CodexInstance.objects.filter(pk=instance_id, status=CodexInstance.STATUS_STARTING).update(
        systemd_scope_unit=unit,
    )


@operation("workers/finish")
def finish(
    instance_id: int, status: str, ended_at: datetime | None, error: str,
    codex_error_info: Any = None, pane_events: dict[str, dict[str, Any]] | None = None,
) -> int:
    if status not in (CodexInstance.STATUS_COMPLETED, CodexInstance.STATUS_FAILED):
        raise ValueError("Expected a terminal status")
    return CodexInstance.objects.filter(pk=instance_id, status__in=CodexInstance.ACTIVE_STATUSES).update(
        status=status, ended_at=ended_at, error=error, codex_error_info=codex_error_info,
        **({"pane_events": pane_events} if pane_events is not None else {}),
    )


@operation("workers/model")
def set_model(instance_id: int, model: str, effort: str) -> None:
    CodexInstance.objects.filter(pk=instance_id).update(model=model, reasoning_effort=effort)
