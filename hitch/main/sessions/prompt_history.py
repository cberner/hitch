"""Bounded history of initial prompts accepted from the new-session form."""

import logging

from django.db import DatabaseError, transaction

from hitch.main.models import CodexInstance, RecentPrompt
from hitch.main.runtime import shared
from hitch.main.runtime.api import operation
from hitch.main.sessions.session_index import _project_for_cwd

logger = logging.getLogger(__name__)


def remember_initial_prompt(prompt: str, thread_id: str = "", *, cwd: str = "") -> None:
    if not prompt.strip():
        return
    # History is optional bookkeeping after the worker has accepted the input.
    try:
        metadata = shared.session(thread_id)
        if metadata is not None and metadata.codex_thread_source == "subagent":
            return
        project_id = metadata.project_id if metadata is not None else None
        if project_id is None and not (metadata and metadata.project_cleared):
            session_cwd = cwd or (metadata.cwd if metadata is not None else "")
            if not session_cwd and thread_id:
                session_cwd = _last_cwd(thread_id)
            project = _project_for_cwd(session_cwd, shared.projects())
            project_id = project.pk if project is not None else None
        _remember(prompt, project_id)
    except DatabaseError:
        logger.exception("failed to save recent prompt")


@operation("prompts/cwd")
def _last_cwd(thread_id: str) -> str:
    return CodexInstance.objects.filter(thread_id=thread_id).order_by("-pk").values_list("cwd", flat=True).first() or ""


@operation("prompts/remember")
@transaction.atomic
def _remember(prompt: str, project_id: int | None) -> None:
    RecentPrompt.objects.create(prompt=prompt, project_id=project_id)
    history = RecentPrompt.objects.filter(project=project_id)
    history.filter(pk__in=history.order_by("-pk").values("pk")[20:]).delete()
