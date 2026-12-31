"""Resolve session PR settings and display links."""

from typing import Any

from hitch.main.models import SessionMetadata, SessionPullRequest
from hitch.main.runtime.api import operation
from hitch.main.runtime.sdk_values import string_value
from hitch.main.workflows import pr_tracking


def _registered_pr_url(record: SessionPullRequest | None) -> str | None:
    handoff = pr_tracking.pr_handoff_for_record(record)
    url = string_value(handoff.get("url"))
    if url:
        return url
    repository = string_value(handoff.get("repository_full_name"))
    number = handoff.get("pr_number")
    repository_parts = repository.split("/")
    if (
        len(repository_parts) == 2
        and all(
            part and not any(char.isspace() for char in part)
            for part in repository_parts
        )
        and isinstance(number, int)
        and not isinstance(number, bool)
        and number > 0
    ):
        return f"https://github.com/{repository}/pull/{number}"
    return None


def _count_user_entries(entries: list[dict[str, Any]]) -> int:
    count = 0
    for entry in entries:
        if entry.get("kind") == "user":
            count += 1
        elif entry.get("kind") == "intermediate":
            count += _count_user_entries(entry.get("items", []))
    return count


@operation("sessions/auto-pr")
def _auto_pr_enabled_for_session(session_id: str) -> bool:
    return SessionMetadata.objects.filter(
        thread_id=session_id, auto_pr_enabled=True
    ).exists()
