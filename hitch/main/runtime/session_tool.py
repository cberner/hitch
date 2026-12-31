"""Read-only session inspection. Only the owner opens rollouts and worktrees."""

import json
from http.client import HTTPException
from typing import Any

from django.db.models import QuerySet

from hitch.main import diffs, swarm
from hitch.main.git_support import GitCommandError
from hitch.main.models import SessionMetadata, current_host
from hitch.main.runtime import daemon_client, rollout
from hitch.main.runtime.api import caller_host, operation


class SessionError(ValueError):
    pass


_PAGE_CHARS = 16000
_FIELDS = {
    "list": {"action", "offset", "limit"},
    "read": {"action", "session_id", "offset", "limit", "char_offset"},
    "get_worktree": {"action", "session_id", "offset", "char_offset", "all_commits"},
}


def _validate(args: dict[str, Any]) -> None:
    action = args.get("action")
    if not isinstance(action, str) or action not in _FIELDS:
        raise SessionError("Choose list, read, get_worktree, or rename.")
    if args.keys() - _FIELDS[action]:
        raise SessionError(f"Unexpected arguments for {action}.")
    if "session_id" in args:
        target = args["session_id"]
        if not isinstance(target, str) or not target.strip() or len(target) > 128:
            raise SessionError("Invalid session_id.")
    for key in ("offset", "limit", "char_offset"):
        value = args.get(key, 1)
        if type(value) is not int or not -2**63 < value < 2**63:
            raise SessionError(f"{key} must be an integer.")
    if not isinstance(args.get("all_commits", False), bool):
        raise SessionError("all_commits must be a boolean.")
    if action == "get_worktree" and args.get("offset", 0) < 0:
        raise SessionError("Commit offset must be nonnegative.")
    if args.get("limit", 1) < 1 or args.get("char_offset", 0) < 0:
        raise SessionError("limit must be positive and char_offset nonnegative.")


def _summary(row: SessionMetadata) -> dict[str, str]:
    return {"session_id": row.thread_id, "host": row.host_id, "name": row.display_name}


def _conversation(row: SessionMetadata, args: dict[str, Any]) -> dict[str, Any]:
    from hitch.main.sessions.session_resume import _rollout_path_for_session_detail, _stored_rollout_path_for_thread

    path = _rollout_path_for_session_detail(row.thread_id, row)
    if path is None or not path.is_file():
        path = _stored_rollout_path_for_thread(row.thread_id)
    if path is None:
        raise SessionError("Session transcript unavailable.")
    try:
        entries = rollout.conversation_entries(path)
    except OSError as exc:
        raise SessionError("Session transcript unavailable.") from exc
    start = _start(args, len(entries))
    index = start
    char = args.get("char_offset", 0)
    remaining = _PAGE_CHARS
    messages = []
    for entry in entries[start:start + min(100, args.get("limit", 100))]:
        text = entry["text"]
        if char > len(text):
            raise SessionError("char_offset exceeds the message length.")
        part = text[char:char + remaining]
        messages.append({"index": index, "role": entry["kind"], "text": part, "timestamp": entry["timestamp"]})
        remaining -= len(part)
        char += len(part)
        if char < len(text):
            break
        index += 1
        char = 0
        if not remaining:
            break
    return {"messages": messages, "total": len(entries), "next": (
        {"offset": index, "char_offset": char} if index < len(entries) else None
    )}


def _start(args: dict[str, Any], total: int) -> int:
    offset: int = args.get("offset", 0)
    return max(0, total + offset) if offset < 0 else min(total, offset)


def _visible_sessions(host: str, thread_id: str) -> QuerySet[SessionMetadata]:
    caller = swarm.project_sessions().filter(host_id=host, thread_id=thread_id).first()
    if caller is None or caller.project_id is None:
        raise SessionError("An unarchived session assigned to a project is required.")
    return swarm.project_sessions().filter(project_id=caller.project_id)


def inspect_session(thread_id: str, args: dict[str, Any]) -> dict[str, Any]:
    _validate(args)
    if args["action"] == "list":
        return _list_sessions(thread_id, args)
    target = _target(thread_id, args.get("session_id", thread_id))
    if target is None:
        raise SessionError("Session not found in this project.")
    if target.host_id == current_host():
        return _local(target, args)
    try:
        data = daemon_client.post("session", json.dumps({"caller": thread_id, "args": args}).encode())
        result: dict[str, Any] = json.loads(data)
    except (OSError, HTTPException, ValueError) as exc:
        raise SessionError("Session host unavailable. Try again.") from exc
    if "error" in result:
        raise SessionError(result["error"])
    return result


def _local(row: SessionMetadata, args: dict[str, Any]) -> dict[str, Any]:
    if args["action"] == "read":
        return {**_summary(row), **_conversation(row, args)}
    try:
        page = diffs.worktree_page(
            row.cwd, offset=args.get("offset", 0), char_offset=args.get("char_offset", 0),
            budget=_PAGE_CHARS, all_commits=args.get("all_commits", False),
        )
        return {**_summary(row), **page}
    except (OSError, GitCommandError) as exc:
        raise SessionError("Unable to read the session worktree.") from exc


def owner_request(host: str, body: bytes, *, route: bool = False) -> bytes:
    """Validate both ends again on the central server and on the target daemon."""
    try:
        request = json.loads(body)
        if not isinstance(request, dict) or not isinstance(request.get("caller"), str):
            raise SessionError("Invalid session request.")
        args = request.get("args")
        if not isinstance(args, dict) or args.get("action") not in ("read", "get_worktree"):
            raise SessionError("Invalid session action.")
        _validate(args)
        target = _routed_target(host, request["caller"], args.get("session_id", ""))
        if target is None:
            raise SessionError("Session unavailable.")
        if target.host_id == current_host():
            return json.dumps(_local(target, args)).encode()
        if route:
            from hitch.main.runtime.routing import forward_session

            return forward_session(host, target.host_id, body)
        raise SessionError("Session owner changed.")
    except (SessionError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return json.dumps({"error": str(exc)}).encode()


@operation("sessions/list")
def _list_sessions(thread_id: str, args: dict[str, Any]) -> dict[str, Any]:
    _validate(args)
    sessions = _visible_sessions(current_host(), thread_id)
    total = sessions.count()
    start = _start(args, total)
    end = start + min(100, args.get("limit", 100))
    return {
        "current_session_id": thread_id,
        "sessions": [_summary(row) for row in sessions.order_by("-codex_updated_at", "-pk")[start:end]],
        "total": total, "next": {"offset": end} if end < total else None,
    }


@operation("sessions/resolve")
def _target(thread_id: str, target: str) -> SessionMetadata | None:
    return _visible_sessions(current_host(), thread_id).filter(thread_id=target).first()


@operation("sessions/verify-owner")
def _routed_target(host: str, thread_id: str, target: str) -> SessionMetadata | None:
    sessions = _visible_sessions(host, thread_id)
    if caller_host.get() is not None:
        sessions = sessions.filter(host_id=current_host())
    return sessions.filter(thread_id=target).first()
