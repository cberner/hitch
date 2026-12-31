"""Project-scoped session communication through Hitch dynamic tools."""

from typing import Any

from django.conf import settings
from django.db import transaction
from django.db.models import Exists, F, OuterRef, Q, QuerySet

from hitch.main.models import CodexInstance, SessionMetadata, SwarmBoard, SwarmMessage, SwarmSubscription, current_host
from hitch.main.runtime.api import operation


class SwarmError(ValueError):
    pass


def project_sessions() -> QuerySet[SessionMetadata]:
    return SessionMetadata.all_hosts.filter(
        Q(promoted=True) | ~Q(codex_thread_source="subagent"),
        project__isnull=False, codex_archived=False,
    )


def pending_board_notices() -> QuerySet[SwarmSubscription]:
    return SwarmSubscription.objects.filter(
        latest_id__gt=F("after_id"), board__archived=False, board__first__isnull=True,
        recipient__in=project_sessions().filter(host_id=current_host()),
        recipient__project_id=F("board__project_id"),
    )


def _caller(thread_id: str) -> SessionMetadata:
    session = project_sessions().filter(thread_id=thread_id, host_id=current_host()).first()
    if not session:
        raise SwarmError("Swarm requires an unarchived session assigned to a project.")
    return session


def _text(args: dict[str, Any], key: str, limit: int) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > limit:
        raise SwarmError(f"{key} must be a nonempty string up to {limit} characters.")
    return value.strip()


def _number(args: dict[str, Any], key: str, *, allow_zero: bool = False) -> int:
    value = args.get(key)
    if type(value) is not int or not (0 if allow_zero else 1) <= value < 2**63:
        raise SwarmError(f"{key} must be a {'nonnegative' if allow_zero else 'positive'} integer.")
    return value


def _summary(board: SwarmBoard) -> dict[str, Any]:
    return {"board_id": board.pk, "name": board.display_name, "archived": board.archived}


def _post(
    board: SwarmBoard, sender: SessionMetadata, args: dict[str, Any], recipient: SessionMetadata | None = None,
) -> dict[str, Any]:
    message = SwarmMessage.objects.create(
        board=board, sender=sender, sender_name=sender.display_name,
        body=_text(args, "message", 16000), recipient=recipient,
    )
    if recipient is None:
        board.subscriptions.exclude(recipient=sender).update(latest_id=message.pk)
        board.subscriptions.filter(recipient=sender, latest_id__lte=F("after_id")).update(after_id=message.pk)
    return {**_summary(board), "message_id": message.pk}


def _read(board: SwarmBoard, args: dict[str, Any], subscriber: SessionMetadata | None = None) -> dict[str, Any]:
    rows = board.messages.select_related("sender").order_by("id")
    if "after_id" in args:
        rows = rows.filter(pk__gt=_number(args, "after_id", allow_zero=subscriber is not None))
    page = list(rows[:51])
    if subscriber is not None and page:
        last = page[:50][-1].pk
        board.subscriptions.filter(recipient=subscriber, after_id__lt=last).update(after_id=last)
    return {
        **_summary(board),
        "messages": [
            {"id": row.pk, "sender": row.sender_name, "session_id": row.sender.thread_id,
             "message": row.body, "created_at": row.created_at.isoformat()}
            for row in page[:50]
        ],
        "has_more": len(page) > 50,
    }


@operation("swarm/boards")
@transaction.atomic
def message_board(thread_id: str, args: dict[str, Any]) -> dict[str, Any]:
    caller = _caller(thread_id)
    assert caller.project_id is not None
    boards = SwarmBoard.objects.filter(project_id=caller.project_id, first__isnull=True)
    action = args.get("action")
    if action == "list":
        subscribed = SwarmSubscription.objects.filter(board=OuterRef("pk"), recipient=caller)
        return {"boards": [
            {**_summary(board), "subscribed": board.subscribed}
            for board in boards.annotate(subscribed=Exists(subscribed)).order_by("archived", "name")
        ]}
    if action == "create":
        name = _text(args, "name", 200)
        new_board, created = boards.get_or_create(project_id=caller.project_id, name=name, archived=False)
        if not created:
            raise SwarmError("An active board already has that name.")
        return {**_summary(new_board), "subscribed": False}
    if action not in ("read", "archive", "post", "subscribe", "unsubscribe"):
        raise SwarmError("Choose list, create, read, post, subscribe, unsubscribe, or archive.")
    board = boards.filter(pk=_number(args, "board_id")).first()
    if not board:
        raise SwarmError("Board not found in this project.")
    if action == "read":
        return _read(board, args, caller)
    if action == "unsubscribe":
        board.subscriptions.filter(recipient=caller).delete()
        return {**_summary(board), "subscribed": False}
    if action == "archive":
        board.archive()
        return _summary(board)
    if board.archived:
        raise SwarmError("Archived boards are read-only.")
    if action == "subscribe":
        latest = board.messages.order_by("-pk").values_list("pk", flat=True).first()
        subscription, _ = board.subscriptions.get_or_create(recipient=caller, defaults={"after_id": latest or 0})
        return {**_summary(board), "subscribed": True, "after_id": subscription.after_id}
    return _post(board, caller, args)


@operation("swarm/messages")
@transaction.atomic
def dm(thread_id: str, args: dict[str, Any]) -> dict[str, Any]:
    caller = _caller(thread_id)
    assert caller.project_id is not None
    peers = project_sessions().filter(project_id=caller.project_id).exclude(pk=caller.pk).filter(
        Exists(CodexInstance.all_hosts.filter(thread_id=OuterRef("thread_id"), host_id=OuterRef("host_id")))
    )
    conversations = SwarmBoard.with_participants().filter(
        Q(first=caller) | Q(second=caller), project_id=caller.project_id,
    )
    action = args.get("action")
    if action == "sessions":
        return {"sessions": [
            {"session_id": peer.thread_id, "name": peer.display_name,
             **({"host": peer.host_id} if settings.HITCH_HOSTS else {})}
            for peer in peers.order_by("-codex_updated_at", "-pk")
        ]}
    if action == "list":
        return {"conversations": [
            {**_summary(board), "session_id": (
                board.second.thread_id if board.first_id == caller.pk else board.first.thread_id
            )}
            for board in conversations.order_by("-pk")
            if board.first and board.second
        ]}
    if action not in ("read", "send"):
        raise SwarmError("Choose sessions, list, read, or send.")
    target = _text(args, "session_id", 128)
    if action == "read":
        board = conversations.filter(Q(first__thread_id=target) | Q(second__thread_id=target)).first()
        if not board or target == thread_id:
            raise SwarmError("Conversation not found.")
        return _read(board, args)
    peer = peers.filter(thread_id=target).first()
    if not peer:
        raise SwarmError("Choose another available session in this project using action sessions.")
    first, second = (caller, peer) if caller.pk < peer.pk else (peer, caller)
    board, created = SwarmBoard.with_participants().get_or_create(
        project_id=caller.project_id, first=first, second=second,
        defaults={"name": f"{caller.display_name} to {peer.display_name}"},
    )
    if created:
        board.opening_sender_id = caller.pk
    elif board.archived:
        board.archived = False
        board.save(update_fields=["archived"])
    return {**_post(board, caller, args, peer), "delivery": "queued"}
