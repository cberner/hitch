"""Typed, named operations shared by the central process and its remote callers."""

import inspect
import json
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from datetime import datetime, timedelta
from functools import cache, wraps
from http.client import HTTPException
from types import GenericAlias, UnionType
from typing import Any, cast, get_args, get_origin, get_type_hints

from django.conf import settings
from django.core.exceptions import ObjectDoesNotExist
from django.db import IntegrityError, OperationalError, models, transaction
from django.http import JsonResponse
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, create_model

from hitch.main.runtime import daemon_client

caller_host: ContextVar[str | None] = ContextVar("caller_host", default=None)
_handlers: dict[str, Callable[..., Any]] = {}


def after_commit(callback: Callable[[], Any]) -> None:
    if settings.HITCH_SERVER_URL:
        callback()
    else:
        transaction.on_commit(callback)


def _encode(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, timedelta):
        return _adapter(timedelta).dump_python(value, mode="json")
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_unset=True)
    if isinstance(value, Iterable):
        return list(value)
    if isinstance(value, models.Model):
        from hitch.main.models import Project, SessionMetadata, SwarmMessage, SwarmSubscription

        if value._meta.app_label != "main":
            raise TypeError("Only Hitch snapshots can be returned by the host API")
        # Return snapshots, including already-loaded forward relations. Never
        # trigger a deferred field read on the receiving host.
        data = {f.attname: vars(value)[f.attname] for f in value._meta.concrete_fields if f.attname in vars(value)}
        if isinstance(value, SessionMetadata | SwarmMessage | SwarmSubscription):
            data.update(value._state.fields_cache)
        if isinstance(value, Project):
            data["checkouts"] = list(value.checkouts.all())
        return data
    return TypeAdapter(type(value)).dump_python(value, mode="json")


@cache
def _adapter(kind: Any) -> TypeAdapter[Any]:
    return TypeAdapter(kind)


def _decode(kind: Any, value: Any) -> Any:
    if value is None or kind is Any:
        return value
    origin = get_origin(kind)
    args = get_args(kind)
    if origin is UnionType and len(args) == 2 and type(None) in args:
        return _decode(next(arg for arg in args if arg is not type(None)), value)
    if origin is list:
        return [_decode(args[0], item) for item in value]
    if origin is dict and args[0] is str:
        return {key: _decode(args[1], item) for key, item in value.items()}
    if origin is tuple and len(args) == len(value) and Ellipsis not in args:
        return tuple(_decode(k, item) for k, item in zip(args, value, strict=True))
    if isinstance(kind, type) and issubclass(kind, models.Model):
        from hitch.main.models import Project, ProjectCheckout

        fields = {f.attname: f.to_python(value[f.attname]) for f in kind._meta.concrete_fields if f.attname in value}
        row = kind.from_db("default", list(fields), list(fields.values()))
        for field in kind._meta.concrete_fields:
            if field.is_relation and field.name in value:
                row._state.fields_cache[field.name] = _decode(field.related_model, value[field.name])
        if isinstance(row, Project):
            row.remote_checkouts = _decode(list[ProjectCheckout], value["checkouts"])
        return row
    return _adapter(kind).validate_python(value)


@cache
def _hints(handler: Callable[..., Any]) -> dict[str, Any]:
    return get_type_hints(handler)


@cache
def _schema(handler: Callable[..., Any]) -> type[BaseModel]:
    hints = _hints(handler)
    fields: dict[str, Any] = {}
    for name, param in inspect.signature(handler).parameters.items():
        kind = hints[name]
        # Validate the entire batch before a handler can make any writes.
        if get_origin(kind) is Iterable:
            kind = GenericAlias(list, get_args(kind))
        fields[name] = (kind, ... if param.default is inspect.Parameter.empty else param.default)
    return create_model(handler.__name__, __config__=ConfigDict(extra="forbid", strict=True), **fields)


@cache
def _errors() -> tuple[type[Exception], ...]:
    from hitch.main.runtime.codex_pool import InputAttachmentLimitExceededError
    from hitch.main.runtime.session_tool import SessionError
    from hitch.main.swarm import SwarmError
    from hitch.main.workflows.pr_watch import PrWatchError

    return (SwarmError, SessionError, PrWatchError, InputAttachmentLimitExceededError, IntegrityError, ValueError)


def dispatch(host: str, path: str, body: bytes) -> JsonResponse:
    handler = _handlers.get(path)
    if handler is None:
        return JsonResponse({"error": "unknown operation"}, status=404)
    try:
        args = _schema(handler).model_validate_json(body)
    except ValidationError:
        return JsonResponse({"error": "invalid arguments"}, status=400)
    token = caller_host.set(host)
    try:
        result = handler(**vars(args))
        return JsonResponse({"result": result}, json_dumps_params={"default": _encode})
    except ObjectDoesNotExist:
        return JsonResponse({"error": "missing"}, status=404)
    except _errors() as exc:
        if isinstance(exc, IntegrityError):
            return JsonResponse({"error": "IntegrityError", "message": "Conflicting state"}, status=409)
        return JsonResponse({"error": type(exc).__name__, "message": str(exc)}, status=422)
    finally:
        caller_host.reset(token)


def operation[**P, R](path: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Only explicitly registered functions are reachable. Local calls stay in process."""
    def register(handler: Callable[P, R]) -> Callable[P, R]:
        if path in _handlers:
            raise ValueError(f"Duplicate API operation {path}")
        _handlers[path] = handler
        signature = inspect.signature(handler)

        @wraps(handler)
        def call(*args: P.args, **kwargs: P.kwargs) -> R:
            if not settings.HITCH_SERVER_URL:
                return handler(*args, **kwargs)
            payload = signature.bind(*args, **kwargs).arguments
            body = json.dumps(payload, default=_encode).encode()
            try:
                response = json.loads(daemon_client.post(path, body))
            except (OSError, HTTPException, ValueError) as exc:
                raise OperationalError(f"Hitch API unavailable for {path}") from exc
            if not isinstance(response, dict) or not ({"result", "error"} & response.keys()):
                raise OperationalError(f"Invalid API response for {path}")
            if error := response.get("error"):
                if error == "missing":
                    raise ObjectDoesNotExist
                for kind in _errors():
                    if kind.__name__ == error:
                        raise kind(response["message"])
                raise OperationalError(error)
            return cast(R, _decode(_hints(handler)["return"], response["result"]))

        return call
    return register
