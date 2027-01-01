"""Named execution-host operations carried by the authenticated v1 long poll."""

import inspect
import json
from collections.abc import Callable
from queue import Empty
from typing import Any, cast

from django.conf import settings

from hitch.main.repos import ProjectSyncError
from hitch.main.runtime.api import _adapter, _encode, _hints, _schema

_handlers: dict[str, Callable[..., Any]] = {}
_names: dict[Callable[..., Any], str] = {}


class HostUnavailableError(Exception):
    pass


def task[**P, R](name: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def register(handler: Callable[P, R]) -> Callable[P, R]:
        if name in _handlers:
            raise ValueError(f"Duplicate host operation {name}")
        _handlers[name] = handler
        _names[handler] = name
        return handler

    return register


def execute(name: str, arguments: dict[str, Any], body: bytes) -> bytes:
    handler = _handlers[name]
    if name == "sessions/start":
        sizes = arguments.pop("image_sizes")
        images = []
        offset = 0
        for size in sizes:
            if not isinstance(size, int) or size < 0 or size > len(body) - offset:
                raise ValueError("Invalid image size")
            images.append(body[offset:offset + size])
            offset += size
        if offset != len(body):
            raise ValueError("Invalid attachment data")
        arguments["images"] = images
    args = _schema(handler).model_validate(arguments)
    result = handler(**vars(args))
    return json.dumps(result, default=_encode).encode()


def run[**P, R](host: str, handler: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
    from hitch.main.runtime import routing

    if host == settings.HITCH_HOST_ID:
        return handler(*args, **kwargs)
    if not routing.supports_tasks(host):
        raise HostUnavailableError("Update and restart the execution daemon.")
    name = _names[handler]
    arguments = inspect.signature(handler).bind(*args, **kwargs).arguments
    body = b""
    if name == "sessions/start":
        images = arguments.pop("images")
        arguments["image_sizes"] = [len(data) for data in images]
        body = b"".join(images)
    job = routing.Job(host, b"")
    header = {"id": job.key, "hosts": settings.HITCH_HOSTS, "task": name, "arguments": arguments}
    job.payload = json.dumps(header, default=_encode).encode() + b"\n" + body
    routing._enqueue(job)
    try:
        info, result = job.receive()
        if info.get("error") == "ProjectSyncError":
            raise ProjectSyncError(result.decode(errors="replace"))
        if not info.get("done") or info.get("failed"):
            raise HostUnavailableError("Execution host operation failed.")
        return cast(R, _adapter(_hints(handler)["return"]).validate_json(result))
    except (Empty, ValueError) as exc:
        raise HostUnavailableError("Could not confirm execution host result.") from exc
    finally:
        job.close()
