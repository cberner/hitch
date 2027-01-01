"""Serve owner-bound requests without listening on a network socket."""

import io
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from typing import Any, override
from urllib.parse import unquote_to_bytes
from wsgiref.util import setup_testing_defaults

from django.conf import settings
from django.core.handlers.wsgi import WSGIHandler, WSGIRequest
from django.core.management.base import BaseCommand, CommandError
from django.db import close_old_connections
from django.http import HttpResponse, StreamingHttpResponse
from django.urls import Resolver404, resolve

from hitch.main import repos
from hitch.main.runtime import host_tasks, session_tool
from hitch.main.runtime.daemon_client import post

logger = logging.getLogger(__name__)


def _request(info: dict[str, Any], body: bytes) -> WSGIRequest:
    path, _, query = info["path"].partition("?")
    environ: dict[str, Any] = {
        "REQUEST_METHOD": info["method"], "QUERY_STRING": query, "wsgi.url_scheme": info["scheme"],
        "wsgi.input": io.BytesIO(body), "PATH_INFO": unquote_to_bytes(path).decode("latin1"),
        "hitch.settings": info["settings"], "hitch.guest_model_unset": info["guest_model_unset"],
        "CONTENT_LENGTH": str(len(body)), "hitch.offline": info["offline"], "hitch.user": info.get("user"),
    }
    setup_testing_defaults(environ)
    for name, value in info["headers"].items():
        key = "CONTENT_TYPE" if name == "Content-Type" else "HTTP_" + name.upper().replace("-", "_")
        environ[key] = value
    return WSGIRequest(environ)


def _serve(handler: WSGIHandler, info: dict[str, Any], body: bytes) -> None:
    def reply(data: bytes, done: bool, **fields: Any) -> None:
        header = json.dumps(dict(fields, id=info["id"], done=done))
        post("reply", header.encode() + b"\n" + data)

    close_old_connections()
    try:
        if "source_checkout" in info:
            reply(repos.clone_origin(info["source_checkout"]).encode(), True)
            return
        if "session_caller_host" in info:
            reply(session_tool.owner_request(info["session_caller_host"], body), True)
            return
        if "task" in info:
            try:
                result = host_tasks.execute(info["task"], info["arguments"], body)
            except repos.ProjectSyncError as exc:
                reply(str(exc).encode(), True, error="ProjectSyncError")
            except Exception:
                logger.exception("Could not execute host task %s", info["task"])
                reply(b"", True, failed=True)
            else:
                reply(result, True)
            return
        try:
            request = _request(info, body)
            if not resolve(request.path_info).kwargs.get("session_id"):
                raise ValueError("Only session requests may be forwarded")
        except (KeyError, ValueError, Resolver404):
            reply(b"Incompatible session request.", True, status=503, headers=[], cookies=[])
            return
        response = handler.get_response(request)
        try:
            reply(
                response.content if isinstance(response, HttpResponse) else b"", not response.streaming,
                status=response.status_code, headers=list(response.items()),
                cookies=[c.OutputString() for c in response.cookies.values()],
            )
            if isinstance(response, StreamingHttpResponse):
                for chunk in response:
                    reply(chunk, False)
                reply(b"", True)
        finally:
            response.close()
    except Exception:
        logger.exception("Could not serve Hitch request")
    finally:
        close_old_connections()


class Command(BaseCommand):
    help = "Run this host's Hitch execution daemon"
    requires_system_checks: list[str] = []

    @override
    def handle(self, *args: Any, **options: Any) -> None:
        if not settings.HITCH_SERVER_URL:
            raise CommandError("Configure HITCH_SERVER_URL, HITCH_HOST_ID and HITCH_DAEMON_TOKEN")
        # Load the registered host tasks even before the first session request.
        from hitch import urls  # noqa: F401

        handler = WSGIHandler()
        with ThreadPoolExecutor(max_workers=64) as pool:
            while True:
                started = time.monotonic()
                try:
                    payload = post("poll")
                except (OSError, HTTPException):
                    logger.exception("Cannot reach Hitch server")
                    time.sleep(3)
                    continue
                if not payload:
                    # Only throttle immediate empty replies when the server is at capacity.
                    remaining = 0.25 - (time.monotonic() - started)
                    if remaining > 0:
                        time.sleep(remaining)
                    continue
                header, _, body = payload.partition(b"\n")
                try:
                    info = json.loads(header)
                except ValueError:
                    logger.exception("Invalid response from Hitch server")
                    time.sleep(3)
                    continue
                settings.HITCH_HOSTS = info["hosts"]
                pool.submit(_serve, handler, info, body)
