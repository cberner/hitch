"""Outbound transport shared by the daemon and its detached workers."""

import json
import os
import ssl
import threading
import time
from functools import cache
from http.client import HTTPConnection, HTTPSConnection
from urllib.parse import urlsplit

from django.conf import settings
from django.utils.crypto import salted_hmac

_local = threading.local()
_tls = cache(ssl.create_default_context)


def local_session_token() -> str:
    # Detached workers on the server need the web process's live routing queue.
    # Scope their credential to session reads, separate from daemon credentials.
    if not settings.HITCH_DAEMONS:
        return ""
    return salted_hmac(
        "hitch.session", settings.HITCH_HOST_ID,
        secret=json.dumps(settings.HITCH_DAEMONS, sort_keys=True), algorithm="sha256",
    ).hexdigest()


def post(operation: str, body: bytes = b"") -> bytes:
    token = settings.HITCH_DAEMON_TOKEN
    url = settings.HITCH_SERVER_URL
    binary = operation in {"poll", "reply"}
    content_type = "application/octet-stream" if binary else "application/json"
    headers = {"X-Hitch-Host": settings.HITCH_HOST_ID, "Content-Type": content_type}
    if operation == "poll":
        from hitch.main.context_processors import server_git_hash

        headers.update({"X-Hitch-Tasks": "1", "X-Hitch-Revision": server_git_hash()})
    if not url and operation == "session":
        token = local_session_token()
        if not token:
            raise OSError("No remote hosts configured")
        bind = os.environ.get("HITCH_BIND") or "127.0.0.1:8000"
        url = "http://" + bind.replace("0.0.0.0:", "127.0.0.1:").replace("[::]:", "[::1]:")
        headers["Host"] = settings.ALLOWED_HOSTS[0].lstrip(".")
    headers["Authorization"] = f"Bearer {token}"
    # Reuse connections for bursts of API calls. Never replay a lost POST.
    connection: HTTPConnection | None = getattr(_local, "connection", None)
    if connection and time.monotonic() - _local.last_used >= 1:
        connection.close()
        connection = None
    if not connection:
        server = urlsplit(url)
        if server.scheme == "https":
            connection = HTTPSConnection(server.netloc, timeout=15, context=_tls())
        else:
            connection = HTTPConnection(server.netloc, timeout=15)
    try:
        connection.request("POST", f"/_hitch/v1/{operation}/", body, headers)
        response = connection.getresponse()
        # Named operations report missing resources, conflicts and domain
        # errors as JSON. Transport failures must never replay a write.
        if response.status != 200 and (binary or response.status not in (404, 409, 422)):
            raise OSError(f"Hitch daemon {operation} returned HTTP {response.status}")
        result = response.read()
    except Exception:
        connection.close()
        _local.connection = None
        raise
    _local.connection = connection
    _local.last_used = time.monotonic()
    return result
