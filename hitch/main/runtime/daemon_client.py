"""Outbound transport shared by the daemon and its detached workers."""

import ssl
import threading
import time
from functools import cache
from http.client import HTTPConnection, HTTPSConnection
from urllib.parse import urlsplit

from django.conf import settings

_local = threading.local()
_tls = cache(ssl.create_default_context)


def post(operation: str, body: bytes = b"") -> bytes:
    # Reuse connections for bursts of ORM requests. Never replay a lost POST.
    connection: HTTPConnection | None = getattr(_local, "connection", None)
    if connection and time.monotonic() - _local.last_used >= 1:
        connection.close()
        connection = None
    if not connection:
        server = urlsplit(settings.HITCH_SERVER_URL)
        if server.scheme == "https":
            connection = HTTPSConnection(server.netloc, timeout=15, context=_tls())
        else:
            connection = HTTPConnection(server.netloc, timeout=15)
    try:
        connection.request("POST", f"/_hitch/daemon/{operation}/", body, {
            "Authorization": f"Bearer {settings.HITCH_DAEMON_TOKEN}",
            "X-Hitch-Host": settings.HITCH_HOST_ID,
            "Content-Type": "application/octet-stream",
        })
        response = connection.getresponse()
        if response.status != 200:
            raise OSError(f"Hitch daemon {operation} returned HTTP {response.status}")
        result = response.read()
    except Exception:
        connection.close()
        _local.connection = None
        raise
    _local.connection = connection
    _local.last_used = time.monotonic()
    return result
