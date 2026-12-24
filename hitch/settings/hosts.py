"""A single central Hitch server and outbound-only, trusted execution daemons."""

import json
import re
from urllib.parse import urlsplit

from django.core.exceptions import ImproperlyConfigured


def host_tokens(raw: str, local: str, server: str, token: str) -> dict[str, str]:
    def valid_name(name: str) -> bool:
        return re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name) is not None

    def valid_key(value: object) -> bool:
        return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]{32,256}", value))

    if not valid_name(local):
        raise ImproperlyConfigured("Invalid HITCH_HOST_ID")
    if server or token:
        url = urlsplit(server)
        if (
            raw
            or not valid_key(token)
            or not url.hostname
            or url.username is not None
            or url.path
            or url.query
            or url.fragment
            or url.port == 0
            or (
                url.scheme != "https"
                and not (url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"})
            )
        ):
            raise ImproperlyConfigured("Configure HITCH_SERVER_URL (HTTPS or loopback) and HITCH_DAEMON_TOKEN only")
        return {}
    if not raw:
        return {}
    try:
        hosts = json.loads(raw)
        if not isinstance(hosts, dict) or local in hosts:
            raise ValueError
        if any(not valid_name(name) or not valid_key(key) for name, key in hosts.items()):
            raise ValueError
        if len(set(hosts.values())) != len(hosts):
            raise ValueError
    except ValueError as exc:
        raise ImproperlyConfigured("HITCH_DAEMONS must map remote IDs to distinct URL-safe tokens") from exc
    return hosts
