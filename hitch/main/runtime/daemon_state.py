"""Execute trusted daemon ORM statements against the server's SQLite file."""

import json
import secrets
import sqlite3
import threading
import time
from typing import Any

from django.conf import settings
from django.db.backends.sqlite3._functions import register  # type: ignore[import-untyped]
from django.db.backends.sqlite3.base import SQLiteCursorWrapper
from django.http import JsonResponse

_FUNCTIONS = {
    "abs", "avg", "coalesce", "count", "date", "datetime", "django_date_extract", "django_date_trunc",
    "django_datetime_cast_date", "django_datetime_extract", "django_datetime_trunc", "django_format_dtdelta",
    "django_timestamp_diff", "glob", "ifnull", "instr", "json", "json_array", "json_array_length",
    "json_extract", "json_type", "json_valid", "length", "like", "lower", "ltrim", "max", "min", "nullif",
    "quote", "replace", "round", "rtrim", "strftime", "substr", "sum", "trim", "upper",
}


def _authorize(action: int, name: str | None, arg: str | None, db: str | None, source: str | None) -> int:
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg in _FUNCTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_SAVEPOINT:
        return sqlite3.SQLITE_OK
    if db == "main" and name:
        if action == sqlite3.SQLITE_READ and name == "auth_user":
            return sqlite3.SQLITE_OK
        if (name.startswith("main_") or name == "django_session") and action in (
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_UPDATE,
            sqlite3.SQLITE_INSERT,
            sqlite3.SQLITE_DELETE,
        ):
            return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(
        str(settings.DATABASES["default"]["NAME"]),
        isolation_level=None,
        check_same_thread=False,
        uri=True,
        timeout=0.1,
    )
    conn.execute("PRAGMA foreign_keys=ON")
    register(conn)
    return conn


def _execute(conn: sqlite3.Connection, data: dict[str, Any]) -> JsonResponse:
    cursor = conn.cursor(factory=SQLiteCursorWrapper)
    cursor.execute(data["sql"], data["params"])
    rows = cursor.fetchall()
    return JsonResponse(
        {
            "rows": rows,
            "description": cursor.description,
            "rowcount": cursor.rowcount,
            "lastrowid": cursor.lastrowid,
        }
    )


class Transactions:
    """SQLite has one IMMEDIATE writer. Roll it back if the client disappears."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.owner: tuple[str, str] | None = None
        self.deadline = 0.0
        self.connection: sqlite3.Connection | None = None
        self.reaping = False

    def _expire(self) -> None:
        while True:
            with self.lock:
                remaining = self.deadline - time.monotonic()
                if self.connection and remaining <= 0:
                    self._close()
                if not self.connection:
                    self.reaping = False
                    return
            time.sleep(remaining)

    def _close(self) -> None:
        assert self.connection
        self.connection.close()
        self.connection = None
        self.owner = None

    def handle(self, host: str, data: dict[str, Any]) -> JsonResponse:
        op = data["op"]
        transaction = data.get("transaction")
        if op == "execute" and not transaction:
            conn = _connect()
            try:
                conn.set_authorizer(_authorize)
                return _execute(conn, data)
            finally:
                conn.close()
        with self.lock:
            if self.connection and self.deadline <= time.monotonic():
                self._close()
            if op == "begin" and not transaction:
                if self.connection:
                    return JsonResponse({"error": "busy"})
                conn = _connect()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.set_authorizer(_authorize)
                except Exception:
                    conn.close()
                    raise
                key = secrets.token_urlsafe()
                self.connection = conn
                self.owner = (host, key)
                self.deadline = time.monotonic() + 30
                if not self.reaping:
                    self.reaping = True
                    threading.Thread(target=self._expire, daemon=True).start()
                return JsonResponse({"transaction": key})
            if self.owner != (host, transaction) or not self.connection:
                return JsonResponse({"error": "expired"})
            if op == "execute":
                self.deadline = time.monotonic() + 30
                return _execute(self.connection, data)
            if op in {"commit", "rollback"}:
                try:
                    if op == "commit":
                        self.connection.set_authorizer(None)
                        self.connection.commit()
                finally:
                    self._close()
                return JsonResponse({})
            return JsonResponse({"error": "invalid"})


_transactions = Transactions()


def state_request(host: str, body: bytes) -> JsonResponse:
    try:
        return _transactions.handle(host, json.loads(body))
    except (TypeError, ValueError, KeyError, OverflowError):
        return JsonResponse({"error": "invalid"}, status=400)
    except sqlite3.IntegrityError as exc:
        return JsonResponse({"error": "integrity", "message": str(exc)})
    except sqlite3.Error as exc:
        if getattr(exc, "sqlite_errorcode", 0) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            return JsonResponse({"error": "busy"})
        return JsonResponse({"error": "database", "message": str(exc)})
