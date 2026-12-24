"""Django SQLite dialect over the central Hitch daemon API. No local database."""

import json
import sqlite3
import time
from collections.abc import Iterator
from http.client import HTTPException
from typing import Any, override

from django.db.backends.sqlite3.base import DatabaseWrapper as SQLiteWrapper
from django.db.backends.sqlite3.operations import DatabaseOperations

from hitch.main.runtime.daemon_client import post


class RemoteConnection:
    transaction: str | None = None

    def getlimit(self, category: int) -> int:
        # Use conservative batches, independent of the server's SQLite build.
        if category == sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER:
            return 999
        raise ValueError(category)

    def request(self, op: str, **data: Any) -> dict[str, Any]:
        body = json.dumps(dict(data, op=op, transaction=self.transaction)).encode()
        deadline = time.monotonic() + 60
        while True:
            try:
                result: dict[str, Any] = json.loads(post("state", body))
            except (OSError, HTTPException, ValueError) as exc:
                raise sqlite3.OperationalError("Hitch server unavailable") from exc
            error = result.get("error")
            if not error:
                return result
            if error == "integrity":
                raise sqlite3.IntegrityError(result["message"])
            # Only retry an explicit lock refusal. A lost response may have committed.
            if error != "busy":
                raise sqlite3.OperationalError(result.get("message", error))
            if time.monotonic() >= deadline:
                raise sqlite3.OperationalError("database is locked")
            time.sleep(0.1)

    def begin(self) -> None:
        self.transaction = self.request("begin")["transaction"]

    def commit(self) -> None:
        if self.transaction:
            try:
                self.request("commit")
            finally:
                self.transaction = None

    def rollback(self) -> None:
        if self.transaction:
            try:
                self.request("rollback")
            finally:
                self.transaction = None

    def close(self) -> None:
        self.rollback()


class RemoteCursor:
    def __init__(self, connection: RemoteConnection):
        self.connection = connection
        self.rows: Iterator[list[Any]] = iter(())

    def execute(self, sql: str, params: Any = None) -> None:
        result = self.connection.request("execute", sql=sql, params=params)
        self.description = result["description"]
        self.rowcount = result["rowcount"]
        self.lastrowid = result["lastrowid"]
        self.rows = iter(result["rows"])

    def executemany(self, sql: str, param_list: Any) -> None:
        for params in param_list:
            self.execute(sql, params)

    def fetchone(self) -> list[Any] | None:
        return next(self.rows, None)

    def fetchmany(self, size: int = 1) -> list[list[Any]]:
        from itertools import islice
        return list(islice(self.rows, size))

    def fetchall(self) -> list[list[Any]]:
        return list(self.rows)

    def __iter__(self) -> Iterator[list[Any]]:
        return self.rows

    def close(self) -> None:
        self.rows = iter(())


class Operations(DatabaseOperations):
    @override
    def last_executed_query(self, cursor: Any, sql: str, params: Any) -> str:
        return sql


class DatabaseWrapper(SQLiteWrapper):
    ops_class = Operations

    @override
    def get_new_connection(self, conn_params: Any) -> RemoteConnection:
        return RemoteConnection()

    @override
    def create_cursor(self, name: Any = None) -> RemoteCursor:
        return RemoteCursor(self.connection)

    def _start_transaction_under_autocommit(self) -> None:
        self.connection.begin()
