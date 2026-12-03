"""A persistent, single-worker job queue backed by the `jobs` table."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable
from typing import Any

Handler = Callable[[sqlite3.Connection, dict[str, Any]], None]
Event = dict[str, Any]
POLL_S = 0.1


def enqueue(conn: sqlite3.Connection, kind: str, track_id: int | None = None, payload: dict | None = None) -> int:
    """Queue a job; an identical queued or running job is returned instead of duplicated."""
    payload_json = json.dumps(payload, sort_keys=True) if payload is not None else None
    row = conn.execute(
        "select id from jobs where kind = ? and track_id is ? and payload is ? and state in ('queued','running') order by id limit 1",
        (kind, track_id, payload_json),
    ).fetchone()
    if row:
        return int(row["id"])
    cur = conn.execute("insert into jobs (kind, track_id, payload) values (?, ?, ?)", (kind, track_id, payload_json))
    return int(cur.lastrowid)


def retry(conn: sqlite3.Connection, job_id: int) -> None:
    """Put a failed job back in the queue."""
    conn.execute("update jobs set state = 'queued', error = null, progress = 0, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') where id = ? and state = 'failed'", (job_id,))


def _event(row: sqlite3.Row | dict) -> Event:
    return {
        "type": "job",
        "id": row["id"],
        "kind": row["kind"],
        "track_id": row["track_id"],
        "state": row["state"],
        "progress": row["progress"],
        "error": row["error"],
    }


class Worker:
    """Runs queued jobs one at a time on a background thread.

    Handlers receive `(conn, job)` where `job` is the jobs row as a dict with `payload`
    already decoded. A handler that raises marks the job failed with the message and the
    worker moves on. Jobs left `running` by a crash are re-queued at startup.
    """

    def __init__(self, conn_factory: Callable[[], sqlite3.Connection], handlers: dict[str, Handler], on_event: Callable[[Event], None]):
        self._conn_factory = conn_factory
        self._handlers = handlers
        self._on_event = on_event
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="fableton-jobs", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def wake(self) -> None:
        """Hint that new work was queued; the worker also polls on its own."""
        self._wake.set()

    def _run(self) -> None:
        conn = self._conn_factory()
        try:
            conn.execute("update jobs set state = 'queued' where state = 'running'")
            while not self._stop.is_set():
                row = conn.execute("select * from jobs where state = 'queued' order by id limit 1").fetchone()
                if row is None:
                    self._wake.wait(POLL_S)
                    self._wake.clear()
                    continue
                self._process(conn, dict(row))
        finally:
            conn.close()

    def _set_state(self, conn: sqlite3.Connection, job_id: int, state: str, error: str | None = None, progress: float | None = None) -> None:
        conn.execute(
            "update jobs set state = ?, error = ?, progress = coalesce(?, progress), updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') where id = ?",
            (state, error, progress, job_id),
        )
        self._on_event(_event(conn.execute("select * from jobs where id = ?", (job_id,)).fetchone()))

    def _process(self, conn: sqlite3.Connection, job: dict[str, Any]) -> None:
        job["payload"] = json.loads(job["payload"]) if job.get("payload") else None
        self._set_state(conn, job["id"], "running", progress=0.0)
        handler = self._handlers.get(job["kind"])
        if handler is None:
            self._set_state(conn, job["id"], "failed", error=f"No handler for {job['kind']}")
            return
        try:
            handler(conn, job)
        except Exception as e:  # noqa: BLE001 - the queue must survive any handler
            self._set_state(conn, job["id"], "failed", error=str(e)[:500])
            return
        self._set_state(conn, job["id"], "done", progress=1.0)
