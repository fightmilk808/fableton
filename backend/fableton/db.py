"""SQLite connection and numbered SQL migrations."""

from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_NAME = re.compile(r"^(\d{4})_.*\.sql$")


def connect(path: Path) -> sqlite3.Connection:
    """Open the database with Row rows, WAL journaling and foreign keys on.

    Use a connection from one thread at a time. sqlite3 keeps one prepared statement per
    SQL text and gives it to every `execute` of that text, so two threads running the same
    query on one connection bind and step the same statement: one gets "bad parameter or
    other API misuse", or the other's row. Code that runs on several threads takes its
    connection from `ThreadConnections`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("pragma journal_mode=wal")
    conn.execute("pragma foreign_keys=on")
    conn.execute("pragma busy_timeout=5000")
    return conn


class ThreadConnections:
    """One connection to the database per thread, opened the first time that thread asks.

    WAL lets every thread read while one writes, and `busy_timeout` queues the writers.
    A connection whose thread has ended is closed when the next new thread asks for one.
    Left to the garbage collector it would hold its file descriptors until a full
    collection, and the request pool swaps idle threads for new ones on every burst.
    """

    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()
        self._by_thread: dict[threading.Thread, sqlite3.Connection] = {}

    def get(self) -> sqlite3.Connection:
        """The calling thread's connection."""
        me = threading.current_thread()
        with self._lock:
            conn = self._by_thread.get(me)
            if conn is None:
                for thread in [t for t in self._by_thread if not t.is_alive()]:
                    self._by_thread.pop(thread).close()
                conn = self._by_thread[me] = connect(self._path)
            return conn

    def close(self) -> None:
        """Close every thread's connection."""
        with self._lock:
            for conn in self._by_thread.values():
                conn.close()
            self._by_thread.clear()


def migrate(conn: sqlite3.Connection) -> int:
    """Apply every unapplied `NNNN_*.sql` in order; return the current version."""
    conn.execute("create table if not exists schema_version (version integer primary key, applied_at text not null)")
    done = {r["version"] for r in conn.execute("select version from schema_version")}
    files = sorted(p for p in MIGRATIONS_DIR.glob("*.sql") if _NAME.match(p.name))
    for file in files:
        version = int(_NAME.match(file.name).group(1))
        if version in done:
            continue
        # executescript commits any open transaction first, so the script
        # carries its own BEGIN/COMMIT and the version row rides inside it.
        script = (
            "begin;\n"
            + file.read_text()
            + f"\ninsert into schema_version (version, applied_at) values ({version}, strftime('%Y-%m-%dT%H:%M:%fZ','now'));\ncommit;"
        )
        conn.executescript(script)
    row = conn.execute("select coalesce(max(version), 0) as v from schema_version").fetchone()
    return int(row["v"])
