import threading
import time
from pathlib import Path

import pytest

from fableton.db import connect, migrate
from fableton.jobs import Worker, enqueue, retry


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    p = tmp_path / "db.sqlite"
    c = connect(p)
    migrate(c)
    c.execute("insert into tracks (content_hash, path, title) values ('h', '/a.wav', 'A')")
    c.execute("insert into tracks (content_hash, path, title) values ('h2', '/b.wav', 'B')")
    c.close()
    return p


def wait_until(pred, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def states(conn):
    return [r["state"] for r in conn.execute("select state from jobs order by id")]


def test_enqueue_dedupes_identical_active_job(db_path):
    conn = connect(db_path)
    a = enqueue(conn, "analyze", track_id=1)
    b = enqueue(conn, "analyze", track_id=1)
    c = enqueue(conn, "separate", track_id=1)
    d = enqueue(conn, "analyze", track_id=2)
    assert a == b and a != c and a != d
    assert conn.execute("select count(*) from jobs").fetchone()[0] == 3


def test_enqueue_after_done_creates_new_job(db_path):
    conn = connect(db_path)
    a = enqueue(conn, "analyze", track_id=1)
    conn.execute("update jobs set state = 'done' where id = ?", (a,))
    assert enqueue(conn, "analyze", track_id=1) != a


def test_worker_runs_handler_and_marks_done(db_path):
    seen = []
    events = []

    def handler(conn, job):
        seen.append((job["kind"], job["track_id"]))

    w = Worker(lambda: connect(db_path), {"analyze": handler}, events.append)
    conn = connect(db_path)
    enqueue(conn, "analyze", track_id=1)
    w.start()
    try:
        assert wait_until(lambda: states(conn) == ["done"])
    finally:
        w.stop()
    assert seen == [("analyze", 1)]


def test_handler_exception_marks_failed_and_continues_to_next_job(db_path):
    def handler(conn, job):
        if job["track_id"] == 1:
            raise RuntimeError("boom")

    conn = connect(db_path)
    enqueue(conn, "analyze", track_id=1)
    enqueue(conn, "analyze", track_id=2)
    w = Worker(lambda: connect(db_path), {"analyze": handler}, lambda e: None)
    w.start()
    try:
        assert wait_until(lambda: states(conn) == ["failed", "done"])
    finally:
        w.stop()
    assert conn.execute("select error from jobs where id = 1").fetchone()["error"] == "boom"


def test_running_jobs_requeued_on_startup(db_path):
    conn = connect(db_path)
    jid = enqueue(conn, "analyze", track_id=1)
    conn.execute("update jobs set state = 'running' where id = ?", (jid,))
    done = threading.Event()
    w = Worker(lambda: connect(db_path), {"analyze": lambda c, j: done.set()}, lambda e: None)
    w.start()
    try:
        assert done.wait(3.0)
        assert wait_until(lambda: states(conn) == ["done"])
    finally:
        w.stop()


def test_retry_requeues_failed(db_path):
    conn = connect(db_path)
    jid = enqueue(conn, "analyze", track_id=1)
    conn.execute("update jobs set state = 'failed', error = 'x' where id = ?", (jid,))
    retry(conn, jid)
    row = conn.execute("select state, error from jobs where id = ?", (jid,)).fetchone()
    assert row["state"] == "queued" and row["error"] is None


def test_unknown_kind_marks_failed(db_path):
    conn = connect(db_path)
    enqueue(conn, "download", payload={"url": "x"})
    w = Worker(lambda: connect(db_path), {}, lambda e: None)
    w.start()
    try:
        assert wait_until(lambda: states(conn) == ["failed"])
    finally:
        w.stop()


def test_events_emitted_in_order(db_path):
    events = []
    conn = connect(db_path)
    enqueue(conn, "analyze", track_id=1)
    w = Worker(lambda: connect(db_path), {"analyze": lambda c, j: None}, events.append)
    w.start()
    try:
        assert wait_until(lambda: any(e["state"] == "done" for e in events))
    finally:
        w.stop()
    assert [e["state"] for e in events] == ["running", "done"]
    assert events[0]["kind"] == "analyze" and events[0]["id"] == 1
    assert set(events[0]) >= {"type", "id", "kind", "state", "progress", "error", "track_id"}
