import sqlite3
import threading
from pathlib import Path

import pytest

from fableton.db import ThreadConnections, connect, migrate

EXPECTED_TABLES = {"tracks", "jobs", "watched_folders", "slots", "schema_version"}


@pytest.fixture
def conn(tmp_path: Path):
    c = connect(tmp_path / "t.db")
    migrate(c)
    yield c
    c.close()


def _tables(conn) -> set[str]:
    rows = conn.execute("select name from sqlite_master where type='table'").fetchall()
    return {r["name"] for r in rows}


def test_migrate_creates_all_tables(conn):
    assert EXPECTED_TABLES <= _tables(conn)


def test_migrate_is_idempotent(tmp_path: Path):
    c = connect(tmp_path / "t.db")
    v1 = migrate(c)
    v2 = migrate(c)
    assert v1 == v2 >= 1
    assert conn_version(c) == v1


def conn_version(c) -> int:
    return c.execute("select max(version) as v from schema_version").fetchone()["v"]


def test_slots_primary_key_rejects_duplicate_deck_scene(conn):
    conn.execute("insert into tracks (content_hash, path, title) values ('h', '/a.wav', 'A')")
    conn.execute("insert into slots (deck, scene, track_id) values (0, 0, 1)")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("insert into slots (deck, scene, track_id) values (0, 0, 1)")


def test_foreign_keys_enforced(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("insert into slots (deck, scene, track_id) values (0, 0, 999)")


def test_rows_are_dict_like(conn):
    conn.execute("insert into watched_folders (path) values ('/x')")
    row = conn.execute("select path from watched_folders").fetchone()
    assert row["path"] == "/x"


def test_job_state_constrained(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("insert into jobs (kind, state) values ('analyze', 'bogus')")


@pytest.fixture
def connections(tmp_path: Path):
    pool = ThreadConnections(tmp_path / "t.db")
    migrate(pool.get())
    yield pool
    pool.close()


def on_thread(fn):
    """Run `fn` on a new thread that has ended by the time this returns; return its result."""
    out = []
    t = threading.Thread(target=lambda: out.append(fn()))
    t.start()
    t.join()
    return out[0]


def is_open(conn) -> bool:
    try:
        conn.execute("select 1")
    except sqlite3.ProgrammingError:
        return False
    return True


def test_a_thread_keeps_one_connection_and_no_two_threads_share(connections):
    mine = connections.get()
    assert connections.get() is mine
    theirs = on_thread(lambda: (connections.get(), connections.get()))
    assert theirs[0] is theirs[1] and theirs[0] is not mine


def test_rows_written_on_one_thread_are_read_on_another(connections):
    on_thread(lambda: connections.get().execute("insert into watched_folders (path) values ('/x')"))
    assert [r["path"] for r in connections.get().execute("select path from watched_folders")] == ["/x"]


def test_a_finished_threads_connection_is_closed_when_a_new_thread_asks(connections):
    mine = connections.get()
    first = on_thread(connections.get)
    assert is_open(first)  # nothing has asked since that thread ended
    second = on_thread(connections.get)
    assert not is_open(first) and is_open(second) and is_open(mine)


def test_close_closes_every_threads_connection(connections):
    mine = connections.get()
    theirs = on_thread(connections.get)
    connections.close()
    assert not is_open(mine) and not is_open(theirs)
    assert is_open(connections.get())  # a later caller simply gets a fresh one
