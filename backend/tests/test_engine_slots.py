"""Each backend keeps its own grid: Live's is the `slots` table and the engine's is `engine_slots`, which began as a copy of Live's.

Nothing here opens a sound card or reaches Ableton Live: the engine runs in this process (`EngineHarness`) and Live is the fake in
`fakelive.py` (`Harness`).
"""

import re
import shutil
import sqlite3
from pathlib import Path

import pytest

import fableton
from fableton import db
from fableton.db import connect, migrate
from fableton.engine.backend import EngineBackend
from fableton.library.deckfiles import pending_slots
from fableton.live.backend import LiveBackend
from tests.apiharness import Harness
from tests.engineharness import EngineHarness
from tests.test_decks import add_track
from tests.test_engine_decks import stand_in, tidy  # noqa: F401 - `tidy` is a fixture

COLUMNS = "deck, scene, track_id, phrase_index, pitch, state, stems_loaded, bars"
# The slot listing's query as it is on `main`, where Live is the only backend.
LISTING = "select s.deck, s.scene, s.track_id, s.phrase_index, s.pitch, s.state, t.title, t.camelot from slots s join tracks t on t.id = s.track_id order by s.deck, s.scene"


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "db.sqlite")
    migrate(c)
    yield c
    c.close()


@pytest.fixture
def before_0005(tmp_path, monkeypatch):
    """Until the function this returns is called, `migrate` knows migrations 0001 to 0004 only: what it makes is a data folder as `main` leaves one."""
    real, old = db.MIGRATIONS_DIR, tmp_path / "migrations-to-0004"
    old.mkdir()
    for file in sorted(real.glob("000[1-4]_*.sql")):
        shutil.copyfile(file, old / file.name)
    assert len(list(old.iterdir())) == 4
    monkeypatch.setattr(db, "MIGRATIONS_DIR", old)
    return lambda: monkeypatch.setattr(db, "MIGRATIONS_DIR", real)


def rows(conn, table: str) -> list[tuple]:
    """Every row of a slot table, whole."""
    return [tuple(row) for row in conn.execute(f"select {COLUMNS} from {table} order by deck, scene")]


def tables(conn) -> set[str]:
    return {row["name"] for row in conn.execute("select name from sqlite_master where type = 'table'")}


def listing(harness) -> list[dict]:
    """What `GET /api/slots` answers: the grid a client is shown."""
    r = harness.client.get("/api/slots")
    assert r.status_code == 200, r.text
    return r.json()


class Statements:
    """A database connection that notes the text of every statement it is given."""

    def __init__(self, conn, said: list[str]):
        self._conn, self._said = conn, said

    def execute(self, sql, *args):
        self._said.append(sql)
        return self._conn.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def statements_of(harness, monkeypatch) -> list[str]:
    """From here on, the text of every statement the app runs on any of its connections."""
    said: list[str] = []
    connections = harness.app.state.ctx.connections
    get = connections.get
    monkeypatch.setattr(connections, "get", lambda: Statements(get(), said))
    return said


# -- the table and its migration -----------------------------------------------


def test_engine_slots_has_the_columns_defaults_keys_and_checks_of_slots(conn):
    def shape(table: str):
        columns = [tuple(row)[1:] for row in conn.execute(f"pragma table_info({table})")]  # name, type, not null, default, place in the primary key
        keys = [(row["table"], row["from"], row["to"], row["on_update"], row["on_delete"]) for row in conn.execute(f"pragma foreign_key_list({table})")]
        return columns, keys

    assert shape("engine_slots") == shape("slots")
    assert shape("engine_slots") == (
        [
            ("deck", "INTEGER", 1, None, 1),
            ("scene", "INTEGER", 1, None, 2),
            ("track_id", "INTEGER", 1, None, 0),
            ("phrase_index", "INTEGER", 1, "0", 0),
            ("pitch", "INTEGER", 1, "0", 0),
            ("state", "TEXT", 1, "'ok'", 0),
            ("stems_loaded", "INTEGER", 1, "4", 0),
            ("bars", "INTEGER", 1, "8", 0),
        ],
        [("tracks", "track_id", "id", "NO ACTION", "CASCADE")],
    )
    conn.execute("insert into tracks (content_hash, path, title) values ('h', '/a.wav', 'A')")
    for table in ("slots", "engine_slots"):
        conn.execute(f"insert into {table} (deck, scene, track_id) values (0, 0, 1)")
        assert rows(conn, table) == [(0, 0, 1, 0, 0, "ok", 4, 8)]  # the defaults
        refused = ("(0, 0, 1, 'ok')", "(8, 0, 1, 'ok')", "(0, 8, 1, 'ok')", "(-1, 0, 1, 'ok')", "(1, -1, 1, 'ok')", "(1, 0, 1, 'bogus')", "(1, 0, 999, 'ok')")
        for values in refused:  # a cell twice, a deck or a scene outside 0 to 7, a state that is neither, a track that is not there
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(f"insert into {table} (deck, scene, track_id, state) values {values}")
    conn.execute("delete from tracks")
    assert rows(conn, "slots") == rows(conn, "engine_slots") == []  # a track that goes takes its slots with it, in both tables


def test_the_migration_copies_the_rows_of_slots_once(tmp_path, before_0005):
    conn = connect(tmp_path / "t.db")
    try:
        assert migrate(conn) == 4 and "engine_slots" not in tables(conn)  # a database as `main` leaves it
        conn.execute("insert into tracks (content_hash, path, title) values ('a', '/a.wav', 'A'), ('b', '/b.wav', 'B')")
        loaded = [(0, 0, 1, 2, -3, "ok", 4, 16), (3, 7, 2, 0, 0, "failed", 0, 8), (7, 1, 1, 5, 12, "ok", 1, 8)]
        conn.executemany(f"insert into slots ({COLUMNS}) values (?, ?, ?, ?, ?, ?, ?, ?)", loaded)
        before_0005()  # the code that has migration 0005 is started on it
        assert migrate(conn) == 5
        assert rows(conn, "engine_slots") == loaded == rows(conn, "slots")  # every row, whole, and Live's own left as they were
        conn.execute("delete from slots where deck = 3")
        conn.execute("insert into slots (deck, scene, track_id) values (5, 5, 2)")
        assert migrate(conn) == 5 and rows(conn, "engine_slots") == loaded  # once: what Live does afterwards stays Live's
    finally:
        conn.close()


def test_a_new_database_starts_with_both_tables_empty(conn):
    assert {"slots", "engine_slots"} <= tables(conn)
    assert rows(conn, "slots") == rows(conn, "engine_slots") == []


# -- who reads and writes which ---------------------------------------------------


def test_each_backend_names_its_own_table_and_no_statement_of_one_names_the_others():
    assert (LiveBackend.slots_table, EngineBackend.slots_table) == ("slots", "engine_slots")
    root = Path(fableton.__file__).parent
    on_lives_table = re.compile(r"\b(?:from|into|update|join)\s+slots\b")
    for file in sorted((root / "engine").rglob("*.py")):
        assert not on_lives_table.search(file.read_text()), f"engine/{file.name} has a statement on Live's `slots`"
    for file in sorted((root / "live").rglob("*.py")):
        assert "engine_slots" not in file.read_text(), f"live/{file.name} mentions the engine's `engine_slots`"


def test_pending_slots_reads_lives_table_unless_it_is_given_another(conn):
    conn.execute("insert into tracks (content_hash, path, title) values ('a', '/a.wav', 'A')")
    conn.execute("insert into slots (deck, scene, track_id, stems_loaded) values (0, 0, 1, 1)")
    conn.execute("insert into engine_slots (deck, scene, track_id, phrase_index, bars, pitch, stems_loaded) values (4, 2, 1, 3, 16, -2, 1)")
    assert [tuple(row) for row in pending_slots(conn, 1)] == [(0, 0, 0, 8, 0)]  # Live's call, as it always was
    assert [tuple(row) for row in pending_slots(conn, 1, "engine_slots")] == [(4, 2, 3, 16, -2)]


def test_the_listing_is_read_from_the_running_backends_table(tmp_path, monkeypatch):
    live = Harness(tmp_path / "live")
    try:
        said = statements_of(live, monkeypatch)
        assert listing(live) == [] and said == [LISTING]  # on Live the query is, to the letter, the one it always was
    finally:
        live.close()
    engine = EngineHarness(tmp_path / "engine")
    try:
        said = statements_of(engine, monkeypatch)
        assert listing(engine) == [] and LISTING.replace("from slots s", "from engine_slots s") in said and LISTING not in said
    finally:
        engine.close()


def test_one_data_folder_keeps_a_grid_for_each_backend(tmp_path, before_0005, monkeypatch):
    live = Harness(tmp_path)  # the data folder as `main` has it: Live's grid, and no table for an engine yet
    try:
        a, b, c = (add_track(live.conn, tmp_path, title=name.upper(), hash_=name) for name in "abc")
        for deck, track_id in ((0, a), (1, b)):
            assert live.client.post(f"/api/decks/{deck}/scenes/0/load", json={"track_id": track_id}).status_code == 200
        assert live.client.put("/api/decks/1/pitch", json={"semitones": 2, "scene": 0}).status_code == 200
        lives = listing(live)
        assert [(row["deck"], row["scene"], row["track_id"], row["pitch"], row["state"]) for row in lives] == [(0, 0, a, 0, "ok"), (1, 0, b, 2, "ok")]
        was = rows(live.conn, "slots")
        assert "engine_slots" not in tables(live.conn)
    finally:
        live.close()

    before_0005()  # the app is updated and started on the engine: migration 0005 runs
    stand_in(monkeypatch)
    engine = EngineHarness(tmp_path)
    try:
        assert listing(engine) == lives  # the engine's grid starts as a copy of Live's,
        assert sorted(engine.engine.registered) == [(0, 0), (1, 0)]  # and the engine has made loops of its own for those decks
        assert engine.client.post("/api/decks/2/scenes/0/load", json={"track_id": c}).status_code == 200  # a cell Live was never given
        assert engine.client.delete("/api/decks/1/scenes/0").status_code == 204  # and one of Live's, cleared
        assert [(row["deck"], row["track_id"], row["state"]) for row in listing(engine)] == [(0, a, "ok"), (2, c, "ok")]  # the copied row and its own
        shutil.rmtree(tmp_path / "stems" / "a")  # that track's stems go, and the loops cut from them
        assert engine.client.post("/api/cells/0/0/fire").status_code == 409  # so the engine cannot launch its slot, and marks it failed
        assert [(row["deck"], row["state"]) for row in listing(engine)] == [(0, "failed"), (2, "ok")]
        assert rows(engine.conn, "slots") == was  # none of it reached Live's table
    finally:
        engine.close()

    live = Harness(tmp_path)  # back on Live
    try:
        assert listing(live) == lives and rows(live.conn, "slots") == was  # exactly what Live loaded: nothing the engine loaded, cleared or failed
        assert live.client.post("/api/cells/1/0/fire").json() == {"ok": True, "clips": 4}  # the deck the engine cleared: Live still holds its clips
        assert [(p["track_index"], p["clip_index"]) for p in live.params("fire_clip")] == [(4, 0), (5, 0), (6, 0), (7, 0)]
        live.fake.calls.clear()
        assert live.client.post("/api/cells/2/0/fire").json() == {"ok": True, "clips": 0}  # the cell only the engine loaded is an empty slot for Live
        assert live.client.post("/api/cells/2/0/stop").json() == {"ok": True, "clips": 0}
        assert live.fake.calls == []  # no command is sent to Live for it
    finally:
        live.close()
