"""The mix settings kept in the database between runs."""

import sqlite3

import pytest

from fableton.db import connect, migrate
from fableton.engine.client import Engine
from fableton.engine.persist import load_mixer_state, save_mixer_state


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "db.sqlite")
    migrate(c)
    yield c
    c.close()


def test_save_then_load_round_trips(conn):
    engine = Engine(inprocess=True)
    try:
        engine.send("crossfader", value=0.2)
        engine.send("deck_volume", deck=2, value=0.5)
        engine.send("stem_mute", deck=5, stem=1, on=True)
        settings = engine.settings()  # what the backend stores
    finally:
        engine.close()
    save_mixer_state(conn, settings)
    assert load_mixer_state(conn) == settings
    save_mixer_state(conn, {**settings, "crossfader": 0.9})  # a later save replaces it
    assert load_mixer_state(conn) == {**settings, "crossfader": 0.9}
    assert conn.execute("select count(*) from mixer_state").fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("insert into mixer_state (id, state) values (2, '{}')")  # there is one mix


def test_load_is_none_on_a_fresh_db(conn):
    assert load_mixer_state(conn) is None


@pytest.mark.parametrize("stored", ["not json", "[1, 2]", '"a string"', "null"])
def test_a_stored_state_that_is_not_a_mix_counts_as_none(conn, stored):
    conn.execute("insert into mixer_state (id, state) values (1, ?)", (stored,))
    assert load_mixer_state(conn) is None
