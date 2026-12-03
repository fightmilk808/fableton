"""The engine's mix settings, kept in the database from one run to the next: one row of JSON in `mixer_state`."""

from __future__ import annotations

import json
import sqlite3


def save_mixer_state(conn: sqlite3.Connection, settings: dict) -> None:
    """Store the mix, in place of the one stored before.

    Args:
        settings: What `Engine.settings` returns.
    """
    conn.execute("insert into mixer_state (id, state) values (1, ?) on conflict(id) do update set state = excluded.state", (json.dumps(settings),))


def load_mixer_state(conn: sqlite3.Connection) -> dict | None:
    """The mix that was stored last, for `Engine.apply_settings`; None if there is none, or if what is stored cannot be read as one."""
    row = conn.execute("select state from mixer_state where id = 1").fetchone()
    if row is None:
        return None
    try:
        state = json.loads(row["state"])
    except ValueError:
        return None
    return state if isinstance(state, dict) else None
