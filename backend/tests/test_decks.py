from pathlib import Path

import pytest

from fableton.db import connect, migrate
from fableton.live.client import LiveClient
from fableton.live.decks import DeckLoadError, camelot_color, clear_slot, clip_name, fire_targets, load_deck, phrase_to_clip_beats, set_pitch
from fableton.live.layout import RESAMPLE_NAME, resolve_layout, track_name
from tests.fakelive import FakeLive


def template_snapshot() -> dict:
    names = [track_name(d, s) for d in range(8) for s in range(4)] + [RESAMPLE_NAME]
    return {"status": "success", "result": {"track_count": len(names), "scene_count": 8, "return_tracks": [], "tracks": [{"index": i, "name": n, "type": "audio", "clips": 0} for i, n in enumerate(names)]}}


class Live:
    """Fake Live with a clip table so create/delete behave like the real thing."""

    def __init__(self):
        self.fake = FakeLive()
        self.clips: dict[tuple[int, int], dict] = {}
        self.fail_create_at: tuple[int, int] | None = None
        self.calls = self.fake.calls
        f = self.fake
        f.responses["get_session_snapshot"] = template_snapshot()
        f.responses["create_audio_clip"] = self._create
        f.responses["delete_clip"] = self._delete
        for t in ("set_clip_audio", "set_clip_loop", "set_clip_name", "set_clip_color"):
            f.responses[t] = self._ok
        self.client = LiveClient("127.0.0.1", f.port)
        self.layout = resolve_layout(template_snapshot()["result"])

    def _create(self, p):
        key = (p["track_index"], p["clip_index"])
        if self.fail_create_at == key:
            return {"status": "error", "message": "Simulated import failure"}
        if key in self.clips:
            return {"status": "error", "message": "Clip slot already has a clip"}
        self.clips[key] = {"path": p["path"]}
        return {"status": "success", "result": {"name": Path(p["path"]).stem, "length": 128.0, "is_audio_clip": True}}

    def _delete(self, p):
        key = (p["track_index"], p["clip_index"])
        if key not in self.clips:
            return {"status": "error", "message": "No clip in slot"}
        del self.clips[key]
        return {"status": "success", "result": {}}

    def _ok(self, p):
        key = (p["track_index"], p["clip_index"])
        if key not in self.clips:
            return {"status": "error", "message": "No clip in slot"}
        self.clips[key].update({k: v for k, v in p.items() if k not in ("track_index", "clip_index")})
        return {"status": "success", "result": {}}

    def close(self):
        self.client.close()
        self.fake.close()

    def params(self, type_: str) -> list[dict]:
        out = []
        for c in self.calls:
            if c["type"] == type_:
                out.append(c["params"])
            elif c["type"] == "batch":
                out += [s["params"] for s in c["params"]["commands"] if s["type"] == type_]
        return out


@pytest.fixture
def live():
    lv = Live()
    yield lv
    lv.close()


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "db.sqlite")
    migrate(c)
    yield c
    c.close()


def wav(path: Path, seconds: float = 20.0) -> Path:
    import numpy as np
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros((int(44100 * seconds), 2), dtype=np.float32), 44100, subtype="PCM_16")
    return path


def add_track(conn, tmp_path, title="Song", stems=True, hash_="h1", duration=240.0, bpm=128.0, first_db=2.0) -> int:
    src = wav(tmp_path / f"{hash_}.wav")
    stems_dir = tmp_path / "stems" / hash_
    stems_dir.mkdir(parents=True, exist_ok=True)
    if stems:
        for n in ("vocals", "drums", "bass", "other"):
            wav(stems_dir / f"{n}.wav")
    bar = 60 / bpm * 4
    phrases = [first_db + i * 8 * bar for i in range(6)]
    cur = conn.execute(
        "insert into tracks (content_hash, path, title, duration_s, bpm, camelot, first_downbeat_s, phrase_s, stems_dir, stems_state, analysis_state) values (?,?,?,?,?,?,?,?,?,?,?)",
        (hash_, str(src), title, duration, bpm, "8A", first_db, __import__("json").dumps(phrases), str(stems_dir) if stems else None, "ready" if stems else "none", "ready"),
    )
    return int(cur.lastrowid)


def test_phrase_to_clip_beats_linear():
    assert phrase_to_clip_beats(0.0, 15.0, clip_length_beats=128.0, file_duration_s=240.0) == (0.0, 8.0)
    assert phrase_to_clip_beats(30.0, 45.0, 128.0, 240.0) == (16.0, 24.0)
    assert phrase_to_clip_beats(230.0, 260.0, 128.0, 240.0) == (pytest.approx(122.6667), 128.0)


def test_clip_name_strips_newlines_and_caps_length():
    assert clip_name("Darth\nVader\t\"X\"", "Vocals") == 'Darth Vader "X" · Vocals'
    long = "A" * 100
    assert len(clip_name(long, "Other")) <= 60
    assert clip_name(long, "Other").endswith("· Other")


def test_camelot_color_distinct_per_number():
    assert len({camelot_color(f"{n}A") for n in range(1, 13)}) == 12
    assert camelot_color(None) == camelot_color("junk")


def test_load_places_four_exact_phrase_slices_in_three_trips(live, conn, tmp_path):
    import soundfile as sf

    tid = add_track(conn, tmp_path)
    out = load_deck(conn, live.client, live.layout, deck=2, scene=1, track_id=tid)
    creates = live.params("create_audio_clip")
    assert [c["track_index"] for c in creates] == [8, 9, 10, 11]
    assert all(c["clip_index"] == 1 for c in creates)
    assert [Path(c["path"]).name for c in creates] == ["phrase-0-vocals.wav", "phrase-0-drums.wav", "phrase-0-bass.wav", "phrase-0-other.wav"]
    data, sr = sf.read(creates[0]["path"], always_2d=True)
    assert len(data) == round(8 * 4 * 60 / 128 * 44100)  # exactly 8 bars at the track's tempo
    audio = live.params("set_clip_audio")
    assert len(audio) == 4 and all(a["warping"] is True and a["warp_mode"] == 6 for a in audio)
    assert live.params("set_clip_loop") == []  # the slice is the loop
    names = [n["name"] for n in live.params("set_clip_name")]
    assert names == ["Song · Vocals", "Song · Drums", "Song · Bass", "Song · Other"]
    assert len(live.params("set_clip_color")) == 4
    trips = [c["type"] for c in live.calls if c["type"] != "get_session_snapshot"]
    assert trips == ["batch", "batch"]  # creates in one trip, setters in one trip; nothing to delete
    row = conn.execute("select * from slots where deck = 2 and scene = 1").fetchone()
    assert row["track_id"] == tid and row["state"] == "ok" and row["phrase_index"] == 0 and row["stems_loaded"] == 4
    assert out["stems_loaded"] == 4 and out["pending_stems"] is False


def test_load_with_phrase_index_cuts_that_phrase(live, conn, tmp_path):
    tid = add_track(conn, tmp_path)
    load_deck(conn, live.client, live.layout, deck=0, scene=0, track_id=tid, phrase_index=2)
    assert Path(live.params("create_audio_clip")[0]["path"]).name == "phrase-2-vocals.wav"
    assert conn.execute("select phrase_index from slots").fetchone()["phrase_index"] == 2


def test_no_grid_track_imports_whole_file(live, conn, tmp_path):
    tid = add_track(conn, tmp_path, stems=False)
    conn.execute("update tracks set bpm = null, phrase_s = '[0.0]' where id = ?", (tid,))
    load_deck(conn, live.client, live.layout, 0, 0, tid)
    assert Path(live.params("create_audio_clip")[0]["path"]).name == "h1.wav"


def test_occupied_slot_cleared_first(live, conn, tmp_path):
    a = add_track(conn, tmp_path, title="A", hash_="ha")
    b = add_track(conn, tmp_path, title="B", hash_="hb")
    load_deck(conn, live.client, live.layout, 0, 0, a)
    load_deck(conn, live.client, live.layout, 0, 0, b)
    assert [d["track_index"] for d in live.params("delete_clip")] == [0, 1, 2, 3]
    deletes = [c for c in live.calls if c["type"] == "batch" and c["params"]["commands"][0]["type"] == "delete_clip"]
    assert len(deletes) == 1  # the four deletes travel in one trip
    assert conn.execute("select track_id from slots where deck = 0 and scene = 0").fetchone()["track_id"] == b
    assert sorted(live.clips) == [(0, 0), (1, 0), (2, 0), (3, 0)]
    assert Path(live.clips[(0, 0)]["path"]).parent.name == "hb"


def test_missing_file_raises_with_filename_and_writes_nothing(live, conn, tmp_path):
    tid = add_track(conn, tmp_path, hash_="gone")
    Path(conn.execute("select stems_dir from tracks where id = ?", (tid,)).fetchone()["stems_dir"], "drums.wav").unlink()
    with pytest.raises(DeckLoadError, match="drums.wav"):
        load_deck(conn, live.client, live.layout, 0, 0, tid)
    assert live.params("create_audio_clip") == []
    assert conn.execute("select count(*) from slots").fetchone()[0] == 0


def test_failure_on_third_stem_rolls_back_all_and_marks_slot_failed(live, conn, tmp_path):
    tid = add_track(conn, tmp_path)
    live.fail_create_at = (2, 0)
    with pytest.raises(DeckLoadError, match="Simulated import failure"):
        load_deck(conn, live.client, live.layout, 0, 0, tid)
    assert live.clips == {}
    row = conn.execute("select state from slots where deck = 0 and scene = 0").fetchone()
    assert row["state"] == "failed"


def test_same_track_on_two_decks_keeps_slots_consistent(live, conn, tmp_path):
    tid = add_track(conn, tmp_path)
    load_deck(conn, live.client, live.layout, 0, 0, tid)
    load_deck(conn, live.client, live.layout, 5, 3, tid)
    rows = conn.execute("select deck, scene, track_id from slots order by deck").fetchall()
    assert [(r["deck"], r["scene"], r["track_id"]) for r in rows] == [(0, 0, tid), (5, 3, tid)]
    assert len(live.clips) == 8


def test_unready_stems_loads_full_mix_in_vocals_and_enqueues_separate(live, conn, tmp_path):
    tid = add_track(conn, tmp_path, stems=False)
    out = load_deck(conn, live.client, live.layout, 1, 0, tid)
    creates = live.params("create_audio_clip")
    assert len(creates) == 1 and creates[0]["track_index"] == 4 and Path(creates[0]["path"]).name == "phrase-0-mix.wav"
    assert out["pending_stems"] is True and out["stems_loaded"] == 1
    assert conn.execute("select count(*) from jobs where kind = 'separate' and track_id = ?", (tid,)).fetchone()[0] == 1
    assert conn.execute("select stems_state from tracks where id = ?", (tid,)).fetchone()["stems_state"] == "queued"
    assert conn.execute("select stems_loaded from slots").fetchone()["stems_loaded"] == 1


def test_set_pitch_applies_to_all_four_and_rejects_out_of_range(live, conn, tmp_path):
    tid = add_track(conn, tmp_path)
    load_deck(conn, live.client, live.layout, 0, 0, tid)
    set_pitch(conn, live.client, live.layout, 0, 0, 3)
    pitched = [a for a in live.params("set_clip_audio") if a.get("pitch_coarse") == 3]
    assert [a["track_index"] for a in pitched] == [0, 1, 2, 3]
    assert conn.execute("select pitch from slots where deck = 0 and scene = 0").fetchone()["pitch"] == 3
    with pytest.raises(ValueError):
        set_pitch(conn, live.client, live.layout, 0, 0, 13)


def test_clear_slot_deletes_clips_and_row(live, conn, tmp_path):
    tid = add_track(conn, tmp_path)
    load_deck(conn, live.client, live.layout, 0, 0, tid)
    clear_slot(conn, live.client, live.layout, 0, 0)
    assert live.clips == {}
    assert conn.execute("select count(*) from slots").fetchone()[0] == 0


def test_fire_targets_follow_loaded_stems_and_refuse_failed(live, conn, tmp_path):
    full = add_track(conn, tmp_path, hash_="full")
    pending = add_track(conn, tmp_path, hash_="pend", stems=False)
    load_deck(conn, live.client, live.layout, 0, 0, full)
    load_deck(conn, live.client, live.layout, 1, 0, pending)
    assert fire_targets(conn, live.layout, 0, 0) == [0, 1, 2, 3]
    assert fire_targets(conn, live.layout, 1, 0) == [4]
    assert fire_targets(conn, live.layout, 2, 0) == []  # empty slot: nothing to fire
    conn.execute("update slots set state = 'failed' where deck = 0")
    with pytest.raises(DeckLoadError, match="Reload"):
        fire_targets(conn, live.layout, 0, 0)


def test_concurrent_loads_to_one_slot_are_serialized(live, conn, tmp_path):
    import threading

    a = add_track(conn, tmp_path, hash_="ha")
    b = add_track(conn, tmp_path, hash_="hb")
    errors: list[Exception] = []

    def go(tid):
        try:
            mine = connect(tmp_path / "db.sqlite")  # each request thread has its own connection
            load_deck(mine, live.client, live.layout, 0, 0, tid)
            mine.close()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    t1, t2 = threading.Thread(target=go, args=(a,)), threading.Thread(target=go, args=(b,))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert errors == []
    row = conn.execute("select track_id, state, stems_loaded from slots where deck = 0 and scene = 0").fetchone()
    assert row["state"] == "ok" and row["stems_loaded"] == 4 and row["track_id"] in (a, b)
    assert sorted(live.clips) == [(0, 0), (1, 0), (2, 0), (3, 0)]


def test_write_refused_when_layout_unresolved(live, conn, tmp_path):
    tid = add_track(conn, tmp_path)
    with pytest.raises(DeckLoadError, match="template"):
        load_deck(conn, live.client, None, 0, 0, tid)
    assert live.params("create_audio_clip") == []
