import json
import shutil

import pytest

from tests.apiharness import Harness
from tests.test_scan import make_wav, rival_scan


@pytest.fixture
def h(tmp_path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def seed(conn, title, camelot=None, bpm=None, hash_=None, path="/x.wav", missing=0):
    cur = conn.execute(
        "insert into tracks (content_hash, path, title, camelot, bpm, analysis_state, missing) values (?,?,?,?,?,?,?)",
        (hash_ or title, path, title, camelot, bpm, "ready" if bpm else "none", missing),
    )
    return int(cur.lastrowid)


def test_tracks_filter_by_camelot_and_query(h):
    seed(h.conn, "Alpha Dog", "8A", 128)
    seed(h.conn, "Beta", "9A", 124)
    seed(h.conn, "Alpha Cat", "3B", 140)
    all_ = h.client.get("/api/tracks").json()
    assert [t["title"] for t in all_] == ["Alpha Cat", "Alpha Dog", "Beta"]
    by_key = h.client.get("/api/tracks?camelot=8A").json()
    assert [t["title"] for t in by_key] == ["Alpha Dog"]
    by_q = h.client.get("/api/tracks?q=alpha").json()
    assert [t["title"] for t in by_q] == ["Alpha Cat", "Alpha Dog"]
    assert h.client.get("/api/tracks?camelot=8A&q=dog").json()[0]["title"] == "Alpha Dog"
    assert h.client.get("/api/tracks?source=link").json() == []


def test_track_detail_and_404(h):
    tid = seed(h.conn, "Alpha", "8A", 128)
    h.conn.execute("update tracks set phrase_s = ? where id = ?", (json.dumps([2.0, 17.0]), tid))
    r = h.client.get(f"/api/tracks/{tid}")
    assert r.status_code == 200 and r.json()["phrase_s"] == [2.0, 17.0] and r.json()["id"] == tid
    assert h.client.get("/api/tracks/999").status_code == 404


def test_analyze_and_separate_enqueue_jobs(h):
    tid = seed(h.conn, "Alpha")
    assert h.client.post(f"/api/tracks/{tid}/analyze").status_code == 202
    assert h.client.post(f"/api/tracks/{tid}/separate").status_code == 202
    kinds = sorted(r["kind"] for r in h.conn.execute("select kind from jobs"))
    assert kinds == ["analyze", "separate"]
    assert h.client.post("/api/tracks/999/analyze").status_code == 404


def test_jobs_list_and_retry(h):
    tid = seed(h.conn, "Alpha")
    jid = h.client.post(f"/api/tracks/{tid}/analyze").json()["job_id"]
    h.conn.execute("update jobs set state = 'failed', error = 'x' where id = ?", (jid,))
    assert h.client.get("/api/jobs").json()[0]["state"] == "failed"
    assert h.client.post(f"/api/jobs/{jid}/retry").status_code == 200
    assert h.client.get("/api/jobs").json()[0]["state"] == "queued"


def test_folders_crud_scans_on_add(h, tmp_path):
    folder = tmp_path / "crate"
    make_wav(folder / "one.wav", title="One")
    r = h.client.post("/api/folders", json={"path": str(folder)})
    assert r.status_code == 201, r.text
    assert h.client.get("/api/folders").json() == [{"id": 1, "path": str(folder)}]
    assert [t["title"] for t in h.client.get("/api/tracks").json()] == ["One"]
    assert h.client.post("/api/folders", json={"path": str(tmp_path / "nope")}).status_code == 404
    assert h.client.delete("/api/folders/1").status_code == 204
    assert h.client.get("/api/folders").json() == []


def test_folder_rescan_survives_the_watcher_adding_the_same_file(h, tmp_path, monkeypatch):
    folder = tmp_path / "crate"
    twin = make_wav(folder / "one.wav")
    shutil.copy(twin, folder / "one again.wav")  # byte-identical: two paths, one content hash
    assert h.client.post("/api/folders", json={"path": str(folder)}).json()["added"] == 1
    make_wav(folder / "two.wav", freq=220)
    rival = rival_scan(monkeypatch, h.conn, folder)
    r = h.client.post("/api/folders", json={"path": str(folder)})
    assert r.status_code == 201, r.text
    assert r.json()["added"] == 0 and len(rival[0]) == 1
    assert len(h.client.get("/api/tracks").json()) == 2


def test_ingest_link_enqueues_download(h):
    r = h.client.post("/api/ingest/link", json={"url": "https://open.spotify.com/track/abc"})
    assert r.status_code == 202
    row = h.conn.execute("select kind, payload from jobs").fetchone()
    assert row["kind"] == "download" and "abc" in row["payload"]
    assert h.client.post("/api/ingest/link", json={"url": "not a url"}).status_code == 422


def test_load_unknown_track_404_and_load_ok(h, tmp_path):
    assert h.client.post("/api/decks/0/scenes/0/load", json={"track_id": 999}).status_code == 404
    from tests.test_decks import wav

    src = wav(tmp_path / "s.wav")
    tid = seed(h.conn, "Song", "8A", 128, path=str(src))
    h.conn.execute("update tracks set duration_s = 240, phrase_s = '[2.0]' where id = ?", (tid,))
    r = h.client.post("/api/decks/0/scenes/0/load", json={"track_id": tid})
    assert r.status_code == 200, r.text
    assert r.json()["pending_stems"] is True
    assert h.client.get("/api/slots").json() == [{"deck": 0, "scene": 0, "track_id": tid, "phrase_index": 0, "pitch": 0, "state": "ok", "title": "Song", "camelot": "8A"}]
    assert h.client.put("/api/decks/0/pitch", json={"semitones": 2, "scene": 0}).status_code == 200
    assert h.client.put("/api/decks/0/pitch", json={"semitones": 20, "scene": 0}).status_code == 422
    assert h.client.delete("/api/decks/0/scenes/0").status_code == 204
    assert h.client.get("/api/slots").json() == []


def test_missing_file_load_is_409_with_filename(h):
    tid = seed(h.conn, "Gone", path="/nope/gone.wav")
    r = h.client.post("/api/decks/0/scenes/0/load", json={"track_id": tid})
    assert r.status_code == 409 and "gone.wav" in r.json()["reason"]


def test_peaks_endpoint_returns_binary_of_expected_length(h, tmp_path):
    import numpy as np

    peaks = tmp_path / "p.bin"
    peaks.write_bytes(np.linspace(0, 1, 2048, dtype=np.float32).tobytes())
    tid = seed(h.conn, "Alpha", "8A", 128)
    h.conn.execute("update tracks set peaks_path = ? where id = ?", (str(peaks), tid))
    r = h.client.get(f"/api/tracks/{tid}/peaks")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/octet-stream")
    assert len(r.content) == 2048 * 4
    tid2 = seed(h.conn, "NoPeaks")
    assert h.client.get(f"/api/tracks/{tid2}/peaks").status_code == 404


def test_matches_exclude_self_and_filter_bpm_after_fold(h):
    me = seed(h.conn, "Me", "8A", 128)
    seed(h.conn, "Same key close bpm", "8A", 130)
    seed(h.conn, "Relative half time", "8B", 64)  # folds to 128
    seed(h.conn, "Neighbour too fast", "9A", 150)
    seed(h.conn, "Wrong key", "3B", 128)
    seed(h.conn, "No analysis", None, None)
    r = h.client.get(f"/api/tracks/{me}/matches")
    assert r.status_code == 200
    titles = [m["title"] for m in r.json()]
    assert titles == ["Same key close bpm", "Relative half time"]
    assert all(m["id"] != me for m in r.json())
    assert r.json()[0]["relation"] == "same" and r.json()[1]["relation"] == "relative"


def test_ingest_search_enqueues_download_by_name(h):
    r = h.client.post("/api/ingest/search", json={"query": "Low Orbit - Glass Harbor"})
    assert r.status_code == 202
    row = h.conn.execute("select kind, payload from jobs").fetchone()
    assert row["kind"] == "download" and "Glass" in row["payload"]
    assert h.client.post("/api/ingest/search", json={"query": "  "}).status_code == 422


def test_html_client_without_token_gets_a_token_page(h):
    h.client.cookies.clear()
    r = h.client.get("/", headers={"Accept": "text/html"})
    assert r.status_code == 401
    assert "text/html" in r.headers["content-type"]
    assert 'name="t"' in r.text


def test_non_ascii_token_is_401_not_500(h):
    h.client.cookies.clear()
    assert h.client.get("/api/health?t=%C3%A9%C3%A9").status_code == 401
