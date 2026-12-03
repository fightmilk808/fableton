"""Requests run on a pool of threads: each must get its own rows, whatever the others are doing."""

import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from fableton.api.library import get_track
from tests.apiharness import Harness
from tests.test_api_library import seed
from tests.test_scan import make_wav

THREADS = 8


@pytest.fixture
def h(tmp_path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


@pytest.fixture
def eager_switching():
    """Switch threads as often as the interpreter allows, so a race shows inside a short test."""
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(before)


def in_threads(work, n: int = THREADS) -> list[BaseException]:
    """Run `work(i)` on `n` threads released together; return whatever they raised."""
    errors: list[BaseException] = []
    start = threading.Barrier(n)

    def run(i: int) -> None:
        try:
            start.wait()
            work(i)
        except BaseException as e:  # noqa: BLE001 - the test reports every failure, of any kind
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def test_get_track_on_many_threads_returns_the_track_asked_for(h, eager_switching):
    titles = {seed(h.conn, f"Track {i}"): f"Track {i}" for i in range(40)}
    ids = list(titles)
    ctx = h.app.state.ctx

    def work(n: int) -> None:
        for i in range(400):
            want = ids[(n * 7 + i) % len(ids)]
            row = get_track(ctx.conn, want)
            assert (row["id"], row["title"]) == (want, titles[want])

    assert in_threads(work) == []


def test_a_burst_of_peaks_and_matches_requests_each_get_their_own_track(h, tmp_path, eager_switching):
    """The library page asks for every row's waveform at once, and for matches as rows are opened."""
    peaks: dict[int, bytes] = {}
    for i in range(12):
        tid = seed(h.conn, f"Track {i}", "8A", 126 + i % 4)
        peaks[tid] = bytes([i]) * 64
        file = tmp_path / f"{i}.peaks"
        file.write_bytes(peaks[tid])
        h.conn.execute("update tracks set peaks_path = ? where id = ?", (str(file), tid))
    ids = list(peaks)
    token = h.client.cookies["fb_token"]

    def work(n: int) -> None:
        client = TestClient(h.app)
        client.cookies.set("fb_token", token)
        try:
            for i in range(20):
                tid = ids[(n + i) % len(ids)]
                r = client.get(f"/api/tracks/{tid}/peaks")
                assert (r.status_code, r.content) == (200, peaks[tid])
                r = client.get(f"/api/tracks/{tid}/matches")
                assert r.status_code == 200
                assert sorted(m["id"] for m in r.json()) == [other for other in ids if other != tid]
        finally:
            client.close()

    assert in_threads(work) == []


def test_the_folder_watcher_adds_a_file_and_queues_its_analysis(h, tmp_path):
    """The watcher scans and queues on its own thread; the request threads then see both."""
    folder = tmp_path / "crate"
    folder.mkdir()
    h.conn.execute("insert into watched_folders (path) values (?)", (str(folder),))
    ctx = h.app.state.ctx
    changed: list[int] = []
    ctx.subscribe(lambda event: changed.extend(event["changed"]) if event["type"] == "library" else None)
    observer = ctx.start_library_watch()
    try:
        make_wav(tmp_path / "late.wav", title="Late").rename(folder / "late.wav")  # arrives whole, as a finished download does
        deadline = time.time() + 10
        while time.time() < deadline and not changed:
            time.sleep(0.05)
    finally:
        observer.stop()
        observer.join(timeout=2)
    tracks = h.client.get("/api/tracks").json()
    assert [t["title"] for t in tracks] == ["Late"] and changed == [tracks[0]["id"]]
    assert [(j["kind"], j["track_id"], j["state"]) for j in h.client.get("/api/jobs").json()] == [("analyze", tracks[0]["id"], "queued")]
