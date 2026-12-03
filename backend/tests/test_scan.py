import shutil
import subprocess
from pathlib import Path

import pytest

from fableton.db import ThreadConnections, connect, migrate
from fableton.library.scan import AUDIO_EXTS, content_hash, probe, scan_folder


def make_wav(path: Path, seconds: float = 1.0, freq: int = 440, title: str | None = None, artist: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}", "-ar", "44100"]
    if title:
        cmd += ["-metadata", f"title={title}"]
    if artist:
        cmd += ["-metadata", f"artist={artist}"]
    subprocess.run(cmd + [str(path)], check=True)
    return path


@pytest.fixture
def conn(tmp_path: Path):
    c = connect(tmp_path / "db.sqlite")
    migrate(c)
    yield c
    c.close()


def rows(conn):
    return conn.execute("select * from tracks order by id").fetchall()


def rival_scan(monkeypatch, conn, folder: Path) -> list[list[int]]:
    """Run a second scan of `folder` between the next scan's lookup and its insert.

    That is where the folder watcher's scan lands when a rescan is asked for just after
    files are copied in. Returns the list the rival's new ids are appended to.
    """
    from fableton.library import scan

    real = scan.probe
    added: list[list[int]] = []

    def probe(path: Path) -> dict:
        monkeypatch.setattr(scan, "probe", real)
        added.append(scan.scan_folder(conn, folder))
        return real(path)

    monkeypatch.setattr(scan, "probe", probe)
    return added


def test_scan_adds_tracks_with_tags(conn, tmp_path):
    folder = tmp_path / "music"
    make_wav(folder / "a.flac", title="Alpha", artist="Someone")
    make_wav(folder / "b.wav", freq=220)
    ids = scan_folder(conn, folder)
    assert len(ids) == 2
    r = {row["path"]: row for row in rows(conn)}
    a = r[str(folder / "a.flac")]
    assert a["title"] == "Alpha" and a["artist"] == "Someone"
    assert 0.9 < a["duration_s"] < 1.1
    assert r[str(folder / "b.wav")]["title"] == "b"


def test_rescan_does_not_duplicate(conn, tmp_path):
    folder = tmp_path / "music"
    make_wav(folder / "a.wav")
    scan_folder(conn, folder)
    assert scan_folder(conn, folder) == []
    assert len(rows(conn)) == 1


def test_moved_file_updates_path_not_row_count(conn, tmp_path):
    folder = tmp_path / "music"
    src = make_wav(folder / "a.wav")
    (tid,) = scan_folder(conn, folder)
    dst = folder / "sub" / "renamed.wav"
    dst.parent.mkdir()
    shutil.move(src, dst)
    scan_folder(conn, folder)
    all_rows = rows(conn)
    assert len(all_rows) == 1
    assert all_rows[0]["id"] == tid
    assert all_rows[0]["path"] == str(dst)
    assert all_rows[0]["missing"] == 0


def test_scan_survives_a_rival_scan_adding_the_same_file(conn, tmp_path, monkeypatch):
    folder = tmp_path / "music"
    twin = make_wav(folder / "a.wav")
    shutil.copy(twin, folder / "a copy.wav")  # byte-identical: two paths, one content hash
    scan_folder(conn, folder)
    make_wav(folder / "new.wav", freq=220)
    rival = rival_scan(monkeypatch, conn, folder)
    assert scan_folder(conn, folder) == []
    (new_id,) = rival[0]
    assert [r["id"] for r in rows(conn) if r["path"] == str(folder / "new.wav")] == [new_id]
    assert len(rows(conn)) == 2


def test_deleted_file_marked_missing_then_restored(conn, tmp_path):
    folder = tmp_path / "music"
    src = make_wav(folder / "a.wav")
    scan_folder(conn, folder)
    data = src.read_bytes()
    src.unlink()
    scan_folder(conn, folder)
    assert rows(conn)[0]["missing"] == 1
    src.write_bytes(data)
    scan_folder(conn, folder)
    assert rows(conn)[0]["missing"] == 0


def test_unicode_quotes_newline_in_filename_roundtrips(conn, tmp_path):
    folder = tmp_path / "music"
    name = 'Darth "Vader" — ¿qué?\nline2 🎛.wav'
    make_wav(folder / name)
    scan_folder(conn, folder)
    row = rows(conn)[0]
    assert row["path"] == str(folder / name)
    assert row["title"] == name[:-4]
    assert Path(row["path"]).exists()


def test_ignores_non_audio(conn, tmp_path):
    folder = tmp_path / "music"
    folder.mkdir()
    (folder / "notes.txt").write_text("x")
    (folder / "cover.jpg").write_bytes(b"\xff\xd8")
    (folder / ".DS_Store").write_bytes(b"\x00")
    assert scan_folder(conn, folder) == []
    assert ".mp3" in AUDIO_EXTS and ".m4a" in AUDIO_EXTS


def test_content_hash_stable_and_distinct(tmp_path):
    a = make_wav(tmp_path / "a.wav")
    b = make_wav(tmp_path / "b.wav", freq=220)
    assert content_hash(a) == content_hash(a)
    assert content_hash(a) != content_hash(b)


def test_probe_falls_back_to_filename(tmp_path):
    p = make_wav(tmp_path / "My Track.wav")
    info = probe(p)
    assert info["title"] == "My Track"
    assert info["artist"] is None


def test_add_file_inserts_one_track_without_scanning_siblings(conn, tmp_path):
    from fableton.library.scan import add_file

    folder = tmp_path / "samples"
    a = make_wav(folder / "a.wav", title="A")
    make_wav(folder / "b.wav", title="B")
    tid = add_file(conn, a, source="live")
    assert tid is not None
    assert [r["title"] for r in rows(conn)] == ["A"]
    assert rows(conn)[0]["source"] == "live"
    assert add_file(conn, a) is None  # already known
    assert add_file(conn, folder / "nope.wav") is None


def test_add_file_survives_a_rival_scan_adding_the_same_file(conn, tmp_path, monkeypatch):
    from fableton.library.scan import add_file

    folder = tmp_path / "samples"
    a = make_wav(folder / "a.wav")
    rival = rival_scan(monkeypatch, conn, folder)
    assert add_file(conn, a, source="live") is None
    assert len(rival[0]) == 1 and len(rows(conn)) == 1


def test_rescan_watched_folders_adds_new_files_and_marks_missing(conn, tmp_path):
    from fableton.library.scan import rescan_watched

    folder = tmp_path / "crate"
    make_wav(folder / "one.wav")
    conn.execute("insert into watched_folders (path) values (?)", (str(folder),))
    assert len(rescan_watched(conn)) == 1
    make_wav(folder / "two.wav", freq=220)
    (folder / "one.wav").unlink()
    assert len(rescan_watched(conn)) == 1
    by_title = {r["title"]: r["missing"] for r in rows(conn)}
    assert by_title == {"one": 1, "two": 0}


def test_watch_picks_up_a_new_file(conn, tmp_path):
    import time

    from fableton.library.scan import watch

    folder = tmp_path / "live"
    folder.mkdir()
    seen: list[list[int]] = []
    connections = ThreadConnections(tmp_path / "db.sqlite")  # the watcher scans on its own thread
    observer = watch(connections.get, [folder], seen.append)
    try:
        make_wav(folder / "late.wav")
        deadline = time.time() + 5
        while time.time() < deadline and not any(seen):
            time.sleep(0.1)
    finally:
        observer.stop()
        observer.join(timeout=2)
        connections.close()
    assert any(ids for ids in seen)
    assert rows(conn)[0]["title"] == "late"
