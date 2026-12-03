"""Tracks, folders, jobs and ingest."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

from fableton.api import conflict, ctx_of
from fableton.backend import BackendUnavailable
from fableton.context import Context
from fableton.jobs import enqueue, retry
from fableton.library.ingest import add_live_files
from fableton.library.scan import scan_folder

router = APIRouter(prefix="/api")
_URL = re.compile(r"^(https?://\S+|spotify:\S+)$", re.I)
TRACK_COLUMNS = ("id", "path", "title", "artist", "duration_s", "bpm", "key_name", "camelot", "first_downbeat_s", "phrase_s", "stems_state", "analysis_state", "source", "source_ref", "error", "missing", "updated_at")


def track_json(row: sqlite3.Row) -> dict:
    out = {k: row[k] for k in TRACK_COLUMNS}
    out["phrase_s"] = json.loads(row["phrase_s"]) if row["phrase_s"] else []
    out["missing"] = bool(row["missing"])
    out["has_peaks"] = bool(row["peaks_path"])
    return out


def get_track(conn: sqlite3.Connection, track_id: int) -> sqlite3.Row:
    row = conn.execute("select * from tracks where id = ?", (track_id,)).fetchone()
    if row is None:
        raise HTTPException(404, detail={"reason": f"No track {track_id}"})
    return row


@router.get("/tracks")
def list_tracks(q: str | None = None, source: str | None = None, camelot: str | None = None, ctx: Context = Depends(ctx_of)) -> list[dict]:
    sql = "select * from tracks where 1=1"
    args: list = []
    if q:
        sql += " and (title like ? or artist like ?)"
        args += [f"%{q}%", f"%{q}%"]
    if source:
        sql += " and source = ?"
        args.append(source)
    if camelot:
        sql += " and camelot = ?"
        args.append(camelot.upper())
    sql += " order by title collate nocase"
    return [track_json(r) for r in ctx.conn.execute(sql, args)]


@router.get("/tracks/{track_id}")
def track_detail(track_id: int, ctx: Context = Depends(ctx_of)) -> dict:
    return track_json(get_track(ctx.conn, track_id))


@router.post("/tracks/{track_id}/analyze", status_code=202)
def analyze(track_id: int, ctx: Context = Depends(ctx_of)) -> dict:
    get_track(ctx.conn, track_id)
    jid = enqueue(ctx.conn, "analyze", track_id=track_id)
    ctx.wake_worker()
    return {"job_id": jid}


@router.post("/tracks/{track_id}/separate", status_code=202)
def separate(track_id: int, ctx: Context = Depends(ctx_of)) -> dict:
    get_track(ctx.conn, track_id)
    ctx.conn.execute("update tracks set stems_state = 'queued' where id = ? and stems_state != 'running'", (track_id,))
    jid = enqueue(ctx.conn, "separate", track_id=track_id)
    ctx.wake_worker()
    return {"job_id": jid}


@router.get("/jobs")
def list_jobs(ctx: Context = Depends(ctx_of)) -> list[dict]:
    rows = ctx.conn.execute("select id, kind, track_id, state, progress, error, updated_at from jobs order by id desc limit 200")
    return [dict(r) for r in rows]


@router.post("/jobs/{job_id}/retry")
def retry_job(job_id: int, ctx: Context = Depends(ctx_of)) -> dict:
    retry(ctx.conn, job_id)
    ctx.wake_worker()
    return {"ok": True}


class FolderBody(BaseModel):
    path: str


@router.get("/folders")
def list_folders(ctx: Context = Depends(ctx_of)) -> list[dict]:
    return [dict(r) for r in ctx.conn.execute("select id, path from watched_folders order by id")]


@router.post("/folders", status_code=201)
def add_folder(body: FolderBody, ctx: Context = Depends(ctx_of)) -> dict:
    path = Path(body.path).expanduser()
    if not path.is_dir():
        raise HTTPException(404, detail={"reason": f"No folder at {path}"})
    ctx.conn.execute("insert or ignore into watched_folders (path) values (?)", (str(path),))
    new_ids = scan_folder(ctx.conn, path)
    for tid in new_ids:
        enqueue(ctx.conn, "analyze", track_id=tid)
    ctx.wake_worker()
    if new_ids:
        ctx.emit({"type": "library", "changed": new_ids})
    row = ctx.conn.execute("select id, path from watched_folders where path = ?", (str(path),)).fetchone()
    return {"id": row["id"], "path": row["path"], "added": len(new_ids)}


@router.delete("/folders/{folder_id}", status_code=204)
def remove_folder(folder_id: int, ctx: Context = Depends(ctx_of)) -> Response:
    ctx.conn.execute("delete from watched_folders where id = ?", (folder_id,))
    return Response(status_code=204)


class LinkBody(BaseModel):
    url: str


@router.post("/ingest/link", status_code=202)
def ingest_link(body: LinkBody, ctx: Context = Depends(ctx_of)) -> dict:
    url = body.url.strip()
    if not _URL.match(url):
        raise HTTPException(422, detail={"reason": "Paste a Spotify or YouTube link"})
    jid = enqueue(ctx.conn, "download", payload={"url": url})
    ctx.wake_worker()
    return {"job_id": jid}


@router.post("/ingest/live", status_code=202)
def ingest_live(ctx: Context = Depends(ctx_of)) -> dict:
    try:
        paths = ctx.backend.import_files()
    except BackendUnavailable as e:
        raise conflict(str(e)) from e
    added = add_live_files(ctx.conn, paths)
    for tid in added:
        enqueue(ctx.conn, "analyze", track_id=tid)
    ctx.wake_worker()
    if added:
        ctx.emit({"type": "library", "changed": added})
    return {"found": len(paths), "added": len(added)}


class SearchBody(BaseModel):
    query: str


@router.post("/ingest/search", status_code=202)
def ingest_search(body: SearchBody, ctx: Context = Depends(ctx_of)) -> dict:
    """Download by name through spotdl's search ."""
    query = " ".join(body.query.split())
    if len(query) < 3:
        raise HTTPException(422, detail={"reason": "Type an artist and title"})
    jid = enqueue(ctx.conn, "download", payload={"url": query})
    ctx.wake_worker()
    return {"job_id": jid}


@router.get("/tracks/{track_id}/peaks")
def track_peaks(track_id: int, ctx: Context = Depends(ctx_of)) -> Response:
    row = get_track(ctx.conn, track_id)
    path = Path(row["peaks_path"]) if row["peaks_path"] else None
    if path is None or not path.exists():
        raise HTTPException(404, detail={"reason": "Not analyzed yet"})
    return Response(path.read_bytes(), media_type="application/octet-stream")


BPM_TOLERANCE = 0.06


@router.get("/tracks/{track_id}/matches")
def track_matches(track_id: int, ctx: Context = Depends(ctx_of)) -> list[dict]:
    """Tracks in a compatible key whose folded tempo sits within 6 percent."""
    from fableton.library.camelot import compatible, fold_bpm

    me = get_track(ctx.conn, track_id)
    if not me["camelot"] or not me["bpm"]:
        return []
    keys = compatible(me["camelot"])
    relation = {keys[0]: "same", keys[1]: "down", keys[2]: "up", keys[3]: "relative"}
    target = fold_bpm(float(me["bpm"]))
    out: list[dict] = []
    for row in ctx.conn.execute("select * from tracks where id != ? and camelot in (?, ?, ?, ?) and bpm is not null and missing = 0", (track_id, *keys)):
        bpm = fold_bpm(float(row["bpm"]), target)
        if abs(bpm - target) / target <= BPM_TOLERANCE:
            item = track_json(row)
            item["relation"] = relation[row["camelot"]]
            item["folded_bpm"] = round(bpm, 2)
            out.append(item)
    order = {"same": 0, "relative": 1, "down": 2, "up": 3}
    out.sort(key=lambda m: (order[m["relation"]], abs(m["folded_bpm"] - target)))
    return out
