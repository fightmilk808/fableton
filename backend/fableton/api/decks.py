"""Loading tracks onto decks."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path, Response
from pydantic import BaseModel, Field

from fableton.api import conflict, ctx_of
from fableton.api.library import get_track
from fableton.backend import BackendUnavailable, DeckLoadError
from fableton.context import Context

router = APIRouter(prefix="/api")
Deck = Path(ge=0, le=7)
Scene = Path(ge=0, le=7)


class LoadBody(BaseModel):
    track_id: int
    phrase_index: int = Field(default=0, ge=0)
    bars: int = Field(default=8, ge=8, le=16)


class PitchBody(BaseModel):
    semitones: int = Field(ge=-12, le=12)
    scene: int = Field(ge=0, le=7)


@router.get("/slots")
def list_slots(ctx: Context = Depends(ctx_of)) -> list[dict]:
    """The grid of the backend that is running: each keeps its own slot table, named by a constant of its class."""
    rows = ctx.conn.execute(
        f"select s.deck, s.scene, s.track_id, s.phrase_index, s.pitch, s.state, t.title, t.camelot from {ctx.backend.slots_table} s join tracks t on t.id = s.track_id order by s.deck, s.scene"
    )
    return [dict(r) for r in rows]


@router.post("/decks/{deck}/scenes/{scene}/load")
def load(body: LoadBody, deck: int = Deck, scene: int = Scene, ctx: Context = Depends(ctx_of)) -> dict:
    get_track(ctx.conn, body.track_id)
    if body.bars not in (8, 16):
        raise HTTPException(422, detail={"reason": "bars must be 8 or 16"})
    try:
        result = ctx.backend.load(deck, scene, body.track_id, body.phrase_index, body.bars)
    except (BackendUnavailable, DeckLoadError) as e:
        raise conflict(str(e)) from e
    ctx.wake_worker()
    ctx.emit({"type": "slots"})
    return result


@router.delete("/decks/{deck}/scenes/{scene}", status_code=204)
def clear(deck: int = Deck, scene: int = Scene, ctx: Context = Depends(ctx_of)) -> Response:
    try:
        ctx.backend.clear(deck, scene)
    except (BackendUnavailable, DeckLoadError) as e:
        raise conflict(str(e)) from e
    ctx.emit({"type": "slots"})
    return Response(status_code=204)


@router.put("/decks/{deck}/pitch")
def pitch(body: PitchBody, deck: int = Deck, ctx: Context = Depends(ctx_of)) -> dict:
    try:
        ctx.backend.set_pitch(deck, body.scene, body.semitones)
    except (BackendUnavailable, DeckLoadError) as e:
        raise conflict(str(e)) from e
    except ValueError as e:
        raise HTTPException(422, detail={"reason": str(e)}) from e
    ctx.emit({"type": "slots"})
    return {"ok": True}
