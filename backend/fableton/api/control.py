"""Transport, mixing and launching."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path
from pydantic import BaseModel, Field

from fableton.api import conflict, ctx_of
from fableton.backend import BackendUnavailable, DeckLoadError
from fableton.context import Context

router = APIRouter(prefix="/api")

Deck = Path(ge=0, le=7)
Scene = Path(ge=0, le=7)
Stem = Path(ge=0, le=3)


class OnBody(BaseModel):
    on: bool


class ValueBody(BaseModel):
    value: float = Field(ge=0.0, le=1.0)


class TempoBody(BaseModel):
    bpm: float = Field(ge=20.0, le=999.0)


class QuantizeBody(BaseModel):
    value: int = Field(ge=0, le=13)


def _call(fn, *args):
    """Run a backend method; a refusal becomes a 409 carrying the backend's reason."""
    try:
        return fn(*args)
    except (BackendUnavailable, DeckLoadError) as e:
        raise conflict(str(e)) from e


@router.post("/cells/{deck}/{scene}/fire")
def fire_cell(deck: int = Deck, scene: int = Scene, ctx: Context = Depends(ctx_of)) -> dict:
    return {"ok": True, "clips": _call(ctx.backend.fire, deck, scene)}


@router.post("/cells/{deck}/{scene}/stop")
def stop_cell(deck: int = Deck, scene: int = Scene, ctx: Context = Depends(ctx_of)) -> dict:
    return {"ok": True, "clips": _call(ctx.backend.stop, deck, scene)}


@router.post("/scenes/{scene}/fire")
def fire_scene(scene: int = Scene, ctx: Context = Depends(ctx_of)) -> dict:
    _call(ctx.backend.fire_scene, scene)
    return {"ok": True}


@router.put("/decks/{deck}/stems/{stem}/mute")
def stem_mute(body: OnBody, deck: int = Deck, stem: int = Stem, ctx: Context = Depends(ctx_of)) -> dict:
    _call(ctx.backend.stem_mute, deck, stem, body.on)
    return {"ok": True}


@router.put("/decks/{deck}/volume")
def deck_volume(body: ValueBody, deck: int = Deck, ctx: Context = Depends(ctx_of)) -> dict:
    _call(ctx.backend.deck_volume, deck, body.value)
    return {"ok": True}


@router.put("/decks/{deck}/mute")
def deck_mute(body: OnBody, deck: int = Deck, ctx: Context = Depends(ctx_of)) -> dict:
    _call(ctx.backend.deck_mute, deck, body.on)
    return {"ok": True}


@router.put("/decks/{deck}/solo")
def deck_solo(body: OnBody, deck: int = Deck, ctx: Context = Depends(ctx_of)) -> dict:
    _call(ctx.backend.deck_solo, deck, body.on)
    return {"ok": True}


@router.put("/crossfader")
def crossfader(body: ValueBody, ctx: Context = Depends(ctx_of)) -> dict:
    _call(ctx.backend.crossfader, body.value)
    return {"ok": True}


@router.put("/tempo")
def tempo(body: TempoBody, ctx: Context = Depends(ctx_of)) -> dict:
    _call(ctx.backend.tempo, body.bpm)
    return {"ok": True}


@router.put("/quantize")
def quantize(body: QuantizeBody, ctx: Context = Depends(ctx_of)) -> dict:
    try:
        _call(ctx.backend.quantize, body.value)
    except ValueError as e:  # a grid this backend does not have
        raise HTTPException(422, detail={"reason": str(e)}) from e
    return {"ok": True}


_TRANSPORT = ("start", "stop", "stop_all")
_RECORD = ("start", "stop")


@router.post("/transport/{action}")
def transport(action: str, ctx: Context = Depends(ctx_of)) -> dict:
    if action not in _TRANSPORT:
        raise conflict(f"Unknown transport action {action}")
    _call(ctx.backend.transport, action)
    return {"ok": True}


@router.post("/record/{action}")
def record(action: str, ctx: Context = Depends(ctx_of)) -> dict:
    if action not in _RECORD:
        raise conflict(f"Unknown record action {action}")
    _call(ctx.backend.record, action)
    return {"ok": True}
