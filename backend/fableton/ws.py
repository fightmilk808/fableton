"""The websocket that streams backend state, job events and library changes."""

from __future__ import annotations

import asyncio
import secrets

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from fableton.auth import COOKIE_NAME, QUERY_NAME, ensure_token

router = APIRouter()


@router.websocket("/ws")
async def live_socket(ws: WebSocket) -> None:
    ctx = ws.app.state.ctx
    token = ensure_token(ctx.settings.data_dir)
    given = ws.query_params.get(QUERY_NAME) or ws.cookies.get(COOKIE_NAME)
    if not given or not secrets.compare_digest(given, token):
        await ws.close(code=4401)
        return
    await ws.accept()
    queue: asyncio.Queue[dict] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def listener(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    unsubscribe = ctx.subscribe(listener)
    try:
        await ws.send_json(await loop.run_in_executor(None, ctx.backend.state_message))
        await ws.send_json({"type": "slots"})
        while True:
            event = await queue.get()
            await ws.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        unsubscribe()
