"""HTTP routers."""

from __future__ import annotations

from fastapi import HTTPException, Request

from fableton.context import Context


def ctx_of(request: Request) -> Context:
    return request.app.state.ctx


def conflict(reason: str) -> HTTPException:
    return HTTPException(status_code=409, detail={"reason": reason})
