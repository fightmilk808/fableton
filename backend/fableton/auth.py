"""Shared-token authentication for the LAN-facing API."""

from __future__ import annotations

import secrets
from pathlib import Path

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

COOKIE_NAME = "fb_token"
QUERY_NAME = "t"
TOKEN_FILE = "token"


def ensure_token(data_dir: Path) -> str:
    """Return the shared token, creating `data_dir/token` (mode 0600) on first run."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / TOKEN_FILE
    if path.exists():
        token = path.read_text().strip()
        if token:
            return token
    token = secrets.token_urlsafe(32)
    path.write_text(token)
    path.chmod(0o600)
    return token


def _presented(request: Request) -> str | None:
    return request.query_params.get(QUERY_NAME) or request.cookies.get(COOKIE_NAME)


TOKEN_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Fableton</title>
<meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="font-family:system-ui;background:#2a2a2a;color:#e8e8e8;display:grid;place-items:center;height:100vh;margin:0">
<form method="get" action="/" style="display:grid;gap:12px;width:min(90vw,360px)">
<h1 style="font-size:18px;margin:0">Fableton</h1>
<p style="margin:0;color:#aaa;font-size:14px">Paste the token printed by <code>dev.sh</code> on the Mac.</p>
<input name="t" autocomplete="off" autocapitalize="off" spellcheck="false" style="font:16px ui-monospace;padding:10px;background:#1c1c1c;color:#eee;border:1px solid #444">
<button style="padding:12px;background:#e2a12b;color:#1a1203;border:0;font-weight:600">Open</button>
</form></body></html>"""


def _token_matches(given: str | None, token: str) -> bool:
    if not given:
        return False
    try:
        return secrets.compare_digest(given.encode("utf-8"), token.encode("utf-8"))
    except (TypeError, UnicodeError):
        return False


def _wants_html(request: Request) -> bool:
    return not request.url.path.startswith("/api") and "text/html" in request.headers.get("accept", "")


async def token_middleware(request: Request, call_next, token: str) -> Response:
    """Reject requests without the token; set the cookie when it arrives by query.

    Browsers asking for a page get a small form to paste the token (an installed iPad web
    app has its own cookie jar and no address bar). API callers get JSON.
    """
    given = _presented(request)
    if not _token_matches(given, token):
        if _wants_html(request):
            return HTMLResponse(TOKEN_PAGE, status_code=401)
        return JSONResponse({"reason": "Open Fableton from the Mac once to get a token."}, status_code=401)
    response = await call_next(request)
    if request.query_params.get(QUERY_NAME) and request.cookies.get(COOKIE_NAME) != token:
        response.set_cookie(COOKIE_NAME, token, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 365)
    return response
