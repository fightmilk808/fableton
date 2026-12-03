import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fableton.app import create_app
from fableton.auth import ensure_token
from fableton.config import Settings


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings(data_dir=tmp_path, backend="live", live_port=1)  # a port nothing listens on: the app polls Live from its start, and must not find a real one
    app = create_app(settings)
    with TestClient(app) as c:
        yield c, ensure_token(tmp_path)


def test_health_without_token_is_401(client):
    c, _ = client
    assert c.get("/api/health").status_code == 401


def test_health_with_query_token_is_200_and_sets_cookie(client):
    c, token = client
    r = c.get(f"/api/health?t={token}")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "backend": "live"}
    assert c.cookies.get("fb_token") == token


def test_health_with_cookie_is_200(client):
    c, token = client
    c.cookies.set("fb_token", token)
    assert c.get("/api/health").status_code == 200


def test_health_with_wrong_token_is_401(client):
    c, _ = client
    assert c.get("/api/health?t=nope").status_code == 401


def test_token_file_created_once_and_stable(tmp_path: Path):
    a = ensure_token(tmp_path)
    b = ensure_token(tmp_path)
    assert a == b
    assert len(a) >= 32
    mode = stat.S_IMODE((tmp_path / "token").stat().st_mode)
    assert mode == 0o600
