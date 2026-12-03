"""Shared harness: app + in-process audio engine + temp db for API tests on the engine backend."""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi.testclient import TestClient

from fableton.app import create_app
from fableton.auth import ensure_token
from fableton.config import Settings
from fableton.engine.client import Engine


def tempo_settled() -> bool:
    """Whether no tempo change is waiting or under way: each one runs on a thread of this name, from the request to the last slot."""
    return not any(thread.name == "fableton-tempo" for thread in threading.enumerate())


class EngineHarness:
    """The app on the engine backend, with the engine in this process: no engine process and no sound card, and nothing is rendered until `engine.pump`.

    Attributes:
        engine: The in-process engine the backend drives.
        client: A test client that carries the token.
        conn: The app's database connection.
        app: The FastAPI app.
        ctx: The app's context.
        backend: The engine backend, started.
    """

    def __init__(self, tmp_path: Path):
        self.engine = Engine(inprocess=True)
        # The backend is left at its default, which is the engine. The device is "null" so that nothing built from these settings could open a sound card.
        self.settings = Settings(data_dir=tmp_path / "data", audio_device="null")
        self.app = create_app(self.settings, engine=self.engine, start_worker=False)
        self.client = TestClient(self.app)
        self.client.cookies.set("fb_token", ensure_token(self.settings.data_dir))
        self.ctx = self.app.state.ctx
        self.conn = self.ctx.conn
        self.backend = self.ctx.backend
        self.backend.start()  # what the app's lifespan does first; the rest of it (the job worker, the folder watch) is not wanted here
        assert self.backend.restored.wait(10)  # `start` does not wait for the slots to be registered: a test begins once that is over, and its message has gone out

    def state(self) -> dict:
        """The `state` of the state message a websocket client would be sent now."""
        return self.backend.state_message()["state"]

    def close(self) -> None:
        self.client.close()
        self.backend.close()
        self.conn.close()
