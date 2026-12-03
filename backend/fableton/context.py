"""Everything the request handlers share: settings, db, the backend, jobs, events."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fableton.backend import Backend
from fableton.config import Settings
from fableton.db import ThreadConnections, connect, migrate
from fableton.jobs import Worker
from fableton.library.analysis import run_analyze_job
from fableton.library.ingest import run_download_job
from fableton.library.separate import run_separate_job
from fableton.live.backend import LiveBackend
from fableton.live.client import LiveClient

if TYPE_CHECKING:
    from fableton.engine.client import Engine

Listener = Callable[[dict[str, Any]], None]


@dataclass
class Context:
    settings: Settings
    connections: ThreadConnections
    backend: Backend
    worker: Worker | None = None
    on_job_event: Callable[[dict[str, Any]], None] = lambda event: None
    _listeners: list[Listener] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def conn(self) -> sqlite3.Connection:
        """The calling thread's own connection, so request threads, the folder watcher and job events never share one."""
        return self.connections.get()

    def subscribe(self, fn: Listener) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(fn)

        def unsubscribe() -> None:
            with self._lock:
                if fn in self._listeners:
                    self._listeners.remove(fn)

        return unsubscribe

    def emit(self, event: dict[str, Any]) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(event)
            except Exception:  # noqa: BLE001 - one bad listener must not stop the rest
                continue

    def wake_worker(self) -> None:
        if self.worker is not None:
            self.worker.wake()

    def start_library_watch(self):
        """Rescan watched folders now, queue analysis for anything new, then watch them."""
        from fableton.jobs import enqueue
        from fableton.library.scan import rescan_watched, watch

        def on_new(ids: list[int]) -> None:
            for tid in ids:
                enqueue(self.conn, "analyze", track_id=tid)
            if ids:
                self.wake_worker()
            self.emit({"type": "library", "changed": ids})

        on_new(rescan_watched(self.conn))
        folders = [Path(r["path"]) for r in self.conn.execute("select path from watched_folders")]
        try:
            return watch(lambda: self.conn, folders, on_new) if folders else None
        except Exception:  # noqa: BLE001 - a watcher failure must not stop the app
            return None


def build_context(settings: Settings, live_client: LiveClient | None = None, start_worker: bool = True, engine: Engine | None = None) -> Context:
    """Open the db, migrate, wire the job worker and the backend that `settings.backend` names.

    Args:
        settings: Runtime settings.
        live_client: For the Live backend: a client to use in place of one for `settings.live_host` and `live_port`.
        start_worker: Whether to start the background job worker.
        engine: For the engine backend: an engine to use in place of one for `settings.audio_device`.

    Raises:
        ValueError: `settings.backend` is neither "engine" nor "live".
    """
    if settings.backend not in ("engine", "live"):
        raise ValueError("FABLETON_BACKEND must be 'engine' or 'live'")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    connections = ThreadConnections(settings.db_path)
    migrate(connections.get())

    def emit(event: dict[str, Any]) -> None:
        ctx.emit(event)  # `ctx` is made just below: a backend emits nothing before it is started

    if settings.backend == "engine":
        from fableton.engine.backend import EngineBackend  # here, so that an app on Live never loads the engine's audio libraries

        backend: Backend = EngineBackend(settings, connections, emit, engine)
    else:
        backend = LiveBackend(settings, connections, emit, live_client)
    ctx = Context(settings=settings, connections=connections, backend=backend)

    def on_job_event(event: dict[str, Any]) -> None:
        ctx.emit(event)
        if event.get("state") in ("done", "failed") and event.get("track_id"):
            ctx.emit({"type": "library", "changed": [event["track_id"]]})
        if event.get("kind") == "separate" and event.get("state") == "done" and event.get("track_id"):
            ctx.backend.reload_pending(int(event["track_id"]))

    ctx.on_job_event = on_job_event

    handlers = {
        "analyze": lambda c, job: run_analyze_job(c, int(job["track_id"]), peaks_dir=settings.peaks_dir),
        "separate": lambda c, job: run_separate_job(c, int(job["track_id"]), stems_dir=settings.stems_dir),
        "download": lambda c, job: run_download_job(c, job, downloads_dir=settings.downloads_dir),
    }
    ctx.worker = Worker(lambda: connect(settings.db_path), handlers, on_job_event)
    if start_worker:
        ctx.worker.start()
    return ctx


def data_path(settings: Settings, *parts: str) -> Path:
    return settings.data_dir.joinpath(*parts)
