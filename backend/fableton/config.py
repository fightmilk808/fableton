"""Runtime settings for the Fableton backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PORT = 8765
DEFAULT_LIVE_HOST = "127.0.0.1"
DEFAULT_LIVE_PORT = 9877


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    """Everything the backend needs to know about its environment.

    Attributes:
        data_dir: Where the database, token, downloads, stems, peaks and recordings live.
        port: HTTP port to bind on 0.0.0.0.
        live_host: Host of Live's remote script socket.
        live_port: Port of Live's remote script socket.
        frontend_dist: Built front end to serve, or None when absent.
        backend: Which way to make sound: "engine" (the built-in audio engine, the default) or "live" (Ableton Live).
        audio_device: The sound card the engine plays through: its name or its index, None for the system's default output, or "null" for none.
    """

    data_dir: Path
    port: int = DEFAULT_PORT
    live_host: str = DEFAULT_LIVE_HOST
    live_port: int = DEFAULT_LIVE_PORT
    frontend_dist: Path | None = field(default=None)
    backend: str = "engine"
    audio_device: str | None = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "fableton.db"

    @property
    def downloads_dir(self) -> Path:
        return self.data_dir / "downloads"

    @property
    def stems_dir(self) -> Path:
        return self.data_dir / "stems"

    @property
    def peaks_dir(self) -> Path:
        return self.data_dir / "peaks"

    @property
    def recordings_dir(self) -> Path:
        return self.data_dir / "recordings"


def load_settings() -> Settings:
    """Build settings from environment variables and repo defaults.

    Environment:
        FABLETON_DATA_DIR, FABLETON_PORT, FABLETON_LIVE_HOST, FABLETON_LIVE_PORT,
        FABLETON_BACKEND ("engine", the default, or "live"), FABLETON_AUDIO_DEVICE (left out or empty: the
        system's default output). Values are only ever read, never printed.

    Raises:
        ValueError: FABLETON_BACKEND is neither "engine" nor "live".
    """
    root = _repo_root()
    data_dir = Path(os.environ.get("FABLETON_DATA_DIR", root / "data"))
    dist = root / "frontend" / "dist"
    backend = os.environ.get("FABLETON_BACKEND", "engine")
    if backend not in ("engine", "live"):
        raise ValueError("FABLETON_BACKEND must be 'engine' or 'live'")
    return Settings(
        data_dir=data_dir,
        port=int(os.environ.get("FABLETON_PORT", DEFAULT_PORT)),
        live_host=os.environ.get("FABLETON_LIVE_HOST", DEFAULT_LIVE_HOST),
        live_port=int(os.environ.get("FABLETON_LIVE_PORT", DEFAULT_LIVE_PORT)),
        frontend_dist=dist if dist.is_dir() else None,
        backend=backend,
        audio_device=os.environ.get("FABLETON_AUDIO_DEVICE") or None,
    )
