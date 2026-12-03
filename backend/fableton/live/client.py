"""Socket client for Live's AbletonMCP remote script.

Protocol: one JSON object `{"type": str, "params": dict}` per request and one JSON
object back, with no delimiter, so replies are reassembled by trying to decode
after every packet. One socket, calls serialized by a lock.
"""

from __future__ import annotations

import json
import re
import socket
import threading
import time
from typing import Any

DEFAULT_TIMEOUT = 10.0
BATCH_TYPE = "batch"


class LiveError(Exception):
    """Live answered with status error, or sent something unreadable."""


class LiveTimeout(LiveError):
    """Live did not answer within the timeout."""


class LiveDisconnected(LiveError):
    """No connection to Live could be made or kept."""


class LiveBatchError(LiveError):
    """A batch stopped at step `index` (0-based); the `completed` steps before it stay applied."""

    def __init__(self, message: str, completed: int):
        super().__init__(message)
        self.completed = completed
        self.index = completed


_BATCH_FAIL = re.compile(r"batch failed at step (\d+) of (\d+)")


class LiveClient:
    """Thread-safe client for the remote script on `host:port`.

    Connects lazily on the first send and reconnects once if the socket
    turns out to be dead. `connected` reflects the last known state.
    """

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self.connected = False
        self.reconnects = 0  # bumps every time a dropped socket is re-opened
        self._ever_connected = False

    def close(self) -> None:
        with self._lock:
            self._drop()

    def send(self, type_: str, params: dict | None = None, timeout: float = DEFAULT_TIMEOUT) -> Any:
        """Send one command and return its `result`.

        Raises:
            LiveTimeout: no reply within `timeout` seconds.
            LiveDisconnected: the socket could not be opened or re-opened.
            LiveError: Live replied with an error status or malformed JSON.
        """
        payload = json.dumps({"type": type_, "params": params or {}}).encode("utf-8")
        with self._lock:
            try:
                reply = self._roundtrip(payload, timeout)
            except (ConnectionError, OSError) as first:
                if isinstance(first, socket.timeout):
                    self._drop()
                    raise LiveTimeout(f"Live did not answer {type_} within {timeout}s") from first
                self._drop()
                try:
                    reply = self._roundtrip(payload, timeout)
                except socket.timeout as again:
                    self._drop()
                    raise LiveTimeout(f"Live did not answer {type_} within {timeout}s") from again
                except (ConnectionError, OSError) as again:
                    self._drop()
                    raise LiveDisconnected(f"Can't reach Live at {self.host}:{self.port}") from again
        if reply.get("status") != "success":
            message = str(reply.get("message") or f"Live rejected {type_}")
            if type_ == BATCH_TYPE:
                m = _BATCH_FAIL.search(message)
                if m:
                    raise LiveBatchError(message, int(m.group(1)))
            raise LiveError(message)
        return reply.get("result")

    def batch(self, commands: list[tuple[str, dict]], timeout: float = DEFAULT_TIMEOUT) -> list[Any]:
        """Send several commands in one round trip; return their results in order."""
        wrapped = [{"type": t, "params": p or {}} for t, p in commands]
        result = self.send(BATCH_TYPE, {"commands": wrapped}, timeout=timeout)
        items = result.get("results", []) if isinstance(result, dict) else result
        return [item.get("result") if isinstance(item, dict) and "result" in item else item for item in items]

    # -- internals -----------------------------------------------------------------

    def _ensure(self) -> socket.socket:
        if self._sock is None:
            self._sock = socket.create_connection((self.host, self.port), timeout=DEFAULT_TIMEOUT)
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if self._ever_connected:
                self.reconnects += 1
            self._ever_connected = True
            self.connected = True
        return self._sock

    def _drop(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        self._sock = None
        self.connected = False

    def _roundtrip(self, payload: bytes, timeout: float) -> dict:
        sock = self._ensure()
        sock.settimeout(timeout)
        sock.sendall(payload)
        buf = b""
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise socket.timeout()
            sock.settimeout(remaining)
            chunk = sock.recv(65536)
            if not chunk:
                raise ConnectionError("Live closed the socket")
            buf += chunk
            try:
                return json.loads(buf.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                if not _could_be_json_prefix(buf):
                    self._drop()
                    raise LiveError(f"Unreadable reply from Live: {buf[:40]!r}") from None
                continue


def _could_be_json_prefix(buf: bytes) -> bool:
    """Cheap check that what we have so far can still grow into a JSON object."""
    head = buf.lstrip()[:1]
    return head in (b"{", b"[", b"")
