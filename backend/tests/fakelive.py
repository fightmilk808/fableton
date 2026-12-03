"""A fake Live remote-script socket server for tests.

Speaks the same protocol: one JSON object in, one JSON object out, no delimiter.
`responses` maps command type -> response dict, or a callable(params) -> response.
`behaviour` hooks let tests simulate silence, split packets and junk replies.
"""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).parent / "fixtures" / "live"


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


class FakeLive:
    def __init__(self, responses: dict[str, Any] | None = None):
        self.responses: dict[str, Any] = dict(responses or {})
        self.calls: list[dict] = []
        self.silent_types: set[str] = set()
        self.split_replies = False
        self.junk_for: set[str] = set()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(5)
        self.port = self._srv.getsockname()[1]
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._clients: list[socket.socket] = []
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def _accept(self) -> None:
        self._srv.settimeout(0.1)
        while not self._stop.is_set():
            try:
                client, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            self._clients.append(client)
            t = threading.Thread(target=self._serve, args=(client,), daemon=True)
            t.start()
            self._threads.append(t)

    def _reply_for(self, command: dict) -> dict:
        type_ = command.get("type", "")
        if type_ == "batch":
            # Mirrors the real bridge: stops at the first failing step, reports the
            # count of completed steps, and those steps stay applied.
            results = []
            subs = command.get("params", {}).get("commands", [])
            for sub in subs:
                r = self._reply_for(sub)
                if r.get("status") != "success":
                    return {"status": "error", "message": f"batch failed at step {len(results)} of {len(subs)}: {r.get('message')} (completed steps are one undo away)"}
                results.append({"type": sub.get("type"), "result": r.get("result")})
            return {"status": "success", "result": {"executed": len(results), "results": results}}
        spec = self.responses.get(type_)
        if spec is None:
            return {"status": "error", "message": f"Unknown command: {type_}"}
        if callable(spec):
            return spec(command.get("params", {}))
        return spec

    def _serve(self, client: socket.socket) -> None:
        client.settimeout(0.1)
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = client.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            try:
                command = json.loads(buf.decode())
            except json.JSONDecodeError:
                continue
            buf = b""
            self.calls.append(command)
            type_ = command.get("type", "")
            if type_ in self.silent_types:
                continue
            if type_ in self.junk_for:
                client.sendall(b"not json at all")
                continue
            payload = json.dumps(self._reply_for(command)).encode()
            if self.split_replies and len(payload) > 2:
                half = len(payload) // 2
                client.sendall(payload[:half])
                threading.Event().wait(0.05)
                client.sendall(payload[half:])
            else:
                client.sendall(payload)
        try:
            client.close()
        except OSError:
            pass

    def drop_clients(self) -> None:
        """Close every connected client socket (simulates Live restarting)."""
        for c in self._clients:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                c.close()
            except OSError:
                pass
        self._clients.clear()

    def close(self) -> None:
        self._stop.set()
        self.drop_clients()
        try:
            self._srv.close()
        except OSError:
            pass


def default_responses() -> dict[str, Any]:
    return {
        "get_session_info": fixture("get_session_info"),
        "get_session_snapshot": fixture("get_session_snapshot"),
        "get_track_info": fixture("get_track_info"),
        "get_track_meters": fixture("get_track_meters"),
    }
