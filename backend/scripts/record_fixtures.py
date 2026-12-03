"""Record read-only responses from Live's remote script into tests/fixtures/live.

Usage: uv run python scripts/record_fixtures.py
Issues only read commands. Needs Live open with the AbletonMCP script on 127.0.0.1:9877.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "live"
READS = [
    ("get_session_info", {}),
    ("get_session_snapshot", {}),
    ("get_track_info", {"track_index": 0}),
    ("get_track_meters", {"track_index": 0}),
]


def call(sock: socket.socket, type_: str, params: dict) -> dict:
    sock.sendall(json.dumps({"type": type_, "params": params}).encode())
    buf = b""
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            raise RuntimeError("socket closed")
        buf += chunk
        try:
            return json.loads(buf.decode())
        except json.JSONDecodeError:
            continue


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with socket.create_connection(("127.0.0.1", 9877), timeout=10) as sock:
        for type_, params in READS:
            reply = call(sock, type_, params)
            (OUT / f"{type_}.json").write_text(json.dumps(reply, indent=2, sort_keys=True))
            print(type_, reply.get("status"), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
