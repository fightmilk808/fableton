"""Read a mix mp3's tags: its synced-lyrics tracklist, its cover and a file-safe slug.

A finished mix carries its tracklist as synced lyrics (USLT), one line per entry:
"[02:53.00]Artist - Title  (what plays)". Players that read synced lyrics highlight the record playing now.
"""
from __future__ import annotations

import re
from pathlib import Path

from mutagen.id3 import ID3, ID3NoHeaderError

TRACK_LINE = re.compile(r"^\s*•?\s*(?:(\d+):)?(\d{1,3}):(\d{2})\s+(.+?)\s*$")


def tags_of(mp3: Path) -> ID3:
    try:
        return ID3(mp3)
    except ID3NoHeaderError:
        return ID3()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def lyrics_of(tags: ID3) -> str:
    frames = tags.getall("USLT")
    best = next((u for u in frames if not u.desc), frames[0] if frames else None)
    return str(best.text) if best else ""


def bullets(lyrics: str) -> str:
    """Synced lyrics back to the bulleted tracklist ("[02:53.00]X" -> "• 02:53  X"); plain text passes through."""
    out = []
    for ln in lyrics.splitlines():
        m = re.match(r"^\[(\d+):(\d{2})(?:[.:]\d+)?\](.*)$", ln.strip())
        if not m:
            if ln.strip():
                out.append(ln.rstrip())
            continue
        mins, ss, rest = int(m.group(1)), m.group(2), m.group(3).strip()
        stamp = f"{mins // 60}:{mins % 60:02d}:{ss}" if mins >= 60 else f"{mins:02d}:{ss}"
        out.append(f"• {stamp}  {rest}")
    return "\n".join(out)


def art_of(tags: ID3) -> bytes | None:
    pics = tags.getall("APIC")
    pic = next((p for p in pics if p.type == 3), pics[0] if pics else None)
    return pic.data if pic else None
