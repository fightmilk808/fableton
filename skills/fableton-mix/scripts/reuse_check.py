#!/usr/bin/env python3
"""Reuse check for candidate records: ledger uses (beds) PLUS mentions in every finished mix's tracklist (hook sources too).

Why: the ledger's `track_ids` list only the records a mix was built on. A record whose vocal slices rode other beds
(Lil Wayne's A Milli, hooks in five dailies) showed zero ledger uses and was picked again on 2026-11-14. The tracklists in
$FABLETON_MIXES/**/*.mp3 (synced lyrics, or the comment on older files) name every record that played, so this reads those too.

    reuse_check.py 131 663 715 --days 14          # DB ids
    reuse_check.py --title "A Milli" --title "Kryptonite"
Prints, per record: ledger uses, tracklist mentions (mix file + date), and a verdict against the daily task's REUSE RULE
(free = no use anywhere; ok-reuse = used once, not within --days; BLOCKED = used within --days or twice or more).
Needs mutagen.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sqlite3
import sys

from mutagen.id3 import ID3
from mutagen.mp3 import MP3  # noqa: F401  (import check)

from fabpaths import MIXES, REPO  # noqa: E402


def norm(s: str) -> str:
    s = re.sub(r"\((?:feat|ft|with|remaster|explicit|album|radio|official)[^)]*\)", " ", s, flags=re.I)
    s = re.sub(r"\s+-\s+(?:\d{4}\s+)?(?:remaster(?:ed)?|explicit|radio edit|album version).*$", " ", s, flags=re.I)
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def mix_texts() -> list[tuple[str, str, str]]:
    """(file label, date, normalized tracklist text) for every mp3 under ~/Music/Mixes."""
    out = []
    for p in sorted(MIXES.rglob("*.mp3")):
        try:
            t = ID3(str(p))
        except Exception:  # noqa: BLE001
            continue
        text = " ".join(f.text for f in t.getall("USLT")) + " " + " ".join(" ".join(f.text) for f in t.getall("COMM"))
        m = re.match(r"(\d{4}-\d\d-\d\d)", p.name)
        date = m[1] if m else (str(t["TDRC"].text[0])[:10] if "TDRC" in t else "")
        out.append((f"{p.parent.name}/{p.name}", date, norm(text)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", type=int)
    ap.add_argument("--title", action="append", default=[], help="match by title instead of id")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--today", default=dt.date.today().isoformat())
    args = ap.parse_args()

    db = sqlite3.connect(str(REPO / "data/fableton.db"))
    recs = []
    for i in args.ids:
        r = db.execute("select id, artist, title from tracks where id=?", (i,)).fetchone()
        if r:
            recs.append(r)
    for t in args.title:
        recs += db.execute("select id, artist, title from tracks where title like ?", (f"%{t}%",)).fetchall()
    ledger = json.loads((REPO / "data/mixes/ledger.json").read_text())["mixes"]
    texts = mix_texts()
    today = dt.date.fromisoformat(args.today)
    worst = 0
    for rid, artist, title in recs:
        led = [m["mix_id"][:10] for m in ledger if rid in m.get("track_ids", [])]
        key = norm(title)
        akey = norm((artist or "").split("/")[0].split(";")[0])
        hits = []
        for label, date, text in texts:
            if len(key) >= 5:
                ok = key in text
            else:  # short titles ("Ho", "Drop It") need the artist too
                ok = key in text and akey and akey in text
            if ok:
                hits.append((date, label))
        dates = sorted({d for d in led} | {d for d, _ in hits if d})
        recent = [d for d in dates if (today - dt.date.fromisoformat(d)).days <= args.days]
        n = len(dates)
        verdict = "free" if n == 0 else ("BLOCKED (recent)" if recent else ("ok-reuse (once)" if n == 1 else "BLOCKED (2+ uses)"))
        worst = max(worst, 0 if verdict.startswith(("free", "ok")) else 1)
        print(f"{rid:4d} {(artist or '?')[:28]} - {title[:40]}: ledger {len(led)}, tracklists {len(hits)} -> {verdict}")
        for d, label in hits[:6]:
            print(f"        {d} {label}")
    return worst


if __name__ == "__main__":
    sys.exit(main())
