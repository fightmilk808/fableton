"""Finish a render: the tracklist from where each bed actually landed, a 320k mp3, and its tags.

The tracklist goes into the mp3 twice: as synced lyrics (USLT, "[02:53.00]Artist - Title (what plays)"), which players
that show lyrics highlight as the record plays, and as ID3 chapters. Needs the `tag` extra (mutagen)."""
from __future__ import annotations

import json
import re
import subprocess

from .project import Mix


def tracklist(mix: Mix, rnd: str) -> list[tuple[int, str]]:
    """(start s, line) per cue entry. Line = NAMES[bed] (else the library's artist - title) plus NOTES[bed]."""
    segs = json.load(open(mix.render_base(rnd) + "-segs.json"))["segs"]
    names, notes = mix.plan.get("NAMES", {}), mix.plan.get("NOTES", {})
    rows = []
    for s in segs:
        n = s["t"]
        name = names.get(n) or mix.lib.name(mix.track_id(n))
        line = f"{name} ({notes[n]})" if notes.get(n) else name
        if rows and rows[-1][1] == line:  # a spliced record continues
            continue
        rows.append((max(0, int(round(s["start"]))), line))
    return rows


def write_tracklist(mix: Mix, rnd: str) -> str:
    rows = tracklist(mix, rnd)
    lines = [mix.title] + [f"{t // 60}:{t % 60:02d}  {line}" for t, line in rows]
    path = mix.p("tracklist.txt")
    open(path, "w").write("\n".join(lines) + "\n")
    return path


def finish(mix: Mix, rnd: str, out: str, cover: str | None = None, log=print) -> str:
    """Encode renders/r<N>.wav to a 320k mp3 at `out` and tag it from the plan's TAGS (artist, album, genre, date)."""
    from mutagen.id3 import APIC, CHAP, CTOC, CTOCFlags, ID3, TALB, TCON, TDRC, TIT2, TPE1, TPE2, USLT
    from mutagen.mp3 import MP3

    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mix.render_base(rnd) + ".wav", "-c:a", "libmp3lame", "-b:a", "320k",
                    "-id3v2_version", "3", out], check=True)
    rows = tracklist(mix, rnd)
    write_tracklist(mix, rnd)
    meta = {"artist": "Fableton", "album": "Mixes", "genre": "DJ Mix", **mix.plan.get("TAGS", {})}
    length_ms = int(MP3(out).info.length * 1000)
    tags = ID3(out)
    for k in ("COMM", "USLT", "CHAP", "CTOC", "APIC"):
        tags.delall(k)
    tags.add(TIT2(encoding=3, text=mix.title))
    tags.add(TPE1(encoding=3, text=meta["artist"]))
    tags.add(TPE2(encoding=3, text=meta.get("album_artist", meta["artist"])))
    tags.add(TALB(encoding=3, text=meta["album"]))
    tags.add(TCON(encoding=3, text=meta["genre"]))
    if meta.get("date"):
        tags.add(TDRC(encoding=3, text=meta["date"]))
    tags.add(USLT(encoding=3, lang="eng", desc="", text="\n".join(f"[{t // 60:02d}:{t % 60:02d}.00]{line}" for t, line in rows)))
    if cover:
        mime = "image/png" if cover.lower().endswith(".png") else "image/jpeg"
        tags.add(APIC(encoding=3, mime=mime, type=3, desc="Cover", data=open(cover, "rb").read()))
    ids = []
    for i, (s, line) in enumerate(rows):
        end = max(rows[i + 1][0] * 1000 if i + 1 < len(rows) else length_ms, s * 1000 + 1)
        ids.append(f"ch{i}")
        tags.add(CHAP(element_id=f"ch{i}", start_time=s * 1000, end_time=end, sub_frames=[TIT2(encoding=3, text=line)]))
    tags.add(CTOC(element_id="toc", flags=CTOCFlags.TOP_LEVEL | CTOCFlags.ORDERED, child_element_ids=ids,
                  sub_frames=[TIT2(encoding=3, text="Tracklist")]))
    tags.save(out, v2_version=3)
    log(f"wrote {out}: {len(rows)} entries, {length_ms / 1000:.1f} s")
    for t, line in rows:
        log(f"  {t // 60}:{t % 60:02d}  {re.sub(r'  +', ' ', line)}")
    return out
