"""One command for a mix's cover/tracklist video: its cover art, slowly breathing, with mix_video.py's tracklist panel.

Everything comes from the mp3: the tracklist from its synced lyrics (one line per entry; a mix without one gets a single entry), the
picture from its embedded cover. Each entry gets its own short clip of the cover with a gentle zoom, so mix_video.py
crossfades between them on every track change without restyling a reused clip. Mostly a still picture, so it encodes
at 1 Mb/s by default.

usage: python mix_video_auto.py MIX.mp3 [MIX.mp3 ...] [--movies DIR] [--bitrate 1M] [--force]
  writes <DIR>/<mp3 name> (video).mp4 (DIR default $FABLETON_MOVIES) and its build in $FABLETON_WORK/auto/<slug>/.
  Several mp3s render one after another, shortest first.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mixtags as mix_meta  # noqa: E402  (tags, slug, tracklist)
import mix_video  # noqa: E402  (MIN_SCENE)
from fabpaths import ARTIST, MOVIES, WORK as _WORK  # noqa: E402

PY = Path(sys.executable)
WORK = _WORK / "auto"
CLIP_S = 10          # one zoom pass; mix_video.py ping-pongs it, so the cover breathes in and out
SIDE = 720


def duration(p: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                 str(p)], capture_output=True, text=True, check=True).stdout)


def stamp(secs: int) -> str:
    h, rem = divmod(secs, 3600)
    return f"{h}:{rem // 60:02d}:{rem % 60:02d}" if h else f"{rem // 60:02d}:{rem % 60:02d}"


def build(mp3: Path, movies: Path, bitrate: str, force: bool) -> Path | None:
    out = movies / f"{mp3.stem} (video).mp4"
    if out.exists() and not force:
        print(f"skip (exists): {out}")
        return None
    tags = mix_meta.tags_of(mp3)
    title = str(tags["TIT2"].text[0]) if "TIT2" in tags else mp3.stem
    date = str(tags["TDRC"].text[0]) if "TDRC" in tags else ""
    work = WORK / mix_meta.slug(mp3.stem)
    clips = work / "clips"
    clips.mkdir(parents=True, exist_ok=True)

    rows = []
    for ln in mix_meta.bullets(mix_meta.lyrics_of(tags)).splitlines():
        m = mix_meta.TRACK_LINE.match(ln)
        if m:
            rows.append((int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3)),
                         m.group(4).split("  (")[0].strip()))
    if not rows:
        artist = str(tags["TPE1"].text[0]) if "TPE1" in tags else ARTIST
        rows = [(0, f"{artist} - {title}")]
    rows.sort()
    # records that come in together (a bed and the vocal riding it) share one panel entry, "A x B - Title x Title":
    # mix_video.py needs each entry to last at least MIN_SCENE seconds
    merged: list[tuple[int, list[str]]] = []
    for t, name in rows:
        if merged and t - merged[-1][0] < mix_video.MIN_SCENE:
            merged[-1][1].append(name)
        else:
            merged.append((t, [name]))
    rows = []
    for t, names in merged:
        parts = [n.split(" - ", 1) if " - " in n else ["", n] for n in names]
        artists = list(dict.fromkeys(a for a, _ in parts if a))
        titles = list(dict.fromkeys(ti for _, ti in parts))
        rows.append((t, f"{' x '.join(artists)} - {' x '.join(titles)}" if artists else " x ".join(titles)))
    (work / "tracklist.txt").write_text(title + "\n" + "".join(f"{stamp(t)}  {n}\n" for t, n in rows))

    art = mix_meta.art_of(tags)
    if not art:
        print(f"skip (no cover art): {mp3.name}")
        return None
    cover = work / "cover.jpg"
    cover.write_bytes(art)
    zooms = ["iw/2-(iw/zoom/2)", "0", "iw-iw/zoom"]          # zoom toward centre, left edge, right edge
    mapping = {"title": title, "subtitle": f"{ARTIST.upper()}  ·  {date}" if date else ARTIST.upper(), "tracks": {}}
    for i in range(len(rows)):
        clip = clips / f"{i + 1:03d}.mp4"
        if not clip.exists():
            x = zooms[i % 3]
            vf = (f"scale={SIDE * 2}:{SIDE * 2},zoompan=z='1+0.06*on/{CLIP_S * 24}':x='{x}':y='ih/2-(ih/zoom/2)'"
                  f":d={CLIP_S * 24}:s={SIDE}x{SIDE}:fps=24")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(cover), "-vf", vf, "-t", str(CLIP_S),
                            "-c:v", "h264_videotoolbox", "-b:v", "4M", "-pix_fmt", "yuv420p", str(clip)], check=True)
        # the 720x720 clip sits pillarboxed in 1280x720; boxed fit puts it right of the panel over a blurred fill
        mapping["tracks"][str(i + 1)] = {"clip": clip.name, "fit": "boxed", "crop": f"{SIDE}:{SIDE}:{(1280 - SIDE) // 2}:0"}
    (work / "clips.json").write_text(json.dumps(mapping, indent=1, ensure_ascii=False))

    movies.mkdir(parents=True, exist_ok=True)
    cmd = [str(PY), str(HERE / "mix_video.py"), "--audio", str(mp3), "--tracklist", str(work / "tracklist.txt"),
           "--clips", str(clips), "--map", str(work / "clips.json"), "--work", str(work / "build"),
           "--out", str(out), "--video-bitrate", bitrate, "--force"]
    print(f"rendering {out.name}: {len(rows)} entries, {duration(mp3) / 60:.1f} min", flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    print(f"done: {out}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mp3s", nargs="+", type=Path)
    ap.add_argument("--movies", type=Path, default=MOVIES)
    ap.add_argument("--bitrate", default="1M")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for mp3 in sorted((p.expanduser().resolve() for p in a.mp3s), key=duration):
        try:
            build(mp3, a.movies, a.bitrate, a.force)
        except subprocess.CalledProcessError as e:
            print(f"FAILED {mp3.name}: {e}", flush=True)


if __name__ == "__main__":
    main()
