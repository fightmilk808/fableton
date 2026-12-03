"""stemgrab command line: a Spotify link, a search, or audio files in; tagged stems out."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mutagen import MutagenError

from stemgrab import __version__, analysis, fetch, output, separate, tags
from stemgrab.fetch import FetchError, Runner, Track

CPU_WARNING = (
    "warning: no GPU found (no Apple Silicon or NVIDIA CUDA), so Demucs runs on the CPU. "
    "Expect several minutes per track."
)


@dataclass(frozen=True)
class Options:
    """Settings for one run."""

    out: Path
    fmt: str
    device: str
    with_original: bool
    analyze: bool
    timeout: int


def build_parser() -> argparse.ArgumentParser:
    """The argument parser."""
    parser = argparse.ArgumentParser(
        prog="stemgrab",
        description="Download a Spotify track, album or playlist with spotdl, split each track into "
        "vocals, drums, bass and other with Demucs, and save the tagged stems in a folder.",
    )
    parser.add_argument(
        "query",
        nargs="+",
        help="a Spotify track, album or playlist link, search text, or audio files or folders already on disk",
    )
    parser.add_argument("--out", metavar="DIR", help=f"output folder (default: ${output.OUT_ENV}, then {output.DEFAULT_OUT})")
    parser.add_argument("--format", choices=sorted(output.EXTENSIONS), default="flac", help="stem file format (default: flac; alac makes .m4a)")
    parser.add_argument("--with-original", action="store_true", help="also save the full mix beside the stems")
    parser.add_argument("--device", choices=("auto", *separate.DEVICES), default="auto", help="where Demucs runs (default: auto)")
    parser.add_argument("--no-analysis", action="store_true", help="skip the BPM and key tags")
    parser.add_argument(
        "--timeout", type=int, default=fetch.DEFAULT_TIMEOUT_S, metavar="SECONDS", help="give up on a spotdl call after this long (default: %(default)s)"
    )
    parser.add_argument("--version", action="version", version=f"stemgrab {__version__}")
    return parser


def main(argv: Sequence[str] | None = None, runner: Runner = subprocess.run) -> int:
    """Run stemgrab; returns the exit code (0 when every track is done or skipped).

    Args:
        argv: Arguments without the program name; `sys.argv[1:]` when None.
        runner: Runs commands; tests pass a fake for spotdl and demucs.
    """
    args = build_parser().parse_args(argv)
    if shutil.which("ffmpeg") is None:
        print("stemgrab needs ffmpeg. Install it (macOS: brew install ffmpeg) and try again.", file=sys.stderr)
        return 1
    device = separate.pick_device() if args.device == "auto" else args.device
    if device == "cpu":
        print(CPU_WARNING, file=sys.stderr)
    opts = Options(
        out=output.resolve_out(args.out),
        fmt=args.format,
        device=device,
        with_original=args.with_original,
        analyze=not args.no_analysis,
        timeout=args.timeout,
    )

    try:
        tracks = gather_tracks(args.query, runner, opts.timeout)
    except FetchError as e:
        print(f"stemgrab: {e}", file=sys.stderr)
        return 1
    if not tracks:
        print("stemgrab: no tracks found", file=sys.stderr)
        return 1

    print(f"{len(tracks)} track(s) -> {opts.out} ({opts.fmt}, Demucs on {opts.device})")
    done = skipped = 0
    failed: list[str] = []
    for i, track in enumerate(tracks, start=1):
        name = f"{track.artist} - {track.title}"
        print(f"[{i}/{len(tracks)}] {name}", flush=True)
        try:
            made = process_track(track, opts, runner)
        except (FetchError, separate.SeparateError, output.EncodeError, MutagenError, OSError) as e:
            print(f"  failed: {e}", file=sys.stderr)
            failed.append(name)
            continue
        if made:
            done += 1
            print(f"  saved in {output.track_dir(opts.out, track.artist, track.title)}")
        else:
            skipped += 1
            print("  already has all four stems, skipped")

    print(f"Done: {done} new, {skipped} skipped, {len(failed)} failed.")
    for name in failed:
        print(f"  failed: {name}", file=sys.stderr)
    return 1 if failed else 0


def gather_tracks(query: Sequence[str], runner: Runner, timeout: int) -> list[Track]:
    """Local files when every argument is an existing path, otherwise one spotdl query."""
    paths = [Path(q).expanduser() for q in query]
    if all(p.exists() for p in paths):
        return fetch.local_tracks(paths)
    with tempfile.TemporaryDirectory(prefix="stemgrab-list-") as tmp:
        return fetch.list_tracks(" ".join(query), Path(tmp), runner, timeout)


def process_track(track: Track, opts: Options, runner: Runner) -> bool:
    """Download (unless local), split, encode, tag and place one track.

    Everything is built in a temporary folder outside the output folder; only finished,
    tagged files are moved in.

    Returns:
        False when the track already had all four stems and was skipped.
    """
    dest = output.track_dir(opts.out, track.artist, track.title)
    if output.is_done(dest, track.artist, track.title, opts.fmt):
        return False
    with tempfile.TemporaryDirectory(prefix="stemgrab-") as tmp:
        work = Path(tmp)
        src = track.path or fetch.download_track(track.url, work / "download", runner, opts.timeout)
        stems = separate.separate(src, work / "demucs", opts.device, runner)
        source = tags.read_source_tags(src)
        bpm, key = analysis.estimate(stems) if opts.analyze else (None, "")
        encoded = work / "encoded"
        encoded.mkdir()
        for number, (label, wav) in enumerate(stems.items(), start=1):
            name = output.stem_filename(track.artist, track.title, label, opts.fmt)
            stem = tags.stem_tags(source, track.artist, track.title, label, number, len(stems), bpm, key)
            _finish(wav, encoded / name, dest / name, stem, opts.fmt, runner)
        if opts.with_original:
            name = output.original_filename(track.artist, track.title, opts.fmt)
            _finish(src, encoded / name, dest / name, tags.original_tags(source, track.artist, track.title, bpm, key), opts.fmt, runner)
    return True


def _finish(src: Path, encoded: Path, dest: Path, file_tags: tags.Tags, fmt: str, runner: Runner) -> None:
    output.encode(src, encoded, fmt, runner)
    tags.write_tags(encoded, file_tags)
    output.place(encoded, dest)


if __name__ == "__main__":
    sys.exit(main())
