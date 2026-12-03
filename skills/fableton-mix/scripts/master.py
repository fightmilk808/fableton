"""Master a bounce for listening: bring it to -12.2 LUFS through a limiter, export a 320k mp3 and a phone copy.

The house chain since 2026-10-13: gain to the target, then alimiter limit=0.78 (about -2.2 dBFS), attack 3 ms, release
60 ms. The bounce's own peaks run hot once stems are stretched, so a deliverable always goes through it. The phone copy is
192k so it stays under 30 MiB for phone sharing.

Usage: master.py <bounce dir> <out dir> "<title>"   ->  "<title> (320k).mp3", "<title> (phone, 192k).mp3"
"""
import re
import subprocess
import sys
from pathlib import Path
from fabpaths import ARTIST  # noqa: E402

TARGET_LUFS = -12.2
CHAIN = "alimiter=limit={limit}:attack=3:release=60:level=disabled"


def measure(path: Path) -> tuple[float, float]:
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    summary = err[err.rfind("Summary:"):]
    lufs = float(re.search(r"I:\s+(-?[\d.]+) LUFS", summary).group(1))
    peak = float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", summary).group(1))
    return lufs, peak


def main() -> None:
    bounce, out, title = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    src = bounce / "mix_full.wav"
    lufs, peak = measure(src)
    gain = round(min(6.0, TARGET_LUFS - lufs), 1)
    limit = 0.78
    for _ in range(4):
        master = out / "master.wav"
        subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", str(src), "-af",
                        f"volume={gain}dB," + CHAIN.format(limit=limit), "-c:a", "pcm_f32le", str(master)], check=True)
        m_lufs, m_peak = measure(master)
        if m_peak <= -1.0:
            break
        limit = round(limit - 0.05, 2)
    files = []
    for name, rate in ((f"{title} (320k).mp3", "320k"), (f"{title} (phone, 192k).mp3", "192k")):
        subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", str(master), "-metadata", f"title={title}",
                        "-metadata", f"artist={ARTIST}", "-c:a", "libmp3lame", "-b:a", rate, str(out / name)], check=True)
        files.append(out / name)
    master.unlink()
    print(f"bounce {lufs:.1f} LUFS, true peak {peak:.1f}; +{gain} dB into limit {limit}: {m_lufs:.1f} LUFS, true peak {m_peak:.1f}")
    for f in files:
        print(f"  {f}  {f.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
