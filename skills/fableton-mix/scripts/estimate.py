"""Estimate a plan's level every two beats from the library stems, without a bounce: estimate.py <plan.py>

Not a render. Each stem's level in each two-beat cell is read at the track's own tempo, the plan's stem
mutes, thin-outs and fader moves are applied at the cell's midpoint, and the powers are added. No stretch, no
filters, no Delay. It answers two questions before anything is played: is any cell empty (under -40 dBFS),
and does any window sit more than 2.5 dB from the one before. The peak column adds the same gated stems up as
samples, each layer squeezed to the window's length by dropping or repeating samples: a guide to which windows
would clip, not a true peak.
"""
import sqlite3, sys
from pathlib import Path
import numpy as np, soundfile as sf

from fabpaths import DB as _DB, REPO, phrases  # noqa: E402

sys.path.insert(0, str(REPO / "backend"))
from fableton.sets.plan import compile_plan, entry, load_plan  # noqa: E402

DB = str(_DB)
conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True); conn.row_factory = sqlite3.Row
plan = load_plan(sys.argv[1]); c = compile_plan(plan)
STEMS = ("vocals", "drums", "bass", "other")
audio = {}


def stem(tid, name):
    if (tid, name) not in audio:
        t = conn.execute("select * from tracks where id=?", (tid,)).fetchone()
        y, sr = sf.read(Path(t["stems_dir"]) / f"{name}.wav", dtype="float32")
        audio[(tid, name)] = (y, sr, phrases(t), 60 / float(t["bpm"]))
    return audio[(tid, name)]


power = np.zeros((c["last"], 16)); vox = np.zeros((c["last"], 16)); names = [[] for _ in range(c["last"])]
LEN = [int(32 * 60 / c["tempo_at"](w) * 44100) for w in range(c["last"])]
wave = [np.zeros((n, 2), dtype=np.float32) for n in LEN]
for a in plan.APPEARANCES:
    seq = [entry(ph) for ph in a["phrases"]]
    wins = [(idx, x) for idx, bars in seq for x in range(bars // 8)]       # (phrase, window inside the entry)
    evs = sorted((rel * 32 + beat, kind, val) for rel, beat, kind, val in a.get("events", []) if kind in ("stems", "vol"))
    if a.get("thin"):
        at = 24.0 if a["thin"] is True else float(a["thin"]); base = (len(wins) - 1) * 32
        evs += [(base + at - 0.5, "mute", 2), (base + at + 0.5, "mute", 1)]; evs.sort(key=lambda e: e[0])
    for k, (idx, x) in enumerate(wins):
        w = a["start"] + k; names[w].append(a["name"].split(":")[0].split(" (")[0][:22])
        layer = []
        for cell in range(16):
            pos = k * 32 + cell * 2 + 1.0
            mask = list(a.get("stems", "VDBO")); vol = a.get("vol", 0.72)
            for at, kind, val in evs:
                if at > pos:
                    break
                if kind == "stems":
                    mask = list(val)
                elif kind == "vol":
                    vol = val
                else:
                    mask[val] = "-"
            gain = 10 ** ((vol - 0.85) * 37.0 / 20)
            _, sr, phr, beat = stem(a["track"], "vocals")
            t0 = phr[idx] + (x * 32 + cell * 2) * beat
            n = int((t0 + 2 * beat) * sr) - int(t0 * sr)
            block = np.zeros((n, 2), dtype=np.float32)
            for s, (name, ch) in enumerate(zip(STEMS, mask)):
                if ch == "-":
                    continue
                y = stem(a["track"], name)[0]
                seg = y[int(t0 * sr): int(t0 * sr) + n]
                p = float(np.mean(seg.mean(axis=1) ** 2)) * gain ** 2 if seg.size else 0.0
                power[w, cell] += p
                if s == 0:
                    vox[w, cell] += p
                block[:len(seg)] += seg * gain
            layer.append(block)
        layer = np.concatenate(layer)
        wave[w] += layer[(np.arange(LEN[w]) * (len(layer) / LEN[w])).astype(int)]

db = lambda p: 10 * np.log10(np.maximum(p, 1e-12))
cell = lambda v: " .." if v < -45 else f"{v:3.0f}"
prev = None; flags = []; t = 0.0
for w in range(c["last"]):
    tempo = c["tempo_at"](w); level = float(db(power[w].mean())); note = ""
    cells = db(power[w])
    if cells.min() < -40:
        note += "  HOLE"; flags.append(f"W{w} {int(t // 60)}:{t % 60:04.1f} empty cell {int(cells.argmin())} (beats {2 * int(cells.argmin())}-{2 * int(cells.argmin()) + 2}, {cells.min():.0f} dB)")
    if prev is not None and abs(level - prev) > 2.5:
        note += f"  STEP {level - prev:+.1f}"; flags.append(f"W{w} {int(t // 60)}:{t % 60:04.1f} level step {level - prev:+.1f} dB")
    prev = level
    peak = 20 * np.log10(float(np.abs(wave[w]).max()) + 1e-9)
    if peak > -1.0:
        note += "  HOT"; flags.append(f"W{w} {int(t // 60)}:{t % 60:04.1f} estimated peak {peak:+.1f} dBFS")
    print(f"W{w:<2} {int(t // 60)}:{t % 60:04.1f} {tempo:5.1f}  mix {level:5.1f}  peak {peak:+5.1f}{note}  {' + '.join(names[w])}")
    print("      mix " + "".join(cell(v) for v in cells))
    print("      vox " + "".join(cell(v) for v in db(vox[w])))
    if peak > -1.0:
        n = LEN[w] // 16
        print("      pk  " + "".join(f"{20 * np.log10(float(np.abs(wave[w][i * n:(i + 1) * n]).max()) + 1e-9):+3.0f}" for i in range(16)))
    t += 32 * 60 / tempo
print("\nflags:" if flags else "\nno flags")
for f in flags:
    print("  " + f)
