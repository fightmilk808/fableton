"""Per window of a bounce: mix level, peak, and the full mix every two beats; flags cells under -40 and steps over 3 dB."""
import json, sys
import numpy as np, soundfile as sf
d = sys.argv[1]
t = json.load(open(f"{d}/timeline.json"))
full, sr = sf.read(f"{d}/mix_full.wav", dtype="float32")
mono = full.mean(axis=1)
db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9) if x.size else -99
tl = t["timeline"]
print(f"{len(mono)/sr:.1f} s, {len(tl)} windows, float peak {20*np.log10(np.abs(full).max()):.2f} dBFS")
prev, flags = None, []
for i, w in enumerate(tl):
    a = w["start_s"]; b = tl[i + 1]["start_s"] if i + 1 < len(tl) else len(mono) / sr
    s = mono[int(a * sr):int(b * sr)]
    lv, pk = db(s), 20 * np.log10(np.abs(full[int(a * sr):int(b * sr)]).max() + 1e-9)
    cells = [db(s[int(len(s) * k / 16):int(len(s) * (k + 1) / 16)]) for k in range(16)]
    names = " + ".join(f"{l['track'][:18]}[{l['stems_on']}]" for l in w["layers"])
    note = ""
    if prev is not None and abs(lv - prev) > 3: note += f" STEP {lv-prev:+.1f}"; flags.append(f"W{i} {int(a//60)}:{a%60:04.1f} step {lv-prev:+.1f}")
    low = [k for k, c in enumerate(cells) if c < -40]
    if low: note += f" LOW cells {low}"; flags.append(f"W{i} {int(a//60)}:{a%60:04.1f} cells under -40: {low}")
    print(f"W{i:<2} {int(a//60)}:{a%60:04.1f} {w['tempo_at_start']:6.2f} mix {lv:5.1f} peak {pk:5.1f}{note}  {names}")
    print("      " + "".join(f"{c:4.0f}" if c > -45 else "  .." for c in cells))
    prev = lv
print("flags:"); print("\n".join("  " + f for f in flags))
