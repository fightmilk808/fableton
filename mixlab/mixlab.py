#!/usr/bin/env python3
"""mixlab: headless DJ-mix analysis / slicing / warping (librosa + ffmpeg + rubberband). No DAW.

Commands:
  analyze <audio>              tempo, beat grid, downbeats, segment boundaries -> analysis.json
                               (beat_this neural tracker if installed, else librosa + bass heuristic)
  eval    <pack_dir>           QA metrics on a packed folder (octave re-estimate, alignment, lengths)
  slice   <audio> [--bars 8]   cut on bar boundaries into N-bar clips with short fades
  warp    <clip> --bpm X       time-stretch (rubberband) to target BPM, optional --semitones
  pack    <audio> --bpm X      analyze + slice + warp -> folder of clips + manifest.json
"""
import argparse, json, os, subprocess, sys, tempfile, time
import numpy as np
import soundfile as sf
import librosa
import scipy.signal
import scipy.ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(HERE, "out")
SR_A = 22050      # analysis sample rate
HOP = 512


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def mixname(path):
    return os.path.splitext(os.path.basename(path))[0]


def outdir_for(path, out=None):
    d = out or os.path.join(OUT_ROOT, mixname(path))
    os.makedirs(d, exist_ok=True)
    return d


def decode_wav(path, sr=44100, workdir=None):
    """Decode any input to a 16-bit stereo WAV cache (ffmpeg). Returns wav path."""
    workdir = workdir or tempfile.gettempdir()
    wav = os.path.join(workdir, ".decoded_%s_%d.wav" % (mixname(path), sr))
    if not os.path.exists(wav) or os.path.getmtime(wav) < os.path.getmtime(path):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", path, "-ac", "2", "-ar", str(sr),
                        "-c:a", "pcm_s16le", wav], check=True, timeout=1800)
    return wav


def load_mono(path, sr=SR_A):
    y, _ = librosa.load(path, sr=sr, mono=True)  # librosa/soundfile/ffmpeg-backed
    return y


# ----------------------------------------------------------------- analysis
def fold_bpm(b, lo=80.0, hi=160.0):
    while b < lo: b *= 2
    while b >= hi: b /= 2
    return b



BHOP = 128  # fine hop for beat tracking: 512 gives only ~10% tempo resolution at 160 BPM


def track_beats(y, sr, start_bpm=140.0, tightness=200, chunk_s=40.0):
    """Chunked beat tracking so tempo can drift/change through a mix (librosa's single global tempo
    would lock the whole mix to one grid). Each chunk: tempo estimate (log-prior around start_bpm to
    settle half/double-time) -> DP beat tracker at that tempo. Beats are stitched at chunk joins."""
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=BHOP, aggregate=np.median)
    fps = sr / BHOP
    n = len(oenv)
    step = int(chunk_s * fps)
    all_beats, tempi = [], []
    prev_end = -1.0
    for a in range(0, n, step):
        b = min(n, a + step)
        if b - a < step // 2 and all_beats:
            b = n  # shouldn't happen; chunk merging handled below
        seg = oenv[a:b]
        if len(seg) < int(8 * fps):
            break
        t = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=seg, sr=sr, hop_length=BHOP,
                                                      start_bpm=start_bpm, std_bpm=1.0,
                                                      max_tempo=200))[0])
        t = fold_bpm(t, 95.0, 190.0)  # settle half/double-time ambiguity into one octave
        _, fr = librosa.beat.beat_track(onset_envelope=seg, sr=sr, hop_length=BHOP, bpm=t,
                                        tightness=tightness, trim=False)
        times = (fr + a) * BHOP / sr
        if len(times) < 4:
            continue
        # refine tempo from realised intervals
        t_real = 60.0 / float(np.median(np.diff(times)))
        tempi.append(t_real)
        period = 60.0 / t_real
        if all_beats:
            # drop beats from this chunk that fall too close after the previous chunk's last beat
            times = times[times > prev_end + 0.5 * period]
        all_beats.extend(times.tolist())
        prev_end = all_beats[-1]
        if b == n:
            break
    return np.array(all_beats), float(np.median(tempi))


# ------------------------------------------------ neural beat/downbeat tracker (beat_this)
_F2B = None


def have_beat_this():
    try:
        import beat_this.inference  # noqa
        return True
    except Exception:
        return False


def track_beats_neural(path):
    """beat_this (CPJKU, ISMIR 2024) -- transformer beat + *true* downbeat tracker, CPU. Whole-file inference
    (internally chunked), so tempo can change through the mix. Returns (beats, downbeats) in seconds."""
    global _F2B
    import torch
    from beat_this.inference import File2Beats
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    if _F2B is None:
        _F2B = File2Beats(device="cpu", dbn=False)
    b, d = _F2B(path)
    return np.asarray(b, dtype=float), np.asarray(d, dtype=float)


def smooth_bpm(beats, win=8):
    """Median local BPM per beat over a +-win/2 beat window (robust to single wrong beats)."""
    ibi = np.diff(beats)
    out = np.zeros(len(beats))
    for i in range(len(beats)):
        a, b = max(0, i - win // 2), min(len(ibi), i + win // 2)
        seg = ibi[a:b] if b > a else ibi[-1:]
        out[i] = 60.0 / max(np.median(seg), 1e-3)
    return out


def octave_fold_grid(beats, downbeats, hint, lo=0.75, hi=1.5, win=8, min_run=8):
    """Pin the beat grid to the hint's octave. Per beat, take the smoothed local BPM; if it lies below lo*hint
    (half-time) double the grid by inserting midpoints, if above hi*hint (double-time) drop every other beat.
    Runs shorter than min_run beats are merged into the previous run. Downbeats are re-derived inside each
    corrected run as every 4th beat, phase-locked to the tracker's own downbeats. Returns beats, downbeats,
    stats dict."""
    beats = np.asarray(beats, float)
    dset = set(np.round(downbeats, 4).tolist())
    isdown = np.array([round(b, 4) in dset for b in beats])
    lb = smooth_bpm(beats, win)
    f = np.zeros(len(beats), dtype=int)   # +1 = insert midpoints (slow grid), -1 = decimate, 0 = keep
    f[lb < lo * hint] = 1
    f[lb > hi * hint] = -1
    # merge short runs
    i = 0
    runs = []
    while i < len(f):
        j = i
        while j < len(f) and f[j] == f[i]:
            j += 1
        runs.append([i, j, f[i]])
        i = j
    merged = []
    for r in runs:
        if merged and (r[1] - r[0] < min_run):
            merged[-1][1] = r[1]
        elif merged and merged[-1][2] == r[2]:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    nb, nd = [], []
    n_fixed = 0
    for a, b, mode in merged:
        rb = beats[a:b]
        rd = isdown[a:b]
        if mode == 0:
            nb.extend(rb.tolist()); nd.extend(rd.tolist())
            continue
        n_fixed += b - a
        if mode == 1:    # insert midpoints
            mids = (rb[:-1] + rb[1:]) / 2.0
            newb = np.empty(len(rb) + len(mids)); newb[0::2] = rb; newb[1::2] = mids
            anchor = np.zeros(len(newb), bool); anchor[0::2] = rd
        else:            # decimate: keep a phase that retains the downbeats
            keep0 = int(np.argmax(rd)) % 2 if rd.any() else 0
            newb = rb[keep0::2]
            anchor = rd[keep0::2]
        # downbeat every 4th beat, phase locked to first anchor
        first = int(np.argmax(anchor)) if anchor.any() else 0
        flag = ((np.arange(len(newb)) - first) % 4) == 0
        nb.extend(newb.tolist()); nd.extend(flag.tolist())
    nb = np.array(nb); nd = np.array(nd, bool)
    stats = {"beats_in": int(len(beats)), "beats_out": int(len(nb)), "beats_in_corrected_runs": int(n_fixed),
             "corrected_runs": [{"from_s": round(float(beats[a]), 2), "to_s": round(float(beats[b - 1]), 2),
                                 "mode": "inserted_midpoints(x2)" if m == 1 else "decimated(/2)"}
                                for a, b, m in merged if m != 0]}
    return nb, nb[nd], stats


def local_bpm_curve(beat_times, win=32):
    ibi = np.diff(beat_times)
    out = np.zeros(len(beat_times))
    for i in range(len(beat_times)):
        a, b = max(0, i - win // 2), min(len(ibi), i + win // 2)
        seg = ibi[a:b] if b > a else ibi[-1:]
        out[i] = 60.0 / np.median(seg)
    return out


def estimate_downbeat_phase(beat_times, y, sr, win_beats=64, hyst=1.15):
    """Approximate downbeats: for each window of beats choose which of 4 beat phases carries the most
    low-frequency (kick) energy + onset strength. Hysteresis avoids flapping. Returns per-beat bool."""
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low = S[freqs < 150].sum(axis=0)
    low = np.maximum(np.diff(low, prepend=low[0]), 0)           # positive flux of bass
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    n = min(len(low), len(onset))
    f = (low[:n] / (low[:n].max() + 1e-9)) + (onset[:n] / (onset[:n].max() + 1e-9))
    bf = librosa.time_to_frames(beat_times, sr=sr, hop_length=HOP)
    bf = np.clip(bf, 0, n - 1)
    strength = np.array([f[max(0, i - 1):i + 2].max() for i in bf])
    nb = len(beat_times)
    phase = np.zeros(nb, dtype=int)
    cur = None
    for s in range(0, nb, win_beats):
        e = min(nb, s + win_beats)
        idx = np.arange(s, e)
        sc = np.array([strength[idx[(idx % 4) == p]].sum() for p in range(4)])
        best = int(sc.argmax())
        if cur is None or sc[best] > hyst * sc[cur]:
            cur = best
        phase[s:e] = cur
    return (np.arange(nb) % 4) == phase


def segment_boundaries(y, sr, downbeat_times, min_sep_s=20.0, kernel_s=14.0, sens=1.0):
    """Novelty boundaries from checkerboard kernel on a self-similarity matrix of MFCC+chroma."""
    fr = 1.0  # feature frames per second
    hop = int(sr * 0.5)
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=hop)
    ch = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
    # 4-frame (2 s) smoothing
    feat = np.vstack([mf[1:], ch * 3.0])
    feat = scipy.ndimage.uniform_filter1d(feat, size=6, axis=1)
    feat = (feat - feat.mean(axis=1, keepdims=True)) / (feat.std(axis=1, keepdims=True) + 1e-9)
    n = feat.shape[1]
    # cosine self-similarity
    F = feat / (np.linalg.norm(feat, axis=0, keepdims=True) + 1e-9)
    SSM = F.T @ F
    L = int(kernel_s / 0.5)
    g = np.exp(-0.5 * (np.linspace(-1, 1, 2 * L) ** 2) / 0.35 ** 2)
    G = np.outer(g, g)
    sign = np.concatenate([-np.ones(L), np.ones(L)])
    K = G * np.outer(sign, sign)  # +1 on within-segment blocks, -1 across
    pad = np.pad(SSM, L, mode="edge")
    nov = np.zeros(n)
    # diagonal-only correlation (fast): sum over kernel at each (i,i)
    for i in range(n):
        blk = pad[i:i + 2 * L, i:i + 2 * L]
        nov[i] = (blk * K).sum()
    nov = np.maximum(nov, 0)
    nov = scipy.ndimage.gaussian_filter1d(nov, 2)
    thr = nov.mean() + sens * nov.std()
    peaks, props = scipy.signal.find_peaks(nov, height=thr, distance=int(min_sep_s / 0.5))
    times = peaks * 0.5
    dbt = np.asarray(downbeat_times)
    snapped = []
    for t, h in zip(times, props["peak_heights"]):
        st = float(dbt[np.abs(dbt - t).argmin()]) if len(dbt) else float(t)
        snapped.append({"time": round(st, 3), "novelty": round(float(h), 2), "raw_time": round(float(t), 3)})
    return snapped, nov


OVERRIDES = os.path.join(HERE, "overrides.json")


def load_override(path):
    """overrides.json: {"<mix filename or stem>": {"bpm_hint": 140, "octave": "fold"}} (key = file name with or
    without extension)."""
    if not os.path.exists(OVERRIDES):
        return {}
    with open(OVERRIDES) as f:
        data = json.load(f)
    for k in (os.path.basename(path), mixname(path)):
        if k in data:
            return data[k]
    return {}


def resolve_hint(path, bpm_hint=None, octave=None):
    o = load_override(path)
    if bpm_hint is None and o.get("bpm_hint") is not None:
        bpm_hint = float(o["bpm_hint"])
    if octave is None:
        octave = o.get("octave")
    return bpm_hint, octave


def analyze(path, outdir=None, start_bpm=140.0, tightness=200, chunk_s=40.0, quiet=False,
            bpm_hint=None, octave=None, tracker="auto"):
    t0 = time.time()
    bpm_hint, octave = resolve_hint(path, bpm_hint, octave)
    if bpm_hint and start_bpm == 140.0:
        start_bpm = bpm_hint
    outdir = outdir_for(path, outdir)
    y = load_mono(path)
    sr = SR_A
    dur = len(y) / sr
    log("loaded %.1fs of audio" % dur)
    use_nn = tracker in ("auto", "beat_this") and have_beat_this()
    if tracker == "beat_this" and not use_nn:
        raise SystemExit("beat_this not installed")
    fold_stats = None
    raw_tempo = None
    if use_nn:
        tracker_used = "beat_this"
        bt, dbt_nn = track_beats_neural(path)
        raw_tempo = float(60.0 / np.median(np.diff(bt)))
        if bpm_hint and octave == "fold":
            bt, dbt_nn, fold_stats = octave_fold_grid(bt, dbt_nn, bpm_hint)
            log("octave fold vs hint %.1f: %d of %d beats corrected" % (bpm_hint, fold_stats["beats_in_corrected_runs"], fold_stats["beats_in"]))
        tempo = float(60.0 / np.median(np.diff(bt)))
    else:
        tracker_used = "librosa+bass_heuristic"
        bt, tempo = track_beats(y, sr, start_bpm=start_bpm, tightness=tightness, chunk_s=chunk_s)
    log("tracker %s: %d beats, median tempo %.2f" % (tracker_used, len(bt), tempo))
    lbpm = local_bpm_curve(bt)
    med = float(np.median(lbpm))
    stable = float(np.mean(np.abs(lbpm / med - 1) < 0.03))
    octave_jumps = int(np.sum((np.abs(lbpm / med - 2) < 0.1) | (np.abs(lbpm / med - 0.5) < 0.05)))
    ibi = np.diff(bt)
    cvs = [np.std(ibi[i:i + 16]) / np.mean(ibi[i:i + 16]) for i in range(0, len(ibi) - 16, 16)]
    jitter = float(np.median(cvs))
    if use_nn:
        dbt = np.asarray(dbt_nn)
    else:
        is_down = estimate_downbeat_phase(bt, y, sr)
        dbt = bt[is_down]
    segs, nov = segment_boundaries(y, sr, dbt)
    # tempo-over-time summary per 60 s
    tempo_curve = []
    for s in np.arange(0, dur, 60.0):
        m = (bt >= s) & (bt < s + 60)
        if m.sum() > 8:
            tempo_curve.append({"t": float(s), "bpm": round(float(np.median(lbpm[m])), 2)})
    res = {
        "source": os.path.abspath(path), "duration_s": round(dur, 2),
        "tracker": tracker_used, "bpm_hint": bpm_hint, "octave": octave,
        "raw_tracker_bpm": None if raw_tempo is None else round(raw_tempo, 2), "octave_fold_stats": fold_stats,
        "global_tempo_bpm": round(tempo, 2), "median_local_bpm": round(med, 2),
        "folded_bpm_80_160": round(fold_bpm(med), 2),
        "beat_count": int(len(bt)), "downbeat_count": int(len(dbt)),
        "tempo_stability_within_3pct": round(stable, 3), "octave_jump_beats": octave_jumps,
        "ibi_jitter_cv_median_16beats": round(jitter, 4),
        "beats": [round(float(x), 3) for x in bt],
        "downbeats": [round(float(x), 3) for x in dbt],
        "local_bpm": [round(float(x), 2) for x in lbpm],
        "tempo_curve_60s": tempo_curve,
        "segment_boundaries": segs,
        "notes": ("Downbeats from the beat_this neural tracker. " if use_nn else "Downbeats are an approximation (bass/onset phase heuristic). ") + "Segment boundaries come from "
                 "timbre/chroma novelty and are candidates for track changes, not identified tracks.",
        "analysis_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(outdir, "analysis.json"), "w") as f:
        json.dump(res, f)
    if not quiet:
        print(json.dumps({k: v for k, v in res.items() if k not in ("beats", "downbeats", "local_bpm")}, indent=1))
    return res


# ----------------------------------------------------------------- slice / warp
def fade(x, sr, ms=30):
    n = min(int(sr * ms / 1000), len(x) // 2)
    if n > 0:
        r = np.linspace(0, 1, n)[:, None]
        x[:n] *= r
        x[-n:] *= r[::-1]
    return x


def write_clip(x, sr, path, fmt):
    if fmt == "wav":
        sf.write(path, x, sr, subtype="PCM_16")
    else:
        tmp = path + ".tmp.wav"
        sf.write(tmp, x, sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-c:a", "libmp3lame", "-b:a", "192k", path],
                       check=True, timeout=300)
        os.remove(tmp)


def rubberband(inp, outp, ratio, semitones=0.0):
    cmd = ["rubberband", "-3", "-q", "-t", "%.6f" % ratio]
    if semitones:
        cmd += ["-p", "%.3f" % semitones]
    cmd += [inp, outp]
    subprocess.run(cmd, check=True, timeout=600, stderr=subprocess.DEVNULL)


def get_analysis(path, outdir, reuse=True, bpm_hint=None, octave=None):
    bpm_hint, octave = resolve_hint(path, bpm_hint, octave)
    p = os.path.join(outdir, "analysis.json")
    if reuse and os.path.exists(p) and os.path.getmtime(p) >= os.path.getmtime(path):
        with open(p) as f:
            cached = json.load(f)
        if cached.get("bpm_hint") == bpm_hint and cached.get("octave") == octave and "tracker" in cached:
            return cached
    return analyze(path, outdir, quiet=True, bpm_hint=bpm_hint, octave=octave)


def clip_plan(an, bars, irregular_tol=0.12):
    """N-bar clips between true downbeats. original_bpm is derived from the clip's own length
    (bars*4 beats / duration), so the warp lands every clip on exactly N bars at the target tempo.
    Clips whose individual bar lengths deviate > irregular_tol from the clip median (tempo ramp, missed
    downbeat, section join) are skipped and counted."""
    db = np.array(an["downbeats"])
    plan, skipped = [], 0
    for i in range(0, len(db) - bars, bars):
        seg = db[i:i + bars + 1]
        s, e = float(seg[0]), float(seg[-1])
        if e - s < 1:
            continue
        bl = np.diff(seg)
        if np.max(np.abs(bl / np.median(bl) - 1)) > irregular_tol:
            skipped += 1
            continue
        plan.append((s, e, bars * 4 * 60.0 / (e - s)))
    return plan, skipped


def do_slice(path, bars=8, outdir=None, fmt="wav", reuse=True, an=None, bpm_hint=None, octave=None):
    outdir = outdir_for(path, outdir)
    an = an or get_analysis(path, outdir, reuse, bpm_hint, octave)
    wav = decode_wav(path, workdir=outdir)
    info = sf.info(wav)
    sr = info.samplerate
    cdir = os.path.join(outdir, "clips_raw")
    os.makedirs(cdir, exist_ok=True)
    clips = []
    plan, skipped = clip_plan(an, bars)
    for k, (s, e, bpm) in enumerate(plan):
        x, _ = sf.read(wav, start=int(s * sr), stop=int(e * sr), always_2d=True, dtype="float32")
        x = fade(x, sr)
        name = "%s_%03d_%.0fs.%s" % (mixname(path).replace(" ", "_"), k, s, fmt)
        write_clip(x, sr, os.path.join(cdir, name), fmt)
        clips.append({"clip": name, "src_start": round(s, 3), "src_end": round(e, 3), "bars": bars,
                      "original_bpm": round(bpm, 2)})
    with open(os.path.join(outdir, "slice_manifest.json"), "w") as f:
        json.dump({"source": os.path.abspath(path), "bars": bars, "clips": clips}, f, indent=1)
    print("sliced %d clips (%d irregular skipped) -> %s" % (len(clips), skipped, cdir))
    return clips, wav, sr


def fold_to_target(bpm, target):
    f = 1.0
    while bpm * f > target * 1.4143: f /= 2
    while bpm * f < target / 1.4143: f *= 2
    return bpm * f, f


def do_warp(clip, bpm, src_bpm=None, semitones=0.0, out=None):
    """Warp one clip file to target BPM. src_bpm default: librosa estimate on the clip itself."""
    if src_bpm is None:
        y = load_mono(clip)
        t, _ = librosa.beat.beat_track(y=y, sr=SR_A, start_bpm=bpm, tightness=100)
        src_bpm = float(np.atleast_1d(t)[0])
    eff, f = fold_to_target(src_bpm, bpm)
    ratio = eff / bpm  # time ratio: >1 means output longer (slower)
    out = out or os.path.splitext(clip)[0] + "_%dbpm%s.wav" % (round(bpm), ("_%+dst" % semitones) if semitones else "")
    wavin = clip
    tmp = None
    if not clip.lower().endswith(".wav"):
        tmp = tempfile.mktemp(suffix=".wav"); subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", clip, tmp], check=True)
        wavin = tmp
    rubberband(wavin, out, ratio, semitones)
    if tmp: os.remove(tmp)
    print("%s: %.2f bpm (x%.2f fold) -> %.2f, time ratio %.4f -> %s" % (os.path.basename(clip), src_bpm, f, bpm, ratio, out))
    return out, eff, ratio


def do_pack(path, bpm, bars=8, outdir=None, fmt="mp3", semitones=0.0, reuse=True, bpm_hint=None, octave=None):
    outdir = outdir_for(path, outdir)
    an = get_analysis(path, outdir, reuse, bpm_hint, octave)
    wav = decode_wav(path, workdir=outdir)
    sr = sf.info(wav).samplerate
    pdir = os.path.join(outdir, "pack_%dbpm_%dbars" % (round(bpm), bars))
    os.makedirs(pdir, exist_ok=True)
    plan, skipped = clip_plan(an, bars)
    manifest = {"tracker": an.get("tracker"), "bpm_hint": an.get("bpm_hint"), "octave": an.get("octave"), "irregular_clips_skipped": skipped, "source": os.path.abspath(path), "target_bpm": bpm, "bars": bars, "semitones": semitones,
                "global_median_bpm": an["median_local_bpm"], "clips": []}
    t0 = time.time()
    for k, (s, e, lb) in enumerate(plan):
        x, _ = sf.read(wav, start=int(s * sr), stop=int(e * sr), always_2d=True, dtype="float32")
        x = fade(x, sr)
        # lb is derived from the clip's own N downbeat-to-downbeat span, so no octave fold here: keeps every
        # clip exactly N bars long at the target tempo (heavy stretches are flagged instead).
        eff, f = lb, 1.0
        ratio = eff / bpm
        base = "%s_%03d_%.0fs" % (mixname(path).replace(" ", "_"), k, s)
        with tempfile.TemporaryDirectory() as td:
            a, b = os.path.join(td, "a.wav"), os.path.join(td, "b.wav")
            sf.write(a, x, sr, subtype="PCM_16")
            rubberband(a, b, ratio, semitones)
            y, sr2 = sf.read(b, always_2d=True, dtype="float32")
            name = base + "_%dbpm.%s" % (round(bpm), fmt)
            write_clip(y, sr2, os.path.join(pdir, name), fmt)
        manifest["clips"].append({"clip": name, "src_start": round(s, 3), "src_end": round(e, 3), "bars": bars,
                                  "original_bpm": round(lb, 2), "octave_fold": f, "target_bpm": bpm,
                                  "time_ratio": round(ratio, 4), "heavy_stretch": bool(abs(ratio - 1) > 0.25), "out_duration_s": round(len(y) / sr2, 3)})
        if k % 10 == 0:
            log("pack %d/%d (%.0fs)" % (k + 1, len(plan), time.time() - t0))
    with open(os.path.join(pdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("packed %d clips (%d irregular skipped) -> %s" % (len(manifest["clips"]), skipped, pdir))
    return manifest


# ----------------------------------------------------------------- QA / eval
def _clip_metrics(path, target_bpm, sr=22050):
    """Independent checks on a packed clip (which should be N bars at target_bpm, starting on a downbeat)."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    hop = 256
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    # (a) octave check: free tempo estimate (weak prior) vs the target
    t = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=oenv, sr=sr, hop_length=hop, start_bpm=target_bpm,
                                                  std_bpm=1.5))[0])
    r = t / target_bpm
    if abs(r - 1) < 0.06: oct_ = "ok"
    elif abs(r - 2) < 0.12 or abs(r - 4) < 0.25: oct_ = "double"
    elif abs(r - 0.5) < 0.06 or abs(r - 0.25) < 0.03: oct_ = "half"
    else: oct_ = "other"
    # (b) grid alignment: energy of beat-comb at offsets in +-half a beat -> offset of the clip start vs the grid
    fps = sr / hop
    period = 60.0 / target_bpm * fps
    n = len(oenv)
    offs = np.arange(-period / 2, period / 2, 1.0)
    sc = []
    for o in offs:
        idx = np.round(np.arange(o, n, period)).astype(int)
        idx = idx[(idx >= 0) & (idx < n)]
        sc.append(oenv[idx].mean())
    off_s = float(offs[int(np.argmax(sc))] / fps)
    # (c) downbeat phase: low-band (kick) flux at each beat, which of 4 phases is strongest (0 = clip start)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)) ** 2
    low = S[librosa.fft_frequencies(sr=sr, n_fft=2048) < 150].sum(axis=0)
    low = np.maximum(np.diff(low, prepend=low[0]), 0)
    bi = np.round(np.arange(0, n, period)).astype(int)
    bi = bi[bi < n - 2]
    st = np.array([low[max(0, i - 2):i + 4].max() for i in bi])
    ph = [st[p::4].sum() for p in range(4)]
    strongest = int(np.argmax(ph))
    return {"est_bpm": round(t, 1), "octave": oct_, "grid_offset_ms": round(off_s * 1000, 1), "bass_phase": strongest,
            "bass_phase_dominance": round(float(max(ph) / (np.mean(ph) + 1e-9)), 2), "dur_s": round(len(y) / sr, 3)}


def do_eval(pack_dir, n=20, out=None):
    with open(os.path.join(pack_dir, "manifest.json")) as f:
        man = json.load(f)
    clips = man["clips"]
    idx = np.unique(np.linspace(0, len(clips) - 1, min(n, len(clips))).round().astype(int))
    res = []
    for i in idx:
        c = clips[i]
        m = _clip_metrics(os.path.join(pack_dir, c["clip"]), man["target_bpm"])
        m["clip"] = c["clip"]; m["time_ratio"] = c["time_ratio"]
        res.append(m)
    durs = np.array([c["out_duration_s"] for c in clips])
    ratios = np.array([c["time_ratio"] for c in clips])
    exp = man["bars"] * 4 * 60.0 / man["target_bpm"]
    ph0 = [r["bass_phase"] == 0 for r in res]
    summ = {
        "pack": pack_dir, "tracker": man.get("tracker", "librosa+bass_heuristic(old)"), "clips": len(clips),
        "sampled": len(res),
        "octave_errors_in_sample": int(sum(r["octave"] != "ok" for r in res)),
        "octave_breakdown": {k: int(sum(r["octave"] == k for r in res)) for k in ("ok", "double", "half", "other")},
        "expected_len_s": round(exp, 3),
        "len_within_2pct_of_expected_all_clips": round(float(np.mean(np.abs(durs / exp - 1) < 0.02)), 3),
        "len_min_med_max_s": [round(float(durs.min()), 2), round(float(np.median(durs)), 2), round(float(durs.max()), 2)],
        "len_cv": round(float(durs.std() / durs.mean()), 4),
        "time_ratio_min_med_max": [round(float(ratios.min()), 2), round(float(np.median(ratios)), 2), round(float(ratios.max()), 2)],
        "share_stretch_over_25pct": round(float(np.mean(np.abs(ratios - 1) > 0.25)), 3),
        "grid_offset_median_abs_ms": round(float(np.median([abs(r["grid_offset_ms"]) for r in res])), 1),
        "grid_offset_within_40ms": round(float(np.mean([abs(r["grid_offset_ms"]) <= 40 for r in res])), 2),
        "bass_strongest_on_beat1_share": round(float(np.mean(ph0)), 2),
        "bass_phase_hist": [int(sum(r["bass_phase"] == p for r in res)) for p in range(4)],
    }
    out = out or os.path.join(pack_dir, "eval.json")
    with open(out, "w") as f:
        json.dump({"summary": summ, "sample": res}, f, indent=1)
    print(json.dumps(summ, indent=1))
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("analyze"); a.add_argument("audio"); a.add_argument("--tracker", default="auto", choices=["auto", "beat_this", "librosa"]); a.add_argument("--out"); a.add_argument("--start-bpm", type=float, default=140); a.add_argument("--chunk", type=float, default=40.0)
    s = sp.add_parser("slice"); s.add_argument("audio"); s.add_argument("--bars", type=int, default=8); s.add_argument("--out"); s.add_argument("--format", default="wav", choices=["wav", "mp3"])
    w = sp.add_parser("warp"); w.add_argument("clip"); w.add_argument("--bpm", type=float, required=True); w.add_argument("--src-bpm", type=float); w.add_argument("--semitones", type=float, default=0.0); w.add_argument("--out")
    p = sp.add_parser("pack"); p.add_argument("audio"); p.add_argument("--bpm", type=float, required=True); p.add_argument("--bars", type=int, default=8); p.add_argument("--out"); p.add_argument("--semitones", type=float, default=0.0); p.add_argument("--format", default="mp3", choices=["wav", "mp3"])
    for q in (a, s, p):
        q.add_argument("--bpm-hint", type=float, help="expected mix tempo (BPM); also read from overrides.json")
        q.add_argument("--octave", choices=["fold"], help="with --bpm-hint: pin tempo to 0.75x-1.5x of the hint (fixes half/double-time)")
    e = sp.add_parser("eval"); e.add_argument("pack_dir"); e.add_argument("-n", type=int, default=20); e.add_argument("--out")
    args = ap.parse_args()
    if args.cmd == "analyze": analyze(args.audio, args.out, args.start_bpm, chunk_s=args.chunk, bpm_hint=args.bpm_hint, octave=args.octave, tracker=args.tracker)
    elif args.cmd == "slice": do_slice(args.audio, args.bars, args.out, args.format, bpm_hint=args.bpm_hint, octave=args.octave)
    elif args.cmd == "warp": do_warp(args.clip, args.bpm, args.src_bpm, args.semitones, args.out)
    elif args.cmd == "pack": do_pack(args.audio, args.bpm, args.bars, args.out, args.format, args.semitones, bpm_hint=args.bpm_hint, octave=args.octave)
    elif args.cmd == "eval": do_eval(args.pack_dir, args.n, args.out)


if __name__ == "__main__":
    main()
