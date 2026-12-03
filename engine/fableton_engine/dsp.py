"""DSP building blocks: decode and write audio, filters, fades, FX (reverb, throws, crush, varispeed), limiter and checks."""
from __future__ import annotations

import subprocess
from functools import lru_cache

import numpy as np
from scipy import signal

SR = 44100


# ---------- io ----------
def load(path: str, start: float | None = None, dur: float | None = None, sr: int = SR) -> np.ndarray:
    """Decode any audio file to float32 stereo (n, 2) at `sr` via ffmpeg."""
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{max(0.0, start):.6f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.6f}"]
    cmd += ["-i", path, "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def save_wav(path: str, x: np.ndarray, sr: int = SR, codec: str = "pcm_f32le") -> None:
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-",
                          "-c:a", codec, path], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(x, dtype=np.float32).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg failed writing {path}")


def db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def gain(dbv: float) -> float:
    return float(10 ** (dbv / 20))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


# ---------- filters ----------
@lru_cache(maxsize=256)
def _sos(kind: str, freq: float, order: int = 4) -> np.ndarray:
    return signal.butter(order, freq, btype=kind, fs=SR, output="sos")


def hpf(x: np.ndarray, freq: float, order: int = 4) -> np.ndarray:
    return signal.sosfilt(_sos("highpass", float(freq), order), x, axis=0).astype(np.float32)


def lpf(x: np.ndarray, freq: float, order: int = 4) -> np.ndarray:
    return signal.sosfilt(_sos("lowpass", float(freq), order), x, axis=0).astype(np.float32)


def fades(x: np.ndarray, fin: float = 0.003, fout: float = 0.015) -> np.ndarray:
    """3 ms raised-cosine fade-in, 10-20 ms fade-out: every chop slice gets these."""
    x = x.copy()
    n = len(x)
    a = min(n // 2, int(fin * SR))
    b = min(n // 2, int(fout * SR))
    if a > 0:
        x[:a] *= (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a)))[:, None]
    if b > 0:
        x[-b:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, b)))[:, None]
    return x


def sweep_hpf(x: np.ndarray, f0: float, f1: float, bank: int = 28) -> np.ndarray:
    """Exponential high-pass sweep f0->f1 across x by crossfading a bank of fixed filters (no zipper)."""
    freqs = np.geomspace(f0, f1, bank)
    n = len(x)
    pos = np.linspace(0, bank - 1, n)
    out = np.zeros_like(x)
    for i, f in enumerate(freqs):
        w = np.clip(1 - np.abs(pos - i), 0, 1)
        if w.max() == 0:
            continue
        lo, hi = np.nonzero(w)[0][[0, -1]]
        pad = min(lo, int(0.25 * SR))  # pre-roll so the filter state is settled
        seg = hpf(x[lo - pad:hi + 1], f, order=2)[pad:]
        out[lo:hi + 1] += seg * w[lo:hi + 1, None]
    return out


# ---------- FX ----------
def bitcrush(x: np.ndarray, bits: int = 8, down: int = 4) -> np.ndarray:
    """Peak-normalised crush (no quantisation holes in quiet passages), darkened above 8 kHz."""
    pk = float(np.abs(x).max()) or 1.0
    held = np.repeat(x[::down], down, axis=0)[: len(x)] / pk
    q = 2 ** (bits - 1)
    return lpf((np.round(held * q) / q * pk).astype(np.float32), 8000, 2)


def peq(x: np.ndarray, f0: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    """RBJ peaking EQ along axis 0."""
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f0 / SR
    al = np.sin(w) / (2 * q)
    b = np.array([1 + al * A, -2 * np.cos(w), 1 - al * A])
    a = np.array([1 + al / A, -2 * np.cos(w), 1 - al / A])
    return signal.lfilter(b / a[0], a / a[0], x, axis=0).astype(np.float32)


def reverb(x: np.ndarray, decay: float = 1.4, wet_hp: float = 300, wet_lp: float = 6000, seed: int = 3) -> np.ndarray:
    """Wet-only plate-ish tail: x convolved with decaying stereo noise (band-limited)."""
    rng = np.random.default_rng(seed)
    n = int(decay * 1.5 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)).astype(np.float32) * np.exp(-6.9 * t / decay)[:, None].astype(np.float32)
    ir = lpf(hpf(ir, wet_hp, 2), wet_lp, 2)
    ir /= np.sqrt((ir ** 2).sum(0, keepdims=True)) + 1e-9
    y = np.stack([signal.fftconvolve(x[:, c], ir[:, c]) for c in range(2)], 1)
    return y.astype(np.float32)


def varispeed(x: np.ndarray, cents: float) -> np.ndarray:
    """Resample so pitch moves by `cents` (and length by the same tiny ratio): for retuning short chops."""
    r = 2 ** (cents / 1200)
    idx = np.arange(0, len(x) - 1, r)
    return np.stack([np.interp(idx, np.arange(len(x)), x[:, c]) for c in range(2)], 1).astype(np.float32)


def noise_riser(n: int, seed: int = 7) -> np.ndarray:
    """White noise, band rising 400 Hz -> 9 kHz, level rising -30 dB -> 0 (caller scales)."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, 2)).astype(np.float32) * 0.25
    w = sweep_hpf(w, 400, 9000, bank=20)
    env = np.geomspace(gain(-30), 1.0, n).astype(np.float32)
    return w * env[:, None]


def delay_throw(x: np.ndarray, beat: float, repeats: int = 5, fb: float = 0.55, frac: float = 0.75) -> np.ndarray:
    """Dotted-eighth (frac=0.75 beat) feedback echo tail of x; repeats get darker and thinner."""
    d = int(beat * frac * SR)
    out = np.zeros((len(x) + d * repeats, 2), dtype=np.float32)
    out[: len(x)] += x
    tap = x
    for r in range(1, repeats + 1):
        tap = lpf(hpf(tap, 350, 2), 5000 - 600 * r, 2) * fb
        if r % 2:  # ping-pong
            tap = tap[:, ::-1]
        out[r * d: r * d + len(tap)] += tap
    return out


def echoes_only(x: np.ndarray, beat: float, **kw) -> np.ndarray:
    """delay_throw minus the dry signal: just the repeats, positioned relative to the dry start."""
    y = delay_throw(x, beat, **kw)
    y[: len(x)] -= x
    return y


def octave_down(x: np.ndarray) -> np.ndarray:
    import librosa  # slow import, only when needed

    y = np.stack([librosa.effects.pitch_shift(x[:, c], sr=SR, n_steps=-12) for c in range(2)], axis=1)
    return y.astype(np.float32)


def pump(n: int, beat: float, depth_db: float = 4.0, tau: float = 0.18) -> np.ndarray:
    """Per-beat gain dip that recovers over the beat: a sidechain-style pump envelope."""
    t = np.arange(n) / SR
    ph = (t % beat) / beat
    dip = 1 - (1 - gain(-depth_db)) * np.exp(-ph / tau)
    return dip.astype(np.float32)


# ---------- splices ----------
def eq_power_xfade(a: np.ndarray, b: np.ndarray, ms: float = 50.0) -> np.ndarray:
    """Join a then b with an equal-power crossfade of `ms` (>= 30-50 ms) centred on the seam."""
    n = int(ms / 1000 * SR)
    t = np.linspace(0, np.pi / 2, n)
    fo, fi = np.cos(t)[:, None], np.sin(t)[:, None]
    mid = a[-n:] * fo + b[:n] * fi
    return np.concatenate([a[:-n], mid, b[n:]]).astype(np.float32)


# ---------- checks ----------
def true_peak_db(x: np.ndarray) -> float:
    """4x oversampled peak, block-wise to bound memory."""
    peak = 0.0
    blk = SR * 30
    for i in range(0, len(x), blk):
        seg = x[max(0, i - 64): i + blk + 64]
        up = signal.resample_poly(seg, 4, 1, axis=0)
        peak = max(peak, float(np.abs(up).max()))
    return db(peak)


def limiter(x: np.ndarray, ceiling_db: float = -1.2, look: float = 0.005, release: float = 0.12) -> np.ndarray:
    """Look-ahead peak limiter on 4x-oversampled peaks (true-peak aware enough for -1 dBTP)."""
    ceil = gain(ceiling_db)
    blk = SR * 30
    pk = np.empty(len(x), dtype=np.float32)
    for i in range(0, len(x), blk):
        seg = x[i: i + blk]
        up = np.abs(signal.resample_poly(seg, 4, 1, axis=0)).max(1)
        pk[i: i + len(seg)] = up.reshape(-1, 4)[: len(seg)].max(1) if len(up) >= 4 * len(seg) else \
            np.pad(up, (0, 4 * len(seg) - len(up))).reshape(-1, 4).max(1)
    need = np.minimum(1.0, ceil / np.maximum(pk, 1e-9))
    la = int(look * SR)
    # min over the look-ahead window so gain is down before the peak arrives
    from scipy.ndimage import minimum_filter1d

    g = minimum_filter1d(need, size=2 * la + 1, origin=0)
    # release smoothing on 32-sample blocks (attack instant), then back to samples
    B = 32
    nb = int(np.ceil(len(g) / B))
    gb = np.pad(g, (0, nb * B - len(g)), constant_values=1.0).reshape(nb, B).min(1)
    rel = np.exp(-B / (release * SR))
    sm = np.empty_like(gb)
    cur = 1.0
    for i in range(nb):
        v = gb[i]
        cur = v if v < cur else v + (cur - v) * rel
        sm[i] = cur
    out = np.interp(np.arange(len(g)), np.arange(nb) * B + B / 2, sm).astype(np.float32)
    k = np.ones(la) / la
    out = np.minimum(np.convolve(out, k, mode="same"), g)
    return (x * out[:, None]).astype(np.float32)


def rms_curve(x: np.ndarray, win: float = 0.02, hop: float = 0.005) -> np.ndarray:
    m = (x.mean(1) if x.ndim == 2 else x).astype(np.float64)
    w, h = int(round(win * SR)), int(round(hop * SR))
    cs = np.concatenate([[0.0], np.cumsum(m * m)])
    starts = np.arange(0, len(m) - w, h)
    return np.sqrt(np.maximum(cs[starts + w] - cs[starts], 0) / w + 1e-12).astype(np.float32)


def dropouts(x: np.ndarray, thr_db: float = 6.0, min_ms: float = 20, max_ms: float = 200) -> list[tuple[float, float, float]]:
    """Runs where the 20 ms RMS falls > thr_db under the median of the surrounding 1 s, lasting 20-200 ms."""
    from scipy.ndimage import median_filter

    hop = int(round(0.005 * SR)) / SR
    r = 20 * np.log10(rms_curve(x, 0.02, 0.005) + 1e-9)
    ctx = median_filter(r, size=int(1.0 / hop) | 1, mode="nearest")
    low = (r < ctx - thr_db) & (ctx > -45)
    out = []
    i = 0
    while i < len(low):
        if low[i]:
            j = i
            while j < len(low) and low[j]:
                j += 1
            dur = (j - i) * hop * 1000
            if min_ms <= dur <= max_ms:
                out.append((i * hop, dur, float((ctx[i:j] - r[i:j]).max())))
            i = j
        else:
            i += 1
    return out


def click_score(x: np.ndarray, t: float) -> float:
    """dB of the 2nd-difference energy in +-1.5 ms around t vs the 40 ms around it: >12 dB = audible pop."""
    i = int(t * SR)
    m = x.mean(1)
    d2 = np.abs(np.diff(m[max(0, i - 2000): i + 2000], 2))
    c = len(d2) // 2
    near = d2[c - 66: c + 66].max()
    ctx = np.median(d2) + 1e-9
    return db(near / ctx)
