"""From performance time (seconds) to written time: beats, bars, the key and a grid. Everything is estimated from the notes.

The beats follow the performance (dynamic programming over the note onsets), so a tempo that drifts stays on the grid.
Written time is counted in ticks, TPQ per quarter note: 12 holds both sixteenths (3) and eighth triplets (4).
"""
from __future__ import annotations

import numpy as np

TPQ = 12
FPS = 100
BPM_MIN, BPM_MAX, BPM_CENTRE = 45.0, 210.0, 110.0
TIGHT = 100.0               # how strongly the beats hold to the estimated tempo
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])     # Krumhansl-Kessler key profiles
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _envelope(on, w):
    x = np.zeros(int(on.max() * FPS) + FPS)
    np.add.at(x, np.round(on * FPS).astype(int), w)
    x = np.minimum(x, np.percentile(x[x > 0], 95))                # a huge chord counts as one strong onset
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    return np.convolve(x, k, "same")


def _tempo(env):
    n = len(env)
    lags = np.arange(int(60 * FPS / BPM_MAX), min(int(60 * FPS / BPM_MIN), n - 1) + 1)
    x = env - env.mean()
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = np.maximum(ac, 0) / np.arange(n, 0, -1)
    prior = np.exp(-0.5 * (np.log2(60 * FPS / lags / BPM_CENTRE) / 0.8) ** 2)
    return 60 * FPS / float(lags[np.argmax(ac[lags] * prior)])


def beat_times(on, w, end, bpm=None):
    """Onsets (s) with weights -> the times of the beats, covering [first onset, end] with a beat to spare on each side."""
    on, w = np.asarray(on, np.float64), np.asarray(w, np.float64)
    env = _envelope(on, w)
    if bpm is None:
        bpm = _tempo(env) if len(np.unique(np.round(on, 2))) >= 8 else 120.0
    per = 60 * FPS / bpm
    env = env / (env.std() + 1e-9)
    T = len(env)
    lo, hi = max(1, int(round(per / 2))), int(round(per * 2))
    tau = np.arange(lo, hi + 1)
    cost = TIGHT * np.log(tau / per) ** 2
    score, prev = env.copy(), np.full(T, -1)
    for t in range(lo, T):
        m = min(len(tau), t - lo + 1)
        s = score[t - tau[:m]] - cost[:m]
        k = int(np.argmax(s))
        if s[k] > 0:
            score[t] += s[k]
            prev[t] = t - tau[k]
    a = max(0, T - int(per) - FPS)
    t, beats = a + int(np.argmax(score[a:])), []
    while t >= 0:
        beats.append(t / FPS)
        t = prev[t]
    b = np.array(beats[::-1])
    p0 = float(np.median(np.diff(b[:9]))) if len(b) > 2 else 60 / bpm
    p1 = float(np.median(np.diff(b[-9:]))) if len(b) > 2 else 60 / bpm
    pre = int(np.ceil(max(0.0, b[0] - on.min()) / p0)) + 1
    post = int(np.ceil(max(0.0, end - b[-1]) / p1)) + 1
    return np.concatenate([b[0] - p0 * np.arange(pre, 0, -1), b, b[-1] + p1 * np.arange(1, post + 1)])


def to_beats(t, beats):
    return np.interp(t, beats, np.arange(len(beats)))


def downbeat(pos, w, per_bar):
    """Which beat (mod per_bar) starts the bars: the one that carries the most weight (bass notes and kicks weigh more). When the
    first beat played carries nearly as much (a bass on 1 and 3), the music is taken to start on the bar line."""
    k = np.round(pos)
    near = np.abs(pos - k) < 0.15
    if not near.any():
        return 0
    k = k[near].astype(int)
    got = np.bincount(k % per_bar, w[near], per_bar)
    first = int(k.min()) % per_bar
    return first if got[first] >= 0.85 * got.max() else int(np.argmax(got))


def quantize(on, off):
    """Onsets / ends in beats -> ticks. Every beat is sixteenths or, when its onsets clearly say so, eighth triplets."""
    on, off = np.asarray(on, np.float64), np.asarray(off, np.float64)
    beat = np.floor(on).astype(int)
    trip = set()
    for b in np.unique(beat):
        x = np.unique(np.round(on[beat == b] - b, 3))
        e4, e3 = (np.abs(x - np.round(x * g) / g).mean() for g in (4, 3))
        if len(x) >= 2 and e3 < 0.05 and e3 < 0.6 * e4:
            trip.add(int(b))

    def step(b):
        return 4 if b in trip else 3

    def snap(p):
        b = int(np.floor(p))
        s = step(b)
        return b * TPQ + int(round((p - b) * TPQ / s)) * s

    a = np.array([snap(p) for p in on], int)
    z = np.array([max(snap(q), t + step(t // TPQ)) for q, t in zip(off, a)], int)
    return a, z


def key_fifths(pitch, dur):
    """The key signature (-6 .. 6 fifths) whose major or relative minor key fits the pitch classes best."""
    h = np.bincount(np.asarray(pitch, int) % 12, dur, 12)
    if h.sum() <= 0 or np.ptp(h) == 0:
        return 0
    fits = []
    for tonic in range(12):
        for prof, rel in ((MAJOR, 0), (MINOR, 3)):
            fits.append((np.corrcoef(h, np.roll(prof, tonic))[0, 1], (tonic + rel) % 12))
    f = max(fits)[1] * 7 % 12
    return f if f <= 6 else f - 12
