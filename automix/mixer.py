"""Plan przejść i składanie mixu."""
import bisect
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from . import audio as au
from .analysis import BEATS_PER_BAR, PHRASE_BEATS, analyze, band_energies, onset_envelopes
from .audio import SR

BASS_SPLIT_HZ = 150.0
TARGET_RMS_DB = -12.0
CEILING = 10 ** (-1.0 / 20)  # -1 dBFS
SWAP_RAMP = 0.005            # s, krótka rampa przy wymianie basu


@dataclass
class Track:
    path: str
    audio: np.ndarray            # po zmianie tempa
    ana: object                  # Analysis po zmianie tempa
    orig: object                 # Analysis oryginału
    ratio: float                 # mnożnik tempa
    warnings: list = field(default_factory=list)

    @property
    def name(self):
        return os.path.basename(self.path)

    @property
    def dur(self):
        return len(self.audio) / SR


def prepare_track(path, target_bpm, bpm_range=(88.0, 176.0), log=print):
    raw = au.load(path)
    orig = analyze(raw, bpm_range=bpm_range)
    ratio = target_bpm / orig.bpm
    log(f"  {os.path.basename(path)}: {orig.bpm:.2f} BPM → {target_bpm:.2f} "
        f"({(ratio - 1) * 100:+.1f}%)")
    # ściszenie przed zmianą tempa – zapas, żeby Rubber Band nie przesterował
    # (głośność i tak wyrównujemy przy składaniu)
    stretched = au.stretch(raw * 0.5, ratio)
    # Rubber Band zachowuje czas liniowo (t' = t / ratio), więc siatkę
    # przeliczamy z oryginału i tylko doprecyzowujemy – bez ponownego szukania,
    # które mogłoby złapać „i" zamiast bitu.
    ana = analyze(stretched, structure=False, grid=(orig.phi / ratio, orig.period / ratio))
    ana.downbeat, ana.phrase = orig.downbeat, orig.phrase
    ana.downbeat_conf, ana.phrase_conf = orig.downbeat_conf, orig.phrase_conf
    t = Track(path, stretched, ana, orig, ratio)
    shift_ms = (ana.phi - orig.phi / ratio) * 1000
    if abs(shift_ms) > 10:
        t.warnings.append(f"siatka po zmianie tempa przesunięta o {shift_ms:.1f} ms")

    if abs(ratio - 1) > 0.08:
        t.warnings.append(f"duża zmiana tempa ({(ratio - 1) * 100:+.1f}%) – może być słychać")
    if not np.isnan(orig.grid_ms) and orig.grid_ms > 6:
        t.warnings.append(f"nierówne tempo (rozrzut {orig.grid_ms:.1f} ms)")
    if orig.downbeat_conf < 1.05:
        t.warnings.append("niepewna „jedynka” taktu")
    if orig.phrase_conf < 1.05:
        t.warnings.append("niepewny początek frazy")
    return t


# ---------------------------------------------------------------- plan

@dataclass
class Transition:
    a: int
    b: int
    out_beat: int   # bit w A, od którego zaczyna się przejście (początek frazy)
    in_beat: int    # bit w B, który gra równo z out_beat (początek frazy)
    beats: int      # długość przejścia w bitach
    mix_start: float = 0.0
    lag_ms: float = float("nan")


def _first_phrase_at_or_after(ana, beat):
    starts = ana.phrase_starts()
    ok = starts[starts >= beat]
    return int(ok[0]) if len(ok) else None


def plan(tracks, bars=16):
    """Wybiera punkty przejść: wyjście z A na początku frazy w jego końcówce,
    wejście B od początku frazy w intro. Przejście trwa `bars` taktów."""
    want = bars * BEATS_PER_BAR
    trans = []
    for i in range(len(tracks) - 1):
        A, B = tracks[i].ana, tracks[i + 1].ana
        k = _first_phrase_at_or_after(B, max(0, B.first_beat - 4))
        if k is None:
            raise ValueError(f"Nie znaleziono początku frazy w {tracks[i + 1].name}")
        min_j = A.first_beat if i == 0 else trans[-1].in_beat + trans[-1].beats
        L = want
        j = None
        while L >= 16:
            starts = A.phrase_starts()
            ok = starts[(starts >= min_j) & (starts + L <= A.last_beat + 1)]
            if len(ok) and k + L <= B.last_beat + 1:
                j = int(ok[-1])
                break
            L //= 2
        if j is None:
            raise ValueError(f"Utwór {tracks[i].name} jest za krótki na przejście")
        trans.append(Transition(i, i + 1, j, k, L))
    return trans


# ---------------------------------------------------------------- render

def _ramp(t0, t1, up, n=64):
    x = np.linspace(0.0, 1.0, n)
    g = np.sin(x * np.pi / 2) if up else np.cos(x * np.pi / 2)
    return list(zip(t0 + (t1 - t0) * x, g))


def _loudness_gain(audio):
    mono = audio.mean(axis=1)
    blk = SR // 2
    n = len(mono) // blk
    if n < 2:
        return 1.0
    r = np.sqrt((mono[: n * blk].reshape(n, blk) ** 2).mean(axis=1))
    loud = r[r >= np.median(r)]
    rms = np.sqrt((loud ** 2).mean()) + 1e-9
    return float(10 ** (TARGET_RMS_DB / 20) / rms)


def _limit(x):
    look = int(0.01 * SR)
    peak = np.abs(x).max(axis=1)
    g = np.minimum(1.0, CEILING / np.maximum(peak, 1e-9))
    g = minimum_filter1d(g, 2 * look + 1)
    g = uniform_filter1d(g, look)
    x = x * g[:, None]
    return np.clip(x, -CEILING, CEILING)


def _layout(tracks, trans):
    """Przesunięcia utworów na osi mixu i zakresy grania (czas utworu)."""
    n = len(tracks)
    offs = [0.0] * n
    start = [0.0] * n
    end = [t.dur for t in tracks]
    nz = np.nonzero(np.abs(tracks[0].audio).max(axis=1) > 1e-4)[0]
    start[0] = nz[0] / SR if len(nz) else 0.0
    offs[0] = -start[0]
    for tr in trans:
        A, B = tracks[tr.a].ana, tracks[tr.b].ana
        offs[tr.b] = offs[tr.a] + float(A.t(tr.out_beat)) - float(B.t(tr.in_beat))
        start[tr.b] = float(B.t(tr.in_beat))
        end[tr.a] = float(A.t(tr.out_beat + tr.beats))
        tr.mix_start = offs[tr.a] + float(A.t(tr.out_beat))
    return offs, start, end


def _envelopes(tracks, trans, start, end):
    hi = [[] for _ in tracks]
    lo = [[] for _ in tracks]
    for i in range(len(tracks)):
        tin = next((t for t in trans if t.b == i), None)
        tout = next((t for t in trans if t.a == i), None)
        ana = tracks[i].ana
        if tin:
            mid = float(ana.t(tin.in_beat + tin.beats // 2))
            hi[i] += _ramp(start[i], mid, True)
            lo[i] += [(start[i], 0.0), (mid - SWAP_RAMP, 0.0), (mid + SWAP_RAMP, 1.0)]
        else:
            hi[i] += [(start[i], 1.0)]
            lo[i] += [(start[i], 1.0)]
        if tout:
            mid = float(ana.t(tout.out_beat + tout.beats // 2))
            hi[i] += [(mid, 1.0)] + _ramp(mid, end[i], False)
            lo[i] += [(mid - SWAP_RAMP, 1.0), (mid + SWAP_RAMP, 0.0), (end[i], 0.0)]
        else:
            fade = min(0.05, end[i] - start[i])
            hi[i] += [(end[i] - fade, 1.0), (end[i], 0.0)]
            lo[i] += [(end[i] - fade, 1.0), (end[i], 0.0)]
    return hi, lo


def render(tracks, trans, log=print):
    offs, start, end = _layout(tracks, trans)
    hi_env, lo_env = _envelopes(tracks, trans, start, end)
    total = max(offs[i] + end[i] for i in range(len(tracks)))
    out = np.zeros((int(np.ceil(total * SR)) + 1, 2), np.float32)
    sos = butter(4, BASS_SPLIT_HZ, btype="low", fs=SR, output="sos")
    placed = []
    for i, tr in enumerate(tracks):
        s0, s1 = int(round(start[i] * SR)), int(round(end[i] * SR))
        s1 = min(s1, len(tr.audio))
        seg = tr.audio[s0:s1] * _loudness_gain(tr.audio)
        low = sosfiltfilt(sos, seg, axis=0).astype(np.float32)
        high = seg - low  # filtr zerofazowy: low + high = oryginał
        ts = (s0 + np.arange(s1 - s0)) / SR
        hx, hy = zip(*hi_env[i])
        lx, ly = zip(*lo_env[i])
        gh = np.interp(ts, hx, hy).astype(np.float32)
        gl = np.interp(ts, lx, ly).astype(np.float32)
        m0 = int(round((offs[i] + start[i]) * SR))
        m0c = max(m0, 0)
        cut = m0c - m0
        n = min(len(seg) - cut, len(out) - m0c)
        out[m0c:m0c + n] += (high[cut:cut + n] * gh[cut:cut + n, None]
                             + low[cut:cut + n] * gl[cut:cut + n, None])
        placed.append((m0c, seg[cut:cut + n]))
    for tr in trans:
        tr.lag_ms = _check_alignment(placed[tr.a], placed[tr.b], tr, tracks)
    return _limit(out), offs, start, end


def _check_alignment(pa, pb, tr, tracks):
    """Niezależna kontrola: korelacja nowości obu utworów w miejscu przejścia.

    Zwraca przesunięcie B względem A w ms (0 = idealnie równo)."""
    period = tracks[tr.a].ana.period
    m0 = int(round(tr.mix_start * SR))
    m1 = m0 + int(tr.beats * period * SR)

    def cut(p):
        start, seg = p
        a, b = m0 - start, m1 - start
        a, b = max(a, 0), min(b, len(seg))
        return seg[a:b].mean(axis=1)

    xa, xb = cut(pa), cut(pb)
    n = min(len(xa), len(xb))
    if n < SR:
        return float("nan")
    hop = 128
    fps = SR / hop
    envs = []
    for x in (xa[:n], xb[:n]):
        E, low_mask = band_energies(x, hop=hop)
        full, low = onset_envelopes(E, low_mask)
        envs.append(full + 2 * low)
    ea, eb = envs
    m = int(0.06 * fps)
    lags = np.arange(-m, m + 1)
    c = np.array([np.dot(ea[max(0, -l):len(ea) - max(0, l)], eb[max(0, l):len(eb) - max(0, -l)])
                  for l in lags])
    i = int(np.argmax(c))
    off = 0.0
    if 0 < i < len(c) - 1:
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        if den < 0:
            off = 0.5 * (c[i - 1] - c[i + 1]) / den
    return float((lags[i] + off) / fps * 1000)


def render_clicks(tracks, offs, start, end, length):
    """Ścieżka metronomu: zwykły bit, „jedynka" (wyżej), początek frazy (najwyżej)."""
    clicks = np.zeros(length, np.float32)
    dur = int(0.025 * SR)
    tt = np.arange(dur) / SR
    shapes = {f: (np.sin(2 * np.pi * f * tt) * np.exp(-tt * 180)).astype(np.float32)
              for f in (1000, 1600, 2400)}
    done = []  # posortowane czasy już dodanych kliknięć
    for i, tr in enumerate(tracks):
        a = tr.ana
        for n in range(a.n_beats):
            t = float(a.t(n))
            if t < start[i] or t >= end[i]:
                continue
            mt = offs[i] + t
            j = bisect.bisect_left(done, mt)
            if (j < len(done) and done[j] - mt < 0.03) or (j > 0 and mt - done[j - 1] < 0.03):
                continue
            done.insert(j, mt)
            f = 2400 if (n - a.phrase) % PHRASE_BEATS == 0 else (
                1600 if (n - a.downbeat) % BEATS_PER_BAR == 0 else 1000)
            s = int(round(mt * SR))
            e = min(length, s + dur)
            if s >= 0:
                clicks[s:e] += 0.35 * shapes[f][: e - s]
    return clicks
