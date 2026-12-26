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
MID_SPLIT_HZ = 800.0
HIMID_SPLIT_HZ = 4000.0
BANDS = ("low", "mid", "himid", "high")
LANES = ("gain",) + BANDS
TARGET_RMS_DB = -12.0
CEILING = 10 ** (-1.0 / 20)  # -1 dBFS
SWAP_RAMP = 0.005            # s, krótka rampa przy wymianie basu
GAIN_MAX = 1.5


@dataclass
class Track:
    path: str
    audio: np.ndarray            # po zmianie tempa
    ana: object                  # Analysis po zmianie tempa
    orig: object                 # Analysis oryginału
    ratio: float                 # mnożnik tempa
    warnings: list = field(default_factory=list)
    gain: float = 1.0                # głośność utworu w całym mixie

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
    out_beat: int   # bit w A, od którego zaczyna się wyjście
    in_beat: int    # bit w B, który gra równo z out_beat (początek wejścia)
    beats: int      # dłuższy z przedziałów, w bitach
    out_beats: int = 0  # długość wyjścia A; 0 = taka jak beats
    in_beats: int = 0   # długość wejścia B; 0 = taka jak beats
    mix_start: float = 0.0
    lag_ms: float = float("nan")   # zmierzone zgranie (B względem A, z korektą)
    nudge_ms: float = 0.0          # ręczna korekta: B (i dalsze utwory) później o tyle ms
    curves: dict = field(default_factory=dict)  # a/b → gain/low/mid/himid/high [[t,g], ...] t∈[0,1]

    def __post_init__(self):
        if self.out_beats <= 0:
            self.out_beats = int(self.beats)
        if self.in_beats <= 0:
            self.in_beats = int(self.beats)
        self.beats = max(int(self.out_beats), int(self.in_beats))


def span_beats(tr):
    return max(int(tr.out_beats), int(tr.in_beats))


def overlap_beats(tr):
    return max(1, min(int(tr.out_beats), int(tr.in_beats)))


def _fade_pts(t0, t1, up, n=9):
    xs = np.linspace(t0, t1, n)
    x = (xs - t0) / max(t1 - t0, 1e-9)
    g = np.sin(x * np.pi / 2) if up else np.cos(x * np.pi / 2)
    return [[float(t), float(v)] for t, v in zip(xs, g)]


def default_curves():
    """Krzywe jak dotychczasowy automix: B wchodzi bez basu, w połowie wymiana basu, A gaśnie."""
    hold1 = [[0.0, 1.0], [1.0, 1.0]]
    a_hi = [[0.0, 1.0]] + _fade_pts(0.5, 1.0, False)[1:]
    b_hi = _fade_pts(0.0, 0.5, True) + [[1.0, 1.0]]
    a_lo = [[0.0, 1.0], [0.5, 1.0], [0.5 + 1e-4, 0.0], [1.0, 0.0]]
    b_lo = [[0.0, 0.0], [0.5, 0.0], [0.5 + 1e-4, 1.0], [1.0, 1.0]]
    return {
        "a": {"gain": [p[:] for p in hold1], "low": a_lo,
              "mid": [p[:] for p in a_hi], "himid": [p[:] for p in a_hi], "high": [p[:] for p in a_hi]},
        "b": {"gain": [p[:] for p in hold1], "low": b_lo,
              "mid": [p[:] for p in b_hi], "himid": [p[:] for p in b_hi], "high": [p[:] for p in b_hi]},
    }


def sanitize_curve(pts):
    out = []
    for p in pts or []:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        t = float(np.clip(float(p[0]), 0.0, 1.0))
        g = float(np.clip(float(p[1]), 0.0, GAIN_MAX))
        out.append([t, g])
    out.sort(key=lambda x: x[0])
    if not out:
        return [[0.0, 1.0], [1.0, 1.0]]
    if out[0][0] > 0:
        out.insert(0, [0.0, out[0][1]])
    else:
        out[0][0] = 0.0
    if out[-1][0] < 1:
        out.append([1.0, out[-1][1]])
    else:
        out[-1][0] = 1.0
    return out


def ensure_curves(tr):
    base = default_curves()
    cur = tr.curves or {}
    out = {}
    for side in ("a", "b"):
        src = cur.get(side) or {}
        out[side] = {lane: sanitize_curve(src.get(lane) or base[side][lane]) for lane in LANES}
    tr.curves = out
    return tr.curves


def interp_curve(pts, u):
    pts = sanitize_curve(pts)
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    return np.interp(np.clip(u, 0.0, 1.0), xs, ys)


def waveform_peaks(audio, n=960):
    mono = np.max(np.abs(audio), axis=1) if audio.ndim == 2 else np.abs(audio)
    if len(mono) == 0:
        return [0.0] * n
    step = max(1, int(np.ceil(len(mono) / n)))
    n_use = int(np.ceil(len(mono) / step))
    pad = n_use * step - len(mono)
    if pad:
        mono = np.pad(mono, (0, pad))
    peaks = mono.reshape(n_use, step).max(axis=1)
    m = float(peaks.max()) + 1e-9
    return (peaks / m).astype(np.float32).tolist()


def split_bands(seg):
    """4 pasma komplementarne: low+mid+himid+high = oryginał."""
    sos_lo = butter(4, BASS_SPLIT_HZ, btype="low", fs=SR, output="sos")
    sos_mid = butter(4, MID_SPLIT_HZ, btype="low", fs=SR, output="sos")
    sos_hm = butter(4, HIMID_SPLIT_HZ, btype="low", fs=SR, output="sos")
    low = sosfiltfilt(sos_lo, seg, axis=0).astype(np.float32)
    rest = seg - low
    mid = sosfiltfilt(sos_mid, rest, axis=0).astype(np.float32)
    rest2 = rest - mid
    himid = sosfiltfilt(sos_hm, rest2, axis=0).astype(np.float32)
    high = (rest2 - himid).astype(np.float32)
    return {"low": low, "mid": mid, "himid": himid, "high": high}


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
        min_j = A.first_beat if i == 0 else trans[-1].in_beat + trans[-1].in_beats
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
        tr = Transition(i, i + 1, j, k, L)
        tr.curves = default_curves()
        trans.append(tr)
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


def track_preview_audio(track):
    """Utwór w tempie setu, wyrównany głośnością i suwakiem — do odsłuchu w UI."""
    g = _loudness_gain(track.audio) * float(np.clip(track.gain, 0.0, GAIN_MAX))
    return (track.audio * g).astype(np.float32)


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
        offs[tr.b] = (offs[tr.a] + float(A.t(tr.out_beat)) - float(B.t(tr.in_beat))
                      + tr.nudge_ms / 1000.0)
        start[tr.b] = float(B.t(tr.in_beat))
        end[tr.a] = float(A.t(tr.out_beat + tr.out_beats))
        tr.mix_start = offs[tr.a] + float(A.t(tr.out_beat))
    return offs, start, end


def _track_lane_gains(i, ts, tracks, trans, start, end):
    """Gain × pasma dla utworu i w chwilach ts (czas utworu)."""
    n = len(ts)
    g = np.ones(n, dtype=np.float32)
    bands = {b: np.ones(n, dtype=np.float32) for b in BANDS}
    tin = next((t for t in trans if t.b == i), None)
    tout = next((t for t in trans if t.a == i), None)
    ana = tracks[i].ana
    if tin:
        ensure_curves(tin)
        t0 = float(ana.t(tin.in_beat))
        t1 = float(ana.t(tin.in_beat + tin.in_beats))
        u = (ts - t0) / max(t1 - t0, 1e-9)
        inside = (ts >= t0) & (ts <= t1)
        g = np.where(inside, interp_curve(tin.curves["b"]["gain"], u), g)
        for b in BANDS:
            bands[b] = np.where(inside, interp_curve(tin.curves["b"][b], u), bands[b])
        # przed wejściem B milczy (start[i] już na in_beat)
        g = np.where(ts < t0, 0.0, g)
    if tout:
        ensure_curves(tout)
        t0 = float(ana.t(tout.out_beat))
        t1 = float(ana.t(tout.out_beat + tout.out_beats))
        u = (ts - t0) / max(t1 - t0, 1e-9)
        inside = (ts >= t0) & (ts <= t1)
        g = np.where(inside, g * interp_curve(tout.curves["a"]["gain"], u), g)
        for b in BANDS:
            bands[b] = np.where(inside, bands[b] * interp_curve(tout.curves["a"][b], u), bands[b])
        g = np.where(ts > t1, 0.0, g)
    else:
        fade = min(0.05, max(0.0, end[i] - start[i]))
        if fade > 0:
            g = np.where(ts >= end[i] - fade, g * np.clip((end[i] - ts) / fade, 0, 1), g)
    g = g * float(np.clip(tracks[i].gain, 0.0, GAIN_MAX))
    return g, bands


def render(tracks, trans, log=print):
    offs, start, end = _layout(tracks, trans)
    total = max(offs[i] + end[i] for i in range(len(tracks)))
    out = np.zeros((int(np.ceil(total * SR)) + 1, 2), np.float32)
    for i, trk in enumerate(tracks):
        s0, s1 = int(round(start[i] * SR)), int(round(end[i] * SR))
        s1 = min(s1, len(trk.audio))
        if s1 <= s0:
            continue
        seg = trk.audio[s0:s1] * _loudness_gain(trk.audio)
        parts = split_bands(seg)
        ts = (s0 + np.arange(s1 - s0)) / SR
        g, bands = _track_lane_gains(i, ts, tracks, trans, start, end)
        mixed = np.zeros_like(seg)
        for name in BANDS:
            mixed += parts[name] * (g * bands[name])[:, None]
        m0 = int(round((offs[i] + start[i]) * SR))
        m0c = max(m0, 0)
        cut = m0c - m0
        n = min(len(seg) - cut, len(out) - m0c)
        if n > 0:
            out[m0c:m0c + n] += mixed[cut:cut + n]
    for tr in trans:
        measure(tracks, tr)
    return _limit(out), offs, start, end


def preview_mix(tracks, tr, pre_beats=4):
    """Mix podglądu przejścia: pre-roll A, potem krzywe A/B (z nudge)."""
    ensure_curves(tr)
    sa, sb = transition_segments(tracks, tr, pre_beats)
    P = tracks[tr.a].ana.period
    d = int(round(tr.nudge_ms / 1000.0 * SR))
    if d > 0:
        sb = np.concatenate([np.zeros((d, sb.shape[1]), np.float32), sb[:-d]])
    elif d < 0:
        sb = np.concatenate([sb[-d:], np.zeros((-d, sb.shape[1]), np.float32)])
    n = min(len(sa), len(sb))
    sa, sb = sa[:n], sb[:n]
    pre_n = int(round(pre_beats * P * SR))
    beat_n = max(1, int(round(P * SR)))

    def side_u(nbeats):
        u = np.zeros(n, dtype=np.float64)
        if n > pre_n:
            pos = np.arange(n - pre_n, dtype=np.float64) / beat_n
            u[pre_n:] = np.clip(pos / max(nbeats, 1), 0.0, 1.0)
        return u

    def apply(seg, side, silent_pre, nbeats):
        parts = split_bands(seg)
        curves = tr.curves[side]
        u = side_u(nbeats)
        g = interp_curve(curves["gain"], u).astype(np.float32)
        mixed = np.zeros_like(seg)
        for name in BANDS:
            mixed += parts[name] * (g * interp_curve(curves[name], u).astype(np.float32))[:, None]
        if silent_pre and pre_n:
            mixed[:pre_n] = 0
        elif (not silent_pre) and pre_n:
            mixed[:pre_n] = seg[:pre_n] * float(np.clip(tracks[tr.a].gain, 0.0, GAIN_MAX))
        gain = tracks[tr.a].gain if side == "a" else tracks[tr.b].gain
        mixed[pre_n:] *= float(np.clip(gain, 0.0, GAIN_MAX))
        end_n = min(n, pre_n + int(round(nbeats * P * SR)))
        if side == "a" and end_n < n:
            mixed[end_n:] = 0
        elif side == "b" and end_n < n:
            mixed[end_n:] = seg[end_n:] * float(np.clip(tracks[tr.b].gain, 0.0, GAIN_MAX))
        return mixed

    out = apply(sa, "a", silent_pre=False, nbeats=tr.out_beats) + apply(sb, "b", silent_pre=True, nbeats=tr.in_beats)
    return _limit(out)


def _cut(audio, t0, t1):
    """Wycinek [t0, t1) czasu utworu, z ciszą poza nagraniem."""
    s0, s1 = int(round(t0 * SR)), int(round(t1 * SR))
    out = np.zeros((s1 - s0, audio.shape[1]), np.float32)
    a, b = max(s0, 0), min(s1, len(audio))
    if b > a:
        out[a - s0:b - s0] = audio[a:b]
    return out


def transition_segments(tracks, tr, pre_beats=0, beats=None):
    """Fragmenty A i B z przejścia, wyrównane wg siatki (bez ręcznej korekty).

    Oba zaczynają się `pre_beats` bitów przed początkiem przejścia; próbka i
    w A i w B gra w mixie w tej samej chwili (przed dodaniem nudge).
    Domyślnie okno obejmuje dłuższy z przedziałów wejścia i wyjścia."""
    A, B = tracks[tr.a], tracks[tr.b]
    P = A.ana.period
    nbeats = span_beats(tr) if beats is None else int(beats)
    ta, tb = float(A.ana.t(tr.out_beat)), float(B.ana.t(tr.in_beat))
    pre, length = pre_beats * P, (pre_beats + nbeats) * P
    sa = _cut(A.audio, ta - pre, ta - pre + length) * _loudness_gain(A.audio)
    sb = _cut(B.audio, tb - pre, tb - pre + length) * _loudness_gain(B.audio)
    return sa, sb


def _envelope(x, hop=128):
    E, low_mask = band_energies(x, hop=hop)
    full, low = onset_envelopes(E, low_mask)
    return full + 2 * low


def raw_lag_ms(sa, sb, max_ms=60.0):
    """Korelacja uderzeń: o ile ms B jest później niż A (bez korekty)."""
    hop = 128
    fps = SR / hop
    ea, eb = _envelope(sa.mean(axis=1), hop), _envelope(sb.mean(axis=1), hop)
    m = int(max_ms / 1000 * fps)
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


def measure(tracks, tr):
    """Zgranie bitów w przejściu z uwzględnieniem ręcznej korekty (0 = równo)."""
    sa, sb = transition_segments(tracks, tr, beats=overlap_beats(tr))
    if len(sa) < SR:
        tr.lag_ms = float("nan")
    else:
        tr.lag_ms = raw_lag_ms(sa, sb) + tr.nudge_ms
    return tr.lag_ms


def beat_fold(seg, period, nbeats, pre_beats=0, hop=64):
    """Średni kształt uderzenia wokół bitu (od -pół do +pół bitu) – do podglądu."""
    fps = SR / hop
    env = _envelope(seg.mean(axis=1), hop)
    half = int(period / 2 * fps)
    rows = []
    for n in range(pre_beats, pre_beats + nbeats):
        c = int(round(n * period * fps + 0.5))
        if c - half >= 0 and c + half + 1 <= len(env):
            rows.append(env[c - half:c + half + 1])
    if not rows:
        return np.zeros(2 * half + 1), half / fps * 1000
    f = np.mean(rows, axis=0)
    return f / (f.max() + 1e-9), half / fps * 1000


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
