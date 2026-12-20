"""Analiza utworu klubowego: tempo, siatka bitów, „jedynki" taktów i frazy.

Model: muzyka klubowa ma stałe tempo, więc szukamy jednej siatki
t(n) = phi + n * period dopasowanej do całego utworu (jak Rekordbox/Traktor).
Długa siatka daje bardzo dokładny okres (ułamki milisekundy), dzięki czemu
po wyrównaniu tempa utwory nie rozjeżdżają się nawet w długich przejściach.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .audio import SR

HOP = 256
NFFT = 2048
LOW_HZ = 150.0
BEATS_PER_BAR = 4
PHRASE_BARS = 8
PHRASE_BEATS = BEATS_PER_BAR * PHRASE_BARS


# ---------------------------------------------------------------- widmo

def band_energies(mono, hop=HOP, nfft=NFFT, nbands=48):
    """Energia w pasmach (logarytmicznie rozłożonych). Ramka k ma środek w k*hop."""
    mono = np.asarray(mono, dtype=np.float32)
    win = np.hanning(nfft).astype(np.float32)
    pad = nfft // 2
    x = np.pad(mono, (pad, pad + nfft))
    nframes = 1 + len(mono) // hop
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    edges = np.geomspace(30.0, 16000.0, nbands + 1)
    idx = np.searchsorted(freqs, edges)
    for i in range(1, len(idx)):
        idx[i] = max(idx[i], idx[i - 1] + 1)
    idx = np.minimum(idx, len(freqs))
    upper_hz = freqs[np.minimum(idx[1:], len(freqs) - 1)]
    low_mask = upper_hz <= LOW_HZ + 1e-6

    out = np.empty((nframes, nbands), np.float32)
    chunk = 2048
    item = x.strides[0]
    for s in range(0, nframes, chunk):
        e = min(nframes, s + chunk)
        frames = np.lib.stride_tricks.as_strided(
            x[s * hop:], shape=(e - s, nfft), strides=(hop * item, item)
        )
        spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
        cs = np.concatenate([np.zeros((e - s, 1), spec.dtype), np.cumsum(spec, axis=1)], axis=1)
        out[s:e] = cs[:, idx[1:]] - cs[:, idx[:-1]]
    return out, low_mask


def to_db(E):
    L = 10.0 * np.log10(E + 1e-12)
    return np.maximum(L, L.max() - 80.0)


def onset_envelopes(Ldb, low_mask):
    """Strumień nowości (spectral flux): pełny i niski (stopa).

    Na skali logarytmicznej (Ldb) – dobry do szukania tempa, ale szczyty
    wypadają ~10-15 ms przed uderzeniem. Na mocy liniowej (E) szczyt leży
    prawie dokładnie na uderzeniu – tego używamy do precyzyjnej siatki.
    env[k] odpowiada chwili (k - 0.5) * hop / SR.
    """
    d = np.diff(Ldb, axis=0)
    d = np.maximum(d, 0.0)
    full = np.concatenate([[0.0], d.sum(axis=1)])
    low = np.concatenate([[0.0], d[:, low_mask].sum(axis=1)])

    def norm(v):
        p = np.percentile(v, 99.5)
        return v / p if p > 0 else v

    return norm(full), norm(low)


def env_index(t, fps):
    return np.asarray(t) * fps + 0.5


def env_time(k, fps):
    return (np.asarray(k) - 0.5) / fps


# ---------------------------------------------------------------- tempo i siatka

def estimate_bpm(env, fps, lo=88.0, hi=176.0):
    """Tempo z autokorelacji. Zakres [lo, 2*lo) zawiera dokładnie jedną oktawę,
    więc nie ma pomyłek typu połowa/podwójne tempo."""
    x = env - uniform_filter1d(env, max(3, int(fps * 0.4)))
    x = np.maximum(x, 0.0)
    x = x - x.mean()
    n = len(x)
    spec = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(np.abs(spec) ** 2)[:n]
    acf /= acf[0] + 1e-12
    bpms = np.arange(lo, hi, 0.02)
    lags = (60.0 / bpms * fps)[:, None] * np.arange(1, 17)[None, :]
    vals = np.interp(lags, np.arange(n), acf, right=0.0)
    return float(bpms[np.argmax(vals.sum(axis=1))])


def _grid_search(env, fps, dur, bpm0, span, step):
    envs = gaussian_filter1d(env, 1.0)
    grid_k = np.arange(len(envs))
    best = (-1.0, bpm0, 0.0)
    for bpm in np.arange(bpm0 - span, bpm0 + span + 1e-9, step):
        P = 60.0 / bpm
        nb = int(dur / P)
        ph = np.arange(0.0, P, 0.001)
        t = ph[:, None] + np.arange(nb)[None, :] * P
        s = np.interp(env_index(t, fps), grid_k, envs, right=0.0).mean(axis=1)
        i = int(np.argmax(s))
        if s[i] > best[0]:
            best = (float(s[i]), float(bpm), float(ph[i]))
    return best[1], best[2]


def _refine_grid(env, fps, phi, P, dur, normalize=True):
    """Dopasowanie siatki metodą najmniejszych kwadratów do szczytów stopy.

    normalize=False zachowuje numerację bitów (phi może wyjść < 0)."""
    resid_ms = float("nan")
    used = 0
    for _ in range(3):
        nb = int((dur - phi) / P) + 1
        win = 0.12 * P
        ns, ts, ws = [], [], []
        for n in range(max(0, int(np.ceil(-phi / P))), nb):
            tg = phi + n * P
            a = int(env_index(tg - win, fps))
            b = int(env_index(tg + win, fps)) + 1
            if a < 1 or b >= len(env) - 1:
                continue
            k = a + int(np.argmax(env[a:b]))
            y0, y1, y2 = env[k - 1], env[k], env[k + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
            ns.append(n)
            ts.append(float(env_time(k + off, fps)))
            ws.append(y1)
        if len(ns) < 16:
            break
        ns, ts, ws = map(np.asarray, (ns, ts, ws))
        keep = ws > 0.25 * np.percentile(ws, 90)
        for _ in range(5):
            if keep.sum() < 16:
                break
            P_new, phi_new = np.polyfit(ns[keep], ts[keep], 1)
            res = ts - (phi_new + ns * P_new)
            sd = res[keep].std()
            new_keep = keep & (np.abs(res) < max(2.5 * sd, 0.004))
            if new_keep.sum() == keep.sum():
                break
            keep = new_keep
        if keep.sum() < 16:
            break
        P, phi = float(P_new), float(phi_new)
        resid_ms = float(res[keep].std() * 1000)
        used = int(keep.sum())
        if normalize:
            phi -= int(np.floor(phi / P)) * P
    return phi, P, resid_ms, used


def _fit(low_lin, full_lin, fps, phi, P, dur):
    r = _refine_grid(low_lin, fps, phi, P, dur)
    if r[3] < 16:  # brak wyraźnej stopy – użyj pełnego strumienia
        r = _refine_grid(full_lin, fps, phi, P, dur)
        if r[3] < 16:
            r = (phi, P, float("nan"), 0)
    return r


def _best_grid(low_lin, full_lin, fps, phi, P, dur):
    """Wyszukiwanie czasem trafia między uderzenia (bas/hi-hat na „i").
    Prawdziwa siatka trzyma się stopy z dokładnością ~1 ms, więc sprawdzamy
    też przesunięcia o 1/4, 1/2 i 3/4 bitu i bierzemy wyraźnie ciaśniejsze."""
    best = _fit(low_lin, full_lin, fps, phi, P, dur)
    if not (best[2] > 3.0):  # już ciasno (lub brak danych) – zostaw
        return best
    for k in (2, 1, 3):
        alt = _fit(low_lin, full_lin, fps, (phi + k * P / 4) % P, P, dur)
        if alt[2] < 0.5 * best[2] and alt[3] >= 0.6 * best[3]:
            best = alt
    return best


# ---------------------------------------------------------------- takty i frazy

def _beat_means(M, beats, fps, nframes):
    """Średnia wierszy M (ramki) w każdym przedziale między bitami."""
    idx = np.clip(np.round(np.asarray(beats) * fps).astype(int), 0, nframes)
    cs = np.concatenate([np.zeros((1,) + M.shape[1:]), np.cumsum(M, axis=0)], axis=0)
    a, b = idx[:-1], np.maximum(idx[1:], idx[:-1] + 1)
    b = np.minimum(b, nframes)
    a = np.minimum(a, b - 1)
    return (cs[b] - cs[a]) / (b - a)[(...,) + (None,) * (M.ndim - 1)]


def _novelty(F, w):
    N = len(F)
    cs = np.concatenate([np.zeros((1, F.shape[1])), np.cumsum(F, axis=0)], axis=0)
    nov = np.zeros(N)
    for b in range(w, N - w + 1):
        left = (cs[b] - cs[b - w]) / w
        right = (cs[b + w] - cs[b]) / w
        nov[b] = np.linalg.norm(right - left)
    return nov


@dataclass
class Analysis:
    bpm: float
    phi: float
    period: float
    n_beats: int
    downbeat: int = 0          # indeks pierwszej „jedynki" (0..3)
    phrase: int = 0            # indeks pierwszego początku frazy 8-taktowej (0..31)
    grid_ms: float = float("nan")
    grid_beats: int = 0
    downbeat_conf: float = 0.0
    phrase_conf: float = 0.0
    first_beat: int = 0        # pierwszy słyszalny bit
    last_beat: int = 0         # ostatni słyszalny bit
    beat_db: np.ndarray = field(default=None, repr=False)

    def t(self, n):
        return self.phi + np.asarray(n) * self.period

    def phrase_starts(self):
        return np.arange(self.phrase, self.n_beats, PHRASE_BEATS)


def _audible(beat_db):
    thr = np.percentile(beat_db, 95) - 30.0
    loud = np.nonzero(beat_db > thr)[0]
    if len(loud) == 0:
        return 0, len(beat_db) - 1
    return int(loud[0]), int(loud[-1])


def analyze(audio, bpm_range=(88.0, 176.0), structure=True, grid=None):
    """Pełna analiza utworu.

    grid=(phi, period): znana siatka (np. przeliczona z oryginału po zmianie
    tempa) – zostanie tylko doprecyzowana, z zachowaniem numeracji bitów.
    """
    mono = audio.mean(axis=1)
    dur = len(mono) / SR
    fps = SR / HOP
    E, low_mask = band_energies(mono)
    Ldb = to_db(E)
    full, low = onset_envelopes(Ldb, low_mask)
    search_env = 2.0 * low + full
    full_lin, low_lin = onset_envelopes(E, low_mask)

    if grid is not None:
        phi0, P0 = grid
        phi, P, resid, used = _refine_grid(low_lin, fps, phi0, P0, dur, normalize=False)
        if used < 16:
            phi, P, resid, used = _refine_grid(full_lin, fps, phi0, P0, dur, normalize=False)
            if used < 16:
                phi, P = phi0, P0
    else:
        bpm0 = estimate_bpm(search_env, fps, *bpm_range)
        bpm1, phi = _grid_search(search_env, fps, dur, bpm0, 0.3, 0.01)
        P = 60.0 / bpm1
        phi, P, resid, used = _best_grid(low_lin, full_lin, fps, phi, P, dur)

    n_beats = int((dur - phi) / P) + 1
    beats_edges = np.maximum(phi + np.arange(n_beats + 1) * P, 0.0)
    nframes = len(Ldb)
    beat_db = 10 * np.log10(_beat_means(E.sum(axis=1), beats_edges, fps, nframes) + 1e-12)
    first, last = _audible(beat_db)

    ana = Analysis(bpm=60.0 / P, phi=phi, period=P, n_beats=n_beats, grid_ms=resid,
                   grid_beats=used, first_beat=first, last_beat=last, beat_db=beat_db)
    if structure:
        _structure(ana, Ldb, beats_edges, fps, nframes)
    return ana


def _structure(ana, Ldb, beats_edges, fps, nframes):
    """Wyznacza „jedynkę" taktu i początek frazy.

    Zmiany aranżacji (wejście basu, akord, przejście w breakdown, crash)
    zdarzają się na początkach taktów, a większe zmiany na początkach fraz.
    Liczymy krzywą nowości na cechach zsynchronizowanych z bitem i sprawdzamy,
    które przesunięcie (mod 4, potem mod 32) zbiera najwięcej zmian.
    """
    F = _beat_means(Ldb, beats_edges, fps, nframes)
    F = (F - F.mean(axis=0)) / (F.std(axis=0) + 1e-6)
    nov = np.zeros(len(F))
    for w, weight in ((1, 0.5), (4, 1.0), (16, 1.0)):
        v = _novelty(F, w)
        p = np.percentile(v[v > 0], 99) if np.any(v > 0) else 1.0
        nov += weight * v / (p + 1e-9)

    first = ana.first_beat
    s4 = np.array([nov[d::BEATS_PER_BAR].mean() for d in range(BEATS_PER_BAR)])
    s4 = s4 / (s4.mean() + 1e-9)
    s4 += 0.1 * (np.arange(BEATS_PER_BAR) == first % BEATS_PER_BAR)
    d = int(np.argmax(s4))
    srt = np.sort(s4)
    ana.downbeat = d
    ana.downbeat_conf = float(srt[-1] / (srt[-2] + 1e-9))

    cands = np.arange(d, PHRASE_BEATS, BEATS_PER_BAR)
    s32 = np.array([nov[p::PHRASE_BEATS].mean() for p in cands])
    s32 = s32 / (s32.mean() + 1e-9)
    s32 += 0.1 * (cands == first % PHRASE_BEATS)
    i = int(np.argmax(s32))
    srt = np.sort(s32)
    ana.phrase = int(cands[i])
    ana.phrase_conf = float(srt[-1] / (srt[-2] + 1e-9))
