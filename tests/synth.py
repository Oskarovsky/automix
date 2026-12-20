"""Syntetyczne utwory klubowe o znanej strukturze (do testów)."""
import numpy as np

from automix.audio import SR

FULL = {"kick", "hat", "clap", "bass", "pad"}
STRUCTURE = [
    (8, {"kick", "hat"}),
    (8, {"kick", "hat", "bass"}),
    (16, FULL),
    (8, {"pad", "hat"}),          # breakdown bez stopy
    (16, FULL),
    (8, {"kick", "hat", "bass"}),
    (8, {"kick", "hat"}),
]


def _kick():
    t = np.arange(int(0.3 * SR)) / SR
    f = 45 + 75 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)


def _noise(rng, dur, decay, hp=True):
    n = rng.standard_normal(int(dur * SR))
    if hp:
        n = np.diff(n, prepend=0)
    return n * np.exp(-np.arange(len(n)) / SR * decay)


def _tone(freqs, dur, saw=False, decay=3.0):
    t = np.arange(int(dur * SR)) / SR
    out = np.zeros_like(t)
    for f in freqs:
        out += (2 * ((t * f) % 1) - 1) if saw else np.sin(2 * np.pi * f * t)
    env = np.minimum(1, t / 0.01) * np.exp(-t * decay)
    return out * env / len(freqs)


def make_track(bpm, lead=0.3, key=0, seed=0, structure=STRUCTURE):
    rng = np.random.default_rng(seed)
    P = 60.0 / bpm
    bars = sum(b for b, _ in structure)
    out = np.zeros(int((lead + bars * 4 * P + 2) * SR))

    def add(sig, t, gain):
        s = int(round(t * SR))
        e = min(len(out), s + len(sig))
        out[s:e] += gain * sig[: e - s]

    kick, hat, clap = _kick(), _noise(rng, 0.04, 120), _noise(rng, 0.12, 30)
    crash = _noise(rng, 1.5, 3)
    root = 55 * 2 ** (key / 12)
    prog = [0, 3, 8, 5]  # półtony – inny akord w każdym takcie
    bar = 0
    for nbars, el in structure:
        for b in range(nbars):
            r = root * 2 ** (prog[bar % 4] / 12)
            t_bar = lead + bar * 4 * P
            if b == 0:
                add(crash, t_bar, 0.25)
            if "pad" in el:
                add(_tone([r * 4, r * 4 * 1.19, r * 4 * 1.5], 4 * P, decay=0.6), t_bar, 0.25)
            for beat in range(4):
                t0 = t_bar + beat * P
                if "kick" in el:
                    add(kick, t0, 0.9)
                if "hat" in el:
                    add(hat, t0 + P / 2, 0.3)
                if "clap" in el and beat in (1, 3):
                    add(clap, t0, 0.35)
                if "bass" in el:
                    add(_tone([r], P / 2, saw=True, decay=6), t0 + P / 2, 0.35)
            bar += 1
    out /= np.abs(out).max() * 2
    return np.stack([out, out], axis=1).astype(np.float32)
