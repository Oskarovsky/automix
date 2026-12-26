import os

import numpy as np
import pytest

from automix import audio as au
from automix.analysis import BEATS_PER_BAR, PHRASE_BEATS, analyze
from automix.audio import SR
from automix.mixer import default_curves, plan, prepare_track, preview_mix, render

from .synth import make_track


def _phase_err(ana, true_t0, P, unit):
    """Odległość (w bitach) od najbliższej prawdziwej granicy co `unit` bitów."""
    x = (ana.t(0) - true_t0) / P  # indeks bitu 0 w prawdziwej numeracji
    return x


@pytest.mark.parametrize("bpm,lead,trim_beats", [
    (124.0, 0.37, 0),
    (128.5, 0.11, 0),
    (122.0, 0.25, 6),   # nagranie zaczyna się od 3. bitu 2. taktu
])
def test_analysis_finds_tempo_beats_bars_phrases(bpm, lead, trim_beats):
    P = 60 / bpm
    audio = make_track(bpm, lead=lead, seed=1)
    true_t0 = lead
    if trim_beats:
        cut = int(round((lead + trim_beats * P - 0.05) * SR))
        audio = audio[cut:]
        true_t0 = lead - cut / SR  # prawdziwy pierwszy bit przed początkiem pliku
    a = analyze(audio)

    assert abs(a.bpm - bpm) < 0.01
    # bit 0 analizy leży na prawdziwym bicie (błąd < 3 ms)
    x = (a.t(0) - true_t0) / P
    assert abs(x - round(x)) * P < 0.003
    idx0 = round(x)  # prawdziwy numer bitu 0 analizy
    assert (idx0 + a.downbeat) % BEATS_PER_BAR == 0, "zła „jedynka”"
    assert (idx0 + a.phrase) % PHRASE_BEATS == 0, "zły początek frazy"


def test_mix_two_tracks_stays_aligned(tmp_path):
    f1, f2 = tmp_path / "a.wav", tmp_path / "b.wav"
    au.save(str(f1), make_track(122.0, lead=0.3, key=0, seed=2))
    au.save(str(f2), make_track(128.0, lead=0.45, key=5, seed=3))
    tracks = [prepare_track(str(f), 125.0, log=lambda *_: None) for f in (f1, f2)]
    for t in tracks:
        assert abs(t.ana.bpm - 125.0) < 0.01
    trans = plan(tracks, bars=16)
    tr = trans[0]
    # przejście zaczyna się na początku frazy w obu utworach
    assert (tr.out_beat - tracks[0].ana.phrase) % PHRASE_BEATS == 0
    assert (tr.in_beat - tracks[1].ana.phrase) % PHRASE_BEATS == 0
    mix, offs, start, end = render(tracks, trans, log=lambda *_: None)
    assert abs(tr.lag_ms) < 3, f"bity rozjechane o {tr.lag_ms:.1f} ms"
    assert np.abs(mix).max() <= 1.0
    # B wchodzi od początku swojego intro (pierwsza fraza)
    assert tr.in_beat == tracks[1].ana.phrase


def test_default_curves_and_manual_gain_change_mix(tmp_path):
    f1, f2 = tmp_path / "a.wav", tmp_path / "b.wav"
    au.save(str(f1), make_track(124.0, lead=0.2, key=1, seed=4))
    au.save(str(f2), make_track(124.0, lead=0.2, key=3, seed=5))
    tracks = [prepare_track(str(f), 124.0, log=lambda *_: None) for f in (f1, f2)]
    trans = plan(tracks, bars=8)
    tr = trans[0]
    assert tr.curves["a"]["high"][0][1] == 1.0
    assert tr.curves["b"]["low"][0][1] == 0.0
    mix0, *_ = render(tracks, trans, log=lambda *_: None)
    # wycisz B w przejściu — mix musi się zmienić
    muted = default_curves()
    for lane in muted["b"]:
        muted["b"][lane] = [[0.0, 0.0], [1.0, 0.0]]
    tr.curves = muted
    mix1, *_ = render(tracks, trans, log=lambda *_: None)
    assert np.mean(np.abs(mix0 - mix1)) > 1e-4
    prev = preview_mix(tracks, tr, pre_beats=4)
    assert prev.shape[0] > 1000
    assert np.abs(prev).max() <= 1.0


def test_independent_entry_and_exit_lengths(tmp_path):
    f1, f2 = tmp_path / "a.wav", tmp_path / "b.wav"
    au.save(str(f1), make_track(124.0, lead=0.2, key=1, seed=6))
    au.save(str(f2), make_track(124.0, lead=0.2, key=4, seed=7))
    tracks = [prepare_track(str(f), 124.0, log=lambda *_: None) for f in (f1, f2)]
    tr = plan(tracks, bars=8)[0]
    tr.out_beats = 8
    tr.in_beats = 32
    tr.beats = 32
    mix, offs, start, end = render(tracks, [tr], log=lambda *_: None)
    assert abs(end[0] - tracks[0].ana.t(tr.out_beat + 8)) < 1e-3
    assert abs(start[1] - tracks[1].ana.t(tr.in_beat)) < 1e-3
    prev = preview_mix(tracks, tr, pre_beats=4)
    period = tracks[0].ana.period
    # po krótkim wyjściu A milczy, a dłuższe wejście B jeszcze trwa
    after_a = int(round((4 + 10) * period * SR))
    assert after_a < len(prev)
    assert np.mean(np.abs(prev[after_a:after_a + int(period * SR)])) > 1e-4
    assert np.abs(mix).max() <= 1.0
