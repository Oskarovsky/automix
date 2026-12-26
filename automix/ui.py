"""Lokalny interfejs w przeglądarce do dopracowania przejść.

  automix ui a.mp3 b.mp3 c.mp3 --bpm 130

Serwer działa tylko na 127.0.0.1. Utwory są analizowane raz, potem przejścia
można przesuwać (ms, takty, frazy), odsłuchiwać w pętli i złożyć cały mix.
"""
import io
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

from . import audio as au
from .analysis import BEATS_PER_BAR
from .audio import SR
from .mixer import (
    GAIN_MAX, beat_fold, ensure_curves, overlap_beats, plan, preview_mix, raw_lag_ms,
    render, render_clicks, span_beats, track_preview_audio, transition_segments,
    waveform_peaks,
)

PRE_BEATS = 4  # podgląd zaczyna się takt przed przejściem
HTML = os.path.join(os.path.dirname(__file__), "ui.html")


class Session:
    def __init__(self, tracks, bpm, bars, output):
        self.tracks = tracks
        self.bpm = bpm
        self.output = output
        self.trans = plan(tracks, bars)
        self.lock = threading.Lock()
        self.cache = {}
        self.wav_cache = {}
        self.waves = [waveform_peaks(t.audio) for t in tracks]
        for tr in self.trans:
            self._analyze(tr)

    def _key(self, tr):
        return (tr.a, tr.out_beat, tr.in_beat, tr.out_beats, tr.in_beats)

    def _analyze(self, tr):
        key = self._key(tr)
        if key in self.cache:
            return self.cache[key]
        sa, sb = transition_segments(self.tracks, tr, PRE_BEATS)
        P = self.tracks[tr.a].ana.period
        core0 = int(round(PRE_BEATS * P * SR))
        core1 = int(round((PRE_BEATS + overlap_beats(tr)) * P * SR))
        raw = raw_lag_ms(sa[core0:core1], sb[core0:core1])
        fa, half_ms = beat_fold(sa, P, overlap_beats(tr), PRE_BEATS)
        fb, _ = beat_fold(sb, P, overlap_beats(tr), PRE_BEATS)
        entry = {"sa": sa, "sb": sb, "raw": raw, "fa": fa.tolist(), "fb": fb.tolist(),
                 "half_ms": half_ms}
        self.cache[key] = entry
        return entry

    def state(self):
        out = {"bpm": self.bpm, "output": self.output, "tracks": [], "transitions": []}
        for i, t in enumerate(self.tracks):
            dur = t.dur or 1.0
            out["tracks"].append({
                "name": t.name, "bpm": round(t.orig.bpm, 2),
                "change_pct": round((t.ratio - 1) * 100, 1),
                "grid_ms": None if np.isnan(t.orig.grid_ms) else round(t.orig.grid_ms, 1),
                "warnings": t.warnings, "bars": t.ana.n_beats // BEATS_PER_BAR,
                "gain": round(float(t.gain), 3), "dur": round(dur, 2),
                "phi": round(float(t.ana.phi), 4),
                "period_ms": round(float(t.ana.period) * 1000, 3),
                "n_beats": int(t.ana.n_beats),
                "phrase": int(t.ana.phrase),
                "downbeat": int(t.ana.downbeat),
                "phrase_beats": [int(x) for x in t.ana.phrase_starts()],
                "wave": self.waves[i],
            })
        for i, tr in enumerate(self.trans):
            e = self._analyze(tr)
            A, B = self.tracks[tr.a], self.tracks[tr.b]
            ensure_curves(tr)
            ta0, ta1 = float(A.ana.t(tr.out_beat)), float(A.ana.t(tr.out_beat + tr.out_beats))
            tb0, tb1 = float(B.ana.t(tr.in_beat)), float(B.ana.t(tr.in_beat + tr.in_beats))
            out["transitions"].append({
                "i": i, "a": tr.a, "b": tr.b,
                "bars": span_beats(tr) / BEATS_PER_BAR,
                "beats": int(span_beats(tr)),
                "out_beats": int(tr.out_beats),
                "in_beats": int(tr.in_beats),
                "length_s": round(max(ta1 - ta0, tb1 - tb0), 3),
                "out_s": round(ta1 - ta0, 3),
                "in_s": round(tb1 - tb0, 3),
                "out_bar": (tr.out_beat - A.ana.phrase) // BEATS_PER_BAR + 1,
                "in_bar": (tr.in_beat - B.ana.phrase) // BEATS_PER_BAR + 1,
                "nudge_ms": tr.nudge_ms, "raw_lag_ms": round(e["raw"], 2),
                "period_ms": A.ana.period * 1000, "pre_beats": PRE_BEATS,
                "out_beat": int(tr.out_beat), "in_beat": int(tr.in_beat),
                "out_end_beat": int(tr.out_beat + tr.out_beats),
                "in_end_beat": int(tr.in_beat + tr.in_beats),
                "out_t": round(ta0, 3), "in_t": round(tb0, 3),
                "out_end_t": round(ta1, 3), "in_end_t": round(tb1, 3),
                "fold_a": e["fa"], "fold_b": e["fb"], "half_ms": e["half_ms"],
                "version": "%d-%d-%d-%d" % (tr.out_beat, tr.in_beat, tr.out_beats, tr.in_beats),
                "curves": tr.curves,
                "span_a": [ta0 / (A.dur or 1), ta1 / (A.dur or 1)],
                "span_b": [tb0 / (B.dur or 1), tb1 / (B.dur or 1)],
                "wave_a": waveform_peaks(e["sa"], 720),
                "wave_b": waveform_peaks(e["sb"], 720),
            })
        return out

    def update(self, body):
        i = int(body["i"])
        tr = self.trans[i]
        A, B = self.tracks[tr.a].ana, self.tracks[tr.b].ana
        new_out = int(body["out_beat"]) if "out_beat" in body else tr.out_beat + int(body.get("out_shift", 0))
        new_in = int(body["in_beat"]) if "in_beat" in body else tr.in_beat + int(body.get("in_shift", 0))
        if "beats" in body or "bars" in body:
            if "beats" in body:
                both = int(body["beats"])
            else:
                both = int(round(float(body["bars"]) * BEATS_PER_BAR))
            new_out_beats = both
            new_in_beats = both
        else:
            new_out_beats = int(body["out_beats"]) if "out_beats" in body else tr.out_beats
            new_in_beats = int(body["in_beats"]) if "in_beats" in body else tr.in_beats
        if new_out_beats < 2 or new_in_beats < 2:
            raise ValueError("Przedział wejścia i wyjścia musi trwać co najmniej 2 bity")
        if new_in < 0 or new_in + new_in_beats > B.n_beats:
            raise ValueError("Wejście poza utworem B")
        if new_out < 0 or new_out + new_out_beats > A.n_beats:
            raise ValueError("Wyjście poza utworem A")
        prev = self.trans[i - 1] if i > 0 else None
        if prev and new_out < prev.in_beat + prev.in_beats:
            raise ValueError("Wyjście nachodziłoby na wejście tego utworu")
        nxt = self.trans[i + 1] if i + 1 < len(self.trans) else None
        if nxt and nxt.out_beat < new_in + new_in_beats:
            raise ValueError("Wejście nachodziłoby na wyjście tego utworu")
        tr.out_beat, tr.in_beat = new_out, new_in
        tr.out_beats, tr.in_beats = new_out_beats, new_in_beats
        tr.beats = span_beats(tr)
        if "nudge_ms" in body:
            tr.nudge_ms = float(np.clip(float(body["nudge_ms"]), -250, 250))
        if "curves" in body:
            tr.curves = body["curves"] if isinstance(body["curves"], dict) else {}
            ensure_curves(tr)

    def set_track_gain(self, i, gain):
        self.tracks[i].gain = float(np.clip(float(gain), 0.0, GAIN_MAX))
        self.wav_cache.pop(i, None)

    def track_wav(self, i):
        cached = self.wav_cache.get(i)
        if cached is not None:
            return cached
        x = np.clip(track_preview_audio(self.tracks[i]), -1, 1)
        buf = io.BytesIO()
        sf.write(buf, x, SR, format="WAV", subtype="PCM_16")
        wav = buf.getvalue()
        self.wav_cache[i] = wav
        return wav

    def segment_wav(self, i, which):
        e = self._analyze(self.trans[i])
        x = e["sa"] if which == "a" else e["sb"]
        x = np.clip(x, -1, 1)
        buf = io.BytesIO()
        sf.write(buf, x, SR, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def preview_wav(self, i):
        x = np.clip(preview_mix(self.tracks, self.trans[i], PRE_BEATS), -1, 1)
        buf = io.BytesIO()
        sf.write(buf, x, SR, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def render(self, output, click):
        mix, offs, start, end = render(self.tracks, self.trans)
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        au.save(output, mix)
        base, ext = os.path.splitext(output)
        report = {"bpm": self.bpm, "output": output, "transitions": [
            {"from": tr.a + 1, "to": tr.b + 1, "out_beat": tr.out_beat, "in_beat": tr.in_beat,
             "bars": span_beats(tr) / BEATS_PER_BAR, "beats": int(span_beats(tr)),
             "out_beats": int(tr.out_beats), "in_beats": int(tr.in_beats), "nudge_ms": tr.nudge_ms,
             "beat_offset_ms": round(tr.lag_ms, 2), "curves": ensure_curves(tr)}
            for tr in self.trans],
            "tracks": [{"file": t.path, "gain": t.gain} for t in self.tracks]}
        with open(base + ".json", "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        res = {"output": output, "length_s": round(len(mix) / SR, 1),
               "lags": [round(tr.lag_ms, 1) for tr in self.trans]}
        if click:
            clicks = render_clicks(self.tracks, offs, start, end, len(mix))
            res["click"] = f"{base}-metronom{ext}"
            au.save(res["click"], np.clip(mix + clicks[:, None], -1, 1))
        return res


def make_handler(session):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/":
                    with open(HTML, encoding="utf-8") as f:
                        return self._send(200, f.read(), "text/html; charset=utf-8")
                if u.path == "/api/state":
                    with session.lock:
                        return self._send(200, session.state())
                if u.path == "/api/segment":
                    with session.lock:
                        wav = session.segment_wav(int(q["i"][0]), q["which"][0])
                    return self._send(200, wav, "audio/wav")
                if u.path == "/api/preview":
                    with session.lock:
                        wav = session.preview_wav(int(q["i"][0]))
                    return self._send(200, wav, "audio/wav")
                if u.path == "/api/trackwav":
                    with session.lock:
                        wav = session.track_wav(int(q["i"][0]))
                    return self._send(200, wav, "audio/wav")
                self._send(404, {"error": "nie ma"})
            except Exception as e:  # noqa: BLE001
                self._send(400, {"error": str(e)})

        def do_POST(self):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            try:
                with session.lock:
                    if u.path == "/api/transition":
                        session.update(body)
                        return self._send(200, session.state())
                    if u.path == "/api/track":
                        session.set_track_gain(int(body["i"]), body.get("gain", 1))
                        return self._send(200, session.state())
                    if u.path == "/api/render":
                        out = os.path.expanduser(body.get("output") or session.output)
                        return self._send(200, session.render(out, bool(body.get("click"))))
                self._send(404, {"error": "nie ma"})
            except Exception as e:  # noqa: BLE001
                self._send(400, {"error": str(e)})

    return H


def serve(tracks, bpm, bars, output, port=8765, open_browser=True):
    session = Session(tracks, bpm, bars, output)
    for p in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", p), make_handler(session))
            break
        except OSError:
            continue
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"\nInterfejs: {url}  (Ctrl+C kończy)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
