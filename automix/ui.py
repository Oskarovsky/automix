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
from .mixer import beat_fold, plan, raw_lag_ms, render, render_clicks, transition_segments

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
        for tr in self.trans:
            self._analyze(tr)

    def _key(self, tr):
        return (tr.a, tr.out_beat, tr.in_beat, tr.beats)

    def _analyze(self, tr):
        key = self._key(tr)
        if key in self.cache:
            return self.cache[key]
        sa, sb = transition_segments(self.tracks, tr, PRE_BEATS)
        P = self.tracks[tr.a].ana.period
        core = slice(int(round(PRE_BEATS * P * SR)), None)
        raw = raw_lag_ms(sa[core], sb[core])
        fa, half_ms = beat_fold(sa, P, tr.beats, PRE_BEATS)
        fb, _ = beat_fold(sb, P, tr.beats, PRE_BEATS)
        entry = {"sa": sa, "sb": sb, "raw": raw, "fa": fa.tolist(), "fb": fb.tolist(),
                 "half_ms": half_ms}
        self.cache[key] = entry
        return entry

    def state(self):
        out = {"bpm": self.bpm, "output": self.output, "tracks": [], "transitions": []}
        for t in self.tracks:
            out["tracks"].append({
                "name": t.name, "bpm": round(t.orig.bpm, 2),
                "change_pct": round((t.ratio - 1) * 100, 1),
                "grid_ms": None if np.isnan(t.orig.grid_ms) else round(t.orig.grid_ms, 1),
                "warnings": t.warnings, "bars": t.ana.n_beats // BEATS_PER_BAR,
            })
        for i, tr in enumerate(self.trans):
            e = self._analyze(tr)
            A, B = self.tracks[tr.a].ana, self.tracks[tr.b].ana
            out["transitions"].append({
                "i": i, "a": tr.a, "b": tr.b,
                "bars": tr.beats // BEATS_PER_BAR,
                "out_bar": (tr.out_beat - A.phrase) // BEATS_PER_BAR + 1,
                "in_bar": (tr.in_beat - B.phrase) // BEATS_PER_BAR + 1,
                "nudge_ms": tr.nudge_ms, "raw_lag_ms": round(e["raw"], 2),
                "period_ms": A.period * 1000, "pre_beats": PRE_BEATS,
                "fold_a": e["fa"], "fold_b": e["fb"], "half_ms": e["half_ms"],
                "version": "%d-%d-%d" % (tr.out_beat, tr.in_beat, tr.beats),
            })
        return out

    def update(self, body):
        i = int(body["i"])
        tr = self.trans[i]
        A, B = self.tracks[tr.a].ana, self.tracks[tr.b].ana
        new_out = tr.out_beat + int(body.get("out_shift", 0))
        new_in = tr.in_beat + int(body.get("in_shift", 0))
        beats = int(body.get("bars", tr.beats // BEATS_PER_BAR)) * BEATS_PER_BAR
        if new_in < 0 or new_in + beats > B.n_beats:
            raise ValueError("Wejście poza utworem B")
        if new_out < 0 or new_out + beats > A.n_beats:
            raise ValueError("Wyjście poza utworem A")
        prev = self.trans[i - 1] if i > 0 else None
        if prev and new_out < prev.in_beat + prev.beats:
            raise ValueError("Przejście nachodziłoby na poprzednie")
        nxt = self.trans[i + 1] if i + 1 < len(self.trans) else None
        if nxt and nxt.out_beat < new_in + beats:
            raise ValueError("Przejście nachodziłoby na następne")
        tr.out_beat, tr.in_beat, tr.beats = new_out, new_in, beats
        if "nudge_ms" in body:
            tr.nudge_ms = float(np.clip(float(body["nudge_ms"]), -250, 250))

    def segment_wav(self, i, which):
        e = self._analyze(self.trans[i])
        x = e["sa"] if which == "a" else e["sb"]
        x = np.clip(x, -1, 1)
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
             "bars": tr.beats // BEATS_PER_BAR, "nudge_ms": tr.nudge_ms,
             "beat_offset_ms": round(tr.lag_ms, 2)} for tr in self.trans],
            "tracks": [t.path for t in self.tracks]}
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
