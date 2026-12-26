"""automix – składa set z kilku utworów klubowych.

  automix mix a.mp3 b.mp3 c.mp3 --bpm 126 -o set.mp3
  automix analyze a.mp3
"""
import argparse
import json
import os
import statistics
import sys

import numpy as np

from . import audio as au
from .analysis import BEATS_PER_BAR, PHRASE_BEATS, analyze
from .mixer import plan, prepare_track, render, render_clicks


def fmt_time(s):
    s = max(0.0, s)
    return f"{int(s // 60)}:{s % 60:05.2f}"


def cmd_analyze(args):
    for path in args.files:
        a = analyze(au.load(path), bpm_range=tuple(args.bpm_range))
        print(f"\n{os.path.basename(path)}")
        print(f"  tempo:          {a.bpm:.2f} BPM")
        print(f"  pierwszy bit:   {a.phi:.3f} s  (rozrzut siatki {a.grid_ms:.1f} ms, "
              f"{a.grid_beats} bitów)")
        print(f"  „jedynka”:      bit #{a.downbeat} → {a.t(a.downbeat):.3f} s "
              f"(pewność {a.downbeat_conf:.2f})")
        starts = [fmt_time(a.t(p)) for p in a.phrase_starts()[:12]]
        print(f"  frazy (8 t.):   {', '.join(starts)}{' …' if len(a.phrase_starts()) > 12 else ''} "
              f"(pewność {a.phrase_conf:.2f})")
        print(f"  słychać od/do:  {fmt_time(a.t(a.first_beat))} – {fmt_time(a.t(a.last_beat))}")


def _prepare(args, log=print):
    files = args.files
    if len(files) < 2:
        sys.exit("Podaj co najmniej 2 utwory.")
    target = args.bpm
    if target is None:
        log("Mierzę tempo utworów…")
        bpms = [analyze(au.load(f), bpm_range=tuple(args.bpm_range), structure=False).bpm
                for f in files]
        target = round(statistics.median(bpms) * 2) / 2
        log(f"  tempo setu (mediana): {target:.1f} BPM")
    log("Analiza i zmiana tempa:")
    return target, [prepare_track(f, target, tuple(args.bpm_range), log) for f in files]


def cmd_ui(args):
    from .ui import serve
    target, tracks = _prepare(args)
    serve(tracks, target, args.bars, os.path.abspath(os.path.expanduser(args.output)),
          port=args.port, open_browser=not args.no_browser)


def cmd_mix(args):
    log = print
    target, tracks = _prepare(args, log)
    trans = plan(tracks, args.bars)
    log("Składam mix…")
    mix, offs, start, end = render(tracks, trans, log)
    au.save(args.output, mix)

    report = {"bpm": target, "bars": args.bars, "output": args.output, "tracks": [],
              "transitions": []}
    log(f"\nGotowe: {args.output}  ({fmt_time(len(mix) / 44100)})\n")
    for i, t in enumerate(tracks):
        o = t.orig
        log(f"{i + 1}. {t.name}")
        log(f"   {o.bpm:.2f} BPM → {target:.2f} ({(t.ratio - 1) * 100:+.1f}%), "
            f"rozrzut siatki {o.grid_ms:.1f} ms, pewność taktu {o.downbeat_conf:.2f}, "
            f"frazy {o.phrase_conf:.2f}")
        log(f"   w mixie: {fmt_time(offs[i] + start[i])} – {fmt_time(offs[i] + end[i])}")
        for w in t.warnings:
            log(f"   UWAGA: {w}")
        report["tracks"].append({
            "file": t.path, "bpm": round(o.bpm, 3), "tempo_change_pct": round((t.ratio - 1) * 100, 2),
            "grid_ms": round(o.grid_ms, 2), "downbeat_conf": round(o.downbeat_conf, 3),
            "phrase_conf": round(o.phrase_conf, 3),
            "mix_start": round(offs[i] + start[i], 3), "mix_end": round(offs[i] + end[i], 3),
            "warnings": t.warnings,
        })
    log("")
    for tr in trans:
        A, B = tracks[tr.a], tracks[tr.b]
        bar_a = (tr.out_beat - A.ana.phrase) // BEATS_PER_BAR
        bar_b = (tr.in_beat - B.ana.phrase) // BEATS_PER_BAR
        ok = "OK" if abs(tr.lag_ms) <= 5 else ("SPRAWDŹ" if not np.isnan(tr.lag_ms) else "?")
        log(f"Przejście {tr.a + 1}→{tr.b + 1}: start {fmt_time(tr.mix_start)}, "
            f"wyjście {tr.out_beats} bit., wejście {tr.in_beats} bit., takt {bar_a + 1} utworu {tr.a + 1} "
            f"= takt {bar_b + 1} utworu {tr.b + 1}, zgranie bitów {tr.lag_ms:+.1f} ms [{ok}]")
        report["transitions"].append({
            "from": tr.a + 1, "to": tr.b + 1, "mix_start": round(tr.mix_start, 3),
            "bars": tr.beats / BEATS_PER_BAR, "out_beats": int(tr.out_beats),
            "in_beats": int(tr.in_beats), "beat_offset_ms": round(tr.lag_ms, 2),
        })

    base, ext = os.path.splitext(args.output)
    with open(base + ".json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    if args.click:
        clicks = render_clicks(tracks, offs, start, end, len(mix))
        au.save(f"{base}-metronom{ext}", np.clip(mix + clicks[:, None], -1, 1))
        log(f"\nWersja z metronomem: {base}-metronom{ext}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="automix", description="Automatyczny mix utworów klubowych.")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("mix", help="złóż set z utworów (w podanej kolejności)")
    m.add_argument("files", nargs="+")
    m.add_argument("-o", "--output", default="set.mp3", help="plik wynikowy (.mp3/.wav/.flac)")
    m.add_argument("--bpm", type=float, help="tempo setu (domyślnie mediana utworów)")
    m.add_argument("--bars", type=int, default=16, choices=[8, 16, 32],
                   help="długość przejścia w taktach (domyślnie 16)")
    m.add_argument("--click", action="store_true",
                   help="zapisz też wersję z metronomem do sprawdzenia bitów i fraz")
    m.add_argument("--bpm-range", type=float, nargs=2, default=[88, 176], metavar=("OD", "DO"))
    m.set_defaults(func=cmd_mix)

    u = sub.add_parser("ui", help="otwórz interfejs w przeglądarce do dopracowania przejść")
    u.add_argument("files", nargs="+")
    u.add_argument("-o", "--output", default="~/Music/automix/set.mp3")
    u.add_argument("--bpm", type=float)
    u.add_argument("--bars", type=int, default=16, choices=[8, 16, 32])
    u.add_argument("--bpm-range", type=float, nargs=2, default=[88, 176], metavar=("OD", "DO"))
    u.add_argument("--port", type=int, default=8765)
    u.add_argument("--no-browser", action="store_true")
    u.set_defaults(func=cmd_ui)

    a = sub.add_parser("analyze", help="pokaż tempo, bity i frazy utworów")
    a.add_argument("files", nargs="+")
    a.add_argument("--bpm-range", type=float, nargs=2, default=[88, 176], metavar=("OD", "DO"))
    a.set_defaults(func=cmd_analyze)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
