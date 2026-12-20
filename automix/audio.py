"""Wczytywanie, zapis i zmiana tempa audio."""
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 44100


def load(path):
    """Wczytuje plik (wav/mp3/flac/aiff) jako float32 (N, 2) w SR."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if sr != SR:
        g = math.gcd(SR, sr)
        data = resample_poly(data, SR // g, sr // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(data)


def save(path, audio):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mp3":
        sf.write(path, audio, SR, format="MP3", subtype="MPEG_LAYER_III")
    elif ext == ".flac":
        sf.write(path, audio, SR, format="FLAC", subtype="PCM_24")
    else:
        sf.write(path, audio, SR, subtype="PCM_24")


def stretch(audio, tempo_ratio):
    """Zmienia tempo o mnożnik tempo_ratio (>1 = szybciej) bez zmiany wysokości.

    Używa Rubber Band (silnik R3). Długość wyniku = len / tempo_ratio.
    """
    if abs(tempo_ratio - 1.0) < 1e-7:
        return audio
    exe = shutil.which("rubberband")
    if not exe:
        raise RuntimeError("Brak programu 'rubberband' (brew install rubberband).")
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "in.wav"), os.path.join(d, "out.wav")
        sf.write(src, audio, SR, subtype="FLOAT")
        subprocess.run(
            [exe, "-q", "-3", "--tempo", f"{tempo_ratio:.10f}", src, dst],
            check=True,
        )
        out, _ = sf.read(dst, dtype="float32", always_2d=True)
    return np.ascontiguousarray(out)
