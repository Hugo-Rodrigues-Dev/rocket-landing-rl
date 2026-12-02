"""Analyser la musique de la démo : tempo, grille des temps, premiers temps de mesure, drops, énergie.

    uv run python demo/export/analyze_music.py demo/web/public/audio/music.mp3

Écrit `music.json` à côté du fichier : le visualiseur cale le drop principal sur le contact de la fusée
avec le pont et fait vivre l'image sur les temps. Décodage par ffmpeg, analyse en numpy (aucune dépendance
ajoutée).

- tempo : autocorrélation de l'enveloppe d'attaques, affinée au centième de BPM ;
- grille : phase qui maximise l'énergie des attaques sur toute la durée ;
- drops : temps où l'énergie des 4 temps suivants dépasse de 60 % celle des 8 précédents et atteint le
  niveau des passages les plus forts ; le premier drop fixe la phase des mesures (premier temps) ;
- énergie : RMS lissée à 20 Hz, normalisée (pour les effets qui suivent l'intensité du morceau).
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

SR = 22050
HOP = 512
FPS = SR / HOP


def decode(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def envelopes(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RMS et attaques (flux spectral), une valeur par trame de HOP échantillons."""
    n = 2048
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::HOP]
    spectrum = np.log1p(10 * np.abs(np.fft.rfft(frames * np.hanning(n).astype(np.float32), axis=1)))
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    rise = np.maximum(0, np.diff(spectrum, axis=0, prepend=spectrum[:1]))
    return rms, rise.sum(axis=1)


def grid_score(onsets: np.ndarray, period: float, phase: float) -> float:
    beats = np.arange(phase, len(onsets) / FPS, period)
    return float(onsets[np.clip((beats * FPS).astype(int), 0, len(onsets) - 1)].sum())


def beat_grid(onsets: np.ndarray) -> tuple[float, float]:
    """(BPM, instant du premier temps) qui collent le mieux aux attaques."""
    o = onsets - onsets.mean()
    ac = np.correlate(o, o, "full")[len(o) - 1 :]
    lags = np.arange(len(ac)) / FPS
    window = (lags > 60 / 180) & (lags < 60 / 70)
    coarse = 60 / lags[window][np.argmax(ac[window])]
    best = (0.0, coarse, 0.0)
    for bpm in np.arange(coarse - 1.0, coarse + 1.0, 0.01):
        period = 60 / bpm
        for phase in np.arange(0, period, 0.005):
            score = grid_score(onsets, period, phase)
            if score > best[0]:
                best = (score, float(bpm), float(phase))
    return best[1], best[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyser la musique de la démo")
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()

    x = decode(args.audio)
    rms, onsets = envelopes(x)
    duration = len(x) / SR
    bpm, phase = beat_grid(onsets)
    period = 60 / bpm
    beats = np.arange(phase, duration, period)

    # énergie temps par temps ; drop = temps où l'énergie des 4 temps suivants dépasse nettement celle des 8
    # précédents, et atteint le niveau des passages les plus forts du morceau
    frame = (beats * FPS).astype(int)
    per_beat = np.array([rms[a:b].mean() for a, b in zip(frame[:-1], frame[1:], strict=True)])
    loud = np.convolve(per_beat, np.ones(8) / 8, "same").max()
    candidates = []
    for k in range(8, len(per_beat) - 8):
        after, before = per_beat[k : k + 4].mean(), per_beat[k - 8 : k].mean()
        if after > 1.6 * before and per_beat[k : k + 8].mean() > 0.8 * loud:
            candidates.append((after / before, k))
    drops: list[float] = []
    for _, k in sorted(candidates, reverse=True):
        if all(abs(beats[k] - d) > 20 for d in drops):
            drops.append(float(beats[k]))
    drops.sort()
    # un drop tombe sur un premier temps : le premier fixe la phase des mesures, les suivants sont calés
    # sur le premier temps de mesure qui suit leur détection (la montée précède la frappe)
    main_drop = drops[0] if drops else float(beats[0])
    bar = 4 * period
    bar0 = main_drop - np.floor((main_drop - beats[0]) / bar + 1e-6) * bar
    drops = [main_drop] + [float(bar0 + np.ceil((d - bar0) / bar - 1e-6) * bar) for d in drops[1:]]

    step = int(FPS / 20)
    energy = np.convolve(rms, np.ones(step * 4) / (step * 4), "same")[::step]
    energy = energy / energy.max()
    out = {
        "duration": round(duration, 3),
        "bpm": round(bpm, 3),
        "beat0": round(phase, 4),
        "bar0": round(float(bar0), 4),
        "drops": [round(d, 3) for d in drops],
        "energy": {"rate": 20, "values": [round(float(e), 3) for e in energy]},
    }
    target = args.audio.with_name("music.json")
    target.write_text(json.dumps(out))
    print(f"{target} : {bpm:.2f} BPM, premier temps de mesure {bar0:.3f} s, drops {out['drops']}")


if __name__ == "__main__":
    main()
