"""Acceptance check: a `--beat boom-bap` render against the spike's render of the same take.

Usage: compare.py NEW_DIR NEW_NAME SPIKE_DIR SPIKE_NAME TAKE_DIR TEMPO

Each render folder holds the stems and `<NAME>.wav` that `productionize` writes. The
section spans come from the take laid over the boom-bap beat's form at TEMPO, so
nothing is hard-coded. Measured on hook 1, hook 2 and the verse (without its break
bar), as the spike's comparison did:

  bass, lead, music   stem RMS against the drums' RMS (music: pad + pluck + fx)
  kick peak           median peak of the step-8 kick against the drums' RMS
  snare vs kick       median peak and RMS of the step-12 snare against the step-8 kick
  hat vs snare        the step-2 hat against the snare, both in 1.5-9 kHz
  master              integrated LUFS and crest of the whole WAV

Exits 1 if any measure differs from the spike's by more than 1.5 dB.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from music_decoder.productionize.api import resolve_poprap_song
from music_decoder.productionize.config import PopRapConfig
from music_decoder.productionize.master import loudness

TOLERANCE_DB = 1.5


def _mono(path: Path) -> tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return x.mean(axis=1), sr


def _db(v: float) -> float:
    return float(20 * np.log10(v + 1e-12))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def _band(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    out: np.ndarray = sosfiltfilt(butter(4, [lo, hi], btype="band", fs=sr, output="sos"), x)
    return out


def measure(
    folder: Path,
    name: str,
    spans: dict[str, tuple[float, float]],
    step_s: float,
    stem_prefix: str = "",
):
    stems = {
        k: _mono(folder / f"{stem_prefix}stem_{k}.wav")
        for k in ("drums", "808", "lead", "pad", "pluck", "fx")
    }
    sr = stems["drums"][1]
    out: dict[str, float] = {}
    for label, (a_s, z_s) in spans.items():
        a, z = int(a_s * sr), int(z_s * sr)
        d, b, v = (stems[k][0][a:z] for k in ("drums", "808", "lead"))
        music = sum(stems[k][0][a:z] for k in ("pad", "pluck", "fx"))
        drums = _rms(d)
        out[f"{label}: bass vs drums"] = _db(_rms(b) / drums)
        out[f"{label}: lead vs drums"] = _db(_rms(v) / drums)
        out[f"{label}: music vs drums"] = _db(_rms(music) / drums)
        bars = int((z_s - a_s) / (16 * step_s))

        def hit(step: int, length: float, k: int, x: np.ndarray = d) -> np.ndarray:
            t = (k * 16 + step) * step_s
            return x[int(t * sr) : int((t + length) * sr)]

        kick_peak = np.median([np.abs(hit(8, 0.1, k)).max() for k in range(bars)])
        snare_peak = np.median([np.abs(hit(12, 0.1, k)).max() for k in range(bars)])
        kick_rms = np.median([_rms(hit(8, 0.1, k)) for k in range(bars)])
        snare_rms = np.median([_rms(hit(12, 0.1, k)) for k in range(bars)])
        hats = _band(d, sr, 1500, 9000)
        hat = np.median([_rms(hit(2, 0.06, k, hats)) for k in range(bars)])
        snare_hi = np.median([_rms(hit(12, 0.06, k, hats)) for k in range(bars)])
        out[f"{label}: kick peak vs drums RMS"] = _db(kick_peak / drums)
        out[f"{label}: snare vs kick, peak"] = _db(snare_peak / kick_peak)
        out[f"{label}: snare vs kick, RMS"] = _db(snare_rms / kick_rms)
        out[f"{label}: hat vs snare"] = _db(hat / snare_hi)
    master, sr = sf.read(str(folder / f"{name}.wav"), dtype="float64", always_2d=True)
    out["master LUFS"] = loudness(master, sr)
    out["master crest"] = _db(np.abs(master).max() / _rms(master))
    return out


def main(argv: list[str]) -> int:
    new_dir, new_name, spike_dir, spike_name, take, tempo = argv
    song = resolve_poprap_song(
        Path(take), cfg=PopRapConfig(beat="boom-bap"), tempo_bpm=float(tempo)
    )
    bar = song.grid.bar_s
    spans: dict[str, tuple[float, float]] = {}
    for s in song.sections:
        if s.role in ("hook", "verse"):
            bars = s.bars - 1 if s.drums == "drop" else s.bars
            spans[s.name] = (s.start_bar * bar, (s.start_bar + bars) * bar)
    # A production's stems carry its name; the spike's own render has plain ones.
    new = measure(Path(new_dir), new_name, spans, song.grid.step_s, f"{new_name}_")
    old = measure(Path(spike_dir), spike_name, spans, song.grid.step_s)
    worst = 0.0
    for key, value in new.items():
        diff = value - old[key]
        worst = max(worst, abs(diff))
        flag = "  <-- over" if abs(diff) > TOLERANCE_DB else ""
        print(f"{key:34s} new {value:7.2f}  spike {old[key]:7.2f}  diff {diff:+6.2f}{flag}")
    print(f"largest difference {worst:.2f} dB (tolerance {TOLERANCE_DB} dB)")
    return 0 if worst <= TOLERANCE_DB else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
