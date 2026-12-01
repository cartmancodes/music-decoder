"""The pop-rap boom-bap beat's kit: kick, snare, hat and bass, all synthesised.

Built to the numbers measured on the second reference (youtube tTA4d3__n28,
88 bpm); none of its audio is used. Copied exactly from the spike
``spikes/boombap-beat/sounds.py``:

- kick: an 808-style boom, ~92 Hz at the hit sliding to 42 Hz by 130 ms, level
  flat for ~140 ms then gone by 300 ms, no click, second harmonic 17 dB down
- snare: short, fat and dry, body at ~200 Hz, noise roughly flat from 150 Hz to
  6 kHz, 20 dB down after ~110 ms
- hat: a 60 ms tick of 3-9 kHz noise
- bass: a held sub note with a strong second harmonic (-5 dB), cut dead after
  its length

Every clip is mono float64, peak-normalised to 1. Noise comes from the caller's
generator, so a clip is reproducible per generator.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from music_decoder.productionize.config import BoomBapBeatConfig
from music_decoder.productionize.dsp import Audio

_KICK_S = 0.5
_SNARE_S = 0.3
_HAT_S = 0.06
_BASS_TAIL_S = 0.08  # room after a bass note's length for its release


def _bandpass(x: Audio, sr: int, lo: float, hi: float) -> Audio:
    out: Audio = sosfilt(butter(2, [lo, hi], btype="band", fs=sr, output="sos"), x)
    return out


def kick(sr: int) -> Audio:
    """The boom: a falling sine with three quiet harmonics, flat then gone."""
    n = int(_KICK_S * sr)
    t = np.arange(n) / sr
    f = 42.0 + 50.0 * np.exp(-((t / 0.042) ** 1.3))
    ph = 2 * np.pi * np.cumsum(f) / sr
    top = np.exp(-((t / 0.150) ** 8))
    tail = 0.28 * np.exp(-np.maximum(t - 0.14, 0.0) / 0.085)
    amp = np.maximum(top, tail) * np.minimum(1.0, t / 0.003)
    x = (
        np.sin(ph) + 0.14 * np.sin(2 * ph + 0.6) + 0.035 * np.sin(3 * ph) + 0.02 * np.sin(4 * ph)
    ) * amp
    out: Audio = x / np.abs(x).max()
    return out


def snare(sr: int, rng: np.random.Generator) -> Audio:
    """A pitched body under three band-passed noise layers, each a crack and a short tail."""
    n = int(_SNARE_S * sr)
    t = np.arange(n) / sr

    def env(fast: float, t_fast: float, t_slow: float) -> Audio:
        e: Audio = fast * np.exp(-t / t_fast) + (1.0 - fast) * np.exp(-t / t_slow)
        return e

    f = 200.0 + 60.0 * np.exp(-t / 0.012)
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) + 0.45 * np.sin(2 * np.pi * 331.0 * t + 1.0)
    w = rng.standard_normal(n)
    x = (
        0.8 * body * env(0.5, 0.005, 0.042)
        + 3.2 * _bandpass(w, sr, 230, 850) * env(0.4, 0.008, 0.048)
        + 1.5 * _bandpass(w, sr, 850, 3000) * env(0.2, 0.01, 0.058)
        + 0.8 * _bandpass(w, sr, 3000, 5500) * env(0.0, 0.01, 0.055)
    )
    x *= np.minimum(1.0, t / 0.0008) * np.exp(-((t / 0.17) ** 4))
    x = np.tanh(1.3 * x / np.abs(x).max())
    x = sosfilt(butter(2, 9500, btype="low", fs=sr, output="sos"), x)
    out: Audio = x / np.abs(x).max()
    return out


def hat(sr: int, rng: np.random.Generator) -> Audio:
    """A short tick of 3-9 kHz noise."""
    n = int(_HAT_S * sr)
    t = np.arange(n) / sr
    x = _bandpass(rng.standard_normal(n), sr, 3000, 9000) * np.exp(-t / 0.012)
    out: Audio = x / np.abs(x).max()
    return out


def bass(
    pitch: float,
    length_s: float,
    sr: int,
    cfg: BoomBapBeatConfig,
    start_pitch: float | None = None,
) -> Audio:
    """A held additive sub note at MIDI ``pitch``, gliding in from ``start_pitch``
    when given, cut ``cfg.bass_release_s`` after ``length_s``."""
    n = int((length_s + _BASS_TAIL_S) * sr)
    t = np.arange(n) / sr
    start = pitch if start_pitch is None else start_pitch
    note = pitch + (start - pitch) * np.exp(-t / cfg.bass_glide_s)
    ph = 2 * np.pi * np.cumsum(440.0 * 2.0 ** ((note - 69.0) / 12.0)) / sr
    gains = [10 ** (d / 20) for d in cfg.bass_harmonics_db]
    tone = sum(a * np.sin(k * ph) for k, a in enumerate(gains, start=1))
    amp = np.minimum(1.0, t / cfg.bass_attack_s) * np.where(
        t > length_s, np.exp(-(t - length_s) / cfg.bass_release_s), 1.0
    )
    out: Audio = tone / np.abs(tone).max() * amp
    return out
