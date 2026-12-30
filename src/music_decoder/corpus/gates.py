"""Quality gates: whether an extracted, labelled song is fit to train on (spec 4.5).

A song fails, for each reason that holds, in this order:

- ``meter``: the analysis's meter is not ``cfg.meter``.
- ``tempo_drift``: ``std(diff(beats)) / median(diff(beats))`` over the tracked beats exceeds
  ``cfg.max_tempo_drift``; fewer than two beats, or a median gap that is not positive,
  measure as infinite drift.
- ``coverage``: the share of bars, from the first bar a note sounds in to the last, in which
  a note sounds is below ``cfg.min_coverage``. An instrumental or near-instrumental video
  leaves only stray bits in the vocal stem and fails here (Review Focus 1).
- ``key_margin``: the key's margin over the runner-up is below ``cfg.min_key_margin``.
- ``windows``: fewer than ``cfg.min_windows`` of ``tune_corpus.window_starts`` open an 8-bar
  window holding at least ``MIN_WINDOW_NOTES`` notes. The song's phrases are read as given,
  so label them first (:func:`music_decoder.corpus.phrases.label_phrases`).
- ``range``: the 5th or 95th percentile of the pitches lies outside
  ``[cfg.pitch_lo, cfg.pitch_hi]``; a song without notes fails too.

Every measure is reported, passed or not, as a float.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from music_decoder.compose.tune_corpus import (
    MIN_WINDOW_NOTES,
    SIXTEENTHS_PER_BAR,
    Song,
    window_starts,
)
from music_decoder.compose.tune_metrics import WINDOW_BARS
from music_decoder.corpus.analysis import Analysis
from music_decoder.corpus.phrases import sounding_bars


@dataclass(frozen=True)
class GateConfig:
    meter: int = 4
    max_tempo_drift: float = 0.10
    min_coverage: float = 0.6
    min_key_margin: float = 0.0
    min_windows: int = 2
    pitch_lo: int = 45
    pitch_hi: int = 84


DEFAULT_GATES = GateConfig()


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: tuple[str, ...]
    measures: dict[str, float]


def tempo_drift(beat_times_s: object) -> float:
    gaps = np.diff(np.asarray(beat_times_s, dtype=np.float64))
    median = float(np.median(gaps)) if len(gaps) else 0.0
    if median <= 0:
        return math.inf
    return float(np.std(gaps)) / median


def coverage(song: Song) -> float:
    bars = sounding_bars(song.notes)
    if not bars:
        return 0.0
    return len(bars) / (max(bars) - min(bars) + 1)


def window_count(song: Song) -> int:
    """Windows from ``window_starts`` that hold at least ``MIN_WINDOW_NOTES`` notes."""
    onsets = [n.onset for n in song.notes]
    span = WINDOW_BARS * SIXTEENTHS_PER_BAR
    return sum(
        sum(start * SIXTEENTHS_PER_BAR <= t < start * SIXTEENTHS_PER_BAR + span for t in onsets)
        >= MIN_WINDOW_NOTES
        for start in window_starts(song)
    )


def check(song: Song, a: Analysis, cfg: GateConfig = DEFAULT_GATES) -> GateResult:
    """Every gate on ``song`` (phrases labelled) and its analysis ``a``."""
    pitches = [n.pitch for n in song.notes]
    if pitches:
        p5, p95 = (float(v) for v in np.percentile(pitches, [5, 95]))
    else:
        p5 = p95 = math.nan
    measures = {
        "meter": float(a.meter),
        "tempo_drift": tempo_drift(a.beat_times_s),
        "coverage": coverage(song),
        "key_margin": float(a.key_margin),
        "windows": float(window_count(song)),
        "pitch_p5": p5,
        "pitch_p95": p95,
    }
    failed = {
        "meter": a.meter != cfg.meter,
        "tempo_drift": not measures["tempo_drift"] <= cfg.max_tempo_drift,
        "coverage": measures["coverage"] < cfg.min_coverage,
        "key_margin": measures["key_margin"] < cfg.min_key_margin,
        "windows": measures["windows"] < cfg.min_windows,
        "range": not (cfg.pitch_lo <= p5 and p95 <= cfg.pitch_hi),
    }
    reasons = tuple(reason for reason, bad in failed.items() if bad)
    return GateResult(passed=not reasons, reasons=reasons, measures=measures)
