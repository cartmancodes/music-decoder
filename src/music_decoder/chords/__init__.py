"""Chord recognition adapters for the public ``analyze()`` pipeline."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from music_decoder.config.hyperparameters import ChordDetectionParams, try_load_hyperparameters
from music_decoder.dsp.tempwav import temp_wav
from music_decoder.types import BeatGrid, ChordRecognitionResult, ChordSegment

# Minimum beats the template-HMM backend needs (matches its internal threshold).
_MIN_BEATS = 4
_CHROMA_HOP = 512  # librosa's chroma_cqt default, which compute_chroma_with_hpss uses
_HPSS_MARGIN = 8.0


def hpss_chroma(
    samples: np.ndarray[Any, np.dtype[np.float32]], sr: int
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """The chroma chord detection reads: HPSS harmonic part, margin 8.0, hop 512."""
    from music_decoder.dsp.chroma import compute_chroma_with_hpss

    return compute_chroma_with_hpss(samples, sr=sr, hpss_margin=_HPSS_MARGIN)


def detect_with_templates(
    samples: np.ndarray[Any, np.dtype[np.float32]],
    sr: int,
    *,
    chroma: np.ndarray[Any, np.dtype[np.float32]],
    beat_grid: BeatGrid,
    params: ChordDetectionParams,
) -> ChordRecognitionResult:
    """Run ``detect_chords`` on *chroma* (hop 512) with the templated vocabulary.

    *params*' qualities are replaced by the templates' (the YAML's list reads
    ``7`` as a number and is ordered differently, so detect_chords refuses it);
    every other value, the minimum segment length included, is the caller's.
    madmom backends operate on an audio file, not on pre-computed chroma, so
    for them the samples go to a temporary WAV; template_hmm ignores it.
    """
    # Lazy imports: ``music_decoder.chords.api`` pulls in the template-HMM
    # backend on import; keep ``import music_decoder.chords`` itself cheap.
    from music_decoder.chords.api import detect_chords
    from music_decoder.chords.templates import QUALITIES

    params = dataclasses.replace(params, qualities=list(QUALITIES))
    with contextlib.ExitStack() as stack:
        audio_path: Path | None = None
        if params.backend.startswith("madmom"):
            audio_path = stack.enter_context(temp_wav(samples, sr))
        return detect_chords(
            chroma=chroma,
            sr=sr,
            hop_length=_CHROMA_HOP,
            beat_grid=beat_grid,
            params=params,
            audio_path=audio_path,
        )


def _resolve_backend() -> str:
    """Return the chord-detection backend chosen for this run.

    Reads ``config/hyperparameters.yaml`` at call time so a single edit of
    that file can switch the public ``analyze()`` pipeline between the
    DSP-only ``template_hmm`` and madmom's ``madmom_deep_chroma`` without
    a code change. Falls back to ``madmom_deep_chroma`` if the YAML cannot
    be loaded (downstream the dispatcher in ``chords/api.py`` will further
    fall back to ``template_hmm`` when madmom itself is unimportable).
    """
    hp = try_load_hyperparameters()
    if hp is None:
        return "madmom_deep_chroma"
    return hp.chord_detection.backend


def _synthetic_beat_grid(duration_s: float) -> BeatGrid:
    """Build a uniform 4-beat grid spanning *duration_s*.

    Used when the real beat tracker degenerates (silence, sustained chords,
    very short clips) so the chord recognizer can still emit at least one
    segment instead of bailing out with ``degenerate_beat_grid``.
    """
    duration_s = max(float(duration_s), 0.25)
    # Five edges = four equal-width beats spanning [0, duration_s].
    edges = np.linspace(0.0, duration_s, _MIN_BEATS + 1, dtype=float)
    return BeatGrid(
        tempo_bpm=60.0 * _MIN_BEATS / duration_s,
        beat_times_s=edges,
        downbeat_times_s=np.array([edges[0]], dtype=float),
        ts_numerator=4,
        ts_denominator=4,
        ts_confidence=0.0,
        ts_assumed=True,
    )


def recognize_chords(
    samples: np.ndarray[Any, np.dtype[np.float32]],
    sr: int,
    *,
    beat_grid: BeatGrid,
    chroma: np.ndarray[Any, np.dtype[np.float32]] | None = None,
) -> Sequence[ChordSegment]:
    """Run beat-synchronous chord recognition on raw samples.

    Adapter that:
      1. Computes HPSS chroma at the default hop length (512), unless the
         caller already has it and passes it as *chroma*.
      2. Reads the requested backend from ``config/hyperparameters.yaml``.
      3. Calls the chord-detection API; the dispatcher falls back to
         ``template_hmm`` when ``madmom_deep_chroma`` is requested but
         madmom is unimportable.
      4. Unwraps :class:`ChordRecognitionResult` to the bare segment tuple.

    Falls back to a synthetic uniform beat grid spanning the audio when the
    supplied grid is degenerate (fewer than the backend-required beats); this
    keeps short / static / sustained-chord clips from silently producing zero
    segments.
    """
    backend = _resolve_backend()
    if chroma is None:
        chroma = hpss_chroma(samples, sr)

    # If the beat grid degenerates, swap in a synthetic 4-beat grid spanning
    # the audio. This costs us beat-synchronous accuracy on the segmentation
    # boundaries but lets the recognizer emit a label for short/static clips.
    if beat_grid.beat_times_s.size < _MIN_BEATS:
        duration_s = float(samples.shape[-1]) / float(sr) if samples.size else 1.0
        beat_grid = _synthetic_beat_grid(duration_s)

    result = detect_with_templates(
        samples,
        sr,
        chroma=chroma,
        beat_grid=beat_grid,
        params=ChordDetectionParams(
            qualities=[],  # detect_with_templates puts the templated vocabulary in
            hmm_self_transition_prob=0.9,
            no_chord_threshold=0.3,
            min_segment_duration_s=0.25,
            backend=backend,
        ),
    )

    if result.skipped_reason is not None and not result.segments:
        # Final safety net: if the backend still bailed (e.g. chroma window
        # too short), emit a single no-chord segment so downstream consumers
        # always see a well-formed progression.
        duration_s = float(samples.shape[-1]) / float(sr) if samples.size else 0.0
        return (
            ChordSegment(
                start_s=0.0,
                end_s=max(duration_s, 0.25),
                root="N",
                quality="",
                confidence=0.0,
            ),
        )

    return tuple(result.segments)


__all__ = ["detect_with_templates", "hpss_chroma", "recognize_chords"]
