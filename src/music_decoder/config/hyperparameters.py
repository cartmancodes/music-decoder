from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from music_decoder.logging_setup import get_logger
from music_decoder.paths import bundled_config

_log = get_logger("config.hyperparameters")


@dataclass(frozen=True)
class BasicPitchParams:
    onset_threshold: float
    frame_threshold: float
    minimum_note_length_ms: int
    minimum_frequency_hz: float
    maximum_frequency_hz: float
    # basic-pitch's "melodia trick": extend notes along high-energy frames
    # that had no onset. True reproduces basic-pitch's own default.
    melodia_trick: bool = True


@dataclass(frozen=True)
class PostProcessingParams:
    min_note_duration_s: float
    same_pitch_merge_gap_s: float
    rhythmic_snap_confidence_threshold: float
    # Apply merge_same_pitch + drop_short_notes to transcribed notes.
    enabled: bool = False


@dataclass(frozen=True)
class KeyDetectionParams:
    # "profile" — Krumhansl-Kessler / Temperley consensus on mean chroma.
    # "cnn" — madmom CNNKeyRecognitionProcessor (falls back to "profile").
    # "fusion" — late fusion of both profiles, madmom's CNN (given the samples)
    # and the chords' diatonic fit (falls back to "profile" with no cue).
    backend: str = "profile"


@dataclass(frozen=True)
class BeatTrackingParams:
    # "librosa" — onset-envelope dynamic programming; downbeats = beats[::4].
    # "madmom" — RNN + DBN joint beat/downbeat tracker (falls back to librosa).
    backend: str = "librosa"


@dataclass(frozen=True)
class ChordDetectionParams:
    qualities: list[str]
    hmm_self_transition_prob: float
    no_chord_threshold: float
    min_segment_duration_s: float
    # A YAML without this key gets "template_hmm"; when the YAML cannot be
    # loaded, analyze() uses "madmom_deep_chroma" (chords._resolve_backend).
    # "template_hmm" — chroma + 97 templates (96 chords and no-chord) + Viterbi
    # (always available).
    # "madmom_deep_chroma", "madmom_cnn" — madmom's pre-trained pipelines (need
    # audio_path and an importable madmom; fall back to template_hmm otherwise).
    backend: str = "template_hmm"


@dataclass(frozen=True)
class TabAssignmentParams:
    weights: dict[str, float]
    max_fret: int


@dataclass(frozen=True)
class HyperparameterSet:
    id: str
    basic_pitch: BasicPitchParams
    post_processing: PostProcessingParams
    key_detection: KeyDetectionParams
    beat_tracking: BeatTrackingParams
    chord_detection: ChordDetectionParams
    tab_assignment: TabAssignmentParams


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    if key not in raw or not isinstance(raw[key], dict):
        raise ValueError(f"hyperparameters missing section: {key}")
    return raw[key]  # type: ignore[no-any-return]


# Per-section defaults applied when a key is missing in the YAML. Keeps the
# v2 YAML free of plumbing-only fields (e.g. `hmm_self_transition_prob`)
# while still letting `load_hyperparameters()` succeed against the canonical
# `config/hyperparameters.yaml`. The defaults match what each adapter pins
# in code today.
_DEFAULTS: dict[str, dict[str, Any]] = {
    "chord_detection": {
        "hmm_self_transition_prob": 0.9,
        "no_chord_threshold": 0.3,
    },
}


def _build(cls: type, raw_section: dict[str, Any], defaults: dict[str, Any]) -> Any:
    """Construct a frozen-dataclass section, falling back to defaults for
    fields the YAML omits. Unknown keys are dropped silently."""
    allowed = {f.name for f in fields(cls)}
    merged = {**defaults, **{k: v for k, v in raw_section.items() if k in allowed}}
    return cls(**{k: v for k, v in merged.items() if k in allowed})


_PROJECT_ROOT_HP = bundled_config("hyperparameters.yaml")


def load_hyperparameters(path: Path | None = None) -> HyperparameterSet:
    """Load the pinned hyperparameter set.

    With no argument resolves ``$MUSIC_DECODER_HYPERPARAMETERS`` if set, else
    the project-root ``config/hyperparameters.yaml``
    so call sites inside the public adapters can read the YAML at call time
    without juggling paths. Missing optional fields fall back to per-section
    defaults (see ``_DEFAULTS``); a missing top-level ``id`` is still an error.
    """
    if path is None:
        env = os.environ.get("MUSIC_DECODER_HYPERPARAMETERS")
        path = Path(env) if env else _PROJECT_ROOT_HP
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict) or "id" not in raw:
        raise ValueError("hyperparameters yaml must have a top-level 'id'")
    return HyperparameterSet(
        id=str(raw["id"]),
        basic_pitch=_build(BasicPitchParams, _section(raw, "basic_pitch"), {}),
        post_processing=_build(PostProcessingParams, _section(raw, "post_processing"), {}),
        key_detection=_build(KeyDetectionParams, _section(raw, "key_detection"), {}),
        beat_tracking=_build(BeatTrackingParams, _section(raw, "beat_tracking"), {}),
        chord_detection=_build(
            ChordDetectionParams,
            _section(raw, "chord_detection"),
            _DEFAULTS["chord_detection"],
        ),
        tab_assignment=_build(TabAssignmentParams, _section(raw, "tab_assignment"), {}),
    )


def try_load_hyperparameters(*, quiet: bool = False) -> HyperparameterSet | None:
    """``load_hyperparameters()`` for call sites with their own fallback.

    Logs ``hyperparameters_load_failed`` and returns ``None`` on any error;
    ``quiet=True`` skips the log, for the call sites that have always failed
    silently (the tab weights and the analysis result's set id).
    Not cached: the file is chosen per call (``$MUSIC_DECODER_HYPERPARAMETERS``).
    """
    try:
        return load_hyperparameters()
    except Exception as e:
        if not quiet:
            _log.warning("hyperparameters_load_failed", extra={"error": str(e)})
        return None
