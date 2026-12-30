from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any

from music_decoder.types import TranscribedNote


def _model_path() -> Path:
    """Prefer CoreML / ONNX variants (avoid TF version-mismatch errors on macOS)."""
    from basic_pitch import ICASSP_2022_MODEL_PATH

    model_path: Path = ICASSP_2022_MODEL_PATH
    for suffix in (".mlpackage", ".onnx"):
        candidate = Path(str(ICASSP_2022_MODEL_PATH) + suffix)
        if candidate.exists():
            return candidate
    return model_path


def run_model(wav_path: Path) -> dict[str, Any]:
    """Run the basic-pitch network only; returns raw ``note``/``onset``/``contour`` maps.

    Split from decoding so threshold sweeps can re-decode a cached output.
    """
    from basic_pitch.inference import run_inference

    # basic-pitch's CoreML path print()s per inference window; keep library
    # callers' stdout clean (the CLI additionally guards at the fd level).
    with contextlib.redirect_stdout(sys.stderr):
        out: dict[str, Any] = run_inference(str(wav_path), _model_path())
    return out


def notes_from_events(events: Any) -> list[TranscribedNote]:
    """basic-pitch note events → our notes, sorted by (onset, pitch)."""
    notes = [
        TranscribedNote(
            start_s=float(start),
            end_s=float(end),
            pitch=int(pitch),
            velocity=round(min(127, amplitude * 127)),
            confidence=float(min(1.0, max(0.0, amplitude))),
        )
        for start, end, pitch, amplitude, _bend in events
    ]
    notes.sort(key=lambda n: (n.start_s, n.pitch))
    return notes
