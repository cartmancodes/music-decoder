"""Backend protocol for chord recognition.

The chord-detection module supports multiple recognition backends behind a
common interface:

- ``template_hmm`` — chroma + 97 templates (96 chords and no-chord) + Viterbi
  (pure NumPy).
- ``madmom_deep_chroma`` — madmom's pre-trained DeepChromaProcessor
  + DeepChromaChordRecognitionProcessor.
- ``madmom_cnn`` — madmom's CNN chord features + CRF, with the same output
  conversion as ``madmom_deep_chroma``.

Backends consume different inputs:

- ``template_hmm`` takes the existing chroma matrix and beat grid.
- the madmom backends read the audio file directly through madmom's
  pipeline and ignore ``chroma`` / ``beat_grid``.

The shared ``ChordBackend`` Protocol accepts both. Backend implementations
must accept any combination of arguments and ignore what they don't need.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

from music_decoder.config.hyperparameters import ChordDetectionParams
from music_decoder.types import BeatGrid, ChordRecognitionResult


class ChordBackend(Protocol):
    """Common interface for chord-recognition backends.

    Implementations should be cheap to construct (the pipeline creates one
    per job). Heavy resources (model weights, processor pipelines) should be
    lazy-loaded the first time ``detect`` is called.
    """

    def detect(
        self,
        *,
        chroma: np.ndarray[Any, np.dtype[Any]],
        sr: int,
        hop_length: int,
        beat_grid: BeatGrid,
        params: ChordDetectionParams,
        audio_path: Path | None,
    ) -> ChordRecognitionResult: ...
