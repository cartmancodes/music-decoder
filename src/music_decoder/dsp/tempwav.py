"""16-bit WAV output: the shared writer and the temp WAV file-based models (madmom) read."""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.io.wavfile as wavfile


def write_wav_pcm16(
    path: Path,
    audio: npt.NDArray[Any],
    sr: int,
    *,
    peak: float | None = None,
) -> None:
    """Write *audio* to *path* as 16-bit PCM, optionally peak-normalised first.

    With *peak*, the signal is scaled so its absolute maximum is *peak* (a silent
    signal is divided by 1.0, so it stays silent). Without it the samples are
    written as given, so they must already lie within [-1, 1].
    """
    if peak is not None:
        top = float(np.max(np.abs(audio)) or 1.0)
        audio = (audio / top * peak).astype(np.float32)
    wavfile.write(str(path), sr, (audio * 32767).astype(np.int16))


@contextlib.contextmanager
def temp_wav(samples: np.ndarray[Any, np.dtype[Any]], sr: int) -> Iterator[Path]:
    """Yield the path of a temp WAV holding *samples*; deleted on exit."""
    fd, name = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    path = Path(name)
    try:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
        wavfile.write(str(path), sr, pcm)
        yield path
    finally:
        with contextlib.suppress(OSError):
            path.unlink()
