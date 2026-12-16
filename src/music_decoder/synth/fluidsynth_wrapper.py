from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import numpy as np
import pretty_midi

from music_decoder.dsp.tempwav import write_wav_pcm16


class SynthBackend(StrEnum):
    SINE = "sine"
    FLUIDSYNTH = "fluidsynth"


def synthesize_midi_to_wav(
    midi_path: Path,
    output_wav: Path,
    *,
    sr: int = 22050,
    backend: SynthBackend = SynthBackend.SINE,
    soundfont_path: Path | None = None,
) -> Path:
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    if backend == SynthBackend.FLUIDSYNTH and soundfont_path is not None:
        audio = pm.fluidsynth(fs=sr, sf2_path=str(soundfont_path))
    else:
        audio = pm.synthesize(fs=sr)
    audio = audio.astype(np.float32)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    write_wav_pcm16(output_wav, audio, sr, peak=0.9)
    return output_wav
