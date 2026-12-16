"""Strings: the song's strings part rendered by the FluidSynth CLI.

General MIDI String Ensemble 2 from a soundfont, band-limited and faded in
so the strings swell in instead of starting hard.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import numpy.typing as npt

from music_decoder.logging_setup import get_logger
from music_decoder.productionize import dsp
from music_decoder.productionize.config import StringsConfig
from music_decoder.productionize.dsp import Audio
from music_decoder.productionize.instruments import fluid
from music_decoder.productionize.song import ProductionError, Song

_log = get_logger("productionize.strings")


def resolve_soundfont(cfg: StringsConfig) -> Path:
    """The configured soundfont, else the one the rest of the app uses."""
    preferred = Path(cfg.soundfont).expanduser()
    found = fluid.find_soundfont(str(preferred), "strings")
    if found != preferred:
        _log.warning(
            "strings_soundfont_fallback", extra={"wanted": str(preferred), "using": str(found)}
        )
    return found


def write_strings_midi(song: Song, cfg: StringsConfig, path: Path) -> Path:
    return fluid.write_midi(song.strings, cfg.program, song.grid.tempo_bpm, path, "strings")


def fluidsynth_command(
    cfg: StringsConfig, soundfont: Path, midi: Path, wav: Path, sr: int
) -> list[str]:
    return fluid.fluidsynth_command(cfg.fluidsynth_gain, soundfont, midi, wav, sr)


def fade_in(song: Song, cfg: StringsConfig, n_samples: int) -> npt.NDArray[np.float64]:
    """0 before the first strings section, then ``ramp ** curve`` up to 1."""
    sr = song.grid.sample_rate
    gain = np.ones(n_samples)
    sections = song.strings_sections
    if not sections:
        return gain
    start = min(song.section_span(sections[0])[0], n_samples)
    stop = min(start + int(cfg.fade_in_s * sr), n_samples)
    gain[:start] = 0.0
    gain[start:stop] = (np.arange(stop - start) / (cfg.fade_in_s * sr)) ** cfg.fade_in_curve
    return gain


def render_strings(song: Song, cfg: StringsConfig, work_dir: Path, n_samples: int) -> Audio:
    """The dry strings, filtered and faded in (unlevelled)."""
    sr = song.grid.sample_rate
    if not song.strings:
        return np.zeros((n_samples, 2))
    if shutil.which("fluidsynth") is None:
        raise ProductionError(
            "the strings need the fluidsynth command-line tool "
            "(brew install fluidsynth / apt install fluidsynth)"
        )
    soundfont = resolve_soundfont(cfg)
    out = fluid.render_notes(
        song.strings,
        cfg.program,
        song.grid.tempo_bpm,
        soundfont,
        cfg.fluidsynth_gain,
        work_dir,
        "strings",
        sr,
        n_samples,
    )
    out = dsp.butter(out, "highpass", cfg.highpass_hz, sr)
    out = dsp.butter(out, "lowpass", cfg.lowpass_hz, sr)
    faded: Audio = out * fade_in(song, cfg, n_samples)[:, None]
    return faded
