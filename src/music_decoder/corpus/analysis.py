"""Heavy analysis of one song's audio, kept as a small non-audio ``.npz``.

Demucs splits the mix into vocals and accompaniment. The vocals give a pitch contour (pyin at
16 kHz, 10 ms hop, 65-1,047 Hz, then a 5-frame median filter) and basic-pitch notes; the mix
gives madmom's beats, downbeats and meter; the accompaniment's chroma gives the chords and then
the key, which uses the chords as a cue, as in the package's own ``analyze``.

Each step can be swapped through :class:`AnalysisSteps`, so tests run without models. The saved
file holds only frame-rate and event arrays plus a JSON ``meta`` string; nothing audio-rate.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import sys
import tempfile
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from music_decoder.errors import BeatTrackingError
from music_decoder.types import FLAT_TO_SHARP, VALID_TONICS, BeatGrid, ChordSegment, KeyEstimate

ANALYSIS_VERSION = 1
CONTOUR_HOP_S = 0.01

_CONTOUR_SR = 16_000
_FMIN_HZ = 65.0
_FMAX_HZ = 1_047.0
_MEDIAN_FRAMES = 5
_CHROMA_HOP = 512  # librosa's chroma_cqt default, which compute_chroma_with_hpss uses
_HPSS_MARGIN = 8.0  # the package's analyze() chroma setting

F32 = np.ndarray[Any, np.dtype[np.float32]]
U8 = np.ndarray[Any, np.dtype[np.uint8]]
F64 = np.ndarray[Any, np.dtype[np.float64]]
ChordRow = tuple[float, float, int, str]


@dataclass(frozen=True)
class Analysis:
    video_id: str
    duration_s: float
    contour_hop_s: float
    f0_midi: F32  # [T], NaN where unvoiced
    voiced_prob: U8  # [T], probability scaled to 0-255
    bp_notes: F32  # [N, 4]: start_s, end_s, midi, amplitude
    beat_times_s: F64
    downbeat_times_s: F64
    meter: int
    tempo_bpm: float
    key_tonic_pc: int
    key_mode: Literal["major", "minor"]
    key_margin: float
    chords: list[ChordRow]  # (start_s, end_s, root pc or -1 for no chord, quality)


@dataclass(frozen=True)
class AnalysisSteps:
    """The replaceable steps. Audio arrays are mono float32 at the loaded sample rate."""

    vocals: Callable[[F32, int], tuple[F32, F32]]  # mix -> (vocals, accompaniment)
    contour: Callable[[F32, int], tuple[F32, U8]]  # vocals -> (f0_midi, voiced_prob)
    bp_notes: Callable[[F32, int], F32]  # vocals -> [N, 4]
    beats: Callable[[F32, int], BeatGrid | None]  # mix -> grid, None if no beats
    chroma: Callable[[F32, int], F32]  # accompaniment -> (12, frames)
    chords: Callable[[F32, int, F32, BeatGrid], Sequence[ChordSegment]]
    key: Callable[[F32, int, F32, Sequence[ChordSegment]], KeyEstimate]


def _separate(samples: F32, sr: int) -> tuple[F32, F32]:
    from music_decoder.separation.demucs import separate_vocals

    return separate_vocals(samples, sr)


def _median_filter(f0: F32) -> F32:
    """5-frame median over the voiced frames around each voiced frame; unvoiced stay NaN."""
    half = _MEDIAN_FRAMES // 2
    padded = np.pad(f0, half, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, _MEDIAN_FRAMES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
        out: F32 = np.nanmedian(windows, axis=1).astype(np.float32)
    out[np.isnan(f0)] = np.nan
    return out


def _pyin_contour(vocals: F32, sr: int) -> tuple[F32, U8]:
    import librosa

    y = librosa.resample(vocals.astype(np.float32), orig_sr=sr, target_sr=_CONTOUR_SR)
    f0_hz, _, prob = librosa.pyin(
        y,
        fmin=_FMIN_HZ,
        fmax=_FMAX_HZ,
        sr=_CONTOUR_SR,
        frame_length=1024,
        hop_length=round(CONTOUR_HOP_S * _CONTOUR_SR),
    )
    f0_midi = librosa.hz_to_midi(f0_hz).astype(np.float32)
    voiced = np.clip(np.round(np.nan_to_num(prob) * 255), 0, 255).astype(np.uint8)
    return _median_filter(f0_midi), voiced


def _basic_pitch_notes(vocals: F32, sr: int) -> F32:
    from basic_pitch.inference import predict

    from music_decoder.dsp.tempwav import temp_wav
    from music_decoder.transcription.basic_pitch_wrapper import _model_path

    # basic-pitch's CoreML path print()s per window; keep stdout clean as the wrapper does.
    with temp_wav(vocals, sr) as path, contextlib.redirect_stdout(sys.stderr):
        _, _, events = predict(
            str(path),
            model_or_model_path=_model_path(),
            minimum_frequency=_FMIN_HZ,
            maximum_frequency=_FMAX_HZ,
        )
    rows = sorted((float(s), float(e), float(p), float(a)) for s, e, p, a, _bend in events)
    return np.asarray(rows, dtype=np.float32).reshape(-1, 4)


def _beats(samples: F32, sr: int) -> BeatGrid | None:
    from music_decoder.dsp.beats_madmom import track_beats_madmom

    return track_beats_madmom(samples, sr)


def _chroma(samples: F32, sr: int) -> F32:
    from music_decoder.dsp.chroma import compute_chroma_with_hpss

    return compute_chroma_with_hpss(samples, sr=sr, hpss_margin=_HPSS_MARGIN)


def _chords(samples: F32, sr: int, chroma: F32, grid: BeatGrid) -> Sequence[ChordSegment]:
    from music_decoder.chords.api import detect_chords
    from music_decoder.chords.templates import QUALITIES
    from music_decoder.config.hyperparameters import load_hyperparameters
    from music_decoder.dsp.tempwav import temp_wav

    # The YAML's quality list reads `7` as a number and is ordered differently from the
    # templates, so detect_chords refuses it; the templated vocabulary is what every chord
    # backend uses, as in chords.recognize_chords.
    params = dataclasses.replace(load_hyperparameters().chord_detection, qualities=list(QUALITIES))
    with contextlib.ExitStack() as stack:
        audio_path = None
        if params.backend.startswith("madmom"):  # madmom backends read an audio file
            audio_path = stack.enter_context(temp_wav(samples, sr))
        result = detect_chords(
            chroma=chroma,
            sr=sr,
            hop_length=_CHROMA_HOP,
            beat_grid=grid,
            params=params,
            audio_path=audio_path,
        )
    return result.segments


def _key(samples: F32, sr: int, chroma: F32, chords: Sequence[ChordSegment]) -> KeyEstimate:
    from music_decoder.key import estimate_key

    return estimate_key(chroma, samples=samples, sr=sr, chords=chords)


DEFAULT_STEPS = AnalysisSteps(
    vocals=_separate,
    contour=_pyin_contour,
    bp_notes=_basic_pitch_notes,
    beats=_beats,
    chroma=_chroma,
    chords=_chords,
    key=_key,
)


def _pc(name: str) -> int:
    return VALID_TONICS.index(FLAT_TO_SHARP.get(name, name))


def _chord_row(seg: ChordSegment) -> ChordRow:
    root = -1 if seg.root == "N" else _pc(seg.root)
    return (float(seg.start_s), float(seg.end_s), root, str(seg.quality))


@contextlib.contextmanager
def _temp_files_in(folder: Path | None) -> Iterator[None]:
    """Point Python's temp folder at ``folder`` for the block, then put the old one back.

    Every temp file the steps write (the decoded input, the stems handed to madmom, the key
    CNN and basic-pitch) goes through ``tempfile``, so a killed process leaves them in the
    song's own folder, where the start-up sweep finds them. Process-wide: one analysis at a
    time per process.
    """
    if folder is None:
        yield
        return
    previous = tempfile.tempdir
    tempfile.tempdir = str(folder)
    try:
        yield
    finally:
        tempfile.tempdir = previous


def analyze(
    wav: Path,
    video_id: str,
    *,
    steps: AnalysisSteps = DEFAULT_STEPS,
    tmp_dir: Path | None = None,
) -> Analysis:
    """Analyse one song's audio file; raises :class:`BeatTrackingError` when no beats are found.

    With ``tmp_dir`` (the song's folder under the data root's ``tmp/``) every temp file of the
    analysis is written there instead of the system temp folder.
    """
    with _temp_files_in(tmp_dir):
        return _analyze(wav, video_id, steps)


def _analyze(wav: Path, video_id: str, steps: AnalysisSteps) -> Analysis:
    from music_decoder.ingest.audio_file import load_audio_file

    loaded = load_audio_file(wav)
    mix, sr = loaded.samples.astype(np.float32), loaded.sr

    grid = steps.beats(mix, sr)
    if grid is None:
        raise BeatTrackingError(f"{video_id}: no beats found")
    vocals, accompaniment = steps.vocals(mix, sr)
    f0_midi, voiced_prob = steps.contour(vocals, sr)
    bp_notes = steps.bp_notes(vocals, sr)
    chroma = steps.chroma(accompaniment, sr)
    segments = steps.chords(accompaniment, sr, chroma, grid)
    key = steps.key(accompaniment, sr, chroma, segments)

    return Analysis(
        video_id=video_id,
        duration_s=float(loaded.duration_s),
        contour_hop_s=CONTOUR_HOP_S,
        f0_midi=np.asarray(f0_midi, dtype=np.float32),
        voiced_prob=np.asarray(voiced_prob, dtype=np.uint8),
        bp_notes=np.asarray(bp_notes, dtype=np.float32).reshape(-1, 4),
        beat_times_s=np.asarray(grid.beat_times_s, dtype=np.float64),
        downbeat_times_s=np.asarray(grid.downbeat_times_s, dtype=np.float64),
        meter=int(grid.ts_numerator),
        tempo_bpm=float(grid.tempo_bpm),
        key_tonic_pc=_pc(key.tonic),
        key_mode=key.mode,
        key_margin=float(key.margin),
        chords=[_chord_row(seg) for seg in segments],
    )


def save_analysis(a: Analysis, path: Path) -> None:
    """Write ``a`` to ``path`` whole or not at all, so a killed process leaves no half file."""
    meta = {
        "version": ANALYSIS_VERSION,
        "video_id": a.video_id,
        "duration_s": a.duration_s,
        "contour_hop_s": a.contour_hop_s,
        "meter": a.meter,
        "tempo_bpm": a.tempo_bpm,
        "key_tonic_pc": a.key_tonic_pc,
        "key_mode": a.key_mode,
        "key_margin": a.key_margin,
        "chord_qualities": [c[3] for c in a.chords],
    }
    arrays: dict[str, np.ndarray[Any, Any]] = {
        "meta": np.array(json.dumps(meta, ensure_ascii=False)),
        "f0_midi": np.asarray(a.f0_midi, dtype=np.float32),
        "voiced_prob": np.asarray(a.voiced_prob, dtype=np.uint8),
        "bp_notes": np.asarray(a.bp_notes, dtype=np.float32).reshape(-1, 4),
        "beat_times_s": np.asarray(a.beat_times_s, dtype=np.float64),
        "downbeat_times_s": np.asarray(a.downbeat_times_s, dtype=np.float64),
        "chord_times_s": np.asarray([c[:2] for c in a.chords], dtype=np.float64).reshape(-1, 2),
        "chord_roots": np.asarray([c[2] for c in a.chords], dtype=np.int8),
    }
    part = path.with_name(path.name + ".part")
    try:
        with part.open("wb") as f:  # a file object keeps savez from appending ".npz"
            np.savez_compressed(f, **arrays)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, path)


def load_analysis(path: Path) -> Analysis:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("version") != ANALYSIS_VERSION:
            raise ValueError(
                f"{path}: analysis version {meta.get('version')!r}, expected {ANALYSIS_VERSION}"
            )
        times = z["chord_times_s"]
        roots = z["chord_roots"]
        chords: list[ChordRow] = [
            (float(times[i, 0]), float(times[i, 1]), int(roots[i]), str(q))
            for i, q in enumerate(meta["chord_qualities"])
        ]
        return Analysis(
            video_id=str(meta["video_id"]),
            duration_s=float(meta["duration_s"]),
            contour_hop_s=float(meta["contour_hop_s"]),
            f0_midi=z["f0_midi"],
            voiced_prob=z["voiced_prob"],
            bp_notes=z["bp_notes"],
            beat_times_s=z["beat_times_s"],
            downbeat_times_s=z["downbeat_times_s"],
            meter=int(meta["meter"]),
            tempo_bpm=float(meta["tempo_bpm"]),
            key_tonic_pc=int(meta["key_tonic_pc"]),
            key_mode=cast(Literal["major", "minor"], meta["key_mode"]),
            key_margin=float(meta["key_margin"]),
            chords=chords,
        )
