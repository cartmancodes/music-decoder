"""Cheap extraction: one song's :class:`Analysis` becomes a :class:`Song` on the sixteenth grid.

The beat grid is first folded into 60-160 bpm (trackers often report double or half tempo),
then each beat is cut into four sixteenths starting at the downbeat at or before the melody's
first sound. Bars are 16 sixteenths from there (only 4/4 songs enter the corpus). The melody
comes either from the vocal pitch contour or from basic-pitch's notes; the chords are read one
per beat; the key is the analysis's one key for every bar. No phrases are labelled.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal, cast

import numpy as np

from music_decoder.compose.harmony import chord_pcs
from music_decoder.compose.tune_corpus import SIXTEENTHS_PER_BAR, Chord, Key, Song, SongNote
from music_decoder.corpus.analysis import Analysis
from music_decoder.types import CHORD_INTERVALS, VALID_TONICS, ChordQuality, ChordSymbol

NoteMethod = Literal["contour", "basic-pitch"]

MIN_BPM = 60.0
MAX_BPM = 160.0
VOICED_PROB = 128  # voiced_prob is a probability scaled to 0-255
MIN_GAP_S = 0.030  # an unvoiced stretch this long splits a held pitch into two notes
SIXTEENTHS_PER_BEAT = 4
BEATS_PER_BAR = SIXTEENTHS_PER_BAR // SIXTEENTHS_PER_BEAT

_EPS = 1e-6
F64 = np.ndarray[Any, np.dtype[np.float64]]


@dataclass(frozen=True)
class Grid:
    times_s: F64  # [S + 1]: start time of each sixteenth, plus the end of the last one
    first_downbeat: int  # index into the folded beats of the beat at sixteenth 0
    tempo_bpm: float  # of the folded beats


def _median_bpm(beats: F64) -> float:
    return 60.0 / float(np.median(np.diff(beats)))


def fold_tempo(beat_times_s: Any, *, downbeats_s: Any = None) -> F64:
    """Beat times folded into 60-160 bpm.

    While the median tempo is above 160 bpm every other beat is dropped; while it is below
    60 bpm a beat is inserted at each midpoint. When ``downbeats_s`` is given, halving keeps
    the half of the beats that holds most downbeats, so the bars still start on kept beats.
    """
    beats = np.asarray(beat_times_s, dtype=np.float64).copy()
    downbeats = np.asarray([] if downbeats_s is None else downbeats_s, dtype=np.float64)
    while len(beats) >= 2 and _median_bpm(beats) > MAX_BPM:
        parity = 0
        if len(downbeats):
            nearest = _nearest(beats, downbeats)
            parity = int(np.count_nonzero(nearest % 2) * 2 > len(nearest))
        beats = beats[parity::2]
    while len(beats) >= 2 and _median_bpm(beats) < MIN_BPM:
        doubled = np.empty(2 * len(beats) - 1, dtype=np.float64)
        doubled[::2] = beats
        doubled[1::2] = (beats[:-1] + beats[1:]) / 2
        beats = doubled
    return beats


def _nearest(points: F64, times: Any) -> np.ndarray[Any, np.dtype[np.intp]]:
    """Index of the point nearest each time (``points`` ascending, at least one)."""
    t = np.asarray(times, dtype=np.float64)
    hi = np.clip(np.searchsorted(points, t), 1, max(len(points) - 1, 1))
    lo = hi - 1
    if len(points) == 1:
        return np.zeros(t.shape, dtype=np.intp)
    return np.where(t - points[lo] <= points[hi] - t, lo, hi).astype(np.intp)


def _voiced_frames(a: Analysis) -> np.ndarray[Any, np.dtype[np.bool_]]:
    f0 = np.asarray(a.f0_midi, dtype=np.float64)
    voiced: np.ndarray[Any, np.dtype[np.bool_]] = (np.asarray(a.voiced_prob) >= VOICED_PROB) & (
        np.isfinite(f0)
    )
    return voiced


def _first_sound_s(a: Analysis, method: NoteMethod) -> float:
    if method == "basic-pitch":
        if len(a.bp_notes) == 0:
            raise ValueError(f"{a.video_id}: no basic-pitch notes to place the grid")
        return float(np.min(np.asarray(a.bp_notes)[:, 0]))
    voiced = np.flatnonzero(_voiced_frames(a))
    if len(voiced) == 0:
        raise ValueError(f"{a.video_id}: no voiced frame to place the grid")
    return float(voiced[0]) * a.contour_hop_s


def build_grid(a: Analysis, method: NoteMethod = "contour") -> Grid:
    """The sixteenth grid from the downbeat at or before the melody's first sound.

    The melody's first sound is the first voiced contour frame, or with ``"basic-pitch"`` the
    first basic-pitch onset. Raises ``ValueError`` when there is no downbeat, no sound, or no
    beat after the chosen downbeat.
    """
    beats = fold_tempo(a.beat_times_s, downbeats_s=a.downbeat_times_s)
    if len(beats) < 2:
        raise ValueError(f"{a.video_id}: fewer than two beats")
    if len(a.downbeat_times_s) == 0:
        raise ValueError(f"{a.video_id}: no downbeat")
    start_s = _first_sound_s(a, method)

    bar_starts = sorted({int(i) for i in _nearest(beats, a.downbeat_times_s)})
    first = bar_starts[0]
    bar_starts = list(range(first % BEATS_PER_BAR, first, BEATS_PER_BAR)) + bar_starts
    before = [i for i in bar_starts if beats[i] <= start_s + _EPS]
    i0 = before[-1] if before else bar_starts[0]
    if i0 >= len(beats) - 1:
        raise ValueError(f"{a.video_id}: no beat after the first downbeat")

    starts, ends = beats[i0:-1], beats[i0 + 1 :]
    steps = np.arange(SIXTEENTHS_PER_BEAT) / SIXTEENTHS_PER_BEAT
    sixteenths = (starts[:, None] + (ends - starts)[:, None] * steps[None, :]).ravel()
    times = np.append(sixteenths, beats[-1])
    return Grid(times_s=times, first_downbeat=i0, tempo_bpm=_median_bpm(beats))


def _split_at_bars(onset: int, end: int, pitch: int) -> list[SongNote]:
    notes: list[SongNote] = []
    while onset < end:
        bar_end = (onset // SIXTEENTHS_PER_BAR + 1) * SIXTEENTHS_PER_BAR
        stop = min(end, bar_end)
        notes.append(SongNote(onset=onset, duration=stop - onset, pitch=pitch))
        onset = stop
    return notes


def _round_pitch(midi: float) -> int:
    return math.floor(midi + 0.5)


def notes_from_contour(a: Analysis, grid: Grid) -> list[SongNote]:
    """Notes from the vocal pitch contour.

    A sixteenth holds the median pitch of its voiced frames, rounded to a semitone, when at
    least half its frames are voiced, else a rest. Equal neighbouring sixteenths make one note,
    split where the voice stops for at least 30 ms, and at every bar line.
    """
    hop = a.contour_hop_s
    f0 = np.asarray(a.f0_midi, dtype=np.float64)
    voiced = _voiced_frames(a)
    n_frames = len(f0)
    # Frame i lies in sixteenth k when times[k] <= i * hop < times[k + 1].
    bounds = np.clip(np.ceil(grid.times_s / hop - _EPS).astype(np.int64), 0, n_frames)
    n_slots = len(grid.times_s) - 1

    slot_pitch: list[int | None] = []
    for k in range(n_slots):
        lo, hi = bounds[k], bounds[k + 1]
        v = voiced[lo:hi]
        if hi > lo and 2 * np.count_nonzero(v) >= hi - lo:
            slot_pitch.append(_round_pitch(float(np.median(f0[lo:hi][v]))))
        else:
            slot_pitch.append(None)

    min_gap = math.ceil(MIN_GAP_S / hop - _EPS)
    notes: list[SongNote] = []
    k = 0
    while k < n_slots:
        pitch = slot_pitch[k]
        if pitch is None:
            k += 1
            continue
        end = k + 1
        while end < n_slots and slot_pitch[end] == pitch:
            end += 1
        cuts = [k, *_gap_cuts(voiced, bounds, grid.times_s, hop, k, end, min_gap), end]
        for lo, hi in pairwise(cuts):
            notes.extend(_split_at_bars(lo, hi, pitch))
        k = end
    return notes


def _gap_cuts(
    voiced: np.ndarray[Any, np.dtype[np.bool_]],
    bounds: np.ndarray[Any, np.dtype[np.int64]],
    times: F64,
    hop: float,
    first: int,
    end: int,
    min_gap: int,
) -> list[int]:
    """Sixteenths inside ``[first, end)`` where a held pitch restarts after a voicing gap.

    A gap is at least ``min_gap`` unvoiced frames with voiced frames on both sides within the
    held sixteenths; the new note starts at the sixteenth nearest the voice's return.
    """
    lo = int(bounds[first])
    v = voiced[lo : int(bounds[end])]
    on = np.flatnonzero(v)
    if len(on) < 2:
        return []
    returns = on[1:][np.diff(on) > min_gap]  # first voiced frame after each long gap
    cuts: set[int] = set()
    for frame in returns:
        k = int(_nearest(times, (lo + int(frame)) * hop))
        if first < k < end:
            cuts.add(k)
    return sorted(cuts)


def notes_from_basic_pitch(a: Analysis, grid: Grid) -> list[SongNote]:
    """Notes from basic-pitch's events.

    Onsets and offsets snap to the nearest sixteenth; notes shorter than a sixteenth after
    snapping are dropped; where the snapped notes overlap the louder is kept; notes are split
    at bar lines.
    """
    rows = np.asarray(a.bp_notes, dtype=np.float64).reshape(-1, 4)
    if len(rows) == 0:
        return []
    onsets = _nearest(grid.times_s, rows[:, 0])
    offsets = _nearest(grid.times_s, rows[:, 1])
    order = sorted(range(len(rows)), key=lambda i: (-rows[i, 3], rows[i, 0]))
    kept: list[tuple[int, int, int]] = []
    for i in order:
        on, off = int(onsets[i]), int(offsets[i])
        if off - on < 1:
            continue
        if any(on < k_off and k_on < off for k_on, k_off, _ in kept):
            continue
        kept.append((on, off, _round_pitch(float(rows[i, 2]))))
    notes: list[SongNote] = []
    for on, off, pitch in sorted(kept):
        notes.extend(_split_at_bars(on, off, pitch))
    return notes


def _pcs(root: int, quality: str) -> frozenset[int]:
    if root < 0 or quality not in CHORD_INTERVALS:
        return frozenset()
    return frozenset(chord_pcs(ChordSymbol(VALID_TONICS[root], cast(ChordQuality, quality))))


def chords_on_grid(a: Analysis, grid: Grid) -> tuple[Chord, ...]:
    """One chord per beat: the chord segment covering the beat's midpoint; no chord is empty.

    Equal neighbours are merged. An analysis without chords gives one no-chord span.
    """
    rows = sorted(a.chords)
    starts = [r[0] for r in rows]
    times = grid.times_s
    n_beats = (len(times) - 1) // SIXTEENTHS_PER_BEAT
    chords: list[Chord] = []
    for j in range(n_beats):
        lo, hi = j * SIXTEENTHS_PER_BEAT, (j + 1) * SIXTEENTHS_PER_BEAT
        mid = (times[lo] + times[hi]) / 2
        i = bisect_right(starts, mid) - 1
        pcs = _pcs(rows[i][2], rows[i][3]) if i >= 0 and mid < rows[i][1] else frozenset()
        if chords and chords[-1].pcs == pcs:
            chords[-1] = Chord(start=chords[-1].start, end=hi, pcs=pcs)
        else:
            chords.append(Chord(start=lo, end=hi, pcs=pcs))
    return tuple(chords)


def extract(a: Analysis, method: NoteMethod) -> Song:
    """The song's melody, chords and key on the sixteenth grid, without phrases."""
    grid = build_grid(a, method)
    if method == "basic-pitch":
        notes = notes_from_basic_pitch(a, grid)
    else:
        notes = notes_from_contour(a, grid)
    key: Key = (a.key_tonic_pc, a.key_mode)
    n_bars = max(1, -(-(len(grid.times_s) - 1) // SIXTEENTHS_PER_BAR))
    return Song(
        name=f"yt-{a.video_id}",
        keys=(key,),
        tempo=round(grid.tempo_bpm),
        phrases=(),
        notes=tuple(notes),
        chords=chords_on_grid(a, grid),
        bar_keys=(key,) * n_bars,
    )
