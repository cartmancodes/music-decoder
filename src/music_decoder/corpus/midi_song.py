"""From one MIDI file to a song: the melody track, key and chords from the notes (spec 4.2).

A file is parsed with ``pretty_midi`` (only parsed: MIDI files are untrusted input), must last at
least a minute and be 4/4 throughout. The melody is a monophonic pitched track picked by its
name or, failing that, by the lyric events that fall on its onsets, or else by a given picker
(:class:`~music_decoder.corpus.melody_pick.MelodyPicker`). Its notes are cleaned so the
grid snapping of :func:`~music_decoder.corpus.extract.extract` keeps every one, and must lie on
the file's own sixteenth grid. The key comes from the pitch-class profile of every pitched note,
the chords from the accompaniment's profile in each half bar. All of it goes into the
:class:`Analysis` the audio route produces, so the one extraction path (tempo fold, grid, bars,
phrase labels, gates) makes and judges the song. :func:`first_song` tries a song's files in
turn; it lives here, in a package module, so worker processes can be handed it.
"""

from __future__ import annotations

import dataclasses
import re
import warnings
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pretty_midi

from music_decoder.chords.templates import QUALITIES, ROOTS, all_templates, label_index
from music_decoder.compose.tune_corpus import Song
from music_decoder.corpus.analysis import CONTOUR_HOP_S, Analysis, ChordRow
from music_decoder.corpus.extract import SIXTEENTHS_PER_BEAT, extract, fold_tempo
from music_decoder.corpus.gates import DEFAULT_GATES, GateConfig, check
from music_decoder.corpus.phrases import label_phrases
from music_decoder.errors import MusicDecoderError
from music_decoder.key import estimate_key
from music_decoder.types import FLAT_TO_SHARP, VALID_TONICS

MelodySignal = Literal["name", "lyrics", "picked"]
Picker = Callable[
    [pretty_midi.PrettyMIDI, Sequence[pretty_midi.Instrument]], pretty_midi.Instrument | None
]

MELODY_NAME = re.compile(r"melod|vocal|voice|vox|lead|sing|chant", re.I)
MIN_NOTES = 30
MIN_MONOPHONY = 0.9
OVERLAP_S = 0.03
MIN_SECONDS = 60.0
MIN_LYRICS = 30
LYRIC_HIT = 0.8
LYRIC_WINDOW_S = 0.05
MIN_ON_GRID = 0.8
MAX_BYTES = 5_000_000

_ON_GRID = 0.25  # an onset within a quarter of a sixteenth of the grid is on it
_BEATS_PER_HALF_BAR = 2
_EPS = 1e-9

F64 = np.ndarray[Any, np.dtype[np.float64]]
I64 = np.ndarray[Any, np.dtype[np.int64]]


class MidiRejected(MusicDecoderError):
    """A MIDI file that does not become a song, and why (``reason``)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def monophony(notes: Sequence[pretty_midi.Note]) -> float:
    """Share of consecutive note pairs, in onset order, that overlap by at most ``OVERLAP_S``."""
    if len(notes) < 2:
        return 1.0
    ordered = sorted(notes, key=lambda n: (n.start, n.end))
    ok = sum(bool(nxt.start >= prev.end - OVERLAP_S) for prev, nxt in pairwise(ordered))
    return ok / (len(ordered) - 1)


def _lyric_share(onsets: F64, lyric_times: F64) -> float:
    """Share of the lyric events within ``LYRIC_WINDOW_S`` of an onset.

    ``onsets`` is sorted and holds at least two times (a candidate has ``MIN_NOTES``).
    """
    hi = np.clip(np.searchsorted(onsets, lyric_times), 1, len(onsets) - 1)
    lo = hi - 1
    gap = np.minimum(np.abs(lyric_times - onsets[lo]), np.abs(onsets[hi] - lyric_times))
    return float(np.count_nonzero(gap <= LYRIC_WINDOW_S + _EPS)) / len(lyric_times)


def candidates(pm: pretty_midi.PrettyMIDI) -> list[pretty_midi.Instrument]:
    """The melody candidates, in track order: pitched tracks of at least ``MIN_NOTES`` notes
    with monophony at least ``MIN_MONOPHONY``."""
    return [
        inst
        for inst in pm.instruments
        if not inst.is_drum
        and len(inst.notes) >= MIN_NOTES
        and monophony(inst.notes) >= MIN_MONOPHONY
    ]


def pick_melody(
    pm: pretty_midi.PrettyMIDI, picker: Picker | None = None
) -> tuple[pretty_midi.Instrument, MelodySignal]:
    """The melody track and the signal that found it; raises ``MidiRejected("no-melody-track")``.

    Of the :func:`candidates`, one whose name matches ``MELODY_NAME`` wins (the one with most
    notes); else, with at least ``MIN_LYRICS`` lyric events, the candidate with the highest share
    of them within ``LYRIC_WINDOW_S`` of its onsets, if that share is at least ``LYRIC_HIT``;
    else the track ``picker`` returns for the file and its candidates (signal ``"picked"``), when
    a picker is given and returns one.
    """
    found = candidates(pm)
    named = [inst for inst in found if MELODY_NAME.search(inst.name or "")]
    if named:
        return max(named, key=lambda inst: len(inst.notes)), "name"
    if len(pm.lyrics) >= MIN_LYRICS and found:
        lyric_times = np.asarray([ly.time for ly in pm.lyrics], dtype=np.float64)
        shares = [
            _lyric_share(np.sort(np.asarray([n.start for n in inst.notes])), lyric_times)
            for inst in found
        ]
        best = int(np.argmax(shares))
        if shares[best] >= LYRIC_HIT:
            return found[best], "lyrics"
    picked = None if picker is None else picker(pm, found)
    if picked is not None:
        return picked, "picked"
    raise MidiRejected("no-melody-track")


def _timing(pm: pretty_midi.PrettyMIDI) -> tuple[float, F64, F64]:
    """End time, beats and downbeats; a ``pretty_midi`` failure is ``unreadable``.

    ``pretty_midi`` lists the beats that start before the file's end. The grid ``extract``
    builds ends at the last beat listed, which would drop the notes of the final beat, so the
    end of that beat (one more beat gap) closes the list.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            end_s = float(pm.get_end_time())
            beats = np.asarray(pm.get_beats(), dtype=np.float64)
            downbeats = np.asarray(pm.get_downbeats(), dtype=np.float64)
    except Exception as e:
        raise MidiRejected("unreadable") from e
    if len(beats) >= 2:
        beats = np.append(beats, 2 * beats[-1] - beats[-2])
    return end_s, beats, downbeats


def _beat_gaps(beats: F64, times: F64) -> tuple[F64, F64]:
    """For each time, the start and length of the beat it falls in.

    Times before the first beat or after the last use the first or last beat gap.
    """
    gaps = np.diff(beats)
    i = np.clip(np.searchsorted(beats, times, side="right") - 1, 0, len(gaps) - 1)
    return beats[i], gaps[i]


def clean_melody(notes: Sequence[pretty_midi.Note], beats: F64) -> F64:
    """Spec 4.2 step 3: rows ``(start, end, pitch)`` of the melody, ready for the grid.

    Notes are sorted by onset (a higher pitch after a lower at the same onset, so it is the one
    kept); each end is cut to the next onset, then lengthened to at least one sixteenth of the
    local beat of ``beats`` (the folded beats ``extract`` builds its grid from), and never past
    the next onset. Notes left with no length are dropped.
    """
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    if not ordered:
        return np.zeros((0, 3), dtype=np.float64)
    starts = np.asarray([n.start for n in ordered], dtype=np.float64)
    ends = np.asarray([n.end for n in ordered], dtype=np.float64)
    pitches = np.asarray([n.pitch for n in ordered], dtype=np.float64)
    next_on = np.append(starts[1:], np.inf)
    _, gaps = _beat_gaps(beats, starts)
    ends = np.minimum(
        np.maximum(np.minimum(ends, next_on), starts + gaps / SIXTEENTHS_PER_BEAT), next_on
    )
    keep = ends - starts > _EPS
    return np.stack([starts[keep], ends[keep], pitches[keep]], axis=1)


def on_grid_share(onsets: F64, beats: F64) -> float:
    """Share of ``onsets`` within a quarter of a sixteenth of the sixteenth grid of ``beats``."""
    if len(onsets) == 0:
        return 0.0
    start, gap = _beat_gaps(beats, onsets)
    pos = (onsets - start) / gap * SIXTEENTHS_PER_BEAT
    off = np.abs(pos - np.round(pos))
    return float(np.count_nonzero(off <= _ON_GRID + _EPS)) / len(onsets)


def _pitched_notes(instruments: Sequence[pretty_midi.Instrument]) -> tuple[F64, F64, I64]:
    """Onsets, ends (never before the onset) and pitch classes of the tracks' notes."""
    rows = [(n.start, n.end, n.pitch % 12) for inst in instruments for n in inst.notes]
    arr = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
    return arr[:, 0], np.maximum(arr[:, 1], arr[:, 0]), arr[:, 2].astype(np.int64)


def _sounding(starts: F64, ends: F64, pcs: I64, edges: F64) -> F64:
    """[len(edges) - 1, 12]: seconds each pitch class sounds between consecutive edges.

    The sounding time up to ``t`` of notes ``[s, e)`` is ``sum(t - s for s < t) -
    sum(t - e for e < t)``; the time in a span is its difference at the two edges.
    """
    out = np.zeros((len(edges) - 1, 12), dtype=np.float64)
    for pc in range(12):
        mask = pcs == pc
        if not np.any(mask):
            continue
        cum = np.zeros(len(edges), dtype=np.float64)
        for points, sign in ((np.sort(starts[mask]), 1.0), (np.sort(ends[mask]), -1.0)):
            prefix = np.concatenate([[0.0], np.cumsum(points)])
            k = np.searchsorted(points, edges, side="left")
            cum += sign * (k * edges - prefix[k])
        out[:, pc] = np.diff(cum)
    return out


def _key_of(pm: pretty_midi.PrettyMIDI) -> tuple[int, Literal["major", "minor"], float]:
    pitched = [inst for inst in pm.instruments if not inst.is_drum]
    starts, ends, pcs = _pitched_notes(pitched)
    profile = np.bincount(pcs, weights=ends - starts, minlength=12).astype(np.float64)
    key = estimate_key(profile)
    tonic = VALID_TONICS.index(FLAT_TO_SHARP.get(key.tonic, key.tonic))
    return tonic, key.mode, float(key.margin)


_CHORD_LABELS: tuple[tuple[int, str], ...] = tuple(
    (r, q) for r, _ in enumerate(ROOTS) for q in QUALITIES
)


def _chords_of(
    pm: pretty_midi.PrettyMIDI,
    melody: pretty_midi.Instrument,
    beats: F64,
    downbeats: F64,
    end_s: float,
) -> list[ChordRow]:
    """Spec 4.2 step 6: one chord per half bar from the accompaniment, equal neighbours merged.

    Half bars start at every second beat counted from the first downbeat; the last runs to the
    file's end. Each half bar's sounding pitch-class profile is matched by cosine similarity to
    the 96 chord templates (the no-chord template is not a candidate); fewer than two sounding
    pitch classes is no chord.
    """
    first = int(np.argmin(np.abs(beats - downbeats[0]))) if len(downbeats) else 0
    edges = beats[first % _BEATS_PER_HALF_BAR :: _BEATS_PER_HALF_BAR]
    edges = edges[edges < end_s]
    if len(edges) == 0:
        return []
    edges = np.append(edges, end_s)
    others = [inst for inst in pm.instruments if not inst.is_drum and inst is not melody]
    if others:
        starts, ends, pcs = _pitched_notes(others)
        profiles = _sounding(starts, ends, pcs, edges)
    else:
        profiles = np.zeros((len(edges) - 1, 12), dtype=np.float64)
    rows_of = [label_index(ROOTS[root], quality) for root, quality in _CHORD_LABELS]
    templates = all_templates()[rows_of]
    templates = templates / np.linalg.norm(templates, axis=1, keepdims=True)
    rows: list[ChordRow] = []
    for k, profile in enumerate(profiles):
        if np.count_nonzero(profile > _EPS) < 2:
            root, quality = -1, ""
        else:
            root, quality = _CHORD_LABELS[int(np.argmax(templates @ profile))]
        lo, hi = float(edges[k]), float(edges[k + 1])
        if rows and rows[-1][2:] == (root, quality):
            rows[-1] = (rows[-1][0], hi, root, quality)
        else:
            rows.append((lo, hi, root, quality))
    return rows


def _analysis(
    pm: pretty_midi.PrettyMIDI,
    melody: pretty_midi.Instrument,
    song_id: str,
    timing: tuple[float, F64, F64],
    cleaned: F64,
) -> Analysis:
    end_s, beats, downbeats = timing
    bp_notes = np.column_stack([cleaned, np.ones(len(cleaned))]).astype(np.float32)
    tonic, mode, margin = _key_of(pm)
    return Analysis(
        video_id=song_id,
        duration_s=end_s,
        contour_hop_s=CONTOUR_HOP_S,
        f0_midi=np.zeros(0, dtype=np.float32),
        voiced_prob=np.zeros(0, dtype=np.uint8),
        bp_notes=bp_notes.reshape(-1, 4),
        beat_times_s=beats,
        downbeat_times_s=downbeats,
        meter=4,
        tempo_bpm=60.0 / float(np.median(np.diff(beats))),
        key_tonic_pc=tonic,
        key_mode=mode,
        key_margin=margin,
        chords=_chords_of(pm, melody, beats, downbeats, end_s),
    )


def analysis_from_midi(
    pm: pretty_midi.PrettyMIDI, melody: pretty_midi.Instrument, song_id: str
) -> Analysis:
    """The :class:`Analysis` of a parsed file with its melody track (spec 4.2 steps 3, 5-7).

    ``bp_notes`` holds the cleaned melody with amplitude 1; the contour fields are empty, as
    ``extract`` does not read them for the ``"basic-pitch"`` method.
    """
    timing = _timing(pm)
    return _analysis(pm, melody, song_id, timing, _cleaned(melody, timing))


def _cleaned(melody: pretty_midi.Instrument, timing: tuple[float, F64, F64]) -> F64:
    """The melody cleaned against the folded beats that ``extract`` will build its grid from."""
    _, beats, downbeats = timing
    return clean_melody(melody.notes, fold_tempo(beats, downbeats_s=downbeats))


def _parse(path: Path) -> pretty_midi.PrettyMIDI:
    try:
        if path.stat().st_size > MAX_BYTES:
            raise MidiRejected("unreadable")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pretty_midi.PrettyMIDI(str(path))
    except MidiRejected:
        raise
    except Exception as e:
        raise MidiRejected("unreadable") from e


def midi_to_song(
    path: Path, song_id: str, gates: GateConfig = DEFAULT_GATES, picker: Picker | None = None
) -> tuple[Song, dict[str, Any]]:
    """The song of one MIDI file, named ``song_id`` with phrases labelled, and its melody facts;
    ``picker`` is asked for the melody track when :func:`pick_melody`'s rules find none.

    Raises :class:`MidiRejected` with the first reason that holds: ``unreadable`` (over
    ``MAX_BYTES``, or ``pretty_midi`` fails), ``short``, ``meter``, ``no-melody-track``,
    ``unquantised``, or ``gates:<reasons joined by "+">``.
    """
    pm = _parse(path)
    timing = _timing(pm)
    end_s, beats, _ = timing
    if end_s < MIN_SECONDS or len(beats) < 2:
        raise MidiRejected("short")
    if any(ts.numerator != 4 or ts.denominator != 4 for ts in pm.time_signature_changes):
        raise MidiRejected("meter")
    melody, signal = pick_melody(pm, picker)
    cleaned = _cleaned(melody, timing)
    if on_grid_share(cleaned[:, 0], beats) < MIN_ON_GRID:
        raise MidiRejected("unquantised")
    a = _analysis(pm, melody, song_id, timing, cleaned)
    song = label_phrases(dataclasses.replace(extract(a, "basic-pitch"), name=song_id))
    result = check(song, a, gates)
    if not result.passed:
        raise MidiRejected("gates:" + "+".join(result.reasons))
    return song, {"melody_signal": signal, "melody_track": melody.name}


@dataclasses.dataclass(frozen=True)
class FirstSong:
    """What :func:`first_song` found: ``outcome`` is ``converted``, else the last file's reason
    (``missing``, a :class:`MidiRejected` reason or ``error:<ExceptionName>``); ``file`` and
    ``index`` name the file it is about (``None`` and -1 with no files); ``song`` and ``facts``
    are those of :func:`midi_to_song` when converted."""

    outcome: str
    file: str | None
    index: int
    song: Song | None = None
    facts: dict[str, Any] = dataclasses.field(default_factory=dict)


def first_song(
    raw: Path, song_id: str, files: Sequence[str], picker: Picker | None = None
) -> FirstSong:
    """Try the files (paths under ``raw``) in order, with ``picker`` for :func:`midi_to_song`:
    the first that converts, else the last one's reason. Never raises for a bad file."""
    result = FirstSong("missing", None, -1)
    for index, rel in enumerate(files):
        path = raw / rel
        if not path.is_file():
            result = FirstSong("missing", rel, index)
            continue
        try:
            song, facts = midi_to_song(path, song_id, picker=picker)
        except MidiRejected as e:
            result = FirstSong(e.reason, rel, index)
            continue
        except Exception as e:  # one bad file must not stop the run
            result = FirstSong(f"error:{type(e).__name__}", rel, index)
            continue
        return FirstSong("converted", rel, index, song, facts)
    return result
