"""Cheap extraction: an Analysis built by hand becomes a Song on the sixteenth grid."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from music_decoder.compose.tune_corpus import Chord, SongNote
from music_decoder.corpus.analysis import Analysis
from music_decoder.corpus.extract import (
    build_grid,
    chords_on_grid,
    extract,
    fold_tempo,
    notes_from_basic_pitch,
)

_HOP = 0.01
_BEAT = 0.6  # 100 bpm; a sixteenth is 0.15 s, 15 contour frames
_T0 = 1.0  # the first downbeat; one beat before it, at 0.4 s


def _beats(bpm: float = 100.0, n: int = 40) -> np.ndarray:
    beat = 60.0 / bpm
    return _T0 - beat + beat * np.arange(n)


def _analysis(
    voiced: list[tuple[float, float, float]] = (),
    *,
    bpm: float = 100.0,
    beats: np.ndarray | None = None,
    downbeats: np.ndarray | None = None,
    bp_notes: list[tuple[float, float, float, float]] = (),
    chords: list[tuple[float, float, int, str]] | None = None,
) -> Analysis:
    """``voiced`` holds (start_s, end_s, midi) spans; every other frame is unvoiced."""
    duration = 30.0
    n = round(duration / _HOP)
    f0 = np.full(n, np.nan, dtype=np.float32)
    prob = np.zeros(n, dtype=np.uint8)
    for start, end, midi in voiced:
        lo, hi = round(start / _HOP), round(end / _HOP)
        f0[lo:hi] = midi
        prob[lo:hi] = 230
    beat_times = _beats(bpm) if beats is None else beats
    if downbeats is None:
        downbeats = beat_times[1::4]
    return Analysis(
        video_id="abc",
        duration_s=duration,
        contour_hop_s=_HOP,
        f0_midi=f0,
        voiced_prob=prob,
        bp_notes=np.asarray(bp_notes, dtype=np.float32).reshape(-1, 4),
        beat_times_s=np.asarray(beat_times, dtype=np.float64),
        downbeat_times_s=np.asarray(downbeats, dtype=np.float64),
        meter=4,
        tempo_bpm=bpm,
        key_tonic_pc=9,
        key_mode="minor",
        key_margin=0.2,
        chords=[] if chords is None else chords,
    )


def _notes(song) -> list[tuple[int, int, int]]:
    return [(n.onset, n.duration, n.pitch) for n in song.notes]


# --- tempo folding (Review Focus 2) ---------------------------------------


def test_fold_tempo_halves_double_time() -> None:
    beats = np.arange(0, 60, 60 / 180)  # 180 bpm
    assert 85 < 60 / np.median(np.diff(fold_tempo(beats))) < 95


def test_fold_tempo_doubles_half_time() -> None:
    beats = np.arange(0, 60, 60 / 45)  # 45 bpm
    folded = fold_tempo(beats)
    assert 85 < 60 / np.median(np.diff(folded)) < 95
    np.testing.assert_allclose(folded[::2], beats)


def test_fold_tempo_keeps_tempo_in_range() -> None:
    beats = np.arange(0, 60, 60 / 120)
    np.testing.assert_array_equal(fold_tempo(beats), beats)


def test_double_time_tracking_gives_the_real_beat_grid() -> None:
    # The tracker reports 200 bpm with a downbeat every 4 of its beats, on odd beats.
    tracked = _T0 - 0.3 + 0.3 * np.arange(80)
    a = _analysis([(_T0, _T0 + _BEAT, 69.0)], beats=tracked, downbeats=tracked[1::4])
    grid = build_grid(a)
    assert grid.tempo_bpm == pytest.approx(100.0)
    assert grid.times_s[0] == pytest.approx(_T0)
    assert grid.times_s[1] - grid.times_s[0] == pytest.approx(0.15)
    song = extract(a, "contour")
    assert song.tempo == 100
    assert _notes(song) == [(0, 4, 69)]


def test_half_time_tracking_gives_the_real_beat_grid() -> None:
    tracked = _T0 + 1.2 * np.arange(20)  # 50 bpm
    a = _analysis([(_T0, _T0 + _BEAT, 69.0)], beats=tracked, downbeats=tracked[::4])
    song = extract(a, "contour")
    assert song.tempo == 100
    assert _notes(song) == [(0, 4, 69)]


# --- grid ------------------------------------------------------------------


def test_grid_starts_at_the_downbeat_before_the_first_voiced_frame() -> None:
    # Voice starts in the second bar; the grid starts at that bar's downbeat.
    start = _T0 + 4 * _BEAT + 2 * _BEAT
    grid = build_grid(_analysis([(start, start + _BEAT, 64.0)]))
    assert grid.times_s[0] == pytest.approx(_T0 + 4 * _BEAT)
    assert grid.first_downbeat == 5
    assert len(grid.times_s) - 1 == 4 * (40 - 1 - 5)


def test_downbeat_between_beats_snaps_to_the_nearest_beat() -> None:
    beats = _beats()
    a = _analysis([(_T0, _T0 + _BEAT, 69.0)], downbeats=beats[1::4] + 0.05)
    assert build_grid(a).times_s[0] == pytest.approx(_T0)


def test_no_voiced_frame_is_a_clear_error() -> None:
    with pytest.raises(ValueError, match="voiced"):
        build_grid(_analysis([]))


def test_no_downbeat_is_a_clear_error() -> None:
    with pytest.raises(ValueError, match="downbeat"):
        build_grid(_analysis([(_T0, _T0 + 1.0, 69.0)], downbeats=np.array([])))


def test_basic_pitch_grid_starts_from_the_first_note_onset() -> None:
    # The contour is voiced from the first bar, basic-pitch only from the second.
    onset = _T0 + 4 * _BEAT
    a = _analysis([(_T0, _T0 + 8 * _BEAT, 69.0)], bp_notes=[(onset, onset + _BEAT, 67.0, 0.5)])
    song = extract(a, "basic-pitch")
    assert _notes(song) == [(0, 4, 67)]
    assert build_grid(a, "basic-pitch").times_s[0] == pytest.approx(onset)


def test_no_basic_pitch_note_is_a_clear_error() -> None:
    with pytest.raises(ValueError, match="basic-pitch"):
        extract(_analysis([(_T0, _T0 + 1.0, 69.0)]), "basic-pitch")


# --- contour notes -----------------------------------------------------------


def test_contour_steady_pitch_becomes_one_note() -> None:
    song = extract(_analysis([(_T0, _T0 + _BEAT, 69.2)]), "contour")
    assert _notes(song) == [(0, 4, 69)]


def test_short_ornament_does_not_make_a_note() -> None:
    a = _analysis([(_T0, _T0 + _BEAT, 69.0)])
    lo = round((_T0 + 0.2) / _HOP)
    a.f0_midi[lo : lo + 4] = 71.0  # 40 ms
    assert _notes(extract(a, "contour")) == [(0, 4, 69)]


def test_repeated_pitch_split_by_voicing_gap() -> None:
    gap = _T0 + _BEAT - 0.02
    a = _analysis([(_T0, gap, 69.0), (gap + 0.05, _T0 + 2 * _BEAT, 69.0)])
    assert _notes(extract(a, "contour")) == [(0, 4, 69), (4, 4, 69)]


def test_short_voicing_dip_does_not_split() -> None:
    gap = _T0 + _BEAT - 0.01
    a = _analysis([(_T0, gap, 69.0), (gap + 0.02, _T0 + 2 * _BEAT, 69.0)])
    assert _notes(extract(a, "contour")) == [(0, 8, 69)]


def test_pitch_change_starts_a_new_note() -> None:
    a = _analysis([(_T0, _T0 + _BEAT, 69.0), (_T0 + _BEAT, _T0 + 1.5 * _BEAT, 71.0)])
    assert _notes(extract(a, "contour")) == [(0, 4, 69), (4, 2, 71)]


def test_rest_between_notes() -> None:
    a = _analysis([(_T0, _T0 + _BEAT, 69.0), (_T0 + 2 * _BEAT, _T0 + 3 * _BEAT, 69.0)])
    assert _notes(extract(a, "contour")) == [(0, 4, 69), (8, 4, 69)]


def test_note_split_at_bar_line() -> None:
    a = _analysis([(_T0 + 2 * _BEAT, _T0 + 6 * _BEAT, 62.0)])
    assert _notes(extract(a, "contour")) == [(8, 8, 62), (16, 8, 62)]


# --- basic-pitch notes -------------------------------------------------------


def test_basic_pitch_overlap_keeps_louder() -> None:
    a = _analysis(
        bp_notes=[
            (_T0, _T0 + _BEAT, 69.0, 0.3),
            (_T0 + _BEAT / 2, _T0 + 1.5 * _BEAT, 72.0, 0.8),
            (_T0 + 2 * _BEAT, _T0 + 3 * _BEAT, 74.0, 0.1),
        ]
    )
    grid = build_grid(a, "basic-pitch")
    assert notes_from_basic_pitch(a, grid) == [SongNote(2, 4, 72), SongNote(8, 4, 74)]


def test_basic_pitch_snaps_and_drops_short_notes() -> None:
    a = _analysis(
        bp_notes=[
            (_T0 + 0.02, _T0 + 0.47, 69.4, 0.5),  # snaps to 0..3
            (_T0 + 0.62, _T0 + 0.66, 70.0, 0.9),  # shorter than a sixteenth after snapping
            (_T0 + 0.9, _T0 + 3.3, 71.0, 0.5),  # 6..22, crosses the bar line
        ]
    )
    assert _notes(extract(a, "basic-pitch")) == [(0, 3, 69), (6, 10, 71), (16, 6, 71)]


# --- chords and key ------------------------------------------------------------


def test_chords_merge_equal_neighbours_and_no_chord_is_empty() -> None:
    a = _analysis(
        [(_T0, _T0 + _BEAT, 69.0)],
        chords=[
            (0.0, _T0 + _BEAT, 9, "min"),
            (_T0 + _BEAT, _T0 + 2 * _BEAT, 9, "min"),
            (_T0 + 2 * _BEAT, _T0 + 3 * _BEAT, -1, ""),
            (_T0 + 3 * _BEAT, 30.0, 0, "maj7"),
        ],
    )
    grid = build_grid(a)
    chords = chords_on_grid(a, grid)
    end = len(grid.times_s) - 1
    assert chords == (
        Chord(0, 8, frozenset({9, 0, 4})),
        Chord(8, 12, frozenset()),
        Chord(12, end, frozenset({0, 4, 7, 11})),
    )


def test_empty_chord_list_is_all_no_chord() -> None:
    a = _analysis([(_T0, _T0 + _BEAT, 69.0)], chords=[])
    grid = build_grid(a)
    assert chords_on_grid(a, grid) == (Chord(0, len(grid.times_s) - 1, frozenset()),)
    song = extract(a, "contour")
    assert song.chord_at(0) == frozenset()


def test_extract_song_fields() -> None:
    a = _analysis([(_T0, _T0 + _BEAT, 69.0)], chords=[(0.0, 30.0, 2, "min")])
    song = extract(a, "contour")
    grid = build_grid(a)
    bars = -(-(len(grid.times_s) - 1) // 16)
    assert song.name == "yt-abc"
    assert song.phrases == ()
    assert song.keys == ((9, "minor"),)
    assert song.bar_keys == ((9, "minor"),) * bars
    assert song.tempo == 100
    assert song.chord_at(5) == frozenset({2, 5, 9})


def test_major_key_is_kept() -> None:
    a = dataclasses.replace(_analysis([(_T0, _T0 + _BEAT, 69.0)]), key_tonic_pc=7, key_mode="major")
    assert extract(a, "contour").keys == ((7, "major"),)
