"""Quality gates on an extracted, labelled song."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from music_decoder.compose.tune_corpus import Song, SongNote
from music_decoder.corpus.analysis import Analysis
from music_decoder.corpus.gates import GateConfig, GateResult, check
from music_decoder.corpus.phrases import label_phrases

_MEASURES = {"meter", "tempo_drift", "coverage", "key_margin", "windows", "pitch_p5", "pitch_p95"}
_FIGURE = [60, 62, 64, 65, 67, 65, 64, 62, 60, 64, 67, 72, 71, 67, 64, 60]


def _analysis(*, meter: int = 4, beats: np.ndarray | None = None, margin: float = 0.2) -> Analysis:
    beat_times = 0.5 + 0.6 * np.arange(80) if beats is None else beats
    return Analysis(
        video_id="abc",
        duration_s=60.0,
        contour_hop_s=0.01,
        f0_midi=np.zeros(0, dtype=np.float32),
        voiced_prob=np.zeros(0, dtype=np.uint8),
        bp_notes=np.zeros((0, 4), dtype=np.float32),
        beat_times_s=np.asarray(beat_times, dtype=np.float64),
        downbeat_times_s=np.asarray(beat_times[::4], dtype=np.float64),
        meter=meter,
        tempo_bpm=100.0,
        key_tonic_pc=0,
        key_mode="major",
        key_margin=margin,
        chords=[],
    )


def _full_bars(bars: range, shift: int = 0) -> list[SongNote]:
    """Four quarter notes in each bar, walking the figure."""
    return [
        SongNote(b * 16 + 4 * i, 4, _FIGURE[(4 * b + i) % 16] + shift)
        for b in bars
        for i in range(4)
    ]


def _song(notes: list[SongNote], phrases: tuple[tuple[str, int, int], ...] = ()) -> Song:
    song = Song(
        name="yt-test",
        keys=((0, "major"),),
        tempo=100,
        phrases=phrases,
        notes=tuple(notes),
        chords=(),
        bar_keys=((0, "major"),),
    )
    return song if phrases else label_phrases(song)


def test_a_clean_song_passes_with_every_measure() -> None:
    result = check(_song(_full_bars(range(16))), _analysis())
    assert result == GateResult(passed=True, reasons=(), measures=result.measures)
    assert set(result.measures) == _MEASURES
    assert result.measures["coverage"] == 1.0
    assert result.measures["windows"] == 2.0
    assert result.measures["tempo_drift"] == pytest.approx(0.0, abs=1e-9)
    assert result.measures["meter"] == 4.0
    assert result.measures["key_margin"] == pytest.approx(0.2)
    assert all(isinstance(v, float) for v in result.measures.values())


def test_a_song_sung_in_three_of_sixteen_bars_fails_coverage() -> None:
    """Review Focus 1: an instrumental video's vocal stem holds only stray bits."""
    notes = [SongNote(b * 16 + i, 1, 60 + i % 5) for b in (0, 8) for i in range(16)]
    notes.append(SongNote(15 * 16, 4, 62))
    song = _song(notes, (("A", 0, 8), ("A", 8, 8)))
    result = check(song, _analysis())
    assert result.passed is False
    assert result.reasons == ("coverage",)
    assert result.measures["coverage"] == pytest.approx(3 / 16)


def test_a_near_instrumental_labelled_song_fails_coverage() -> None:
    notes = [SongNote(b * 16 + 6, 2, 64) for b in (0, 5, 11, 19)]
    result = check(_song(notes), _analysis())
    assert "coverage" in result.reasons
    assert result.measures["coverage"] == pytest.approx(4 / 20)


def test_a_three_four_analysis_fails_meter() -> None:
    result = check(_song(_full_bars(range(16))), _analysis(meter=3))
    assert result.reasons == ("meter",)
    assert result.measures["meter"] == 3.0


def test_a_song_with_one_eight_bar_window_fails_windows() -> None:
    result = check(_song(_full_bars(range(8))), _analysis())
    assert result.reasons == ("windows",)
    assert result.measures["windows"] == 1.0


def test_a_window_of_fewer_than_twelve_notes_does_not_count() -> None:
    notes = _full_bars(range(8)) + [n for n in _full_bars(range(8, 16)) if n.onset % 16 < 4]
    song = _song(notes, (("A", 0, 8), ("A", 8, 8)))  # the second window holds 8 notes
    assert check(song, _analysis()).measures["windows"] == 1.0


def test_a_drifting_beat_fails_tempo_drift() -> None:
    gaps = np.where(np.arange(80) % 2, 0.5, 0.7)  # std 0.1 over median 0.6
    beats = np.concatenate([[0.5], 0.5 + np.cumsum(gaps)])
    result = check(_song(_full_bars(range(16))), _analysis(beats=beats))
    assert result.reasons == ("tempo_drift",)
    assert result.measures["tempo_drift"] == pytest.approx(0.1 / 0.6)


def test_fewer_than_two_beats_fail_tempo_drift() -> None:
    result = check(_song(_full_bars(range(16))), _analysis(beats=np.array([0.5])))
    assert result.reasons == ("tempo_drift",)


def test_an_uncertain_key_fails_key_margin() -> None:
    cfg = GateConfig(min_key_margin=0.1)
    result = check(_song(_full_bars(range(16))), _analysis(margin=0.05), cfg)
    assert result.reasons == ("key_margin",)


def test_a_line_out_of_range_fails_range() -> None:
    high = check(_song(_full_bars(range(16), shift=14)), _analysis())  # up to 86
    assert high.reasons == ("range",)
    assert high.measures["pitch_p95"] > 84
    low = check(_song(_full_bars(range(16), shift=-20)), _analysis())  # down to 40
    assert low.reasons == ("range",)
    assert low.measures["pitch_p5"] < 45


def test_a_few_stray_notes_outside_the_range_are_tolerated() -> None:
    notes = _full_bars(range(16))
    notes[5] = dataclasses.replace(notes[5], pitch=30)
    assert check(_song(notes), _analysis()).passed


def test_reasons_come_in_a_fixed_order() -> None:
    result = check(_song(_full_bars(range(8), shift=30)), _analysis(meter=3))
    assert result.reasons == ("meter", "windows", "range")


def test_a_song_without_notes_fails_coverage_windows_and_range() -> None:
    result = check(_song([], ()), _analysis())
    assert result.reasons == ("coverage", "windows", "range")
    assert set(result.measures) == _MEASURES
