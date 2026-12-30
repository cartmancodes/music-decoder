"""v6 task 1: melody features on the eighth grid and the band distance."""

from __future__ import annotations

import pytest

from music_decoder.compose import tune_metrics
from music_decoder.compose.tune_metrics import (
    Band,
    GridNote,
    band_distance,
    grid_features,
    tune_features,
    window_starts,
)
from music_decoder.types import ChordSymbol, Note, Scale

C_MAJOR = [frozenset({0, 4, 7})] * 64  # eight bars of C


def _notes(pairs):
    return [GridNote(slot=s, pitch=p) for s, p in pairs]


def _features(notes, *, n_bars=8, chord_tones=C_MAJOR):
    return grid_features(
        notes,
        n_bars=n_bars,
        tonic_pc=0,
        mode="major",
        chord_tones=chord_tones,
        seconds_per_bar=2.0,
    )


def test_interval_shares():
    f = _features(_notes([(0, 60), (2, 60), (4, 62), (6, 65), (8, 72)]))
    assert (f["repeat"], f["step"], f["third"], f["leap"]) == (0.25, 0.25, 0.25, 0.25)
    assert f["notes_per_second"] == 5 / 16.0 and f["range"] == 12.0


def test_rhythm_features():
    bars = {0: (0, 2, 4), 1: (0, 3), 2: (0, 2, 4), 3: (1, 5), 4: (0, 2, 4)}
    f = _features(_notes([(b * 8 + s, 60) for b, slots in bars.items() for s in slots]))
    assert f["rhythm_variety"] == 3 / 5
    assert f["rhythm_lag2"] == 2 / 3 and f["rhythm_lag4"] == 1.0
    assert f["late_entry"] == 4 / 8  # bar 3 and the three empty bars
    assert f["offbeat"] == 3 / 13


def test_figure_recurrence_counts_repeated_three_move_figures():
    up = [60, 62, 64, 65]
    f = _features(_notes(list(enumerate(up + up + [60, 67, 59]))))
    # (2, 2, 1) and (2, 1, -5) each occur twice among eight figures
    assert f["figure_recurrence"] == 4 / 8


def test_figure_recurrence_is_zero_with_fewer_than_four_notes():
    assert _features(_notes([(0, 60), (2, 62), (4, 64)]))["figure_recurrence"] == 0.0


def test_chord_tone_strong_and_pentatonic():
    f = _features(_notes([(0, 60), (4, 62), (8, 65), (9, 71)]))
    assert f["chord_tone_strong"] == 1 / 3 and f["pentatonic"] == 0.5


def test_chord_tone_strong_is_omitted_without_strong_notes():
    assert "chord_tone_strong" not in _features(_notes([(1, 60), (3, 62)]))


def test_minor_pentatonic_set():
    f = grid_features(
        _notes([(0, 57), (2, 60), (4, 62), (6, 64)]),
        n_bars=8,
        tonic_pc=9,
        mode="minor",
        chord_tones=C_MAJOR,
        seconds_per_bar=2.0,
    )
    assert f["pentatonic"] == 1.0  # A, C, D, E sit at 0, 3, 5, 7 above the tonic


def test_sixteen_bars_average_two_windows():
    f = _features(
        _notes([(0, 60), (2, 60), (64, 60), (66, 62)]), n_bars=16, chord_tones=C_MAJOR * 2
    )
    assert f["repeat"] == 0.5  # 1.0 in the first window, 0.0 in the second


def test_short_piece_is_one_window_and_trailing_bars_are_ignored():
    short = _features(_notes([(0, 60), (2, 62)]), n_bars=4, chord_tones=C_MAJOR[:32])
    assert short["notes_per_second"] == 2 / 8.0 and short["late_entry"] == 3 / 4
    # 10 bars: only bars 0-7 count, so the note in bar 9 is ignored
    long = _features(
        _notes([(0, 60), (2, 62), (72, 90)]), n_bars=10, chord_tones=C_MAJOR + C_MAJOR[:16]
    )
    assert long["range"] == 2.0


def test_tune_features_matches_grid_features():
    scale, prog = Scale.parse("C:major"), [ChordSymbol.parse("C"), ChordSymbol.parse("G")]
    e = 60.0 / 120 / 2
    melody = [
        Note(start_s=k * e, end_s=k * e + 0.2, pitch=p, velocity=80, confidence=1.0)
        for k, p in [(0, 60), (3, 62), (32, 67)]
    ]
    f = tune_features(melody, scale, prog, bars_per_chord=4, tempo_bpm=120.0)
    assert f["notes_per_second"] == 3 / 16.0 and f["chord_tone_strong"] == 1.0  # C over C, G over G


def test_band_distance():
    bands = {
        "repeat": Band(0.1, 0.2, 0.3),
        "range": Band(12, 14, 16),
        "offbeat": Band(0.4, 0.4, 0.4),
    }
    assert band_distance({"repeat": 0.2, "range": 14.0}, bands) == 0.0
    f = {"repeat": 0.5, "range": 10.0, "offbeat": 0.5, "leap": 0.9}
    assert band_distance(f, bands) == pytest.approx(1.0 + 0.5 + 2.0)


def _melody_with_ending(n_bars, ending_notes):
    """Bars 0-7 identical; ``ending_notes`` eighths spread over the bars after bar 7."""
    head = [(s, 60 + s % 5) for s in range(0, 64, 4)]
    first, last = 64, n_bars * 8
    step = max(1, (last - first) // ending_notes)
    tail = [(s, 60 + s % 7) for s in range(first, last, step)][:ending_notes]
    return _notes(head + tail)


def _tail_features(notes, n_bars, *, tail_window):
    return grid_features(
        notes,
        n_bars=n_bars,
        tonic_pc=0,
        mode="major",
        chord_tones=C_MAJOR * 2,
        seconds_per_bar=2.0,
        tail_window=tail_window,
    )


@pytest.mark.parametrize("n_bars", [9, 12, 15])
def test_tail_window_sees_the_ending(n_bars):
    sparse = _melody_with_ending(n_bars, 4)
    busy = _melody_with_ending(n_bars, 32)
    assert _tail_features(sparse, n_bars, tail_window=False) == _tail_features(
        busy, n_bars, tail_window=False
    )
    assert _tail_features(sparse, n_bars, tail_window=True) != _tail_features(
        busy, n_bars, tail_window=True
    )


@pytest.mark.parametrize("n_bars", [8, 16])
def test_tail_window_is_a_no_op_on_whole_windows(n_bars):
    notes = _melody_with_ending(n_bars, 6)
    assert _tail_features(notes, n_bars, tail_window=True) == _tail_features(
        notes, n_bars, tail_window=False
    )


def test_tune_features_scores_the_ending():
    scale = Scale.parse("C:major")
    prog = [ChordSymbol.parse(c) for c in ("C", "G", "F")]
    e = 60.0 / 120 / 2

    def melody(ending):
        slots = [*range(0, 64, 4), *ending]  # 12 bars = 96 slots; bars 8-11 start at slot 64
        return [
            Note(start_s=s * e, end_s=s * e + 0.2, pitch=60 + s % 7, velocity=80, confidence=1.0)
            for s in slots
        ]

    sparse = tune_features(melody([64, 80]), scale, prog, bars_per_chord=4, tempo_bpm=120.0)
    busy = tune_features(melody(range(64, 96)), scale, prog, bars_per_chord=4, tempo_bpm=120.0)
    assert sparse != busy


def _grid_window_starts(monkeypatch, n_bars, *, tail_window):
    """The first bars of the windows :func:`grid_features` scores."""
    starts = []
    real = tune_metrics._window_features

    def recording(notes, *, first_bar, **kw):
        starts.append(first_bar)
        return real(notes, first_bar=first_bar, **kw)

    monkeypatch.setattr(tune_metrics, "_window_features", recording)
    _tail_features([], n_bars, tail_window=tail_window)
    return starts


def _phrase_windows(n_bars):
    """The phrase pick's own window rule before it was merged into window_starts."""
    if n_bars <= 8:
        return [0]
    return [*range(0, n_bars - 8 + 1, 8), *([n_bars - 8] if n_bars % 8 else [])]


@pytest.mark.parametrize("n_bars", range(1, 41))
def test_the_phrase_windows_are_the_tail_windows(monkeypatch, n_bars):
    tail = _grid_window_starts(monkeypatch, n_bars, tail_window=True)
    assert _phrase_windows(n_bars) == tail == window_starts(n_bars, tail=True)


@pytest.mark.parametrize("n_bars", range(1, 41))
def test_grid_features_scores_the_windows_of_window_starts(monkeypatch, n_bars):
    whole = _grid_window_starts(monkeypatch, n_bars, tail_window=False)
    assert whole == window_starts(n_bars, tail=False)


def test_window_starts():
    assert window_starts(5, tail=True) == window_starts(5, tail=False) == [0]
    assert window_starts(8, tail=True) == window_starts(8, tail=False) == [0]
    assert window_starts(16, tail=True) == window_starts(16, tail=False) == [0, 8]
    assert window_starts(20, tail=False) == [0, 8]
    assert window_starts(20, tail=True) == [0, 8, 12]
    assert tune_metrics.WINDOW_BARS == 8
