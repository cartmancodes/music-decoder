"""Phrase labels for songs without human labels."""

from __future__ import annotations

from music_decoder.compose.phrase_tokens import phrase_starts
from music_decoder.compose.tune_corpus import Song, SongNote, window_starts
from music_decoder.corpus.phrases import capital_letters, label_phrases


def _song(notes: list[SongNote]) -> Song:
    return Song(
        name="yt-test",
        keys=((0, "major"),),
        tempo=100,
        phrases=(),
        notes=tuple(notes),
        chords=(),
        bar_keys=((0, "major"),),
    )


def _bar(bar: int, pitches: list[int], *, step: int = 4, stop: int = 16) -> list[SongNote]:
    """Notes of ``step`` sixteenths from the bar's start, one per pitch, ending by ``stop``."""
    lo = bar * 16
    return [
        SongNote(lo + i * step, min(step, stop - i * step), p)
        for i, p in enumerate(pitches)
        if i * step < stop
    ]


_HALF = [[60, 62, 64, 65], [67, 65, 64, 62], [60, 64, 67, 72], [71, 67, 64, 60]]


def test_two_equal_four_bar_halves_are_one_letter() -> None:
    notes = [n for b, ps in enumerate(_HALF + _HALF) for n in _bar(b, ps)]
    song = label_phrases(_song(notes))
    assert song.phrases == (("A", 0, 4), ("A", 4, 4))
    assert window_starts(song) == [0]
    assert song.notes == tuple(notes)


def test_a_transposed_restatement_keeps_its_letter() -> None:
    up = [[p + 2 for p in ps] for ps in _HALF]
    notes = [n for b, ps in enumerate(_HALF + up) for n in _bar(b, ps)]
    assert label_phrases(_song(notes)).phrases == (("A", 0, 4), ("A", 4, 4))


def test_a_different_figure_gets_the_next_capital() -> None:
    other = [[72, 60, 72, 60], [62, 62, 62, 62], [60, 64, 67, 72], [71, 67, 64, 60]]
    notes = [n for b, ps in enumerate(_HALF + other + _HALF) for n in _bar(b, ps)]
    assert label_phrases(_song(notes)).phrases == (("A", 0, 4), ("B", 4, 4), ("A", 8, 4))


def test_a_rest_of_one_beat_before_a_bar_starts_a_phrase_there() -> None:
    bars = [_bar(0, _HALF[0]), _bar(1, _HALF[1]), _bar(2, _HALF[2], stop=12)]
    bars += [_bar(b, _HALF[b % 4]) for b in range(3, 6)]
    song = label_phrases(_song([n for bar in bars for n in bar]))
    assert phrase_starts(song) == [0, 3]
    assert [(first, bars) for _, first, bars in song.phrases] == [(0, 3), (3, 3)]


def test_a_rest_of_less_than_a_beat_does_not_start_a_phrase() -> None:
    bars = [_bar(0, _HALF[0]), _bar(1, _HALF[1]), _bar(2, _HALF[2], stop=13)]
    bars += [_bar(b, _HALF[b % 4]) for b in range(3, 6)]
    song = label_phrases(_song([n for bar in bars for n in bar]))
    assert phrase_starts(song) == [0, 4]


def test_a_rest_straddling_the_bar_line_counts() -> None:
    bars = [_bar(0, _HALF[0]), _bar(1, _HALF[1]), _bar(2, _HALF[2], stop=14)]
    bars += [[SongNote(3 * 16 + 2, 2, 60), *_bar(3, _HALF[3])[1:]]]
    bars += [_bar(b, _HALF[b % 4]) for b in range(4, 6)]
    song = label_phrases(_song([n for bar in bars for n in bar]))
    assert phrase_starts(song) == [0, 3]


def test_a_note_held_over_the_bar_line_is_no_rest() -> None:
    held = [SongNote(2 * 16, 4, 60), SongNote(2 * 16 + 4, 20, 62)]  # into bar 3
    bars = [_bar(0, _HALF[0]), _bar(1, _HALF[1]), held, _bar(4, _HALF[0])]
    song = label_phrases(_song([n for bar in bars for n in bar]))
    assert phrase_starts(song) == [0, 4]
    assert song.phrases[0][1:] == (0, 4)


def test_an_empty_bar_run_in_the_middle_is_an_x_phrase() -> None:
    bars = [_bar(b, _HALF[b]) for b in range(4)]
    bars += [_bar(b, _HALF[b - 6]) for b in range(6, 10)]
    song = label_phrases(_song([n for bar in bars for n in bar]))
    assert song.phrases == (("A", 0, 4), ("x", 4, 2), ("A", 6, 4))
    assert phrase_starts(song) == [0, 6]


def test_a_long_empty_run_is_cut_every_four_bars() -> None:
    bars = [_bar(b, _HALF[b]) for b in range(4)]
    bars += [_bar(b, _HALF[b - 10]) for b in range(10, 14)]
    song = label_phrases(_song([n for bar in bars for n in bar]))
    assert song.phrases == (("A", 0, 4), ("x", 4, 4), ("x", 8, 2), ("A", 10, 4))


def test_bars_before_the_first_note_and_after_the_last_are_left_out() -> None:
    notes = [n for b, ps in enumerate(_HALF, start=2) for n in _bar(b, ps)]
    assert label_phrases(_song(notes)).phrases == (("A", 2, 4),)


def test_phrases_cover_every_bar_once_in_order() -> None:
    bars = [_bar(b, _HALF[b % 4]) for b in range(11)]
    bars[5] = _bar(5, [60, 61], stop=8)
    song = label_phrases(_song([n for bar in bars for n in bar]))
    covered = [bar for _, first, n in song.phrases for bar in range(first, first + n)]
    assert covered == list(range(11))
    assert all(1 <= n <= 4 for _, _, n in song.phrases)


def test_a_phrase_of_fewer_than_six_notes_gets_a_new_capital() -> None:
    short = [_bar(0, [60, 62, 64, 65]), _bar(1, [67], stop=8)]  # 5 notes, then a rest
    again = [_bar(2, [60, 62, 64, 65]), _bar(3, [67], stop=8)]
    song = label_phrases(_song([n for bar in short + again for n in bar]))
    assert song.phrases == (("A", 0, 2), ("B", 2, 2))


def test_a_song_without_notes_has_no_phrases() -> None:
    assert label_phrases(_song([])).phrases == ()


def test_capitals_continue_past_z() -> None:
    letters = capital_letters()
    first = [next(letters) for _ in range(28)]
    assert first[:3] == ["A", "B", "C"]
    assert first[25:] == ["Z", "AA", "AB"]
    assert all(letter.isupper() for letter in first)


def test_more_than_26_figures_continue_with_two_capitals() -> None:
    bars = [_bar(b, [60, 61 + b, 60, 62, 60, 64], step=2, stop=12) for b in range(28)]
    song = label_phrases(_song([n for bar in bars for n in bar]))
    letters = [letter for letter, _, _ in song.phrases]
    assert letters[:2] == ["A", "B"]
    assert letters[25:] == ["Z", "AA", "AB"]
    assert phrase_starts(song) == list(range(28))
