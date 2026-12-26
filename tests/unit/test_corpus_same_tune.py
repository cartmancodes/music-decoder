"""Same tune: two melodies are one tune when they share enough runs of seven notes."""

from __future__ import annotations

import random

from music_decoder.compose.tune_corpus import Song, SongNote
from music_decoder.corpus.same_tune import FIGURE_LENGTH, MIN_SHARE, TuneIndex, figures

Melody = list[tuple[int, int]]  # (onset in sixteenths, MIDI pitch)


def _song(melody: Melody) -> Song:
    return Song(
        name="s",
        keys=((0, "major"),),
        tempo=120,
        phrases=(),
        notes=tuple(SongNote(onset, 1, pitch) for onset, pitch in melody),
        chords=(),
        bar_keys=(),
    )


def _melody(seed: int, n: int) -> Melody:
    """``n`` notes of a random walk in pitch and onset gap."""
    rng = random.Random(seed)
    out, onset, pitch = [], 0, 64
    for _ in range(n):
        out.append((onset, pitch))
        onset += rng.choice((1, 2, 3, 4, 6))
        pitch = min(max(pitch + rng.choice((-4, -3, -2, -1, 1, 2, 3, 5)), 48), 84)
    return out


def _then(first: Melody, second: Melody) -> Melody:
    """``second`` played after ``first``, a quarter note after its last onset."""
    start = first[-1][0] + 4 - second[0][0]
    return first + [(onset + start, pitch) for onset, pitch in second]


def _moved(melody: Melody, *, semitones: int = 0, sixteenths: int = 0) -> Melody:
    return [(onset + sixteenths, pitch + semitones) for onset, pitch in melody]


def test_constants() -> None:
    assert FIGURE_LENGTH == 7
    assert MIN_SHARE == 0.5


def test_figures_ignore_key_and_position() -> None:
    melody = _melody(1, 20)
    same = figures(_song(melody))
    assert same == figures(_song(_moved(melody, semitones=5, sixteenths=32)))
    assert 0 < len(same) <= 14


def test_a_song_under_seven_notes_has_no_figures_and_matches_nothing() -> None:
    short = _song(_melody(2, 6))
    assert figures(short) == frozenset()
    index = TuneIndex()
    index.add("a", _song(_melody(2, 30)))  # its first six notes are the short song
    assert index.match(short) is None
    only_short = TuneIndex()
    only_short.add("short", short)
    assert only_short.match(_song(_melody(2, 30))) is None
    assert only_short.match(short) is None


def test_a_transposed_copy_matches() -> None:
    melody = _melody(3, 40)
    index = TuneIndex()
    index.add("a", _song(melody))
    assert index.match(_song(_moved(melody, semitones=-3))) == "a"


def _shared(a: Melody, b: Melody) -> int:
    return len(figures(_song(a)) & figures(_song(b)))


def test_half_of_the_smaller_set_is_enough_and_less_is_not() -> None:
    big = _melody(4, 30)  # 24 figures
    # the candidate is the smaller: 20 notes, 14 figures, the first 13 (7 figures) or 12 (6)
    # notes from the kept song
    half, under = _then(big[:13], _melody(5, 7)), _then(big[:12], _melody(5, 8))
    assert len(figures(_song(big))) == 24 and len(figures(_song(half))) == 14
    assert (_shared(half, big), _shared(under, big)) == (7, 6)
    index = TuneIndex()
    index.add("big", _song(big))
    assert index.match(_song(half)) == "big"
    assert index.match(_song(under)) is None

    small = _melody(6, 20)  # 14 figures
    # the kept song is the smaller: a 40-note candidate holding 7 or 6 of its figures
    half, under = _then(small[:13], _melody(7, 27)), _then(small[:12], _melody(7, 28))
    assert len(figures(_song(small))) == 14 and len(figures(_song(half))) == 34
    assert (_shared(half, small), _shared(under, small)) == (7, 6)
    index = TuneIndex()
    index.add("small", _song(small))
    assert index.match(_song(half)) == "small"
    assert index.match(_song(under)) is None


def test_the_kept_song_owning_most_figures_wins() -> None:
    first, second = _melody(8, 30), _melody(9, 30)
    candidate = _then(first[:14], second[:18])  # 8 figures of the first, 12 of the second
    assert (_shared(candidate, first), _shared(candidate, second)) == (8, 12)
    index = TuneIndex()
    index.add("a", _song(first))
    index.add("b", _song(second))
    assert index.match(_song(candidate)) == "b"


def test_a_figure_keeps_its_first_owner_and_ties_go_to_the_smaller_name() -> None:
    first, second = _melody(10, 14), _melody(11, 14)  # 8 figures each
    index = TuneIndex()
    index.add("c", _song(first))
    index.add("a", _song(first))  # owns none of the figures: "c" held them first
    index.add("b", _song(second))
    assert index.match(_song(first)) == "c"
    candidate = _then(first, second)  # all 8 figures of each
    assert (_shared(candidate, first), _shared(candidate, second)) == (8, 8)
    assert index.match(_song(candidate)) == "b"


def test_unrelated_melodies_do_not_match() -> None:
    index = TuneIndex()
    for seed in range(20, 30):
        index.add(f"s{seed}", _song(_melody(seed, 60)))
    assert index.match(_song(_melody(99, 60))) is None
