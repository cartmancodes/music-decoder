"""The copy table finds training runs; the copy guard redraws melodies that copy one."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from music_decoder.compose.engines import MelodyRequest
from music_decoder.compose.engines.copyguard import (
    RUN,
    CopyGuard,
    CopyTable,
    load_copy_table,
    run_keys,
)
from music_decoder.compose.model import Piece
from music_decoder.errors import CompositionError
from music_decoder.types import ChordSymbol, Note, Scale

MULT = np.random.default_rng(3).integers(1, 2**62, size=2 * (RUN - 1), dtype=np.uint64) * np.uint64(
    2
) + np.uint64(1)
# Two short "songs": (onset in sixteenths, MIDI pitch).
SONG_A = [(3 * i + (i % 2), 60 + (i * 5) % 12) for i in range(14)]
SONG_B = [(4 * i, 67 - (i * 2) % 7) for i in range(12)]


def _table() -> CopyTable:
    keys = [run_keys([o for o, _ in s], [p for _, p in s], MULT) for s in (SONG_A, SONG_B)]
    return CopyTable(mult=MULT, keys=np.unique(np.concatenate(keys)))


def _has(table: CopyTable, song: Sequence[tuple[int, int]]) -> bool:
    return table.has_run([o for o, _ in song], [p for _, p in song])


TEMPO = 100.0
PIECE = Piece(Scale.parse("C:major"), (ChordSymbol.parse("C"),), 8, TEMPO)
ALLOWED = tuple(frozenset(range(55, 73)) for _ in range(8))
REQUEST = MelodyRequest(piece=PIECE, allowed=ALLOWED, center=64)


def _melody(song: Sequence[tuple[int, int]]) -> tuple[Note, ...]:
    sixteenth = 15 / TEMPO
    return tuple(Note(o * sixteenth, (o + 1) * sixteenth, p, 80, 1.0) for o, p in song)


COPY = _melody(SONG_A)
CLEAN = _melody([(o, p + (k > 5)) for k, (o, p) in enumerate(SONG_A)])


class Inner:
    """A stand-in engine: the copying melody for seed 7 (or every seed), else a clean one."""

    def __init__(self, always_copies: bool = False) -> None:
        self.always_copies = always_copies
        self.asked: list[list[int]] = []
        self.checked: list[MelodyRequest] = []

    def check(self, request: MelodyRequest) -> None:
        self.checked.append(request)

    def write(self, request: MelodyRequest, seeds: Sequence[int]) -> list[tuple[Note, ...]]:
        self.asked.append(list(seeds))
        return [COPY if self.always_copies or s == 7 else CLEAN for s in seeds]


def test_a_run_of_a_training_song_is_found_whatever_its_key_and_start():
    table = _table()
    assert _has(table, SONG_A) and _has(table, SONG_B)
    moved = [(o + 32, p + 5) for o, p in SONG_A[2 : 2 + RUN]]
    assert _has(table, moved)
    assert table.copies(_melody(moved), TEMPO)


def test_a_melody_with_ten_notes_has_no_run():
    table = _table()
    assert not _has(table, SONG_A[: RUN - 1])
    assert not table.copies(_melody(SONG_A[: RUN - 1]), TEMPO)


def test_one_changed_interval_in_every_run_is_not_a_copy():
    table = _table()
    # SONG_A has 14 notes: every 11-note run holds the interval from note 5 to note 6.
    assert not _has(table, [(o, p + (k > 5)) for k, (o, p) in enumerate(SONG_A)])
    # and the same with one changed onset gap
    assert not _has(table, [(o + (k > 5), p) for k, (o, p) in enumerate(SONG_A)])
    assert not table.copies(CLEAN, TEMPO)


def test_run_keys_are_one_uint32_per_run():
    keys = run_keys([o for o, _ in SONG_A], [p for _, p in SONG_A], MULT)
    assert keys.dtype == np.uint32
    assert len(keys) == len(SONG_A) - RUN + 1
    assert len(run_keys([0] * (RUN - 1), [60] * (RUN - 1), MULT)) == 0


def test_the_guard_redraws_a_copy_with_a_derived_seed():
    inner = Inner()
    guard = CopyGuard(inner, "x", table=_table)
    assert guard.write(REQUEST, [7, 8]) == [CLEAN, CLEAN]
    assert guard.redraws == 1
    derived = int(np.random.SeedSequence([7, 1, 11]).generate_state(1)[0])
    assert inner.asked == [[7, 8], [derived]]


def test_the_guard_keeps_clean_melodies_without_a_redraw():
    inner = Inner()
    guard = CopyGuard(inner, "x", table=_table)
    assert guard.write(REQUEST, [1, 2]) == [CLEAN, CLEAN]
    assert (guard.redraws, inner.asked) == (0, [[1, 2]])


def test_a_guard_that_cannot_escape_raises():
    inner = Inner(always_copies=True)
    guard = CopyGuard(inner, "x", table=_table)
    with pytest.raises(CompositionError) as e:
        guard.write(REQUEST, [3])
    assert str(e.value) == (
        "melody_engine 'x': a candidate still copied a training tune after 16 redraws"
    )
    assert guard.redraws == 16
    assert [s for (s,) in inner.asked[1:]] == [
        int(np.random.SeedSequence([3, n, 11]).generate_state(1)[0]) for n in range(1, 17)
    ]


def test_the_guard_checks_with_the_inner_engine():
    inner = Inner()
    CopyGuard(inner, "x", table=_table).check(REQUEST)
    assert inner.checked == [REQUEST]


def test_a_guard_reads_no_table_until_it_writes():
    def table() -> CopyTable:
        raise AssertionError("read too early")

    CopyGuard(Inner(), "x", table=table).check(REQUEST)


def test_the_shipped_table_loads_once_and_is_sorted():
    table = load_copy_table()
    assert load_copy_table() is table
    assert table.keys.dtype == np.uint32
    assert (np.diff(table.keys.astype(np.int64)) > 0).all()
    assert 1_900_000 < len(table.keys) < 2_000_000
    assert table.mult.dtype == np.uint64 and table.mult.shape == (2 * (RUN - 1),)
    assert (table.mult % np.uint64(2) == 1).all()


def test_a_missing_table_names_its_path(monkeypatch, tmp_path):
    from music_decoder.compose.engines import copyguard

    missing = tmp_path / "copy_runs.npz"
    monkeypatch.setattr(copyguard, "COPY_PATH", missing)
    with pytest.raises(CompositionError) as e:
        load_copy_table()
    assert str(e.value) == f"melody engine data not found: {missing}"
