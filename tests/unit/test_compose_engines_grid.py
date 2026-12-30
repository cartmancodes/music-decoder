"""The shared 8-bar frame: the request check, the anchor, the mask, the redraws and the notes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest
import torch

from music_decoder.compose import api
from music_decoder.compose.engines import MelodyRequest
from music_decoder.compose.engines.grid import (
    LAST,
    MAX_DRAWS,
    N_PITCH,
    N_SLOTS,
    NO,
    REL_LO,
    Grid,
    GridEngine,
    limited_threads,
    make_grid,
)
from music_decoder.compose.model import Piece
from music_decoder.compose.rules import cadence_pc
from music_decoder.errors import CompositionError, InvalidProgressionError
from music_decoder.tabs.tuning import PRESETS
from music_decoder.types import ChordSymbol, Scale

WIDE = frozenset(range(48, 78))  # 60 - 12 .. 60 + 17


class Fixed(GridEngine):
    """A stand-in engine whose draws are the rows it was given, one array per call."""

    name = "fixed"

    def __init__(self, draws: Sequence[npt.NDArray[np.int64]] = ()) -> None:
        self.draws = list(draws)
        self.calls: list[list[np.random.Generator]] = []

    def _draw(self, grid: Grid, rngs: Sequence[np.random.Generator]) -> npt.NDArray[np.int64]:
        self.calls.append(list(rngs))
        return self.draws[min(len(self.calls), len(self.draws)) - 1]


def _piece(chords: str, bars_per_chord: int, scale: str = "C:major") -> Piece:
    return Piece(
        scale=Scale.parse(scale),
        progression=tuple(ChordSymbol.parse(c) for c in chords.split()),
        bars_per_chord=bars_per_chord,
        tempo_bpm=100.0,
    )


def _request(
    chords: str = "C G Am G",
    bars_per_chord: int = 2,
    allowed: dict[int, frozenset[int]] | None = None,
) -> MelodyRequest:
    piece = _piece(chords, bars_per_chord)
    bars = [(allowed or {}).get(b, WIDE) for b in range(piece.n_bars)]
    return MelodyRequest(piece=piece, allowed=tuple(bars), center=64)


@pytest.fixture
def request_for():
    return _request


def _row(onsets: dict[int, int]) -> npt.NDArray[np.int64]:
    """One row: slot -> MIDI pitch, read from anchor 60."""
    row = np.full(N_SLOTS, NO, dtype=np.int64)
    for slot, pitch in onsets.items():
        row[slot] = pitch - 60 - REL_LO
    return row


# Nine onsets, slot 56 the held last note (G, the cadence class): a row the frame keeps.
GOOD = {0: 60, 3: 62, 4: 64, 8: 65, 16: 67, 24: 65, 32: 64, 40: 62, 56: 67}


def test_bar_counts(request_for):
    for chords, bars in (("C G Am F", 2), ("C G Am F C G Am F", 1), ("C G", 4), ("C", 8)):
        Fixed().check(request_for(chords, bars))
    for chords, bars, n in (("C G Am F", 1, 4), ("C G Am F", 4, 16)):
        with pytest.raises(InvalidProgressionError) as e:
            Fixed().check(request_for(chords, bars))
        assert str(e.value) == f"melody_engine 'fixed' writes 8-bar pieces; this one has {n} bars"


@pytest.mark.parametrize(("bars", "n"), [(1, 4), (4, 16)])
def test_write_checks_the_request_itself(request_for, bars, n):
    engine = Fixed([_row(GOOD)[None]])
    with pytest.raises(InvalidProgressionError) as e:
        engine.write(request_for("C G Am F", bars), [5])
    assert str(e.value) == f"melody_engine 'fixed' writes 8-bar pieces; this one has {n} bars"
    assert engine.calls == []


def test_anchor_is_the_tonic_that_covers_most_training_notes():
    grid = make_grid(_request(), "fixed")
    assert grid.anchor == 60
    assert (grid.tonic_pc, grid.mode, grid.tempo_bpm) == (0, 0, 100.0)


def test_chords_are_coded_per_slot():
    grid = make_grid(_request(), "fixed")
    # C G Am G, two bars each: roots 0, 7, 9, 7 from C; qualities maj, maj, min, maj
    assert grid.root.tolist() == [0] * 16 + [7] * 16 + [9] * 16 + [7] * 16
    assert grid.quality.tolist() == [0] * 32 + [1] * 16 + [0] * 16


def test_each_bars_chord_tones_are_kept_relative_to_the_tonic():
    # C G Am G, two bars each, in C major
    c, g, am = (0, 4, 7), (2, 7, 11), (0, 4, 9)
    assert make_grid(_request(), "fixed").tones == (c, c, g, g, am, am, g, g)
    # an "other" chord keeps its own pitch classes: Caug is C E G#
    aug = _request("Caug G Am F Caug G Am F", 1)
    assert make_grid(aug, "fixed").tones == ((0, 4, 8), g, am, (0, 5, 9)) * 2
    # relative to a tonic other than C: G Em C D in G major
    piece = _piece("G Em C D", 2, "G:major")
    request = MelodyRequest(piece=piece, allowed=(frozenset(range(55, 85)),) * 8, center=67)
    tones = ((0, 4, 7),) * 2 + ((0, 4, 9),) * 2 + ((0, 5, 9),) * 2 + ((2, 7, 11),) * 2
    assert make_grid(request, "fixed").tones == tones


def test_mask_follows_each_bars_reachable_pitches_and_the_cadence():
    req = _request(allowed={1: frozenset({60, 64})})
    grid = make_grid(req, "fixed")
    assert grid.anchor == 60
    pitches = np.arange(N_PITCH) + grid.anchor + REL_LO

    def true_at(row: int) -> set[int]:
        return {int(p) for p in pitches[grid.mask[row]]}

    for row in range(8, 16):
        assert true_at(row) == {60, 64}
    for row in [*range(8), *range(16, LAST), *range(LAST + 1, N_SLOTS)]:
        assert true_at(row) == set(range(48, 78))
    pc = cadence_pc(req.piece.scale, req.piece.progression[-1])
    assert pc == 7
    assert true_at(LAST) == {p for p in range(48, 78) if p % 12 == pc}


def test_a_bar_with_no_pitch_in_range_names_the_bar():
    with pytest.raises(CompositionError) as e:
        make_grid(_request(allowed={2: frozenset({20})}), "fixed")
    assert str(e.value) == "melody_engine 'fixed': bar 3 has no reachable pitch in its range"


def test_a_last_bar_without_a_cadence_pitch_names_it():
    with pytest.raises(CompositionError) as e:
        make_grid(_request(allowed={7: frozenset({60, 64})}), "fixed")  # cadence class is G
    message = "melody_engine 'fixed': bar 8 has no reachable cadence pitch in its range"
    assert str(e.value) == message


def test_a_last_bar_with_no_pitch_at_all_names_the_bar():
    with pytest.raises(CompositionError) as e:
        make_grid(_request(allowed={7: frozenset({20})}), "fixed")
    assert str(e.value) == "melody_engine 'fixed': bar 8 has no reachable pitch in its range"


def test_rows_become_notes_by_tunes_rule():
    (melody,) = Fixed([_row(GOOD)[None]]).write(_request(), [5])
    eighth = 30 / 100.0
    slots = sorted(GOOD)
    assert [n.pitch for n in melody] == [GOOD[s] for s in slots]
    for note, slot in zip(melody, slots, strict=True):
        later = [s for s in slots if s > slot and s // 8 == slot // 8]
        stop = later[0] if later else (slot // 8 + 1) * 8
        assert note.start_s == pytest.approx(slot * eighth)
        assert note.end_s == pytest.approx(note.start_s + 0.95 * (stop - slot) * eighth)
        assert note.velocity == (80 if slot % 8 == 0 else 75 if slot % 8 == 4 else 70)
        assert note.confidence == 1.0
    assert melody[-1].end_s - melody[-1].start_s == pytest.approx(0.95 * 8 * eighth)


def test_a_short_row_is_drawn_again_from_the_same_stream():
    short = _row({0: 60, 8: 62, 16: 64, 24: 65, 56: 67})
    engine = Fixed([short[None], _row(GOOD)[None]])
    (melody,) = engine.write(_request(), [5])
    assert len(melody) == len(GOOD)
    assert len(engine.calls) == 2
    assert engine.calls[0][0] is engine.calls[1][0]


def test_only_the_missing_rows_are_drawn_again():
    short = _row({0: 60, 8: 62, 56: 67})
    no_end = _row({s: p for s, p in GOOD.items() if s != 56})
    late = _row({**GOOD, 60: 62})
    engine = Fixed([np.stack([_row(GOOD), short, no_end, late]), np.stack([_row(GOOD)] * 3)])
    melodies = engine.write(_request(), [1, 2, 3, 4])
    assert [len(m) for m in melodies] == [len(GOOD)] * 4
    assert [len(c) for c in engine.calls] == [4, 3]
    assert engine.calls[1] == engine.calls[0][1:]


def test_each_seed_has_its_own_stream():
    engine = Fixed([np.stack([_row(GOOD)] * 2)])
    engine.write(_request(), [5, 6])
    first, second = engine.calls[0]
    assert first.integers(1 << 30) == np.random.default_rng(5).integers(1 << 30)
    assert second.integers(1 << 30) == np.random.default_rng(6).integers(1 << 30)


def test_no_melody_after_max_draws_raises():
    engine = Fixed([_row({0: 60, 56: 67})[None]])
    with pytest.raises(CompositionError) as e:
        engine.write(_request(), [5])
    assert str(e.value) == f"melody_engine 'fixed': no melody after {MAX_DRAWS} draws"
    assert len(engine.calls) == MAX_DRAWS == 12


def test_an_unreachable_pitch_from_draw_raises():
    req = _request(allowed={2: frozenset({60, 64})})
    row = _row({**GOOD, 16: 62})
    with pytest.raises(CompositionError) as e:
        Fixed([row[None]]).write(req, [5])
    assert str(e.value) == "melody_engine 'fixed' wrote an unreachable pitch in bar 3"


def test_a_last_note_off_the_cadence_class_is_unreachable():
    with pytest.raises(CompositionError) as e:
        Fixed([_row({**GOOD, 56: 60})[None]]).write(_request(), [5])
    assert str(e.value) == "melody_engine 'fixed' wrote an unreachable pitch in bar 8"


def test_no_seeds_write_nothing():
    engine = Fixed()
    assert engine.write(_request(), []) == []
    assert engine.calls == []


def test_a_tuning_other_than_standard_gives_every_bar_a_mask():
    piece = _piece("G Em C D", 2, "G:major")
    for tuning in PRESETS.values():
        request, _ = api._melody_request(piece, tuning, None)
        grid = make_grid(request, "fixed")
        assert grid.anchor % 12 == 7
        assert grid.mask.any(axis=1).all()


def test_limited_threads_restores_the_count():
    before = torch.get_num_threads()
    with limited_threads(2):
        assert torch.get_num_threads() == 2
    assert torch.get_num_threads() == before
    with pytest.raises(RuntimeError), limited_threads(3):
        raise RuntimeError
    assert torch.get_num_threads() == before


def test_limited_threads_never_raises_the_count():
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with limited_threads(4):
            assert torch.get_num_threads() == 2
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)


def test_a_missing_histogram_names_its_path(monkeypatch, tmp_path):
    from music_decoder.compose.engines import grid

    missing = tmp_path / "grid.npz"
    monkeypatch.setattr(grid, "GRID_PATH", missing)
    with pytest.raises(CompositionError) as e:
        make_grid(_request(), "fixed")
    assert str(e.value) == f"melody engine data not found: {missing}"
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a zip")
    monkeypatch.setattr(grid, "GRID_PATH", bad)
    with pytest.raises(CompositionError, match=f"melody engine data not readable: {bad}"):
        make_grid(_request(), "fixed")
