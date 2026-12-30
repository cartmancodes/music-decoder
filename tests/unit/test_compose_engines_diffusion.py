"""The diffusion engine: masked diffusion over the 8-bar grid, on the shipped weights."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from music_decoder.compose import api
from music_decoder.compose.engines import MelodyRequest, diffusion
from music_decoder.compose.engines.diffusion import DiffusionEngine
from music_decoder.compose.engines.grid import N_PITCH, N_SLOTS, NO, make_grid
from music_decoder.compose.harmony import tonic_pc
from music_decoder.compose.model import Piece
from music_decoder.compose.phrase_tokens import QUALITIES
from music_decoder.compose.rules import cadence_pc
from music_decoder.errors import CompositionError, InvalidProgressionError
from music_decoder.tabs.tuning import STANDARD_EADGBE
from music_decoder.types import ChordSymbol, Scale

SEEDS = [1, 2, 3]


def request_for(scale: str, chords: str, *, bars_per_chord: int, tempo: float) -> MelodyRequest:
    piece = Piece(
        scale=Scale.parse(scale),
        progression=tuple(ChordSymbol.parse(c) for c in chords.split()),
        bars_per_chord=bars_per_chord,
        tempo_bpm=tempo,
    )
    return api._melody_request(piece, STANDARD_EADGBE, None)[0]


REQ = request_for("G:major", "G Em C D", bars_per_chord=2, tempo=76)


def _bar(request: MelodyRequest, start_s: float) -> int:
    """The bar a note starting at ``start_s`` sounds in (a start on a bar line is that bar)."""
    return int(start_s / request.piece.bar_s + 1e-9)


def test_every_note_is_reachable_in_its_bar():
    for melody in DiffusionEngine().write(REQ, SEEDS):
        for n in melody:
            assert n.pitch in REQ.allowed[_bar(REQ, n.start_s)]


def test_the_last_bar_holds_one_note_on_its_first_beat_with_the_cadence_class():
    piece = REQ.piece
    want = cadence_pc(piece.scale, piece.progression[-1])
    for melody in DiffusionEngine().write(REQ, SEEDS):
        last = [n for n in melody if _bar(REQ, n.start_s) == 7]
        assert len(last) == 1
        assert last[0].start_s == pytest.approx(7 * piece.bar_s)
        assert last[0].pitch % 12 == want


def test_at_least_eight_notes():
    for melody in DiffusionEngine().write(REQ, SEEDS):
        assert len(melody) >= 8


def test_the_same_call_gives_the_same_melodies():
    assert DiffusionEngine().write(REQ, SEEDS) == DiffusionEngine().write(REQ, SEEDS)


def test_different_seeds_give_different_melodies():
    melodies = DiffusionEngine().write(REQ, SEEDS)
    assert len(set(melodies)) == len(SEEDS)


def test_a_four_bar_piece_is_refused():
    short = request_for("G:major", "G Em C D", bars_per_chord=1, tempo=76)
    with pytest.raises(InvalidProgressionError) as e:
        DiffusionEngine().check(short)
    assert str(e.value) == "melody_engine 'diffusion' writes 8-bar pieces; this one has 4 bars"


@pytest.mark.parametrize("tempo", [40.0, 240.0])
def test_extreme_tempos_and_an_unusual_chord_write_a_melody(tempo):
    request = request_for("C:major", "Caug G Am F Caug G Am F", bars_per_chord=1, tempo=tempo)
    assert QUALITIES[int(make_grid(request, "diffusion").quality[0])] == "other"
    melodies = DiffusionEngine().write(request, SEEDS)
    assert len(melodies) == len(SEEDS)
    for melody in melodies:
        assert len(melody) >= 8
        for n in melody:
            assert n.pitch in request.allowed[_bar(request, n.start_s)]


def test_the_mask_does_not_change_the_chance_of_no_onset():
    net = diffusion.read_model(diffusion.DIFFUSION_PATH).net
    grid = make_grid(REQ, "diffusion")
    x = np.full((1, N_SLOTS), NO, dtype=np.int64)
    x[0, [0, 8, 16, 24]] = [12, 16, 19, 14]
    x[0, [3, 10, 25, 40, 56]] = diffusion.MASK
    every = np.ones((N_SLOTS, diffusion.N_CLASSES), dtype=bool)
    half = every.copy()
    half[:, 0:N_PITCH:2] = False  # every other pitch hidden in every slot
    cond = diffusion.grid_cond(grid, 1)
    p_every = diffusion.probabilities(net, x, cond, every, diffusion.TEMPERATURE)
    p_half = diffusion.probabilities(net, x, cond, half, diffusion.TEMPERATURE)
    np.testing.assert_allclose(p_half[..., NO], p_every[..., NO], rtol=0, atol=1e-12)
    np.testing.assert_allclose(p_half.sum(-1), 1.0, rtol=0, atol=1e-12)
    assert (p_half[..., 0:N_PITCH:2] == 0).all()


def _wide(request: MelodyRequest) -> MelodyRequest:
    """``request``'s piece with the same 30 pitches in every bar, from a
    tonic at or below MIDI 67 (the research range)."""
    piece = request.piece
    tonic = tonic_pc(piece.scale)
    a = max(p for p in range(68) if p % 12 == tonic)
    bars = tuple(frozenset(range(a - 12, a + 18)) for _ in range(piece.n_bars))
    return MelodyRequest(piece=piece, allowed=bars, center=a + 2)


def test_the_guitar_limit_does_not_thin_the_melody():
    guitar = request_for("E:minor", "Em Am Em B", bars_per_chord=2, tempo=78)
    seeds = list(range(50))
    notes = [
        np.mean([len(m) for m in DiffusionEngine().write(r, seeds)])
        for r in (guitar, _wide(guitar))
    ]
    assert abs(notes[0] - notes[1]) <= 1.5, notes


def test_constructing_reads_no_file(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a file was read")

    monkeypatch.setattr(np, "load", refuse)
    engine = DiffusionEngine()
    engine.check(REQ)


def test_the_weights_load_once_per_engine_on_the_first_draw(monkeypatch):
    calls = []
    real = diffusion._cached_model
    monkeypatch.setattr(diffusion, "_cached_model", lambda path: calls.append(path) or real(path))
    engine = DiffusionEngine()
    assert calls == []
    engine.write(REQ, SEEDS)
    engine.write(REQ, SEEDS)
    assert calls == [diffusion.DIFFUSION_PATH]


def test_missing_weights_raise_an_error_naming_the_path(monkeypatch, tmp_path):
    missing = tmp_path / "diffusion.npz"
    monkeypatch.setattr(diffusion, "DIFFUSION_PATH", missing)
    message = f"melody engine data not found: {missing}"
    with pytest.raises(CompositionError, match=re.escape(message)):
        DiffusionEngine().write(REQ, SEEDS)


def test_unreadable_weights_raise_an_error_naming_the_path(monkeypatch, tmp_path):
    broken = tmp_path / "diffusion.npz"
    broken.write_bytes(b"not a numpy file")
    monkeypatch.setattr(diffusion, "DIFFUSION_PATH", broken)
    message = f"melody engine data not readable: {broken}"
    with pytest.raises(CompositionError, match=re.escape(message)):
        DiffusionEngine().write(REQ, SEEDS)


def test_the_shipped_file_holds_the_meta_the_engine_runs_with():
    path: Path = diffusion.DIFFUSION_PATH
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"][0]))
    assert meta == {
        "d": 128,
        "layers": 4,
        "heads": 4,
        "ff": 512,
        "tempo_edges": [85, 95, 105, 115, 125, 135, 150],
        "temperature": 0.95,
    }
