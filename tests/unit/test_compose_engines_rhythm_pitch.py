"""The rhythm-pitch engine: a rhythm model, then a pitch model, on the shipped weights."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from music_decoder.compose import api
from music_decoder.compose.engines import MelodyRequest
from music_decoder.compose.engines import rhythm_pitch as rp
from music_decoder.compose.engines.grid import LAST, N_PITCH, REL_LO, make_grid
from music_decoder.compose.engines.rhythm_pitch import RhythmPitchEngine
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
    for melody in RhythmPitchEngine().write(REQ, SEEDS):
        for n in melody:
            assert n.pitch in REQ.allowed[_bar(REQ, n.start_s)]


def test_the_last_bar_holds_one_note_on_its_first_beat_with_the_cadence_class():
    piece = REQ.piece
    want = cadence_pc(piece.scale, piece.progression[-1])
    for melody in RhythmPitchEngine().write(REQ, SEEDS):
        last = [n for n in melody if _bar(REQ, n.start_s) == 7]
        assert len(last) == 1
        assert last[0].start_s == pytest.approx(7 * piece.bar_s)
        assert last[0].pitch % 12 == want


def test_at_least_eight_notes():
    for melody in RhythmPitchEngine().write(REQ, SEEDS):
        assert len(melody) >= 8


def test_the_same_call_gives_the_same_melodies():
    assert RhythmPitchEngine().write(REQ, SEEDS) == RhythmPitchEngine().write(REQ, SEEDS)


def test_different_seeds_give_different_melodies():
    melodies = RhythmPitchEngine().write(REQ, SEEDS)
    assert len(set(melodies)) == len(SEEDS)


def test_a_four_bar_piece_is_refused():
    short = request_for("G:major", "G Em C D", bars_per_chord=1, tempo=76)
    with pytest.raises(InvalidProgressionError) as e:
        RhythmPitchEngine().check(short)
    assert str(e.value) == "melody_engine 'rhythm-pitch' writes 8-bar pieces; this one has 4 bars"


@pytest.mark.parametrize("tempo", [40.0, 240.0])
def test_extreme_tempos_and_an_unusual_chord_write_a_melody(tempo):
    request = request_for("C:major", "Caug G Am F Caug G Am F", bars_per_chord=1, tempo=tempo)
    assert QUALITIES[int(make_grid(request, "rhythm-pitch").quality[0])] == "other"
    melodies = RhythmPitchEngine().write(request, SEEDS)
    assert len(melodies) == len(SEEDS)
    for melody in melodies:
        assert len(melody) >= 8
        for n in melody:
            assert n.pitch in request.allowed[_bar(request, n.start_s)]


def test_the_last_note_is_the_cadence_pitch_nearest_the_note_before_it():
    grid = make_grid(REQ, "rhythm-pitch")
    cadence = [grid.anchor + REL_LO + int(j) for j in np.flatnonzero(grid.mask[LAST])]
    for melody in RhythmPitchEngine().write(REQ, list(range(20))):
        prev, last = melody[-2].pitch, melody[-1].pitch
        assert last == min(cadence, key=lambda p: (abs(p - prev), p))


def test_a_tie_for_the_last_note_goes_to_the_lower_pitch():
    row = np.zeros(N_PITCH, dtype=bool)
    row[[2, 14, 26]] = True
    assert rp.cadence_index(row, 8) == 2
    assert rp.cadence_index(row, 9) == 14
    assert rp.cadence_index(row, 31) == 26


def _wide(request: MelodyRequest) -> MelodyRequest:
    """``request``'s piece with the same 30 pitches in every bar, from a
    tonic at or below MIDI 67 (the research range)."""
    piece = request.piece
    tonic = tonic_pc(piece.scale)
    a = max(p for p in range(68) if p % 12 == tonic)
    bars = tuple(frozenset(range(a - 12, a + 18)) for _ in range(piece.n_bars))
    return MelodyRequest(piece=piece, allowed=bars, center=a + 2)


def test_the_guitar_limit_does_not_change_the_rhythm():
    guitar = request_for("E:minor", "Em Am Em B", bars_per_chord=2, tempo=78)
    seeds = list(range(20))
    starts = [
        [tuple(n.start_s for n in m) for m in RhythmPitchEngine().write(r, seeds)]
        for r in (guitar, _wide(guitar))
    ]
    assert starts[0] == starts[1]


def test_the_rhythm_is_drawn_without_the_mask():
    models = rp.read_models(rp.RHYTHM_PITCH_PATH)
    guitar = request_for("E:minor", "Em Am Em B", bars_per_chord=2, tempo=78)
    onsets = []
    for request in (guitar, _wide(guitar)):
        grid = make_grid(request, "rhythm-pitch")
        rngs = [np.random.default_rng(seed) for seed in range(20)]
        onsets.append(rp.draw_rhythms(models.rhythm, rp.grid_cond(grid, len(rngs)), rngs))
    assert torch.equal(onsets[0], onsets[1])
    assert (onsets[0][:, LAST] == 1).all() and (onsets[0][:, LAST + 1 :] == 0).all()


def test_masked_pitches_get_no_chance_and_an_underflow_shares_the_allowed_evenly():
    allowed = torch.zeros(N_PITCH, dtype=torch.bool)
    allowed[[3, 5, 9]] = True
    logits = torch.stack([torch.linspace(-2.0, 2.0, N_PITCH), torch.full((N_PITCH,), -np.inf)])
    p = rp.pitch_probs(logits, allowed)
    assert (p[:, ~allowed] == 0).all()
    torch.testing.assert_close(p.sum(-1), torch.ones(2))
    torch.testing.assert_close(p[1, allowed], torch.full((3,), 1 / 3))


def test_a_rhythm_short_of_seven_notes_fifty_times_is_an_error(monkeypatch):
    def sparse(model, cond, u):
        out = torch.zeros(cond.shape[:2], dtype=torch.long)
        out[:, :6] = 1
        return out

    monkeypatch.setattr(rp, "sample_rhythm", sparse)
    message = "melody_engine 'rhythm-pitch': no rhythm with 7 notes after 50 draws"
    with pytest.raises(CompositionError, match=re.escape(message)):
        RhythmPitchEngine().write(REQ, SEEDS)


def test_constructing_reads_no_file(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a file was read")

    monkeypatch.setattr(np, "load", refuse)
    engine = RhythmPitchEngine()
    engine.check(REQ)


def test_the_weights_load_once_per_engine_on_the_first_draw(monkeypatch):
    calls = []
    real = rp._cached_models
    monkeypatch.setattr(rp, "_cached_models", lambda path: calls.append(path) or real(path))
    engine = RhythmPitchEngine()
    assert calls == []
    engine.write(REQ, SEEDS)
    engine.write(REQ, SEEDS)
    assert calls == [rp.RHYTHM_PITCH_PATH]


def test_missing_weights_raise_an_error_naming_the_path(monkeypatch, tmp_path):
    missing = tmp_path / "rhythm_pitch.npz"
    monkeypatch.setattr(rp, "RHYTHM_PITCH_PATH", missing)
    message = f"melody engine data not found: {missing}"
    with pytest.raises(CompositionError, match=re.escape(message)):
        RhythmPitchEngine().write(REQ, SEEDS)


def test_unreadable_weights_raise_an_error_naming_the_path(monkeypatch, tmp_path):
    broken = tmp_path / "rhythm_pitch.npz"
    broken.write_bytes(b"not a numpy file")
    monkeypatch.setattr(rp, "RHYTHM_PITCH_PATH", broken)
    message = f"melody engine data not readable: {broken}"
    with pytest.raises(CompositionError, match=re.escape(message)):
        RhythmPitchEngine().write(REQ, SEEDS)


def test_the_shipped_file_holds_the_meta_the_engine_runs_with():
    path: Path = rp.RHYTHM_PITCH_PATH
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"][0]))
    assert meta == {
        "d": 128,
        "heads": 4,
        "rhythm_layers": 4,
        "pitch_enc_layers": 2,
        "pitch_dec_layers": 4,
        "tempo_edges": [80, 95, 110, 125, 140],
        "max_dist": 16,
    }
