import dataclasses

import pytest

from music_decoder.compose import api, arrangement, model, scoring
from music_decoder.compose.model import Piece
from music_decoder.types import ChordSymbol, Scale


def _piece() -> Piece:
    return Piece(
        scale=Scale.parse("C:major"),
        progression=tuple(ChordSymbol.parse(c) for c in "C G Am F".split()),
        bars_per_chord=2,
        tempo_bpm=120.0,
    )


def test_piece_counts_its_bars_and_times_its_beats():
    piece = _piece()
    assert piece.n_bars == 8
    assert piece.beat_s == 0.5
    assert piece.bar_s == 2.0


def test_piece_names_the_chord_of_each_bar():
    piece = _piece()
    assert piece.chord_of_bar(0) == ChordSymbol.parse("C")
    assert piece.chord_of_bar(3) == ChordSymbol.parse("G")
    assert piece.chord_of_bar(7) == ChordSymbol.parse("F")


def test_piece_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        _piece().tempo_bpm = 90.0  # type: ignore[misc]


def test_the_composer_modules_share_the_model_types():
    assert api.Arrangement is model.Arrangement
    assert api.MelodyEngine is scoring.MelodyEngine is model.MelodyEngine
    assert api.MelodyPick is scoring.MelodyPick is model.MelodyPick
    assert arrangement.Style is model.Style
