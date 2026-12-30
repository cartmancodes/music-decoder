"""What every new melody engine promises, on its shipped data (engines spec 6.5).

Each test runs for ``imitation``, ``diffusion`` and ``rhythm-pitch``, the bare
engine without the copy guard; what one engine alone does is tested in its own file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import ModuleType

import numpy as np
import pytest

from music_decoder.compose.engines import diffusion, imitation
from music_decoder.compose.engines import rhythm_pitch as rp
from music_decoder.compose.engines.grid import LAST, REL_LO, GridEngine, make_grid
from music_decoder.compose.phrase_tokens import QUALITIES
from music_decoder.compose.rules import cadence_pc
from music_decoder.errors import CompositionError, InvalidProgressionError
from tests.engine_helpers import REQ, SEEDS, bar_of, request_for


@dataclass(frozen=True)
class Kind:
    """An engine class, its module and the module's names for its data file and loader."""

    engine: type[GridEngine]
    module: ModuleType
    path: str  # the module constant naming the data file
    loader: str  # the module's cached loader, called on the first draw

    @property
    def name(self) -> str:
        return self.engine.name


IMITATION = Kind(imitation.ImitationEngine, imitation, "IMITATION_PATH", "_cached_data")
DIFFUSION = Kind(diffusion.DiffusionEngine, diffusion, "DIFFUSION_PATH", "_cached_model")
RHYTHM_PITCH = Kind(rp.RhythmPitchEngine, rp, "RHYTHM_PITCH_PATH", "_cached_models")
ALL = [pytest.param(k, id=k.name) for k in (IMITATION, DIFFUSION, RHYTHM_PITCH)]
# the engines that end on the cadence pitch nearest the note before (diffusion draws it)
NEAREST_CADENCE = [pytest.param(k, id=k.name) for k in (IMITATION, RHYTHM_PITCH)]


@pytest.mark.parametrize("kind", ALL)
def test_every_note_is_reachable_in_its_bar(kind):
    for melody in kind.engine().write(REQ, SEEDS):
        for n in melody:
            assert n.pitch in REQ.allowed[bar_of(REQ, n.start_s)]


@pytest.mark.parametrize("kind", ALL)
def test_the_last_bar_holds_one_note_on_its_first_beat_with_the_cadence_class(kind):
    piece = REQ.piece
    want = cadence_pc(piece.scale, piece.progression[-1])
    for melody in kind.engine().write(REQ, SEEDS):
        last = [n for n in melody if bar_of(REQ, n.start_s) == 7]
        assert len(last) == 1
        assert last[0].start_s == pytest.approx(7 * piece.bar_s)
        assert last[0].pitch % 12 == want


@pytest.mark.parametrize("kind", ALL)
def test_at_least_eight_notes(kind):
    for melody in kind.engine().write(REQ, SEEDS):
        assert len(melody) >= 8


@pytest.mark.parametrize("kind", ALL)
def test_the_same_call_gives_the_same_melodies(kind):
    assert kind.engine().write(REQ, SEEDS) == kind.engine().write(REQ, SEEDS)


@pytest.mark.parametrize("kind", ALL)
def test_different_seeds_give_different_melodies(kind):
    melodies = kind.engine().write(REQ, SEEDS)
    assert len(set(melodies)) == len(SEEDS)


@pytest.mark.parametrize("kind", ALL)
def test_a_four_bar_piece_is_refused(kind):
    short = request_for("G:major", "G Em C D", bars_per_chord=1, tempo=76)
    with pytest.raises(InvalidProgressionError) as e:
        kind.engine().check(short)
    assert str(e.value) == f"melody_engine {kind.name!r} writes 8-bar pieces; this one has 4 bars"


@pytest.mark.parametrize("tempo", [40.0, 240.0])
@pytest.mark.parametrize("kind", ALL)
def test_extreme_tempos_and_an_unusual_chord_write_a_melody(kind, tempo):
    request = request_for("C:major", "Caug G Am F Caug G Am F", bars_per_chord=1, tempo=tempo)
    assert QUALITIES[int(make_grid(request, kind.name).quality[0])] == "other"
    melodies = kind.engine().write(request, SEEDS)
    assert len(melodies) == len(SEEDS)
    for melody in melodies:
        assert len(melody) >= 8
        for n in melody:
            assert n.pitch in request.allowed[bar_of(request, n.start_s)]


@pytest.mark.parametrize("kind", NEAREST_CADENCE)
def test_the_last_note_is_the_cadence_pitch_nearest_the_note_before_it(kind):
    grid = make_grid(REQ, kind.name)
    cadence = [grid.anchor + REL_LO + int(j) for j in np.flatnonzero(grid.mask[LAST])]
    for melody in kind.engine().write(REQ, list(range(20))):
        prev, last = melody[-2].pitch, melody[-1].pitch
        assert last == min(cadence, key=lambda p: (abs(p - prev), p))


@pytest.mark.parametrize("kind", ALL)
def test_constructing_reads_no_file(kind, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a file was read")

    monkeypatch.setattr(np, "load", refuse)
    engine = kind.engine()
    engine.check(REQ)


@pytest.mark.parametrize("kind", ALL)
def test_the_data_loads_once_per_engine_on_the_first_draw(kind, monkeypatch):
    calls = []
    real = getattr(kind.module, kind.loader)
    monkeypatch.setattr(kind.module, kind.loader, lambda path: calls.append(path) or real(path))
    engine = kind.engine()
    assert calls == []
    engine.write(REQ, SEEDS)
    engine.write(REQ, SEEDS)
    assert calls == [getattr(kind.module, kind.path)]


@pytest.mark.parametrize("kind", ALL)
def test_missing_data_raises_an_error_naming_the_path(kind, monkeypatch, tmp_path):
    missing = tmp_path / getattr(kind.module, kind.path).name
    monkeypatch.setattr(kind.module, kind.path, missing)
    message = f"melody engine data not found: {missing}"
    with pytest.raises(CompositionError, match=re.escape(message)):
        kind.engine().write(REQ, SEEDS)


@pytest.mark.parametrize("kind", ALL)
def test_unreadable_data_raises_an_error_naming_the_path(kind, monkeypatch, tmp_path):
    broken = tmp_path / getattr(kind.module, kind.path).name
    broken.write_bytes(b"not a numpy file")
    monkeypatch.setattr(kind.module, kind.path, broken)
    message = f"melody engine data not readable: {broken}"
    with pytest.raises(CompositionError, match=re.escape(message)):
        kind.engine().write(REQ, SEEDS)
