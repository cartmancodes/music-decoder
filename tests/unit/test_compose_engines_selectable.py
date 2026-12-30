"""The imitation, diffusion and rhythm-pitch engines are selectable (engines spec 6.1 to 6.5)."""

from __future__ import annotations

import re
import subprocess
import sys
from typing import get_args

import pytest
from click.testing import CliRunner

from music_decoder.cli.main import main
from music_decoder.compose import api, engines, scoring
from music_decoder.compose.engines.copyguard import CopyGuard
from music_decoder.compose.engines.diffusion import DiffusionEngine
from music_decoder.compose.engines.imitation import ImitationEngine
from music_decoder.compose.engines.rhythm_pitch import RhythmPitchEngine
from music_decoder.compose.model import MelodyEngine, Piece
from music_decoder.errors import InvalidProgressionError
from music_decoder.tabs.tuning import PRESETS, STANDARD_EADGBE
from music_decoder.types import ChordSymbol, Scale

NEW = ("imitation", "diffusion", "rhythm-pitch")
INNER = {
    "imitation": ImitationEngine,
    "diffusion": DiffusionEngine,
    "rhythm-pitch": RhythmPitchEngine,
}
SCALE = Scale.parse("G:major")
CHORDS = [ChordSymbol.parse(c) for c in ("G", "Em", "C", "D")]
NEW_MODULES = tuple(
    f"music_decoder.compose.engines.{m}"
    for m in ("data", "grid", "copyguard", "diffusion", "rhythm_pitch", "imitation")
)


def _arrange(name: str, **changes: object) -> api.Arrangement:
    kwargs: dict[str, object] = {
        "bars_per_chord": 2,
        "tempo_bpm": 76,
        "seed": 4,
        "candidates": 3,
        "melody_engine": name,
    }
    kwargs.update(changes)
    return api.arrange(SCALE, CHORDS, **kwargs)  # type: ignore[arg-type]


def _no_new_engine_module_after(code: str) -> None:
    """Run ``code`` in a fresh interpreter; fail if it loaded a new engine's module."""
    check = (
        f"{code}\nimport sys\n"
        f"bad = [m for m in {NEW_MODULES!r} if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", check], check=True)


def test_names():
    assert engines.engine_names() == get_args(MelodyEngine) == ("tune", "rules", *NEW)


@pytest.mark.parametrize("name", NEW)
def test_traits(name):
    t = engines.traits(name)
    assert (t.score_terms, t.phrase_pick, t.default_pick, t.takes_prior, t.experimental) == (
        "bands",
        True,
        "phrase",
        False,
        True,
    )


@pytest.mark.parametrize("name", NEW)
def test_a_new_engine_is_its_engine_inside_the_copy_guard(name):
    made = engines.engine(name)
    assert isinstance(made, CopyGuard)
    assert isinstance(made._inner, INNER[name])
    assert made._name == name


@pytest.mark.parametrize("name", NEW)
def test_arrange_with_a_new_engine(name):
    a = _arrange(name)
    assert a.candidates == 3 and len(a.melody) >= 8
    assert a == _arrange(name)


@pytest.mark.parametrize("name", NEW)
def test_the_phrase_pick_and_one_candidate_work(name):
    one = _arrange(name, candidates=1, melody_pick="phrase")
    assert one.candidates == 1 and len(one.melody) >= 8
    two = _arrange(name, candidates=2, melody_pick="bands")
    assert two.candidates == 2 and len(two.melody) >= 8


@pytest.mark.parametrize("name", NEW)
def test_a_new_engine_in_drop_d(name):
    drop_d = PRESETS["Drop_D"]
    a = _arrange(name, tuning=drop_d)
    piece = Piece(scale=SCALE, progression=tuple(CHORDS), bars_per_chord=2, tempo_bpm=76)
    allowed = api._melody_request(piece, drop_d, None)[0].allowed
    assert len(a.melody) >= 8
    for n in a.melody:
        assert n.pitch in allowed[int(n.start_s / piece.bar_s + 1e-9)]


@pytest.mark.parametrize("name", NEW)
def test_a_four_bar_piece_is_refused(name):
    with pytest.raises(InvalidProgressionError) as e:
        _arrange(name, bars_per_chord=1)
    assert str(e.value) == f"melody_engine {name!r} writes 8-bar pieces; this one has 4 bars"


@pytest.mark.parametrize("name", NEW)
def test_a_melody_model_is_refused_before_anything_loads(name, tmp_path):
    with pytest.raises(ValueError) as e:
        api.compose_with_options(
            SCALE, CHORDS, out_dir=tmp_path, melody_engine=name, melody_model="amt"
        )
    assert str(e.value) == f"a melody model needs melody_engine 'tune' or 'rules', got {name!r}"
    assert not any(tmp_path.iterdir())
    _no_new_engine_module_after(
        "import sys\n"
        "from music_decoder.compose import api\n"
        "from music_decoder.types import ChordSymbol, Scale\n"
        "try:\n"
        "    api.compose_with_options(Scale.parse('G:major'),"
        " [ChordSymbol.parse(c) for c in 'G Em C D'.split()], out_dir=" + repr(str(tmp_path)) + ","
        f" melody_engine={name!r}, melody_model='amt')\n"
        "except ValueError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('not refused')\n"
        "assert 'torch' not in sys.modules, 'torch'\n"
    )
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("name", NEW)
def test_strum_ignores_a_new_engine(name):
    strum = _arrange(name, bars_per_chord=1, style="strum")
    assert strum == _arrange("rules", bars_per_chord=1, style="strum")
    _no_new_engine_module_after(
        "from music_decoder.compose import api\n"
        "from music_decoder.types import ChordSymbol, Scale\n"
        "api.arrange(Scale.parse('G:major'), [ChordSymbol.parse(c) for c in 'G Em C D'.split()],"
        f" style='strum', seed=4, candidates=3, melody_engine={name!r})"
    )


def test_phrase_pick_message_lists_the_engines():
    with pytest.raises(ValueError) as e:
        api.arrange_candidates(SCALE, CHORDS, melody_engine="rules", melody_pick="phrase")
    assert str(e.value) == (
        "melody_pick='phrase' needs melody_engine="
        "'tune', 'imitation', 'diffusion' or 'rhythm-pitch'"
    )


def test_a_tune_compose_loads_no_new_engine_module():
    _no_new_engine_module_after(
        "from music_decoder.compose import api\n"
        "from music_decoder.types import ChordSymbol, Scale\n"
        "api.arrange(Scale.parse('G:major'), [ChordSymbol.parse(c) for c in 'G Em C D'.split()],"
        " bars_per_chord=2, tempo_bpm=76, seed=4, candidates=2, melody_engine='tune')"
    )


def test_cli_help_marks_the_new_engines_experimental():
    out = re.sub(r"\s+", " ", CliRunner().invoke(main, ["compose", "--help"]).output)
    assert "experimental" in out and "[tune|rules|imitation|diffusion|rhythm-pitch]" in out


@pytest.mark.parametrize("name", ["tune", *NEW])
def test_a_band_scored_engine_without_the_scale_is_named(name):
    arr = _arrange("rules", candidates=1)
    with pytest.raises(ValueError) as e:
        scoring.score_arrangement(
            arr, CHORDS, bars_per_chord=2, tempo_bpm=76, tuning=STANDARD_EADGBE, melody_engine=name
        )
    assert str(e.value) == f'score_arrangement(melody_engine="{name}") needs the scale'
