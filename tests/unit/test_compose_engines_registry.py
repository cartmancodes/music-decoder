"""The melody engine registry: names, traits, lazy creation (engines spec 6.1 to 6.3)."""

import subprocess
import sys
from typing import get_args

import pytest

from music_decoder.compose import engines
from music_decoder.compose.model import MelodyEngine


def test_registry_names_are_the_melody_engine_literal():
    names = ("tune", "rules", "imitation", "diffusion", "rhythm-pitch")
    assert engines.engine_names() == get_args(MelodyEngine) == names


def test_traits_of_tune_and_rules():
    t, r = engines.traits("tune"), engines.traits("rules")
    assert (t.score_terms, t.phrase_pick, t.default_pick, t.takes_prior, t.experimental) == (
        "bands",
        True,
        "phrase",
        True,
        False,
    )
    assert (r.score_terms, r.phrase_pick, r.default_pick, r.takes_prior, r.experimental) == (
        "rules",
        False,
        "bands",
        True,
        False,
    )


def test_unknown_engine_message_lists_the_names():
    with pytest.raises(ValueError) as e:
        engines.traits("jazz")
    assert str(e.value) == (
        "melody_engine must be 'tune', 'rules', 'imitation', 'diffusion' or 'rhythm-pitch', "
        "got 'jazz'"
    )


def test_unknown_engine_is_refused_by_engine_too():
    with pytest.raises(ValueError, match="got 'jazz'"):
        engines.engine("jazz")


def test_quoted():
    assert engines.quoted(["a"]) == "'a'"
    assert engines.quoted(["a", "b"]) == "'a' or 'b'"
    assert engines.quoted(["a", "b", "c"]) == "'a', 'b' or 'c'"
    assert engines.quoted(["a"], quote='"') == '"a"'


def test_engine_is_created_once():
    assert engines.engine("tune") is engines.engine("tune")


def test_names_with():
    assert engines.names_with(lambda t: t.phrase_pick) == (
        "tune",
        "imitation",
        "diffusion",
        "rhythm-pitch",
    )
    assert engines.names_with(lambda t: t.takes_prior) == ("tune", "rules")


def test_reading_the_registry_imports_no_engine_module_and_no_torch():
    # `import music_decoder` already loads compose.api, tune and melody; reading
    # the registry must add neither torch nor any engine's module.
    engine_modules = ("classic", "grid", "copyguard", "diffusion", "rhythm_pitch", "imitation")
    mods = ("torch", *(f"music_decoder.compose.engines.{m}" for m in engine_modules))
    code = (
        "import sys; from music_decoder.compose import engines; "
        "[engines.traits(n) for n in engines.engine_names()]; "
        f"mods = {mods!r}; "
        "bad = [m for m in mods if m in sys.modules]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
