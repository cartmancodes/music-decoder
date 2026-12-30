"""The research trainers build the networks the engines ship (design 2026-12-30)."""

import importlib
from pathlib import Path

import pytest

TRAINERS = ("masked_diffusion", "rhythm_pitch_transformer", "structure_imitation")


@pytest.mark.parametrize("folder", TRAINERS)
def test_a_trainer_imports_and_has_a_main(folder: str) -> None:
    module = importlib.import_module(f"spikes.melody_algos.{folder}.train")
    assert callable(module.main)


def test_the_trainers_define_no_network_of_their_own() -> None:
    from torch import nn

    for folder in TRAINERS[:2]:
        module = importlib.import_module(f"spikes.melody_algos.{folder}.train")
        own = [
            name
            for name, value in vars(module).items()
            if isinstance(value, type)
            and issubclass(value, nn.Module)
            and value.__module__ == module.__name__
        ]
        assert own == [], own


def test_the_diffusion_trainer_uses_the_engine_network() -> None:
    from music_decoder.compose.engines import diffusion
    from spikes.melody_algos.masked_diffusion import train

    assert train.Net is diffusion.Net


def test_the_rhythm_pitch_trainer_uses_the_engine_networks() -> None:
    from music_decoder.compose.engines import rhythm_pitch
    from spikes.melody_algos.rhythm_pitch_transformer import train

    assert train.RhythmModel is rhythm_pitch.RhythmModel
    assert train.PitchModel is rhythm_pitch.PitchModel


def test_no_research_file_patches_the_import_path() -> None:
    root = Path(__file__).resolve().parents[2] / "spikes/melody_algos"
    assert [p.name for p in root.rglob("*.py") if "sys.path" in p.read_text()] == []
