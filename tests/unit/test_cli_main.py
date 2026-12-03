# tests/unit/test_cli_main.py
import json
from typing import get_args, get_type_hints
from unittest import mock

import click
import pytest
from click.testing import CliRunner

from music_decoder.cli.main import _COMPOSE_STYLES, _TUNINGS, main
from music_decoder.compose.api import compose_with_options
from music_decoder.compose.arrangement import Style
from music_decoder.compose.model import Sound
from music_decoder.compose.scoring import MelodyEngine, MelodyPick
from music_decoder.productionize.config import PopRapBeat, PopRapLead, ProductionStyle
from music_decoder.tabs.tuning import TUNING_CHOICES


def test_help_runs():
    r = CliRunner().invoke(main, ["--help"])
    assert r.exit_code == 0
    assert "analyze" in r.output and "compose" in r.output


def test_analyze_subcommand_calls_api(tmp_path):
    with mock.patch("music_decoder.cli.main.analyze") as a:
        a.return_value = mock.Mock(
            source=str(tmp_path / "x.wav"),
            duration_s=10.0,
            sample_rate_hz=22050,
            key=mock.Mock(tonic="C", mode="major"),
            chord_progression=(),
            tab=(),
            tempo_bpm=120.0,
            beat_times_s=(),
            metadata={},
        )
        r = CliRunner().invoke(main, ["analyze", str(tmp_path / "x.wav"), "--format", "json"])
    assert r.exit_code == 0


def test_compose_subcommand_calls_api(tmp_path):
    with mock.patch("music_decoder.cli.main.compose_with_options") as c:
        c.return_value = mock.Mock(
            midi_path=tmp_path / "a.mid",
            wav_path=tmp_path / "a.wav",
            ascii_tab="e|---",
            melody_notes=(),
            chord_voicings=(),
            metadata={"seed": 42},
        )
        r = CliRunner().invoke(
            main,
            [
                "compose",
                "--scale",
                "C:major",
                "--progression",
                "Cmaj7 Am7 Dm7 G7",
                "--out",
                str(tmp_path),
            ],
        )
    assert r.exit_code == 0
    c.assert_called_once()


def test_cli_compose_accepts_sound(tmp_path):
    with mock.patch("music_decoder.compose.api.render_wav") as render:
        render.side_effect = lambda midi_path, out_path: out_path.write_bytes(b"RIFF")
        r = CliRunner().invoke(
            main,
            [
                "compose",
                "--scale",
                "C:major",
                "--progression",
                "C G",
                "--sound",
                "soundfont",
                "--seed",
                "1",
                "--out",
                str(tmp_path),
                "--format",
                "json",
            ],
        )
    assert r.exit_code == 0 and '"sound": "soundfont"' in r.output


def test_cli_accepts_candidates(tmp_path):
    with mock.patch("music_decoder.compose.api.render_wav") as render:
        render.side_effect = lambda midi_path, out_path: out_path.write_bytes(b"RIFF")
        r = CliRunner().invoke(
            main,
            [
                "compose",
                "--scale",
                "C:major",
                "--progression",
                "C G",
                "--candidates",
                "3",
                "--seed",
                "1",
                "--out",
                str(tmp_path),
                "--format",
                "json",
            ],
        )
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["metadata"]["candidates"] == 3


def test_cli_candidates_default_to_the_api_default(tmp_path):
    # The CLI passes None; compose_with_options makes it 12 (200 with --melody-pick phrase).
    with mock.patch("music_decoder.cli.main.compose_with_options") as c:
        c.return_value = mock.Mock(
            midi_path=tmp_path / "a.mid",
            wav_path=tmp_path / "a.wav",
            ascii_tab="e|---",
            melody_notes=(),
            chord_voicings=(),
            metadata={},
        )
        r = CliRunner().invoke(
            main, ["compose", "--scale", "C:major", "--progression", "C G", "--out", str(tmp_path)]
        )
    assert r.exit_code == 0 and c.call_args.kwargs["candidates"] is None


def test_compose_invalid_scale():
    r = CliRunner().invoke(
        main,
        [
            "compose",
            "--scale",
            "C:dorian",
            "--progression",
            "C",
            "--out",
            "/tmp",
        ],
    )
    assert r.exit_code != 0


def test_doctor_runs():
    with mock.patch("music_decoder.cli.main._doctor_checks", return_value=0):
        r = CliRunner().invoke(main, ["doctor"])
    assert r.exit_code == 0


def test_analyze_missing_file_prints_error_and_exits_1(tmp_path):
    result = CliRunner().invoke(main, ["analyze", str(tmp_path / "missing.wav")])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert isinstance(result.exception, SystemExit)


def _choices(command: str, option: str) -> tuple[str, ...]:
    param = next(p for p in main.commands[command].params if p.name == option)
    assert isinstance(param.type, click.Choice)
    return tuple(param.type.choices)


def test_compose_choices_come_from_the_library_types():
    assert _choices("compose", "melody_engine") == get_args(MelodyEngine)
    assert _choices("compose", "melody_pick") == get_args(MelodyPick)
    sound = get_args(get_type_hints(compose_with_options)["sound"])
    assert _choices("compose", "sound") == get_args(Sound) == sound == ("soundfont", "plucked")


def test_compose_style_choices_keep_the_cli_order():
    assert _choices("compose", "style") == _COMPOSE_STYLES == ("arpeggio", "strum", "fingerstyle")
    assert set(_COMPOSE_STYLES) == set(get_args(Style))


@pytest.mark.parametrize(
    ("option", "library_type"),
    [("style", ProductionStyle), ("lead", PopRapLead), ("beat", PopRapBeat)],
)
def test_productionize_choices_come_from_the_library_types(option, library_type):
    assert _choices("productionize", option) == get_args(library_type)


def test_tunings_follow_tuning_choices_with_the_drop_d_alias():
    expected = ["EADGBE", "Drop D", "Drop-D", "Eb", "D standard", "Drop C", "DADGAD"]
    assert list(_TUNINGS) == expected
    assert list(_choices("analyze", "tuning")) == list(_choices("compose", "tuning")) == expected
    assert _TUNINGS["Drop-D"] == TUNING_CHOICES["Drop D"]
    assert all(_TUNINGS[name] == tuning for name, tuning in TUNING_CHOICES.items())
