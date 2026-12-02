# tests/unit/test_cli_main.py
import json
from unittest import mock

from click.testing import CliRunner

from music_decoder.cli.main import main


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
