"""`music-decoder fetch-models` and the model checks in `doctor`."""

from pathlib import Path
from unittest import mock

from click.testing import CliRunner

from music_decoder.cli.main import main


def test_fetch_models_fetches_demucs_and_soundfont(tmp_path: Path) -> None:
    sf = tmp_path / "GeneralUser-GS.sf2"
    with (
        mock.patch("music_decoder.assets.fetch_demucs") as demucs,
        mock.patch("music_decoder.assets.fetch_soundfont", return_value=sf) as soundfont,
    ):
        r = CliRunner().invoke(main, ["fetch-models"])
    assert r.exit_code == 0, r.output
    demucs.assert_called_once_with()
    soundfont.assert_called_once_with()
    assert "Demucs" in r.output
    assert str(sf) in r.output


def test_fetch_models_flags_skip_steps() -> None:
    with (
        mock.patch("music_decoder.assets.fetch_demucs") as demucs,
        mock.patch("music_decoder.assets.fetch_soundfont") as soundfont,
    ):
        r = CliRunner().invoke(main, ["fetch-models", "--no-demucs", "--no-soundfont"])
    assert r.exit_code == 0, r.output
    demucs.assert_not_called()
    soundfont.assert_not_called()


def test_fetch_models_continues_after_a_failure_and_exits_nonzero(tmp_path: Path) -> None:
    with (
        mock.patch("music_decoder.assets.fetch_demucs", side_effect=OSError("offline")),
        mock.patch(
            "music_decoder.assets.fetch_soundfont", return_value=tmp_path / "x.sf2"
        ) as soundfont,
    ):
        r = CliRunner().invoke(main, ["fetch-models"])
    assert r.exit_code == 1
    soundfont.assert_called_once()
    assert "offline" in r.output


def test_doctor_reports_demucs_cache_and_soundfont_without_failing_on_missing_demucs() -> None:
    with (
        mock.patch("music_decoder.assets.demucs_weights_cached", return_value=False),
        mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"),
    ):
        r = CliRunner().invoke(main, ["doctor"])
    assert "demucs weights" in r.output
    assert "fetch-models" in r.output
    assert "soundfont" in r.output
    assert "FAIL" not in r.output.split("demucs weights")[1].splitlines()[0]


def test_fetch_models_prints_each_step_word_for_word(tmp_path: Path) -> None:
    sf = tmp_path / "GeneralUser-GS.sf2"
    audiobox = tmp_path / "audiobox"
    amt = tmp_path / "amt"
    for folder, size in ((audiobox, 1_500_000), (amt, 250_000)):
        (folder / "sub").mkdir(parents=True)
        (folder / "sub" / "w.bin").write_bytes(b"\0" * size)
    with (
        mock.patch("music_decoder.assets.fetch_demucs", return_value=tmp_path / "ignored"),
        mock.patch("music_decoder.assets.fetch_soundfont", return_value=sf),
        mock.patch("music_decoder.assets.fetch_audiobox", return_value=audiobox),
        mock.patch("music_decoder.assets.fetch_amt", return_value=amt),
    ):
        r = CliRunner().invoke(main, ["fetch-models", "--composer-models"])
    assert r.exit_code == 0, r.output
    assert r.output == (
        "Demucs htdemucs_6s weights ...\n"
        "  OK (cached)\n"
        "GeneralUser GS soundfont ...\n"
        f"  OK: {sf}\n"
        "Audiobox Aesthetics weights (facebook/audiobox-aesthetics) ...\n"
        f"  OK: {audiobox} (1.5 MB)\n"
        "Anticipatory Music Transformer weights (stanford-crfm/music-small-800k) ...\n"
        f"  OK: {amt} (0.2 MB)\n"
    )


def test_fetch_models_prints_each_failure_word_for_word() -> None:
    with (
        mock.patch("music_decoder.assets.fetch_demucs", side_effect=ImportError("no torch")),
        mock.patch("music_decoder.assets.fetch_soundfont", side_effect=ImportError("no sf")),
        mock.patch("music_decoder.assets.fetch_audiobox", side_effect=ImportError("no hf")),
        mock.patch("music_decoder.assets.fetch_amt", side_effect=OSError("offline")),
    ):
        r = CliRunner().invoke(main, ["fetch-models", "--composer-models"])
    assert r.exit_code == 1
    assert r.output == (
        "Demucs htdemucs_6s weights ...\n"
        "  FAILED: no torch\n"
        "GeneralUser GS soundfont ...\n"
        "  FAILED: no sf (the bundled TimGM6mb soundfont will be used)\n"
        "Audiobox Aesthetics weights (facebook/audiobox-aesthetics) ...\n"
        '  FAILED: no hf; install the ml extra: pip install -e ".[ml]"\n'
        "Anticipatory Music Transformer weights (stanford-crfm/music-small-800k) ...\n"
        "  FAILED: offline\n"
    )


def test_fetch_models_soundfont_failure_other_than_import(tmp_path: Path) -> None:
    with (
        mock.patch("music_decoder.assets.fetch_demucs"),
        mock.patch("music_decoder.assets.fetch_soundfont", side_effect=OSError("offline")),
        mock.patch("music_decoder.assets.fetch_amt", side_effect=ModuleNotFoundError("no amt")),
        mock.patch("music_decoder.assets.fetch_audiobox", return_value=tmp_path),
    ):
        r = CliRunner().invoke(main, ["fetch-models", "--no-demucs", "--composer-models"])
    assert r.exit_code == 1
    assert r.output == (
        "GeneralUser GS soundfont ...\n"
        "  FAILED: offline (the bundled TimGM6mb soundfont will be used)\n"
        "Audiobox Aesthetics weights (facebook/audiobox-aesthetics) ...\n"
        f"  OK: {tmp_path} (0.0 MB)\n"
        "Anticipatory Music Transformer weights (stanford-crfm/music-small-800k) ...\n"
        '  FAILED: no amt; install the ml extra: pip install -e ".[ml]"\n'
    )


def test_productionize_turns_package_and_value_errors_into_click_errors(tmp_path: Path) -> None:
    from music_decoder.errors import MusicDecoderError

    for error in (MusicDecoderError("broken song"), ValueError("bad value")):
        with mock.patch("music_decoder.cli.main.productionize", side_effect=error):
            r = CliRunner().invoke(main, ["productionize", "--hisaab", "--out", str(tmp_path)])
        assert r.exit_code == 1, r.output
        assert r.output.endswith(f"Error: {error}\n")
