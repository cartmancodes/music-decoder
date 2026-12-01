import json
from dataclasses import replace
from pathlib import Path
from unittest import mock

from click.testing import CliRunner

from music_decoder.cli.main import main
from music_decoder.productionize import Production, ProductionError
from music_decoder.productionize.config import PercussionLayer
from music_decoder.productionize.master import MasterReport
from music_decoder.productionize.qc import Check, QcReport
from music_decoder.productionize.song import Song


def _production(tmp_path: Path, *, passed: bool = True) -> Production:
    return Production(
        wav_path=tmp_path / "production.wav",
        mp3_path=tmp_path / "production.mp3",
        raw_mix_path=tmp_path / "production_raw.wav",
        stem_paths={"drums": tmp_path / "production_stem_drums.wav"},
        master=MasterReport(-10.5, -1.93, 4.8, 2.0, 0.9, 2),
        qc=QcReport((Check("loudness (WAV)", passed, "-10.5 LUFS", "-10.5 +-0.3 LU"),)),
        metadata={"credits": ["Piano: Salamander Grand Piano V3 by Alexander Holm (CC BY 3.0)"]},
    )


def test_help_lists_the_new_commands():
    r = CliRunner().invoke(main, ["--help"])
    assert "productionize" in r.output and "fetch-samples" in r.output


def test_productionize_passes_its_options_to_the_api(tmp_path):
    with mock.patch("music_decoder.cli.main.productionize") as p:
        p.return_value = _production(tmp_path)
        r = CliRunner().invoke(
            main,
            [
                "productionize", str(tmp_path / "take"),
                "--out", str(tmp_path / "out"),
                "--name", "night",
                "--title", "Night Drive",
                "--key", "Am",
                "--progression", "Am F C G",
                "--percussion", "shaker",
                "--percussion", "tambourine@1,6",
            ],
        )  # fmt: skip
    assert r.exit_code == 0, r.output
    args, kwargs = p.call_args
    assert args == (str(tmp_path / "take"),)
    assert kwargs["out_dir"] == tmp_path / "out"
    assert (kwargs["name"], kwargs["title"], kwargs["key"]) == ("night", "Night Drive", "Am")
    assert [c.to_label() for c in kwargs["progression"]] == ["Am", "F", "C", "G"]
    assert kwargs["config"].percussion.layers == (
        PercussionLayer("shaker"),
        PercussionLayer("tambourine", (1, 6)),
    )
    assert kwargs["check"] is True
    assert "WAV:" in r.output and "PASS" in r.output and "Salamander" in r.output


def test_productionize_json_output(tmp_path):
    with mock.patch("music_decoder.cli.main.productionize") as p:
        p.return_value = _production(tmp_path)
        r = CliRunner().invoke(
            main,
            ["productionize", "take", "--out", str(tmp_path), "--no-qc", "--format", "json"],
        )
    assert r.exit_code == 0, r.output
    payload = json.loads(r.stdout)
    assert payload["wav_path"].endswith("production.wav")
    assert payload["qc"]["passed"] is True
    assert payload["master"]["iterations"] == 2
    assert p.call_args.kwargs["check"] is False


def test_failed_checks_exit_non_zero_after_printing_the_report(tmp_path):
    with mock.patch("music_decoder.cli.main.productionize") as p:
        p.return_value = _production(tmp_path, passed=False)
        r = CliRunner().invoke(main, ["productionize", "take", "--out", str(tmp_path)])
    assert r.exit_code == 1
    assert "FAIL" in r.output and "1 acceptance check(s) failed: loudness (WAV)" in r.output


def test_hisaab_flag_renders_the_reference_song(tmp_path):
    with mock.patch("music_decoder.cli.main.productionize") as p:
        p.return_value = _production(tmp_path)
        r = CliRunner().invoke(main, ["productionize", "--hisaab", "--out", str(tmp_path)])
    assert r.exit_code == 0, r.output
    (song,) = p.call_args.args
    assert isinstance(song, Song) and song.title == "Hisaab (Instrumental)"
    assert len(song.piano) == 263


def test_a_source_is_required(tmp_path):
    r = CliRunner().invoke(main, ["productionize", "--out", str(tmp_path)])
    assert r.exit_code != 0 and "composition folder" in r.output


def test_unknown_percussion_is_rejected(tmp_path):
    r = CliRunner().invoke(
        main, ["productionize", "take", "--out", str(tmp_path), "--percussion", "cowbell"]
    )
    assert r.exit_code != 0 and "cowbell" in r.output
    r = CliRunner().invoke(
        main, ["productionize", "take", "--out", str(tmp_path), "--percussion", "shaker@a"]
    )
    assert r.exit_code != 0 and "must be numbers" in r.output


def test_errors_are_shown_without_a_traceback(tmp_path):
    with mock.patch("music_decoder.cli.main.productionize") as p:
        p.side_effect = ProductionError("no composer MIDI file at take/composition.mid")
        r = CliRunner().invoke(main, ["productionize", "take", "--out", str(tmp_path)])
    assert r.exit_code == 1 and "no composer MIDI file" in r.output


def test_fetch_samples_list_prints_url_and_path():
    r = CliRunner().invoke(main, ["fetch-samples", "--list"])
    assert r.exit_code == 0
    lines = r.output.strip().splitlines()
    assert len(lines) == 98 + 48  # drums + percussion
    url, path = lines[0].split("\t")
    assert url.startswith("https://raw.githubusercontent.com/sfzinstruments/virtuosity_drums/")
    assert path.startswith("drums/")
    with_piano = CliRunner().invoke(main, ["fetch-samples", "--list", "--piano"])
    assert len(with_piano.output.strip().splitlines()) == 98 + 48 + 390


def test_fetch_samples_downloads_into_the_given_folder(tmp_path):
    with mock.patch("music_decoder.cli.main.SampleStore") as store:
        store.return_value.ensure.return_value = 146
        store.return_value.root = tmp_path
        r = CliRunner().invoke(main, ["fetch-samples", "--samples-dir", str(tmp_path)])
    assert r.exit_code == 0
    store.assert_called_once_with(tmp_path)
    assert "146 samples" in r.output and "146 downloaded" in r.output


def test_verse_style_is_passed_in_the_config(tmp_path):
    with mock.patch("music_decoder.cli.main.productionize") as p:
        p.return_value = _production(tmp_path)
        r = CliRunner().invoke(
            main, ["productionize", "take", "--out", str(tmp_path), "--verse", "build"]
        )
    assert r.exit_code == 0, r.output
    assert p.call_args.kwargs["config"].arrange.verse_style == "build"
    r = CliRunner().invoke(main, ["productionize", "take", "--out", str(tmp_path), "--verse", "x"])
    assert r.exit_code != 0


def test_productionize_style_and_lead_reach_the_config(tmp_path):
    with mock.patch("music_decoder.cli.main.productionize") as p:
        p.return_value = _production(tmp_path)
        r = CliRunner().invoke(
            main,
            [
                "productionize",
                "take",
                "--out",
                str(tmp_path),
                "--style",
                "pop-rap",
                "--lead",
                "synth",
            ],
        )
        assert r.exit_code == 0, r.output
        config = p.call_args.kwargs["config"]
        assert (config.style, config.poprap.lead) == ("pop-rap", "synth")
        r = CliRunner().invoke(main, ["productionize", "take", "--out", str(tmp_path)])
        assert r.exit_code == 0, r.output
        config = p.call_args.kwargs["config"]
        assert (config.style, config.poprap.lead) == ("boom-bap", "guitar")
        base = ["productionize", "take", "--out", str(tmp_path), "--style", "pop-rap"]
        r = CliRunner().invoke(main, [*base, "--lead", "piano", "--samples-dir", str(tmp_path)])
        assert r.exit_code == 0, r.output
        assert p.call_args.kwargs["config"].poprap.lead == "piano"
        assert p.call_args.kwargs["samples_dir"] == tmp_path


def test_poprap_rejects_boom_bap_only_options(tmp_path):
    base = ["productionize", "take", "--out", str(tmp_path), "--style", "pop-rap"]
    with mock.patch("music_decoder.cli.main.productionize") as p:
        p.return_value = _production(tmp_path)
        for extra in (["--percussion", "shaker"], ["--hisaab"], ["--verse", "held"]):
            r = CliRunner().invoke(main, [*base, *extra])
            assert r.exit_code == 2 and "pop-rap" in r.output, (extra, r.output)
        p.assert_not_called()
        assert CliRunner().invoke(main, base).exit_code == 0


def test_poprap_pretty_output_has_no_credit_line_without_credits(tmp_path):
    production = replace(_production(tmp_path), metadata={"style": "pop-rap", "credits": []})
    with mock.patch("music_decoder.cli.main.productionize", return_value=production):
        r = CliRunner().invoke(
            main, ["productionize", "take", "--out", str(tmp_path), "--style", "pop-rap"]
        )
    assert r.exit_code == 0, r.output
    assert "Credit" not in r.output and "WAV:" in r.output


def test_a_missing_source_only_suggests_hisaab_for_boom_bap(tmp_path):
    for style, suggests in (("boom-bap", True), ("pop-rap", False)):
        r = CliRunner().invoke(main, ["productionize", "--out", str(tmp_path), "--style", style])
        assert r.exit_code == 2 and "give a composition folder" in r.output
        assert ("--hisaab" in r.output) is suggests, (style, r.output)


def _invoke(tmp_path, *extra):
    with mock.patch("music_decoder.cli.main.productionize") as p:
        p.return_value = _production(tmp_path)
        r = CliRunner().invoke(main, ["productionize", "take", "--out", str(tmp_path), *extra])
    return r, p


def test_beat_and_tempo_reach_the_api(tmp_path):
    r, p = _invoke(tmp_path, "--style", "pop-rap", "--beat", "boom-bap", "--tempo", "88")
    assert r.exit_code == 0, r.output
    assert p.call_args.kwargs["config"].poprap.beat == "boom-bap"
    assert p.call_args.kwargs["tempo_bpm"] == 88.0


def test_beat_defaults_to_trap(tmp_path):
    r, p = _invoke(tmp_path, "--style", "pop-rap")
    assert r.exit_code == 0, r.output
    assert p.call_args.kwargs["config"].poprap.beat == "trap"
    assert p.call_args.kwargs["tempo_bpm"] is None


def test_tempo_is_refused_with_the_boom_bap_style(tmp_path):
    r, p = _invoke(tmp_path, "--tempo", "88")
    assert r.exit_code == 2
    assert "--tempo is for the pop-rap style, not boom-bap" in r.output
    p.assert_not_called()


def test_beat_is_ignored_by_the_boom_bap_style(tmp_path):
    r, p = _invoke(tmp_path, "--beat", "boom-bap")
    assert r.exit_code == 0, r.output
    assert p.call_args.kwargs["config"].style == "boom-bap"


def test_help_lists_beat_and_tempo():
    r = CliRunner().invoke(main, ["productionize", "--help"])
    assert "--beat [trap|boom-bap]" in r.output and "--tempo" in r.output


def test_a_mistyped_tempo_is_an_error_without_a_traceback(tmp_path):
    with mock.patch("music_decoder.cli.main.productionize") as p:
        p.side_effect = ProductionError("tempo must be between 40 and 240 BPM, got inf")
        r = CliRunner().invoke(
            main, ["productionize", "take", "--out", str(tmp_path), "--style", "pop-rap",
                   "--tempo", "inf"],
        )  # fmt: skip
    assert r.exit_code == 1
    assert "tempo must be between 40 and 240 BPM" in r.output and "Traceback" not in r.output
