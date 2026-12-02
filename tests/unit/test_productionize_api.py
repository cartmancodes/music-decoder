import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from music_decoder.compose.api import arrange
from music_decoder.compose.arrangement import build_midi
from music_decoder.productionize import Production, ProductionError, productionize
from music_decoder.productionize.api import resolve_poprap_song, resolve_song
from music_decoder.productionize.config import PopRapConfig, PopRapFormConfig, ProductionConfig
from music_decoder.productionize.dsp import gain_to_db
from music_decoder.productionize.master import ceiling_gain
from music_decoder.productionize.poprap import PopRapSong
from music_decoder.productionize.poprap_mix import POPRAP_STEMS
from music_decoder.productionize.samples import SampleError
from music_decoder.types import ChordSymbol, Composition, Scale
from tests.productionize_helpers import SR, fake_store, needs_guitar, tiny_song

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
PROGRESSION = [ChordSymbol.parse(c) for c in ("Am", "F", "C", "G")]


@pytest.fixture
def composition_dir(tmp_path):
    folder = tmp_path / "take"
    folder.mkdir()
    arr = arrange(Scale("A", "minor"), PROGRESSION, tempo_bpm=92.0, seed=7)
    build_midi(
        melody=arr.melody,
        voicings=arr.voicings,
        bars_per_chord=1,
        tempo_bpm=92.0,
        style="fingerstyle",
        accompaniment=arr.accompaniment,
        out_path=folder / "composition.mid",
    )
    return folder


def test_resolve_song_accepts_a_folder_a_file_and_a_song(composition_dir):
    from_dir = resolve_song(composition_dir)
    from_file = resolve_song(str(composition_dir / "composition.mid"))
    assert from_dir.piano == from_file.piano
    song = tiny_song()
    assert resolve_song(song) is song


def test_resolve_song_applies_title_key_and_progression(composition_dir):
    song = resolve_song(composition_dir, progression=PROGRESSION, title="Night Drive", key="Am")
    assert (song.title, song.key) == ("Night Drive", "Am")
    assert song.bar_roots == (33, 29, 36, 31)


def test_resolve_song_accepts_a_composition(composition_dir):
    composition = Composition(
        midi_path=composition_dir / "composition.mid",
        wav_path=composition_dir / "composition.wav",
        ascii_tab="",
        melody_notes=(),
        chord_voicings=(),
        metadata={"scale": "A:minor", "progression": ["Am", "F", "C", "G"], "tempo_bpm": 92.0},
    )
    assert resolve_song(composition).key == "Am"


def test_missing_source_is_a_clear_error(tmp_path):
    with pytest.raises(ProductionError, match="no composer MIDI file"):
        resolve_song(tmp_path / "nothing")
    with pytest.raises(ProductionError, match="no composer MIDI file"):
        resolve_song(tmp_path)  # a folder without composition.mid


def test_missing_samples_are_reported_before_anything_is_written(tmp_path):
    from music_decoder.productionize import api

    class Offline(api.SampleStore):
        def __init__(self, root=None):
            super().__init__(tmp_path / "empty", download=False)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(api, "SampleStore", Offline)
        with pytest.raises(SampleError, match="fetch-samples"):
            productionize(tiny_song(), out_dir=tmp_path / "out")
    assert not list((tmp_path / "out").glob("*.wav"))


@needs_ffmpeg
def test_productionize_writes_master_mp3_mix_stems_and_report(tmp_path):
    song = tiny_song()
    samples_dir = tmp_path / "samples"
    fake_store(samples_dir, song)
    stages = []
    result = productionize(
        song,
        out_dir=tmp_path / "out",
        name="tiny",
        samples_dir=samples_dir,
        progress=lambda stage, fraction: stages.append(stage),
    )
    assert isinstance(result, Production)
    assert stages == ["drums", "bass", "piano", "strings", "mix", "master", "export", "checks"]

    master = sf.info(str(result.wav_path))
    assert result.wav_path.name == "tiny.wav"
    assert (master.samplerate, master.subtype, master.channels) == (SR, "PCM_24", 2)
    assert master.duration == pytest.approx(song.body_s + 7.0 + 0.12, abs=1e-3)
    assert sf.info(str(result.mp3_path)).format == "MP3"
    assert sf.info(str(result.raw_mix_path)).subtype == "FLOAT"
    assert result.raw_mix_path.name == "tiny_raw.wav"
    assert set(result.stem_paths) == {
        "drums", "bass", "piano", "strings", "kick", "snare", "hats", "crash"
    }  # fmt: skip
    for path in result.stem_paths.values():
        info = sf.info(str(path))
        assert info.subtype == "FLOAT" and info.frames == sf.info(str(result.raw_mix_path)).frames

    assert result.master.integrated_lufs == pytest.approx(-10.5, abs=0.3)
    assert result.master.true_peak_dbtp <= -1.92
    assert result.qc is not None
    by_name = {c.name: c for c in result.qc.checks}
    for name in ("format", "loudness (WAV)", "true peak (WAV)", "samples at full scale (MP3)",
                 "DC offset", "drum grid", "first sound above -60 dBFS"):  # fmt: skip
        assert by_name[name].passed, by_name[name]
    assert by_name["section RMS (dBFS)"].passed is None  # no reference master for this song

    report = json.loads((tmp_path / "out" / "tiny.json").read_text())
    assert report["metadata"]["title"] == "Tiny"
    assert report["metadata"]["credits"] == [
        "Piano: Salamander Grand Piano V3 by Alexander Holm (CC BY 3.0)"
    ]
    assert report["qc"]["checks"] and report["master"]["iterations"] >= 1


@needs_ffmpeg
def test_checks_can_be_skipped(tmp_path):
    song = tiny_song()
    fake_store(tmp_path / "samples", song)
    result = productionize(
        song, out_dir=tmp_path / "out", samples_dir=tmp_path / "samples", check=False
    )
    assert result.qc is None and result.wav_path.name == "production.wav"


def _audio(result):
    paths = {"raw": result.raw_mix_path, **result.stem_paths}
    return {k: sf.read(str(path), dtype="float32")[0] for k, path in paths.items()}


@needs_ffmpeg
def test_two_productions_share_a_folder(tmp_path):
    out, samples_dir = tmp_path / "out", tmp_path / "samples"
    song_a = tiny_song()
    song_b = replace(song_a, bar_roots=(38, 38))
    fake_store(samples_dir, song_a)

    def render(song, name):
        return productionize(song, out_dir=out, name=name, samples_dir=samples_dir, check=False)

    a = render(song_a, "a")
    before = _audio(a)
    b = render(song_b, "b")
    after, other = _audio(a), _audio(b)
    assert all(np.array_equal(after[k], before[k]) for k in before)
    assert not np.array_equal(other["bass"], before["bass"])
    assert not np.array_equal(other["raw"], before["raw"])
    for name, result in (("a", a), ("b", b)):
        assert result.raw_mix_path == out / f"{name}_raw.wav"
        for stem, path in result.stem_paths.items():
            assert path == out / f"{name}_stem_{stem}.wav"
    written = sorted(p.name for p in out.iterdir())
    assert all(f.startswith(("a", "b")) for f in written)

    again = render(song_b, "a")  # the same name replaces that name's files in place
    assert sorted(p.name for p in out.iterdir()) == written
    assert np.array_equal(_audio(again)["bass"], other["bass"])


@pytest.mark.parametrize(
    "name", ["x_raw", "x_stem_drums", "x_stem_808", "X_RAW", "x_Stem_bass", "sub/x_raw"]
)
@pytest.mark.parametrize("style", ["boom-bap", "pop-rap"])
def test_names_that_would_collide_are_refused(composition_dir, tmp_path, monkeypatch, name, style):
    """``x`` writes x_raw.wav and x_stem_drums.wav; no other run may be named so."""
    from music_decoder.productionize import api
    from music_decoder.productionize.samples import SampleStore

    # Offline, and no render: a name let through must not download or play anything.
    monkeypatch.setattr(api, "SampleStore", lambda root=None: SampleStore(root, download=False))
    monkeypatch.setattr(api, "render_poprap_mix", lambda *a, **kw: pytest.fail("rendered"))
    out = tmp_path / "out"
    config = ProductionConfig(style=style)
    with pytest.raises(ProductionError, match=name):
        productionize(
            composition_dir, out_dir=out, name=name, config=config, samples_dir=tmp_path / "none"
        )
    assert not out.exists()


@pytest.mark.parametrize("name", ["production", "raw", "my_raw_take", "a_stem", "stem_drums"])
def test_ordinary_names_are_allowed(name):
    from music_decoder.productionize import api

    api._check_name(name)


SHORT_FORM = replace(PopRapFormConfig(), intro_bars=2, section_target_bars=8, outro_bars=1)
POPRAP = ProductionConfig(
    style="pop-rap", poprap=replace(PopRapConfig(lead="synth"), form=SHORT_FORM)
)


def _composition(folder):
    return Composition(
        midi_path=folder / "composition.mid",
        wav_path=folder / "composition.wav",
        ascii_tab="",
        melody_notes=(),
        chord_voicings=(),
        metadata={"scale": "A:minor", "progression": ["Am", "F", "C", "G"], "tempo_bpm": 92.0},
    )


def test_resolve_poprap_song_accepts_a_folder_a_file_and_a_composition(composition_dir):
    cfg = PopRapConfig()
    from_dir = resolve_poprap_song(composition_dir, cfg=cfg)
    from_file = resolve_poprap_song(str(composition_dir / "composition.mid"), cfg=cfg)
    assert isinstance(from_dir, PopRapSong) and from_dir.parts == from_file.parts
    from_composition = resolve_poprap_song(_composition(composition_dir), cfg=cfg)
    assert from_composition.key == "Am" and from_composition.grid.tempo_bpm == pytest.approx(92.0)


def test_resolve_poprap_song_applies_title_key_and_progression(composition_dir):
    song = resolve_poprap_song(
        composition_dir, cfg=PopRapConfig(), progression=PROGRESSION, title="Night Drive", key="Em"
    )
    assert (song.title, song.key) == ("Night Drive", "Em")
    assert song.parts.bar_roots == (33, 29, 36, 31)


def test_resolve_poprap_song_missing_source_is_a_clear_error(tmp_path):
    with pytest.raises(ProductionError, match="no composer MIDI file"):
        resolve_poprap_song(tmp_path, cfg=PopRapConfig())


def test_poprap_rejects_a_ready_song(tmp_path):
    with pytest.raises(ProductionError, match="pop-rap needs a composer file or composition"):
        productionize(tiny_song(), out_dir=tmp_path / "out", config=POPRAP)
    assert not (tmp_path / "out").exists()


def test_poprap_progression_must_divide_the_bars(composition_dir, tmp_path):
    three = PROGRESSION[:3]
    with pytest.raises(ProductionError):
        productionize(composition_dir, out_dir=tmp_path / "out", config=POPRAP, progression=three)


def test_poprap_needs_fluidsynth_and_a_soundfont_before_it_writes_anything(
    composition_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    out = tmp_path / "out"
    with pytest.raises(ProductionError, match="fluidsynth"):
        productionize(composition_dir, out_dir=out, config=POPRAP, progression=PROGRESSION)
    assert not out.exists()
    monkeypatch.undo()
    monkeypatch.setattr("music_decoder.synth._resolve_soundfont_path", lambda: None)
    with pytest.raises(ProductionError, match="soundfont"):
        productionize(composition_dir, out_dir=out, config=POPRAP, progression=PROGRESSION)
    assert not out.exists()


@needs_ffmpeg
@needs_guitar
def test_poprap_production_writes_master_mp3_stems_and_report(composition_dir, tmp_path):
    stages = []
    result = productionize(
        composition_dir,
        out_dir=tmp_path / "out",
        name="rap",
        config=POPRAP,
        progression=PROGRESSION,
        progress=lambda stage, fraction: stages.append(stage),
    )
    assert result.wav_path.is_file() and result.mp3_path.is_file()
    assert set(result.stem_paths) == set(POPRAP_STEMS)
    assert result.stem_paths["808"].name == "rap_stem_808.wav"
    assert stages[-3:] == ["master", "export", "checks"]
    assert result.metadata["style"] == "pop-rap" and result.metadata["lead"] == "synth"
    assert result.metadata["verse_style"] is None
    assert result.metadata["percussion"] == [] and result.metadata["credits"] == []
    expected = result.metadata["duration_s"]
    assert sf.info(str(result.wav_path)).duration == pytest.approx(expected, abs=1e-3)
    assert result.qc is not None
    assert {c.name: c for c in result.qc.checks}["drum grid"].passed
    report = json.loads((tmp_path / "out" / "rap.json").read_text())
    assert report["metadata"]["style"] == "pop-rap"


@needs_ffmpeg
def test_boom_bap_metadata_has_style_and_no_lead(tmp_path):
    song = tiny_song()
    fake_store(tmp_path / "samples", song)
    result = productionize(
        song, out_dir=tmp_path / "out", samples_dir=tmp_path / "samples", check=False
    )
    assert result.metadata["style"] == "boom-bap" and result.metadata["lead"] is None
    assert list(result.metadata)[:9] == [
        "title", "verse_style", "key", "tempo_bpm", "duration_s",
        "sections", "notes", "percussion", "credits",
    ]  # fmt: skip
    report = json.loads((tmp_path / "out" / "production.json").read_text())
    assert report["metadata"]["lead"] is None


def _spy_master(monkeypatch):
    from music_decoder.productionize import api

    ceilings = []
    real = api.master

    def spy(mix, cfg, sr):
        ceilings.append(cfg.ceiling_dbtp)
        return real(mix, cfg, sr)

    monkeypatch.setattr(api, "master", spy)
    return api, ceilings


@needs_ffmpeg
@needs_guitar
def test_poprap_mp3_guard_remasters_with_a_lower_ceiling(composition_dir, tmp_path, monkeypatch):
    api, ceilings = _spy_master(monkeypatch)
    measured = iter([-0.5, -1.4])  # hot, then passing
    monkeypatch.setattr(api, "mp3_true_peak_dbtp", lambda mp3, cfg: next(measured))
    result = productionize(
        composition_dir, out_dir=tmp_path / "out", config=POPRAP, progression=PROGRESSION
    )
    margin = POPRAP.poprap.mp3_guard_margin_db
    threshold = POPRAP.qc.mp3_true_peak_max_dbtp - margin
    excess = -0.5 - threshold
    assert len(ceilings) == 2
    assert ceilings[0] == POPRAP.master.ceiling_dbtp
    assert ceilings[1] == pytest.approx(ceilings[0] - (excess + margin), abs=1e-12)
    assert result.metadata["mp3_guard_passes"] == 1
    final = replace(POPRAP.master, ceiling_dbtp=ceilings[1])
    assert result.master.true_peak_dbtp == pytest.approx(
        gain_to_db(ceiling_gain(final)), abs=0.01
    )  # the report is the second master's
    report = json.loads((tmp_path / "out" / "production.json").read_text())
    assert report["metadata"]["mp3_guard_passes"] == 1
    assert report["master"]["true_peak_dbtp"] == pytest.approx(result.master.true_peak_dbtp)


@needs_ffmpeg
@needs_guitar
def test_poprap_mp3_guard_stops_after_its_attempts(composition_dir, tmp_path, monkeypatch):
    api, ceilings = _spy_master(monkeypatch)
    monkeypatch.setattr(api, "mp3_true_peak_dbtp", lambda mp3, cfg: -0.5)
    result = productionize(
        composition_dir,
        out_dir=tmp_path / "out",
        config=POPRAP,
        progression=PROGRESSION,
        check=False,
    )
    assert len(ceilings) == 1 + POPRAP.poprap.mp3_guard_attempts
    assert result.metadata["mp3_guard_passes"] == POPRAP.poprap.mp3_guard_attempts


@needs_ffmpeg
def test_boom_bap_never_measures_or_remasters_the_mp3(tmp_path, monkeypatch):
    api, ceilings = _spy_master(monkeypatch)

    def fail(mp3, cfg):
        raise AssertionError("boom-bap must not run the MP3 guard")

    monkeypatch.setattr(api, "mp3_true_peak_dbtp", fail)
    song = tiny_song()
    fake_store(tmp_path / "samples", song)
    result = productionize(
        song, out_dir=tmp_path / "out", samples_dir=tmp_path / "samples", check=False
    )
    assert len(ceilings) == 1
    assert "mp3_guard_passes" not in result.metadata


# ---- take manifest ----------------------------------------------------------


@pytest.fixture
def take(tmp_path):
    """A real take: C major, Dm G C Am, 96 bpm, written by compose()."""
    from unittest import mock

    from music_decoder.compose.api import compose

    with mock.patch("music_decoder.compose.api.render_wav") as render:
        render.side_effect = lambda midi_path, out_path: out_path.write_bytes(b"RIFFWAV")
        return compose(
            Scale("C", "major"),
            [ChordSymbol.parse(c) for c in ("Dm", "G", "C", "Am")],
            tempo_bpm=96.0,
            seed=7,
            out_dir=tmp_path / "takes",
        )


@pytest.mark.parametrize("style", ["boom-bap", "pop-rap"])
def test_take_folder_matches_its_composition(take, style):
    folder = take.midi_path.parent
    if style == "boom-bap":
        expected = resolve_song(take)
        assert resolve_song(folder) == expected
        assert resolve_song(take.midi_path) == expected
        return
    cfg = PopRapConfig()
    expected = resolve_poprap_song(take, cfg=cfg)
    assert resolve_poprap_song(folder, cfg=cfg) == expected
    assert resolve_poprap_song(take.midi_path, cfg=cfg) == expected
    assert expected.parts.home.root == 0


def test_explicit_key_and_progression_beat_the_manifest(take):
    folder = take.midi_path.parent
    song = resolve_song(folder, key="Am")
    assert song.key == "Am"
    poprap = resolve_poprap_song(folder, cfg=PopRapConfig(), key="Am")
    assert poprap.key == "Am" and poprap.parts.home.root == 9
    other = [ChordSymbol.parse(c) for c in ("Am", "F", "C", "G")]
    assert resolve_song(folder, progression=other).bar_roots == (33, 29, 36, 31)


def _home_root_and_title(folder, style, **kw):
    """The home chord's root pitch class and the song's title for a take."""
    if style == "boom-bap":
        song = resolve_song(folder, **kw)
        tail = [n.pitch for n in song.piano if n.start_s >= song.tail_start_s - 1e-9]
        return min(tail) % 12, song.title
    song = resolve_poprap_song(folder, cfg=PopRapConfig(), **kw)
    return song.parts.home.root, song.title


@pytest.mark.parametrize("style", ["boom-bap", "pop-rap"])
@pytest.mark.parametrize("key", ["C major", "Cmaj", "C"])
def test_a_key_that_names_the_same_home_chord_or_none_keeps_the_manifest_scale(take, style, key):
    root, title = _home_root_and_title(take.midi_path.parent, style, key=key)
    assert root == 0
    assert title == "Composition in C major"


@pytest.mark.parametrize("style", ["boom-bap", "pop-rap"])
def test_a_parseable_key_replaces_the_manifest_scale_and_title(take, style):
    folder = take.midi_path.parent
    assert _home_root_and_title(folder, style, key="Am") == (9, "Composition in A minor")
    assert _home_root_and_title(folder, style, key="Am", title="X") == (9, "X")


def test_bare_midi_without_a_manifest_is_unchanged(take):
    from music_decoder.productionize.song import song_from_midi

    folder = take.midi_path.parent
    (folder / "composition.json").unlink()
    assert resolve_song(folder) == song_from_midi(take.midi_path)


@pytest.mark.parametrize(
    ("text", "match"), [("{", "composition.json"), ('{"manifest_version": 2}', "version")]
)
def test_bad_manifest_is_a_clear_error(take, tmp_path, text, match):
    folder = take.midi_path.parent
    (folder / "composition.json").write_text(text)
    out = tmp_path / "out"
    with pytest.raises(ProductionError, match=match):
        productionize(folder, out_dir=out)
    assert not out.exists()


def test_manifest_progression_that_does_not_divide_the_bars_is_an_error(take, tmp_path):
    folder = take.midi_path.parent
    path = folder / "composition.json"
    data = json.loads(path.read_text())
    data["progression"] = ["Dm", "G", "C"]
    path.write_text(json.dumps(data))
    out = tmp_path / "out"
    with pytest.raises(ProductionError):
        productionize(folder, out_dir=out)
    assert not out.exists()


# ---- The pop-rap piano lead ----------------------------------------------------

POPRAP_PIANO = replace(POPRAP, poprap=replace(POPRAP.poprap, lead="piano"))


@needs_ffmpeg
@needs_guitar
def test_poprap_piano_metadata_credits_the_piano(composition_dir, tmp_path):
    from music_decoder.productionize.samples import PIANO_CREDIT
    from tests.productionize_helpers import fake_lead_store

    song = resolve_poprap_song(composition_dir, cfg=POPRAP_PIANO.poprap, progression=PROGRESSION)
    fake_lead_store(tmp_path / "samples", song)
    result = productionize(
        composition_dir,
        out_dir=tmp_path / "out",
        config=POPRAP_PIANO,
        progression=PROGRESSION,
        samples_dir=tmp_path / "samples",
        check=False,
    )
    assert result.metadata["lead"] == "piano"
    assert result.metadata["credits"] == [PIANO_CREDIT]


def test_poprap_piano_missing_samples_fail_before_writing(composition_dir, tmp_path, monkeypatch):
    from music_decoder.productionize import api
    from music_decoder.productionize.samples import SampleStore

    monkeypatch.setattr(api, "SampleStore", lambda root=None: SampleStore(root, download=False))
    out = tmp_path / "out"
    with pytest.raises(SampleError, match="missing"):
        productionize(
            composition_dir,
            out_dir=out,
            config=POPRAP_PIANO,
            progression=PROGRESSION,
            samples_dir=tmp_path / "empty",
        )
    assert not out.exists()


@needs_ffmpeg
def test_poprap_piano_needs_no_guitar(composition_dir, tmp_path, monkeypatch):
    """Piano only, no guitar double, so no FluidSynth or soundfont check."""
    from music_decoder.productionize.instruments import synths
    from tests.productionize_helpers import fake_lead_store

    def missing(cfg):
        raise ProductionError("fluidsynth is not installed")

    monkeypatch.setattr(synths, "require_guitar", missing)
    song = resolve_poprap_song(composition_dir, cfg=POPRAP_PIANO.poprap, progression=PROGRESSION)
    fake_lead_store(tmp_path / "samples", song)
    result = productionize(
        composition_dir,
        out_dir=tmp_path / "out",
        config=POPRAP_PIANO,
        progression=PROGRESSION,
        samples_dir=tmp_path / "samples",
        check=False,
    )
    assert result.wav_path.is_file()


POPRAP_BOOMBAP = replace(POPRAP_PIANO, poprap=replace(POPRAP_PIANO.poprap, beat="boom-bap"))


def _spy_master_and_qc(monkeypatch):
    from music_decoder.productionize import api

    seen: dict[str, list] = {"target_lufs": [], "joins": [], "qc_target": []}
    real_master, real_qc = api.master, api.run_qc

    def master_spy(mix, cfg, sr):
        seen["target_lufs"].append(cfg.target_lufs)
        return real_master(mix, cfg, sr)

    def qc_spy(*args, **kwargs):
        seen["joins"].append(kwargs.get("section_joins", "bar"))
        seen["qc_target"].append(args[5].target_lufs)
        return real_qc(*args, **kwargs)

    monkeypatch.setattr(api, "master", master_spy)
    monkeypatch.setattr(api, "run_qc", qc_spy)
    return seen


def _render_piano(composition_dir, tmp_path, config, **kw):
    from tests.productionize_helpers import fake_lead_store

    song = resolve_poprap_song(
        composition_dir, cfg=config.poprap, progression=PROGRESSION, tempo_bpm=kw.get("tempo_bpm")
    )
    fake_lead_store(tmp_path / "samples", song)
    return productionize(
        composition_dir,
        out_dir=tmp_path / "out",
        config=config,
        progression=PROGRESSION,
        samples_dir=tmp_path / "samples",
        **kw,
    )


@needs_ffmpeg
def test_api_boombap_beat_masters_at_minus_12_and_uses_first_beat_joins(
    composition_dir, tmp_path, monkeypatch
):
    seen = _spy_master_and_qc(monkeypatch)
    result = _render_piano(composition_dir, tmp_path, POPRAP_BOOMBAP, tempo_bpm=88.0)
    assert set(seen["target_lufs"]) == {-12.0}
    assert seen["joins"] == ["first_beat"]
    assert seen["qc_target"] == [-12.0]
    assert result.metadata["beat"] == "boom-bap"
    assert result.metadata["tempo_bpm"] == pytest.approx(88.0)
    assert result.metadata["sections"][0] == "Intro"
    assert result.qc is not None
    row = {c.name: c for c in result.qc.checks}["last beat of a section vs its last bar"]
    assert row.passed is None


@needs_ffmpeg
def test_api_trap_keeps_master_and_joins(composition_dir, tmp_path, monkeypatch):
    seen = _spy_master_and_qc(monkeypatch)
    result = _render_piano(composition_dir, tmp_path, POPRAP_PIANO)
    assert set(seen["target_lufs"]) == {-10.5}
    assert seen["joins"] == ["bar"]
    assert result.metadata["beat"] == "trap"
    assert result.metadata["tempo_bpm"] == pytest.approx(92.0, abs=0.01)  # the file stores 92.0001


METADATA_KEYS = [
    "title", "verse_style", "key", "tempo_bpm", "duration_s", "sections",
    "notes", "percussion", "credits", "style", "lead", "beat",
]  # fmt: skip


@needs_ffmpeg
def test_report_metadata_keys_of_each_style(composition_dir, tmp_path):
    song = tiny_song()
    fake_store(tmp_path / "boombap_samples", song)
    productionize(
        song, out_dir=tmp_path / "boombap", samples_dir=tmp_path / "boombap_samples", check=False
    )
    report = json.loads((tmp_path / "boombap" / "production.json").read_text())
    assert list(report) == ["metadata", "master", "qc"]
    assert list(report["metadata"]) == METADATA_KEYS
    _render_piano(composition_dir, tmp_path, POPRAP_PIANO)
    report = json.loads((tmp_path / "out" / "production.json").read_text())
    assert list(report) == ["metadata", "master", "qc"]
    assert list(report["metadata"]) == [*METADATA_KEYS, "mp3_guard_passes"]


def test_api_tempo_with_boombap_style_raises(tmp_path):
    with pytest.raises(ProductionError, match="tempo_bpm is for the pop-rap style"):
        productionize(tiny_song(), out_dir=tmp_path / "out", tempo_bpm=88.0)
    assert not (tmp_path / "out").exists()


@needs_ffmpeg
def test_api_boom_bap_style_metadata_has_no_beat(tmp_path):
    song = tiny_song()
    fake_store(tmp_path / "samples", song)
    result = productionize(
        song, out_dir=tmp_path / "out", samples_dir=tmp_path / "samples", check=False
    )
    assert result.metadata["beat"] is None


def test_resolve_poprap_song_retimes(composition_dir):
    song = resolve_poprap_song(
        composition_dir, cfg=PopRapConfig(), progression=PROGRESSION, tempo_bpm=88.0
    )
    assert song.grid.tempo_bpm == pytest.approx(88.0)


# ---- One override rule for every composer input --------------------------------

STYLES = ["boom-bap", "trap", "boom-bap-beat"]
D_MINOR = [ChordSymbol.parse(c) for c in ("Dm", "Bb", "F", "C")]


@pytest.fixture(scope="module")
def am_take(tmp_path_factory):
    """A real take: A minor, Am F C G, 92 bpm, written by compose()."""
    from unittest import mock

    from music_decoder.compose.api import compose

    with mock.patch("music_decoder.compose.api.render_wav") as render:
        render.side_effect = lambda midi_path, out_path: out_path.write_bytes(b"RIFFWAV")
        return compose(
            Scale("A", "minor"),
            PROGRESSION,
            tempo_bpm=92.0,
            seed=7,
            out_dir=tmp_path_factory.mktemp("am_takes"),
        )


def _resolve(source, style, **kw):
    if style == "boom-bap":
        return resolve_song(source, **kw)
    beat = "boom-bap" if style == "boom-bap-beat" else "trap"
    return resolve_poprap_song(source, cfg=PopRapConfig(beat=beat), **kw)


def _home_and_roots(song, style):
    """(home chord's root, each bar's bass root), as pitch classes."""
    if style == "boom-bap":
        tail = [n.pitch for n in song.piano if n.start_s >= song.tail_start_s - 1e-9]
        return min(tail) % 12, tuple(r % 12 for r in song.bar_roots)
    return song.parts.home.root, tuple(r % 12 for r in song.parts.bar_roots)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"key": "Dm", "progression": D_MINOR},
        {"key": "Dm"},
        {"progression": D_MINOR},
        {"key": "C major"},
        {"key": "Bb"},
        {"key": "Dm", "title": "X"},
    ],
    ids=["none", "key+chords", "key", "chords", "tag", "flat", "key+title"],
)
def test_every_input_kind_obeys_the_same_overrides(am_take, style, overrides):
    from_take = _resolve(am_take, style, **overrides)
    assert _resolve(am_take.midi_path.parent, style, **overrides) == from_take
    assert _resolve(am_take.midi_path, style, **overrides) == from_take
    assert _resolve(str(am_take.midi_path), style, **overrides) == from_take


AM_ROOTS, DM_ROOTS = (9, 5, 0, 7), (2, 10, 5, 0)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize(
    ("overrides", "key", "title", "home", "roots"),
    [
        ({}, "Am", "Composition in A minor", 9, AM_ROOTS),
        ({"key": "Dm", "progression": D_MINOR}, "Dm", "Composition in D minor", 2, DM_ROOTS),
        ({"key": "Dm"}, "Dm", "Composition in D minor", 2, AM_ROOTS),
        ({"progression": D_MINOR}, "Am", "Composition in A minor", 9, DM_ROOTS),
        ({"key": "C major"}, "C major", "Composition in A minor", 9, AM_ROOTS),
        ({"key": "Dm", "title": "X"}, "Dm", "X", 2, AM_ROOTS),
    ],
    ids=["none", "key+chords", "key", "chords", "tag", "key+title"],
)
def test_overrides_reharmonize_a_composition(am_take, style, overrides, key, title, home, roots):
    song = _resolve(am_take, style, **overrides)
    assert (song.key, song.title) == (key, title)
    assert _home_and_roots(song, style) == (home, roots)


A_MIN, D_MIN = {9, 11, 0, 2, 4, 5, 7}, {2, 4, 5, 7, 9, 10, 0}


@pytest.mark.parametrize("style", STYLES[1:])  # a boom-bap Song does not keep its pools
@pytest.mark.parametrize(
    ("overrides", "pools"),
    [
        # G major in D minor swaps B flat for its own B.
        ({"key": "Dm"}, [D_MIN, D_MIN, D_MIN, (D_MIN - {10}) | {11}]),
        # B flat major in A minor swaps B for its own root.
        ({"progression": D_MINOR}, [A_MIN, (A_MIN - {11}) | {10}, A_MIN, A_MIN]),
        ({"key": "C major"}, [A_MIN] * 4),
        ({"key": "Dm", "progression": D_MINOR}, [D_MIN] * 4),
    ],
    ids=["key", "chords", "tag", "key+chords"],
)
def test_what_is_not_overridden_still_comes_from_the_take(am_take, style, overrides, pools):
    """Each bar's pool needs both the scale and the chord, so it shows either one lost."""
    song = _resolve(am_take, style, **overrides)
    assert [h.scale for h in song.parts.harmonies] == pools
