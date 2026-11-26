"""The pop-rap mix with the boom-bap beat (piano lead: no guitar needed)."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from music_decoder.compose.api import arrange
from music_decoder.compose.arrangement import build_midi
from music_decoder.productionize.boombap_beat import bass_notes, boombap_hits
from music_decoder.productionize.config import PopRapConfig, PopRapFormConfig, beat_config
from music_decoder.productionize.poprap import poprap_song
from music_decoder.productionize.poprap_mix import render_poprap_mix
from music_decoder.types import ChordSymbol, Scale
from tests.productionize_helpers import fake_lead_store

PROGRESSION = [ChordSymbol.parse(c) for c in ("Am", "F", "C", "G")]
SHORT_FORM = replace(PopRapFormConfig(), section_target_bars=8, outro_bars=1)
CFG = replace(PopRapConfig(lead="piano", beat="boom-bap"), form=SHORT_FORM)
REPO = Path(__file__).resolve().parents[2]


def _song(tmp_path, cfg=CFG, tempo_bpm=88.0):
    midi = tmp_path / "composition.mid"
    arr = arrange(Scale("A", "minor"), PROGRESSION, bars_per_chord=2, tempo_bpm=tempo_bpm, seed=7)
    build_midi(
        melody=arr.melody,
        voicings=arr.voicings,
        bars_per_chord=2,
        tempo_bpm=tempo_bpm,
        style="fingerstyle",
        accompaniment=arr.accompaniment,
        out_path=midi,
    )
    return poprap_song(midi, cfg=cfg, progression=PROGRESSION, scale=Scale("A", "minor"), key="Am")


@pytest.fixture(scope="module")
def rendered_boombap(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("boombap_mix")
    song = _song(tmp)
    store = fake_lead_store(tmp / "samples", song)
    return song, store, render_poprap_mix(song, CFG, tmp, store=store)


def _audible_db(x, silence):
    audible = x[np.abs(x).sum(axis=1) > silence]
    return 20 * np.log10(np.sqrt(np.mean(audible**2)))


def test_boombap_song_has_a_4_bar_intro(rendered_boombap):
    song, _, _ = rendered_boombap
    assert song.sections[0].bars == 4
    assert song.sections[0].hats_from_bar == 2
    assert song.sections[1].bars == 8


def test_boombap_stems_level_at_the_beat_targets(rendered_boombap):
    _, _, result = rendered_boombap
    m = CFG.boombap.mix
    targets = {
        "drums": m.drums_dbfs,
        "808": m.sub_dbfs,
        "pad": m.pad_dbfs,
        "pluck": m.pluck_dbfs,
        "fx": m.fx_dbfs,
        "lead": m.lead_piano_dbfs,
    }
    assert targets == {
        "drums": -14.0, "808": -15.0, "pad": -26.0, "pluck": -27.0, "fx": -31.0, "lead": -17.5
    }  # fmt: skip
    for name, target in targets.items():
        level = _audible_db(result.stems[name], m.silence)
        if name in ("drums", "808", "lead"):
            # Set to the target, then soft-limited (its knee takes up to ~1 dB of RMS,
            # as in the spike's renders, which these stems match).
            assert target - 1.5 <= level <= target + 0.1, name
        else:
            assert level == pytest.approx(target, abs=0.3), name


def test_boombap_drum_onsets_are_kicks_and_snares(rendered_boombap):
    song, _, result = rendered_boombap
    eff = beat_config(CFG)
    hits = boombap_hits(song, eff.boombap, eff.drums, riser_bars=eff.form.riser_bars)
    expected = sorted(h.time_s for h in hits if h.kind in ("kick", "clap"))
    assert list(result.drum_onsets_s) == pytest.approx(expected)


def test_boombap_808_bus_is_bass_only(rendered_boombap):
    song, _, result = rendered_boombap
    verse = next(i for i, s in enumerate(song.sections) if s.role == "verse")
    _, end = song.section_span(verse)
    break_bar = result.stems["808"][end - song.grid.samples(song.grid.bar_s) + 2000 : end]
    assert np.abs(break_bar).max() < 1e-6
    assert len(bass_notes(song, CFG.boombap)) > 0


def test_boombap_render_is_deterministic(rendered_boombap, tmp_path):
    song, store, result = rendered_boombap
    again = render_poprap_mix(song, CFG, tmp_path, store=store)
    assert np.array_equal(again.mix, result.mix)


def test_render_applies_the_beat_config_itself(rendered_boombap, tmp_path):
    """A direct caller with the plain boom-bap config gets the same render."""
    song, store, result = rendered_boombap
    again = render_poprap_mix(song, beat_config(CFG), tmp_path, store=store)
    assert np.array_equal(again.mix, result.mix)


TAKE = REPO / "compose-samples/2026-11-23-theory-melody-spike/takes/13030"
SPIKE_RENDER = REPO / "compose-samples/2026-11-26-top-melody-poprap-piano/boombap-clip04-88bpm"


def _spike_retimed(take: Path, tempo: float, out: Path) -> Path:
    """The spike's own re-timing: a scaled copy of the MIDI file."""
    meta = json.loads((take / "composition.json").read_text())
    k = float(meta["tempo_bpm"]) / tempo
    src = pretty_midi.PrettyMIDI(str(take / "composition.mid"))
    dst = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    for inst in src.instruments:
        new = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum, name=inst.name)
        new.notes = [
            pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start * k, end=n.end * k)
            for n in inst.notes
        ]
        dst.instruments.append(new)
    dst.write(str(out / "composition.mid"))
    return out / "composition.mid"


def _main_checkout(path: Path) -> Path:
    """``path`` here, else in the main checkout (a worktree has no compose-samples)."""
    if path.exists():
        return path
    rel = path.relative_to(REPO)
    for parent in REPO.parents:
        if (parent / rel).exists():
            return parent / rel
    return path


@pytest.mark.skipif(
    not (_main_checkout(TAKE).is_dir() and _main_checkout(SPIKE_RENDER).is_dir()),
    reason="the spike's take and render are not here",
)
def test_boombap_mix_matches_the_spike_drums(tmp_path):
    take, spike = _main_checkout(TAKE), _main_checkout(SPIKE_RENDER)
    midi = _spike_retimed(take, 88.0, tmp_path)
    cfg = PopRapConfig(lead="piano", beat="boom-bap")
    song = poprap_song(
        midi,
        cfg=cfg,
        tempo_bpm=88.0,
        progression=[ChordSymbol.parse(c) for c in "D#m B F# C#".split()],
        scale=Scale("D#", "minor"),
        key="D#m",
    )
    store = fake_lead_store(tmp_path / "samples", song)
    result = render_poprap_mix(song, cfg, tmp_path, store=store)
    for name in ("drums", "808"):
        theirs, _ = sf.read(str(spike / f"stem_{name}.wav"), dtype="float64", always_2d=True)
        assert theirs.shape == result.stems[name].shape, name
        assert np.abs(theirs - result.stems[name]).max() < 1e-6, name
