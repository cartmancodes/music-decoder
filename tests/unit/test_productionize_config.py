import dataclasses

import pytest

from music_decoder.productionize.config import (
    COMPOSER_SECTIONS,
    CONGAS,
    HISAAB_BAR_ROOTS,
    HISAAB_GRID,
    HISAAB_SECTIONS,
    HISAAB_V3_REFERENCE,
    PERCUSSION_OPTIONS,
    SHAKER,
    TAMBOURINE,
    Grid,
    PercussionLayer,
    ProductionConfig,
    with_percussion,
)


def test_hisaab_grid_matches_the_build_spec():
    g = HISAAB_GRID
    assert g.bar_s == pytest.approx(2.995, abs=1e-3)
    assert g.section_s == pytest.approx(11.980, abs=1e-3)
    assert g.step_s == pytest.approx(0.1872, abs=1e-4)
    assert g.tempo_bpm == pytest.approx(80.135, abs=1e-3)


def test_time_of_a_hit_is_section_plus_bar_plus_step():
    g = HISAAB_GRID
    assert g.time(2, 3, 10) == pytest.approx(2 * g.section_s + 3 * g.bar_s + 10 * g.step_s)
    assert [round(g.time(i), 2) for i in (1, 2, 6, 7, 8)] == [11.98, 23.96, 71.88, 83.86, 95.84]


def test_final_length_is_sections_plus_tail_plus_lead_in():
    cfg = ProductionConfig()
    length = HISAAB_GRID.time(len(HISAAB_SECTIONS)) + cfg.mix.tail_s + cfg.master.lead_in_s
    assert length == pytest.approx(102.96, abs=0.005)


def test_hisaab_form():
    assert [s.name for s in HISAAB_SECTIONS] == [
        "Intro", "Hook 1", "Verse 1", "Verse 2", "Verse 3", "Verse 4", "Hook 2", "Outro"
    ]  # fmt: skip
    assert [s.drums for s in HISAAB_SECTIONS] == [
        "none", "light", "full", "full", "full", "full", "full", "outro"
    ]  # fmt: skip
    assert [s.bass for s in HISAAB_SECTIONS] == [False, True, True, True, True, True, True, False]
    assert [s.strings for s in HISAAB_SECTIONS] == [False] * 6 + [True, True]
    assert [s.reverb_boost for s in HISAAB_SECTIONS] == [True] + [False] * 6 + [True]
    assert HISAAB_BAR_ROOTS == (30, 35, 37, 30)  # F#1 B1 C#2 F#1


def test_composer_form_keeps_verses_as_held_chords():
    verses = [s for s in COMPOSER_SECTIONS if s.role == "verse"]
    assert len(verses) == 4
    assert all(s.piano_texture == "held_chords" for s in verses)
    assert [s.drums for s in COMPOSER_SECTIONS] == [s.drums for s in HISAAB_SECTIONS]


def test_v3_levels_and_master_targets():
    cfg = ProductionConfig()
    assert (cfg.mix.drums_dbfs, cfg.mix.bass_dbfs, cfg.mix.piano_dbfs) == (-28.4, -15.0, -22.8)
    assert cfg.mix.strings_dbfs == -31.0
    assert (cfg.bass.second_harmonic, cfg.bass.drive) == (0.20, 2.0)
    assert (cfg.master.target_lufs, cfg.master.ceiling_dbtp) == (-10.5, -1.8)
    assert (cfg.master.clip_ratio, cfg.master.lead_in_s) == (0.85, 0.12)
    assert cfg.percussion.layers == ()


def test_reference_has_one_level_per_section_and_ten_bands():
    assert len(HISAAB_V3_REFERENCE.section_rms_dbfs) == len(HISAAB_SECTIONS)
    assert len(HISAAB_V3_REFERENCE.octave_band_db) == len(ProductionConfig().qc.octave_centres_hz)


def test_percussion_patterns():
    assert len(SHAKER.pattern) == 16
    by_step = {h.step: h for h in SHAKER.pattern}
    assert [by_step[s].gain_db for s in (0, 2, 4, 1)] == [0.0, -2.5, 0.0, -6.0]
    assert all(by_step[s].voice == s % 2 for s in range(16))  # down on even, up on odd
    assert [h.step for h in TAMBOURINE.pattern] == [4, 12]
    assert [(h.step, h.gain_db) for h in CONGAS.pattern] == [
        (2, -5.0),
        (6, 0.0),
        (8, -6.0),
        (14, -1.0),
    ]
    assert sum(v.round_robins for o in PERCUSSION_OPTIONS.values() for v in o.voices) == 48


def test_with_percussion_switches_layers_on():
    cfg = with_percussion(ProductionConfig(), (PercussionLayer("shaker"),))
    assert cfg.percussion.layers == (PercussionLayer("shaker", (2, 3, 4, 5, 6)),)
    with pytest.raises(ValueError, match="cowbell"):
        with_percussion(ProductionConfig(), (PercussionLayer("cowbell"),))


def test_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        ProductionConfig().mix.bass_dbfs = 0.0  # type: ignore[misc]
    assert Grid(beat_s=0.5).samples(1.0) == 44_100


def test_poprap_defaults_are_the_spike_take_a():
    cfg = ProductionConfig()
    assert cfg.style == "boom-bap"
    assert cfg.poprap.lead == "guitar"
    assert cfg.poprap.mix.drums_dbfs == -14.5
    assert cfg.poprap.mix.lead_guitar_dbfs == -18.0
    assert cfg.poprap.drums.kick_steps_odd == (0, 3, 10, 14)
    assert cfg.poprap.form.section_target_bars == 16


def test_poprap_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        ProductionConfig().poprap.lead = "synth"  # type: ignore[misc]


def test_boombap_beat_config_defaults():
    from music_decoder.productionize.config import (
        BoomBapBeatConfig,
        PopRapConfig,
        PopRapMixConfig,
    )

    b = BoomBapBeatConfig()
    assert (b.kick_steps, b.snare_steps, b.hat_steps) == ((0, 7, 8), (4, 12), (2, 6, 10, 14))
    assert (b.snare_gain, b.hat_gain, b.crash_gain) == (0.8, 0.07, 0.35)
    assert (b.intro_bars, b.intro_hats_from_bar, b.intro_hat_gain) == (4, 2, 0.3)
    assert (b.bass_low, b.bass_steps, b.intro_bass_gain) == (31, 4, 0.8)
    assert (b.pickup_step, b.walk_step, b.note_steps) == (14, 12, 2)
    assert b.bass_harmonics_db == (0.0, -5.0, -17.0, -24.0, -23.0, -32.0)
    assert (b.bass_attack_s, b.bass_release_s, b.bass_glide_s) == (0.02, 0.012, 0.03)
    assert b.sidechain_depth == 0.4
    assert b.target_lufs == -12.0
    m = b.mix
    assert (m.drums_dbfs, m.sub_dbfs, m.pad_dbfs, m.pluck_dbfs, m.fx_dbfs) == (
        -14.0,
        -15.0,
        -26.0,
        -27.0,
        -31.0,
    )
    assert (m.lead_guitar_dbfs, m.lead_synth_dbfs, m.lead_piano_dbfs) == (-17.5, -16.0, -17.5)
    assert (m.peak_ratio, m.drums_plate_send) == (5.0, 0.03)
    assert m.lead_piano_peak_ratio == PopRapMixConfig().lead_piano_peak_ratio
    assert m.bright_lowpass_hz == PopRapMixConfig().bright_lowpass_hz
    assert PopRapConfig().beat == "trap"
    assert PopRapConfig().boombap == b


def test_beat_config_trap_is_identity():
    from music_decoder.productionize.config import PopRapConfig, beat_config

    cfg = PopRapConfig()
    assert beat_config(cfg) is cfg


def test_beat_config_boombap_sets_intro_mix_and_sidechain_only():
    from music_decoder.productionize.config import PopRapConfig, PopRapFormConfig, beat_config

    form = PopRapFormConfig(section_target_bars=8, outro_bars=1, intro_bars=2)
    cfg = PopRapConfig(beat="boom-bap", form=form)
    out = beat_config(cfg)
    assert out.form == dataclasses.replace(form, intro_bars=4, intro_hats_from_bar=2)
    assert out.mix == cfg.boombap.mix
    assert out.drums == dataclasses.replace(cfg.drums, sidechain_depth=0.4)
    assert dataclasses.replace(out, form=form, mix=cfg.mix, drums=cfg.drums) == cfg


def test_beat_config_is_idempotent():
    from music_decoder.productionize.config import PopRapConfig, beat_config

    once = beat_config(PopRapConfig(beat="boom-bap"))
    assert beat_config(once) == once


def test_beat_master_and_section_joins():
    from music_decoder.productionize.config import (
        MasterConfig,
        PopRapConfig,
        beat_master,
        beat_section_joins,
    )

    master = MasterConfig()
    trap, boombap = PopRapConfig(), PopRapConfig(beat="boom-bap")
    assert beat_master(trap, master) is master
    assert beat_master(boombap, master) == dataclasses.replace(master, target_lufs=-12.0)
    assert (beat_section_joins(trap), beat_section_joins(boombap)) == ("bar", "first_beat")


def test_a_beat_outside_the_table_reads_as_the_boombap_beat_here():
    """Pinned before the table: the beat readers tested ``beat == "trap"``, so any other
    name took the boom-bap numbers, master and joins (the mix plays it on trap drums)."""
    from music_decoder.productionize.config import (
        MasterConfig,
        PopRapConfig,
        beat_config,
        beat_master,
        beat_section_joins,
    )

    master = MasterConfig()
    other, boombap = PopRapConfig(beat="no-such-beat"), PopRapConfig(beat="boom-bap")  # type: ignore[arg-type]
    assert beat_config(other) == dataclasses.replace(beat_config(boombap), beat="no-such-beat")
    assert beat_master(other, master) == beat_master(boombap, master)
    assert beat_section_joins(other) == "first_beat"


def test_the_reference_song_constants_are_the_ones_it_plays():
    from music_decoder.productionize import config, hisaab

    for name in ("HISAAB_GRID", "HISAAB_SECTIONS", "HISAAB_BAR_ROOTS", "HISAAB_V3_REFERENCE"):
        assert getattr(config, name) is getattr(hisaab, name), name
