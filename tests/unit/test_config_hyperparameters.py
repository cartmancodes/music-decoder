from pathlib import Path
from unittest import mock

import pytest

from music_decoder.config.hyperparameters import (
    HyperparameterSet,
    load_hyperparameters,
    try_load_hyperparameters,
)


def test_load_baseline(tmp_path: Path):
    yaml_text = """
id: 2026-05-04-baseline
basic_pitch:
  onset_threshold: 0.5
  frame_threshold: 0.3
  minimum_note_length_ms: 58
  minimum_frequency_hz: 32.7
  maximum_frequency_hz: 2000
crepe:
  model_capacity: full
  step_size_ms: 10
  viterbi: true
post_processing:
  median_filter_window: 5
  min_note_duration_s: 0.05
  same_pitch_merge_gap_s: 0.05
  rhythmic_snap_confidence_threshold: 0.7
key_detection:
  hpss_margin: 1.0
  windowed_segment_length_s: 8.0
  windowed_hop_s: 2.0
  modulation_penalty: 0.3
beat_tracking:
  start_bpm: 120
  tightness: 100
  ts_min_confidence: 0.5
chord_detection:
  qualities: [maj, min, "7", maj7]
  hmm_self_transition_prob: 0.7
  no_chord_threshold: 0.15
  min_segment_duration_s: 0.25
tab_assignment:
  weights:
    w_move: 1.0
    w_string: 0.3
    w_span: 0.5
    w_open: 0.2
    w_high: 0.4
    w_chord_intra: 0.6
  max_fret: 22
ui:
  confidence_thresholds:
    high: 0.8
    medium: 0.5
evaluation:
  thresholds:
    note_f_measure: 0.65
    key_mirex_score: 0.75
    tab_string_accuracy: 0.55
  regression_tolerance: 0.02
"""
    p = tmp_path / "h.yaml"
    p.write_text(yaml_text)
    hp = load_hyperparameters(p)
    assert isinstance(hp, HyperparameterSet)
    assert hp.id == "2026-05-04-baseline"
    assert hp.basic_pitch.onset_threshold == 0.5
    assert hp.tab_assignment.weights["w_move"] == 1.0
    assert hp.tab_assignment.max_fret == 22


def test_missing_id_rejected(tmp_path: Path):
    p = tmp_path / "h.yaml"
    p.write_text("basic_pitch: {onset_threshold: 0.5}")
    with pytest.raises(ValueError):
        load_hyperparameters(p)


def test_try_load_returns_the_set_and_none_on_a_bad_file(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    assert isinstance(try_load_hyperparameters(), HyperparameterSet)
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: [unclosed\n")
    monkeypatch.setenv("MUSIC_DECODER_HYPERPARAMETERS", str(bad))
    assert try_load_hyperparameters() is None


def test_try_load_logs_the_failure_once(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: [unclosed\n")
    monkeypatch.setenv("MUSIC_DECODER_HYPERPARAMETERS", str(bad))
    with mock.patch("music_decoder.config.hyperparameters._log") as log:
        assert try_load_hyperparameters() is None
    log.warning.assert_called_once()
    assert log.warning.call_args.args[0] == "hyperparameters_load_failed"


def test_try_load_goes_through_the_module_loader() -> None:
    with mock.patch(
        "music_decoder.config.hyperparameters.load_hyperparameters", side_effect=OSError("gone")
    ):
        assert try_load_hyperparameters() is None


def test_yaml_still_carrying_removed_settings_loads(tmp_path: Path) -> None:
    p = tmp_path / "old.yaml"
    p.write_text(
        _LEGACY_YAML
        + "crepe: {model_capacity: full, step_size_ms: 10, viterbi: true}\n"
        + "ui: {confidence_thresholds: {high: 0.8}}\n"
        + "evaluation: {thresholds: {note_f_measure: 0.65}, regression_tolerance: 0.02}\n"
    )
    hp = load_hyperparameters(p)
    assert hp.id == "legacy"
    for removed in ("crepe", "ui", "evaluation"):
        assert not hasattr(hp, removed)
    assert not hasattr(hp.key_detection, "hpss_margin")
    assert not hasattr(hp.beat_tracking, "start_bpm")
    assert not hasattr(hp.post_processing, "median_filter_window")


_LEGACY_YAML = """
id: legacy
basic_pitch: {onset_threshold: 0.5, frame_threshold: 0.3, minimum_note_length_ms: 58,
              minimum_frequency_hz: 60, maximum_frequency_hz: 2000}
post_processing: {median_filter_window: 5, min_note_duration_s: 0.05,
                  same_pitch_merge_gap_s: 0.05, rhythmic_snap_confidence_threshold: 0.7}
key_detection: {hpss_margin: 1.0, windowed_segment_length_s: 8, windowed_hop_s: 2,
                modulation_penalty: 0.3}
beat_tracking: {start_bpm: 120, tightness: 100, ts_min_confidence: 0.5}
chord_detection: {qualities: [maj], min_segment_duration_s: 0.4}
tab_assignment: {weights: {w_move: 1.0}, max_fret: 22}
"""


def test_try_load_quiet_does_not_log(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: [unclosed\n")
    monkeypatch.setenv("MUSIC_DECODER_HYPERPARAMETERS", str(bad))
    with mock.patch("music_decoder.config.hyperparameters._log") as log:
        assert try_load_hyperparameters(quiet=True) is None
    log.warning.assert_not_called()


def test_tab_params_and_set_id_fall_back_silently(  # type: ignore[no-untyped-def]
    tmp_path: Path, monkeypatch, caplog, capsys
) -> None:
    # These two fallbacks have always been silent; a broken file must not add output.
    from music_decoder.api import _hp_id
    from music_decoder.tabs import _DEFAULT_MAX_FRET, _DEFAULT_WEIGHTS, _yaml_tab_params

    bad = tmp_path / "bad.yaml"
    bad.write_text("id: [unclosed\n")
    monkeypatch.setenv("MUSIC_DECODER_HYPERPARAMETERS", str(bad))
    with caplog.at_level("DEBUG"):
        assert _yaml_tab_params() == (_DEFAULT_WEIGHTS, _DEFAULT_MAX_FRET)
        assert _hp_id() == "unknown"
    assert caplog.records == []
    assert capsys.readouterr() == ("", "")
