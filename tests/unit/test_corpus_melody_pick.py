"""Picking a melody track without a name: track features, a JSON tree model and the decision."""

from __future__ import annotations

import json
import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi
import pytest

from music_decoder.corpus.melody_pick import (
    MelodyPickError,
    TreeModel,
    decision,
    load_picker,
    track_features,
)
from music_decoder.corpus.midi_song import candidates

_MELODY = (72, 74, 76, 74)


def _track(
    name: str,
    program: int,
    pitches: Sequence[int],
    start: float = 0.0,
    step: float = 0.5,
    length: float = 0.4,
    velocity: int = 80,
    *,
    is_drum: bool = False,
) -> pretty_midi.Instrument:
    """One note per pitch, ``step`` seconds apart from ``start``, each ``length`` long."""
    inst = pretty_midi.Instrument(program=program, name=name, is_drum=is_drum)
    for i, pitch in enumerate(pitches):
        on = start + i * step
        inst.notes.append(
            pretty_midi.Note(velocity=velocity, pitch=pitch, start=on, end=on + length)
        )
    return inst


def _two_tracks() -> pretty_midi.PrettyMIDI:
    """A flute melody cycling 72, 74, 76, 74 over a bass on 36, 40 notes each every 0.5 s."""
    pm = pretty_midi.PrettyMIDI()
    melody = _track("Flute", 73, [_MELODY[i % 4] for i in range(40)])
    bass = _track("Bass", 33, [36] * 40, velocity=100)
    pm.instruments.extend([melody, bass])
    return pm


def test_features_of_a_two_track_file() -> None:
    pm = _two_tracks()
    x = track_features(pm, candidates(pm))
    assert x.shape == (2, 25)
    assert x[0, 0] == pytest.approx(74.0)  # mean pitch
    assert x[0, 1] == pytest.approx(np.std([72, 74, 76, 74]))
    assert x[0, 2] == 4.0  # range
    assert x[0, 3] == pytest.approx(74.0 - 55.0)  # minus the mean of all notes
    assert x[0, 4] == pytest.approx(0.5)  # note share
    assert x[0, 5] == pytest.approx(1.0)  # every 4-second bin holds an onset
    assert x[0, 6] == pytest.approx(40 * 0.4 / pm.get_end_time())
    assert x[0, 7] == pytest.approx(0.4)  # median duration
    assert x[0, 8] == pytest.approx(0.5)  # median onset gap
    assert x[0, 9] == pytest.approx(2.0)  # mean absolute interval
    assert x[0, 10] == 0.0
    assert x[1, 10] == 1.0  # bass repeats its pitch
    assert x[0, 11] == 1.0 and x[0, 12] == 0.0
    assert x[0, 13] == 1.0  # monophony
    assert x[0, 14] == 3.0 and x[1, 14] == 1.0  # distinct pitches
    assert x[0, 15] == 80.0 and x[0, 16] == 9.0  # velocity, program // 8
    assert x[1, 15] == 100.0 and x[1, 16] == 4.0
    assert x[0, 17] == 2.0  # pitched tracks
    assert x[0, 18] == 0.0 and x[1, 18] == 1.0  # tracks above
    assert x[0, 19] == pytest.approx(40 / pm.get_end_time())
    assert x[0, 20] == 1.0 and x[1, 20] == 0.0  # rank of mean pitch
    assert x[0, 23] == 0.0 and x[1, 23] == pytest.approx(38.0)
    assert x[0, 24] == 0.0 and x[1, 24] == 0.0


def test_features_ignore_drums_and_count_non_candidate_tracks() -> None:
    pm = _two_tracks()
    pm.instruments.append(_track("Kit", 0, [38] * 40, is_drum=True))
    pm.instruments.append(_track("Pad", 89, [60] * 5))
    x = track_features(pm, candidates(pm))
    assert x.shape == (2, 25)
    assert x[0, 17] == 3.0
    assert x[0, 4] == pytest.approx(40 / 85)
    assert x[0, 3] == pytest.approx(74.0 - (74.0 * 40 + 36.0 * 40 + 60.0 * 5) / 85)
    assert x[1, 18] == 2.0  # the melody and the 5-note track are above the bass


def test_a_single_candidate_has_rank_zero() -> None:
    pm = pretty_midi.PrettyMIDI()
    pm.instruments.append(_track("Flute", 73, [_MELODY[i % 4] for i in range(40)]))
    x = track_features(pm, candidates(pm))
    assert x.shape == (1, 25)
    assert x[0, 20:25].tolist() == [0.0] * 5


def test_no_candidates_give_no_rows() -> None:
    assert track_features(pretty_midi.PrettyMIDI(), []).shape == (0, 25)


_STUMP: dict[str, list[Any]] = {
    "feature": [20, -2, -2],
    "threshold": [0.5, 0.0, 0.0],
    "left": [1, -1, -1],
    "right": [2, -1, -1],
    "value": [0.0, -2.0, 3.0],
}


def _model_dict(**overrides: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "features_version": 1,
        "init": 0.5,
        "rate": 0.1,
        "trees": [_STUMP, _STUMP],
        "card": {},
    }
    d.update(overrides)
    return d


def test_tree_model_probabilities() -> None:
    model = TreeModel.from_dict(_model_dict())
    x = np.zeros((2, 25))
    x[1, 20] = 1.0
    expected = [1 / (1 + np.exp(-0.1)), 1 / (1 + np.exp(-1.1))]
    assert model.probabilities(x) == pytest.approx(expected)
    again = TreeModel.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.probabilities(x) == pytest.approx(model.probabilities(x))


def test_another_features_version_is_refused() -> None:
    with pytest.raises(MelodyPickError, match="features_version"):
        TreeModel.from_dict(_model_dict(features_version=2))


@pytest.mark.parametrize("key", ["features_version", "init", "rate", "trees", "card"])
def test_a_missing_key_is_refused(key: str) -> None:
    d = _model_dict()
    del d[key]
    with pytest.raises(MelodyPickError, match=key):
        TreeModel.from_dict(d)


def test_a_tree_missing_a_key_is_refused() -> None:
    tree = {k: v for k, v in _STUMP.items() if k != "value"}
    with pytest.raises(MelodyPickError, match="value"):
        TreeModel.from_dict(_model_dict(trees=[tree]))


@pytest.mark.parametrize(
    "change",
    [{"right": [5, -1, -1]}, {"feature": [25, -2, -2]}, {"value": [0.0, 1.0]}, {"left": "x"}],
)
def test_nodes_that_do_not_make_a_tree_are_refused(change: dict[str, Any]) -> None:
    with pytest.raises(MelodyPickError, match="malformed"):
        TreeModel.from_dict(_model_dict(trees=[{**_STUMP, **change}]))


@pytest.mark.parametrize(
    ("probabilities", "expected"),
    [
        ([0.95, 0.10], 0),  # sure and clear
        ([0.79, 0.01], None),  # under MIN_PROBABILITY
        ([0.95, 0.30], None),  # margin 0.65 under MIN_MARGIN
        ([0.10, 0.95], 1),
    ],
)
def test_decision_thresholds(probabilities: list[float], expected: int | None) -> None:
    assert decision(np.array(probabilities), [70.0, 70.0], [73, 73], ["", ""]) == expected


def test_decision_with_one_candidate_uses_its_probability_as_margin() -> None:
    assert decision(np.array([0.85]), [70.0], [0], [""]) == 0
    assert decision(np.array([0.69]), [70.0], [0], [""]) is None


def test_decision_with_no_candidates_is_none() -> None:
    assert decision(np.zeros(0), [], [], []) is None


@pytest.mark.parametrize(
    ("pitch", "program", "name"),
    [
        (70.0, 33, ""),
        (54.9, 73, ""),
        (70.0, 73, "Fretless BASS"),
        (70.0, 73, "Rhythm Guitar"),
    ],
)
def test_an_excluded_top_candidate_gives_none_not_the_runner_up(
    pitch: float, program: int, name: str
) -> None:
    assert decision(np.array([0.99, 0.05]), [pitch, 70.0], [program, 73], [name, ""]) is None


def _write_picker(path: Path) -> None:
    stump = {**_STUMP, "value": [0.0, -10.0, 10.0]}
    path.write_text(json.dumps(_model_dict(init=0.0, rate=1.0, trees=[stump])))


def test_picker_returns_the_track_and_pickles(tmp_path: Path) -> None:
    path = tmp_path / "picker.json"
    _write_picker(path)
    picker = load_picker(path)
    pm = _two_tracks()
    found = candidates(pm)
    assert picker(pm, found) is pm.instruments[0]
    copy = pickle.loads(pickle.dumps(picker))
    picked = copy(pm, found)
    assert picked is not None and picked.name == "Flute"
    assert picker(pm, []) is None


def test_load_picker_names_the_file_it_cannot_use(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    not_json = tmp_path / "not.json"
    not_json.write_text("not json")
    version_2 = tmp_path / "v2.json"
    version_2.write_text(json.dumps(_model_dict(features_version=2)))
    for path in (missing, not_json, version_2):
        with pytest.raises(MelodyPickError) as info:
            load_picker(path)
        assert str(path) in str(info.value)
