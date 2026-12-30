"""The melody-picker training script on a tiny root of files whose melody track is named."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pretty_midi
import pytest

from music_decoder.corpus.melody_pick import load_picker
from music_decoder.corpus.midi_song import candidates

pytest.importorskip("sklearn")

from sklearn.ensemble import GradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]

_BPM = 120.0
_BEAT = 60.0 / _BPM
_SECONDS = 80.0
_TRIADS = ((60, 64, 67), (55, 59, 62), (57, 60, 64), (53, 57, 60))


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "train_melody_picker", ROOT / "scripts" / "train_melody_picker.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclasses look their module up there
    spec.loader.exec_module(mod)
    return mod


def _song(path: Path, seed: int, melody_name: str) -> Path:
    """80 s of 4/4 at 120 bpm: a melody (program 73, a seeded walk between 64 and 79 in eighth
    notes) on a track named ``melody_name``, a bass (program 33, quarter notes around 40) named
    "Bass" and a track of triads (not monophonic)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    pm = pretty_midi.PrettyMIDI(initial_tempo=_BPM)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(4, 4, 0.0))
    melody = pretty_midi.Instrument(program=73, name=melody_name)
    pitch = 71
    for i in range(int(_SECONDS / (_BEAT / 2))):
        pitch = min(max(pitch + rng.choice((-2, -1, 1, 2)), 64), 79)
        start = i * _BEAT / 2
        melody.notes.append(pretty_midi.Note(90, pitch, start, start + _BEAT / 2))
    bass = pretty_midi.Instrument(program=33, name="Bass")
    for i in range(int(_SECONDS / _BEAT)):
        bass.notes.append(
            pretty_midi.Note(80, 40 + rng.choice((-3, 0, 2, 5)), i * _BEAT, (i + 1) * _BEAT)
        )
    chords = pretty_midi.Instrument(program=0, name="Chords")
    for bar in range(int(_SECONDS / (4 * _BEAT))):
        for p in _TRIADS[bar % len(_TRIADS)]:
            chords.notes.append(pretty_midi.Note(70, p, bar * 4 * _BEAT, (bar + 1) * 4 * _BEAT))
    pm.instruments.extend([melody, bass, chords])
    pm.write(str(path))
    return path


def _root(root: Path, n: int) -> Path:
    """``n`` songs with a melody track named "Melody" (seeds 1..n), each with a kept row."""
    rows = []
    for seed in range(1, n + 1):
        rel = f"clean_midi/Artist/Song{seed}.mid"
        _song(root / "raw" / rel, seed, "Melody")
        rows.append({"song_id": f"s{seed}", "outcome": "kept", "file": rel})
    _write_rows(root / "outcomes.jsonl", rows)
    return root


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _run(*argv: str) -> int:
    code: int = _script().main(list(argv))
    return code


def test_truth_files_takes_the_latest_row_of_each_song(tmp_path: Path) -> None:
    outcomes = tmp_path / "outcomes.jsonl"
    _write_rows(
        outcomes,
        [
            {"song_id": "s1", "outcome": "no-melody-track", "file": "f1"},
            {"song_id": "s1", "outcome": "kept", "file": "f1"},
            {"song_id": "s2", "outcome": "gates:windows", "file": "f2"},
            {"song_id": "s3", "outcome": "meter", "file": "f3"},
            {"song_id": "s4", "outcome": "same-tune", "file": "f4", "same_as": "s1"},
            {"song_id": "s5", "outcome": "unquantised", "file": "f5"},
            {"song_id": "s6", "outcome": "kept", "file": "f6"},
            {"song_id": "s6", "outcome": "no-melody-track", "file": "f6"},
        ],
    )
    assert _script().truth_files(outcomes) == ["f1", "f2", "f4", "f5"]


def test_file_rows_names_the_melody_track(tmp_path: Path) -> None:
    rows = _script().file_rows(_song(tmp_path / "a.mid", 1, "Melody"))
    assert rows is not None and rows.signal == "name"
    assert rows.features.shape == (2, 25) and rows.truth == 0
    assert rows.programs == [73, 33] and rows.names == ["Melody", "Bass"]


def test_file_rows_is_none_without_a_known_melody(tmp_path: Path) -> None:
    script = _script()
    assert script.file_rows(_song(tmp_path / "a.mid", 1, "")) is None
    assert script.file_rows(tmp_path / "missing.mid") is None


def test_export_matches_scikit_learn() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 25))
    y = (x[:, 0] + x[:, 5] > 0).astype(np.int64)
    fitted = GradientBoostingClassifier(random_state=0).fit(x, y)
    model = _script().export(fitted, {})
    assert np.abs(model.probabilities(x) - fitted.predict_proba(x)[:, 1]).max() < 1e-9


def test_main_writes_a_picker_that_loads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    replaced: list[tuple[str, str]] = []
    real = os.replace

    def spy(src: Path, dst: Path) -> None:
        replaced.append((Path(src).name, Path(dst).name))
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    root = _root(tmp_path, 12)
    assert _run("--root", str(root), "--jobs", "1") == 0
    text = (root / "models" / "melody_picker.json").read_text(encoding="utf-8")
    d = json.loads(text)
    assert text == json.dumps(d) + "\n"
    assert replaced == [("melody_picker.json.tmp", "melody_picker.json")]
    assert [p.name for p in (root / "models").iterdir()] == ["melody_picker.json"]
    assert d["features_version"] == 1
    assert d["card"]["files"] == {"name": 12, "lyrics": 0} and d["card"]["lyric_truth"] is None
    assert d["card"]["name_truth_5fold"]["files"] == 12
    picker = load_picker(root / "models" / "melody_picker.json")
    pm = pretty_midi.PrettyMIDI(str(_song(tmp_path / "new.mid", 99, "")))
    assert picker(pm, candidates(pm)) is candidates(pm)[0]
    assert "name truth" in capsys.readouterr().out


def test_main_with_fewer_than_five_name_truth_files_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _root(tmp_path, 3)
    assert _run("--root", str(root)) == 1
    assert "at least 5" in capsys.readouterr().err
    assert not (root / "models" / "melody_picker.json").exists()


def test_n_takes_a_seeded_sample(tmp_path: Path) -> None:
    root = _root(tmp_path, 12)
    firsts = []
    for out in ("a.json", "b.json"):
        assert _run("--root", str(root), "--n", "6", "--seed", "3", "--out", str(root / out)) == 0
        d = json.loads((root / out).read_text())
        assert d["card"]["files"]["name"] == 6
        del d["card"]["date"]
        firsts.append(d)
    assert firsts[0] == firsts[1]
