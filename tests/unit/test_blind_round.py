"""scripts/blind_round.py: plans and renders the blind listening round over composer arms.

The composer and ffmpeg never run here: ``render_round`` takes a fake runner that
writes the files the real commands would.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import music_decoder
from music_decoder.compose.phrase_model import WEIGHTS_ENV
from music_decoder.compose.tune_stats import STATS_ENV

ROOT = Path(__file__).resolve().parents[2]
PIECES_JSON = ROOT / "scripts" / "data" / "blind_round_pieces.json"


def _load() -> ModuleType:
    path = ROOT / "scripts" / "blind_round.py"
    spec = importlib.util.spec_from_file_location("blind_round", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


br = _load()


def _arms(tmp_path: Path) -> dict[str, dict[str, str]]:
    weights = tmp_path / "phrase_model_v9.npz"
    stats = tmp_path / "tune_stats_v9.json"
    weights.write_bytes(b"w")
    stats.write_text("{}")
    return br.default_arms(weights, stats)  # type: ignore[no-any-return]


class FakeRunner:
    """Writes what the composer and ffmpeg would, and records each call."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def __call__(self, cmd: Sequence[str], env: Mapping[str, str]) -> None:
        cmd = list(cmd)
        self.calls.append((cmd, dict(env)))
        if cmd[0] == "ffmpeg":
            Path(cmd[-1]).write_bytes(b"mp3 of " + Path(cmd[cmd.index("-i") + 1]).read_bytes())
        else:
            take = Path(cmd[cmd.index("--out") + 1]) / "20261222-abc"
            take.mkdir(parents=True)
            seed = cmd[cmd.index("--seed") + 1]
            (take / "composition.wav").write_bytes(f"wav {seed} {env.get(WEIGHTS_ENV)}".encode())

    def composes(self) -> list[tuple[list[str], dict[str, str]]]:
        return [c for c in self.calls if c[0][0] != "ffmpeg"]


def test_pieces_file_holds_the_eight_ruled_pieces() -> None:
    pieces = br.load_pieces(PIECES_JSON)
    assert [(p.scale, p.progression, p.tempo, p.bars_per_chord, p.seed) for p in pieces] == [
        ("G:major", "G Em C D", 76, 2, 1222001),
        ("D#:major", "D# Cm G# A# D# Cm Fm A#", 90, 1, 1222002),
        ("F#:major", "D#m B F# C#", 104, 2, 1222003),
        ("C:major", "Fmaj7 G7 Em7 Am7", 118, 2, 1222004),
        ("E:minor", "Em Am Em B", 78, 2, 1222005),
        ("G:minor", "Gm F D# F", 92, 2, 1222006),
        ("G#:minor", "G#m7 C#m7 F# Bmaj7", 106, 2, 1222007),
        ("A:minor", "Am Dm E7 Am", 120, 2, 1222008),
    ]
    assert sum(p.scale.endswith(":major") for p in pieces) == 4
    assert all(74 <= p.tempo <= 120 for p in pieces)


def test_load_pieces_refuses_a_piece_with_missing_or_extra_fields(tmp_path: Path) -> None:
    bad = tmp_path / "pieces.json"
    bad.write_text(json.dumps([{"scale": "C:major", "progression": "C G", "tempo": 90}]))
    with pytest.raises(ValueError, match="piece 1"):
        br.load_pieces(bad)


def test_plan_round_gives_one_clip_per_piece_and_arm_with_the_piece_seed(tmp_path: Path) -> None:
    pieces = br.load_pieces(PIECES_JSON)
    clips = br.plan_round(pieces, _arms(tmp_path), seed=7)
    assert len(clips) == 24
    assert [c.name for c in clips] == [f"clip-{i:02d}" for i in range(1, 25)]
    pairs = {(c.piece, c.arm) for c in clips}
    assert pairs == {(p, a) for p in pieces for a in ("v8", "A", "B")}
    for piece in pieces:
        assert {c.piece.seed for c in clips if c.piece == piece} == {piece.seed}


def test_plan_round_shuffle_is_stable_for_a_seed_and_hides_the_arm(tmp_path: Path) -> None:
    pieces = br.load_pieces(PIECES_JSON)
    arms = _arms(tmp_path)
    first = br.plan_round(pieces, arms, seed=7)
    assert br.plan_round(pieces, arms, seed=7) == first
    other = br.plan_round(pieces, arms, seed=8)
    assert [(c.piece, c.arm) for c in other] != [(c.piece, c.arm) for c in first]
    # not grouped by arm or piece in planning order
    in_order = [(p, a) for p in pieces for a in arms]
    assert [(c.piece, c.arm) for c in first] != in_order
    for clip in first:
        assert clip.arm not in clip.name
        assert clip.name.startswith("clip-")


def test_render_round_composes_each_clip_with_its_arm_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the parent shell's settings never leak into a clip, least of all into v8
    monkeypatch.setenv(WEIGHTS_ENV, "/shell/weights.npz")
    monkeypatch.setenv(STATS_ENV, "/shell/stats.json")
    arms = _arms(tmp_path)
    pieces = br.load_pieces(PIECES_JSON)[:2]
    clips = br.plan_round(pieces, arms, seed=3)
    runner = FakeRunner()
    out = tmp_path / "round"
    br.render_round(clips, out, runner=runner)

    composes = runner.composes()
    assert len(composes) == 6 and len(runner.calls) == 12
    for clip, (cmd, env) in zip(clips, composes, strict=True):
        assert cmd[0].endswith("music-decoder") and cmd[1] == "compose"
        flags = dict(zip(cmd[2::2], cmd[3::2], strict=True))
        assert flags == {
            "--scale": clip.piece.scale,
            "--progression": clip.piece.progression,
            "--style": "fingerstyle",
            "--tempo": str(clip.piece.tempo),
            "--bars": str(clip.piece.bars_per_chord),
            "--seed": str(clip.piece.seed),
            "--out": flags["--out"],
            "--format": "json",
        }
        overrides = {k: env.get(k) for k in (WEIGHTS_ENV, STATS_ENV)}
        expected = {k: arms[clip.arm].get(k) for k in (WEIGHTS_ENV, STATS_ENV)}
        assert overrides == expected
        assert env.get("PATH") == os.environ["PATH"]
        # the composer the clips run is the code this script imported
        assert env["PYTHONPATH"].split(os.pathsep)[0] == str(
            Path(music_decoder.__file__).resolve().parents[1]
        )
    v8_env = next(env for clip, (_, env) in zip(clips, composes, strict=True) if clip.arm == "v8")
    assert WEIGHTS_ENV not in v8_env and STATS_ENV not in v8_env

    for cmd, _ in runner.calls:
        if cmd[0] == "ffmpeg":
            assert cmd[1:4] == ["-y", "-loglevel", "error"]
            assert cmd[-3:-1] == ["-b:a", "192k"]
            assert cmd[cmd.index("-i") + 1].endswith("composition.wav")

    for clip in clips:
        mp3 = (out / f"{clip.name}.mp3").read_bytes()
        assert mp3.startswith(f"mp3 of wav {clip.piece.seed}".encode())
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [f"{c.name}.mp3" for c in clips] + ["key.json", "ratings.md"]
    )

    key = json.loads((out / "key.json").read_text())
    assert list(key) == [c.name for c in clips]
    for clip in clips:
        entry: dict[str, Any] = key[clip.name]
        assert entry["arm"] == clip.arm
        assert entry["piece"] == {
            "scale": clip.piece.scale,
            "progression": clip.piece.progression,
            "tempo": clip.piece.tempo,
            "bars_per_chord": clip.piece.bars_per_chord,
            "seed": clip.piece.seed,
        }

    ratings = (out / "ratings.md").read_text()
    clip_lines = [line for line in ratings.splitlines() if line.startswith("- clip-")]
    assert clip_lines == [f"- {c.name}.mp3: " for c in clips]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_key_json_names_each_arm_s_files_and_their_sha256(tmp_path: Path) -> None:
    """M4: a retrained file after the round must not hide which file the ratings belong to."""
    from music_decoder.compose import tune_stats
    from music_decoder.compose.phrase_model import WEIGHTS_PATH

    arms = _arms(tmp_path)
    weights, stats = Path(arms["B"][WEIGHTS_ENV]), Path(arms["B"][STATS_ENV])
    clips = br.plan_round(br.load_pieces(PIECES_JSON)[:1], arms, seed=3)
    out = tmp_path / "round"
    br.render_round(clips, out, runner=FakeRunner())
    shipped_weights = {"path": "shipped", "sha256": _sha256(WEIGHTS_PATH)}
    shipped_stats = Path(tune_stats.__file__).parent / "data" / "tune_stats.json"
    expected = {
        "v8": {
            "phrase_model": shipped_weights,
            "tune_stats": {"path": "shipped", "sha256": _sha256(shipped_stats)},
        },
        "A": {
            "phrase_model": {"path": str(weights), "sha256": _sha256(weights)},
            "tune_stats": {"path": "shipped", "sha256": _sha256(shipped_stats)},
        },
        "B": {
            "phrase_model": {"path": str(weights), "sha256": _sha256(weights)},
            "tune_stats": {"path": str(stats), "sha256": _sha256(stats)},
        },
    }
    key = json.loads((out / "key.json").read_text())
    assert {entry["arm"]: entry["files"] for entry in key.values()} == expected


def test_render_round_refuses_a_missing_arm_file_before_rendering(tmp_path: Path) -> None:
    arms = _arms(tmp_path)
    missing = tmp_path / "gone" / "tune_stats_v9.json"
    arms["B"][STATS_ENV] = str(missing)
    clips = br.plan_round(br.load_pieces(PIECES_JSON), arms, seed=1)
    runner = FakeRunner()
    with pytest.raises(FileNotFoundError, match=r"arm B.*gone/tune_stats_v9\.json"):
        br.render_round(clips, tmp_path / "round", runner=runner)
    assert runner.calls == []
    assert not (tmp_path / "round").exists()


def test_render_round_refuses_an_out_folder_that_holds_files(tmp_path: Path) -> None:
    out = tmp_path / "round"
    out.mkdir()
    (out / "key.json").write_text("{}")
    clips = br.plan_round(br.load_pieces(PIECES_JSON), _arms(tmp_path), seed=1)
    runner = FakeRunner()
    with pytest.raises(FileExistsError, match="round"):
        br.render_round(clips, out, runner=runner)
    assert runner.calls == []
    assert (out / "key.json").read_text() == "{}"


def test_main_exits_with_a_clear_error_when_an_arm_file_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    weights = tmp_path / "w.npz"
    weights.write_bytes(b"w")
    runner = FakeRunner()
    argv = ["--out", str(tmp_path / "round"), "--phrase-model", str(weights)]
    argv += ["--tune-stats", str(tmp_path / "nope.json")]
    with pytest.raises(SystemExit) as exc:
        br.main(argv, runner=runner)
    assert exc.value.code != 0
    assert "nope.json" in capsys.readouterr().err
    assert runner.calls == []


def test_main_renders_the_round_with_the_given_files(tmp_path: Path) -> None:
    weights = tmp_path / "w.npz"
    stats = tmp_path / "s.json"
    weights.write_bytes(b"w")
    stats.write_text("{}")
    runner = FakeRunner()
    out = tmp_path / "round"
    argv = ["--out", str(out), "--phrase-model", str(weights), "--tune-stats", str(stats)]
    assert br.main([*argv, "--seed", "5"], runner=runner) == 0
    key = json.loads((out / "key.json").read_text())
    assert len(key) == 24
    envs = [env for _, env in runner.composes()]
    assert {env.get(WEIGHTS_ENV) for env in envs} == {None, str(weights)}
    assert {env.get(STATS_ENV) for env in envs} == {None, str(stats)}


def test_default_arm_files_live_under_the_corpus_root() -> None:
    from music_decoder.corpus.state import DEFAULT_ROOT

    assert br.DEFAULT_PHRASE_MODEL == DEFAULT_ROOT / "models" / "phrase_model_v9.npz"
    assert br.DEFAULT_TUNE_STATS == DEFAULT_ROOT / "models" / "tune_stats_v9.json"
