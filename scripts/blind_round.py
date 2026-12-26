"""Render a blind listening round: today's composer (v8) against arms A and B.

    python scripts/blind_round.py --out ~/blind-round-v9 \
        [--phrase-model FILE] [--tune-stats FILE] [--pieces FILE] [--seed N]

Each piece of ``scripts/data/blind_round_pieces.json`` is composed once per arm,
with the piece's own seed, so the arms differ only in the files they load:

- ``v8``: the package's phrase model and tune statistics;
- ``A``: the corpus-trained phrase model (``MUSIC_DECODER_PHRASE_MODEL``);
- ``B``: A plus the corpus-built tune statistics (``MUSIC_DECODER_TUNE_STATS``).

The clips are shuffled with ``--seed`` and named ``clip-01.mp3`` ... so the file name
hides the arm. ``--out`` gets the MP3s, ``key.json`` (clip -> arm, piece, and the arm's
phrase model and tune statistics with their sha256, the package's own as ``shipped``) and
``ratings.md`` (one line per clip, score left blank). The default arm files are the
ones the corpus run trains under ``~/.music-decoder/datasets/youtube-good/models``.
Each clip is composed by the ``music-decoder`` CLI in its own process, because the
composer reads the two variables once per process; ``PYTHONPATH`` points that process at
the ``music_decoder`` this script imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import music_decoder
from music_decoder.compose import tune_stats
from music_decoder.compose.phrase_model import WEIGHTS_ENV, WEIGHTS_PATH
from music_decoder.compose.tune_stats import STATS_ENV
from music_decoder.corpus.state import DEFAULT_ROOT

PIECES = Path(__file__).parent / "data" / "blind_round_pieces.json"
DEFAULT_PHRASE_MODEL = DEFAULT_ROOT / "models" / "phrase_model_v9.npz"
DEFAULT_TUNE_STATS = DEFAULT_ROOT / "models" / "tune_stats_v9.json"
DEFAULT_SEED = 20261222
ARM_VARIABLES = (WEIGHTS_ENV, STATS_ENV)  # removed from every clip's environment, then set per arm
# per variable: its name in key.json and the package file used when the arm leaves it unset
ARM_FILES = {
    WEIGHTS_ENV: ("phrase_model", WEIGHTS_PATH),
    STATS_ENV: ("tune_stats", Path(tune_stats.__file__).parent / "data" / "tune_stats.json"),
}
COMPOSER = Path(sys.executable).with_name("music-decoder")
# the folder this script imported music_decoder from: the clips run the same composer code,
# even where the venv's editable install points at another checkout
SOURCE_ROOT = str(Path(music_decoder.__file__).resolve().parents[1])

Runner = Callable[[Sequence[str], Mapping[str, str]], None]


@dataclass(frozen=True)
class Piece:
    scale: str
    progression: str
    tempo: int
    bars_per_chord: int
    seed: int


@dataclass(frozen=True)
class Clip:
    name: str  # clip-01, clip-02, ...
    arm: str
    piece: Piece
    env: tuple[tuple[str, str], ...]  # the arm's variables


_FIELDS: dict[str, type] = {
    "scale": str,
    "progression": str,
    "tempo": int,
    "bars_per_chord": int,
    "seed": int,
}


def load_pieces(path: Path) -> list[Piece]:
    pieces = []
    for i, entry in enumerate(json.loads(path.read_text()), start=1):
        if not isinstance(entry, dict) or set(entry) != set(_FIELDS):
            raise ValueError(f"{path}: piece {i} needs exactly the fields {sorted(_FIELDS)}")
        for field, kind in _FIELDS.items():
            if not isinstance(entry[field], kind) or isinstance(entry[field], bool):
                raise ValueError(f"{path}: piece {i}: {field} should be a {kind.__name__}")
        pieces.append(Piece(**entry))
    return pieces


def default_arms(phrase_model: Path, tune_stats: Path) -> dict[str, dict[str, str]]:
    return {
        "v8": {},
        "A": {WEIGHTS_ENV: str(phrase_model)},
        "B": {WEIGHTS_ENV: str(phrase_model), STATS_ENV: str(tune_stats)},
    }


def plan_round(
    pieces: Sequence[Piece], arms: Mapping[str, Mapping[str, str]], seed: int
) -> list[Clip]:
    """One clip per piece and arm, each arm with the piece's seed, in a seeded shuffle."""
    pairs = [(piece, arm) for piece in pieces for arm in arms]
    random.Random(seed).shuffle(pairs)
    return [
        Clip(f"clip-{i:02d}", arm, piece, tuple(sorted(arms[arm].items())))
        for i, (piece, arm) in enumerate(pairs, start=1)
    ]


def run_command(cmd: Sequence[str], env: Mapping[str, str]) -> None:
    try:
        subprocess.run(list(cmd), env=dict(env), check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {e.stderr.strip()}") from e


def _missing_files(clips: Sequence[Clip]) -> list[str]:
    needs = {(clip.arm, var, value) for clip in clips for var, value in clip.env}
    return [
        f"arm {arm} needs {value} ({var}), which is missing"
        for arm, var, value in sorted(needs)
        if not Path(value).expanduser().is_file()
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arm_files(clips: Sequence[Clip]) -> dict[str, dict[str, dict[str, str]]]:
    """Per arm, the files its clips load: ``{name: {"path", "sha256"}}``, with ``"shipped"``
    as the path of a file the package supplies."""
    out: dict[str, dict[str, dict[str, str]]] = {}
    for clip in clips:
        env = dict(clip.env)
        files = {}
        for var, (name, shipped) in ARM_FILES.items():
            if var in env:
                path = Path(env[var]).expanduser()
                files[name] = {"path": env[var], "sha256": _sha256(path)}
            else:
                files[name] = {"path": "shipped", "sha256": _sha256(shipped)}
        out[clip.arm] = files
    return out


def _compose_command(piece: Piece, out: Path) -> list[str]:
    return [
        str(COMPOSER),
        "compose",
        "--scale", piece.scale,
        "--progression", piece.progression,
        "--style", "fingerstyle",
        "--tempo", str(piece.tempo),
        "--bars", str(piece.bars_per_chord),
        "--seed", str(piece.seed),
        "--out", str(out),
        "--format", "json",
    ]  # fmt: skip


def _render_clip(clip: Clip, mp3: Path, runner: Runner) -> None:
    env = {k: v for k, v in os.environ.items() if k not in ARM_VARIABLES} | dict(clip.env)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [SOURCE_ROOT, env.get("PYTHONPATH")]))
    with tempfile.TemporaryDirectory(prefix="blind-round-") as tmp:
        work = Path(tmp)
        runner(_compose_command(clip.piece, work), env)
        wavs = sorted(work.glob("*/composition.wav"))
        if len(wavs) != 1:
            raise RuntimeError(f"{clip.name}: expected one composition.wav, found {len(wavs)}")
        runner(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wavs[0]), "-b:a", "192k",
                str(mp3)], env)  # fmt: skip


def render_round(clips: Sequence[Clip], out: Path, runner: Runner = run_command) -> None:
    """Compose and convert every clip into ``out``, then write ``key.json`` and ``ratings.md``.

    Refuses, before rendering anything, when an arm's file is missing or ``out`` already
    holds files.
    """
    missing = _missing_files(clips)
    if missing:
        raise FileNotFoundError("; ".join(missing))
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already holds files: give a new or empty folder")
    files = arm_files(clips)  # before rendering: the files the clips are made from
    out.mkdir(parents=True, exist_ok=True)
    for n, clip in enumerate(clips, start=1):
        _render_clip(clip, out / f"{clip.name}.mp3", runner)
        print(f"[{n}/{len(clips)}] {clip.name}.mp3", flush=True)
    key = {
        clip.name: {"arm": clip.arm, "piece": asdict(clip.piece), "files": files[clip.arm]}
        for clip in clips
    }
    (out / "key.json").write_text(json.dumps(key, indent=1) + "\n")
    lines = ["# Blind round", "", "Score each clip from 1 to 10 after its colon.", ""]
    lines += [f"- {clip.name}.mp3: " for clip in clips]
    (out / "ratings.md").write_text("\n".join(lines) + "\n")


def main(argv: Sequence[str] | None = None, runner: Runner = run_command) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    parser.add_argument("--phrase-model", type=Path, default=DEFAULT_PHRASE_MODEL)
    parser.add_argument("--tune-stats", type=Path, default=DEFAULT_TUNE_STATS)
    parser.add_argument("--pieces", type=Path, default=PIECES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="the shuffle's seed")
    args = parser.parse_args(argv)
    arms = default_arms(
        args.phrase_model.expanduser().resolve(), args.tune_stats.expanduser().resolve()
    )
    try:
        clips = plan_round(load_pieces(args.pieces), arms, args.seed)
        render_round(clips, args.out.expanduser(), runner=runner)
    except (FileNotFoundError, FileExistsError, ValueError) as e:
        parser.error(str(e))
    print(f"wrote {len(clips)} clips, key.json and ratings.md to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
