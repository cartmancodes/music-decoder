"""Train the composer's phrase model on POP909 and write its weights file.

    python scripts/train_phrase_model.py ~/.music-decoder/datasets/pop909-hsa/POP909 \
        [--out src/music_decoder/compose/data/phrase_model.npz] [--steps 1500] \
        [--songs SONGS_DIR [--good LABELS_JSONL] [--source-line TEXT] [--licence TEXT]
         [--train-only DIR]]

``--songs`` (alias ``--youtube``) adds a corpus's song records to the songs. Half of the
aimed songs train and half are held out, every other song is split 80/10/10 with the same
seed, and the surprise target comes from the held-out aimed songs. The aimed songs are the
YouTube ones (``yt-…``), or with ``--good`` the songs the labels file marks ``good``; then
a mode with fewer than 30 aimed held-out windows stops the run before training. With no
``yt-`` record and no ``--good`` nothing is aimed at.
``--source-line`` and ``--licence`` replace the YouTube corpus's source line and licence in
the metadata; with no ``yt-`` record both are required. Such weights are not redistributed:
write them outside the package and point ``MUSIC_DECODER_PHRASE_MODEL`` at them.
``--train-only`` adds the song records of ``DIR`` to the training part only, after the split
and the pitch range are made without them, so validation, the held-out songs and the surprise
target are those of a run without it. It needs ``--songs``; describe its songs in
``--source-line``.

The settings below come from the 2026-11-25 spike (spikes/phrase-model/findings.json):
the network size with the best validation bits, 1,500 steps, copy-check length 11 and
sampling temperature and nucleus 1.0. Takes about 13 minutes on an Apple-silicon GPU.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from music_decoder.compose.phrase_model import WEIGHTS_PATH, PhraseModelError
from music_decoder.compose.phrase_train import (
    LICENCE,
    SOURCES,
    YOUTUBE_LICENCE,
    build_songs,
    pop909_songs,
    youtube_source,
)
from music_decoder.corpus.labels import read_labels
from music_decoder.corpus.record import read_records

ARCH = {"d": 128, "layers": 6, "heads": 4}
STEPS = 1500
SEED = 0
FIGURE_LENGTH = 11
TEMPERATURE = 1.0
NUCLEUS = 1.0


def _youtube_song(name: str) -> bool:
    return name.startswith("yt-")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pop909", type=Path)
    ap.add_argument("--out", type=Path, default=WEIGHTS_PATH)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument(
        "--songs", "--youtube", type=Path, metavar="SONGS_DIR", help="corpus song records"
    )
    ap.add_argument(
        "--good", type=Path, metavar="LABELS_JSONL", help="aim at the songs labelled good"
    )
    ap.add_argument("--source-line", metavar="TEXT", help="the corpus's sources line")
    ap.add_argument("--licence", metavar="TEXT", help="the weights' licence line")
    ap.add_argument("--train-only", type=Path, metavar="DIR", help="song records that only train")
    args = ap.parse_args()
    if args.songs is None:
        for option, value in (
            ("--good", args.good),
            ("--source-line", args.source_line),
            ("--licence", args.licence),
            ("--train-only", args.train_only),
        ):
            if value is not None:
                ap.error(f"{option} needs --songs")
    if args.songs is not None and args.out.expanduser().resolve() == WEIGHTS_PATH.resolve():
        ap.error("with --songs, give --out outside the package: these weights are not shipped")
    extra = read_records(args.songs.expanduser()) if args.songs is not None else {}
    if args.songs is not None and not extra:
        ap.error(f"no song records in {args.songs}")
    train_only = read_records(args.train_only.expanduser()) if args.train_only is not None else None
    if args.train_only is not None and not train_only:
        ap.error(f"no song records in {args.train_only}")
    youtube = any(_youtube_song(n) for n in extra)
    if extra and not youtube and (args.source_line is None or args.licence is None):
        ap.error(
            f"no record in {args.songs} is a YouTube one (yt-...): give --source-line and"
            " --licence, the YouTube defaults would be wrong for these records"
        )
    aim: Callable[[str], bool] | None = None
    require_aim = False
    sources, licence = list(SOURCES), LICENCE
    if extra:
        aim = _youtube_song if youtube else None
        if args.good is not None:
            labels = read_labels(args.good.expanduser())
            good = frozenset(n for n, label in labels.items() if label == "good")
            if not good & extra.keys():
                ap.error(f"no song of {args.songs} is labelled good in {args.good}")
            aim, require_aim = good.__contains__, True
        sources.append(
            args.source_line if args.source_line is not None else youtube_source(len(extra))
        )
        licence = args.licence if args.licence is not None else YOUTUBE_LICENCE
    songs = {**pop909_songs(args.pop909.expanduser()), **extra}
    try:
        meta = build_songs(
            songs,
            args.out,
            aim=aim,
            sources=sources,
            licence=licence,
            arch=ARCH,
            steps=args.steps,
            seed=SEED,
            temperature=TEMPERATURE,
            nucleus=NUCLEUS,
            figure_length=FIGURE_LENGTH,
            require_aim=require_aim,
            train_only=train_only,
        )
    except PhraseModelError as e:
        ap.error(str(e))
    print(json.dumps(asdict(meta), indent=1))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
