"""Train the composer's phrase model on POP909 and write its weights file.

    python scripts/train_phrase_model.py ~/.music-decoder/datasets/pop909-hsa/POP909 \
        [--out src/music_decoder/compose/data/phrase_model.npz] [--steps 1500] \
        [--youtube ~/.music-decoder/datasets/youtube-good/songs]

``--youtube`` adds the corpus's song records (``yt-…``) to the songs, splits all of them
with the same seed and takes the surprise target from the held-out corpus songs. Such
weights are not redistributed: write them outside the package and point
``MUSIC_DECODER_PHRASE_MODEL`` at them.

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

from music_decoder.compose.phrase_model import WEIGHTS_PATH
from music_decoder.compose.phrase_train import (
    LICENCE,
    SOURCES,
    YOUTUBE_LICENCE,
    build_songs,
    pop909_songs,
    youtube_source,
)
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
    ap.add_argument("--youtube", type=Path, metavar="SONGS_DIR", help="corpus song records")
    args = ap.parse_args()
    if args.youtube is not None and args.out.expanduser().resolve() == WEIGHTS_PATH.resolve():
        ap.error("with --youtube, give --out outside the package: these weights are not shipped")
    extra = read_records(args.youtube.expanduser()) if args.youtube is not None else {}
    if args.youtube is not None and not extra:
        ap.error(f"no song records in {args.youtube}")
    aim: Callable[[str], bool] | None = None
    sources, licence = list(SOURCES), LICENCE
    if extra:
        aim, licence = _youtube_song, YOUTUBE_LICENCE
        sources.append(youtube_source(len(extra)))
    songs = {**pop909_songs(args.pop909.expanduser()), **extra}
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
    )
    print(json.dumps(asdict(meta), indent=1))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
