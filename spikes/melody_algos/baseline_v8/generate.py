"""Baseline: the shipped composer's tune engine (v8), its raw candidates before any pick.

    python spikes/melody_algos/baseline_v8/generate.py [--n 50]

Each candidate is the melody of one fingerstyle arrangement, so it is limited to pitches the
guitar hand shapes reach, as in the shipped composer.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract  # noqa: E402

from music_decoder.compose.api import arrange_candidates  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=contract.TUNES_PER_PIECE)
args = p.parse_args()
rows = []
for spec in contract.pieces():
    piece = spec.piece
    cands = arrange_candidates(
        piece.scale, piece.progression, bars_per_chord=piece.bars_per_chord,
        tempo_bpm=piece.tempo_bpm, seed=spec.seed, candidates=args.n, melody_engine="tune",
        melody_pick="bands",
    )  # fmt: skip
    cands = sorted(cands, key=lambda a: a.chosen_candidate)
    rows += [
        {"piece": spec.index, "k": k, "tune": contract.from_notes(spec, a.melody)}
        for k, a in enumerate(cands)
    ]
contract.write_tunes(contract.ROOT / "out/baseline_v8/tunes.jsonl", rows)
print(len(rows), "tunes")
