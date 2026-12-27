"""Floor: random scale notes on a random eighth-note rhythm, ending on the cadence note.

    python spikes/melody_algos/baseline_random/generate.py [--n 50]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract  # noqa: E402

from music_decoder.compose.harmony import MAJOR_PCS, MINOR_PCS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=contract.TUNES_PER_PIECE)
args = p.parse_args()
rows = []
for spec in contract.pieces():
    pcs = MAJOR_PCS if spec.mode == "major" else MINOR_PCS
    pool = [q for q in range(spec.anchor - 5, spec.anchor + 15) if (q - spec.tonic_pc) % 12 in pcs]
    last = (spec.n_bars - 1) * contract.SLOTS_PER_BAR
    for k in range(args.n):
        rng = np.random.default_rng(spec.seed * 1000 + k)
        slots = [s for s in range(last) if rng.random() < 0.5]
        tune = [[s, int(rng.choice(pool))] for s in slots]
        tune.append([last, spec.cadence_pitch(tune[-1][1] if tune else spec.anchor)])
        rows.append({"piece": spec.index, "k": k, "tune": tune})
contract.write_tunes(contract.ROOT / "out/baseline_random/tunes.jsonl", rows)
print(len(rows), "tunes")
