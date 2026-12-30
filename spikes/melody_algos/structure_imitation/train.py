"""Count the tables of the ``imitation`` engine from the training passages.

    python -m spikes.melody_algos.structure_imitation.train [--out DIR]

Writes ``stats.npz``, by default to
~/.music-decoder/research/melody-algos/models/structure_imitation/: scale degree given mode, chord
and metre; interval size given direction and the time since the last onset; register; chord tone
given metre; and two shares the notes report. It is counting, so the same export gives the same
file. The constants and the table shapes are those of ``music_decoder.compose.engines.imitation``;
``scripts/build_engine_data.py`` puts the tables and the library of structures into the shipped
``imitation.npz``.
"""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from music_decoder.compose.engines.grid import REL_LO, SLOTS_PER_BAR
from music_decoder.compose.engines.imitation import (
    GAP_EDGES,
    LONG,
    MAX_LEAP,
    NP,
    SCALE,
    STATS_SHAPES,
    STRENGTH,
    SUNG_BARS,
)
from spikes.melody_algos.common import contract, data

MODELS = contract.ROOT / "models/structure_imitation"
KAPPA = 20.0  # back-off weight of the degree table
TONES = {0: (0, 4, 7), 1: (0, 3, 7), 2: (0, 4, 7, 11), 3: (0, 3, 7, 10), 4: (0, 4, 7, 10),
         5: (0, 3, 6), 6: (0, 5, 7), 7: (0, 4, 8)}  # chord tones per quality index  # fmt: skip


def note_table(w: dict) -> dict:
    """One row per onset of the passages ``w``, with its context."""
    pitch = w["pitch"]
    row, slot = np.nonzero(pitch != data.NO_ONSET)
    pit = pitch[row, slot].astype(int)
    first = np.r_[True, row[1:] != row[:-1]]
    last = np.r_[row[1:] != row[:-1], True]
    ivl = np.where(first, 0, pit - np.r_[0, pit[:-1]])
    gap_in = np.where(first, 9, slot - np.r_[0, slot[:-1]])
    gap_out = np.where(last, pitch.shape[1] - slot, np.r_[slot[1:], 0] - slot)
    med = np.zeros(len(pit), int)  # the passage's median pitch: the centre of its register
    edges = np.r_[np.nonzero(first)[0], len(pit)]
    for a, b in pairwise(edges):
        med[a:b] = int(np.floor(np.median(pit[a:b])))
    return {
        "pit": pit, "first": first, "ivl": ivl, "med": med, "row": row,
        "gap": np.digitize(gap_in, GAP_EDGES),
        "strength": STRENGTH[slot % SLOTS_PER_BAR],
        "ctx": STRENGTH[slot % SLOTS_PER_BAR] * 2 + (gap_out >= LONG),
        "mode": w["mode"][row].astype(int),
        "root": w["root"][row, slot].astype(int),
        "qual": w["quality"][row, slot].astype(int),
    }  # fmt: skip


def bar_shapes(pitch_row: np.ndarray) -> list[tuple[tuple, tuple, tuple]]:
    """Per sung bar of a passage: (onset pattern, directions inside the bar, pitches)."""
    out = []
    for b in range(SUNG_BARS):
        seg = pitch_row[SLOTS_PER_BAR * b : SLOTS_PER_BAR * (b + 1)]
        on = np.nonzero(seg != data.NO_ONSET)[0]
        pit = seg[on].astype(int)
        out.append((tuple(on.tolist()), tuple(np.sign(np.diff(pit)).tolist()), tuple(pit.tolist())))
    return out


def literal_rates(w: dict) -> np.ndarray:
    """Of the bars that repeat an earlier bar's rhythm and contour (three notes or more), the share
    that repeat its pitches too: [the two bars' chords differ, the chords are the same]."""
    cnt = np.zeros((2, 2))
    for i in range(len(w["pitch"])):
        bars = bar_shapes(w["pitch"][i])
        for j in range(1, SUNG_BARS):
            if len(bars[j][0]) < 3:
                continue
            src = next((k for k in range(j) if bars[k][:2] == bars[j][:2]), None)
            if src is None:
                continue
            same = (w["root"][i, 8 * j] == w["root"][i, 8 * src]) and (
                w["quality"][i, 8 * j] == w["quality"][i, 8 * src]
            )
            cnt[int(same), int(bars[src][2] == bars[j][2])] += 1
    return cnt[:, 1] / cnt.sum(1)


def learn() -> dict:
    """The corpus statistics, from the training passages only."""
    w = data.windows("train")
    n = note_table(w)
    # scale degree given mode, chord and (metric strength, long note), backed off to the chord's
    # root, then the mode
    cnt = np.zeros((2, 12, 10, 8, 12))
    np.add.at(cnt, (n["mode"], n["root"], n["qual"], n["ctx"], n["pit"] % 12), 1)
    by_mode = cnt.sum((1, 2)) + 1.0
    by_mode /= by_mode.sum(-1, keepdims=True)
    by_root = cnt.sum(2) + KAPPA * by_mode[:, None]
    by_root /= by_root.sum(-1, keepdims=True)
    deg = cnt + KAPPA * by_root[:, :, None]
    deg /= deg.sum(-1, keepdims=True)
    # interval size given direction and the time since the previous onset
    move = ~n["first"] & (np.abs(n["ivl"]) <= MAX_LEAP)
    step = move & (n["ivl"] != 0)
    ivl_cnt = np.zeros((2, 4, MAX_LEAP + 1))
    np.add.at(
        ivl_cnt, ((n["ivl"][step] > 0).astype(int), n["gap"][step], np.abs(n["ivl"][step])), 1
    )
    unsigned = np.full(MAX_LEAP + 1, 0.5)  # any direction, a repeated note included
    np.add.at(unsigned, np.abs(n["ivl"][move]), 1)
    # register: a note's distance from its passage's median pitch; and where that median lies
    reg = np.ones((2, 41))
    np.add.at(reg, (n["mode"], np.clip(n["pit"] - n["med"], -20, 20) + 20), 1)
    centre = np.zeros((2, NP))
    np.add.at(centre, (n["mode"][n["first"]], n["med"][n["first"]] - REL_LO), 1)
    # chord tone or not, given metric strength
    ct = np.ones((4, 2))
    for q, tones in TONES.items():
        m = n["qual"] == q
        np.add.at(
            ct, (n["strength"][m], np.isin((n["pit"][m] - n["root"][m]) % 12, tones).astype(int)), 1
        )
    # the share of passages whose every note is in the scale or in its chord
    off = np.ones(len(n["pit"]), bool)
    for mode, scale in SCALE.items():
        off &= ~((n["mode"] == mode) & np.isin(n["pit"] % 12, scale))
    for q, tones in TONES.items():
        off &= ~((n["qual"] == q) & np.isin((n["pit"] - n["root"]) % 12, tones))
    strays = np.bincount(n["row"], weights=off.astype(float), minlength=len(w["mode"]))
    sung = np.bincount(n["row"], minlength=len(w["mode"])) > 0
    diatonic = np.array([float((strays[sung & (w["mode"] == m)] == 0).mean()) for m in (0, 1)])
    return {
        "deg": deg, "ivl_cnt": ivl_cnt, "unsigned": unsigned / unsigned.sum(),
        "reg": reg / reg.sum(-1, keepdims=True), "centre": centre / centre.sum(-1, keepdims=True),
        "ct": ct / ct.sum(-1, keepdims=True), "literal": literal_rates(w), "diatonic": diatonic,
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=MODELS)
    args = ap.parse_args()
    stats = learn()
    shapes = {k: v.shape for k, v in stats.items()}
    assert shapes == STATS_SHAPES, shapes
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "stats.npz", **stats)
    print("wrote", args.out / "stats.npz", flush=True)


if __name__ == "__main__":
    main()
