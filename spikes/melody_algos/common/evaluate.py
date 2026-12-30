"""Score tunes with the project's own judges.

    python -m spikes.melody_algos.common.evaluate reference      # held-out real passages

``score_tunes``, ``mark_duplicates`` and ``rating`` are what ``engine_port_check.py`` scores the
engines' melodies with; ``reference`` writes the same measures for real passages to
``ROOT/reference.jsonl``.

Judges. ``new``: the phrase model trained on the larger corpus (``phrase_model_picked.npz``)
with the larger corpus's feature bands (``tune_stats_full.json``). ``v8``: the shipped phrase
model and bands. Per tune, for each judge: ``S`` the phrase model's bits per bar (the last
bar, a held note, left out, as the shipped picker does), ``d = |S - median| / IQR`` against
held-out real tunes of the mode (the shipped picker's criterion: lower is nearer a real tune),
and ``band`` the summed distance of its features outside the 25-75% bands of real tunes.
``copied``: some run of 11 notes (intervals and onset gaps) equals a run in a training tune.
``known7``: the share of its 7-note runs that occur in a training tune (real held-out tunes
give the usual level). ``figs``: hashes of its 7-note runs, for measuring how alike two tunes
are.
"""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path

import numpy as np

from spikes.melody_algos.common import contract
from spikes.melody_algos.common.contract import ROOT, Spec

MODELS = Path.home() / ".music-decoder/datasets/lakh/models"
SHIPPED = contract.REPO / "src/music_decoder/compose/data"
JUDGES = {
    "new": (MODELS / "phrase_model_picked.npz", MODELS / "tune_stats_full.json"),
    "v8": (SHIPPED / "phrase_model.npz", SHIPPED / "tune_stats.json"),
}
FIGURE = 7
COPY = 11


def run_hashes(onsets, pitches, length: int) -> np.ndarray:
    """A 64-bit hash per run of ``length`` notes over its intervals and onset gaps (sixteenths)."""
    import hashlib

    ons, ps = np.asarray(onsets, dtype=np.int64), np.asarray(pitches, dtype=np.int64)
    out = []
    for i in range(len(ps) - length + 1):
        key = np.concatenate([np.diff(ps[i : i + length]), np.diff(ons[i : i + length])])
        out.append(
            int.from_bytes(
                hashlib.blake2b(key.astype("<i8").tobytes(), digest_size=8).digest(), "little"
            )
        )
    return np.array(out, dtype=np.uint64)


@cache
def training_runs(length: int) -> np.ndarray:
    """Sorted hashes of every ``length``-note run of the training songs (built once)."""
    from spikes.melody_algos.common.data import DATA, songs

    path = DATA / f"runs_{length}.npy"
    if not path.is_file():
        parts = [
            run_hashes([n[0] for n in s["notes"]], [n[2] for n in s["notes"]], length)
            for s in songs("train")
        ]
        np.save(path, np.unique(np.concatenate(parts)))
    return np.load(path)


def known_share(onsets, pitches, length: int) -> float | None:
    """Share of the melody's ``length``-note runs found in a training song; None with no run."""
    mine = run_hashes(onsets, pitches, length)
    if not len(mine):
        return None
    table = training_runs(length)
    at = np.searchsorted(table, mine).clip(max=len(table) - 1)
    return float((table[at] == mine).mean())


@cache
def judge(name: str):
    from music_decoder.compose.phrase_model import load_phrase_model
    from music_decoder.compose.tune_stats import tune_stats_from_dict

    model_path, stats_path = JUDGES[name]
    return load_phrase_model(model_path), tune_stats_from_dict(json.loads(stats_path.read_text()))


def score_tunes(spec: Spec, tunes: list[list[list[int]]]) -> list[dict]:
    """One row of measures per tune of ``spec``; a tune that breaks the contract gets
    ``ok: false`` and its ``problems`` only."""
    from music_decoder.compose.phrase_tokens import figure_hashes
    from music_decoder.compose.scoring import phrase_surprises
    from music_decoder.compose.tune_metrics import band_distance, tune_features

    rows: list[dict] = [{"ok": not (p := contract.problems(spec, t)), "problems": p} for t in tunes]
    good = [i for i, r in enumerate(rows) if r["ok"]]
    melodies = [contract.to_notes(spec, tunes[i]) for i in good]
    piece = spec.piece
    for name in JUDGES:
        model, stats = judge(name)
        median, iqr = model.meta.surprise[spec.mode]
        surprises = phrase_surprises(melodies, piece, model=model)
        for i, melody, s in zip(good, melodies, surprises, strict=True):
            feats = tune_features(
                melody, piece.scale, piece.progression, piece.bars_per_chord, piece.tempo_bpm
            )
            rows[i][f"S_{name}"] = s
            rows[i][f"d_{name}"] = None if s is None else abs(s - median) / iqr
            rows[i][f"band_{name}"] = band_distance(feats, stats.bands[spec.mode])
            rows[i]["features"] = feats
    for i in good:
        slots = [2 * s for s, _ in tunes[i]]
        pitches = [p for _, p in tunes[i]]
        rows[i]["n_notes"] = len(pitches)
        rows[i]["copied"] = bool(known_share(slots, pitches, COPY))
        rows[i]["known7"] = known_share(slots, pitches, FIGURE)
        rows[i]["figs"] = sorted(set(figure_hashes(slots, pitches, FIGURE).tolist()))
    return rows


def reference() -> Path:
    """Measures of held-out real passages (8 bars from a phrase start, eighth grid) under both
    judges: what the generated tunes are compared with."""
    from music_decoder.compose import phrase_train as pt
    from music_decoder.compose.phrase_tokens import Encoded, encode_song, phrase_starts
    from music_decoder.compose.tune_metrics import GridNote, band_distance, grid_features
    from spikes.melody_algos.common.data import corpus_parts

    songs, parts = corpus_parts()
    rows = []
    for name in parts["heldout"]:
        song = songs[name]
        per_judge = {}
        for j in JUDGES:
            model, stats = judge(j)
            enc = encode_song(song, model.meta.pitch_lo, model.meta.pitch_hi)
            wins = pt._windows(pt._Piece(song, enc, phrase_starts(song)))
            bits = model.slot_bits_many([Encoded(t, c, frozenset()) for _, (t, c) in wins])
            per_judge[j] = {
                b: float(x.reshape(8, 16).sum(1).mean())
                for (b, _), x in zip(wins, bits, strict=True)
            }
        for bar in sorted(set(per_judge["new"]) & set(per_judge["v8"])):
            lo, hi = bar * 16, (bar + 8) * 16
            notes = [
                GridNote((n.onset - lo) // 2, n.pitch) for n in song.notes if lo <= n.onset < hi
            ]
            tonic, mode = song.key_at(bar)
            feats = grid_features(
                notes, n_bars=8, tonic_pc=tonic, mode=mode,
                chord_tones=[song.chord_at(lo + 2 * s) for s in range(64)],
                seconds_per_bar=240.0 / song.tempo,
            )  # fmt: skip
            row = {"song": name, "bar": bar, "mode": mode, "n_notes": len(notes), "features": feats}
            ons = [n.onset for n in song.notes if lo <= n.onset < hi]
            ps = [n.pitch for n in song.notes if lo <= n.onset < hi]
            row["copied"] = bool(known_share(ons, ps, COPY))
            row["known7"] = known_share(ons, ps, FIGURE)
            for j in JUDGES:
                model, stats = judge(j)
                median, iqr = model.meta.surprise[mode]
                row[f"S_{j}"] = per_judge[j][bar]
                row[f"d_{j}"] = abs(per_judge[j][bar] - median) / iqr
                row[f"band_{j}"] = band_distance(feats, stats.bands[mode])
            rows.append(row)
    out = ROOT / "reference.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return out


RATING_SCALE = 10.0
DUPLICATE_SHARE = 0.5


def rating(row: dict) -> float:
    """A tune's rating, 0 to 10: ``10 * exp(-(d_new + d_v8) / 2)``, and 0 for a tune that
    breaks the contract, that either judge cannot read, or that copies an 11-note run."""
    if (
        not row.get("ok", True)
        or row.get("copied")
        or row.get("d_new") is None
        or row.get("d_v8") is None
    ):
        return 0.0
    return RATING_SCALE * float(np.exp(-(row["d_new"] + row["d_v8"]) / 2))


def mark_duplicates(rows: list[dict]) -> None:
    """Set ``duplicate`` on a tune that shares at least half of its 7-note runs (of the smaller
    set) with an earlier tune of the same piece; such a tune's rating counts as 0."""
    seen: dict[int, list[set[int]]] = {}
    for row in sorted(rows, key=lambda r: (r["piece"], r["k"])):
        mine = set(row.get("figs") or [])
        earlier = seen.setdefault(row["piece"], [])
        row["duplicate"] = bool(mine) and any(
            len(mine & other) >= DUPLICATE_SHARE * min(len(mine), len(other))
            for other in earlier
            if other
        )
        earlier.append(mine)


def _summary(path: Path) -> None:
    rows = [json.loads(line) for line in path.open()]
    ok = [r for r in rows if r.get("ok", True)]
    print(f"{path.stem}: {len(rows)} rows, {len(ok)} valid")
    for key in ("S_new", "d_new", "band_new", "S_v8", "d_v8", "band_v8", "n_notes", "known7"):
        v = np.array([r[key] for r in ok if r.get(key) is not None], dtype=float)
        if len(v):
            q = np.percentile(v, [25, 50, 75])
            print(f"  {key:9s} n={len(v):5d} quartiles {q[0]:6.2f} {q[1]:6.2f} {q[2]:6.2f}")
    copied = np.mean([r["copied"] for r in ok])
    unreadable = np.mean([r["S_new"] is None for r in ok])
    print(f"  copied {copied:.1%}; unreadable (new) {unreadable:.1%}")


if __name__ == "__main__":
    if sys.argv[1:] == ["reference"]:
        _summary(reference())
    else:
        raise SystemExit(__doc__)
