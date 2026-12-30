"""Score tunes with the project's own judges.

    python -m spikes.melody_algos.common.evaluate reference      # held-out real passages
    python -m spikes.melody_algos.common.evaluate score ALGO     # ROOT/out/ALGO/tunes.jsonl
    python -m spikes.melody_algos.common.evaluate table          # every scored algorithm, ranked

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


def score_algo(algo: str) -> Path:
    specs = {s.index: s for s in contract.pieces()}
    tunes = contract.read_tunes(ROOT / "out" / algo / "tunes.jsonl")
    out = ROOT / "out" / algo / "scores.jsonl"
    with out.open("w") as fh:
        for index, spec in specs.items():
            mine = [t for t in tunes if t["piece"] == index]
            for t, row in zip(mine, score_tunes(spec, [t["tune"] for t in mine]), strict=True):
                fh.write(json.dumps({"algo": algo, "piece": index, "k": t["k"], **row}) + "\n")
    return out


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
                b: float(x.reshape(8, 16).sum(1).mean()) for (b, _), x in zip(wins, bits)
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
OVERLAP_BINS = 20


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


def overlap(a, b) -> float:
    """Overlapped area of two samples' histograms (shared bins over their joint range), 0..1."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    if hi <= lo:
        return 1.0
    ha, _ = np.histogram(a, bins=OVERLAP_BINS, range=(lo, hi))
    hb, _ = np.histogram(b, bins=OVERLAP_BINS, range=(lo, hi))
    return float(np.minimum(ha / ha.sum(), hb / hb.sum()).sum())


def feature_match(rows: list[dict], ref: list[dict]) -> float:
    """Mean overlapped area, over the judge's features and ``S_new``, between the valid tunes
    and the real passages of the same mode; the two modes weigh the same."""
    specs = {s.index: s for s in contract.pieces()}
    per_mode = []
    for mode in ("major", "minor"):
        mine = [
            r
            for r in rows
            if r.get("ok") and r.get("S_new") is not None and specs[r["piece"]].mode == mode
        ]
        real = [r for r in ref if r["mode"] == mode]
        if not mine or not real:
            continue
        names = sorted(set(real[0]["features"]) & set(mine[0]["features"]))
        areas = [overlap([r["S_new"] for r in mine], [r["S_new"] for r in real])]
        for name in names:
            a = [r["features"][name] for r in mine if name in r["features"]]
            b = [r["features"][name] for r in real if name in r["features"]]
            if a and b:
                areas.append(overlap(a, b))
        per_mode.append(float(np.mean(areas)))
    return float(np.mean(per_mode)) if per_mode else 0.0


def algo_summary(algo: str, ref: list[dict]) -> dict:
    rows = [json.loads(line) for line in (ROOT / "out" / algo / "scores.jsonl").open()]
    mark_duplicates(rows)
    ratings = np.array([0.0 if r["duplicate"] else rating(r) for r in rows])
    valid = [
        r for r in rows if r.get("ok") and r.get("d_new") is not None and r.get("d_v8") is not None
    ]
    best = {}
    for r, x in zip(rows, ratings, strict=True):
        if x > best.get(r["piece"], (0.0, None))[0]:
            best[r["piece"]] = (float(x), r["k"])
    top = sorted(((x, piece, k) for piece, (x, k) in best.items()), reverse=True)[:5]
    return {
        "algo": algo,
        "tunes": len(rows),
        "score": float(ratings.mean()),
        "valid": len(valid) / max(len(rows), 1),
        "copied": float(np.mean([bool(r.get("copied")) for r in rows])),
        "duplicate": float(np.mean([r["duplicate"] for r in rows])),
        "d_new": float(np.median([r["d_new"] for r in valid])) if valid else None,
        "d_v8": float(np.median([r["d_v8"] for r in valid])) if valid else None,
        "feature_match": feature_match(rows, ref),
        "top5": [{"rating": round(x, 2), "piece": piece, "k": k} for x, piece, k in top],
    }


def reference_summary(ref: list[dict]) -> dict:
    """The same numbers for the held-out real passages (no duplicate rule: they are different
    songs), the feature match being that of two random halves."""
    ratings = np.array([rating(r) for r in ref])
    order = np.random.default_rng(0).permutation(len(ref))
    half = [
        dict(ref[i], ok=True, piece=0 if ref[i]["mode"] == "major" else 4)
        for i in order[: len(ref) // 2]
    ]
    return {
        "algo": "real held-out passages",
        "tunes": len(ref),
        "score": float(ratings.mean()),
        "valid": 1.0,
        "copied": float(np.mean([r["copied"] for r in ref])),
        "duplicate": 0.0,
        "d_new": float(np.median([r["d_new"] for r in ref])),
        "d_v8": float(np.median([r["d_v8"] for r in ref])),
        "feature_match": feature_match(half, [ref[i] for i in order[len(ref) // 2 :]]),
        "top5": [],
    }


def table() -> list[dict]:
    """Every algorithm with a ``scores.jsonl``, best score first, the real passages on top."""
    ref = [json.loads(line) for line in (ROOT / "reference.jsonl").open()]
    algos = sorted(p.parent.name for p in (ROOT / "out").glob("*/scores.jsonl"))
    rows = sorted(
        (algo_summary(a, ref) for a in algos), key=lambda r: (-r["score"], -r["feature_match"])
    )
    rows.insert(0, reference_summary(ref))
    (ROOT / "table.json").write_text(json.dumps(rows, indent=1))
    print(f"{'algorithm':28s} score valid copied dupl  d_new  d_v8 feat")
    for r in rows:
        print(
            f"{r['algo']:28s} {r['score']:5.2f} {r['valid']:5.0%} {r['copied']:6.1%} {r['duplicate']:4.0%} "
            f"{r['d_new']:6.2f} {r['d_v8']:5.2f} {r['feature_match']:.2f}"
        )
    return rows


def _summary(path: Path) -> None:
    rows = [json.loads(line) for line in path.open()]
    ok = [r for r in rows if r.get("ok", True)]
    print(
        f"{path.parent.name if path.name == 'scores.jsonl' else 'reference'}: {len(rows)} rows, {len(ok)} valid"
    )
    for key in ("S_new", "d_new", "band_new", "S_v8", "d_v8", "band_v8", "n_notes", "known7"):
        v = np.array([r[key] for r in ok if r.get(key) is not None], dtype=float)
        if len(v):
            q = np.percentile(v, [25, 50, 75])
            print(f"  {key:9s} n={len(v):5d} quartiles {q[0]:6.2f} {q[1]:6.2f} {q[2]:6.2f}")
    print(
        f"  copied {np.mean([r['copied'] for r in ok]):.1%}; unreadable (new) {np.mean([r['S_new'] is None for r in ok]):.1%}"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["reference"]:
        _summary(reference())
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        _summary(score_algo(sys.argv[2]))
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        raise SystemExit(__doc__)
