"""Unit recombination: tunes assembled from one-bar units of real melodies.

    python spikes/melody_algos/unit_recombination/train.py       # once: unit library and join statistics
    python spikes/melody_algos/unit_recombination/generate.py    # writes out/unit_recombination/tunes.jsonl
    python spikes/melody_algos/unit_recombination/generate.py --report
        # also: the copying check with and without the cap, the random variant, the feature samples

For each of bars 1 to 7 the candidates are real bars whose chord matches the piece's bar. One
sequence is sampled from a chain (forward filtering, backward sampling) whose score is the join's
likelihood ratio under statistics of real bar joins (interval and rhythm at the seam, density,
register) plus the match of phrase position. Bar 8 is the contract's held cadence note.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")  # the contract's limit of 4 CPU threads

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract, data  # noqa: E402

ALGO = "unit_recombination"
MODEL_DIR = contract.ROOT / "models" / ALGO
OUT_DIR = contract.ROOT / "out" / ALGO

K = 800  # candidates per bar in one tune's chain
MIN_POOL = 500  # exact chord matches below this: back off
OVERLAP = 0.75  # third tier: share of the unit's notes that are tones of the piece's chord
TIER_COST = (0.0, 1.0, 2.0)  # nats: exact match, transposed same quality, chord-tone overlap
W_POS = 0.5  # nats per bar of mismatch in phrase position (since and until, each capped at 2)
WINDOW = (-7, 8)  # a tune's register window around its centre: 15 semitones
MAX_PER_SONG = 2
DMAX, RMAX = 16, 12  # clips of the seam interval and of the difference of mean pitch
UNKNOWN = 15
COPY = 11  # notes in a run of the copying check
BAR = contract.SLOTS_PER_BAR


def load_model() -> dict:
    with np.load(MODEL_DIR / "units.npz") as z:
        m = {k: z[k] for k in z.files}
    m["meta"] = json.loads(str(m["meta"]))
    return m


# ---------------------------------------------------------------- candidates


def chord_pool(m: dict, mode: int, root: int, quality: int, rel_pcs: frozenset[int]):
    """(unit, shift in semitones, tier) of the units that may fill a bar with this chord."""
    same_mode = m["mode"] == mode
    pure = m["pure"].astype(bool)
    t1 = same_mode & pure & (m["root"] == root) & (m["quality"] == quality)
    units = [np.flatnonzero(t1)]
    shifts = [np.zeros(len(units[0]), np.int8)]
    tiers = [np.zeros(len(units[0]), np.int8)]
    if len(units[0]) < MIN_POOL:  # same quality on another root, moved onto the root
        t2 = np.flatnonzero(same_mode & pure & (m["quality"] == quality) & (m["root"] != root))
        shift = ((root - m["root"][t2].astype(int) + 6) % 12) - 6
        fits = (m["lo"][t2] + shift >= contract.REL_LO) & (m["hi"][t2] + shift <= contract.REL_HI)
        units.append(t2[fits])
        shifts.append(shift[fits].astype(np.int8))
        tiers.append(np.ones(int(fits.sum()), np.int8))
    if sum(map(len, units)) < MIN_POOL:  # any unit whose notes are mostly chord tones
        taken = np.zeros(len(same_mode), bool)
        for u in units:
            taken[u] = True
        on = m["pitch"] != data.NO_ONSET
        in_chord = np.isin(m["pitch"].astype(int) % 12, sorted(rel_pcs)) & on
        t3 = np.flatnonzero(same_mode & ~taken & (in_chord.sum(1) >= OVERLAP * on.sum(1)))
        units.append(t3)
        shifts.append(np.zeros(len(t3), np.int8))
        tiers.append(np.full(len(t3), 2, np.int8))
    return np.concatenate(units), np.concatenate(shifts), np.concatenate(tiers)


class PiecePools:
    """The candidate pool of each of a piece's first seven bars."""

    def __init__(self, m: dict, spec: contract.Spec):
        mode = 0 if spec.mode == "major" else 1
        codes = spec.bar_chord_codes()
        pcs = spec.bar_chord_pcs()
        cache: dict[tuple[int, int], dict] = {}
        self.bars = []
        for b in range(spec.n_bars - 1):
            if codes[b] not in cache:
                rel = frozenset((pc - spec.tonic_pc) % 12 for pc in pcs[b])
                unit, shift, tier = chord_pool(m, mode, *codes[b], rel)
                where = np.full(len(m["song"]), -1, np.int32)
                where[unit] = np.arange(len(unit), dtype=np.int32)
                cache[codes[b]] = {
                    "unit": unit, "shift": shift, "tier": tier, "where": where,
                    "lo": m["lo"][unit].astype(int) + shift, "hi": m["hi"][unit].astype(int) + shift,
                }  # fmt: skip
            self.bars.append(cache[codes[b]])
        self.tier_sizes = [np.bincount(p["tier"], minlength=3).tolist() for p in self.bars]


def pick_candidates(m, pool, rng, previous, window) -> np.ndarray:
    """Positions in ``pool`` of one bar's candidates: the real next bars of the previous bar's
    candidates that fit here (so that the full library's continuations are never lost to the
    subsampling), filled up to K at random."""
    ok = np.ones(len(pool["unit"]), bool) if window is None else (
        (pool["lo"] >= window[0]) & (pool["hi"] <= window[1])
    )  # fmt: skip
    allowed = np.flatnonzero(ok)
    if len(allowed) == 0:  # no unit fits the register window: use the whole pool
        allowed = np.arange(len(pool["unit"]))
        ok = np.ones(len(pool["unit"]), bool)
    chosen = np.zeros(0, np.int64)
    if previous is not None:
        nxt = m["next"][previous]
        at = pool["where"][nxt[nxt >= 0]]
        at = np.unique(at[at >= 0])
        at = at[ok[at]]
        if len(at) > K // 2:
            at = np.sort(rng.choice(at, K // 2, replace=False))
        chosen = at.astype(np.int64)
    fill = rng.choice(allowed, min(K, len(allowed)), replace=False)
    fill = fill[~np.isin(fill, chosen)][: K - len(chosen)]
    return np.concatenate([chosen, fill])


def describe(m, pool, at) -> dict:
    """Per-candidate features after the candidate's shift."""
    unit, shift = pool["unit"][at], pool["shift"][at].astype(int)
    return {
        "unit": unit, "shift": shift, "tier": pool["tier"][at], "song": m["song"][unit],
        "first": m["first"][unit].astype(int) + shift, "last": m["last"][unit].astype(int) + shift,
        "head": m["head"][unit].astype(int), "tail": m["tail"][unit].astype(int),
        "n": m["n"][unit].astype(int), "rhy": m["rhy"][unit],
        "mean": m["mean"][unit] + shift, "since": m["since"][unit].astype(int),
        "until": m["until"][unit].astype(int),
    }  # fmt: skip


# ---------------------------------------------------------------- scores


def join_features(m, a, b) -> np.ndarray:
    """[4, len(a), len(b)]: log likelihood ratios (real join against a chance pairing of
    chord-matched bars) of the seam's interval and rhythm, the densities, the same-rhythm flag
    and the register step."""
    d = np.clip(b["first"][None, :] - a["last"][:, None], -DMAX, DMAX) + DMAX
    r = np.clip(np.rint(b["mean"][None, :] - a["mean"][:, None]).astype(int), -RMAX, RMAX) + RMAX
    return np.stack([
        m["lr_seam"][d, a["tail"][:, None] - 1, b["head"][None, :]],
        m["lr_dens"][a["n"][:, None] - 1, b["n"][None, :] - 1],
        m["lr_same"][(a["rhy"][:, None] == b["rhy"][None, :]).astype(int)],
        m["lr_reg"][r],
    ])  # fmt: skip


def join_score(m, a, b) -> np.ndarray:
    return np.tensordot(m["weights"], join_features(m, a, b), axes=1)


def position_score(c, since: int, until: int) -> np.ndarray:
    def miss(have, want):
        return np.where(have == UNKNOWN, 1, np.minimum(np.abs(have - want), 2))

    return -W_POS * (miss(c["since"], since) + miss(c["until"], until))


def cadence_score(m, spec, c) -> np.ndarray:
    """The join of the seventh bar to the held cadence note, scored as a seam."""
    step = {p: spec.cadence_pitch(spec.anchor + p) - (spec.anchor + p) for p in np.unique(c["last"]).tolist()}
    d = np.clip(np.array([step[p] for p in c["last"].tolist()]), -DMAX, DMAX) + DMAX
    return m["weights"][0] * m["lr_seam"][d, c["tail"] - 1, 0]


def logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    top = x.max(axis=axis, keepdims=True)
    return np.squeeze(top, axis) + np.log(np.exp(x - top).sum(axis=axis))


def draw(rng, log_p: np.ndarray) -> int:
    p = np.exp(log_p - log_p.max())
    return int(rng.choice(len(p), p=p / p.sum()))


# ---------------------------------------------------------------- one tune


def compose(m, spec, pools: PiecePools, seed: int, variant: str = "chain", beta: float | None = None):
    """One tune and what it was made of. ``variant``: "chain" (the method), "nocap" (the chain
    without the copying cap) or "random" (any chord match, no join cost, no register window)."""
    rng = np.random.default_rng(seed)
    meta = m["meta"]
    beta = meta["beta"] if beta is None else beta
    mode = 0 if spec.mode == "major" else 1
    template = m["templates"][rng.choice(len(m["templates"]), p=m["template_p"])]
    centres = m["centres"][mode]
    centre = int(rng.choice(len(centres), p=centres)) + contract.REL_LO
    lo = min(max(centre + WINDOW[0], contract.REL_LO), contract.REL_HI - (WINDOW[1] - WINDOW[0]))
    window = None if variant == "random" else (lo, lo + WINDOW[1] - WINDOW[0])
    n = spec.n_bars - 1
    cands, previous = [], None
    for b in range(n):
        at = pick_candidates(m, pools.bars[b], rng, previous, window)
        cands.append(describe(m, pools.bars[b], at))
        previous = cands[-1]["unit"]
    if variant == "random":
        picks = [int(rng.integers(len(c["unit"]))) for c in cands]
        joins = [float(join_score(m, _one(cands[b], picks[b]), _one(cands[b + 1], picks[b + 1]))[0, 0]) for b in range(n - 1)]
    else:
        cap = variant == "chain"
        unary = [
            position_score(c, int(template[b]), int(template[8 + b])) - np.array(TIER_COST)[c["tier"]]
            for b, c in enumerate(cands)
        ]
        unary[-1] = unary[-1] + cadence_score(m, spec, cands[-1])
        pair = []
        for b in range(n - 1):
            s = join_score(m, cands[b], cands[b + 1])
            if cap:  # neighbouring bars never from one source
                s[cands[b]["song"][:, None] == cands[b + 1]["song"][None, :]] = -np.inf
            pair.append(s)
        alpha = [beta * unary[0]]
        for b in range(1, n):
            alpha.append(beta * unary[b] + logsumexp(alpha[-1][:, None] + beta * pair[b - 1], axis=0))
        picks = [0] * n
        used: dict[int, int] = {}
        for b in range(n - 1, -1, -1):
            log_p = alpha[b] if b == n - 1 else alpha[b] + beta * pair[b][:, picks[b + 1]]
            if cap:  # no more than two bars of one song in a tune
                full = [s for s, c in used.items() if c >= MAX_PER_SONG]
                masked = np.where(np.isin(cands[b]["song"], full), -np.inf, log_p)
                log_p = masked if np.isfinite(masked).any() else log_p
            picks[b] = draw(rng, log_p)
            song = int(cands[b]["song"][picks[b]])
            used[song] = used.get(song, 0) + 1
        joins = [float(pair[b][picks[b], picks[b + 1]]) for b in range(n - 1)]
    tune = []
    units = []
    for b in range(n):
        u, shift = int(cands[b]["unit"][picks[b]]), int(cands[b]["shift"][picks[b]])
        units.append(u)
        for slot, p in enumerate(m["pitch"][u].tolist()):
            if p != data.NO_ONSET:
                tune.append([b * BAR + slot, spec.anchor + p + shift])
    tune.append([n * BAR, spec.cadence_pitch(tune[-1][1])])
    info = {
        "units": units,
        "songs": [int(m["song"][u]) for u in units],
        "tiers": [int(cands[b]["tier"][picks[b]]) for b in range(n)],
        "joins": joins,
        "real_joins": [bool(m["next"][units[b]] == units[b + 1]) for b in range(n - 1)],
    }
    return tune, info


def _one(c: dict, i: int) -> dict:
    return {k: v[i : i + 1] for k, v in c.items()}


def generate(m, variant: str = "chain", n: int = contract.TUNES_PER_PIECE, beta=None, seed_offset: int = 0):
    rows, infos = [], []
    for spec in contract.pieces():
        pools = PiecePools(m, spec)
        for k in range(n):
            tune, info = compose(m, spec, pools, spec.seed * 1000 + k + seed_offset, variant, beta)
            rows.append({"piece": spec.index, "k": k, "tune": tune})
            infos.append(info)
    return rows, infos


# ---------------------------------------------------------------- own checks


def run_keys(onsets, pitches, length: int = COPY) -> list[bytes]:
    """Every run of ``length`` notes as bytes: its intervals, then its onset gaps (sixteenths)."""
    p, o = np.diff(np.asarray(pitches, np.int64)), np.diff(np.asarray(onsets, np.int64))
    return [
        np.concatenate([p[i : i + length - 1], o[i : i + length - 1]]).astype(np.int8).tobytes()
        for i in range(len(p) - length + 2)
    ]


def copied_flags(tunes: list[list[list[int]]]) -> list[bool]:
    """Per tune: does some 11-note run (intervals and onset gaps) occur in a training song?
    Exact: the training runs are compared byte for byte, not by hash."""
    keys = [set(run_keys([2 * s for s, _ in t], [p for _, p in t])) for t in tunes]
    wanted = set().union(*keys) if keys else set()
    with np.load(MODEL_DIR / "runs11.npz") as z:
        table = z["runs"]
    width = table.shape[1]
    found = set()
    for start in range(0, len(table), 200_000):  # in parts: the table never becomes a Python set
        blob = table[start : start + 200_000].tobytes()
        found.update(blob[i : i + width] for i in range(0, len(blob), width) if blob[i : i + width] in wanted)
    return [bool(k & found) for k in keys]


def longest_real_stretch(info: dict) -> int:
    """Most bars in a row that are consecutive bars of one training song."""
    best = run = 1
    for real in info["real_joins"]:
        run = run + 1 if real else 1
        best = max(best, run)
    return best


def summary(m, rows, infos) -> dict:
    specs = contract.pieces()
    bad = sum(bool(contract.problems(specs[r["piece"]], r["tune"])) for r in rows)
    flags = copied_flags([r["tune"] for r in rows])
    joins = np.array([j for i in infos for j in i["joins"]])
    per_song = [max(np.bincount(np.unique(i["songs"], return_inverse=True)[1])) for i in infos]
    spans = [max(p for _, p in r["tune"]) - min(p for _, p in r["tune"]) for r in rows]
    return {
        "tunes": len(rows),
        "contract_problems": bad,
        "distinct_tunes": len({json.dumps(r["tune"]) for r in rows}),
        "copied_11_share": float(np.mean(flags)),
        "mean_join_score": float(joins[np.isfinite(joins)].mean()),
        "real_join_share": float(np.mean([j for i in infos for j in i["real_joins"]])),
        "mean_longest_real_stretch": float(np.mean([longest_real_stretch(i) for i in infos])),
        "tunes_with_3_bars_in_a_row_from_one_song": float(np.mean([longest_real_stretch(i) >= 3 for i in infos])),
        "max_bars_from_one_song": int(max(per_song)),
        "mean_notes": float(np.mean([len(r["tune"]) for r in rows])),
        "range_median_max": [float(np.median(spans)), int(max(spans))],
        "backoff_bar_share": float(np.mean([t > 0 for i in infos for t in i["tiers"]])),
    }


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="own measurements and feature samples")
    args = ap.parse_args()
    m = load_model()
    t0 = time.time()
    rows, infos = generate(m, "chain")
    contract.write_tunes(OUT_DIR / "tunes.jsonl", rows)
    seconds = time.time() - t0
    specs = contract.pieces()
    bad = [(r["piece"], r["k"], p) for r in rows if (p := contract.problems(specs[r["piece"]], r["tune"]))]
    print(len(rows), "tunes in", round(seconds, 1), "s; contract problems:", len(bad), bad[:3])
    if not args.report:
        return
    report = {"write_seconds": round(seconds, 1), "beta": m["meta"]["beta"]}
    report["pools"] = {s.index: PiecePools(m, s).tier_sizes for s in specs}
    report["chain"] = summary(m, rows, infos)
    variants = {"chain": (rows, infos)}
    for variant in ("nocap", "random"):
        variants[variant] = generate(m, variant)
        report[variant] = summary(m, *variants[variant])
    # The usual level of the copying check: real 8-bar passages of the validation songs.
    valid = data.windows("valid")["pitch"]
    some = np.random.default_rng(0).choice(len(valid), 2000, replace=False)
    real = [[[s, int(valid[i, s]) + 60] for s in range(64) if valid[i, s] != data.NO_ONSET] for i in some]
    report["validation_passages_copied_11_share"] = {
        "passages": len(real),
        "all_8_bars": float(np.mean(copied_flags(real))),
        "first_7_bars": float(np.mean(copied_flags([[n for n in t if n[0] < 7 * BAR] for t in real]))),
    }
    # A sharper chain on one piece: what the chain's best-scoring joins are.
    spec, sharp = specs[1], {}
    pools = PiecePools(m, spec)
    for variant in ("chain", "nocap"):
        made = [compose(m, spec, pools, spec.seed * 1000 + k, variant, beta=4.0) for k in range(30)]
        sharp[variant] = {
            "tunes": len(made),
            "copied_11_share": float(np.mean(copied_flags([t for t, _ in made]))),
            "real_join_share": float(np.mean([j for _, i in made for j in i["real_joins"]])),
            "mean_join_score": float(np.mean([j for _, i in made for j in i["joins"]])),
        }
    report["sharpness_4_on_piece_1"] = sharp
    # Feature samples: one piece, tune 0 of the chain and of the random variant; of the chain
    # without the cap, the tune of that piece with the longest stretch of one real song.
    from common.render import render_mp3

    piece = 1  # the piece whose chord changes every bar: every join crosses a chord change
    first = piece * contract.TUNES_PER_PIECE
    nocap_infos = variants["nocap"][1][first : first + contract.TUNES_PER_PIECE]
    longest = int(np.argmax([longest_real_stretch(i) for i in nocap_infos]))
    samples = [("chain", 0), ("random", 0), ("nocap", longest)]
    report["samples"] = []
    for i, (variant, k) in enumerate(samples, 1):
        row, info = variants[variant][0][first + k], variants[variant][1][first + k]
        render_mp3(specs[piece], row["tune"], OUT_DIR / "samples" / f"feature-{i}.mp3")
        report["samples"].append({
            "file": f"feature-{i}.mp3", "variant": variant, "piece": piece, "k": k,
            "songs": info["songs"], "real_joins": info["real_joins"],
            "longest_real_stretch": longest_real_stretch(info),
            "copied_11": copied_flags([row["tune"]])[0],
        })  # fmt: skip
    (MODEL_DIR / "generate_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
