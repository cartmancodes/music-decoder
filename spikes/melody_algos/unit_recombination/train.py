"""Build the unit library and the join statistics of unit recombination.

    python spikes/melody_algos/unit_recombination/train.py

Writes, under ``ROOT/models/unit_recombination``: ``units.npz`` (every bar of the training
passages with its chord, mode, phrase position and seam features; the likelihood-ratio tables of
real bar joins; the fitted weights; the chain's sharpness), ``runs11.npz`` (every 11-note run of
the training songs, for the builder's own copying check) and ``train_report.json`` (the method's
own validation numbers).
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")  # the contract's limit of 4 CPU threads

import numpy as np  # noqa: E402
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import contract, data  # noqa: E402

import generate as g  # noqa: E402

SMOOTH = 50.0  # pseudo-counts shared between the real and the chance table
SHUFFLES = 5
N_CAND = 50  # the true next bar against 49 chord-matched others
FIT_JOINS = 30_000
BETAS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
CAL_TUNES = 6  # per piece and sharpness, with seeds the 400 tunes do not use


def build_units(w: dict) -> dict:
    """One unit per distinct (song, bar) of the passages that holds at least one onset."""
    n = len(w["pitch"])
    song = np.repeat(w["song"].astype(np.int64), 8)
    bar = (w["bar"].astype(np.int64)[:, None] + np.arange(8)[None]).ravel()
    key, first_row = np.unique(song * 100_000 + bar, return_index=True)
    pitch = w["pitch"].reshape(n * 8, 8)[first_row]
    on = pitch != data.NO_ONSET
    keep = on.any(1)
    key, first_row, pitch, on = key[keep], first_row[keep], pitch[keep], on[keep]
    code = (w["root"].astype(int) * 16 + w["quality"]).reshape(n * 8, 8)[first_row]
    votes = (code[:, :, None] == code[:, None, :]).sum(2)
    chord = code[np.arange(len(code)), votes.argmax(1)]  # the chord that covers most of the bar
    head = on.argmax(1)
    last_slot = 7 - on[:, ::-1].argmax(1)
    rows = np.arange(len(pitch))
    masked = np.where(on, pitch.astype(int), 0)
    nxt = np.full(len(key), -1, np.int32)
    follows = np.flatnonzero(key[1:] == key[:-1] + 1)
    nxt[follows] = follows + 1
    per_bar = lambda name: w[name].reshape(n * 8, 8)[first_row, 0]  # noqa: E731
    return {
        "pitch": pitch, "song": (key // 100_000).astype(np.int32), "bar": (key % 100_000).astype(np.int32),
        "mode": np.repeat(w["mode"], 8)[first_row], "root": (chord // 16).astype(np.int8),
        "quality": (chord % 16).astype(np.int8), "pure": (votes.max(1) == 8),
        "since": per_bar("since"), "until": per_bar("until"), "restate": per_bar("restate"),
        "first": pitch[rows, head], "last": pitch[rows, last_slot],
        "head": head.astype(np.int8), "tail": (8 - last_slot).astype(np.int8),
        "n": on.sum(1).astype(np.int8), "rhy": np.packbits(on, axis=1)[:, 0],
        "mean": (masked.sum(1) / on.sum(1)).astype(np.float32),
        "lo": np.where(on, pitch, 127).min(1).astype(np.int8), "hi": np.where(on, pitch, -127).max(1).astype(np.int8),
        "next": nxt,
    }  # fmt: skip


def chord_groups(u: dict) -> np.ndarray:
    return u["mode"].astype(int) * 1000 + u["root"].astype(int) * 40 + u["quality"] * 2 + u["pure"]


def shuffled_within(groups: np.ndarray, idx: np.ndarray, rng) -> np.ndarray:
    """``idx`` permuted among the entries whose unit has the same chord group."""
    order = np.lexsort((rng.random(len(idx)), groups[idx]))
    out = np.empty_like(idx)
    out[np.argsort(groups[idx], kind="stable")] = idx[order]
    return out


def seam_cells(u: dict, a: np.ndarray, b: np.ndarray):
    d = np.clip(u["first"][b].astype(int) - u["last"][a], -g.DMAX, g.DMAX) + g.DMAX
    r = np.clip(np.rint(u["mean"][b] - u["mean"][a]).astype(int), -g.RMAX, g.RMAX) + g.RMAX
    return {
        "lr_seam": ((2 * g.DMAX + 1, 8, 8), (d, u["tail"][a] - 1, u["head"][b])),
        "lr_dens": ((8, 8), (u["n"][a] - 1, u["n"][b] - 1)),
        "lr_same": ((2,), ((u["rhy"][a] == u["rhy"][b]).astype(int),)),
        "lr_reg": ((2 * g.RMAX + 1,), (r,)),
    }


def ratio_tables(u: dict, rng) -> tuple[dict, int]:
    """log P(cell | real join) - log P(cell | chance pairing of chord-matched bars)."""
    a = np.flatnonzero(u["next"] >= 0)
    b = u["next"][a]
    groups = chord_groups(u)
    real = {k: np.zeros(shape) for k, (shape, _) in seam_cells(u, a, b).items()}
    chance = {k: np.zeros_like(v) for k, v in real.items()}
    for k, (_, cell) in seam_cells(u, a, b).items():
        np.add.at(real[k], cell, 1.0)
    for _ in range(SHUFFLES):
        for k, (_, cell) in seam_cells(u, a, shuffled_within(groups, b, rng)).items():
            np.add.at(chance[k], cell, 1.0 / SHUFFLES)
    out = {}
    for k in real:
        prior = (real[k] + chance[k]) / (real[k].sum() + chance[k].sum())
        p = (real[k] + SMOOTH * prior + 1e-9) / (real[k].sum() + SMOOTH)
        q = (chance[k] + SMOOTH * prior + 1e-9) / (chance[k].sum() + SMOOTH)
        out[k] = np.clip(np.log(p) - np.log(q), -6, 6).astype(np.float32)
    return out, len(a)


def ranking_set(u: dict, tables: dict, rng, limit: int | None) -> np.ndarray:
    """Features [joins, N_CAND, 4] of real joins: column 0 the true next bar, the rest other
    bars of the same chord group (mode, chord, whole-bar chord or not)."""
    a = np.flatnonzero(u["next"] >= 0)
    groups = chord_groups(u)
    members: dict[int, np.ndarray] = {}
    order = np.argsort(groups, kind="stable")
    bounds = np.flatnonzero(np.diff(groups[order])) + 1
    for part in np.split(order, bounds):
        members[int(groups[part[0]])] = part
    a = a[[len(members[int(groups[u["next"][i]])]) >= N_CAND for i in a]]
    if limit is not None and len(a) > limit:
        a = np.sort(rng.choice(a, limit, replace=False))
    m = {**u, **tables}
    feats = np.zeros((len(a), N_CAND, 4), np.float32)
    for row, i in enumerate(a):
        true = int(u["next"][i])
        pool = members[int(groups[true])]
        others = rng.choice(pool, N_CAND, replace=False)
        others = others[others != true][: N_CAND - 1]
        cand = np.concatenate([[true], others])
        one = {k: u[k][i : i + 1] for k in ("last", "tail", "n", "rhy", "mean")}
        many = {k: u[k][cand] for k in ("first", "head", "n", "rhy", "mean")}
        feats[row] = g.join_features(m, one, many)[:, 0, :].T
    return feats


def fit_weights(feats: np.ndarray, use: list[int]) -> np.ndarray:
    """Conditional logit: the true next bar against the others, on the features in ``use``."""
    x = feats[:, :, use].astype(np.float64)

    def loss(w):
        s = x @ w
        s = s - s.max(1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(1, keepdims=True)
        grad = -(x[:, 0, :] - (p[:, :, None] * x).sum(1)).mean(0)
        return -np.log(p[:, 0]).mean(), grad

    w = minimize(loss, np.ones(len(use)), jac=True, method="L-BFGS-B").x
    full = np.zeros(feats.shape[2])
    full[use] = w
    return full


def ranking_numbers(feats: np.ndarray, w: np.ndarray) -> dict:
    s = feats.astype(np.float64) @ w
    rank = (s[:, 1:] > s[:, :1]).sum(1) + 0.5 * (s[:, 1:] == s[:, :1]).sum(1)
    logp = s[:, 0] - g.logsumexp(s, axis=1)
    return {
        "top1": float((rank < 1).mean()), "top5": float((rank < 5).mean()),
        "mean_rank": float(rank.mean() + 1), "loss_nats": float(-logp.mean()),
        "true_join_mean_score": float(s[:, 0].mean()), "other_join_mean_score": float(s[:, 1:].mean()),
    }  # fmt: skip


def training_runs() -> np.ndarray:
    """Every distinct 11-note run of the training songs as [runs, 20] int8 (10 intervals, 10
    onset gaps in sixteenths). Runs with a gap outside 1..127 are left out: no tune of 64
    eighths can hold one. The songs are read one at a time from the exported file."""
    from numpy.lib.stride_tricks import sliding_window_view

    parts = []
    with (data.DATA / "songs_train.jsonl").open() as fh:
        for line in fh:
            notes = np.array(json.loads(line)["notes"], np.int64).reshape(-1, 3)
            if len(notes) < g.COPY:
                continue
            gaps, steps = np.diff(notes[:, 0]), np.diff(notes[:, 2])
            rows = np.concatenate([sliding_window_view(steps, g.COPY - 1), sliding_window_view(gaps, g.COPY - 1)], axis=1)
            ok = ((rows[:, g.COPY - 1 :] >= 1) & (rows[:, g.COPY - 1 :] <= 127)).all(1)
            parts.append(rows[ok].astype(np.int8))
    return np.unique(np.concatenate(parts), axis=0)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261227)
    report: dict = {}
    w = data.windows("train")
    units = build_units(w)
    report["units"] = int(len(units["song"]))
    report["songs"] = int(len(np.unique(units["song"])))
    report["single_chord_units"] = int(units["pure"].sum())
    tables, n_joins = ratio_tables(units, rng)
    report["real_joins_train"] = int(n_joins)

    # Phrase-position templates: passages whose eighth bar ends a phrase, as the test pieces do.
    since = w["since"].reshape(-1, 8, 8)[:, :, 0].astype(int)
    until = w["until"].reshape(-1, 8, 8)[:, :, 0].astype(int)
    ok = (until[:, 7] == 0) & (since != g.UNKNOWN).all(1) & (until != g.UNKNOWN).all(1)
    templates, counts = np.unique(np.concatenate([since[ok], until[ok]], 1), axis=0, return_counts=True)
    top = np.argsort(-counts)[:40]
    report["templates"] = {"passages": int(ok.sum()), "kept": int(counts[top].sum()), "most_common_share": float(counts.max() / counts[top].sum())}
    # Register centres of real passages, per mode.
    on = w["pitch"] != data.NO_ONSET
    centre = (np.where(on, w["pitch"], 127).min(1).astype(int) + np.where(on, w["pitch"], -127).max(1)) // 2
    centres = np.stack([
        np.bincount(centre[w["mode"] == mode] - contract.REL_LO, minlength=contract.REL_HI - contract.REL_LO + 1)
        for mode in (0, 1)
    ]).astype(np.float64)  # fmt: skip
    centres /= centres.sum(1, keepdims=True)
    del w, on

    # Weights of the four join terms: the true next bar among 50, train joins; checked on validation.
    fit = ranking_set(units, tables, rng, FIT_JOINS)
    valid_units = build_units(data.windows("valid"))
    valid = ranking_set(valid_units, tables, rng, None)
    report["validation_joins"] = int(len(valid))
    names = ["seam interval and rhythm", "densities", "same rhythm", "register step"]
    report["ranking_validation"] = {"chance": {"top1": 1 / N_CAND, "top5": 5 / N_CAND, "loss_nats": float(np.log(N_CAND))}}
    for label, use in (("seam only", [0]), ("seam + rhythm", [0, 1, 2]), ("all four", [0, 1, 2, 3])):
        weights = fit_weights(fit, use)
        report["ranking_validation"][label] = {"weights": dict(zip(names, weights.round(3).tolist())), **ranking_numbers(valid, weights)}
    report["ranking_validation"]["all four, weights 1 (not fitted)"] = ranking_numbers(valid, np.ones(4))
    real_mean = report["ranking_validation"]["all four"]["true_join_mean_score"]
    del fit, valid, valid_units

    model = {**units, **tables, "weights": weights.astype(np.float32), "templates": templates[top],
             "template_p": counts[top] / counts[top].sum(), "centres": centres}  # fmt: skip
    # Sharpness of the chain: the lowest at which its joins score, on average, as real joins do.
    model["meta"] = {"beta": 1.0}
    report["sharpness"] = {"real_validation_join_mean_score": real_mean, "by_beta": {}}
    beta = BETAS[-1]
    for b in BETAS:
        _, infos = g.generate(model, "chain", n=CAL_TUNES, beta=b, seed_offset=500)
        mean = float(np.mean([j for i in infos for j in i["joins"]]))
        report["sharpness"]["by_beta"][str(b)] = mean
        if mean >= real_mean:
            beta = b
            break
    report["sharpness"]["chosen"] = beta
    model["meta"] = np.array(json.dumps({"beta": beta, "weights": dict(zip(names, weights.tolist()))}))
    g.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(g.MODEL_DIR / "units.npz", **model)
    report["model_seconds"] = round(time.time() - t0, 1)

    t1 = time.time()
    runs = training_runs()
    np.savez_compressed(g.MODEL_DIR / "runs11.npz", runs=runs)
    report["copy_check"] = {"distinct_11_note_runs": int(len(runs)), "seconds": round(time.time() - t1, 1)}
    report["total_seconds"] = round(time.time() - t0, 1)
    report["peak_memory_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)
    report["files_mb"] = {p.name: round(p.stat().st_size / 2**20, 2) for p in sorted(g.MODEL_DIR.glob("*.npz"))}
    (g.MODEL_DIR / "train_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
