"""Masked discrete diffusion: write tunes by iterative unmasking of the 64 eighth slots.

    python spikes/melody_algos/masked_diffusion/generate.py             # the 400 tunes (tunes.jsonl)
    python spikes/melody_algos/masked_diffusion/generate.py --compare   # samplers on validation chords
    python spikes/melody_algos/masked_diffusion/generate.py --samples   # the three feature samples

Generation starts from all MASK except the last bar, whose rhythm is clamped to the cadence shape (an
onset on slot 56, nothing after it); the model chooses the cadence pitch itself. ``CHOSEN`` is the sampler
that ``--compare`` picked on the validation passages by the model's own measures; no judge is read here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import contract, data  # noqa: E402
from train import MASK, MODELS, N_CLASSES, N_SLOTS, NO, Net, load, tempo_bucket, tokens  # noqa: E402

OUT = contract.ROOT / "out/masked_diffusion"
LAST = 56  # first slot of the last bar: the held cadence note
# The sampler used for the 400 tunes, picked by --compare (see NOTES.md).
CHOSEN = {"order": "random", "steps": 64, "temp": 0.95, "schedule": "uniform", "noise": 0.0, "refine": 0}
MAX_TRIES = 12
SAFE = (-5, 14)  # relative pitches that are readable whatever the tune's median (last-resort range)
TONES = ({0, 4, 7}, {0, 3, 7}, {0, 4, 7, 11}, {0, 3, 7, 10}, {0, 4, 7, 10}, {0, 3, 6}, {0, 5, 7}, {0, 4, 8})
assert contract.QUALITIES[:8] == ("maj", "min", "maj7", "min7", "7", "dim", "sus4", "aug"), contract.QUALITIES
SCALES = ({0, 2, 4, 5, 7, 9, 11}, {0, 2, 3, 5, 7, 8, 10})


# ---------------------------------------------------------------------------------------- sampling


def reveal_counts(n: int, steps: int, schedule: str) -> np.ndarray:
    """How many of ``n`` masked slots each step reveals: evenly, or MaskGIT's cosine (few first)."""
    s = np.arange(steps + 1) / steps
    left = n * np.cos(np.pi / 2 * s) if schedule == "cosine" else n * (1 - s)
    return -np.diff(np.round(left)).astype(int)


@torch.no_grad()
def probabilities(net: Net, x: np.ndarray, cond: dict, allowed: np.ndarray, temp: float) -> np.ndarray:
    logits = net(torch.from_numpy(x), cond["root"], cond["quality"], cond["mode"], cond["tempo"])
    logits = logits.double().numpy() / temp
    logits = np.where(allowed, logits, -np.inf)
    logits -= logits.max(-1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(-1, keepdims=True)


def draw(p: np.ndarray, u: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """One class per slot from ``p`` [B, 64, 33] by the uniform numbers ``u`` [B, 64]."""
    cand = (p.cumsum(-1) <= u[..., None]).sum(-1)
    top = N_CLASSES - 1 - np.argmax(np.broadcast_to(allowed, p.shape)[..., ::-1], -1)
    return np.minimum(cand, top)


def sample(net, cond, x0, allowed, rngs, order="random", steps=64, temp=1.0, schedule="uniform", noise=0.0,
           refine=0, alpha=(0.5, 0.05), eta=0.75) -> np.ndarray:  # fmt: skip
    """Fill the MASK slots of ``x0`` [B, 64] (the same slots in every row).

    ``order="random"``: each step reveals randomly chosen slots (the absorbing diffusion's ancestral
    sampler; with one slot per step it is exact sampling in a random order).
    ``order="confidence"``: every masked slot gets a candidate, the ones the model gave the highest
    probability are kept (MaskGIT); ``noise`` adds annealed Gumbel noise to that ranking.
    ``refine`` > 0 adds Coconet's annealed re-masking: that many rounds of hiding a random share of the
    generated slots (``alpha[0]`` falling to ``alpha[1]``) and resampling them together.
    ``allowed`` [64, 33] (or [B, 64, 33]) switches classes off per slot; row b draws from ``rngs[b]``.
    """
    x = x0.copy()
    free = x0[0] == MASK
    assert ((x0 == MASK) == free).all()
    pos = np.flatnonzero(free)
    rows = np.arange(len(x))[:, None]
    counts = reveal_counts(len(pos), min(steps, len(pos)), schedule)
    perms = np.stack([rng.permutation(pos) for rng in rngs]) if order == "random" else None
    done = 0
    for s, c in enumerate(counts):
        if c == 0:
            continue
        p = probabilities(net, x, cond, allowed, temp)
        cand = draw(p, np.stack([rng.random(N_SLOTS) for rng in rngs]), allowed)
        if order == "random":
            pick = perms[:, done : done + c]
        else:
            conf = np.log(np.take_along_axis(p, cand[..., None], -1)[..., 0] + 1e-300)
            if noise:
                conf += noise * (1 - s / len(counts)) * np.stack([rng.gumbel(size=N_SLOTS) for rng in rngs])
            conf[x != MASK] = -np.inf
            pick = np.argsort(-conf, axis=1, kind="stable")[:, :c]
        x[rows, pick] = cand[rows, pick]
        done += c
    for i in range(refine):
        a = max(alpha[1], alpha[0] - i * (alpha[0] - alpha[1]) / (eta * refine))
        again = (np.stack([rng.random(N_SLOTS) for rng in rngs]) < a) & free
        p = probabilities(net, np.where(again, MASK, x), cond, allowed, temp)
        cand = draw(p, np.stack([rng.random(N_SLOTS) for rng in rngs]), allowed)
        x = np.where(again, cand, x)
    return x


@torch.no_grad()
def model_nll(net, cond, x, free=None, draws=8, seed=5) -> np.ndarray:
    """Per row: the model's own negative log-likelihood per free slot (nats), estimated as the mean loss
    over ``draws`` random hidden sets of uniform size (the expected cost of writing the slots in a random
    order)."""
    rng = np.random.default_rng(seed)
    free = np.ones(N_SLOTS, bool) if free is None else free
    pos = np.flatnonzero(free)
    total = np.zeros(len(x))
    xt = torch.from_numpy(x)
    for d in range(draws):
        k = rng.integers(1, len(pos) + 1, len(x))
        rank = rng.random((len(x), len(pos))).argsort(1).argsort(1)
        hidden = np.zeros(x.shape, bool)
        hidden[:, pos] = rank < k[:, None]
        h = torch.from_numpy(hidden)
        for i in range(0, len(x), 512):
            sl = slice(i, i + 512)
            logits = net(torch.where(h[sl], MASK, xt[sl]), cond["root"][sl], cond["quality"][sl],
                         cond["mode"][sl], cond["tempo"][sl])  # fmt: skip
            ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), xt[sl], reduction="none")
            total[sl] += ((ce * h[sl]).sum(1) / h[sl].sum(1)).numpy()
    return total / draws


# ------------------------------------------------------------------------------------- conditions


def base_allowed(lo: int = contract.READ_LO, hi: int = contract.READ_HI) -> np.ndarray:
    """[64, 33]: relative pitches lo..hi and "no onset" everywhere."""
    allowed = np.zeros((N_SLOTS, N_CLASSES), bool)
    allowed[:, lo - contract.REL_LO : hi - contract.REL_LO + 1] = True
    allowed[:, NO] = True
    return allowed


def piece_cond(spec: contract.Spec, n: int) -> dict:
    codes = spec.bar_chord_codes()
    root = np.repeat([c[0] for c in codes], 8)
    quality = np.repeat([c[1] for c in codes], 8)
    return {
        "root": torch.from_numpy(np.tile(root, (n, 1))).long(),
        "quality": torch.from_numpy(np.tile(quality, (n, 1))).long(),
        "mode": torch.full((n,), int(spec.mode == "minor")),
        "tempo": torch.full((n,), int(tempo_bucket(spec.tempo))),
    }


def take(cond: dict, idx) -> dict:
    return {k: v[idx] for k, v in cond.items()}


def to_tune(spec: contract.Spec, row: np.ndarray) -> list[list[int]]:
    return [[int(s), int(spec.anchor + contract.REL_LO + row[s])] for s in np.flatnonzero(row != NO)]


def from_tune(spec: contract.Spec, tune) -> np.ndarray:
    row = np.full(N_SLOTS, NO, np.int64)
    for s, p in tune:
        row[s] = p - spec.anchor - contract.REL_LO
    return row


def write_rows(net, spec, x0: np.ndarray, allowed: np.ndarray, seeds: list[int], settings: dict):
    """Sample one tune per row of ``x0`` (free slots = MASK) until each passes the contract.

    A tune that fails (unreadable range or fewer than 8 notes) is drawn again from its own random stream;
    the last tries keep to the always-readable range. Returns (tunes, number of redraws)."""
    n = len(x0)
    cond = piece_cond(spec, n)
    rngs = [np.random.default_rng(s) for s in seeds]
    tunes: list = [None] * n
    todo, redraws = list(range(n)), 0
    for attempt in range(MAX_TRIES):
        ok = allowed if attempt < MAX_TRIES - 4 else allowed & base_allowed(*SAFE)
        x = sample(net, take(cond, todo), x0[todo], ok, [rngs[k] for k in todo], **settings)
        for row, k in zip(x, todo):
            tune = to_tune(spec, row)
            if not contract.problems(spec, tune):
                tunes[k] = tune
        todo = [k for k in todo if tunes[k] is None]
        redraws += len(todo)
        if not todo:
            return tunes, redraws
    raise SystemExit(f"piece {spec.index}: {len(todo)} tunes still break the contract")


def cadence_start(n: int) -> tuple[np.ndarray, np.ndarray]:
    """All MASK with the last bar's rhythm clamped: slot 56 must be an onset, 57..63 hold it."""
    x0 = np.full((n, N_SLOTS), MASK, np.int64)
    x0[:, LAST + 1 :] = NO
    allowed = base_allowed()
    allowed[LAST, NO] = False
    return x0, allowed


# ---------------------------------------------------------------------------- the model's own measures


def segment_set(x: np.ndarray, bars: int) -> set[bytes]:
    """Every bar-aligned ``bars``-bar stretch of the rows of ``x`` that holds at least 2 notes a bar."""
    out = set()
    x8 = x.astype(np.uint8)
    for b in range(0, 8 - bars + 1):
        seg = x8[:, 8 * b : 8 * (b + bars)]
        for row in seg[(seg != NO).sum(1) >= 2 * bars]:
            out.add(row.tobytes())
    return out


def match_rate(x: np.ndarray, known: set[bytes], bars: int) -> float:
    """Share of the bar-aligned ``bars``-bar stretches of ``x`` (2+ notes a bar) found in ``known``."""
    hit = total = 0
    x8 = x.astype(np.uint8)
    for b in range(0, 8 - bars + 1):
        seg = x8[:, 8 * b : 8 * (b + bars)]
        for row in seg[(seg != NO).sum(1) >= 2 * bars]:
            total += 1
            hit += row.tobytes() in known
    return hit / max(total, 1)


def statistics(x: np.ndarray, root: np.ndarray, quality: np.ndarray, mode: np.ndarray, known2: set) -> dict:
    """Descriptive numbers of token rows [N, 64] with their chord streams."""
    on = x != NO
    bars = on.reshape(len(x), 8, 8)
    per_bar = np.bincount(bars.sum(2).ravel(), minlength=9) / bars[:, :, 0].size
    profile = bars.mean((0, 1))
    rel = x + contract.REL_LO
    pc = np.where(on, rel % 12, -1)
    intervals = np.zeros(25)
    for row, o in zip(rel, on):
        intervals += np.bincount(np.clip(np.diff(row[o]), -12, 12) + 12, minlength=25)
    pcs = [np.bincount(pc[mode == m][on[mode == m]], minlength=12) for m in (0, 1)]
    chord = np.zeros((12, len(contract.QUALITIES), 12), bool)
    for q, tones in enumerate(TONES):
        for r in range(12):
            chord[r, q, [(r + t) % 12 for t in tones]] = True
    known_chord = on & (quality < 8)
    in_chord = chord[root[known_chord], quality[known_chord], pc[known_chord]].mean()
    scale = np.zeros((2, 12), bool)
    for m in (0, 1):
        scale[m, list(SCALES[m])] = True
    in_scale = scale[np.broadcast_to(mode[:, None], x.shape)[on], pc[on]].mean()
    tok = x.reshape(len(x), 8, 8)
    rhythm, content = [], []
    for dist in (1, 2, 4):
        a, b = bars[:, :-dist], bars[:, dist:]
        both = (a.sum(2) >= 2) & (b.sum(2) >= 2)
        rhythm.append(((a == b).all(2) & both).sum() / max(both.sum(), 1))
        content.append(((tok[:, :-dist] == tok[:, dist:]).all(2) & both).sum() / max(both.sum(), 1))
    return {
        "notes": float(on.sum(1).mean()), "per_bar": per_bar, "profile": profile,
        "intervals": intervals / max(intervals.sum(), 1),
        "pcs": [h / max(h.sum(), 1) for h in pcs], "pcs_weight": [float((mode == m).mean()) for m in (0, 1)],
        "in_chord": float(in_chord), "in_scale": float(in_scale),
        "rhythm_repeat": float(np.mean(rhythm)), "content_repeat": float(np.mean(content)),
        "rhythm_repeat_by_distance": [float(v) for v in rhythm],
        "content_repeat_by_distance": [float(v) for v in content],
        "train_2bar": match_rate(x, known2, 2),
        "step_share": float(intervals[10:15].sum() / max(intervals.sum(), 1)),
    }  # fmt: skip


def distance(a: dict, b: dict) -> tuple[float, dict]:
    """Mean of nine gaps between two sets of statistics, each a share between 0 and 1."""
    tv = lambda p, q: 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())  # noqa: E731
    parts = {
        "per_bar": tv(a["per_bar"], b["per_bar"]),
        "profile": float(np.abs(a["profile"] - b["profile"]).mean()),
        "intervals": tv(a["intervals"], b["intervals"]),
        "pcs": sum(w * tv(p, q) for w, p, q in zip(a["pcs_weight"], a["pcs"], b["pcs"])),
        "in_chord": abs(a["in_chord"] - b["in_chord"]),
        "in_scale": abs(a["in_scale"] - b["in_scale"]),
        "rhythm_repeat": abs(a["rhythm_repeat"] - b["rhythm_repeat"]),
        "content_repeat": abs(a["content_repeat"] - b["content_repeat"]),
        "train_2bar": abs(a["train_2bar"] - b["train_2bar"]),
    }
    return float(np.mean(list(parts.values()))), parts


def window_cond(w: dict, idx: np.ndarray) -> dict:
    return {
        "root": torch.from_numpy(w["root"][idx].astype(np.int64)),
        "quality": torch.from_numpy(w["quality"][idx].astype(np.int64)),
        "mode": torch.from_numpy(w["mode"][idx].astype(np.int64)),
        "tempo": torch.from_numpy(tempo_bucket(w["tempo"][idx]).astype(np.int64)),
    }


GRID = [
    ("random", {"order": "random", "steps": 4}),
    ("random", {"order": "random", "steps": 8}),
    ("random", {"order": "random", "steps": 16}),
    ("random", {"order": "random", "steps": 32}),
    ("random", {"order": "random", "steps": 64}),
    ("confidence", {"order": "confidence", "steps": 8}),
    ("confidence", {"order": "confidence", "steps": 16}),
    ("confidence", {"order": "confidence", "steps": 32}),
    ("confidence", {"order": "confidence", "steps": 64}),
    ("confidence+noise", {"order": "confidence", "steps": 16, "noise": 2.0}),
    ("confidence+noise", {"order": "confidence", "steps": 64, "noise": 2.0}),
    ("confidence cosine", {"order": "confidence", "steps": 16, "schedule": "cosine"}),
    ("random+refine", {"order": "random", "steps": 16, "refine": 48}),
    ("random+refine", {"order": "random", "steps": 64, "refine": 64}),
    ("random t0.9", {"order": "random", "steps": 64, "temp": 0.9}),
    ("confidence t0.9", {"order": "confidence", "steps": 64, "temp": 0.9}),
    # added after the first run: temperatures between 0.9 and 1, and MaskGIT's own noise level (4.5)
    ("random t0.95", {"order": "random", "steps": 64, "temp": 0.95}),
    ("random t0.95", {"order": "random", "steps": 32, "temp": 0.95}),
    ("random t0.9", {"order": "random", "steps": 32, "temp": 0.9}),
    ("confidence+noise4.5", {"order": "confidence", "steps": 16, "noise": 4.5}),
    ("confidence+noise4.5", {"order": "confidence", "steps": 64, "noise": 4.5}),
]


def compare(net: Net, n: int) -> None:
    """Each sampler writes one free 8-bar passage (no cadence clamp) over the chords, mode and tempo of
    ``n`` validation passages; its passages are compared with those real passages by statistics and by
    the model's own likelihood. A second set of real passages gives the gap two real sets show."""
    valid, train = data.windows("valid"), data.windows("train")
    known2 = segment_set(tokens(train["pitch"]), 2)
    rng = np.random.default_rng(20261227)
    idx = rng.permutation(len(valid["pitch"]))
    a, b = np.sort(idx[:n]), np.sort(idx[n : 2 * n])
    cond = window_cond(valid, a)
    stats = lambda x, i: statistics(x, valid["root"][i].astype(int), valid["quality"][i].astype(int),  # noqa: E731
                                    valid["mode"][i].astype(int), known2)  # fmt: skip
    real = tokens(valid["pitch"][a])
    real_stats = stats(real, a)
    real_nll = float(model_nll(net, cond, real).mean())
    floor, _ = distance(stats(tokens(valid["pitch"][b]), b), real_stats)
    keys = ("notes", "in_chord", "in_scale", "rhythm_repeat", "content_repeat", "train_2bar", "step_share")
    head = f"{'sampler':18s} steps  dist   nll  " + " ".join(f"{k[:9]:>9s}" for k in keys) + "  uniq  secs"
    print(head, flush=True)
    line = lambda name, steps, d, nll, st, uniq, secs: print(  # noqa: E731
        f"{name:18s} {steps:5} {d:.4f} {nll:.3f}  " + " ".join(f"{st[k]:9.3f}" for k in keys) + f"  {uniq:4d} {secs:5.1f}",
        flush=True,
    )  # fmt: skip
    line("real passages", "-", 0.0, real_nll, real_stats, len({r.tobytes() for r in real}), 0.0)
    print(f"{'other real set':18s}     - {floor:.4f}", flush=True)
    x0 = np.full((n, N_SLOTS), MASK, np.int64)
    allowed = np.ones((N_SLOTS, N_CLASSES), bool)
    rows = []
    for name, settings in GRID:
        full = {**CHOSEN, "refine": 0, **settings}
        t0 = time.time()
        x = sample(net, cond, x0, allowed, [np.random.default_rng(1000 + i) for i in range(n)], **full)
        secs = time.time() - t0
        st = stats(x, a)
        d, parts = distance(st, real_stats)
        nll = float(model_nll(net, cond, x).mean())
        uniq = len({r.tobytes() for r in x})
        line(name, full["steps"], d, nll, st, uniq, secs)
        rows.append({"name": name, "settings": full, "distance": d, "parts": parts, "nll": nll, "unique": uniq,
                     "seconds": secs, **{k: st[k] for k in keys},
                     "rhythm_repeat_by_distance": st["rhythm_repeat_by_distance"]})  # fmt: skip
    report = {"n": n, "real_nll": real_nll, "floor": floor, "real": {k: real_stats[k] for k in keys},
              "real_rhythm_repeat_by_distance": real_stats["rhythm_repeat_by_distance"], "rows": rows}  # fmt: skip
    (MODELS / "compare.json").write_text(json.dumps(report, indent=1))
    best = min(rows, key=lambda r: r["distance"])
    print(f"smallest distance: {best['name']} steps {best['settings']['steps']} ({best['distance']:.4f}); "
          f"two real sets differ by {floor:.4f}", flush=True)  # fmt: skip
    # the rule: among samplers no further from the real passages than the best plus the gap two real sets
    # show, the one whose passages the model finds as likely as real ones; then the fewest steps
    near = [r for r in rows if r["distance"] <= best["distance"] + floor]
    pick = min(near, key=lambda r: (round(abs(r["nll"] - real_nll), 3), r["settings"]["steps"]))
    print(f"picked: {pick['name']} {pick['settings']} (distance {pick['distance']:.4f}, nll {pick['nll']:.3f} "
          f"against {real_nll:.3f} for real passages)", flush=True)  # fmt: skip
    report["picked"] = pick["settings"]
    (MODELS / "compare.json").write_text(json.dumps(report, indent=1))


# ------------------------------------------------------------------------------------------ outputs


def write_tunes(net: Net, n: int) -> None:
    t0 = time.time()
    rows, redraws = [], {}
    for spec in contract.pieces():
        x0, allowed = cadence_start(n)
        seeds = [spec.seed * 1000 + k for k in range(n)]
        tunes, redraws[spec.index] = write_rows(net, spec, x0, allowed, seeds, CHOSEN)
        rows += [{"piece": spec.index, "k": k, "tune": tune} for k, tune in enumerate(tunes)]
    contract.write_tunes(OUT / "tunes.jsonl", rows)
    secs = time.time() - t0
    print(f"{len(rows)} tunes in {secs:.1f}s; redraws per piece {redraws}", flush=True)
    own_report(net, rows, secs, redraws)


def own_report(net: Net, rows: list[dict], secs: float, redraws: dict) -> None:
    """The finished tunes described by the model's own measures (no judge)."""
    train = data.windows("train")
    train_tok = tokens(train["pitch"])
    known2, known4 = segment_set(train_tok, 2), segment_set(train_tok, 4)
    specs = contract.pieces()
    free = np.arange(N_SLOTS) <= LAST
    report = {"seconds": secs, "redraws": redraws, "pieces": []}
    bad = sum(bool(contract.problems(specs[r["piece"]], r["tune"])) for r in rows)
    for spec in specs:
        mine = [r for r in rows if r["piece"] == spec.index]
        x = np.stack([from_tune(spec, r["tune"]) for r in mine])
        cond = piece_cond(spec, len(x))
        st = statistics(x, cond["root"].numpy(), cond["quality"].numpy(), cond["mode"].numpy(), known2)
        nll = model_nll(net, cond, x, free)
        want = spec.cadence_pitch(spec.anchor) % 12
        report["pieces"].append({
            "piece": spec.index, "unique": len({r.tobytes() for r in x}), "notes": st["notes"],
            "notes_min": int((x != NO).sum(1).min()), "in_chord": st["in_chord"], "in_scale": st["in_scale"],
            "rhythm_repeat": st["rhythm_repeat"], "content_repeat": st["content_repeat"],
            "train_2bar": st["train_2bar"], "train_4bar": match_rate(x[:, :LAST], known4, 4),
            "nll": float(nll.mean()),
            "cadence_as_composer": float(np.mean([(r["tune"][-1][1] % 12) == want for r in mine])),
            "cadence_in_chord": float(np.mean([(r["tune"][-1][1] % 12) in spec.bar_chord_pcs()[-1] for r in mine])),
        })  # fmt: skip
    report["broken"] = bad
    (OUT / "own_stats.json").write_text(json.dumps(report, indent=1))
    keys = list(report["pieces"][0])
    print(" ".join(f"{k[:10]:>10s}" for k in keys))
    for row in report["pieces"]:
        print(" ".join(f"{row[k]:10.3f}" if isinstance(row[k], float) else f"{row[k]:10d}" for k in keys))
    print(f"tunes that break the contract: {bad}", flush=True)


RHYTHM = ((0, 3, 4, 6, 7), (0, 2, 4))  # feature 3: a hand-written two-bar rhythm, bars 1-7 alternate A B


def feature_samples(net: Net, piece: int) -> None:
    from common.render import render_mp3

    spec = contract.pieces()[piece]
    rows = [r for r in contract.read_tunes(OUT / "tunes.jsonl") if r["piece"] == piece]
    x = np.stack([from_tune(spec, r["tune"]) for r in rows])
    # 1: the tune the model itself finds most likely, among those at least as busy as the piece's median
    nll = model_nll(net, piece_cond(spec, len(x)), x, np.arange(N_SLOTS) <= LAST, draws=32)
    count = (x != NO).sum(1)
    k = min((i for i in range(len(x)) if count[i] >= np.median(count)), key=lambda i: nll[i])
    first = rows[k]["tune"]
    # 2: bars 1-2 and 5-6 of that tune kept, bars 3, 4, 7 and the cadence note written again
    x0, allowed = cadence_start(1)
    keep = np.r_[0:16, 32:48]
    x0[0, keep] = x[k, keep]
    second, _ = write_rows(net, spec, x0, allowed, [spec.seed * 1000 + 500 + k], CHOSEN)
    # 3: the rhythm fixed by hand, only the pitches written
    x0, allowed = cadence_start(1)
    onsets = [8 * b + s for b in range(7) for s in RHYTHM[b % 2]]
    x0[0, :LAST] = NO
    x0[0, onsets] = MASK
    allowed[onsets, NO] = False
    third, _ = write_rows(net, spec, x0, allowed, [spec.seed * 1000 + 900], CHOSEN)
    out = {"piece": piece, "k": k, "nll_rank": int(np.argsort(np.argsort(nll))[k]), "tunes": [first, second[0], third[0]]}
    for i, tune in enumerate(out["tunes"], 1):
        assert not contract.problems(spec, tune)
        render_mp3(spec, tune, OUT / f"samples/feature-{i}.mp3")
    (OUT / "samples/features.json").write_text(json.dumps(out))
    changed = [s for s in range(N_SLOTS) if from_tune(spec, first)[s] != from_tune(spec, second[0])[s]]
    print(f"piece {piece} tune {k} (model nll {nll[k]:.3f}, piece mean {nll.mean():.3f})")
    print("feature 1", first)
    print("feature 2", second[0], "slots changed:", changed)
    print("feature 3", third[0], flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=contract.TUNES_PER_PIECE)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--compare-n", type=int, default=512)
    p.add_argument("--samples", action="store_true")
    p.add_argument("--piece", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(4)
    net = load("model", "cpu")
    if args.compare:
        compare(net, args.compare_n)
    elif args.samples:
        feature_samples(net, args.piece)
    else:
        write_tunes(net, args.n)


if __name__ == "__main__":
    main()
