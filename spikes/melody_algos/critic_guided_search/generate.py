"""critic_guided_search: Monte Carlo tree search over a count-based base model, the value given by a
learned real-versus-sample critic (after Ferreira et al. 2022).

    python spikes/melody_algos/critic_guided_search/generate.py             # the 400 tunes
    python spikes/melody_algos/critic_guided_search/generate.py samples     # the three feature samples
    python spikes/melody_algos/critic_guided_search/generate.py measure     # own measurements (JSON)
    python spikes/melody_algos/critic_guided_search/generate.py tune        # the settings grid (JSON)

For every eighth slot of the first seven bars a tree is searched with PUCT. The base model's
distribution is the prior. A simulation walks down to a prefix not yet opened and opens it: one
critic call gives, for every token the base model allows next, the logit that the prefix with that
token is a real passage; the opened prefix's value is the prior-weighted mean of those logits (an
exact one-slot look-ahead in place of a sampled rollout: the critic is trained on every prefix
length, so it values partial tunes directly). The slot's token is drawn from the root's visit
counts. The 50 tunes of a piece are 50 independent searches (seed ``spec.seed * 1000 + k``) run
side by side so that the critic is called in batches.

The project's judge is not read here: only ``common.contract``, ``common.data`` and this folder's
own models (``train.py``).
"""

from __future__ import annotations

import json
import os
import math
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy's small products: one thread, no spinning

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import contract, data  # noqa: E402
from train import AGE, ALGO, LO, MODELS, V, Base, prepare  # noqa: E402

OUT = contract.ROOT / "out" / ALGO
BODY = 56  # slots the search writes: seven bars; the eighth bar is the held cadence note
SIMS = 64  # simulations per slot
C_PUCT = 1.5
TAU = 1.0  # the slot's token is drawn with probability ~ visits ** (1 / TAU)
TOP_P = 0.95  # nucleus over the pitches of the base model (the search's prior)
RUN = 11  # a run of this many notes that occurs in a training song may not be written
CHORD_PCS = [(0, 4, 7), (0, 3, 7), (0, 4, 7, 11), (0, 3, 7, 10), (0, 4, 7, 10), (0, 3, 6), (0, 5, 7), (0, 4, 8)]


# ----------------------------------------------------------------------------- the piece's models


_BLOCKS: dict[tuple, np.ndarray] = {}


def policy_table(base: Base, mode: int, root: np.ndarray, qual: np.ndarray, top_p: float) -> list[np.ndarray]:
    """The base model over this piece's chords: per slot an array [age, p1, p2, token]. In each
    distribution the pitches are cut to the smallest set holding ``top_p`` of the onset
    probability and rescaled to that probability; "no onset" is untouched (a plain nucleus over
    all tokens thins the tune, because an onset's probability is spread over many pitches).
    Slots (and pieces) with the same mode, chord and bar position share one array."""
    age, p1, p2 = (x.ravel() for x in np.meshgrid(np.arange(AGE), np.arange(V), np.arange(V), indexing="ij"))
    n = len(age)
    table = []
    for t in range(BODY):
        key = (mode, int(root[t]), int(qual[t]), t % 8, top_p)
        if key not in _BLOCKS:
            p = base.probs(np.full(n, mode), np.full(n, root[t]), np.full(n, qual[t]), np.full(n, t % 8), age, p1, p2)
            if top_p < 1:  # "no onset" keeps its probability; the pitches are cut to their nucleus
                q = p[:, 1:]
                order = np.argsort(-q, axis=1, kind="stable")
                ranked = np.take_along_axis(q, order, 1)
                keep = ranked.cumsum(1) - ranked < top_p * q.sum(1, keepdims=True)
                cut = np.zeros_like(q)
                np.put_along_axis(cut, order, ranked * keep, 1)
                p[:, 1:] = cut * (q.sum(1, keepdims=True) / cut.sum(1, keepdims=True))
            _BLOCKS[key] = (p / p.sum(1, keepdims=True)).astype(np.float32).reshape(AGE, V, V, V)
        table.append(_BLOCKS[key])
    return table


class StepCritic:
    """The trained critic's one-slot step for the search: the GRU arithmetic written out, on the
    CPU with one thread (the same numbers on every run), numpy arrays in and out."""

    def __init__(self, path: Path):
        import torch

        torch.set_num_threads(1)
        self.torch = torch
        self.w = torch.load(path, map_location="cpu")
        self.layers = sum(k.startswith("gru.weight_ih") for k in self.w)
        self.hidden = self.w["gru.weight_hh_l0"].shape[1]

    def for_piece(self, mode: int, root: np.ndarray, qual: np.ndarray) -> None:
        """Precompute the first layer's input term for every (slot, token) of this piece."""
        torch, w = self.torch, self.w
        tok = torch.arange(V)
        gi = []
        for t in range(len(root)):
            deg = torch.where(tok > 0, (tok - 1 + LO - int(root[t])) % 12, 12)
            x = torch.cat(
                [
                    w["tok.weight"],
                    w["deg.weight"][deg],
                    w["root.weight"][int(root[t])].expand(V, -1),
                    w["qual.weight"][int(qual[t])].expand(V, -1),
                    w["pos.weight"][t % 8].expand(V, -1),
                    w["mode.weight"][mode].expand(V, -1),
                ],
                dim=1,
            )
            gi.append(torch.addmm(w["gru.bias_ih_l0"], x, w["gru.weight_ih_l0"].T))
        self.gi0 = torch.stack(gi)  # [slot, token, 3 * hidden]

    def step(self, slot: np.ndarray, tok: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """slot, tok [B]; h [layers, B, hidden] -> (logit that the prefix is real [B], new h)."""
        torch, w, H = self.torch, self.w, self.hidden
        h = torch.from_numpy(np.ascontiguousarray(h))
        out = []
        x = None
        for k in range(self.layers):
            if k == 0:
                gi = self.gi0[torch.from_numpy(np.asarray(slot, np.int64)), torch.from_numpy(np.asarray(tok, np.int64))]
            else:
                gi = torch.addmm(w[f"gru.bias_ih_l{k}"], x, w[f"gru.weight_ih_l{k}"].T)
            gh = torch.addmm(w[f"gru.bias_hh_l{k}"], h[k], w[f"gru.weight_hh_l{k}"].T)
            r = torch.sigmoid(gi[:, :H] + gh[:, :H])
            z = torch.sigmoid(gi[:, H : 2 * H] + gh[:, H : 2 * H])
            x = (1 - z) * torch.tanh(gi[:, 2 * H :] + r * gh[:, 2 * H :]) + z * h[k]
            out.append(x)
        hid = torch.relu(torch.addmm(w["head.0.bias"], x, w["head.0.weight"].T))
        return torch.addmm(w["head.2.bias"], hid, w["head.2.weight"].T)[:, 0].numpy(), torch.stack(out).numpy()

    def score(self, tok: np.ndarray) -> np.ndarray:
        """Logit per slot [N, slots] of whole token rows over this piece's chords."""
        h = np.zeros((self.layers, len(tok), self.hidden), np.float32)
        out = np.zeros(tok.shape, np.float32)
        for t in range(tok.shape[1]):
            out[:, t], h = self.step(np.full(len(tok), t), tok[:, t], h)
        return out


# ----------------------------------------------------------------------------- copy guard


def _run_hashes(onsets: np.ndarray, pitches: np.ndarray, length: int) -> np.ndarray:
    """One 64-bit hash per run of ``length`` notes over its intervals and onset gaps (sixteenths)."""
    if len(pitches) < length:
        return np.zeros(0, np.uint64)
    weights = np.random.default_rng(20261227).integers(1, 2**63, 2 * (length - 1), dtype=np.uint64) | np.uint64(1)
    view = np.lib.stride_tricks.sliding_window_view
    runs = np.concatenate([view(np.diff(pitches), length - 1), view(np.diff(onsets), length - 1)], axis=1)
    with np.errstate(over="ignore"):
        return (runs.astype(np.int64).astype(np.uint64) * weights).sum(1, dtype=np.uint64)


def training_runs() -> np.ndarray:
    """Sorted hashes of every 11-note run of the training songs (built once from
    ``data.songs("train")``; this folder's own table, not the judge's)."""
    path = MODELS / f"train_runs_{RUN}.npy"
    if not path.is_file():
        parts = []
        for song in data.songs("train"):
            notes = np.array(song["notes"], np.int64).reshape(-1, 3)
            parts.append(_run_hashes(notes[:, 0], notes[:, 2], RUN))
        np.save(path, np.unique(np.concatenate(parts)))
    return np.load(path)


def known_run(table: np.ndarray, slots, pitches, only_last: bool = False) -> bool:
    """Whether some 11-note run of the tune (only its last one with ``only_last``) is in ``table``."""
    if len(pitches) < RUN:
        return False
    s, p = np.asarray(slots, np.int64) * 2, np.asarray(pitches, np.int64)
    mine = _run_hashes(s[-RUN:], p[-RUN:], RUN) if only_last else _run_hashes(s, p, RUN)
    at = np.searchsorted(table, mine).clip(max=len(table) - 1)
    return bool((table[at] == mine).any())


# ----------------------------------------------------------------------------- search


class Node:
    """A prefix whose children (the tokens the base model allows next) have all been valued."""

    __slots__ = ("slot", "a", "b", "g", "h", "cand", "prior", "q0", "kid_h", "n", "w", "q", "u", "kids", "visits")

    def __init__(self, slot, a, b, g, h, cand, prior, q0, kid_h):
        self.slot, self.a, self.b, self.g, self.h = slot, a, b, g, h
        self.cand, self.prior, self.q0, self.kid_h = cand, prior, q0, kid_h
        self.reset()

    def reset(self):
        self.n = np.zeros(len(self.cand))
        self.w = np.zeros(len(self.cand))
        self.q = self.q0.copy()  # a child's value: its own logit until it has been visited, then w / n
        self.u = self.prior.copy()  # prior / (1 + n)
        self.kids: dict[int, Node] = {}
        self.visits = 0

    def value(self) -> float:
        """The critic's logit one slot further, averaged over the base model's next tokens."""
        return float(self.prior @ self.q0)


def advance(a: int, b: int, g: int, tok: int) -> tuple[int, int, int]:
    return (tok, a, 0) if tok > 0 else (a, b, g + 1)


def expand(table, critic, items) -> list[Node]:
    """Nodes for ``items`` = (slot, a, b, g, h [layers, hidden]): one critic call values every
    child of every item (the logit that the prefix with that token is real)."""
    cands, priors = [], []
    for slot, a, b, g, _ in items:
        p = table[slot][min(g, AGE - 1), a, b]
        cand = np.flatnonzero(p)
        cands.append(cand)
        priors.append(p[cand].astype(np.float64))
    sizes = [len(c) for c in cands]
    slot = np.repeat([it[0] for it in items], sizes)
    h = np.repeat(np.stack([it[4] for it in items], 1), sizes, axis=1)
    logit, h = critic.step(slot, np.concatenate(cands), h)
    out, at = [], 0
    for (s_, a, b, g, h_own), cand, prior, size in zip(items, cands, priors, sizes):
        out.append(Node(s_, a, b, g, h_own, cand, prior, logit[at : at + size].astype(np.float64), h[:, at : at + size]))
        at += size
    return out


def search_piece(spec, table, critic, runs, seeds, sims: int, c_puct: float = C_PUCT, tau: float = TAU):
    """One search per seed, side by side. Returns the token rows [len(seeds), BODY] (0 = no onset,
    else pitch ``token - 1 + LO`` above ``spec.anchor``)."""
    k = len(seeds)
    rngs = [np.random.default_rng(s) for s in seeds]
    toks = np.zeros((k, BODY), np.int64)
    notes: list[tuple[list[int], list[int]]] = [([], []) for _ in range(k)]  # slots, pitches so far
    zero = np.zeros((critic.layers, critic.hidden), np.float32)
    roots = expand(table, critic, [(0, 0, 0, 0, zero)] * k)
    for t in range(BODY):
        lo = [float(r.q0.min()) for r in roots]
        hi = [float(r.q0.max()) for r in roots]
        for _ in range(sims):
            paths, pending, values = [], [], [0.0] * k
            for i in range(k):  # selection (PUCT)
                node, path = roots[i], []
                scale = 1 / (hi[i] - lo[i]) if hi[i] > lo[i] else 0.0  # values are compared on the tree's own range
                while True:
                    j = int((node.q * scale + (c_puct * math.sqrt(node.visits + 1)) * node.u).argmax())
                    path.append((node, j))
                    kid = node.kids.get(j)
                    if kid is None:
                        if node.slot + 1 >= BODY:  # the tune's body is complete: its own logit
                            values[i] = float(node.q0[j])
                        else:
                            pending.append(i)
                        break
                    node = kid
                paths.append(path)
            if pending:  # expansion: every child of the new leaves, in one critic call
                items = []
                for i in pending:
                    node, j = paths[i][-1]
                    items.append((node.slot + 1, *advance(node.a, node.b, node.g, int(node.cand[j])), node.kid_h[:, j]))
                for i, kid in zip(pending, expand(table, critic, items)):
                    node, j = paths[i][-1]
                    node.kids[j] = kid
                    values[i] = kid.value()
            for i in range(k):  # backup
                v = values[i]
                lo[i], hi[i] = min(lo[i], v), max(hi[i], v)
                for node, j in paths[i]:
                    node.n[j] += 1
                    node.w[j] += v
                    node.q[j] = node.w[j] / node.n[j]
                    node.u[j] = node.prior[j] / (1 + node.n[j])
                    node.visits += 1
        items, slots_ = [], []
        for i in range(k):  # the slot's token, drawn from the visit counts
            root = roots[i]
            weight = root.n ** (1.0 / tau) if sims else root.prior.copy()
            x, j = 0, None
            while weight.sum() > 0:
                j = int((weight.cumsum() < rngs[i].random() * weight.sum()).sum().clip(max=len(weight) - 1))
                x = int(root.cand[j])
                if x == 0 or not known_run(runs, notes[i][0] + [t], notes[i][1] + [spec.anchor + x - 1 + LO], only_last=True):
                    break
                weight[j] = 0.0  # it would complete a run of 11 notes of a training song
                x, j = 0, None  # nothing left: no onset here
            if j is None:
                where = np.flatnonzero(root.cand == 0)
                j = int(where[0]) if len(where) else None
            toks[i, t] = x
            if x > 0:
                notes[i][0].append(t)
                notes[i][1].append(spec.anchor + x - 1 + LO)
            if t + 1 == BODY:
                continue
            kid = root.kids.get(j) if j is not None else None
            if kid is not None:
                kid.reset()  # keep the children's values, drop the counts
                roots[i] = kid
            else:
                if j is not None:
                    h = root.kid_h[:, j]
                else:  # "no onset" was outside the base model's nucleus: one critic step for it
                    h = critic.step(np.array([t]), np.array([0]), root.h[:, None])[1][:, 0]
                items.append((t + 1, *advance(root.a, root.b, root.g, x), h))
                slots_.append(i)
        if items:
            for i, node in zip(slots_, expand(table, critic, items)):
                roots[i] = node
    return toks


def sample_piece(table, seeds) -> np.ndarray:
    """The base model alone (its top-p nucleus): one sample per seed, [len(seeds), BODY]."""
    out = np.zeros((len(seeds), BODY), np.int64)
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        a = b = g = 0
        for t in range(BODY):
            p = table[t][min(g, AGE - 1), a, b]
            x = int((p.cumsum() < rng.random() * p.sum()).sum().clip(max=V - 1))
            out[i, t] = x
            a, b, g = advance(a, b, g, x)
    return out


def to_tune(spec, row: np.ndarray) -> list[list[int]]:
    tune = [[int(t), int(spec.anchor + x - 1 + LO)] for t, x in enumerate(row) if x > 0]
    tune.append([BODY, spec.cadence_pitch(tune[-1][1] if tune else spec.anchor)])
    return tune


def faults(spec, tune, runs) -> list[str]:
    out = contract.problems(spec, tune)
    if known_run(runs, [s for s, _ in tune], [p for _, p in tune]):
        out.append(f"holds a run of {RUN} notes of a training song")
    return out


def piece_models(spec, base: Base, critics: list[StepCritic], top_p: float = TOP_P):
    codes = spec.bar_chord_codes()
    root = np.repeat([c[0] for c in codes], 8)
    qual = np.repeat([c[1] for c in codes], 8)
    mode = int(spec.mode == "minor")
    for critic in critics:
        critic.for_piece(mode, root, qual)
    return policy_table(base, mode, root, qual, top_p)


def write_piece(spec, table, critic, runs, ks, sims, c_puct=C_PUCT, tau=TAU, searcher=None):
    """The tunes ``ks`` of a piece. A tune that breaks the contract or holds a known run of 11
    notes is searched again with the next seed of its own sequence (seed, attempt)."""
    searcher = searcher or (lambda seeds: search_piece(spec, table, critic, runs, seeds, sims, c_puct, tau))
    tunes: dict[int, list] = {}
    rows: dict[int, np.ndarray] = {}
    retries = 0
    todo, attempt = list(ks), 0
    while todo:
        seeds = [spec.seed * 1000 + k if attempt == 0 else [spec.seed * 1000 + k, attempt] for k in todo]
        toks = searcher(seeds)
        again = []
        for k, row in zip(todo, toks):
            tune = to_tune(spec, row)
            if faults(spec, tune, runs) and attempt < 20:
                again.append(k)
            else:
                tunes[k], rows[k] = tune, row
        retries += len(again)
        todo, attempt = again, attempt + 1
    return tunes, rows, retries


# ----------------------------------------------------------------------------- own measurements


def describe(tok: np.ndarray, root: np.ndarray, qual: np.ndarray) -> dict[str, float]:
    """Plain statistics of token rows [N, BODY] with their chords: for comparing base samples,
    search results and real passages by eye (none of these is the judge's)."""
    on = tok > 0
    pitch = tok - 1 + LO
    pcs = np.zeros((10, 12), bool)
    for q, tones in enumerate(CHORD_PCS):
        pcs[q, list(tones)] = True
    chord_tone = pcs[qual, (pitch - root) % 12] & on & (qual < 8)
    steps, leaps, same, total = 0, 0, 0, 0
    rhythm_repeat, bar_repeat, bars = 0, 0, 0
    for row, m in zip(pitch, on):
        iv = np.abs(np.diff(row[m]))
        steps += int(((iv > 0) & (iv <= 2)).sum())
        leaps += int((iv > 4).sum())
        same += int((iv == 0).sum())
        total += len(iv)
        seen_r, seen_b = set(), set()
        for bar in range(BODY // 8):
            r = tuple(m[8 * bar : 8 * bar + 8])
            c = tuple(np.where(m[8 * bar : 8 * bar + 8], row[8 * bar : 8 * bar + 8], -99))
            if bar and any(r):
                bars += 1
                rhythm_repeat += r in seen_r
                bar_repeat += c in seen_b
            seen_r.add(r)
            seen_b.add(c)
    return {
        "notes_in_7_bars": round(float(on.sum(1).mean()), 2),
        "chord_tone_share": round(float(chord_tone.sum() / max((on & (qual < 8)).sum(), 1)), 3),
        "step_share": round(steps / max(total, 1), 3),
        "same_pitch_share": round(same / max(total, 1), 3),
        "leap_share": round(leaps / max(total, 1), 3),
        "bars_repeating_an_earlier_rhythm": round(rhythm_repeat / max(bars, 1), 3),
        "bars_repeating_an_earlier_bar": round(bar_repeat / max(bars, 1), 3),
        "range": round(float(np.mean([np.ptp(r[m]) for r, m in zip(pitch, on) if m.any()])), 2),
    }


def critic_numbers(logit: np.ndarray) -> dict[str, float]:
    """Of the critic's logits at the end of bar 7: the mean, the mean probability of "real" and the
    share called real."""
    return {
        "mean_logit": round(float(logit.mean()), 3),
        "mean_p_real": round(float((1 / (1 + np.exp(-logit))).mean()), 3),
        "called_real": round(float((logit > 0).mean()), 3),
    }


def alike(rows: np.ndarray) -> float:
    """Mean share of slots on which two tunes of a piece agree."""
    k = len(rows)
    same = [(rows[i] == rows[j]).mean() for i in range(k) for j in range(i)]
    return round(float(np.mean(same)), 3) if same else 0.0


def load_models():
    base = Base.load(MODELS / "base.npz")
    return base, StepCritic(MODELS / "critic.pt"), StepCritic(MODELS / "critic_b.pt"), training_runs()


def reference(base: Base, runs: np.ndarray) -> dict:
    """Both critics, the plain statistics and the copy guard on 2,000 real validation passages and
    on the base model's samples over the same chords (first seven bars)."""
    import torch

    from train import load_critic

    out: dict = {}
    valid = prepare("valid")
    pick = np.random.default_rng(11).permutation(len(valid["tok"]))[:2000]
    v = {key: valid[key][pick] for key in ("tok", "root", "qual", "mode")}
    fake = base.sample(v["mode"], v["root"], v["qual"], np.random.default_rng(12))
    for name in ("critic", "critic_b"):
        net = load_critic(MODELS / f"{name}.pt")
        with torch.no_grad():
            args = [torch.as_tensor(v[key]) for key in ("root", "qual", "mode")]
            real = net(torch.as_tensor(v["tok"]), *args)[0].numpy()
            samp = net(torch.as_tensor(fake), *args)[0].numpy()
        out[name] = {
            "valid_accuracy_by_bar": [round(float(((real[:, t] > 0).mean() + (samp[:, t] <= 0).mean()) / 2), 3) for t in range(7, 64, 8)],
            "real_validation_passages": critic_numbers(real[:, BODY - 1]),
            "base_samples_over_validation_chords": critic_numbers(samp[:, BODY - 1]),
        }
    out["statistics"] = {
        "real_validation_passages": describe(v["tok"][:, :BODY], v["root"][:, :BODY], v["qual"][:, :BODY]),
        "base_samples_over_validation_chords": describe(fake[:, :BODY], v["root"][:, :BODY], v["qual"][:, :BODY]),
    }
    known = lambda rows: round(float(np.mean([known_run(runs, np.nonzero(r)[0], r[r > 0]) for r in rows[:, :BODY]])), 3)  # noqa: E731
    out["known_11_note_runs"] = {"real_validation_passages": known(v["tok"]), "base_samples_over_validation_chords": known(fake)}
    return out


def piece_chords(spec) -> tuple[np.ndarray, np.ndarray]:
    codes = spec.bar_chord_codes()
    return np.repeat([c[0] for c in codes], 8)[:BODY], np.repeat([c[1] for c in codes], 8)[:BODY]


def tunes_as_tokens(spec, rows: list[dict]) -> np.ndarray:
    found = np.zeros((len(rows), BODY), np.int64)
    for i, r in enumerate(rows):
        for s, p in r["tune"][:-1]:
            found[i, s] = p - spec.anchor - LO + 1
    return found


def measure() -> None:
    """Own numbers: both critics and the plain statistics on real validation passages, base samples
    and the delivered search results."""
    base, critic, critic_b, runs = load_models()
    out: dict = {"settings": {"sims": SIMS, "c_puct": C_PUCT, "tau": TAU, "top_p": TOP_P}} | reference(base, runs)
    rows = contract.read_tunes(OUT / "tunes.jsonl")
    groups: dict[str, list] = {"base_samples_test_pieces": [], "search_results_test_pieces": []}
    chords: dict[str, list] = {"root": [], "qual": []}
    logits = {(name, group): [] for name in ("critic", "critic_b") for group in groups}
    alikes: dict[str, list] = {group: [] for group in groups}
    for spec in contract.pieces():
        table = piece_models(spec, base, [critic, critic_b])
        root, qual = piece_chords(spec)
        found = tunes_as_tokens(spec, sorted((r for r in rows if r["piece"] == spec.index), key=lambda r: r["k"]))
        sampled = sample_piece(table, [spec.seed * 1000 + k for k in range(contract.TUNES_PER_PIECE)])
        for group, tok in (("base_samples_test_pieces", sampled), ("search_results_test_pieces", found)):
            groups[group].append(tok)
            alikes[group].append(alike(tok))
            for name, net in (("critic", critic), ("critic_b", critic_b)):
                logits[name, group].append(net.score(tok)[:, BODY - 1])
        chords["root"].append(np.tile(root, (contract.TUNES_PER_PIECE, 1)))
        chords["qual"].append(np.tile(qual, (contract.TUNES_PER_PIECE, 1)))
    for group, parts in groups.items():
        tok = np.concatenate(parts)
        out["statistics"][group] = describe(tok, np.concatenate(chords["root"]), np.concatenate(chords["qual"]))
        out["statistics"][group]["alike_within_piece"] = round(float(np.mean(alikes[group])), 3)
        for name in ("critic", "critic_b"):
            out[name][group] = critic_numbers(np.concatenate(logits[name, group]))
    print(json.dumps(out, indent=1))
    (OUT / "own_measurements.json").write_text(json.dumps(out, indent=1))


def tune_settings() -> None:
    """The settings grid on test pieces 0, 3, 4 and 7, 24 tunes each, with seeds the delivered
    tunes do not use. Per setting: both critics' numbers (the second critic is never seen by the
    search), the plain statistics and how alike the tunes of a piece are; first the same numbers
    for real validation passages and for the base model alone (sims 0)."""
    base, critic, critic_b, runs = load_models()
    ref = reference(base, runs)
    print("real", json.dumps({"critic": ref["critic"]["real_validation_passages"], "critic_b": ref["critic_b"]["real_validation_passages"], "statistics": ref["statistics"]["real_validation_passages"]}), flush=True)  # fmt: skip
    grid = [(0, C_PUCT, 1.0)] + [(s, c, 1.0) for c in (0.75, 1.5, 3.0) for s in (16, 64, 256)] + [(32, 1.5, 1.0), (128, 1.5, 1.0), (64, 1.5, 0.5)]
    if sys.argv[2:]:
        grid = [tuple(float(x) if i else int(x) for i, x in enumerate(g.split(","))) for g in sys.argv[2:]]
    pieces = [contract.pieces()[i] for i in (0, 3, 4, 7)]
    out = [{"real": ref}]
    for sims, c, tau in grid:
        started = time.time()
        toks, roots, quals, a_logit, b_logit, alikes, faulty = [], [], [], [], [], [], 0
        for spec in pieces:
            table = piece_models(spec, base, [critic, critic_b])
            seeds = [spec.seed * 1000 + 900 + k for k in range(24)]
            tok = search_piece(spec, table, critic, runs, seeds, sims, c, tau)
            root, qual = piece_chords(spec)
            toks.append(tok)
            roots.append(np.tile(root, (len(tok), 1)))
            quals.append(np.tile(qual, (len(tok), 1)))
            a_logit.append(critic.score(tok)[:, -1])
            b_logit.append(critic_b.score(tok)[:, -1])
            alikes.append(alike(tok))
            faulty += sum(bool(faults(spec, to_tune(spec, r), runs)) for r in tok)
        row = {"sims": sims, "c_puct": c, "tau": tau, "seconds": round(time.time() - started, 1), "faulty": faulty, "alike": round(float(np.mean(alikes)), 3),
               "critic": critic_numbers(np.concatenate(a_logit)), "critic_b": critic_numbers(np.concatenate(b_logit)),
               "statistics": describe(np.concatenate(toks), np.concatenate(roots), np.concatenate(quals))}  # fmt: skip
        out.append(row)
        print(json.dumps(row), flush=True)
    (OUT / "settings_grid.json").write_text(json.dumps(out, indent=1))


def samples() -> None:
    """Feature samples of one piece and one seed: the base model alone, the search as delivered,
    and the search with four times the simulations. The seed is the tune of piece 0 that the
    search's own critic values most among the delivered ones."""
    from common.render import render_mp3

    base, critic, _, runs = load_models()
    spec = contract.pieces()[0]
    table = piece_models(spec, base, [critic])
    rows = sorted((r for r in contract.read_tunes(OUT / "tunes.jsonl") if r["piece"] == spec.index), key=lambda r: r["k"])
    found = tunes_as_tokens(spec, rows)
    k = int(np.argmax(critic.score(found)[:, -1]))
    seed = spec.seed * 1000 + k
    plain = sample_piece(table, [seed])
    wide, wide_rows, _ = write_piece(spec, table, critic, runs, [k], 4 * SIMS)
    report = {"piece": spec.index, "k": k, "seed": seed}
    for name, tune, tok in (("feature-1", to_tune(spec, plain[0]), plain), ("feature-2", rows[k]["tune"], found[k : k + 1]), ("feature-3", wide[k], wide_rows[k][None])):  # fmt: skip
        render_mp3(spec, tune, OUT / "samples" / f"{name}.mp3")
        report[name] = {"critic_logit": round(float(critic.score(tok)[0, -1]), 3), "notes": len(tune), "problems": contract.problems(spec, tune), "tune": tune}  # fmt: skip
    print(json.dumps(report))
    (OUT / "samples" / "samples.json").write_text(json.dumps(report, indent=1))


def main() -> None:
    started = time.time()
    base, critic, _, runs = load_models()
    rows, retries = [], 0
    for spec in contract.pieces():
        table = piece_models(spec, base, [critic])
        tunes, _, again = write_piece(spec, table, critic, runs, range(contract.TUNES_PER_PIECE), SIMS)
        retries += again
        for k in range(contract.TUNES_PER_PIECE):
            assert not contract.problems(spec, tunes[k]), (spec.index, k, contract.problems(spec, tunes[k]))
            rows.append({"piece": spec.index, "k": k, "tune": tunes[k]})
        print(f"piece {spec.index}: {len(tunes)} tunes, {again} searched again, {time.time() - started:.0f} s", flush=True)
    contract.write_tunes(OUT / "tunes.jsonl", rows)
    print(len(rows), "tunes,", retries, "searched again,", round(time.time() - started), "s")


if __name__ == "__main__":
    {"samples": samples, "measure": measure, "tune": tune_settings}.get((sys.argv[1:] or [""])[0], main)()
