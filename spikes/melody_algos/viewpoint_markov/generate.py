"""viewpoint_markov: a multiple-viewpoint, variable-order Markov model of melody, random walk.

    python spikes/melody_algos/viewpoint_markov/generate.py              # write the 400 tunes
    python spikes/melody_algos/viewpoint_markov/generate.py --train      # count, validate, save
    python spikes/melody_algos/viewpoint_markov/generate.py --ablations  # two ablations + samples

With no arguments it loads the saved model (or trains it first when there is none) and writes
``~/.music-decoder/research/melody-algos/out/viewpoint_markov/tunes.jsonl``.

An event is a note: (gap to the previous onset in eighths, pitch relative to the anchor). Seven
viewpoints each keep PPM counts (escape method C, interpolated smoothing) for contexts of
order 0..KMAX, every context conditioned on the chord or chord-tone membership and on the bar
position. The next event is drawn as P(gap) * P(pitch | gap); each factor is the weighted
geometric mean of its viewpoints' distributions, weights falling with relative entropy
(Pearce 2005). See NOTES.md.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract, data  # noqa: E402

ALGO = "viewpoint_markov"
MODELS = contract.ROOT / "models" / ALGO
OUT = contract.ROOT / "out" / ALGO

KMAX = 6  # highest context order counted
NGAP = 16  # gaps 1..16 eighths (longer gaps count as 16)
PITCHES = np.arange(contract.REL_LO, contract.REL_HI + 1)  # 32 relative pitches
PC = PITCHES % 12
NPC = np.bincount(PC, minlength=12)
GAPS = np.arange(1, NGAP + 1)
SONG_COUNTS = True  # count a (context, symbol) pair once per song
SPAN = 19  # widest tune written, in semitones ("about an octave and a half")
COPY_NOTES = 11  # no run of this many notes may equal a run of a training song
B_GRID = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
MIN_NOTES = contract.MIN_NOTES
SAMPLE_PIECE, SAMPLE_K = 1, 0  # the piece whose chord changes every bar

# chord tones per quality index (contract.QUALITIES); "other" and "none" have no known tones
_QUAL = [(0, 4, 7), (0, 3, 7), (0, 4, 7, 11), (0, 3, 7, 10), (0, 4, 7, 10), (0, 3, 6), (0, 5, 7), (0, 4, 8)]
CT = np.full((12, 10, 12), 2, dtype=np.int64)  # [root, quality, pitch class] -> 0 no, 1 yes, 2 unknown
for _q, _ivs in enumerate(_QUAL):
    for _r in range(12):
        CT[_r, _q] = 0
        CT[_r, _q, [(_r + i) % 12 for i in _ivs]] = 1

# viewpoint -> (what it predicts, alphabet size)
VIEWPOINTS = {
    "gap": ("gap", NGAP),
    "pos": ("gap", 8),
    "link": ("both", 63 * NGAP),
    "degree": ("pitch", 12),
    "interval": ("pitch", 63),
    "chordtone": ("pitch", 3),
    "pitch": ("pitch", 32),
}
CHORD_FREE = ("link", "degree", "interval", "pitch")  # lose their chord conditioning in ablation 3


def conditioning(name: str, f: dict, chord: bool = True):
    """(full, base) conditioning codes of a viewpoint's contexts. The gap-side viewpoints use
    only what is known before the gap is drawn; the pitch-side ones also the target's slot."""
    if name == "gap":
        full, base = f["ppos"] * 3 + f["ct_prev_own"], f["ppos"]
    elif name == "pos":
        full, base = f["ct_prev_own"], np.zeros_like(f["ppos"])
    elif name == "link":
        full, base = f["ppos"] * 3 + f["ct_prev_own"], f["ppos"]
    elif name == "degree":
        full = ((f["mode"] * 12 + f["root"]) * 10 + f["qual"]) * 8 + f["tpos"]
        base = f["mode"] * 8 + f["tpos"]
    elif name == "interval":
        full, base = f["ct_prev_tgt"] * 8 + f["tpos"], f["tpos"]
    elif name == "chordtone":
        full, base = f["qual"] * 8 + f["tpos"], f["tpos"]
    elif name == "pitch":
        full, base = (f["mode"] * 12 + f["root"]) * 10 + f["qual"], f["mode"]
    else:
        raise KeyError(name)
    if not chord and name in CHORD_FREE:
        full = base
    return full, base


def symbols(name: str, gap, pitch, ppitch, slot, root, qual):
    """The viewpoint's symbol (0..A-1) of an event."""
    if name == "gap":
        return gap - 1
    if name == "pos":
        return slot % 8
    if name == "link":
        return (pitch - ppitch + 31) * NGAP + gap - 1
    if name == "degree":
        return pitch % 12
    if name == "interval":
        return pitch - ppitch + 31
    if name == "chordtone":
        return CT[root, qual, pitch % 12]
    if name == "pitch":
        return pitch - contract.REL_LO
    raise KeyError(name)


# ---------------------------------------------------------------- data


def readable_shift(rel: np.ndarray) -> int | None:
    """The octave shift that re-anchors pitches (relative to a tonic) on the tonic at or below
    their median, the way a tune is read; None when they then leave REL_LO..REL_HI."""
    shift = 12 * int(np.floor(np.floor(np.median(rel)) / 12))
    if rel.min() - shift < contract.REL_LO or rel.max() - shift > contract.REL_HI:
        return None
    return shift


def events(split: str) -> dict[str, np.ndarray]:
    """The passages of ``split`` as one flat list of events (notes), window after window.
    Windows with fewer than 8 onsets are left out; each window is re-anchored on the tonic at
    or below its own median pitch (how a finished tune is read), and left out if it then
    leaves the pitch range."""
    w = data.windows(split)
    pitch = w["pitch"].astype(np.int64)
    on = pitch != data.NO_ONSET
    keep = np.zeros(len(pitch), dtype=bool)
    for i in np.nonzero(on.sum(1) >= MIN_NOTES)[0]:
        shift = readable_shift(pitch[i, on[i]])
        if shift is not None:
            pitch[i, on[i]] -= shift
            keep[i] = True
    rows, slots = np.nonzero(on & keep[:, None])
    n = len(rows)
    first = np.r_[True, rows[1:] != rows[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(n), 0))
    p = pitch[rows, slots]
    root = w["root"][rows, slots].astype(np.int64)
    qual = w["quality"][rows, slots].astype(np.int64)
    pslot = np.where(first, -1, np.r_[0, slots[:-1]])
    ppitch = np.where(first, 0, np.r_[0, p[:-1]])
    ct_own = CT[root, qual, p % 12]
    return {
        "n_windows": np.array(int(keep.sum())),
        "index": np.arange(n) - start,  # the event's number within its window
        "song": w["song"][rows].astype(np.int64),
        "gap": np.minimum(slots - pslot, NGAP),
        "pitch": p,
        "ppitch": ppitch,
        "slot": slots,
        "pslot": pslot,
        "root": root,
        "qual": qual,
        "mode": w["mode"][rows].astype(np.int64),
        "tpos": slots % 8,
        "ppos": np.where(first, 8, pslot % 8),
        "ct_prev_own": np.where(first, 2, np.r_[2, ct_own[:-1]]),
        "ct_prev_tgt": np.where(first, 2, CT[root, qual, ppitch % 12]),
    }


def history(sym: np.ndarray, index: np.ndarray) -> np.ndarray:
    """[n, KMAX]: column i is the symbol (+1) of the event i+1 back, 0 before the window starts."""
    out = np.zeros((len(sym), KMAX), dtype=np.int16)
    for i in range(KMAX):
        out[i + 1 :, i] = sym[: len(sym) - i - 1] + 1
        out[index <= i, i] = 0
    return out


# ---------------------------------------------------------------- PPM tables

_C1, _C2, _C3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def mix(h: np.ndarray, x: np.ndarray) -> np.ndarray:
    """64-bit hash step: the context key ``h`` extended by the symbols ``x``."""
    h = (h ^ (x.astype(np.uint64) + _C1)) * _C2
    h = (h ^ (h >> np.uint64(29))) * _C3
    return h ^ (h >> np.uint64(32))


def context_keys(full, base, hist):
    """Keys of the back-off chain, lowest level first: order 0 with the base conditioning,
    then orders 0..KMAX with the full conditioning."""
    zero = np.zeros(len(full), dtype=np.uint64)
    yield mix(zero, base)
    h = mix(zero, full)
    yield h
    for i in range(hist.shape[1]):
        h = mix(h, hist[:, i])
        yield h


def sym_bits(n_symbols: int) -> int:
    return int(np.ceil(np.log2(n_symbols)))


def build_level(keys: np.ndarray, sym: np.ndarray, bits: int, song: np.ndarray) -> dict[str, np.ndarray]:
    """Counts of one level: per context its total, per (context, symbol) its count. A count
    is the number of songs the pair occurs in, not of occurrences (a song repeats itself, and
    its passages overlap). Key and symbol are packed in one integer (the key keeps its low
    64 - ``bits`` bits) and sorted."""
    packed = (keys << np.uint64(bits)) | sym.astype(np.uint64)
    if SONG_COUNTS:
        packed = packed[np.unique(mix(packed, song), return_index=True)[1]]
    packed = np.sort(packed)
    pair = np.nonzero(np.r_[True, packed[1:] != packed[:-1]])[0]
    cnt = np.diff(np.r_[pair, len(packed)])
    packed = packed[pair]
    pk = packed >> np.uint64(bits)
    start = np.nonzero(np.r_[True, pk[1:] != pk[:-1]])[0]
    return {
        "keys": pk[start],
        "start": np.r_[start, len(pk)].astype(np.uint32),
        "total": np.add.reduceat(cnt, start).astype(np.uint32),
        "sym": (packed & np.uint64((1 << bits) - 1)).astype(np.uint16),
        "cnt": cnt.astype(np.uint32),
    }


def apply_level(p: np.ndarray, level: dict[str, np.ndarray], q: np.ndarray) -> None:
    """One PPM step in place, escape method C with interpolation: where the context ``q`` was
    seen (N events, t distinct symbols), p <- count / (N + t) + t / (N + t) * p."""
    keys = level["keys"]
    bits = np.uint64(sym_bits(p.shape[1]))
    q = (q << bits) >> bits
    at = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    rows = np.nonzero(keys[at] == q)[0]
    if not len(rows):
        return
    ci = at[rows]
    st = level["start"][ci].astype(np.int64)
    t = level["start"][ci + 1].astype(np.int64) - st
    den = (level["total"][ci].astype(np.int64) + t).astype(np.float64)
    p[rows] *= (t / den)[:, None]
    rep = np.repeat(np.arange(len(rows)), t)
    flat = np.arange(int(t.sum())) - np.repeat(np.cumsum(t) - t, t) + np.repeat(st, t)
    p[rows[rep], level["sym"][flat]] += level["cnt"][flat] / den[rep]


class Model:
    def __init__(self, tables: dict[str, list[dict]], chord: bool = True):
        self.tables = tables
        self.chord = chord
        self.names = list(tables)
        self.gap_names = [n for n in self.names if VIEWPOINTS[n][0] in ("gap", "both")]
        self.pitch_names = [n for n in self.names if VIEWPOINTS[n][0] in ("pitch", "both")]

    def levels(self, name: str, hist: np.ndarray, f: dict):
        """Yields (order, p[B, A]) for order 0..KMAX; ``p`` is updated in place between yields."""
        full, base = conditioning(name, f, self.chord)
        p = np.full((len(full), VIEWPOINTS[name][1]), 1.0 / VIEWPOINTS[name][1])
        for i, (level, q) in enumerate(zip(self.tables[name], context_keys(full, base, hist))):
            apply_level(p, level, q)
            if i:
                yield i - 1, p

    def dist(self, name: str, hist: np.ndarray, f: dict, order: int) -> np.ndarray:
        for k, p in self.levels(name, hist[:, :order], f):
            if k == order:
                return p
        raise ValueError(order)

    def n_bytes(self) -> int:
        return sum(a.nbytes for levels in self.tables.values() for lv in levels for a in lv.values())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        flat = {
            f"{name}/{i}/{k}": a
            for name, levels in self.tables.items()
            for i, lv in enumerate(levels)
            for k, a in lv.items()
        }
        np.savez(path, **flat)

    @classmethod
    def load(cls, path: Path) -> Model:
        tables: dict[str, list[dict]] = {}
        with np.load(path) as z:
            for key in z.files:
                name, i, k = key.split("/")
                levels = tables.setdefault(name, [])
                while len(levels) <= int(i):
                    levels.append({})
                levels[int(i)][k] = z[key]
        return cls({n: tables[n] for n in VIEWPOINTS if n in tables})


def train(ev: dict, names, chord: bool = True) -> Model:
    tables = {}
    for name in names:
        sym = symbols(name, ev["gap"], ev["pitch"], ev["ppitch"], ev["slot"], ev["root"], ev["qual"])
        hist = history(sym, ev["index"])
        full, base = conditioning(name, ev, chord)
        bits = sym_bits(VIEWPOINTS[name][1])
        tables[name] = [build_level(q, sym, bits, ev["song"]) for q in context_keys(full, base, hist)]
    return Model(tables, chord)


# ---------------------------------------------------------------- viewpoints -> basic event space


def to_gap(name: str, p: np.ndarray, f: dict) -> np.ndarray:
    """The viewpoint's distribution over the gap 1..16."""
    if name == "gap":
        return p.copy()
    if name == "pos":  # each bar position is reached by two gaps: share its mass
        return p[np.arange(len(p))[:, None], (f["pslot"][:, None] + GAPS[None, :]) % 8] / 2
    return p.reshape(len(p), 63, NGAP).sum(1)  # link: the marginal over the interval


def to_pitch(name: str, p: np.ndarray, f: dict, g: np.ndarray) -> np.ndarray:
    """The viewpoint's distribution over the 32 pitches, the gap (index ``g``) being known."""
    ar = np.arange(len(p))[:, None]
    if name == "pitch":
        q = p.copy()
    elif name == "degree":
        q = p[:, PC] / NPC[PC]
    elif name == "interval":
        q = p[ar, PITCHES[None, :] - f["ppitch"][:, None] + 31]
    elif name == "link":
        q = p.reshape(len(p), 63, NGAP)[ar, PITCHES[None, :] - f["ppitch"][:, None] + 31, g[:, None]]
    elif name == "chordtone":
        flag = CT[f["root"][:, None], f["qual"][:, None], PC[None, :]]
        size = np.stack([(flag == c).sum(1) for c in range(3)], axis=1)
        q = p[ar, flag] / size[ar, flag]
    else:
        raise KeyError(name)
    return q / q.sum(1, keepdims=True)


def combine(dists: list[np.ndarray], bias: float) -> np.ndarray:
    """Weighted geometric mean, weight = (relative entropy) ** -bias (Pearce 2005)."""
    logs = [np.log(np.maximum(d, 1e-300)) for d in dists]
    hmax = np.log(dists[0].shape[1])
    weights = [np.clip(-(d * lg).sum(1) / hmax, 1e-6, 1.0) ** -bias for d, lg in zip(dists, logs)]
    z = sum(w[:, None] * lg for w, lg in zip(weights, logs)) / sum(weights)[:, None]
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


# ---------------------------------------------------------------- validation


def validate(model: Model, ev: dict, chunk: int = 6000) -> dict:
    """Cross-entropy (bits per note) on ``ev`` for every order bound 0..KMAX and bias: of each
    viewpoint alone, of the combined gap model and of the combined pitch model."""
    n = len(ev["gap"])
    hists = {
        name: history(
            symbols(name, ev["gap"], ev["pitch"], ev["ppitch"], ev["slot"], ev["root"], ev["qual"]), ev["index"]
        )
        for name in model.names
    }
    alone = {name: np.zeros((2, KMAX + 1)) for name in model.names}  # [gap part, pitch part]
    gap_bits = np.zeros((KMAX + 1, len(B_GRID)))
    pitch_bits = np.zeros((KMAX + 1, len(B_GRID)))
    for lo in range(0, n, chunk):
        sl = slice(lo, min(lo + chunk, n))
        f = {k: v[sl] for k, v in ev.items() if k != "n_windows"}
        ar = np.arange(sl.stop - sl.start)
        g, p = f["gap"] - 1, f["pitch"] - contract.REL_LO
        gd = {name: [] for name in model.gap_names}
        pd = {name: [] for name in model.pitch_names}
        for name in model.names:
            for _k, dist in model.levels(name, hists[name][sl], f):
                if name in gd:
                    gd[name].append(to_gap(name, dist, f))
                if name in pd:
                    pd[name].append(to_pitch(name, dist, f, g))
        for k in range(KMAX + 1):
            for name in model.names:
                if name in gd:
                    alone[name][0, k] -= np.log2(gd[name][k][ar, g]).sum()
                if name in pd:
                    alone[name][1, k] -= np.log2(pd[name][k][ar, p]).sum()
            for bi, b in enumerate(B_GRID):
                gap_bits[k, bi] -= np.log2(combine([gd[m][k] for m in model.gap_names], b)[ar, g]).sum()
                pitch_bits[k, bi] -= np.log2(combine([pd[m][k] for m in model.pitch_names], b)[ar, p]).sum()
    return {
        "events": n,
        "alone": {name: (v / n).tolist() for name, v in alone.items()},
        "gap": (gap_bits / n).tolist(),
        "pitch": (pitch_bits / n).tolist(),
    }


def choose(val: dict, order: int | None = None) -> dict:
    """The order bound (unless given) and the two biases with the lowest validation
    cross-entropy per note (gap bits + pitch bits)."""
    gap, pitch = np.array(val["gap"]), np.array(val["pitch"])
    total = gap.min(1) + pitch.min(1)
    k = int(total.argmin()) if order is None else order
    return {
        "order": k,
        "bias_gap": B_GRID[int(gap[k].argmin())],
        "bias_pitch": B_GRID[int(pitch[k].argmin())],
        "bits_gap": float(gap[k].min()),
        "bits_pitch": float(pitch[k].min()),
        "bits_per_note": float(total[k]),
    }


# ---------------------------------------------------------------- copy rule (MaxOrder)

_M = np.uint64(0x100000001B3)


def _code(interval, gap):
    return ((np.asarray(interval) + 64) * 64 + np.asarray(gap)).astype(np.uint64)


def copy_table() -> np.ndarray:
    """Sorted hashes of every run of COPY_NOTES notes (intervals and onset gaps) of the
    training songs that a tune on the eighth grid could reproduce. Songs are read one at a
    time to keep memory low."""
    path = MODELS / f"runs_{COPY_NOTES}.npy"
    if path.is_file():
        return np.load(path)
    steps = COPY_NOTES - 1
    parts = []
    with (data.DATA / "songs_train.jsonl").open() as fh:
        for line in fh:
            notes = np.array(json.loads(line)["notes"], dtype=np.int64).reshape(-1, 3)
            if len(notes) < COPY_NOTES:
                continue
            gap16, interval = np.diff(notes[:, 0]), np.diff(notes[:, 2])
            ok = (gap16 % 2 == 0) & (gap16 >= 2) & (gap16 <= 2 * NGAP) & (np.abs(interval) <= 31)
            code = _code(np.where(ok, interval, 0), np.where(ok, gap16 // 2, 0))
            m = len(code) - steps + 1
            h, good = np.zeros(m, dtype=np.uint64), np.ones(m, dtype=bool)
            for i in range(steps):
                h = h * _M + code[i : i + m]
                good &= ok[i : i + m]
            parts.append(np.unique(h[good]))
    table = np.unique(np.concatenate(parts))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, table)
    return table


def in_table(table: np.ndarray, h: np.ndarray) -> np.ndarray:
    at = np.minimum(np.searchsorted(table, h), len(table) - 1)
    return table[at] == h


# ---------------------------------------------------------------- generation


def tune_readable(spec: contract.Spec, tune: list[list[int]]) -> bool:
    """The contract's range rule: every pitch within -12..+17 of the tonic at or below the
    tune's median pitch (what both judges read)."""
    return contract.readable(spec, [p for _, p in tune])


def walk(model: Model, cfg: dict, spec: contract.Spec, rngs: list, table: np.ndarray | None, stats: dict):
    """One random walk per generator in ``rngs`` over bars 1-7 of ``spec``, then the cadence
    note. Two draws per note: the gap from P(gap), then the pitch from P(pitch | gap)."""
    n_tunes = len(rngs)
    order, bias_gap, bias_pitch = cfg["order"], cfg["bias_gap"], cfg["bias_pitch"]
    chords = np.array(spec.bar_chord_codes())
    mode = 0 if spec.mode == "major" else 1
    end = (spec.n_bars - 1) * contract.SLOTS_PER_BAR
    steps = COPY_NOTES - 2  # transitions kept: with one more they make a run of COPY_NOTES notes
    slot = np.full(n_tunes, -1)
    prev = np.zeros(n_tunes, dtype=np.int64)  # previous pitch, relative; 0 before the first note
    ct_prev = np.full(n_tunes, 2)
    low, high = np.full(n_tunes, 99), np.full(n_tunes, -99)
    hist = {name: np.zeros((n_tunes, KMAX), dtype=np.int64) for name in model.names}
    trans = np.zeros((n_tunes, steps), dtype=np.uint64)
    n_trans = np.zeros(n_tunes, dtype=np.int64)
    tunes: list[list[list[int]]] = [[] for _ in range(n_tunes)]
    active = np.arange(n_tunes)

    def draw(i: int, p: np.ndarray) -> int:
        c = np.cumsum(p)
        return int(min(np.searchsorted(c, rngs[i].random() * c[-1], side="right"), len(p) - 1))

    def prefix(a: np.ndarray) -> np.ndarray:
        h = np.zeros(len(a), dtype=np.uint64)
        for i in range(steps):
            h = h * _M + trans[a, i]
        return h

    while len(active):
        a = active
        f = {
            "pslot": slot[a],
            "ppitch": prev[a],
            "ppos": np.where(slot[a] < 0, 8, slot[a] % 8),
            "ct_prev_own": ct_prev[a],
        }
        link = None
        gap_dists = []
        for name in model.gap_names:
            p = model.dist(name, hist[name][a], f, order)
            if name == "link":
                link = p.copy()
            gap_dists.append(to_gap(name, p, f))
        pg = combine(gap_dists, bias_gap)
        # a gap that reaches the last bar ends the walk with the cadence note
        ends = slot[a][:, None] + GAPS[None, :] >= end
        cadence = np.array([spec.cadence_pitch(spec.anchor + int(q)) - spec.anchor for q in prev[a]])
        pre = prefix(a)
        full = n_trans[a] >= steps
        if table is not None:
            bad_end = full & in_table(table, pre * _M + _code(cadence - prev[a], end - slot[a]))
        else:
            bad_end = np.zeros(len(a), dtype=bool)
        gaps = np.zeros(len(a), dtype=np.int64)
        for j, i in enumerate(a):
            p = pg[j]
            if bad_end[j] and ends[j].any():
                stats["end_vetoes"] += 1
                if not ends[j].all():
                    p = np.where(ends[j], 0.0, p)
                else:  # nothing but the ending is left: take the cadence note an octave away
                    for c in sorted((cadence[j] - 12, cadence[j] + 12), key=lambda c: abs(c - prev[i])):
                        ok_range = contract.REL_LO <= c <= contract.REL_HI
                        h = pre[j : j + 1] * _M + _code(c - prev[i], end - slot[i])
                        if ok_range and not in_table(table, h)[0]:
                            cadence[j] = c
                            break
            gaps[j] = draw(i, p) + 1
        done = slot[a] + gaps >= end
        for j in np.nonzero(done)[0]:
            tunes[a[j]].append([end, spec.anchor + int(cadence[j])])
        go = np.nonzero(~done)[0]
        if not len(go):
            break
        b = a[go]
        g = gaps[go]
        target = slot[b] + g
        root, qual = chords[target // 8, 0], chords[target // 8, 1]
        f = {k: v[go] for k, v in f.items()}
        f.update(
            mode=np.full(len(b), mode),
            root=root,
            qual=qual,
            tpos=target % 8,
            ct_prev_tgt=np.where(slot[b] < 0, 2, CT[root, qual, prev[b] % 12]),
        )
        pitch_dists = []
        for name in model.pitch_names:
            p = link[go] if name == "link" else model.dist(name, hist[name][b], f, order)
            pitch_dists.append(to_pitch(name, p, f, g - 1))
        pp = combine(pitch_dists, bias_pitch)
        in_span = np.maximum(high[b][:, None], PITCHES[None, :]) - np.minimum(low[b][:, None], PITCHES[None, :]) <= SPAN
        if table is not None:
            run = pre[go][:, None] * _M + _code(PITCHES[None, :] - prev[b][:, None], g[:, None])
            copies = full[go][:, None] & in_table(table, run.ravel()).reshape(run.shape)
        else:
            copies = np.zeros(pp.shape, dtype=bool)
        new = np.zeros(len(b), dtype=np.int64)
        for j, i in enumerate(b):
            p = pp[j] * in_span[j]
            free = p * ~copies[j]
            stats["pitch_draws"] += 1
            stats["copy_mass"] += float(1 - free.sum() / p.sum())
            new[j] = PITCHES[draw(i, free if free.sum() > 0 else p)]
            tunes[i].append([int(target[j]), spec.anchor + int(new[j])])
        for name in model.names:
            sym = symbols(name, g, new, prev[b], target, root, qual)
            hist[name][b] = np.c_[sym + 1, hist[name][b][:, :-1]]
        later = slot[b] >= 0  # the first note makes no transition
        moved = b[later]
        trans[moved] = np.c_[trans[moved][:, 1:], _code(new[later] - prev[moved], g[later])]
        n_trans[moved] += 1
        slot[b], prev[b] = target, new
        ct_prev[b] = CT[root, qual, new % 12]
        low[b], high[b] = np.minimum(low[b], new), np.maximum(high[b], new)
        active = b
    return tunes


def write_piece(model: Model, cfg: dict, spec: contract.Spec, ks, table, stats: dict) -> list[list[list[int]]]:
    """Tunes ``ks`` of ``spec``, tune k from seed ``spec.seed * 1000 + k``. A walk with fewer
    than 8 notes or outside the readable range (contract.readable) is walked again from the same generator."""
    rngs = [np.random.default_rng(spec.seed * 1000 + k) for k in ks]
    out: list = [None] * len(rngs)
    pending = list(range(len(rngs)))
    while pending:
        tunes = walk(model, cfg, spec, [rngs[i] for i in pending], table, stats)
        again = []
        for i, tune in zip(pending, tunes, strict=True):
            if len(tune) >= MIN_NOTES and tune_readable(spec, tune):
                out[i] = tune
            else:
                stats["rewalks"] += 1
                again.append(i)
        pending = again
    return out


def new_stats() -> dict:
    return {"pitch_draws": 0, "copy_mass": 0.0, "end_vetoes": 0, "rewalks": 0}


def own_statistics(tunes_by_piece: dict[int, list], valid: dict) -> dict:
    """The algorithm's own check of its output against the validation passages: notes per
    7 bars, share of chord tones, share of repeated notes, steps and leaps."""
    specs = {s.index: s for s in contract.pieces()}
    n_notes, ct, ivs = [], [], []
    for index, tunes in tunes_by_piece.items():
        spec = specs[index]
        chords = spec.bar_chord_codes()
        for tune in tunes:
            body = tune[:-1]
            n_notes.append(len(body))
            ct += [int(CT[chords[s // 8][0], chords[s // 8][1], (p - spec.anchor) % 12] == 1) for s, p in body]
            ivs += list(np.abs(np.diff([p for _, p in body])))
    ivs = np.array(ivs)
    in7 = valid["slot"] < 56
    known = in7 & (valid["qual"] < 8)
    viv = np.abs(valid["pitch"] - valid["ppitch"])[in7 & (valid["index"] > 0)]
    share = lambda x: {"repeat": float((x == 0).mean()), "step": float(((x > 0) & (x <= 2)).mean()), "leap": float((x > 2).mean())}  # noqa: E731
    return {
        "generated": {"notes_per_7_bars": float(np.mean(n_notes)), "chord_tone_share": float(np.mean(ct)), **share(ivs)},
        "validation": {
            "notes_per_7_bars": float(in7.sum() / valid["n_windows"]),
            "chord_tone_share": float((CT[valid["root"], valid["qual"], valid["pitch"] % 12][known] == 1).mean()),
            **share(viv),
        },
    }


# ---------------------------------------------------------------- commands


def peak_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e9 if sys.platform == "darwin" else 1e6)


def do_train() -> tuple[Model, dict]:
    t0 = time.time()
    model = train(events("train"), list(VIEWPOINTS))
    t_count = time.time() - t0
    table = copy_table()
    t_table = time.time() - t0 - t_count
    val = validate(model, events("valid"))
    cfg = choose(val)
    model.save(MODELS / "model.npz")
    meta = {
        "config": cfg,
        "validation": val,
        "b_grid": B_GRID,
        "song_counts": SONG_COUNTS,
        "seconds": {"count": t_count, "copy_table": t_table, "validate": time.time() - t0 - t_count - t_table},
        "train_seconds": time.time() - t0,
        "copy_runs": int(len(table)),
        "model_bytes_in_memory": model.n_bytes(),
        "peak_gb": peak_gb(),
    }
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"trained in {meta['train_seconds']:.0f} s; chosen {cfg}; peak {meta['peak_gb']:.2f} GB", flush=True)
    return model, meta


def load_or_train() -> tuple[Model, dict]:
    if (MODELS / "model.npz").is_file() and (MODELS / "meta.json").is_file():
        return Model.load(MODELS / "model.npz"), json.loads((MODELS / "meta.json").read_text())
    return do_train()


def do_generate() -> None:
    model, meta = load_or_train()
    table = copy_table()
    t0 = time.time()
    stats = new_stats()
    rows, by_piece = [], {}
    for spec in contract.pieces():
        tunes = write_piece(model, meta["config"], spec, range(contract.TUNES_PER_PIECE), table, stats)
        by_piece[spec.index] = tunes
        for k, tune in enumerate(tunes):
            assert not contract.problems(spec, tune), contract.problems(spec, tune)
            rows.append({"piece": spec.index, "k": k, "tune": tune})
    contract.write_tunes(OUT / "tunes.jsonl", rows)
    seconds = time.time() - t0
    report = {
        "tunes": len(rows),
        "seconds": seconds,
        "rewalks": stats["rewalks"],
        "end_vetoes": stats["end_vetoes"],
        "mean_mass_removed_by_copy_rule": stats["copy_mass"] / max(stats["pitch_draws"], 1),
        "own_statistics": own_statistics(by_piece, events("valid")),
        "peak_gb": peak_gb(),
    }
    (MODELS / "generation.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def do_ablations() -> None:
    """Validation cross-entropy of the two ablations, and the three feature samples: one seed
    under the full model, under order 0-1 contexts only, and without chord conditioning."""
    from common.render import render_mp3

    model, meta = load_or_train()
    table = copy_table()
    valid = events("valid")
    low = choose(meta["validation"], order=1)
    t0 = time.time()
    names = [n for n in VIEWPOINTS if n != "chordtone"]
    free = train(events("train"), names, chord=False)
    seconds = time.time() - t0
    free_val = validate(free, valid)
    free_cfg = choose(free_val)
    spec = contract.pieces()[SAMPLE_PIECE]
    variants = [(model, meta["config"]), (model, low), (free, free_cfg)]
    samples = []
    for i, (m, cfg) in enumerate(variants, start=1):
        tune = write_piece(m, cfg, spec, [SAMPLE_K], table, new_stats())[0]
        assert not contract.problems(spec, tune)
        render_mp3(spec, tune, OUT / "samples" / f"feature-{i}.mp3")
        chords = spec.bar_chord_codes()
        body = tune[:-1]
        ct = np.mean([CT[chords[s // 8][0], chords[s // 8][1], (p - spec.anchor) % 12] == 1 for s, p in body])
        samples.append({"sample": i, "config": cfg, "notes": len(tune), "chord_tone_share": float(ct), "tune": tune})
    out = {
        "full": meta["config"],
        "order_0_1": low,
        "no_chord": free_cfg,
        "no_chord_validation": free_val,
        "no_chord_count_seconds": seconds,
        "samples": samples,
        "peak_gb": peak_gb(),
    }
    (MODELS / "ablations.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "no_chord_validation"}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--ablations", action="store_true")
    args = parser.parse_args()
    if args.train:
        do_train()
    elif args.ablations:
        do_ablations()
    else:
        do_generate()
