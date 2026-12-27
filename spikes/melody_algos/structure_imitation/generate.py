"""structure_imitation: new pitches written onto the rhythm and repetition structure of a real passage.

    python spikes/melody_algos/structure_imitation/generate.py             # out/structure_imitation/tunes.jsonl
    python spikes/melody_algos/structure_imitation/generate.py --tune      # validation bits per note of the pitch model
    python spikes/melody_algos/structure_imitation/generate.py --samples   # the three feature samples (MP3)

For each tune a training passage (the seed) gives its structure only: every bar's onset pattern, the
direction (up, down, same) of every move, and which bars repeat an earlier bar's rhythm and contour. The
pitches are one draw from the product of corpus statistics (scale degree given chord and metric strength,
interval size given direction, chord tones by metric strength, register); a bar that repeats an earlier
bar in the seed is the new tune's earlier bar moved by scale steps. NOTES.md has the details and numbers.

Nothing here reads the judge: no phrase model, no tune statistics, no scoring code, none of the shipped
composer's melody code. The statistics and the table of training runs are built from the training
passages and songs on the first run and kept under models/structure_imitation/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract, data  # noqa: E402
from common.contract import REL_HI, REL_LO, SLOTS_PER_BAR  # noqa: E402

ALGO = "structure_imitation"
OUT = contract.ROOT / "out" / ALGO
MODELS = contract.ROOT / "models" / ALGO

# The pitch model (exponents chosen on the validation passages, see --tune and NOTES.md)
BETA, GAMMA, DELTA = 0.7, 0.3, 0.5  # exponents of the degree, register and chord-tone experts
FIT = "product"  # a repeated bar's move is weighed by the mean ("mean") or the product ("product") of its notes' weights
STRENGTH = np.array([3, 0, 1, 0, 2, 0, 1, 0])  # metric strength of an eighth slot in its bar
LONG = 3  # a note that lasts at least this many eighths is "long" (context of the degree table)
GAP_EDGES = [2, 3, 5]  # eighths since the previous onset: 1 | 2 | 3-4 | 5+ (context of the interval table)
MAX_LEAP = 12
KAPPA = 20.0  # back-off weight of the degree table
TONES = {0: (0, 4, 7), 1: (0, 3, 7), 2: (0, 4, 7, 11), 3: (0, 3, 7, 10), 4: (0, 4, 7, 10),
         5: (0, 3, 6), 6: (0, 5, 7), 7: (0, 4, 8)}  # chord tones per quality index  # fmt: skip
SCALE = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}
MODE = {"major": 0, "minor": 1}

# The tune
SUNG_BARS = 7  # the eighth bar is the contract's held cadence note
HALF_WINDOW = 9  # every pitch within this many semitones of the tune's centre (an octave and a half)
SHIFTS = range(-4, 5)  # scale steps a repeated bar may move by
MISMATCH = 0.01  # weight of a repeated bar whose first note breaks the seed's direction

# The seed
SEED_MIN_NOTES = 14  # in the seven sung bars
SEED_MAX_EMPTY_BARS = 1
SEED_MAX_SPAN = 9  # widest walk, in moves, that the seed's directions force
SEED_COPIED_BARS = (1, 4)  # at least one bar repeats an earlier bar; at most four of the six do
MIN_POOL_SONGS = 60  # widen to seeds with nearer-miss chord changes until this many songs
REALISATIONS = 8  # tries per seed when a realisation is rejected by the copy guard
RUN = 11  # no run of this many notes may equal a run of a training song

P = np.arange(REL_LO, REL_HI + 1)  # the pitch axis, relative to the anchor
NP = len(P)


# ---------------------------------------------------------------------------- corpus statistics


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
    for a, b in zip(edges[:-1], edges[1:]):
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
            same = (w["root"][i, 8 * j] == w["root"][i, 8 * src]) and (w["quality"][i, 8 * j] == w["quality"][i, 8 * src])
            cnt[int(same), int(bars[src][2] == bars[j][2])] += 1
    return cnt[:, 1] / cnt.sum(1)


def learn() -> dict:
    """The corpus statistics, from the training passages only."""
    w = data.windows("train")
    n = note_table(w)
    # scale degree given mode, chord and (metric strength, long note), backed off to the chord's root, then the mode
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
    np.add.at(ivl_cnt, ((n["ivl"][step] > 0).astype(int), n["gap"][step], np.abs(n["ivl"][step])), 1)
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
        np.add.at(ct, (n["strength"][m], np.isin((n["pit"][m] - n["root"][m]) % 12, tones).astype(int)), 1)
    # the share of passages whose every note is in the scale or in its chord
    off = np.ones(len(n["pit"]), bool)
    for name, mode in MODE.items():
        off &= ~((n["mode"] == mode) & np.isin(n["pit"] % 12, SCALE[name]))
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


def kernels(stats: dict, by_gap: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Weights of a move [from, to]: per (direction + 1, gap class) the interval's size given the
    direction (the identity for a repeated note); and, with the direction left free, by size alone."""
    ivl = interval_table(stats["ivl_cnt"], by_gap)
    delta = P[None, :] - P[:, None]
    size = np.minimum(np.abs(delta), MAX_LEAP)
    kern = np.zeros((3, 4, NP, NP))
    for g in range(4):
        kern[0, g] = np.where((delta < 0) & (delta >= -MAX_LEAP), ivl[0, g, size], 0.0)
        kern[1, g] = np.eye(NP)
        kern[2, g] = np.where((delta > 0) & (delta <= MAX_LEAP), ivl[1, g, size], 0.0)
    free = np.where(np.abs(delta) <= MAX_LEAP, stats["unsigned"][size], 0.0)
    return kern, free


def interval_table(ivl_cnt: np.ndarray, by_gap: bool = True) -> np.ndarray:
    """P(size | direction, gap class), sizes 1..MAX_LEAP (index 0 is unused and zero)."""
    cnt = ivl_cnt if by_gap else np.broadcast_to(ivl_cnt.sum(1, keepdims=True), ivl_cnt.shape)
    cnt = cnt + 0.5
    cnt[:, :, 0] = 0
    return cnt / cnt.sum(-1, keepdims=True)


def train_run_keys(lines: list[bytes]) -> np.ndarray:
    """Sorted keys of every RUN-note run (intervals and onset gaps) of the training songs."""
    parts = []
    for line in lines:
        notes = json.loads(line)["notes"]
        parts.append(run_keys([x[0] for x in notes], [x[2] for x in notes]))
    return np.unique(np.concatenate(parts))


def load_model(lines: list[bytes]) -> tuple[dict, np.ndarray, float]:
    """(statistics, training run keys, seconds spent building them now); built once, then read."""
    MODELS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not (MODELS / "stats.npz").is_file():
        np.savez_compressed(MODELS / "stats.npz", **learn())
    if not (MODELS / "runs11.npy").is_file():
        np.save(MODELS / "runs11.npy", train_run_keys(lines))
    built = time.time() - t0
    with np.load(MODELS / "stats.npz") as z:
        stats = {k: z[k] for k in z.files}
    stats["kern"], stats["free"] = kernels(stats)
    return stats, np.load(MODELS / "runs11.npy"), built


# ---------------------------------------------------------------------------- copy guard

_MULT = np.random.default_rng(11).integers(1, 2**62, size=2 * (RUN - 1), dtype=np.uint64) * np.uint64(2) + np.uint64(1)


def run_rows(onsets, pitches) -> np.ndarray:
    """One row per run of RUN notes: its intervals, then its onset gaps (sixteenths)."""
    o, p = np.asarray(onsets, dtype=np.int64), np.asarray(pitches, dtype=np.int64)
    if len(p) < RUN:
        return np.zeros((0, 2 * (RUN - 1)), dtype=np.int64)
    return np.concatenate([sliding_window_view(np.diff(p), RUN - 1), sliding_window_view(np.diff(o), RUN - 1)], axis=1)


def run_keys(onsets, pitches) -> np.ndarray:
    return (run_rows(onsets, pitches).astype(np.uint64) * _MULT).sum(1, dtype=np.uint64)


def tune_runs(tune) -> tuple[list[int], list[int]]:
    return [2 * s for s, _ in tune], [p for _, p in tune]


def in_training(tune, table: np.ndarray) -> bool:
    """Whether some RUN-note run of the tune is a run of a training song (by key)."""
    mine = run_keys(*tune_runs(tune))
    if not len(mine):
        return False
    at = np.searchsorted(table, mine).clip(max=len(table) - 1)
    return bool((table[at] == mine).any())


def copies_seed(tune, seed_runs: frozenset[bytes]) -> bool:
    """Exact: whether some RUN-note run of the tune is a run of its seed (passage or whole song)."""
    return any(r.tobytes() in seed_runs for r in run_rows(*tune_runs(tune)))


# ---------------------------------------------------------------------------- the seed's structure


@dataclass(frozen=True)
class Structure:
    """What a tune takes from its seed: no pitch."""

    window: int  # row of the training passages
    slots: tuple[int, ...]  # onsets of the seven sung bars
    dirs: tuple[int, ...]  # direction of the move into each note (0 for the first)
    bars: tuple[tuple[int, int], ...]  # per bar, its notes [a, b)
    src: tuple[int, ...]  # per bar, the earlier bar it repeats (rhythm and contour), or -1
    group: tuple[int, ...]  # per repeating bar, the first bar of its run of repeating bars, or -1
    span: int  # the widest walk its directions force, in moves

    @property
    def copied(self) -> int:
        return sum(s >= 0 for s in self.src)


@lru_cache(maxsize=None)
def structure(window: int) -> Structure:
    row = data.windows("train")["pitch"][window, : SUNG_BARS * SLOTS_PER_BAR]
    slots = np.nonzero(row != data.NO_ONSET)[0]
    pit = row[slots].astype(int)
    dirs = np.r_[0, np.sign(np.diff(pit))].astype(int) if len(pit) else np.zeros(0, int)
    bars, pattern, contour = [], [], []
    for b in range(SUNG_BARS):
        a, e = np.searchsorted(slots, [SLOTS_PER_BAR * b, SLOTS_PER_BAR * (b + 1)])
        bars.append((int(a), int(e)))
        pattern.append(tuple((slots[a:e] % SLOTS_PER_BAR).tolist()))
        contour.append(tuple(dirs[a + 1 : e].tolist()))
    src, group = [-1] * SUNG_BARS, [-1] * SUNG_BARS
    for b in range(1, SUNG_BARS):
        if len(pattern[b]) < 3:
            continue
        cands = [c for c in range(b) if pattern[c] == pattern[b] and contour[c] == contour[b]]
        if not cands:
            continue
        nxt = src[b - 1] + 1
        if src[b - 1] >= 0 and nxt in cands and nxt < group[b - 1]:  # a run of bars repeats a run of bars
            src[b], group[b] = nxt, group[b - 1]
        else:
            src[b], group[b] = cands[0], b
    walk = np.cumsum(dirs) if len(dirs) else np.zeros(1, int)
    return Structure(
        window, tuple(slots.tolist()), tuple(dirs.tolist()), tuple(bars), tuple(src), tuple(group),
        int(walk.max() - walk.min()),
    )  # fmt: skip


def usable(st: Structure) -> bool:
    empty = sum(a == b for a, b in st.bars)
    return (
        len(st.slots) >= SEED_MIN_NOTES
        and empty <= SEED_MAX_EMPTY_BARS
        and st.span <= SEED_MAX_SPAN
        and SEED_COPIED_BARS[0] <= st.copied <= SEED_COPIED_BARS[1]
    )


def seed_pool(spec: contract.Spec) -> tuple[dict[int, list[int]], int, int]:
    """Usable seeds for a piece, by song: passages of its mode whose chords change at the same bars,
    widened to the nearest misses while fewer than MIN_POOL_SONGS songs have one. Also returns the
    widest distance taken and the number of passages at distance 0."""
    w = data.windows("train")
    n_slots = SUNG_BARS * SLOTS_PER_BAR
    change = np.zeros((len(w["mode"]), n_slots), bool)
    change[:, 1:] = (w["root"][:, 1:n_slots] != w["root"][:, : n_slots - 1]) | (
        w["quality"][:, 1:n_slots] != w["quality"][:, : n_slots - 1]
    )
    codes = spec.bar_chord_codes()
    want = np.zeros(n_slots, bool)
    for b in range(1, SUNG_BARS):
        want[SLOTS_PER_BAR * b] = codes[b] != codes[b - 1]
    dist = (change != want).sum(1)  # chord changes the seed has and the piece lacks, or the reverse
    dist[w["mode"] != MODE[spec.mode]] = 10**6
    pool: dict[int, list[int]] = {}
    exact = 0
    for d in range(0, n_slots):
        for i in np.nonzero(dist == d)[0].tolist():
            if usable(structure(i)):
                pool.setdefault(int(w["song"][i]), []).append(i)
                exact += d == 0
        if len(pool) >= MIN_POOL_SONGS:
            return pool, d, exact
    raise SystemExit(f"piece {spec.index}: too few seeds")


# ---------------------------------------------------------------------------- writing the pitches


class Infeasible(Exception):
    pass


def scale_shift(p: int, k: int, scale: tuple[int, ...]) -> int:
    """Relative pitch ``p`` moved by ``k`` scale steps (a note off the scale keeps its sharpening)."""
    octave, pc = divmod(p, 12)
    idx = max(i for i, s in enumerate(scale) if s <= pc)
    o2, i2 = divmod(octave * 7 + idx + k, 7)
    return o2 * 12 + scale[i2] + (pc - scale[idx])


def realise(spec: contract.Spec, st: Structure, stats: dict, rng: np.random.Generator) -> tuple[list[list[int]], dict]:
    """A tune for ``spec`` on the structure ``st``; also what happened on the way.

    The free notes are one draw from the product of all their weights (each note's pitch weight, each
    move's interval weight in the seed's direction), made exactly with backward messages, so a note
    is chosen knowing what the notes after it need."""
    mode, scale = MODE[spec.mode], SCALE[spec.mode]
    codes = spec.bar_chord_codes()
    tones = [sorted({(pc - spec.tonic_pc) % 12 for pc in pcs}) for pcs in spec.bar_chord_pcs()]
    n = len(st.slots)
    last_slot = SUNG_BARS * SLOTS_PER_BAR
    gap_out = [b - a for a, b in zip(st.slots, st.slots[1:])] + [last_slot - st.slots[-1]]
    gap = np.digitize([9] + gap_out[:-1], GAP_EDGES)

    # the tune's register: a centre drawn from where real passages lie, and a window around it
    centre = int(rng.choice(P, p=stats["centre"][mode]))
    centre = int(np.clip(centre, REL_LO + HALF_WINDOW, REL_HI - HALF_WINDOW))
    inside = np.abs(P - centre) <= HALF_WINDOW
    # most real passages keep to the scale and their chords: so does this tune, as often as they do
    diatonic = bool(rng.random() < stats["diatonic"][mode])

    # the weight of each pitch for each note: degree given chord and metre, register, chord tone given metre
    E = np.zeros((n, NP))
    for t, slot in enumerate(st.slots):
        bar, strength = slot // SLOTS_PER_BAR, STRENGTH[slot % SLOTS_PER_BAR]
        e = stats["deg"][mode, codes[bar][0], codes[bar][1], strength * 2 + (gap_out[t] >= LONG), P % 12] ** BETA
        e = e * stats["reg"][mode, np.clip(P - centre, -20, 20) + 20] ** GAMMA
        e = e * stats["ct"][strength, np.isin(P % 12, tones[bar]).astype(int)] ** DELTA
        allowed = inside & (np.isin(P % 12, scale) | np.isin(P % 12, tones[bar])) if diatonic else inside
        E[t] = np.where(allowed, e, 0.0)

    def step(t: int, free: bool = False) -> np.ndarray:
        """Weight of each move [pitch of note t-1, pitch of note t]: the interval's size given the
        seed's direction there (any direction when ``free``), times the weight of the pitch reached."""
        kern = stats["free"] if free else stats["kern"][st.dirs[t] + 1, gap[t]]
        return kern * E[t][None, :]

    def scaled(v: np.ndarray) -> np.ndarray:
        return v / v.max() if v.max() > 0 else v

    # the ending: the last sung note should reach the contract's cadence note by a likely interval
    cad = np.array([spec.cadence_pitch(spec.anchor + int(p)) - spec.anchor for p in P])
    ending = np.where(np.abs(cad - centre) <= HALF_WINDOW, stats["unsigned"][np.minimum(np.abs(cad - P), MAX_LEAP)], 0.0)

    # units, left to right: runs of free notes, and runs of bars that repeat earlier bars
    units: list[tuple[str, int, int, list[int]]] = []
    for b, (a, e) in enumerate(st.bars):
        if a == e:
            continue
        if st.src[b] < 0:
            if units and units[-1][0] == "free":
                units[-1] = ("free", units[-1][1], e, [])
            else:
                units.append(("free", a, e, []))
        elif units and units[-1][0] == "copy" and st.group[units[-1][3][0]] == st.group[b]:
            units[-1] = ("copy", units[-1][1], e, units[-1][3] + [b])
        else:
            units.append(("copy", a, e, [b]))

    pitch = [0] * n  # relative pitches
    info = {"relaxed": 0, "junction_misses": 0, "shifts": [], "shift_same_chords": [], "centre": centre, "diatonic": diatonic}
    messages: dict[int, list[np.ndarray]] = {}

    def backward(u: int) -> list[np.ndarray]:
        """For the free unit u: per note and pitch, the weight of everything the unit still has to write."""
        if u not in messages:
            _, a, e, _ = units[u]
            msg = [np.ones(NP)] * (e - a)
            msg[-1] = ending if e == n else np.ones(NP)
            for t in range(e - 1, a, -1):
                msg[t - a - 1] = scaled(step(t) @ msg[t - a])
            messages[u] = msg
        return messages[u]

    def entry(u: int) -> np.ndarray:
        """Per pitch of the note before unit u: the weight of what follows it."""
        if u == len(units):
            return ending
        if units[u][0] == "copy":
            return np.ones(NP)
        return scaled(step(units[u][1]) @ backward(u)[0])

    for u, (kind, a, e, bars) in enumerate(units):
        if kind == "free":
            msg = backward(u)
            for t in range(a, e):
                if t == 0:
                    wgt = E[0] * msg[0]
                else:
                    q = pitch[t - 1] - REL_LO
                    wgt = step(t)[q] * msg[t - a]
                    if wgt.sum() <= 0 and t == a:  # the seed's direction cannot be kept after a repeated bar
                        wgt = step(t, free=True)[q] * msg[0]
                        info["relaxed"] += 1
                if wgt.sum() <= 0:
                    raise Infeasible
                pitch[t] = int(rng.choice(P, p=wgt / wgt.sum()))
        else:
            # one move, in scale steps, for the whole run of repeating bars
            source = [t for b in bars for t in range(*st.bars[st.src[b]])]
            same_chords = all(codes[b] == codes[st.src[b]] for b in bars)
            literal = stats["literal"][int(same_chords)]
            q, d = pitch[a - 1], st.dirs[a]
            ahead = entry(u + 1)
            options, base, after, kept = [], [], [], []
            for k in SHIFTS:
                new = [scale_shift(pitch[t], k, scale) for t in source]
                if any(abs(p - centre) > HALF_WINDOW for p in new):
                    continue
                if any(np.sign(y - x) != np.sign(pitch[j] - pitch[i]) for x, y, i, j in zip(new, new[1:], source, source[1:])):
                    continue  # the move would flatten a step: the contour must stay
                each = np.array([E[t][p - REL_LO] for t, p in zip(range(a, e), new)])
                if each.min() <= 0:
                    continue  # a note the tune may not use
                fit = float(np.exp(np.log(each).mean() if FIT == "mean" else np.log(each).sum()))
                keeps = int(np.sign(new[0] - q)) == d and abs(new[0] - q) <= MAX_LEAP
                size = min(abs(new[0] - q), MAX_LEAP)
                join = stats["kern"][d + 1, gap[a], q - REL_LO, new[0] - REL_LO] if keeps else MISMATCH * stats["unsigned"][size]
                prior = literal if k == 0 else (1 - literal) / (len(SHIFTS) - 1)
                options.append((k, new))
                kept.append(keeps)
                base.append(prior * fit * join)
                after.append(ahead[new[-1] - REL_LO])
            if not options:
                raise Infeasible
            wgt = np.array(base) * np.array(after)
            if wgt.sum() <= 0:  # nothing that follows can keep the seed's direction: the next note is freed
                wgt = np.array(base)
            pick = int(rng.choice(len(options), p=wgt / wgt.sum()))
            k, new = options[pick]
            pitch[a:e] = new
            info["shifts"].append(k)
            info["shift_same_chords"].append(bool(same_chords))
            info["junction_misses"] += not kept[pick]

    tune = [[int(s), spec.anchor + int(p)] for s, p in zip(st.slots, pitch)]
    tune.append([last_slot, int(spec.cadence_pitch(tune[-1][1]))])
    return tune, info


# ---------------------------------------------------------------------------- checks of a finished tune


def repeats_as_seed(spec: contract.Spec, st: Structure, tune) -> bool:
    """Whether the tune's bars repeat as the seed's did: the seed's onsets, each bar's contour the
    seed's, and every bar that repeated an earlier bar a scale-step move of the tune's earlier bar."""
    sung, scale = tune[:-1], SCALE[spec.mode]
    if tuple(s for s, _ in sung) != st.slots:
        return False
    rel = [p - spec.anchor for _, p in sung]
    for b, (a, e) in enumerate(st.bars):
        if tuple(int(np.sign(y - x)) for x, y in zip(rel[a:e], rel[a + 1 : e])) != st.dirs[a + 1 : e]:
            return False
        if st.src[b] >= 0:
            sa, se = st.bars[st.src[b]]
            if not any([scale_shift(p, k, scale) for p in rel[sa:se]] == rel[a:e] for k in SHIFTS):
                return False
    return True


def direction_share(st: Structure, tune) -> tuple[int, int]:
    """(moves that go the seed's way, moves) over the sung bars."""
    got = [int(np.sign(b[1] - a[1])) for a, b in zip(tune[:-2], tune[1:-1])]
    return sum(g == d for g, d in zip(got, st.dirs[1:])), len(got)


# ---------------------------------------------------------------------------- generation


class Generator:
    def __init__(self) -> None:
        self.lines = (data.DATA / "songs_train.jsonl").read_bytes().splitlines()
        self.stats, self.table, self.built_s = load_model(self.lines)
        self.w = data.windows("train")
        self.counts = {
            "realisations": 0, "unreadable_rejects": 0, "seed_copy_rejects": 0, "training_copy_rejects": 0,
            "infeasible": 0, "seeds_dropped": 0,
        }  # fmt: skip

    @lru_cache(maxsize=None)  # noqa: B019
    def seed_runs(self, window: int) -> frozenset[bytes]:
        """Every RUN-note run of the seed's passage (all eight bars) and of the seed's whole song."""
        row = self.w["pitch"][window]
        slots = np.nonzero(row != data.NO_ONSET)[0]
        rows = [run_rows(2 * slots, row[slots].astype(int))]
        song_index = int(self.w["song"][window])
        song = json.loads(self.lines[song_index])
        assert song["name"] == str(self.w["names"][song_index])
        rows.append(run_rows([x[0] for x in song["notes"]], [x[2] for x in song["notes"]]))
        return frozenset(r.tobytes() for part in rows for r in part)

    def write(self, spec: contract.Spec, st: Structure, rng: np.random.Generator):
        """A realisation of ``st`` that the judges can read and that passes the copy guard, or None."""
        for _ in range(REALISATIONS):
            self.counts["realisations"] += 1
            try:
                tune, info = realise(spec, st, self.stats, rng)
            except Infeasible:
                self.counts["infeasible"] += 1
                continue
            if not contract.readable(spec, [p for _, p in tune]):  # the contract's range, by the tune's own median
                self.counts["unreadable_rejects"] += 1
            elif copies_seed(tune, self.seed_runs(st.window)):
                self.counts["seed_copy_rejects"] += 1
            elif in_training(tune, self.table):
                self.counts["training_copy_rejects"] += 1
            else:
                return tune, info
        return None

    def piece(self, spec: contract.Spec, n: int) -> list[dict]:
        pool, widest, exact = seed_pool(spec)
        free_songs = sorted(pool)
        rows = []
        for k in range(n):
            rng = np.random.default_rng(spec.seed * 1000 + k)
            while True:
                song = free_songs.pop(int(rng.integers(len(free_songs))))  # a seed's song serves one tune of a piece
                st = structure(int(rng.choice(pool[song])))
                made = self.write(spec, st, rng)
                if made is not None:
                    break
                self.counts["seeds_dropped"] += 1
            tune, info = made
            rows.append({
                "piece": spec.index, "k": k, "tune": tune, "seed_window": st.window, "seed_song": song,
                "pool_songs": len(pool), "pool_exact_passages": exact, "pool_widest_distance": widest, **info,
            })  # fmt: skip
        return rows


def own_checks(gen: Generator, rows: list[dict]) -> dict:
    """The builder's own checks of the finished tunes (asserted) and its own measurements."""
    specs = contract.pieces()
    bad = [(r["piece"], r["k"], contract.problems(specs[r["piece"]], r["tune"])) for r in rows]
    assert not [b for b in bad if b[2]], [b for b in bad if b[2]]
    repeats = [repeats_as_seed(specs[r["piece"]], structure(r["seed_window"]), r["tune"]) for r in rows]
    assert all(repeats), "a tune's bars do not repeat as its seed's did"
    assert not any(copies_seed(r["tune"], gen.seed_runs(r["seed_window"])) for r in rows), "an 11-note run of a seed"
    for spec in specs:
        mine = [r for r in rows if r["piece"] == spec.index]
        assert len({r["seed_window"] for r in mine}) == len(mine) == len({r["seed_song"] for r in mine})
        assert len({json.dumps(r["tune"]) for r in mine}) == len(mine)
    same_pitch, same_ivl, notes, moves, follow, steps, moving = 0, 0, 0, 0, 0, 0, 0
    span, count, clean = [], [], []
    tone_by_strength = np.zeros((4, 2))
    in_scale = 0
    for r in rows:
        spec, st = specs[r["piece"]], structure(r["seed_window"])
        seed = gen.w["pitch"][st.window][list(st.slots)].astype(int)
        rel = np.array([p - spec.anchor for _, p in r["tune"][:-1]])
        same_pitch += int((rel == seed).sum())  # chance level expected: the seed's pitches are never read
        same_ivl += int((np.diff(rel) == np.diff(seed)).sum())
        notes += len(rel)
        f, m = direction_share(st, r["tune"])
        follow, moves = follow + f, moves + m
        size = np.abs(np.diff(rel))
        steps, moving = steps + int(((size > 0) & (size <= 2)).sum()), moving + int((size > 0).sum())
        allp = [p for _, p in r["tune"]]
        span.append(max(allp) - min(allp))
        count.append(len(allp))
        pcs = spec.bar_chord_pcs()
        tone = np.array([p % 12 in pcs[s // SLOTS_PER_BAR] for s, p in r["tune"][:-1]])
        np.add.at(tone_by_strength, (STRENGTH[np.array(st.slots) % SLOTS_PER_BAR], tone.astype(int)), 1)
        scale = np.isin(rel % 12, SCALE[spec.mode])
        in_scale += int(scale.sum())
        clean.append(bool((scale | tone).all()))
    units = [(k, same) for r in rows for k, same in zip(r["shifts"], r["shift_same_chords"])]
    literal = [float(np.mean([k == 0 for k, same in units if same == flag])) for flag in (False, True)]
    by_piece = lambda key: {str(s.index): next(r[key] for r in rows if r["piece"] == s.index) for s in specs}  # noqa: E731
    return {
        "tunes": len(rows),
        "valid": 1.0,
        "bars_repeat_as_seed": float(np.mean(repeats)),
        "tunes_with_an_11_note_run_of_their_seed": 0,
        "moves_in_the_seed_direction": follow / moves,
        "notes_equal_to_the_seed_pitch": same_pitch / notes,
        "intervals_equal_to_the_seed_interval": same_ivl / moves,
        "repeated_bars_per_tune_mean": float(np.mean([structure(r["seed_window"]).copied for r in rows])),
        "repeat_units": len(units),
        "repeat_units_literal_chords_differ_and_same": literal,
        "repeat_units_by_chords_differ_and_same": [sum(not same for _, same in units), sum(same for _, same in units)],
        "repeat_units_first_note_against_seed_direction": sum(r["junction_misses"] for r in rows),
        "free_notes_with_direction_relaxed": sum(r["relaxed"] for r in rows),
        "notes_per_tune_pct_5_50_95": [float(x) for x in np.percentile(count, [5, 50, 95])],
        "range_semitones_pct_5_50_95_max": [float(x) for x in np.percentile(span, [5, 50, 95, 100])],
        "chord_tone_share_by_metric_strength_0_to_3": (tone_by_strength[:, 1] / tone_by_strength.sum(1)).round(3).tolist(),
        "scale_tone_share": in_scale / notes,
        "tunes_all_in_scale_or_chord": float(np.mean(clean)),
        "steps_among_moves_that_change_pitch": steps / moving,
        "pool_songs_by_piece": by_piece("pool_songs"),
        "pool_exact_passages_by_piece": by_piece("pool_exact_passages"),
        "pool_widest_distance_by_piece": by_piece("pool_widest_distance"),
        **gen.counts,
    }


def generate(n: int) -> None:
    t0 = time.time()
    gen = Generator()
    t1 = time.time()
    rows = [row for spec in contract.pieces() for row in gen.piece(spec, n)]
    t2 = time.time()
    checks = own_checks(gen, rows)
    contract.write_tunes(OUT / "tunes.jsonl", ({"piece": r["piece"], "k": r["k"], "tune": r["tune"]} for r in rows))
    (OUT / "seeds.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "tune"}) + "\n" for r in rows))
    checks.update(model_build_s=round(gen.built_s, 1), load_s=round(t1 - t0 - gen.built_s, 1), write_s=round(t2 - t1, 1))
    (OUT / "own_checks.json").write_text(json.dumps(checks, indent=1) + "\n")
    print(json.dumps(checks, indent=1))
    print(len(rows), "tunes ->", OUT / "tunes.jsonl")


# ---------------------------------------------------------------------------- feature samples


def samples() -> None:
    """One seed's structure on a major piece, on a minor piece, and a second time on the major piece.
    The seed is chosen by its structure alone: among the first major piece's exact-match seeds, the one
    with a two-bar unit repeated and the note count nearest the corpus median (ties: the first)."""
    from common.render import render_mp3

    gen = Generator()
    specs = contract.pieces()
    major = next(s for s in specs if s.mode == "major")
    minor = next(s for s in specs if s.mode == "minor")
    pool, _, _ = seed_pool(major)
    median = float(np.median((gen.w["pitch"][:, : SUNG_BARS * SLOTS_PER_BAR] != data.NO_ONSET).sum(1)))
    cands = sorted(i for windows in pool.values() for i in windows)
    two_bar = [i for i in cands if any(sum(g == h for h in structure(i).group) >= 2 for g in set(structure(i).group) - {-1})]
    seed = min(two_bar, key=lambda i: (abs(len(structure(i).slots) - median), i))
    st = structure(seed)
    out, rows = OUT / "samples", []
    for name, spec, sub in (("feature-1", major, 900), ("feature-2", minor, 900), ("feature-3", major, 901)):
        made = gen.write(spec, st, np.random.default_rng(spec.seed * 1000 + sub))
        assert made is not None
        tune, info = made
        assert not contract.problems(spec, tune) and repeats_as_seed(spec, st, tune)
        assert not copies_seed(tune, gen.seed_runs(seed))
        render_mp3(spec, tune, out / f"{name}.mp3")
        rows.append({"sample": name, "piece": spec.index, "seed_window": seed, "tune": tune, **info})
        print(name, "piece", spec.index, spec.scale, "shifts", info["shifts"], out / f"{name}.mp3")
    described = {
        "seed_window": seed, "seed_song": str(gen.w["names"][int(gen.w["song"][seed])]), "seed_first_bar": int(gen.w["bar"][seed]),
        "onsets_per_bar": [[s % SLOTS_PER_BAR for s in st.slots[a:e]] for a, e in st.bars],
        "bar_repeats_bar": list(st.src), "directions": list(st.dirs),
    }  # fmt: skip
    (out / "feature_tunes.json").write_text(json.dumps({"seed": described, "samples": rows}, indent=1) + "\n")
    print(json.dumps(described))


# ---------------------------------------------------------------------------- validation of the pitch model


def passage_terms(stats: dict, w: dict, i: int):
    """For passage i of ``w``: its pitches, the kernel index of each move, and per note the three
    log weights over the pitch axis (degree, register, chord tone); None if it leaps over an octave."""
    row = w["pitch"][i]
    slots = np.nonzero(row != data.NO_ONSET)[0]
    pit = row[slots].astype(int)
    if len(pit) < 2 or np.abs(np.diff(pit)).max() > MAX_LEAP:
        return None
    mode, med = int(w["mode"][i]), int(np.floor(np.median(pit)))
    gap_out = np.r_[np.diff(slots), len(row) - slots[-1]]
    gap = np.digitize(np.r_[9, gap_out[:-1]], GAP_EDGES)
    strength = STRENGTH[slots % SLOTS_PER_BAR]
    root, qual = w["root"][i, slots].astype(int), w["quality"][i, slots].astype(int)
    deg = np.log(stats["deg"][mode, root[:, None], qual[:, None], (strength * 2 + (gap_out >= LONG))[:, None], P[None, :] % 12])
    reg = np.broadcast_to(np.log(stats["reg"][mode, np.clip(P - med, -20, 20) + 20]), deg.shape)
    ct = np.zeros(deg.shape)
    for t in range(len(pit)):
        if int(qual[t]) in TONES:
            ct[t] = np.log(stats["ct"][strength[t], np.isin((P - root[t]) % 12, TONES[int(qual[t])]).astype(int)])
    return pit - REL_LO, np.sign(np.r_[0, np.diff(pit)]) + 1, gap, deg, reg, ct


def passage_bits(stats: dict, terms: list, beta: float, gamma: float, delta: float, whole: bool) -> float:
    """Bits per note of real passages' pitches given their rhythm, directions and chords. ``whole``:
    under the product of all weights over the whole passage (the model that writes the tunes);
    otherwise note by note, each move normalised on its own."""
    bits, notes = 0.0, 0
    kern = stats["kern"]
    for idx, d, gap, deg, reg, ct in terms:
        E = np.exp(beta * deg + gamma * reg + delta * ct)
        n = len(idx)
        if whole:
            fwd, logz = E[0], 0.0
            path = np.log(E[np.arange(n), idx]).sum()
            for t in range(1, n):
                fwd = (fwd @ kern[d[t], gap[t]]) * E[t]
                tot = fwd.sum()
                fwd, logz = fwd / tot, logz + np.log(tot)
                path += np.log(kern[d[t], gap[t], idx[t - 1], idx[t]])
            bits += -(path - logz) / np.log(2)
        else:
            lp = np.log(E[0, idx[0]] / E[0].sum())
            for t in range(1, n):
                if d[t] != 1:
                    rowp = kern[d[t], gap[t], idx[t - 1]] * E[t]
                    lp += np.log(rowp[idx[t]] / rowp.sum())
            bits += -lp / np.log(2)
        notes += n
    return bits / notes


def tune_on_validation() -> None:
    """Prints the numbers the settings were chosen with (and the corpus numbers NOTES.md quotes)."""
    stats = learn()
    stats["kern"], stats["free"] = kernels(stats)
    w = data.windows("valid")
    print("literal repeat share [chords differ, chords same]:", np.round(stats["literal"], 3))
    print("passages that keep to the scale and their chords [major, minor]:", np.round(stats["diatonic"], 3))
    print("chord-tone share by metric strength 0..3:", np.round(stats["ct"][:, 1], 3))
    n = note_table(data.windows("train"))
    moving = ~n["first"] & (n["ivl"] != 0)
    print("moves of one or two semitones among moves that change pitch:", round(float((np.abs(n["ivl"][moving]) <= 2).mean()), 3))
    terms = [t for t in (passage_terms(stats, w, i) for i in range(len(w["mode"]))) if t is not None]
    print("validation passages scored:", len(terms), "of", len(w["mode"]), "notes:", sum(len(t[0]) for t in terms))
    flat = dict(stats)
    flat["kern"], flat["free"] = kernels(stats, by_gap=False)
    for label, s, exps in (
        ("interval size given direction only", flat, (0, 0, 0)),
        ("interval size given direction and gap", stats, (0, 0, 0)),
        ("all experts, exponents 1, no gap context", flat, (1, 1, 1)),
        ("all experts, exponents 1", stats, (1, 1, 1)),
    ):
        print(f"{label:42s} note by note {passage_bits(s, terms, *exps, False):.4f}  whole passage {passage_bits(s, terms, *exps, True):.4f}")
    sub = terms[::4]
    results = []
    for beta in (0.5, 0.6, 0.7, 0.8, 1.0):
        for gamma in (0.1, 0.2, 0.3, 0.4, 0.5, 0.75):
            for delta in (0.0, 0.25, 0.5, 0.75, 1.0):
                a, b = passage_bits(stats, sub, beta, gamma, delta, False), passage_bits(stats, sub, beta, gamma, delta, True)
                results.append((b, a, beta, gamma, delta))
                print(f"beta {beta:.2f} gamma {gamma:.2f} delta {delta:.2f}  note by note {a:.4f}  whole passage {b:.4f}", flush=True)
    print("best whole passage (bits, note-by-note bits, beta, gamma, delta), a quarter of the passages:")
    for r in sorted(results)[:5]:
        print("  ", tuple(round(x, 4) for x in r))
    print("best note by note:", tuple(round(x, 4) for x in min(results, key=lambda r: r[1])))
    print(f"chosen ({BETA}, {GAMMA}, {DELTA}), all passages: note by note {passage_bits(stats, terms, BETA, GAMMA, DELTA, False):.4f}"
          f"  whole passage {passage_bits(stats, terms, BETA, GAMMA, DELTA, True):.4f}")  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=contract.TUNES_PER_PIECE)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--samples", action="store_true")
    args = parser.parse_args()
    if args.tune:
        tune_on_validation()
    elif args.samples:
        samples()
    else:
        generate(args.n)
