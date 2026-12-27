"""skeleton_embellish: a frame of two notes per bar first, the decoration between them second.

    python spikes/melody_algos/skeleton_embellish/generate.py            # writes out/skeleton_embellish/tunes.jsonl
    python spikes/melody_algos/skeleton_embellish/generate.py --report   # own measurements of those tunes, none written
    python spikes/melody_algos/skeleton_embellish/generate.py --samples  # the three feature samples
    python spikes/melody_algos/skeleton_embellish/generate.py --fit      # how the context chains were chosen
    python spikes/melody_algos/skeleton_embellish/generate.py --tune     # how the temperatures were chosen

Both levels are tables of counts with interpolated back-off (Witten-Bell), counted on
``data.windows("train")`` at every run (a few seconds); nothing is trained by gradient. The only
file kept is the list of 11-note runs of the training songs, for the copy cap. See NOTES.md.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract, data  # noqa: E402

ALGO = "skeleton_embellish"
MODELS = contract.ROOT / "models" / ALGO
OUT = contract.ROOT / "out" / ALGO

# ---- the skeleton alphabet -------------------------------------------------------------------
# One token per half bar (slots 0 and 4 of each bar): REST = nothing has sounded yet;
# otherwise (pitch relative to the anchor, flag): flag 1 = a note starts on this slot,
# flag 0 = the note sounding here started earlier (held over, or an anticipation inside the fill).
REST, START, V_SK = 0, 65, 65  # START pads the two-token history before the passage
P_LO, P_HI = contract.REL_LO, contract.REL_HI  # -12..19 in the data
GEN_HI = contract.READ_HI  # skeleton pitches written: -12..17
N_POS = 15  # skeleton positions written: slots 0, 4, ..., 56
PAD_FILL = 0

RADIX = {
    "mode": 2, "reg": 3, "t1": 66, "t2": 66, "root": 12, "qual": 10, "since": 5, "until": 5, "half": 2,
    "d": 64, "dz": 6, "ol": 3, "or": 2, "pc": 12, "mask": 8, "prev": 17, "prev2": 17, "prev4": 17,
}  # fmt: skip

# Context chains, least to fullest, and the escape weight of each level. Both were chosen on the
# validation passages by bits per token / per fill (--fit prints the comparison).
SKELETON_CHAIN = [
    ("mode", "reg"),
    ("mode", "reg", "t1"),
    ("mode", "reg", "t1", "root"),
    ("mode", "reg", "t1", "root", "qual", "half"),
    ("mode", "reg", "t1", "root", "qual", "half", "since", "until"),
    ("mode", "reg", "t1", "root", "qual", "half", "since", "until", "t2"),
]
KAPPA_SKELETON = [128, 2, 8, 8, 16, 8]
_R = ("or", "dz", "ol", "half")
RHYTHM_CHAIN = [  # the fill's onset pattern
    ("or", "dz"),
    _R,
    (*_R, "prev"),
    (*_R, "prev", "prev2"),
    (*_R, "prev", "prev2", "prev4"),
    (*_R, "prev", "prev2", "prev4", "since", "until"),
]
KAPPA_RHYTHM = [0.25, 1024, 16, 16, 8, 8]
_P = ("mask", "d", "or", "mode", "pc")
PITCH_CHAIN = [  # the fill's pitches, given its onset pattern
    ("mask", "d", "or"),
    _P,
    (*_P, "ol"),
    (*_P, "ol", "half"),
    (*_P, "ol", "half", "root"),
    (*_P, "ol", "half", "root", "qual"),
]
KAPPA_PITCH = [1, 8, 256, 8, 8, 16]
KAPPA_GRID = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024]
REG_WIDTH = 4  # semitones per register bin: the passage's median pitch 0-3, 4-7, 8-11
# Sampling temperatures (skeleton, fill rhythm, fill pitch): each conditional distribution is
# raised to 1 / temperature. Chosen by how near the tunes' plain statistics come to those of the
# validation passages (--tune prints the comparison).
TEMPERATURES = (0.8, 0.6, 1.0)
COPY_RUN = 11  # a tune may not hold a run of 11 notes that a training song holds
FILL_TRIES = 4  # fill draws per skeleton before a new skeleton is drawn
SKELETON_REACH = 5  # a skeleton must come this near both ends of its compass (97% of real ones do)
SKELETONS_PER_COMPASS = 400  # skeletons tried before another compass is drawn
SAMPLE_PIECE = 1  # the piece whose chords change every bar


def tok_pitch(t: int) -> int:
    return (int(t) - 1) // 2 + P_LO


def tok_onset(t: int) -> int:
    return (int(t) - 1) % 2


def clip_pos(a: np.ndarray) -> np.ndarray:
    """Bars since the phrase began / until it ends: 0..3, and 4 for longer or unknown."""
    return np.minimum(a, 4)


def key_of(cols: dict[str, np.ndarray], names: tuple[str, ...]) -> np.ndarray:
    k = np.zeros(np.broadcast(*[cols[n] for n in names]).shape, dtype=np.int64)
    for n in names:
        k = k * RADIX[n] + cols[n]
    return k


# ---- reduction of real passages ---------------------------------------------------------------
def reduce(w: dict[str, np.ndarray]) -> tuple[dict, dict, np.ndarray]:
    """(skeleton events, fill events, fill codes) of the passages ``w``; ``sk["frame"]`` holds
    per passage (mode, register bin, lowest pitch, highest pitch, notes in bars 1-7).

    Each passage is first measured the way the judges measure a tune: from the tonic at or below
    its own median pitch (the data measures it from the tonic at or below the song's median, so
    a passage is moved by octaves until its median lies in 0..11). Passages that then leave
    -12..19, or hold no note, are dropped.

    Skeleton events: one per half bar (16 per passage). Fill events: one per half bar that has a
    skeleton token to its right (15 per passage), those wholly before the first note left out.
    A fill's code packs its (up to three) interior onsets: for each interior slot 0 = no onset,
    else 32 + offset, the offset counted from the left skeleton note, except the last interior
    note, which is counted from the right skeleton note (and all from the right one when nothing
    sounds on the left).
    """
    P = w["pitch"].astype(np.int64)
    on = P != data.NO_ONSET
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a passage without a note has no median: dropped below
        med = np.nanmedian(np.where(on, P, np.nan).astype(float), axis=1)
    some = ~np.isnan(med)
    shift = np.where(some, -12 * np.floor(np.where(some, med, 0) / 12), 0).astype(np.int64)
    P = np.where(on, P + shift[:, None], P)
    keep = some & (np.where(on, P, 0).min(1) >= P_LO) & (np.where(on, P, 0).max(1) <= P_HI)
    P, on, w = P[keep], on[keep], {k: v[keep] for k, v in w.items() if k != "names"}
    reg = np.floor((med + shift)[keep] / REG_WIDTH).astype(np.int64)
    N = len(P)
    idx = np.maximum.accumulate(np.where(on, np.arange(64), -1), axis=1)
    snd = np.take_along_axis(P, np.maximum(idx, 0), axis=1)
    has = idx >= 0
    sl = np.arange(0, 64, 4)
    tok = np.where(has[:, sl], 1 + (snd[:, sl] - P_LO) * 2 + on[:, sl], REST)  # [N, 16]
    cond = {
        "mode": np.repeat(w["mode"].astype(np.int64)[:, None], 16, axis=1),
        "reg": np.repeat(reg[:, None], 16, axis=1),
        "song": np.repeat(w["song"].astype(np.int64)[:, None], 16, axis=1),
        "passage": np.repeat(np.arange(N)[:, None], 16, axis=1),
        "root": w["root"][:, sl].astype(np.int64),
        "qual": w["quality"][:, sl].astype(np.int64),
        "since": clip_pos(w["since"][:, sl].astype(np.int64)),
        "until": clip_pos(w["until"][:, sl].astype(np.int64)),
        "half": np.repeat((np.arange(16) % 2)[None, :], N, axis=0),
    }
    pad = np.full((N, 1), START, dtype=np.int64)
    sk = {k: v.ravel() for k, v in cond.items()}  # "frame" is added below: per passage, not per event
    sk["t1"] = np.concatenate([pad, tok[:, :-1]], axis=1).ravel()
    sk["t2"] = np.concatenate([pad, pad, tok[:, :-2]], axis=1).ravel()
    sk["x"] = tok.ravel()
    sk["frame"] = np.stack([
        w["mode"].astype(np.int64), reg, np.where(on, P, 99).min(1), np.where(on, P, -99).max(1), on[:, :56].sum(1),
    ], axis=1)  # fmt: skip

    a_rest, b_rest = ~has[:, sl][:, :15], ~has[:, sl][:, 1:]
    a_p, b_p = snd[:, sl][:, :15], snd[:, sl][:, 1:]
    ons = [on[:, k::4][:, :15] for k in (1, 2, 3)]
    pit = [P[:, k::4][:, :15] for k in (1, 2, 3)]
    last = [ons[0] & ~ons[1] & ~ons[2], ons[1] & ~ons[2], ons[2]]
    first_ref = np.where(a_rest, b_p, a_p)
    code = np.zeros((N, 15), dtype=np.int64)
    for k in range(3):
        rel = np.where(last[k], pit[k] - b_p, pit[k] - first_ref)
        code = code * 64 + np.where(ons[k], rel + 32, PAD_FILL)
    mask4 = sum(on[:, k::4].astype(np.int64) << k for k in range(4))  # [N, 16] onsets of every half bar
    none = np.full((N, 1), 16, dtype=np.int64)
    use = ~(a_rest & b_rest)
    fl = {k: v[:, :15][use] for k, v in cond.items()}
    d = b_p - a_p
    fl["d"] = np.where(a_rest, 63, d + 31)[use]
    fl["dz"] = np.where(a_rest, 0, interval_class(d))[use]
    fl["ol"] = np.where(a_rest, 2, on[:, sl][:, :15])[use]
    fl["or"] = on[:, sl][:, 1:].astype(np.int64)[use]
    fl["pc"] = (first_ref % 12)[use]
    fl["mask"] = (mask4[:, :15] >> 1)[use]
    for name, back in (("prev", 1), ("prev2", 2), ("prev4", 4)):
        fl[name] = np.concatenate([none] * back + [mask4[:, : 15 - back]], axis=1)[use]
    return sk, fl, code[use]


def interval_class(d):
    """Size class of a skeleton interval, for the rhythm of the fill: 1 = none, 2 = up to a
    whole tone, 3 = up to a major third, 4 = up to a fifth, 5 = wider (0 = no left note)."""
    ad = np.abs(d)
    return np.where(ad == 0, 1, np.where(ad <= 2, 2, np.where(ad <= 4, 3, np.where(ad <= 7, 4, 5))))


def decode_fill(code: int) -> list[tuple[int, int]]:
    """A fill code as [(interior slot 1..3, offset)], in time order."""
    out = []
    for k in (3, 2, 1):
        c = code % 64
        code //= 64
        if c:
            out.append((k, c - 32))
    return out[::-1]


# ---- counts with interpolated back-off ---------------------------------------------------------
class Backoff:
    """P(x | context) from counts at nested contexts, least to fullest, interpolated the
    Witten-Bell way: at a level with n events of t distinct kinds in the context,
    p = (count + kappa * t * p_lower) / (n + kappa * t); an unseen context passes p_lower on.
    ``kappa`` is one number per level. Below the least level sits the uniform distribution over
    ``V + 1`` (one unseen kind). A count is the number of distinct ``unit``s (songs) that hold
    the (context, x) pair, not the number of times it occurs: passages overlap and songs repeat
    their sections, so occurrences overstate the evidence."""

    def __init__(self, cols: dict[str, np.ndarray], x: np.ndarray, chain, V: int, kappa, unit: np.ndarray | None):
        self.chain, self.V, self.kappa = chain, V, list(kappa)
        n_units = 1 if unit is None else int(unit.max()) + 1  # None: count occurrences
        self.levels = []
        for names in chain:
            ck = key_of(cols, names) * V + x
            assert int(ck.max()) < (2**62) // n_units
            if unit is not None:
                ck = np.unique(ck * n_units + unit) // n_units
            uk, cnt = np.unique(ck, return_counts=True)
            cu, start = np.unique(uk // V, return_index=True)
            n = np.add.reduceat(cnt, start)
            t = np.diff(np.append(start, len(uk)))
            self.levels.append((uk, cnt, cu, start, n, t))

    def _find(self, L: int, keys: np.ndarray):
        cu = self.levels[L][2]
        i = np.minimum(np.searchsorted(cu, keys), len(cu) - 1)
        return i, cu[i] == keys

    def lookup(self, cols: dict[str, np.ndarray], x: np.ndarray) -> list[tuple[np.ndarray, ...]]:
        """Per level, (n, t, count) of each event; ``x == V`` stands for a kind never seen."""
        out = []
        for L, names in enumerate(self.chain):
            uk, cnt, _, _, n_all, t_all = self.levels[L]
            keys = key_of(cols, names)
            i, hit = self._find(L, keys)
            ck = keys * self.V + x
            j = np.minimum(np.searchsorted(uk, ck), len(uk) - 1)
            c = np.where((uk[j] == ck) & (x < self.V), cnt[j], 0)
            out.append((np.where(hit, n_all[i], 0), np.where(hit, t_all[i], 0), c))
        return out

    def mix(self, looked, kappa=None) -> np.ndarray:
        kappa = self.kappa if kappa is None else kappa
        p = np.full(len(looked[0][0]), 1.0 / (self.V + 1))
        for (n, t, c), k in zip(looked, kappa):
            p = np.where(n > 0, (c + k * t * p) / np.maximum(n + k * t, 1e-12), p)
        return p

    def prob(self, cols: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
        return self.mix(self.lookup(cols, x))

    def seen(self, cols: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
        """Per event, the fullest level at which (context, x) was counted; -1 if none."""
        best = np.full(len(x), -1)
        for L, names in enumerate(self.chain):
            uk = self.levels[L][0]
            ck = key_of(cols, names) * self.V + x
            j = np.minimum(np.searchsorted(uk, ck), len(uk) - 1)
            best = np.where((uk[j] == ck) & (x < self.V), L, best)
        return best

    def dense(self, cols: dict[str, np.ndarray], B: int) -> np.ndarray:
        """[B, V] distributions for B contexts."""
        p = np.full((B, self.V), 1.0 / (self.V + 1))
        for L, names in enumerate(self.chain):
            uk, cnt, _, start, n_all, t_all = self.levels[L]
            keys = np.broadcast_to(key_of(cols, names), (B,))
            i, hit = self._find(L, keys)
            rows = np.nonzero(hit)[0]
            lens, starts = t_all[i[rows]], start[i[rows]]
            pos = np.repeat(starts, lens) + np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
            C = np.zeros((B, self.V))
            C[np.repeat(rows, lens), uk[pos] % self.V] = cnt[pos]
            n = np.where(hit, n_all[i], 0)[:, None]
            t = np.where(hit, t_all[i], 0)[:, None]
            p = np.where(n > 0, (C + self.kappa[L] * t * p) / np.maximum(n + self.kappa[L] * t, 1e-12), p)
        return p

    def dist(self, ctx: dict[str, int]) -> tuple[np.ndarray, bool]:
        """([V] distribution of one context, whether training held its fullest context). The
        least level that holds the context takes no escape (no uniform floor); all zeros when no
        level holds it."""
        cols = {k: np.int64(v) for k, v in ctx.items()}
        p, known, full = np.zeros(self.V), False, False
        for L, names in enumerate(self.chain):
            uk, cnt, cu, start, n_all, t_all = self.levels[L]
            key = int(key_of(cols, names))
            i = int(np.searchsorted(cu, key))
            if i >= len(cu) or cu[i] != key:
                break  # contexts are nested: no fuller level holds it either
            n, t, s = int(n_all[i]), int(t_all[i]), int(start[i])
            k = self.kappa[L] if known else 0.0
            q = p * (k * t)
            q[uk[s : s + t] % self.V] += cnt[s : s + t]
            p, known, full = q / (n + k * t), True, L == len(self.chain) - 1
        return p, full

    def seen_one(self, ctx: dict[str, int], x: int) -> int:
        return int(self.seen({k: np.array([v], dtype=np.int64) for k, v in ctx.items()}, np.array([x]))[0])

    def contexts(self) -> list[int]:
        return [len(lv[2]) for lv in self.levels]


# ---- the model ------------------------------------------------------------------------------------
class Model:
    def __init__(self):
        sk, fl, code = reduce(data.windows("train"))
        self.fills, fid = np.unique(code, return_inverse=True)  # the fill vocabulary
        self.fill_notes = [decode_fill(int(c)) for c in self.fills]
        # per fill: lowest and highest offset of the notes counted from the left skeleton note,
        # and the offset of its last note (counted from the right one)
        self.f_lo = np.array([min([o for _, o in f[:-1]], default=0) for f in self.fill_notes])
        self.f_hi = np.array([max([o for _, o in f[:-1]], default=0) for f in self.fill_notes])
        self.f_last = np.array([f[-1][1] if f else 0 for f in self.fill_notes])
        self.skeleton = Backoff(sk, sk["x"], SKELETON_CHAIN, V_SK, KAPPA_SKELETON, sk["song"])
        self.rhythm = Backoff(fl, fl["mask"], RHYTHM_CHAIN, 8, KAPPA_RHYTHM, fl["song"])
        self.pitch = Backoff(fl, fid, PITCH_CHAIN, len(self.fills), KAPPA_PITCH, fl["song"])
        frame = sk["frame"]
        self.n_passages = len(frame)
        self.reg_prior = reg_prior(frame)
        self.n_skeleton_events, self.n_fill_events = len(sk["x"]), len(fid)
        # (register bin, lowest, highest) of the real passages a tune's compass is drawn from:
        # those with at least the contract's 8 notes in bars 1-7
        self.frames = [frame[(frame[:, 0] == m) & (frame[:, 4] >= contract.MIN_NOTES)][:, 1:4] for m in (0, 1)]
        # which (mask, d, or) the least pitch level holds, for the nearest-interval fallback
        self.known = {}
        for k in self.pitch.levels[0][2]:
            mask, d, o = int(k) // 128, int(k) // 2 % 64, int(k) % 2
            self.known.setdefault((mask, o), []).append(d)

    def fill_ids(self, code: np.ndarray) -> np.ndarray:
        """Vocabulary ids of fill codes; ``len(self.fills)`` for a fill not in the vocabulary."""
        j = np.minimum(np.searchsorted(self.fills, code), len(self.fills) - 1)
        return np.where(self.fills[j] == code, j, len(self.fills))


def phrase_template(n_bars: int) -> tuple[list[int], list[int]]:
    """Two four-bar phrases (44% of the training passages; no other layout passes 4%)."""
    return [b % 4 for b in range(n_bars)], [3 - b % 4 for b in range(n_bars)]


def sharpen(p: np.ndarray, temperature: float) -> np.ndarray:
    return p if temperature == 1.0 else p ** (1.0 / temperature)


HELD, STRUCK = slice(1, V_SK, 2), slice(2, V_SK, 2)  # token ids with flag 0 / flag 1


def sharpen_tokens(T: np.ndarray, t_pitch: float, t_rhythm: float) -> np.ndarray:
    """Skeleton distributions [..., V_SK] with the two temperatures kept apart: the choice among
    silent / held over / struck takes the rhythm temperature, the pitch within held or struck
    the skeleton's own."""
    if t_pitch == 1.0 and t_rhythm == 1.0:
        return T.copy()
    out = np.zeros_like(T)
    kinds = np.stack([T[..., REST], T[..., HELD].sum(-1), T[..., STRUCK].sum(-1)], axis=-1)
    kinds = sharpen(kinds, t_rhythm)
    kinds = kinds / kinds.sum(-1, keepdims=True)
    out[..., REST] = kinds[..., 0]
    for i, part in ((1, HELD), (2, STRUCK)):
        q = sharpen(T[..., part], t_pitch)
        out[..., part] = q / np.maximum(q.sum(-1, keepdims=True), 1e-300) * kinds[..., i : i + 1]
    return out


_DENSE: dict = {}


class PieceTables:
    """The skeleton chain of one piece: per register and position the transition table. A tune
    draws its compass, then the backward messages that condition every draw on staying inside
    it and ending on the cadence pitch class at slot 56."""

    def __init__(self, model: Model, spec: contract.Spec, temperatures=TEMPERATURES, cache: bool = False):
        self.spec, self.model = spec, model
        self.t_skeleton, self.t_rhythm, self.t_pitch = temperatures
        self.mode = 0 if spec.mode == "major" else 1
        self.chords = spec.bar_chord_codes()
        self.since, self.until = phrase_template(spec.n_bars)
        self.cadence_pc = (spec.cadence_pitch(spec.anchor) - spec.anchor) % 12
        t2, t1 = np.meshgrid(np.arange(66), np.arange(66), indexing="ij")
        self.T = []
        for reg in range(RADIX["reg"]):
            Ts = []
            for j in range(N_POS):
                if (spec.index, reg, j) in _DENSE:
                    T = _DENSE[spec.index, reg, j].astype(np.float64)
                else:
                    ctx = {**self.context(j), "reg": np.int64(reg), "t2": t2.ravel(), "t1": t1.ravel()}
                    T = model.skeleton.dense(ctx, 66 * 66).reshape(66, 66, V_SK)
                    if cache:
                        _DENSE[spec.index, reg, j] = T.astype(np.float32)
                T = sharpen_tokens(T, self.t_skeleton, self.t_rhythm)
                T[:, 1:START, REST] = 0.0  # no silence once a note has sounded
                T[:, START, HELD] = 0.0  # nothing can be held over at the very start
                Ts.append(T)
            self.T.append(Ts)

    def context(self, j: int) -> dict[str, np.int64]:
        """Conditions of half bar ``j`` (slots 4j..4j+3) of the piece."""
        bar = j // 2
        root, qual = self.chords[bar]
        return {k: np.int64(v) for k, v in {
            "mode": self.mode, "root": root, "qual": qual, "since": self.since[bar],
            "until": self.until[bar], "half": j % 2,
        }.items()}  # fmt: skip

    def draw_frame(self, rng: np.random.Generator) -> tuple[int, int, int]:
        """(register bin, lowest, highest pitch) of a real passage of the mode, widened to the
        nearest pitch of the cadence class if it holds none, and cut to what the judges read."""
        frames = self.model.frames[self.mode]
        reg, lo, hi = (int(v) for v in frames[int(rng.integers(len(frames)))])
        hi = min(hi, GEN_HI)
        cads = [p for p in range(P_LO, GEN_HI + 1) if p % 12 == self.cadence_pc]
        c = min(cads, key=lambda p: (max(lo - p, p - hi, 0), p))
        return reg, min(lo, c), max(hi, c)

    def messages(self, frame) -> list[np.ndarray]:
        """Backward messages of a compass: per position, the chance that the rest of the
        skeleton stays inside the compass and ends on the cadence pitch class with an onset."""
        reg, lo, hi = frame
        tokens = np.arange(V_SK)
        pitch = (tokens - 1) // 2 + P_LO
        allowed = ((tokens == REST) | ((pitch >= lo) & (pitch <= hi))).astype(float)
        end = allowed * (tokens > 0) * ((tokens - 1) % 2 == 1) * (pitch % 12 == self.cadence_pc)
        T = self.T[reg]
        beta = [None] * N_POS
        beta[N_POS - 1] = np.tile(end, (66, 1))
        for j in range(N_POS - 2, -1, -1):
            beta[j] = allowed * np.einsum("abx,bx->ab", T[j + 1][:, :V_SK, :], beta[j + 1][:V_SK, :])
        return beta

    def sample_skeleton(self, frame, beta, rng: np.random.Generator) -> list[int]:
        T = self.T[frame[0]]
        toks, t2, t1 = [], START, START
        for j in range(N_POS):
            c = np.cumsum(T[j][t2, t1] * beta[j][t1])
            x = int(min(np.searchsorted(c, rng.random() * c[-1], side="right"), V_SK - 1))
            toks.append(x)
            t2, t1 = t1, x
        return toks

    def skeleton_cols(self, reg: int, toks: list[int]) -> dict[str, np.ndarray]:
        cols = {k: np.array([self.context(j)[k] for j in range(N_POS)]) for k in self.context(0)}
        cols["reg"] = np.full(N_POS, reg)
        cols["t1"] = np.array([START] + toks[:-1])
        cols["t2"] = np.array([START, START] + toks[:-2])
        return cols

    def fill_context(self, toks: list[int], j: int, masks: list[int]) -> dict[str, int]:
        a, b = toks[j], toks[j + 1]
        ctx = {k: int(v) for k, v in self.context(j).items()}
        d = None if a == REST else tok_pitch(b) - tok_pitch(a)
        ctx["d"] = 63 if a == REST else d + 31
        ctx["dz"] = 0 if a == REST else int(interval_class(d))
        ctx["ol"] = 2 if a == REST else tok_onset(a)
        ctx["or"] = tok_onset(b)
        ctx["pc"] = (tok_pitch(b) if a == REST else tok_pitch(a)) % 12
        for name, back in (("prev", 1), ("prev2", 2), ("prev4", 4)):
            ctx[name] = masks[j - back] if j >= back else 16
        return ctx

    def draw_fill(self, frame, toks, j, masks, rng) -> tuple[list[tuple[int, int]], dict | None]:
        """Interior notes [(slot in the half bar, pitch relative to the anchor)] of half bar j,
        and how the draw went (None for a half bar before the first note). First the onset
        pattern, then the pitches given the pattern; fills that leave the compass, or that do not
        arrive on a right skeleton note that is held over, are left out before the draw."""
        a, b = toks[j], toks[j + 1]
        if a == REST and b == REST:
            return [], None  # still silent: nothing to draw
        m = self.model
        _, lo, hi = frame
        ctx = self.fill_context(toks, j, masks)
        pa = None if a == REST else tok_pitch(a)
        pb = tok_pitch(b)
        held = tok_onset(b) == 0
        pr, full = m.rhythm.dist(ctx)
        pr = sharpen(pr, self.t_rhythm)
        if held and pa != pb:
            pr[0] = 0.0  # the right skeleton note must already be sounding
        info = {"rhythm_full": full}
        while pr.sum() > 0:
            c = np.cumsum(pr)
            mask = int(min(np.searchsorted(c, rng.random() * c[-1], side="right"), 7))
            if mask == 0:
                return [], {**info, "rhythm_seen": m.rhythm.seen_one(ctx, 0)}
            pctx = {**ctx, "mask": mask}
            pool = m.known.get((mask, ctx["or"]), [])
            fallback = ctx["d"] not in pool
            if fallback and pool:  # interval never seen with this rhythm: the nearest one that was
                near = [dd for dd in pool if dd != 63] or pool
                pctx["d"] = min(near, key=lambda dd: (abs(dd - ctx["d"]), dd))
            pp, pfull = m.pitch.dist(pctx)
            first = pb if pa is None else pa
            ok = (lo <= pb + m.f_last) & (pb + m.f_last <= hi)
            ok &= (lo <= first + m.f_lo) & (first + m.f_hi <= hi)
            if held:
                ok &= m.f_last == 0
            pp = sharpen(pp, self.t_pitch) * ok
            if pp.sum() > 0:
                c = np.cumsum(pp)
                x = int(min(np.searchsorted(c, rng.random() * c[-1], side="right"), len(pp) - 1))
                notes = m.fill_notes[x]
                out = [(slot, (pb if (i == len(notes) - 1 or pa is None) else pa) + off)
                       for i, (slot, off) in enumerate(notes)]  # fmt: skip
                return out, {
                    **info, "rhythm_seen": m.rhythm.seen_one(ctx, mask), "pitch_full": pfull,
                    "pitch_seen": m.pitch.seen_one(pctx, x), "fallback": fallback,
                }  # fmt: skip
            pr[mask] = 0.0  # no fill of this rhythm fits here: another rhythm
        # nothing fitted: an empty fill if that is consistent, else one anticipation of the right note
        return ([] if (not held or pa == pb) else [(3, pb)]), {"failed": True}

    def embellish(self, frame, toks: list[int], rng: np.random.Generator) -> tuple[list[list[int]], list[dict]]:
        """The tune of a skeleton with one draw of fills, and how each fill's draw went."""
        anchor = self.spec.anchor
        tune, infos, masks = [], [], []
        for j in range(N_POS - 1):
            a = toks[j]
            fill, info = self.draw_fill(frame, toks, j, masks, rng)
            if a != REST and tok_onset(a) == 1:
                tune.append([4 * j, anchor + tok_pitch(a)])
            tune += [[4 * j + s, anchor + p] for s, p in fill]
            masks.append((a != REST and tok_onset(a) == 1) + sum(1 << s for s, _ in fill))
            if info is not None:
                infos.append(info)
        tune.append([4 * (N_POS - 1), anchor + tok_pitch(toks[-1])])
        return tune, infos

    def skeleton_tune(self, toks: list[int]) -> list[list[int]]:
        """The skeleton alone: its pitch on every half bar, a held pitch not struck again."""
        tune, prev = [], None
        for j, t in enumerate(toks):
            if t == REST:
                continue
            p = self.spec.anchor + tok_pitch(t)
            if tok_onset(t) == 1 or p != prev:
                tune.append([4 * j, p])
            prev = p
        return tune


# ---- copy cap: runs of 11 notes of the training songs ------------------------------------------------
def _mults(length: int) -> np.ndarray:
    return np.random.default_rng(20261227).integers(1, 2**63, size=2 * (length - 1), dtype=np.uint64) | np.uint64(1)


def run_keys(onsets16, pitches, length: int) -> np.ndarray:
    """A 64-bit key per run of ``length`` notes over its intervals and onset gaps (sixteenths)."""
    ps, ons = np.asarray(pitches, dtype=np.int64), np.asarray(onsets16, dtype=np.int64)
    if len(ps) < length:
        return np.zeros(0, dtype=np.uint64)
    m = _mults(length)
    iv = np.lib.stride_tricks.sliding_window_view(np.diff(ps).astype(np.uint64), length - 1)
    gp = np.lib.stride_tricks.sliding_window_view(np.diff(ons).astype(np.uint64), length - 1)
    return iv @ m[: length - 1] + gp @ m[length - 1 :]


def training_runs(length: int = COPY_RUN) -> np.ndarray:
    """Sorted keys of every ``length``-note run of the training songs (built once, cached)."""
    path = MODELS / f"runs_{length}.npy"
    if not path.is_file():
        keys = [run_keys([n[0] for n in s["notes"]], [n[2] for n in s["notes"]], length) for s in data.songs("train")]
        MODELS.mkdir(parents=True, exist_ok=True)
        np.save(path, np.unique(np.concatenate(keys)))
    return np.load(path)


def copies(tune, runs: np.ndarray) -> bool:
    keys = run_keys([2 * s for s, _ in tune], [p for _, p in tune], COPY_RUN)
    if not len(keys):
        return False
    j = np.minimum(np.searchsorted(runs, keys), len(runs) - 1)
    return bool((runs[j] == keys).any())


# ---- writing the tunes ---------------------------------------------------------------------------------
def write_one(tables: PieceTables, rng, runs, stats: dict):
    """One tune. A compass is drawn; skeletons are drawn inside it until one, with one of
    ``FILL_TRIES`` fill draws, gives a tune that reaches both ends of the compass, passes the
    contract, is read from the piece's own anchor and passes the copy cap."""
    spec = tables.spec

    def reject(why: str) -> None:
        stats["reject: " + why] = stats.get("reject: " + why, 0) + 1

    for _ in range(50):
        frame = tables.draw_frame(rng)
        beta = tables.messages(frame)
        stats["compasses"] += 1
        for _ in range(SKELETONS_PER_COMPASS):
            toks = tables.sample_skeleton(frame, beta, rng)
            stats["skeletons"] += 1
            sk = [tok_pitch(t) for t in toks if t != REST]
            if min(sk) > frame[1] + SKELETON_REACH or max(sk) < frame[2] - SKELETON_REACH:
                reject("skeleton far from an end of its compass")
                continue
            for _ in range(FILL_TRIES):
                tune, infos = tables.embellish(frame, toks, rng)
                stats["fill_draws"] += 1
                pitches = [p - spec.anchor for _, p in tune]
                bad = [b.split(" (")[0] for b in contract.problems(spec, tune)]
                if not bad and (min(pitches), max(pitches)) != (frame[1], frame[2]):
                    bad = ["does not reach both ends of its compass"]
                if not bad and contract.reading_anchor(spec, [p for _, p in tune]) != spec.anchor:
                    bad = ["median outside the octave above the anchor"]
                if not bad and copies(tune, runs):
                    bad = ["copies an 11-note run"]
                for b in bad:
                    reject(b)
                if not bad:
                    return frame, toks, tune, infos
    raise RuntimeError("no valid tune in 50 compasses")


def generate(model: Model, n: int, runs: np.ndarray, temperatures=TEMPERATURES, seed_shift: int = 0, cache=False):
    rows, extra = [], []
    stats = {"compasses": 0, "skeletons": 0, "fill_draws": 0}
    for spec in contract.pieces():
        tables = PieceTables(model, spec, temperatures, cache)
        for k in range(n):
            rng = np.random.default_rng(spec.seed * 1000 + seed_shift + k)
            frame, toks, tune, infos = write_one(tables, rng, runs, stats)
            assert not contract.problems(spec, tune)
            rows.append({"piece": spec.index, "k": k, "tune": tune})
            cols = tables.skeleton_cols(frame[0], toks)
            extra.append({
                "toks": toks, "frame": frame, "fills": infos,
                "sk_seen": model.skeleton.seen(cols, np.array(toks)),
                "sk_logp": np.log2(model.skeleton.prob(cols, np.array(toks))),
            })  # fmt: skip
    return rows, extra, stats


# ---- own measurements ------------------------------------------------------------------------------------
SCALE = {0: {0, 2, 4, 5, 7, 9, 11}, 1: {0, 2, 3, 5, 7, 8, 10}}
CHORD = {0: (0, 4, 7), 1: (0, 3, 7), 2: (0, 4, 7, 11), 3: (0, 3, 7, 10), 4: (0, 4, 7, 10), 5: (0, 3, 6),
         6: (0, 5, 7), 7: (0, 4, 8)}  # fmt: skip


def describe(pitch: np.ndarray, root: np.ndarray, qual: np.ndarray, mode: np.ndarray) -> dict[str, float]:
    """Plain statistics of passages [N, 56] (seven bars; relative pitch or NO_ONSET)."""
    keep = (pitch != data.NO_ONSET).sum(1) >= 2
    pitch, root, qual, mode = pitch[keep], root[keep], qual[keep], mode[keep]
    on = pitch != data.NO_ONSET
    N = len(pitch)
    in_scale = np.zeros_like(on)
    chord_tone = np.zeros_like(on)
    known = np.zeros_like(on)
    for m in (0, 1):
        for pc in SCALE[m]:
            in_scale |= on & (mode[:, None] == m) & (pitch % 12 == pc)
    for q, pcs in CHORD.items():
        known |= on & (qual == q)
        for pc in pcs:
            chord_tone |= on & (qual == q) & ((pitch - root) % 12 == pc)
    ivs, same_rhythm = [], []
    for i in range(N):
        ps = pitch[i][on[i]].astype(int)
        ivs.append(np.diff(ps))
        bars = on[i].reshape(7, 8)
        same_rhythm.append(np.mean([(bars[b] == bars[b - 1]).all() for b in range(1, 7)]))
    iv = np.abs(np.concatenate(ivs))
    strong = on[:, 0::4]
    return {
        "notes in 7 bars": float(on.sum(1).mean()),
        "share of notes on beats 1 and 3": float(strong.sum() / on.sum()),
        "share of beats 1 and 3 with an onset": float(strong.mean()),
        "share of notes in the scale": float(in_scale.sum() / on.sum()),
        "share of notes that are chord tones": float(chord_tone.sum() / max(known.sum(), 1)),
        "chord tones on beats 1 and 3": float(chord_tone[:, 0::4].sum() / max(known[:, 0::4].sum(), 1)),
        "repeated pitch": float((iv == 0).mean()),
        "step (1-2 semitones)": float(((iv >= 1) & (iv <= 2)).mean()),
        "leap over 7 semitones": float((iv > 7).mean()),
        "mean interval size": float(iv.mean()),
        "range of a passage": float(np.mean([np.ptp(pitch[i][on[i]]) for i in range(N)])),
        "bars with the rhythm of the bar before": float(np.mean(same_rhythm)),
    }


def tunes_as_windows(rows) -> tuple[np.ndarray, ...]:
    specs = contract.pieces()
    pitch = np.full((len(rows), 56), data.NO_ONSET, dtype=np.int64)
    root, qual, mode = np.zeros((len(rows), 56), dtype=np.int64), np.zeros((len(rows), 56), dtype=np.int64), []
    for i, r in enumerate(rows):
        spec = specs[r["piece"]]
        for s, p in r["tune"]:
            if s < 56:
                pitch[i, s] = p - spec.anchor
        codes = spec.bar_chord_codes()
        root[i] = np.repeat([c[0] for c in codes[:7]], 8)
        qual[i] = np.repeat([c[1] for c in codes[:7]], 8)
        mode.append(0 if spec.mode == "major" else 1)
    return pitch, root, qual, np.array(mode)


def fit_kappa(m: Backoff, cols, x) -> tuple[list[float], float, list[float]]:
    """Escape weights per level that give the fewest bits on the events (cols, x): bottom up,
    then three rounds of one level at a time. Returns (weights, bits, bits with the chain cut
    after each level)."""
    looked = m.lookup(cols, x)

    def cost(ks, upto=None):
        return float(-np.log2(m.mix(looked[:upto], ks)).mean())

    ks: list[float] = []
    for L in range(len(m.chain)):
        ks.append(min(KAPPA_GRID, key=lambda k: cost([*ks, k], L + 1)))
    best = cost(ks)
    for _ in range(3):
        for L in range(len(ks)):
            for k in KAPPA_GRID:
                trial = [*ks[:L], k, *ks[L + 1 :]]
                if cost(trial) < best - 1e-6:
                    best, ks = cost(trial), trial
    return ks, best, [cost(ks[: L + 1], L + 1) for L in range(len(ks))]


def reg_prior(frame: np.ndarray) -> np.ndarray:
    """[mode, register bin] frequency among passages."""
    prior = np.stack([np.bincount(frame[frame[:, 0] == m, 1], minlength=RADIX["reg"]) for m in (0, 1)]).astype(float)
    return prior / prior.sum(1, keepdims=True)


def marginal_bits(m: Backoff, sk: dict, prior: np.ndarray) -> float:
    """Bits per skeleton token with the register summed out (it is not given, it is drawn)."""
    mode = sk["frame"][:, 0]
    ll = []
    for reg in range(RADIX["reg"]):
        cols = {**{k: v for k, v in sk.items() if k != "frame"}, "reg": np.full(len(sk["x"]), reg)}
        ll.append(np.log(m.prob(cols, sk["x"])).reshape(-1, 16).sum(1) + np.log(prior[mode, reg]))
    ll = np.stack(ll, axis=1)
    top = ll.max(1)
    return float(-(top + np.log(np.exp(ll - top[:, None]).sum(1))).sum() / np.log(2) / len(sk["x"]))


def _drop(chain, *names):
    out = []
    for level in chain:
        level = tuple(n for n in level if n not in names)
        if level and level not in out:
            out.append(level)
    return out


def fit_report() -> None:
    """The comparison the chains and escape weights were chosen by (validation passages)."""
    sk, fl, code = reduce(data.windows("train"))
    skv, flv, codev = reduce(data.windows("valid"))
    fills, fid = np.unique(code, return_inverse=True)
    j = np.minimum(np.searchsorted(fills, codev), len(fills) - 1)
    fidv = np.where(fills[j] == codev, j, len(fills))
    prior = reg_prior(sk["frame"])

    def fit(name, cols, x, colsv, xv, chain, V, unit="song"):
        m = Backoff(cols, x, chain, V, [1] * len(chain), cols[unit] if unit else None)
        ks, best, per = fit_kappa(m, colsv, xv)
        m.kappa = ks
        note = ""
        if V == V_SK and "reg" in chain[0]:
            note = f" ({marginal_bits(m, colsv, prior):.4f} with the register summed out)"
        print(f"{name}: {best:.4f} bits{note}; weights {ks}; by level {[round(v, 3) for v in per]}", flush=True)

    s0 = ("mode", "reg", "t1")
    for name, chain in {
        "skeleton: chosen chain": SKELETON_CHAIN,
        "skeleton: no register": _drop(SKELETON_CHAIN, "reg"),
        "skeleton: position before the chord": [
            ("mode", "reg"), s0, (*s0, "half"), (*s0, "half", "since", "until"), (*s0, "half", "since", "until", "root"),
            (*s0, "half", "since", "until", "root", "qual"), (*s0, "half", "since", "until", "root", "qual", "t2")],
        "skeleton: second note back before the chord": [
            ("mode", "reg"), s0, (*s0, "half"), (*s0, "half", "t2"), (*s0, "half", "t2", "root"),
            (*s0, "half", "t2", "root", "qual"), (*s0, "half", "t2", "root", "qual", "since", "until")],
        "skeleton: no chord": _drop(SKELETON_CHAIN, "root", "qual"),
        "skeleton: no phrase position": _drop(SKELETON_CHAIN, "since", "until"),
        "skeleton: one note back only": _drop(SKELETON_CHAIN, "t2"),
    }.items():  # fmt: skip
        fit(name, sk, sk["x"], skv, skv["x"], chain, V_SK)
    for name, chain in {
        "rhythm: chosen chain": RHYTHM_CHAIN,
        "rhythm: no half bar two bars back": _drop(RHYTHM_CHAIN, "prev4"),
        "rhythm: no earlier half bars": _drop(RHYTHM_CHAIN, "prev", "prev2", "prev4"),
        "rhythm: no phrase position": _drop(RHYTHM_CHAIN, "since", "until"),
        "rhythm: with the chord on top": [*RHYTHM_CHAIN, (*RHYTHM_CHAIN[-1], "root", "qual")],
    }.items():
        fit(name, fl, fl["mask"], flv, flv["mask"], chain, 8)
    for name, chain in {
        "pitch: chosen chain": PITCH_CHAIN,
        "pitch: no chord": _drop(PITCH_CHAIN, "root", "qual"),
        "pitch: no scale degree of the skeleton note": _drop(PITCH_CHAIN, "pc"),
        "pitch: chord before the rest": [
            PITCH_CHAIN[0], PITCH_CHAIN[1], (*_P, "root"), (*_P, "root", "qual"), (*_P, "root", "qual", "ol"),
            (*_P, "root", "qual", "ol", "half")],
        "pitch: with the phrase position on top": [*PITCH_CHAIN, (*PITCH_CHAIN[-1], "since", "until")],
    }.items():  # fmt: skip
        fit(name, fl, fid, flv, fidv, chain, len(fills))
    j0 = ("d", "or", "ol", "mode", "pc", "half")
    fit("fill as one table (rhythm and pitch together)", fl, fid, flv, fidv, [
        ("d", "or"), ("d", "or", "ol"), j0[:5], j0, (*j0, "prev"), (*j0, "prev", "prev2"),
        (*j0, "prev", "prev2", "since", "until"), (*j0, "prev", "prev2", "since", "until", "root"),
        (*j0, "prev", "prev2", "since", "until", "root", "qual")], len(fills))  # fmt: skip
    fit("fill as one table, the brief's conditions only (interval, chord, position)", fl, fid, flv, fidv, [
        ("d", "or"), ("d", "or", "half"), ("d", "or", "half", "since", "until"),
        ("d", "or", "half", "since", "until", "root"), ("d", "or", "half", "since", "until", "root", "qual")],
        len(fills))  # fmt: skip
    for name, cols, x, colsv, xv, chain, V in (
        ("skeleton", sk, sk["x"], skv, skv["x"], SKELETON_CHAIN, V_SK),
        ("rhythm", fl, fl["mask"], flv, flv["mask"], RHYTHM_CHAIN, 8),
        ("pitch", fl, fid, flv, fidv, PITCH_CHAIN, len(fills)),
    ):
        for unit in ("song", None):
            m = Backoff(cols, x, chain, V, [1] * len(chain), cols[unit] if unit else None)
            looked = m.lookup(colsv, xv)
            row = [f"{k}: {-np.log2(m.mix(looked, [k] * len(chain))).mean():.3f}" for k in (1, 4, 16, 64)]
            _, best, _ = fit_kappa(m, colsv, xv)
            print(f"{name}, counting {'songs' if unit else 'occurrences'}: one weight for all levels "
                  f"{row}; fitted per level {best:.4f}", flush=True)  # fmt: skip


def bits(model: Model, split: str) -> dict[str, float]:
    """The model's own measures on the passages of ``split``."""
    sk, fl, code = reduce(data.windows(split))
    fid = model.fill_ids(code)
    out = {"passages": len(sk["frame"])}
    parts = {"skeleton": (model.skeleton, sk, sk["x"]), "rhythm": (model.rhythm, fl, fl["mask"]),
             "pitch": (model.pitch, fl, fid)}  # fmt: skip
    for name, (m, cols, x) in parts.items():
        looked = m.lookup(cols, x)
        out[f"{name}: bits"] = float(-np.log2(m.mix(looked)).mean())
        out[f"{name}: fullest context known"] = float((looked[-1][0] > 0).mean())
        out[f"{name}: seen in the fullest context"] = float((looked[-1][2] > 0).mean())
        out[f"{name}: seen in no context"] = float((np.max([c for _, _, c in looked], axis=0) == 0).mean())
    out["skeleton: bits, register summed out"] = marginal_bits(model.skeleton, sk, reg_prior(sk["frame"]) if split == "train" else model.reg_prior)
    out["fills per passage"] = len(fid) / out["passages"]
    out["fills not in the vocabulary"] = float((fid == len(model.fills)).mean())
    out["bits per half bar"] = (out["skeleton: bits, register summed out"]
                                + (out["rhythm: bits"] + out["pitch: bits"]) * len(fid) / len(sk["x"]))  # fmt: skip
    return out


def report(model: Model, rows, extra, stats) -> None:
    print(f"training: {model.n_passages} passages, {model.n_skeleton_events} skeleton tokens, "
          f"{model.n_fill_events} fills, {len(model.fills)} distinct fills "
          f"({sum(1 for f in model.fill_notes if f)} with notes), compasses to draw from "
          f"{[len(f) for f in model.frames]}")  # fmt: skip
    uk, cnt = model.pitch.levels[0][0], model.pitch.levels[0][1]
    per_fill = np.bincount(uk % model.pitch.V, weights=cnt, minlength=model.pitch.V)
    order = np.sort(per_fill)[::-1]
    print(f"fills that make half of all fill counts: {int(np.searchsorted(np.cumsum(order), order.sum() / 2)) + 1}; "
          f"fills held by one song only: {int((per_fill <= 1).sum())}")  # fmt: skip
    for name, m in (("skeleton", model.skeleton), ("rhythm", model.rhythm), ("pitch", model.pitch)):
        print(f"{name} contexts per level: {m.contexts()}")
    for split in ("train", "valid"):
        print(split)
        for k, v in bits(model, split).items():
            print(f"   {k}: {v:.4f}")
    print(f"generation: {stats}")
    fills = [f for e in extra for f in e["fills"]]
    print(f"half bars filled: {len(fills)}; none fitted: {sum(1 for f in fills if f.get('failed'))}")
    for part, top in (("rhythm", len(RHYTHM_CHAIN) - 1), ("pitch", len(PITCH_CHAIN) - 1)):
        lv = np.array([f[f"{part}_seen"] for f in fills if f.get(f"{part}_seen") is not None])
        full = np.mean([f[f"{part}_full"] for f in fills if f.get(f"{part}_seen") is not None])
        print(f"{part} draws: {len(lv)}; fullest context known to training {full:.3f}; the drawn one was seen "
              f"in the fullest context {np.mean(lv == top):.3f}; fullest level that holds the drawn one "
              f"(fullest first) {[round(float(np.mean(lv == L)), 3) for L in range(top, -1, -1)]}")  # fmt: skip
    print(f"nearest-interval fallback: {sum(1 for f in fills if f.get('fallback'))}")
    seen = np.concatenate([e["sk_seen"] for e in extra])
    top_sk = len(model.skeleton.chain) - 1
    print(f"skeleton tokens drawn: {len(seen)}; fullest level that holds the drawn token (fullest first): "
          f"{[round(float(np.mean(seen == L)), 4) for L in range(top_sk, -2, -1)]}")  # fmt: skip
    print(f"bits per drawn skeleton token: {-np.mean(np.concatenate([e['sk_logp'] for e in extra])):.3f}")
    print(f"registers drawn: {np.bincount([e['frame'][0] for e in extra], minlength=3).tolist()}; "
          f"mean width of the compass drawn: {np.mean([e['frame'][2] - e['frame'][1] for e in extra]):.2f}")
    print(f"distinct skeletons: {len({tuple(e['toks']) for e in extra})} of {len(extra)}; distinct tunes: "
          f"{len({str(r['tune']) for r in rows})} of {len(rows)}")  # fmt: skip
    # tunes that share half of their 7-note runs with an earlier tune of the piece
    dup, earlier = 0, {}
    for r in rows:
        mine = set(run_keys([2 * s for s, _ in r["tune"]], [p for _, p in r["tune"]], 7).tolist())
        prev = earlier.setdefault(r["piece"], [])
        dup += any(len(mine & o) >= 0.5 * min(len(mine), len(o)) for o in prev if o and mine)
        prev.append(mine)
    print(f"tunes sharing half of their 7-note runs with an earlier tune of the piece: {dup}")
    specs = contract.pieces()
    med = [np.median([p for _, p in r["tune"]]) - specs[r["piece"]].anchor for r in rows]
    print(f"tunes whose median lies in 0..11 above the anchor: {np.mean([(0 <= m < 12) for m in med]):.3f}")
    real = real_statistics()
    mine = describe(*tunes_as_windows(rows))
    print(f"distance of the statistics: {np.mean([abs(np.log(max(mine[k], 1e-3) / real[k])) for k in real]):.4f}")
    print(f"{'statistic (bars 1-7)':44s} {'tunes':>8s} {'real':>8s}")
    for k in real:
        print(f"{k:44s} {mine[k]:8.3f} {real[k]:8.3f}")


TUNE_GRID = (1.0, 0.9, 0.8, 0.7, 0.6)
TUNE_SEED_SHIFT = 500  # the comparison of temperatures uses other seeds than the 400 tunes


def real_statistics() -> dict[str, float]:
    w = data.windows("valid")
    return describe(w["pitch"][:, :56].astype(np.int64), w["root"][:, :56].astype(np.int64),
                    w["quality"][:, :56].astype(np.int64), w["mode"].astype(np.int64))  # fmt: skip


def tune_report(model: Model, runs: np.ndarray, n: int) -> None:
    """Temperatures by the distance between the tunes' plain statistics and the validation
    passages': the mean over the statistics of |ln(tunes / real)|. One temperature at a time
    (skeleton, then rhythm, then pitch), the others held at the best found so far."""
    real = real_statistics()

    def distance(temps):
        t0 = time.time()
        rows, _, stats = generate(model, n, runs, temps, TUNE_SEED_SHIFT, cache=True)
        mine = describe(*tunes_as_windows(rows))
        d = float(np.mean([abs(np.log(max(mine[k], 1e-3) / real[k])) for k in real]))
        print(f"temperatures {temps}: distance {d:.4f}; " + "; ".join(f"{k} {mine[k]:.3f}" for k in real)
              + f"; fill draws {stats['fill_draws']}; {time.time() - t0:.0f} s", flush=True)  # fmt: skip
        return d

    print("real: " + "; ".join(f"{k} {v:.3f}" for k, v in real.items()), flush=True)
    best = [1.0, 1.0, 1.0]
    best_d = distance(tuple(best))
    for i in range(3):
        for t in TUNE_GRID[1:]:
            trial = [*best[:i], t, *best[i + 1 :]]
            d = distance(tuple(trial))
            if d < best_d:
                best, best_d = trial, d
        print(f"best so far {tuple(best)}: {best_d:.4f}", flush=True)


def samples(model: Model, runs: np.ndarray) -> None:
    """Feature samples from one tune of piece ``SAMPLE_PIECE``: of its 50 tunes, the one whose
    skeleton strikes a note on the most half bars (the lowest k among equals), so that the
    skeleton alone has close to two notes per bar. 1: the skeleton alone; 2: the tune as it is in
    tunes.jsonl; 3: the same skeleton with a second draw of fills."""
    from common.render import render_mp3

    spec = contract.pieces()[SAMPLE_PIECE]
    tables = PieceTables(model, spec)
    stats = {"compasses": 0, "skeletons": 0, "fill_draws": 0}
    drawn = [write_one(tables, np.random.default_rng(spec.seed * 1000 + k), runs, stats)
             for k in range(contract.TUNES_PER_PIECE)]  # fmt: skip
    struck = [sum(1 for t in toks if t != REST and tok_onset(t) == 1) for _, toks, _, _ in drawn]
    k = int(np.argmax(struck))
    frame, toks, tune, _ = drawn[k]
    rng2 = np.random.default_rng([spec.seed * 1000 + k, 2])
    while True:
        second, _ = tables.embellish(frame, toks, rng2)
        pitches = [p - spec.anchor for _, p in second]
        if (second != tune and not contract.problems(spec, second) and not copies(second, runs)
                and (min(pitches), max(pitches)) == (frame[1], frame[2])):  # fmt: skip
            break
    print(f"piece {spec.index}, tune k = {k}: {struck[k]} of {N_POS} half bars struck; compass "
          f"{frame[1]}..{frame[2]} from the anchor {spec.anchor}")  # fmt: skip
    for i, t in enumerate([tables.skeleton_tune(toks), tune, second], start=1):
        render_mp3(spec, t, OUT / "samples" / f"feature-{i}.mp3")
        print(f"feature-{i}: {len(t)} notes", t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=contract.TUNES_PER_PIECE)
    ap.add_argument("--report", action="store_true", help="print own measurements; write no tunes")
    ap.add_argument("--samples", action="store_true", help="render the three feature samples")
    ap.add_argument("--fit", action="store_true", help="print the comparison of chains and escape weights")
    ap.add_argument("--tune", action="store_true", help="print the comparison of sampling temperatures")
    args = ap.parse_args()
    if args.fit:
        fit_report()
        raise SystemExit
    t0 = time.time()
    model = Model()
    runs = training_runs()
    t1 = time.time()
    print(f"tables counted in {t1 - t0:.1f} s; {len(model.fills)} distinct fills; {len(runs)} training runs", flush=True)
    if args.tune:
        tune_report(model, runs, args.n)
    elif args.samples:
        samples(model, runs)
    else:
        rows, extra, stats = generate(model, args.n, runs)
        print(f"{len(rows)} tunes in {time.time() - t1:.1f} s", flush=True)
        if args.report:
            report(model, rows, extra, stats)
        else:
            contract.write_tunes(OUT / "tunes.jsonl", rows)
            print("wrote", OUT / "tunes.jsonl")
