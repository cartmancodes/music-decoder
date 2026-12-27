"""constrained_markov: a back-off Markov model of melody on the eighth grid, sampled exactly
under unary constraints by backward messages (Pachet, Roy & Barbieri 2011), with whole-tune
rejection against copied 8-note runs (the MaxOrder condition of Papadopoulos, Roy & Pachet 2014).

    python spikes/melody_algos/constrained_markov/generate.py             # train if needed, write the 400 tunes
    python spikes/melody_algos/constrained_markov/generate.py --validate  # compare model variants on the validation passages
    python spikes/melody_algos/constrained_markov/generate.py --measure   # the algorithm's own statistics of the written tunes
    python spikes/melody_algos/constrained_markov/generate.py --samples   # the three feature samples

See NOTES.md beside this file.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract, data  # noqa: E402

ALGO = "constrained_markov"
MODEL_DIR = contract.ROOT / "models" / ALGO
OUT_DIR = contract.ROOT / "out" / ALGO
MODEL_FILE = MODEL_DIR / "model.npz"
RUNS_FILE = MODEL_DIR / "runs8.npy"

NP = contract.REL_HI - contract.REL_LO + 1  # 32 relative pitches
NONE = NP  # "no pitch yet"
NS = NP + 1
N_GEN = 56  # slots of bars 1 to 7
LAST = 56  # the cadence slot
RUN = 8  # no run of this many notes may equal a run of a training song
THIRD = 4  # semitones: the last note lies within this of the cadence pitch
SPAN_MAX = 19  # the largest span a tune may have (98.7% of training passages are within it)
BATCH = 24  # attempts drawn per tune and round of the rejection step

# ---------------------------------------------------------------------------------------------
# Features of a slot's context. The state of the chain is (mask8, p2, p1): the onsets of the
# last eight slots and the last two sounding pitches. Everything else is given by the slot.
CARD = {
    "mode": 2, "p1": NS, "p2": NS, "root": 12, "qual": 10, "tri": 3, "met": 4, "pos": 8,
    "db": 4, "bar": 8, "mask8": 256, "mask4": 16, "mask2": 4, "tempo": 3,
}  # fmt: skip
MET = np.array([0, 3, 2, 3, 1, 3, 2, 3])  # downbeat, beat 3, beats 2 and 4, off-beats
TRI = np.array([0, 1, 0, 1, 0, 1, 2, 0, 2, 2])  # major third, minor third, neither
_low = np.array([8] + [(m & -m).bit_length() - 1 for m in range(1, 256)])  # slots since onset - 1
DB = np.select([_low == 0, _low == 1, _low <= 3], [0, 1, 2], 3)  # gap bucket: 1, 2, 3-4, 5+
R0 = (np.arange(256) << 1) & 255  # mask after a slot without an onset
R1 = R0 | 1  # mask after a slot with one

# The chosen variant (see --validate and NOTES.md): contexts from general to specific.
RHYTHM_CHAIN = [("pos",), ("pos", "mask2"), ("pos", "mask4"), ("pos", "mask8"), ("pos", "mask8", "bar")]
PITCH_CHAIN = [
    ("mode",),
    ("mode", "p1"),
    ("mode", "p1", "root", "tri"),
    ("mode", "p1", "root", "qual"),
    ("mode", "p1", "p2", "root", "qual"),
    ("mode", "p1", "p2", "root", "qual", "pos"),
    ("mode", "p1", "p2", "root", "qual", "pos", "db"),
]
ESCAPE = 64.0  # weight of the Witten-Bell escape count (songs repeat themselves: counts overstate)


def tempo_bucket(tempo):
    return np.digitize(tempo, [100, 130])


def pack(F: dict, names: tuple[str, ...]) -> np.ndarray:
    out = np.zeros((), dtype=np.int64)
    for name in names:
        out = out * CARD[name] + np.asarray(F[name], dtype=np.int64)
    return out


class Level:
    """Counts of one context: n(context, symbol), N(context), T(context) = distinct symbols."""

    def __init__(self, keys: np.ndarray, cnt: np.ndarray, n_sym: int):
        self.keys, self.cnt, self.n_sym = keys, cnt, n_sym
        ctx = keys // n_sym
        self.ctxs, first = np.unique(ctx, return_index=True)
        self.total = np.add.reduceat(cnt, first) if len(cnt) else cnt
        self.distinct = np.diff(np.append(first, len(ctx)))

    @classmethod
    def fit(cls, ctx: np.ndarray, sym: np.ndarray, n_sym: int) -> "Level":
        keys, cnt = np.unique(ctx.astype(np.int64) * n_sym + sym, return_counts=True)
        return cls(keys, cnt.astype(np.int64), n_sym)

    def lookup(self, ctx: np.ndarray, sym: np.ndarray):
        key = ctx * self.n_sym + sym
        i = np.searchsorted(self.keys, key).clip(max=len(self.keys) - 1)
        n = np.where(self.keys[i] == key, self.cnt[i], 0)
        j = np.searchsorted(self.ctxs, ctx).clip(max=len(self.ctxs) - 1)
        hit = self.ctxs[j] == ctx
        return n, np.where(hit, self.total[j], 0), np.where(hit, self.distinct[j], 0)


class Chain:
    """Interpolated back-off (Witten-Bell): P_k = (n_k + e*T_k*P_(k-1)) / (N_k + e*T_k), from a
    uniform P_0 up the contexts of ``names``."""

    def __init__(self, names, n_sym: int, escape: float = ESCAPE):
        self.names, self.n_sym, self.escape, self.levels = [tuple(n) for n in names], n_sym, escape, []

    def fit(self, F: dict, sym: np.ndarray, sel: np.ndarray | None = None) -> "Chain":
        for names in self.names:
            ctx = np.broadcast_to(pack(F, names), sym.shape)
            self.levels.append(Level.fit(ctx[sel] if sel is not None else ctx.ravel(), sym[sel] if sel is not None else sym.ravel(), self.n_sym))
        return self

    def prob(self, F: dict, sym: np.ndarray) -> np.ndarray:
        p = np.full(np.shape(sym), 1.0 / self.n_sym)
        for names, level in zip(self.names, self.levels):
            ctx = np.broadcast_to(pack(F, names), np.shape(sym))
            n, total, distinct = level.lookup(ctx, sym)
            esc = self.escape * distinct
            p = np.where(total > 0, (n + esc * p) / np.maximum(total + esc, 1e-300), p)
        return p

    def arrays(self, prefix: str) -> dict:
        out = {}
        for i, level in enumerate(self.levels):
            out[f"{prefix}{i}_keys"], out[f"{prefix}{i}_cnt"] = level.keys, level.cnt.astype(np.int32)
        return out

    def load(self, z, prefix: str) -> "Chain":
        self.levels = [
            Level(z[f"{prefix}{i}_keys"], z[f"{prefix}{i}_cnt"].astype(np.int64), self.n_sym)
            for i in range(len(self.names))
        ]
        return self


def window_features(w: dict):
    """(features per slot, onset flags, pitch index per slot) of a set of passages."""
    pitch = w["pitch"]
    n = len(pitch)
    on = pitch != data.NO_ONSET
    q = np.where(on, pitch.astype(np.int16) - contract.REL_LO, 0)
    p1 = np.full((n, 64), NONE, np.int16)
    p2 = np.full((n, 64), NONE, np.int16)
    mask = np.zeros((n, 64), np.int16)
    c1, c2, m = np.full(n, NONE), np.full(n, NONE), np.zeros(n, np.int64)
    for t in range(64):
        p1[:, t], p2[:, t], mask[:, t] = c1, c2, m
        o = on[:, t]
        c2 = np.where(o, c1, c2)
        c1 = np.where(o, q[:, t], c1)
        m = ((m << 1) | o) & 255
    slot = np.arange(64)[None, :]
    qual = w["quality"].astype(np.int16)
    F = {
        "mode": w["mode"].astype(np.int16)[:, None], "p1": p1, "p2": p2,
        "root": w["root"].astype(np.int16), "qual": qual, "tri": TRI[qual],
        "met": MET[slot % 8], "pos": slot % 8, "db": DB[mask], "bar": slot // 8,
        "mask8": mask, "mask4": mask & 15, "mask2": mask & 3,
        "tempo": tempo_bucket(w["tempo"])[:, None],
    }  # fmt: skip
    return F, on, q


def train(rhythm_names=RHYTHM_CHAIN, pitch_names=PITCH_CHAIN, escape=ESCAPE):
    F, on, q = window_features(data.windows("train"))
    rhythm = Chain(rhythm_names, 2, escape).fit(F, on.astype(np.int64))
    pitch = Chain(pitch_names, NP, escape).fit(F, q.astype(np.int64), on)
    return rhythm, pitch


def bits_per_bar(rhythm: Chain, pitch: Chain, split: str = "valid") -> tuple[float, float]:
    """(rhythm bits, pitch bits) per bar of the passages of ``split``."""
    F, on, q = window_features(data.windows(split))
    pr = rhythm.prob(F, on.astype(np.int64))
    pp = pitch.prob(F, q.astype(np.int64))
    bars = on.size / 8
    return float(-np.log2(pr).sum() / bars), float(-np.log2(pp[on]).sum() / bars)


def load_model() -> tuple[Chain, Chain, float]:
    """The saved model; counted from the training passages first if it is not there."""
    seconds = 0.0
    if not MODEL_FILE.is_file():
        t0 = time.time()
        rhythm, pitch = train()
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(MODEL_FILE, **rhythm.arrays("r"), **pitch.arrays("p"))
        seconds = time.time() - t0
    with np.load(MODEL_FILE) as z:
        return Chain(RHYTHM_CHAIN, 2).load(z, "r"), Chain(PITCH_CHAIN, NP).load(z, "p"), seconds


# ---------------------------------------------------------------------------------------------
# Copied runs: a run of RUN notes is its intervals and onset gaps (in sixteenths).
_MULT = np.random.default_rng(8).integers(1, 2**63, size=RUN - 1, dtype=np.uint64) * np.uint64(2) + np.uint64(1)


def run_hashes(onsets16, pitches) -> np.ndarray:
    ons, ps = np.asarray(onsets16, dtype=np.int64), np.asarray(pitches, dtype=np.int64)
    if len(ps) < RUN:
        return np.zeros(0, np.uint64)
    code = ((np.diff(ps) + 128) * 256 + np.diff(ons).clip(0, 255)).astype(np.uint64)
    n = len(code) - (RUN - 1) + 1
    h = np.zeros(n, np.uint64)
    for j in range(RUN - 1):
        h += code[j : j + n] * _MULT[j]
    return h


def training_runs() -> tuple[np.ndarray, float]:
    """Sorted hashes of every RUN-note run of the training songs, read one song at a time."""
    seconds = 0.0
    if not RUNS_FILE.is_file():
        t0 = time.time()
        parts = []
        with (data.DATA / "songs_train.jsonl").open() as fh:
            for line in fh:
                notes = json.loads(line)["notes"]
                parts.append(run_hashes([n[0] for n in notes], [n[2] for n in notes]))
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        np.save(RUNS_FILE, np.unique(np.concatenate(parts)))
        seconds = time.time() - t0
    return np.load(RUNS_FILE), seconds


def copied_runs(tune, table: np.ndarray) -> int:
    """How many of the tune's RUN-note runs occur in a training song."""
    mine = run_hashes([2 * s for s, _ in tune], [p for _, p in tune])
    if not len(mine):
        return 0
    at = np.searchsorted(table, mine).clip(max=len(table) - 1)
    return int((table[at] == mine).sum())


# ---------------------------------------------------------------------------------------------
class Sampler:
    """The model compiled for one piece: a matrix per slot, the unary constraints, the messages."""

    def __init__(self, spec, rhythm: Chain, pitch: Chain):
        self.spec = spec
        mode = 0 if spec.mode == "major" else 1
        codes = spec.bar_chord_codes()
        r = np.arange(256)
        self.a = np.empty((N_GEN, 256))  # P(onset at slot t | mask)
        self.W: list[np.ndarray] = []  # per slot: P(pitch | gap bucket, p2, p1) [4, 33, 33, 32]
        db, p2, p1, q = np.meshgrid(np.arange(4), np.arange(NS), np.arange(NS), np.arange(NP), indexing="ij")
        cache: dict[tuple, np.ndarray] = {}
        used = {n for names in pitch.names for n in names}
        for t in range(N_GEN):
            bar, pos = divmod(t, 8)
            root, qual = codes[bar]
            F = {"mode": mode, "pos": pos, "bar": bar, "mask8": r, "mask4": r & 15, "mask2": r & 3,
                 "tempo": int(tempo_bucket(spec.tempo)), "met": int(MET[pos]), "root": root, "qual": qual,
                 "tri": int(TRI[qual]), "db": db, "p1": p1, "p2": p2}  # fmt: skip
            self.a[t] = rhythm.prob({k: v for k, v in F.items() if k not in ("db", "p1", "p2")}, np.ones(256, np.int64))
            key = tuple(F[k] for k in ("root", "qual", "met", "pos", "bar") if k in used)
            if key not in cache:
                cache[key] = pitch.prob(F, q)
            self.W.append(cache[key])
        # the three unary constraints
        pcs = spec.bar_chord_pcs()
        self.pc = (spec.anchor + contract.REL_LO + np.arange(NP)) % 12
        self.need_on = np.zeros(N_GEN, bool)
        self.allow = np.ones((N_GEN, NP))
        self.changes = [b for b in range(1, 7) if pcs[b] != pcs[b - 1]]
        for b in range(7):
            self.need_on[8 * b] = True
        for b in self.changes:
            self.allow[8 * b] = np.isin(self.pc, list(pcs[b]))
        absolute = spec.anchor + contract.REL_LO + np.arange(NP)
        self.last_ok = np.array([abs(spec.cadence_pitch(int(p)) - int(p)) <= THIRD for p in absolute], float)

    def messages(self, need_on=None, forbid_on=None) -> np.ndarray:
        """beta[t][mask, p2, p1]: the probability that slots t.. satisfy every constraint, from
        that state. ``need_on`` / ``forbid_on`` add a fixed rhythm (extra unary constraints)."""
        need = self.need_on if need_on is None else (self.need_on | need_on)
        forbid = np.zeros(N_GEN, bool) if forbid_on is None else forbid_on
        beta = np.zeros((N_GEN + 1, 256, NS, NS))
        beta[N_GEN, :, :, :NP] = self.last_ok
        for t in range(N_GEN - 1, -1, -1):
            nxt = beta[t + 1]
            onset = np.empty((256, NS, NS))
            for b in range(4):
                rs = np.flatnonzero(DB == b)
                onset[rs] = np.einsum("apq,rpq->rap", self.W[t][b] * self.allow[t], nxt[R1[rs]][:, :, :NP])
            a = self.a[t][:, None, None] * (0.0 if forbid[t] else 1.0)
            stay = (1.0 - self.a[t][:, None, None]) * (0.0 if need[t] else 1.0)
            beta[t] = stay * nxt[R0] + a * onset
        self._need, self._forbid = need, forbid
        return beta

    def draw(self, u: np.ndarray, beta: np.ndarray | None) -> np.ndarray:
        """One sequence per row of uniforms ``u`` [n, 56]: the pitch index per slot, -1 without
        an onset. With ``beta`` the walk is the constrained one; with None the plain model."""
        n = len(u)
        r, p2, p1 = np.zeros(n, np.int64), np.full(n, NONE), np.full(n, NONE)
        out = np.full((n, N_GEN), -1, np.int64)
        for t in range(N_GEN):
            a = self.a[t][r]
            w_on = a[:, None] * self.W[t][DB[r], p2, p1]
            w_no = 1.0 - a
            if beta is not None:
                nxt = beta[t + 1]
                w_on = w_on * self.allow[t] * nxt[R1[r], p1][:, :NP] * (0.0 if self._forbid[t] else 1.0)
                w_no = w_no * nxt[R0[r], p2, p1] * (0.0 if self._need[t] else 1.0)
            c = np.cumsum(w_on, axis=1)
            x = u[:, t] * (w_no + c[:, -1])
            if np.any(w_no + c[:, -1] <= 0):
                raise RuntimeError("no continuation satisfies the constraints")
            is_on = (x >= w_no) & (c[:, -1] > 0)
            y = np.minimum(x - w_no, np.nextafter(c[:, -1], 0)).clip(min=0)
            q = (c <= y[:, None]).sum(1)
            out[:, t] = np.where(is_on, q, -1)
            p2 = np.where(is_on, p1, p2)
            p1 = np.where(is_on, q, p1)
            r = np.where(is_on, R1[r], R0[r])
        return out

    def tune(self, seq: np.ndarray) -> list[list[int]]:
        """The sequence as a contract tune, with the held cadence note added."""
        base = self.spec.anchor + contract.REL_LO
        notes = [[int(t), int(base + seq[t])] for t in np.flatnonzero(seq >= 0)]
        notes.append([LAST, self.spec.cadence_pitch(notes[-1][1] if notes else self.spec.anchor)])
        return notes

    def unary_failures(self, tune) -> list[str]:
        """Which of the three unary constraints the tune breaks."""
        at = {s: p for s, p in tune}
        pcs = self.spec.bar_chord_pcs()
        out = []
        if any(8 * b not in at for b in range(7)):
            out.append("a bar without an onset on its first slot")
        if any(8 * b in at and at[8 * b] % 12 not in pcs[b] for b in self.changes):
            out.append("no chord tone where the chord changes")
        if len(tune) < 2 or abs(tune[-1][1] - tune[-2][1]) > THIRD:
            out.append("last note further than a third from the cadence pitch")
        return out

    def readable(self, tune) -> bool:
        """At most SPAN_MAX wide, and within what both judges read: -12..+17 from the tonic at or
        below the tune's median pitch (``contract.readable``; the first run used -12..+19)."""
        ps = [int(p) for _, p in tune]
        return max(ps) - min(ps) <= SPAN_MAX and contract.readable(self.spec, ps)

    def accepted(self, beta, seed: int, table: np.ndarray, stats: dict | None = None):
        """The first draw of the stream of ``seed`` that copies no run of RUN notes and is
        readable: whole-tune rejection, so the accepted tune keeps the model's probabilities."""
        rng = np.random.default_rng(seed)
        for _ in range(200):
            for seq in self.draw(rng.random((BATCH, N_GEN)), beta):
                tune = self.tune(seq)
                copied, readable = copied_runs(tune, table) > 0, self.readable(tune)
                if stats is not None:
                    stats["draws"] += 1
                    stats["copied"] += copied
                    stats["unreadable"] += not readable
                if not copied and readable:
                    return tune
        raise RuntimeError(f"seed {seed}: no acceptable tune in {200 * BATCH} draws")


def generate() -> None:
    t0 = time.time()
    rhythm, pitch, t_model = load_model()
    table, t_runs = training_runs()
    t_ready = time.time()
    rows, report = [], []
    for spec in contract.pieces():
        sampler = Sampler(spec, rhythm, pitch)
        beta = sampler.messages()
        start = beta[0, 0, NONE, NONE]
        stats = {"draws": 0, "copied": 0, "unreadable": 0}
        for k in range(contract.TUNES_PER_PIECE):
            tune = sampler.accepted(beta, spec.seed * 1000 + k, table, stats)
            assert not contract.problems(spec, tune), contract.problems(spec, tune)
            assert not sampler.unary_failures(tune), sampler.unary_failures(tune)
            assert copied_runs(tune, table) == 0 and sampler.readable(tune)
            rows.append({"piece": spec.index, "k": k, "tune": tune})
        # the plain model, for the share that meets the constraints by chance
        free = sampler.draw(np.random.default_rng(spec.seed).random((4000, N_GEN)), None)
        by_chance = float(np.mean([(seq >= 0).any() and not sampler.unary_failures(sampler.tune(seq)) for seq in free]))
        report.append({
            "exact_share": float(start), "sampled_share": by_chance, "draws": stats["draws"],
            "copied_share": stats["copied"] / stats["draws"], "unreadable_share": stats["unreadable"] / stats["draws"],
        })  # fmt: skip
        print(
            f"piece {spec.index}: constraints met by chance {start:.4%} (exact), {by_chance:.4%} (4000 free draws);"
            f" {stats['draws']} constrained draws, {report[-1]['copied_share']:.1%} copied a run of {RUN},"
            f" {report[-1]['unreadable_share']:.1%} unreadable",
            flush=True,
        )
        del beta
    contract.write_tunes(OUT_DIR / "tunes.jsonl", rows)
    draws = sum(r["draws"] for r in report)
    print(
        f"all pieces: met by chance {np.mean([r['exact_share'] for r in report]):.4%} (exact, mean);"
        f" {draws} constrained draws for {len(rows)} tunes ({len(rows) / draws:.1%} accepted);"
        f" copied {sum(r['copied_share'] * r['draws'] for r in report) / draws:.1%},"
        f" unreadable {sum(r['unreadable_share'] * r['draws'] for r in report) / draws:.1%}"
    )
    print(
        f"{len(rows)} tunes; model counted in {t_model:.1f}s, run table in {t_runs:.1f}s (0 = already there),"
        f" tunes written in {time.time() - t_ready:.1f}s"
    )


# ---------------------------------------------------------------------------------------------
def validate() -> None:
    """Bits per bar on the validation passages for the variants considered."""
    r_full = RHYTHM_CHAIN
    p_full = PITCH_CHAIN
    variants = {
        "chosen": (r_full, p_full, ESCAPE),
        "rhythm: pos only": ([("pos",)], p_full, ESCAPE),
        "rhythm: pos, mask2 (gap <= 2)": (r_full[:2], p_full, ESCAPE),
        "rhythm: pos, mask4": (r_full[:3], p_full, ESCAPE),
        "rhythm: pos, mask8 (no bar)": (r_full[:4], p_full, ESCAPE),
        "rhythm: + tempo": (r_full + [("pos", "mask8", "bar", "tempo")], p_full, ESCAPE),
        "rhythm: + mode": (r_full + [("pos", "mask8", "bar", "mode")], p_full, ESCAPE),
        "pitch: order 0 (mode, chord)": (r_full, [("mode",), ("mode", "root", "tri"), ("mode", "root", "qual")], ESCAPE),
        "pitch: order 1 (p1), no chord": (r_full, p_full[:2], ESCAPE),
        "pitch: order 1 (p1), chord": (r_full, p_full[:4], ESCAPE),
        "pitch: order 2, no chord": (r_full, p_full[:2] + [("mode", "p1", "p2")], ESCAPE),
        "pitch: order 2, chord": (r_full, p_full[:5], ESCAPE),
        "pitch: order 2, chord, pos": (r_full, p_full[:6], ESCAPE),
        "pitch: + bar": (r_full, p_full + [("mode", "p1", "p2", "root", "qual", "pos", "db", "bar")], ESCAPE),
        "pitch: met (4 classes) for pos": (r_full, p_full[:5] + [("mode", "p1", "p2", "root", "qual", "met"), ("mode", "p1", "p2", "root", "qual", "met", "db")], ESCAPE),
        "escape 1 (plain Witten-Bell)": (r_full, p_full, 1.0),
        "escape 8": (r_full, p_full, 8.0),
        "escape 32": (r_full, p_full, 32.0),
        "escape 128": (r_full, p_full, 128.0),
        "escape 256": (r_full, p_full, 256.0),
    }
    print(f"{'variant':36s} rhythm  pitch  total   (bits per bar, validation passages)")
    for name, (rn, pn, esc) in variants.items():
        rhythm, pitch = train(rn, pn, esc)
        rb, pb = bits_per_bar(rhythm, pitch)
        print(f"{name:36s} {rb:6.3f} {pb:6.3f} {rb + pb:6.3f}", flush=True)
    rhythm, pitch = train()
    rb, pb = bits_per_bar(rhythm, pitch, "train")
    print(f"{'chosen, on the training passages':36s} {rb:6.3f} {pb:6.3f} {rb + pb:6.3f}")


def describe(spec, tunes) -> dict:
    """The algorithm's own statistics of a set of tunes of one piece (bars 1 to 7)."""
    pcs = spec.bar_chord_pcs()
    out = {k: [] for k in ("notes_per_bar", "chord_tone", "step", "repeat", "leap", "span", "same_rhythm")}
    for tune in tunes:
        body = [(s, p) for s, p in tune if s < LAST]
        ps = np.array([p for _, p in body])
        iv = np.abs(np.diff(ps))
        out["notes_per_bar"].append(len(body) / 7)
        out["chord_tone"].append(np.mean([p % 12 in pcs[s // 8] for s, p in body]))
        out["step"].append(np.mean((iv >= 1) & (iv <= 2)) if len(iv) else np.nan)
        out["repeat"].append(np.mean(iv == 0) if len(iv) else np.nan)
        out["leap"].append(np.mean(iv >= 5) if len(iv) else np.nan)
        out["span"].append(ps.max() - ps.min())
        bars = [frozenset(s % 8 for s, _ in body if s // 8 == b) for b in range(7)]
        out["same_rhythm"].append(np.mean([bars[b] == bars[b - 1] for b in range(1, 7)]))
    return {k: float(np.nanmean(v)) for k, v in out.items()}


def measure() -> None:
    """Own statistics of the written tunes beside the validation passages (no judge)."""
    specs = {s.index: s for s in contract.pieces()}
    rows = contract.read_tunes(OUT_DIR / "tunes.jsonl")
    mine = [describe(specs[i], [r["tune"] for r in rows if r["piece"] == i]) for i in specs]
    w = data.windows("valid")
    real = {k: [] for k in mine[0]}
    for pitch, root, qual in zip(w["pitch"][:, :56].astype(int), w["root"][:, :56], w["quality"][:, :56]):
        at = np.flatnonzero(pitch != data.NO_ONSET)
        if len(at) < 8:
            continue
        ps, iv = pitch[at], np.abs(np.diff(pitch[at]))
        tones = {0: (0, 4, 7), 1: (0, 3, 7), 2: (0, 4, 7, 11), 3: (0, 3, 7, 10), 4: (0, 4, 7, 10), 5: (0, 3, 6), 6: (0, 5, 7), 7: (0, 4, 8)}
        ct = [(p - root[s]) % 12 in tones[int(qual[s])] for s, p in zip(at, ps) if int(qual[s]) in tones]
        real["notes_per_bar"].append(len(at) / 7)
        real["chord_tone"].append(np.mean(ct) if ct else np.nan)
        real["step"].append(np.mean((iv >= 1) & (iv <= 2)))
        real["repeat"].append(np.mean(iv == 0))
        real["leap"].append(np.mean(iv >= 5))
        real["span"].append(ps.max() - ps.min())
        bars = [frozenset(s % 8 for s in at if s // 8 == b) for b in range(7)]
        real["same_rhythm"].append(np.mean([bars[b] == bars[b - 1] for b in range(1, 7)]))
    print(f"{'measure':16s} {'tunes':>7s} {'real':>7s}   (means; real = validation passages, bars 1 to 7)")
    for k in mine[0]:
        print(f"{k:16s} {np.mean([m[k] for m in mine]):7.3f} {np.nanmean(real[k]):7.3f}")
    table, _ = training_runs()
    notes = [len(r["tune"]) for r in rows]
    print("notes per tune: min", min(notes), "median", int(np.median(notes)), "max", max(notes))
    print("tunes with a copied run of", RUN, "notes:", sum(copied_runs(r["tune"], table) > 0 for r in rows))
    print("distinct tunes:", len({json.dumps(r["tune"]) for r in rows}), "of", len(rows))
    shared = []
    for i in specs:
        seen: set[int] = set()
        for r in (r for r in rows if r["piece"] == i):
            mine = set(run_hashes([2 * s for s, _ in r["tune"]], [p for _, p in r["tune"]]).tolist())
            shared.append(len(mine & seen) / max(len(mine), 1))
            seen |= mine
    print(f"share of a tune's {RUN}-note runs already in an earlier tune of its piece: mean {np.mean(shared):.3f}, max {max(shared):.3f}")


def samples() -> None:
    """Three renderings of one piece: the plain model, the constraints, and a repeated rhythm."""
    from common.render import render_mp3

    rhythm, pitch, _ = load_model()
    table, _ = training_runs()
    samplers = [Sampler(spec, rhythm, pitch) for spec in contract.pieces()]
    # the piece on which the constraints bite hardest: the smallest share met by chance
    shares = [float(s.messages()[0, 0, NONE, NONE]) for s in samplers]
    sampler = samplers[int(np.argmin(shares))]
    spec = sampler.spec
    seed = spec.seed * 1000
    print(f"piece {spec.index} ({spec.scale}: {spec.progression}); constraints met by chance {min(shares):.4%}")
    # 1: the plain model, first draw of the seed's stream (no constraint, no rejection)
    free = sampler.tune(sampler.draw(np.random.default_rng(seed).random((1, N_GEN)), None)[0])
    # 2: the constrained tune k = 0, as in tunes.jsonl
    beta = sampler.messages()
    held = sampler.accepted(beta, seed, table)
    # 3: the rhythm of bars 1-2 of tune 2, required in bars 1-2 and again in bars 5-6
    onsets = {s for s, _ in held}
    fixed = np.zeros(N_GEN, bool)
    fixed[0:16] = fixed[32:48] = True
    wanted = np.array([(t % 32) in onsets for t in range(N_GEN)])
    beta3 = sampler.messages(need_on=fixed & wanted, forbid_on=fixed & ~wanted)
    extra = sampler.accepted(beta3, seed, table)
    assert not sampler.unary_failures(extra)
    assert {s for s, _ in extra if s < 16} == {s - 32 for s, _ in extra if 32 <= s < 48} == {s for s in onsets if s < 16}
    out = OUT_DIR / "samples"
    for i, (label, tune) in enumerate([("plain model", free), ("constrained", held), ("constrained + rhythm of bars 1-2 again in bars 5-6", extra)], 1):
        assert not contract.problems(spec, tune)
        render_mp3(spec, tune, out / f"feature-{i}.mp3")
        print(f"feature-{i}.mp3: {label}; breaks: {sampler.unary_failures(tune) or 'nothing'}; copied runs {copied_runs(tune, table)}")
        print("   ", tune)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--validate", action="store_true")
    p.add_argument("--measure", action="store_true")
    p.add_argument("--samples", action="store_true")
    args = p.parse_args()
    if args.validate:
        validate()
    elif args.measure:
        measure()
    elif args.samples:
        samples()
    else:
        generate()
