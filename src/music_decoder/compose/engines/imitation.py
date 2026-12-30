"""The ``imitation`` engine: new pitches written onto a real passage's structure.

Ported from ``spikes/melody_algos/structure_imitation`` (spec 6.5). A seed, a
training passage of the piece's mode whose chords change in the same places,
gives its structure only: the onset slots of the seven sung bars, the direction
(up, down, same) of every move, and which bars repeat an earlier bar's rhythm
and contour. The pitches are one exact draw from the product of count tables
(scale degree given chord and metre, interval size given direction, chord tone
given metre, register), limited to the grid's mask; a run of repeating bars is
the tune's earlier bars moved by scale steps. A realisation that holds a
training run is drawn again, up to 8 times per seed. The tables and the library
of structures (rhythm, directions and chord-change places, no pitch and no
chord) ship in ``imitation.npz`` and load on the first draw.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt

from music_decoder.compose.engines.base import MelodyRequest
from music_decoder.compose.engines.copyguard import CopyTable, load_copy_table
from music_decoder.compose.engines.grid import (
    LAST,
    N_PITCH,
    N_SLOTS,
    NO,
    REL_HI,
    REL_LO,
    SLOTS_PER_BAR,
    Grid,
    GridEngine,
)
from music_decoder.compose.harmony import chord_pcs
from music_decoder.errors import CompositionError
from music_decoder.types import Note

FloatArray = npt.NDArray[np.float64]

# The pitch model (exponents chosen on the research validation passages)
BETA, GAMMA, DELTA = 0.7, 0.3, 0.5  # exponents of the degree, register and chord-tone weights
FIT = "product"  # a moved run is weighed by the product ("product") or mean ("mean") of its notes
STRENGTH = np.array([3, 0, 1, 0, 2, 0, 1, 0])  # metric strength of an eighth slot in its bar
LONG = 3  # a note that lasts at least this many eighths is "long" (context of the degree table)
GAP_EDGES = [2, 3, 5]  # eighths since the previous onset: 1 | 2 | 3-4 | 5+
MAX_LEAP = 12
SCALE = {0: (0, 2, 4, 5, 7, 9, 11), 1: (0, 2, 3, 5, 7, 8, 10)}  # by mode: major, natural minor

# The tune
SUNG_BARS = 7  # the eighth bar is the held cadence note
SUNG = SUNG_BARS * SLOTS_PER_BAR  # slots of the sung bars
HALF_WINDOW = 9  # every pitch within this many semitones of the tune's centre
SHIFTS = range(-4, 5)  # scale steps a repeated run may move by
MISMATCH = 0.01  # weight of a repeated run whose first note breaks the seed's direction

# The seed
SEED_MIN_NOTES = 14  # in the seven sung bars
SEED_MAX_EMPTY_BARS = 1
SEED_MAX_SPAN = 9  # widest walk, in moves, that the seed's directions force
SEED_COPIED_BARS = (1, 4)  # at least one bar repeats an earlier bar; at most four do
MIN_POOL_SONGS = 60  # widen to seeds with nearer-miss chord changes until this many songs
REALISATIONS = 8  # tries per seed
MAX_DROPPED_SEEDS = 50  # seeds a candidate may drop before the engine gives up

P = np.arange(REL_LO, REL_HI + 1)  # the pitch axis, relative to the anchor
NP = N_PITCH

IMITATION_PATH = Path(__file__).resolve().parent.parent / "data" / "engines" / "imitation.npz"
STATS_SHAPES = {
    "deg": (2, 12, 10, 8, 12),
    "ivl_cnt": (2, 4, MAX_LEAP + 1),
    "unsigned": (MAX_LEAP + 1,),
    "reg": (2, 41),
    "centre": (2, NP),
    "ct": (4, 2),
    "literal": (2,),
    "diatonic": (2,),
}
LIBRARY = ("lib_window", "lib_mode", "lib_song", "lib_onset", "lib_dir", "lib_change")


# ---------------------------------------------------------------------------- the seed's structure


@dataclass(frozen=True)
class Structure:
    """What a tune takes from its seed: no pitch."""

    slots: tuple[int, ...]  # onsets of the seven sung bars
    dirs: tuple[int, ...]  # direction of the move into each note (0 for the first)
    bars: tuple[tuple[int, int], ...]  # per bar, its notes [a, b)
    src: tuple[int, ...]  # per bar, the earlier bar it repeats (rhythm and contour), or -1
    group: tuple[int, ...]  # per repeating bar, the first bar of its run of repeating bars, or -1
    span: int  # the widest walk its directions force, in moves

    @property
    def copied(self) -> int:
        return sum(s >= 0 for s in self.src)


def structure_of(onset: npt.NDArray[np.bool_], dirs: npt.NDArray[np.int8]) -> Structure:
    """The structure of a passage from its onsets [56] and the direction [56]
    of the move into each onset (0 at the first onset and where there is none)."""
    slots = np.flatnonzero(onset[:SUNG])
    d = dirs[slots].astype(int)
    bars, pattern, contour = [], [], []
    for b in range(SUNG_BARS):
        a, e = np.searchsorted(slots, [SLOTS_PER_BAR * b, SLOTS_PER_BAR * (b + 1)])
        bars.append((int(a), int(e)))
        pattern.append(tuple((slots[a:e] % SLOTS_PER_BAR).tolist()))
        contour.append(tuple(d[a + 1 : e].tolist()))
    src, group = [-1] * SUNG_BARS, [-1] * SUNG_BARS
    for b in range(1, SUNG_BARS):
        if len(pattern[b]) < 3:
            continue
        cands = [c for c in range(b) if pattern[c] == pattern[b] and contour[c] == contour[b]]
        if not cands:
            continue
        nxt = src[b - 1] + 1
        if src[b - 1] >= 0 and nxt in cands and nxt < group[b - 1]:  # a run repeats a run
            src[b], group[b] = nxt, group[b - 1]
        else:
            src[b], group[b] = cands[0], b
    walk = np.cumsum(d) if len(d) else np.zeros(1, int)
    return Structure(
        slots=tuple(slots.tolist()),
        dirs=tuple(d.tolist()),
        bars=tuple(bars),
        src=tuple(src),
        group=tuple(group),
        span=int(walk.max() - walk.min()),
    )


def usable(st: Structure) -> bool:
    """Whether a passage may seed a tune: enough notes, few empty bars, a
    walk that fits the window, and some (not too much) repetition."""
    empty = sum(a == b for a, b in st.bars)
    return (
        len(st.slots) >= SEED_MIN_NOTES
        and empty <= SEED_MAX_EMPTY_BARS
        and st.span <= SEED_MAX_SPAN
        and SEED_COPIED_BARS[0] <= st.copied <= SEED_COPIED_BARS[1]
    )


# ---------------------------------------------------------------------------- the shipped data


def interval_table(ivl_cnt: FloatArray) -> FloatArray:
    """P(size | direction, gap class), sizes 1..MAX_LEAP (index 0 is unused and zero)."""
    cnt = ivl_cnt + 0.5
    cnt[:, :, 0] = 0
    out: FloatArray = cnt / cnt.sum(-1, keepdims=True)
    return out


def kernels(stats: dict[str, FloatArray]) -> tuple[FloatArray, FloatArray]:
    """Weights of a move [from, to]: per (direction + 1, gap class) the interval's size
    given the direction (the identity for a repeated note); and, with the direction left
    free, by size alone."""
    ivl = interval_table(stats["ivl_cnt"])
    delta = P[None, :] - P[:, None]
    size = np.minimum(np.abs(delta), MAX_LEAP)
    kern = np.zeros((3, 4, NP, NP))
    for g in range(4):
        kern[0, g] = np.where((delta < 0) & (delta >= -MAX_LEAP), ivl[0, g, size], 0.0)
        kern[1, g] = np.eye(NP)
        kern[2, g] = np.where((delta > 0) & (delta <= MAX_LEAP), ivl[1, g, size], 0.0)
    free = np.where(np.abs(delta) <= MAX_LEAP, stats["unsigned"][size], 0.0)
    return kern, free


@dataclass(frozen=True, eq=False)
class ImitationData:
    """The count tables, the move kernels and the library of usable seeds."""

    stats: dict[str, FloatArray]
    kern: FloatArray  # [3, 4, 32, 32]
    free: FloatArray  # [32, 32]
    mode: npt.NDArray[np.int8]  # [M]
    song: npt.NDArray[np.int32]  # [M]
    onset: npt.NDArray[np.bool_]  # [M, 56]
    dirs: npt.NDArray[np.int8]  # [M, 56]
    change: npt.NDArray[np.bool_]  # [M, 56]
    _structures: dict[int, Structure] = field(default_factory=dict)

    def structure(self, row: int) -> Structure:
        """Library row ``row``'s structure, computed once."""
        if row not in self._structures:
            self._structures[row] = structure_of(self.onset[row], self.dirs[row])
        return self._structures[row]


def read_data(path: Path) -> ImitationData:
    """The tables and library of the file at ``path``; CompositionError names the path
    on failure."""
    if not path.is_file():
        raise CompositionError(f"melody engine data not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as z:
            extra = set(z.files) - set(STATS_SHAPES) - set(LIBRARY)
            if extra:
                raise ValueError(f"unexpected arrays {sorted(extra)}")
            stats = {k: np.asarray(z[k], dtype=np.float64) for k in STATS_SHAPES}
            lib = {k: np.asarray(z[k]) for k in LIBRARY}
        for k, shape in STATS_SHAPES.items():
            if stats[k].shape != shape:
                raise ValueError(f"{k} {stats[k].shape}, expected {shape}")
        m = len(lib["lib_mode"])
        for k in LIBRARY:
            want = (m, SUNG) if k in ("lib_onset", "lib_dir", "lib_change") else (m,)
            if lib[k].shape != want:
                raise ValueError(f"{k} {lib[k].shape}, expected {want}")
        kern, free = kernels(stats)
    except Exception as exc:
        raise CompositionError(f"melody engine data not readable: {path} ({exc})") from exc
    return ImitationData(
        stats=stats,
        kern=kern,
        free=free,
        mode=lib["lib_mode"].astype(np.int8),
        song=lib["lib_song"].astype(np.int32),
        onset=lib["lib_onset"].astype(bool),
        dirs=lib["lib_dir"].astype(np.int8),
        change=lib["lib_change"].astype(bool),
    )


_cached_data = cache(read_data)


# ---------------------------------------------------------------------------- the seed pool


def seed_pool(grid: Grid, data: ImitationData) -> dict[int, list[int]]:
    """Library rows of the grid's mode, by song, whose chords change where the
    piece's do over the sung bars, widened one change at a time until at least
    MIN_POOL_SONGS songs have one."""
    codes = [
        (int(grid.root[SLOTS_PER_BAR * b]), int(grid.quality[SLOTS_PER_BAR * b]))
        for b in range(SUNG_BARS)
    ]
    want = np.zeros(SUNG, bool)
    for b in range(1, SUNG_BARS):
        want[SLOTS_PER_BAR * b] = codes[b] != codes[b - 1]
    # chord changes the seed has and the piece lacks, or the reverse
    dist = (data.change != want).sum(1)
    dist[data.mode != grid.mode] = 10**6
    pool: dict[int, list[int]] = {}
    for d in range(SUNG):
        for i in np.nonzero(dist == d)[0].tolist():
            pool.setdefault(int(data.song[i]), []).append(i)
        if len(pool) >= MIN_POOL_SONGS:
            return pool
    raise CompositionError(
        f"melody_engine 'imitation': fewer than {MIN_POOL_SONGS} songs "
        "have a seed passage in this mode"
    )


# ---------------------------------------------------------------------------- writing the pitches


class Infeasible(Exception):
    """No pitch can follow under the seed's structure and the allowed pitches."""


def scale_shift(p: int, k: int, scale: tuple[int, ...]) -> int:
    """Relative pitch ``p`` moved by ``k`` scale steps (a note off the scale keeps its
    sharpening)."""
    octave, pc = divmod(p, 12)
    idx = max(i for i, s in enumerate(scale) if s <= pc)
    o2, i2 = divmod(octave * 7 + idx + k, 7)
    return o2 * 12 + scale[i2] + (pc - scale[idx])


def cadence_indices(row: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
    """[32]: for each pitch index, the allowed index of ``row`` nearest it; ties go to the lower."""
    allowed = [int(j) for j in np.flatnonzero(row)]
    return np.array(
        [min(allowed, key=lambda j: (abs(j - i), j)) for i in range(NP)], dtype=np.int64
    )


def realise(
    grid: Grid,
    tones: Sequence[Sequence[int]],
    st: Structure,
    data: ImitationData,
    rng: np.random.Generator,
) -> npt.NDArray[np.int64]:
    """A row [64] on the structure ``st`` over ``grid`` (``tones``: each bar's
    chord tones relative to the tonic); raises Infeasible.

    The free notes are one draw from the product of all their weights (each
    note's pitch weight, each move's interval weight in the seed's direction),
    made exactly with backward messages, so a note is chosen knowing what the
    notes after it need."""
    stats = data.stats
    mode, scale = grid.mode, SCALE[grid.mode]
    codes = [
        (int(grid.root[SLOTS_PER_BAR * b]), int(grid.quality[SLOTS_PER_BAR * b]))
        for b in range(SUNG_BARS)
    ]
    n = len(st.slots)
    gap_out = [b - a for a, b in zip(st.slots, st.slots[1:], strict=False)] + [SUNG - st.slots[-1]]
    gap = np.digitize([9, *gap_out[:-1]], GAP_EDGES)

    # the tune's register: a centre drawn from where real passages lie, and a window around it
    centre = int(rng.choice(P, p=stats["centre"][mode]))
    centre = int(np.clip(centre, REL_LO + HALF_WINDOW, REL_HI - HALF_WINDOW))
    inside = np.abs(P - centre) <= HALF_WINDOW
    # most real passages keep to the scale and their chords: so does this tune, as often as they do
    diatonic = bool(rng.random() < stats["diatonic"][mode])

    # each note's weight per pitch: degree given chord and metre, register, chord tone given metre;
    # zero outside the window, the scale-or-chord rule when drawn, and the grid's mask
    E = np.zeros((n, NP))
    for t, slot in enumerate(st.slots):
        bar, strength = slot // SLOTS_PER_BAR, STRENGTH[slot % SLOTS_PER_BAR]
        e = (
            stats["deg"][
                mode, codes[bar][0], codes[bar][1], strength * 2 + (gap_out[t] >= LONG), P % 12
            ]
            ** BETA
        )
        e = e * stats["reg"][mode, np.clip(P - centre, -20, 20) + 20] ** GAMMA
        e = e * stats["ct"][strength, np.isin(P % 12, tones[bar]).astype(int)] ** DELTA
        in_key = np.isin(P % 12, scale) | np.isin(P % 12, tones[bar])
        allowed = inside & in_key if diatonic else inside
        E[t] = np.where(allowed & grid.mask[slot], e, 0.0)

    def step(t: int, free: bool = False) -> FloatArray:
        """Weight of each move [pitch of note t-1, pitch of note t]: the interval's size
        given the seed's direction there (any direction when ``free``), times the weight
        of the pitch reached."""
        kern = data.free if free else data.kern[st.dirs[t] + 1, gap[t]]
        out: FloatArray = kern * E[t][None, :]
        return out

    def scaled(v: FloatArray) -> FloatArray:
        return v / v.max() if v.max() > 0 else v

    # the ending: the last sung note should reach the cadence note by a likely interval
    cad_index = cadence_indices(grid.mask[LAST])
    cad = cad_index + REL_LO
    ending = np.where(
        np.abs(cad - centre) <= HALF_WINDOW,
        stats["unsigned"][np.minimum(np.abs(cad - P), MAX_LEAP)],
        0.0,
    )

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
    messages: dict[int, list[FloatArray]] = {}

    def backward(u: int) -> list[FloatArray]:
        """For the free unit u: per note and pitch, the weight of everything the unit
        still has to write."""
        if u not in messages:
            _, a, e, _ = units[u]
            msg = [np.ones(NP)] * (e - a)
            msg[-1] = ending if e == n else np.ones(NP)
            for t in range(e - 1, a, -1):
                msg[t - a - 1] = scaled(step(t) @ msg[t - a])
            messages[u] = msg
        return messages[u]

    def entry(u: int) -> FloatArray:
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
                    # the seed's direction cannot be kept after a repeated bar
                    if wgt.sum() <= 0 and t == a:
                        wgt = step(t, free=True)[q] * msg[0]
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
            options, base, after = [], [], []
            for k in SHIFTS:
                new = [scale_shift(pitch[t], k, scale) for t in source]
                if any(abs(p - centre) > HALF_WINDOW for p in new):
                    continue
                if any(
                    np.sign(y - x) != np.sign(pitch[j] - pitch[i])
                    for x, y, i, j in zip(new, new[1:], source, source[1:], strict=False)
                ):
                    continue  # the move would flatten a step: the contour must stay
                each = np.array([E[t][p - REL_LO] for t, p in zip(range(a, e), new, strict=True)])
                if each.min() <= 0:
                    continue  # a note the tune may not use
                fit = float(np.exp(np.log(each).mean() if FIT == "mean" else np.log(each).sum()))
                keeps = int(np.sign(new[0] - q)) == d and abs(new[0] - q) <= MAX_LEAP
                size = min(abs(new[0] - q), MAX_LEAP)
                if keeps:
                    join = data.kern[d + 1, gap[a], q - REL_LO, new[0] - REL_LO]
                else:
                    join = MISMATCH * stats["unsigned"][size]
                prior = literal if k == 0 else (1 - literal) / (len(SHIFTS) - 1)
                options.append((k, new))
                base.append(prior * fit * join)
                after.append(ahead[new[-1] - REL_LO])
            if not options:
                raise Infeasible
            wgt = np.array(base) * np.array(after)
            # nothing that follows can keep the seed's direction: the next note is freed
            if wgt.sum() <= 0:
                wgt = np.array(base)
            pick = int(rng.choice(len(options), p=wgt / wgt.sum()))
            pitch[a:e] = options[pick][1]

    row = np.full(N_SLOTS, NO, dtype=np.int64)
    row[list(st.slots)] = np.array(pitch) - REL_LO
    row[LAST] = cad_index[pitch[-1] - REL_LO]
    return row


# ---------------------------------------------------------------------------- the engine


def _copies(row: npt.NDArray[np.int64], grid: Grid, table: CopyTable) -> bool:
    """Whether the row holds a training run (onsets in sixteenths, MIDI pitches)."""
    slots = np.flatnonzero(row != NO)
    return table.has_run((2 * slots).tolist(), (grid.anchor + REL_LO + row[slots]).tolist())


def write_seed(
    grid: Grid,
    tones: Sequence[Sequence[int]],
    st: Structure,
    data: ImitationData,
    table: CopyTable,
    rng: np.random.Generator,
) -> npt.NDArray[np.int64] | None:
    """A realisation of ``st`` that holds no training run, in up to REALISATIONS tries, or None."""
    for _ in range(REALISATIONS):
        try:
            row = realise(grid, tones, st, data, rng)
        except Infeasible:
            continue
        if not _copies(row, grid, table):
            return row
    return None


class ImitationEngine(GridEngine):
    """A seed passage's structure with new pitches; the data load on the first draw."""

    name = "imitation"

    def __init__(self, table: Callable[[], CopyTable] = load_copy_table) -> None:
        self._table = table
        self._data: ImitationData | None = None
        self._bar_pcs: list[frozenset[int]] = []
        self.last_seed_songs: list[int] = []  # the seed song of each row of the latest draw

    def write(self, request: MelodyRequest, seeds: Sequence[int]) -> list[tuple[Note, ...]]:
        piece = request.piece
        # the chords' own pitch classes: the grid codes an unusual chord only as "other"
        self._bar_pcs = [frozenset(chord_pcs(piece.chord_of_bar(b))) for b in range(piece.n_bars)]
        return super().write(request, seeds)

    def _draw(self, grid: Grid, rngs: Sequence[np.random.Generator]) -> npt.NDArray[np.int64]:
        if self._data is None:
            self._data = _cached_data(IMITATION_PATH)
        data, table = self._data, self._table()
        tones = [sorted({(pc - grid.tonic_pc) % 12 for pc in pcs}) for pcs in self._bar_pcs]
        pool = seed_pool(grid, data)
        songs = sorted(pool)
        free_songs = list(songs)
        rows = np.full((len(rngs), N_SLOTS), NO, dtype=np.int64)
        self.last_seed_songs = []
        for i, rng in enumerate(rngs):
            for _ in range(MAX_DROPPED_SEEDS):
                if not free_songs:  # every song has served: the pool starts again
                    free_songs = list(songs)
                song = free_songs.pop(int(rng.integers(len(free_songs))))
                st = data.structure(int(rng.choice(pool[song])))
                row = write_seed(grid, tones, st, data, table, rng)
                if row is not None:
                    break
            else:
                raise CompositionError(
                    f"melody_engine {self.name!r}: "
                    "no seed passage fits this piece's reachable pitches"
                )
            rows[i] = row
            self.last_seed_songs.append(song)
        return rows
