"""The frame the grid engines share: 8 bars of 64 eighth slots, 32 pitches from a tonic.

:class:`GridEngine` does every step but the draw (spec 6.5): it checks the
piece is 8 bars, chooses the anchor (the tonic in the octave whose reachable
pitches cover the largest share of the training passages' notes), codes each
slot's chord and the pitches it may sound, keeps the rows a subclass's
``_draw`` writes once they hold a melody, checks every onset against the mask
and turns the rows into notes by ``tune.py``'s rule.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import numpy.typing as npt

from music_decoder.compose.engines.base import MelodyRequest
from music_decoder.compose.engines.data import ENGINE_DATA, read_npz
from music_decoder.compose.harmony import chord_pcs, tonic_pc
from music_decoder.compose.phrase_tokens import chord_code
from music_decoder.compose.rules import cadence_pc
from music_decoder.compose.tune import bar_notes
from music_decoder.errors import CompositionError, InvalidProgressionError
from music_decoder.types import Note

if TYPE_CHECKING:
    from numpy.lib.npyio import NpzFile

BARS, SLOTS_PER_BAR, N_SLOTS, LAST = 8, 8, 64, 56  # LAST: the held last note's slot
REL_LO, REL_HI, N_PITCH, NO = -12, 19, 32, 32  # NO: the row value of a slot with no onset
MIN_NOTES, MAX_DRAWS = 8, 12
ANCHOR_LO, ANCHOR_HI = 24, 96  # the MIDI range the anchor is chosen in

GRID_PATH = ENGINE_DATA / "grid.npz"


@dataclass(frozen=True, eq=False)
class Grid:
    """What a grid engine draws on: the anchor, the key, the tempo, each
    slot's chord and the pitches each slot may sound."""

    anchor: int  # MIDI pitch of relative pitch 0: a tonic
    tonic_pc: int
    mode: int  # 0 major, 1 minor
    tempo_bpm: float
    root: npt.NDArray[np.int64]  # [64] chord root relative to the tonic, 0..11
    quality: npt.NDArray[np.int64]  # [64] index into phrase_tokens.QUALITIES
    tones: tuple[tuple[int, ...], ...]  # [8] each bar's chord pitch classes from the tonic, sorted
    # [64, 32]: pitch anchor + REL_LO + j may sound in the slot; row LAST holds
    # cadence-class pitches only
    mask: npt.NDArray[np.bool_]


def _read_hist(z: NpzFile) -> npt.NDArray[np.float64]:
    hist = np.asarray(z["rel_hist"], dtype=np.float64)
    if hist.shape != (2, N_PITCH):
        raise ValueError(f"rel_hist {hist.shape}")
    return hist


@cache
def _rel_hist(path: Path) -> npt.NDArray[np.float64]:
    """Per mode, the share of the training passages' onsets at each relative pitch."""
    return read_npz(path, _read_hist)


def _anchor(allowed: Sequence[frozenset[int]], tonic: int, hist: npt.NDArray[np.float64]) -> int:
    """The tonic whose 32 pitches cover, on average over the bars, the largest
    share of the training notes; ties go to the lower."""
    best, best_share = -1, -1.0
    for a in range(ANCHOR_LO, ANCHOR_HI + 1):
        if a % 12 != tonic:
            continue
        pitches = np.arange(N_PITCH) + a + REL_LO
        share = float(np.mean([hist[np.isin(pitches, sorted(bar))].sum() for bar in allowed]))
        if share > best_share:
            best, best_share = a, share
    return best


def make_grid(request: MelodyRequest, name: str) -> Grid:
    """The frame of ``request``'s piece; ``name`` (the engine's) goes in error messages."""
    piece = request.piece
    tonic = tonic_pc(piece.scale)
    mode = 0 if piece.scale.mode == "major" else 1
    anchor = _anchor(request.allowed, tonic, _rel_hist(GRID_PATH)[mode])
    pcs = [frozenset(chord_pcs(piece.chord_of_bar(b))) for b in range(BARS)]
    codes = [chord_code(bar, tonic) for bar in pcs]
    root = np.repeat(np.array([r for r, _ in codes], dtype=np.int64), SLOTS_PER_BAR)
    quality = np.repeat(np.array([q for _, q in codes], dtype=np.int64), SLOTS_PER_BAR)
    pitches = np.arange(N_PITCH) + anchor + REL_LO
    bar_mask = np.stack([np.isin(pitches, sorted(request.allowed[b])) for b in range(BARS)])
    mask = np.repeat(bar_mask, SLOTS_PER_BAR, axis=0)
    mask[LAST] &= pitches % 12 == cadence_pc(piece.scale, piece.progression[-1])
    for b in range(BARS):
        if not mask[b * SLOTS_PER_BAR : (b + 1) * SLOTS_PER_BAR].any():
            raise CompositionError(
                f"melody_engine {name!r}: bar {b + 1} has no reachable pitch in its range"
            )
    if not mask[LAST].any():
        raise CompositionError(
            f"melody_engine {name!r}: bar {BARS} has no reachable cadence pitch in its range"
        )
    return Grid(
        anchor=anchor,
        tonic_pc=tonic,
        mode=mode,
        tempo_bpm=piece.tempo_bpm,
        root=root,
        quality=quality,
        tones=tuple(tuple(sorted((pc - tonic) % 12 for pc in bar)) for bar in pcs),
        mask=mask,
    )


@contextmanager
def limited_threads(n: int = 4) -> Iterator[None]:
    """Torch runs on at most ``n`` threads inside the block (fewer if it had
    fewer); the count before is restored."""
    import torch

    before = torch.get_num_threads()
    torch.set_num_threads(min(before, n))
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _complete(row: npt.NDArray[np.int64]) -> bool:
    """At least MIN_NOTES onsets, one on the last bar's first slot and none after it."""
    onsets = row != NO
    return bool(onsets.sum() >= MIN_NOTES and onsets[LAST] and not onsets[LAST + 1 :].any())


class GridEngine(ABC):
    """An engine on the shared frame; a subclass supplies only ``_draw``."""

    name: ClassVar[str]

    def check(self, request: MelodyRequest) -> None:
        n = request.piece.n_bars
        if n != BARS:
            raise InvalidProgressionError(
                f"melody_engine {self.name!r} writes 8-bar pieces; this one has {n} bars"
            )

    def write(self, request: MelodyRequest, seeds: Sequence[int]) -> list[tuple[Note, ...]]:
        self.check(request)
        grid = make_grid(request, self.name)
        rngs = [np.random.default_rng(seed) for seed in seeds]
        rows: list[npt.NDArray[np.int64] | None] = [None] * len(seeds)
        for _ in range(MAX_DRAWS):
            missing = [i for i, row in enumerate(rows) if row is None]
            if not missing:
                break
            drawn = self._draw(grid, [rngs[i] for i in missing])
            for i, row in zip(missing, drawn, strict=True):
                if _complete(row):
                    self._check_reachable(grid, row)
                    rows[i] = row
        kept = [row for row in rows if row is not None]
        if len(kept) < len(rows):
            raise CompositionError(
                f"melody_engine {self.name!r}: no melody after {MAX_DRAWS} draws"
            )
        return [_notes(grid, row) for row in kept]

    def _check_reachable(self, grid: Grid, row: npt.NDArray[np.int64]) -> None:
        for slot in np.flatnonzero(row != NO):
            j = int(row[slot])
            if not (0 <= j < N_PITCH and grid.mask[slot, j]):
                raise CompositionError(
                    f"melody_engine {self.name!r} wrote an unreachable pitch "
                    f"in bar {slot // SLOTS_PER_BAR + 1}"
                )

    @abstractmethod
    def _draw(self, grid: Grid, rngs: Sequence[np.random.Generator]) -> npt.NDArray[np.int64]:
        """``[len(rngs), 64]`` rows, each cell a pitch index 0..31 or NO; row
        ``i`` draws only from ``rngs[i]``."""


def _notes(grid: Grid, row: npt.NDArray[np.int64]) -> tuple[Note, ...]:
    """The row as notes, bar by bar, by ``tune.py``'s rule."""
    eighth_s = 30 / grid.tempo_bpm
    out: list[Note] = []
    for b in range(BARS):
        cells = row[b * SLOTS_PER_BAR : (b + 1) * SLOTS_PER_BAR]
        slots = tuple(int(s) for s in np.flatnonzero(cells != NO))
        if slots:
            pitches = [grid.anchor + REL_LO + int(cells[s]) for s in slots]
            out.extend(bar_notes(b, slots, pitches, eighth_s))
    return tuple(out)
