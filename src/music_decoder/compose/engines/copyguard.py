"""The copy table and the copy guard (spec 6.5).

A melody copies a training song when some run of :data:`RUN` notes has the
intervals and onset gaps (in sixteenths) of a run of that song. The table
holds a 32-bit key of every such run of the training songs; the guard wraps an
engine and draws a copying melody again with a seed derived from its own.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

from music_decoder.compose.engines.base import Engine, MelodyRequest
from music_decoder.errors import CompositionError
from music_decoder.types import Note

RUN = 11  # notes in a run
COPY_PATH = Path(__file__).resolve().parent.parent / "data" / "engines" / "copy_runs.npz"


def run_keys(
    onsets16: Sequence[int], pitches: Sequence[int], mult: npt.NDArray[np.uint64]
) -> npt.NDArray[np.uint32]:
    """One key per run of RUN notes: its intervals then its onset gaps, as
    int64 cast to uint64, times ``mult``, summed with wrap-around, top 32 bits."""
    o, p = np.asarray(onsets16, dtype=np.int64), np.asarray(pitches, dtype=np.int64)
    if len(p) < RUN:
        return np.zeros(0, dtype=np.uint32)
    rows = np.concatenate(
        [sliding_window_view(np.diff(p), RUN - 1), sliding_window_view(np.diff(o), RUN - 1)],
        axis=1,
    )
    total: npt.NDArray[np.uint64] = (rows.astype(np.uint64) * mult).sum(axis=1, dtype=np.uint64)
    return (total >> np.uint64(32)).astype(np.uint32)


@dataclass(frozen=True, eq=False)
class CopyTable:
    """The keys of the training songs' runs: ``mult`` uint64 [20], ``keys``
    sorted distinct uint32."""

    mult: npt.NDArray[np.uint64]
    keys: npt.NDArray[np.uint32]

    def has_run(self, onsets16: Sequence[int], pitches: Sequence[int]) -> bool:
        """True when some RUN-note run is a training run."""
        mine = run_keys(onsets16, pitches, self.mult)
        if not len(mine) or not len(self.keys):
            return False
        at = np.searchsorted(self.keys, mine).clip(max=len(self.keys) - 1)
        return bool((self.keys[at] == mine).any())

    def copies(self, melody: Sequence[Note], tempo_bpm: float) -> bool:
        """True when ``melody`` (at ``tempo_bpm``) holds a training run."""
        onsets16 = [round(n.start_s * tempo_bpm / 15) for n in melody]
        return self.has_run(onsets16, [n.pitch for n in melody])


@cache
def _copy_table(path: Path) -> CopyTable:
    if not path.is_file():
        raise CompositionError(f"melody engine data not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as z:
            mult = np.asarray(z["mult"], dtype=np.uint64)
            keys = np.asarray(z["keys"], dtype=np.uint32)
    except Exception as exc:
        raise CompositionError(f"melody engine data not readable: {path} ({exc})") from exc
    if mult.shape != (2 * (RUN - 1),):
        raise CompositionError(f"melody engine data not readable: {path} (mult {mult.shape})")
    return CopyTable(mult=mult, keys=keys)


def load_copy_table() -> CopyTable:
    """The shipped table, read once per process."""
    return _copy_table(COPY_PATH)


def _redraw_seed(seed: int, attempt: int) -> int:
    """The seed of ``seed``'s ``attempt``-th redraw (RUN keeps it apart from candidate seeds)."""
    return int(np.random.SeedSequence([seed, attempt, RUN]).generate_state(1)[0])


class CopyGuard:
    """An engine around ``inner`` that draws a melody copying a training song
    again, up to ``max_redraws`` rounds; the table is read on the first write."""

    def __init__(
        self,
        inner: Engine,
        name: str,
        table: Callable[[], CopyTable] = load_copy_table,
        max_redraws: int = 16,
    ) -> None:
        self._inner = inner
        self._name = name
        self._table = table
        self._max_redraws = max_redraws
        self.redraws = 0  # melodies drawn again so far

    def check(self, request: MelodyRequest) -> None:
        self._inner.check(request)

    def write(self, request: MelodyRequest, seeds: Sequence[int]) -> list[tuple[Note, ...]]:
        melodies = list(self._inner.write(request, seeds))
        table = self._table()
        tempo = request.piece.tempo_bpm
        again = [i for i, melody in enumerate(melodies) if table.copies(melody, tempo)]
        for attempt in range(1, self._max_redraws + 1):
            if not again:
                break
            redrawn = self._inner.write(request, [_redraw_seed(seeds[i], attempt) for i in again])
            for i, melody in zip(again, redrawn, strict=True):
                melodies[i] = melody
            self.redraws += len(again)
            again = [i for i in again if table.copies(melodies[i], tempo)]
        if again:
            raise CompositionError(
                f"melody_engine {self._name!r}: a candidate still copied a training tune "
                f"after {self._max_redraws} redraws"
            )
        return melodies
