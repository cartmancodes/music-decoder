"""The composer's shared types.

This module imports no other composer module, so ``api``, ``scoring``,
``ml.aesthetics`` and the evaluation can all use these types without
importing one another.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from music_decoder.types import ChordSymbol, Note, Scale, TabbedNote, VoicedChord

Style = Literal["strum", "arpeggio", "fingerstyle"]
Sound = Literal["soundfont", "plucked"]
# The fingerstyle melody generator: the v6 tune engine, v5's rules engine, or
# one of the experimental 8-bar engines (imitation, diffusion, rhythm-pitch).
MelodyEngine = Literal["tune", "rules", "imitation", "diffusion", "rhythm-pitch"]
MelodyPick = Literal["bands", "phrase"]


@dataclass(frozen=True)
class Arrangement:
    """Everything compose() writes, computed without touching the filesystem.

    ``accompaniment_tab``, ``identity_misses`` and ``final_fallback`` are
    filled only for fingerstyle, where melody and accompaniment are one tabbed
    guitar part (``accompaniment`` is then ``accompaniment_tab``'s notes).
    ``identity_misses`` lists the bars whose accompaniment alone lacks an
    essential tone (spec 5.4 counts them); ``final_fallback`` says the final
    chord could not be re-voiced under the final note (spec 5.3).
    ``bar_voicings`` holds the shape of each bar, fingerstyle only (v5 spec
    5.2); ``voicings`` is one per chord, its first bar's shape.
    ``candidates`` is how many fingerstyle candidates were arranged,
    ``chosen_candidate`` the index of the one kept and ``score`` its
    symbolic score (v5 spec 5.4); ``score`` is ``None`` for strum and
    arpeggio, which arrange a single candidate.
    """

    melody: tuple[Note, ...]
    voicings: tuple[VoicedChord, ...]
    accompaniment: tuple[Note, ...]
    melody_tab: tuple[TabbedNote, ...]
    accompaniment_tab: tuple[TabbedNote, ...] = ()
    identity_misses: tuple[int, ...] = ()
    final_fallback: bool = False
    bar_voicings: tuple[VoicedChord, ...] = ()
    candidates: int = 1
    chosen_candidate: int = 0
    score: float | None = None


@dataclass(frozen=True)
class Piece:
    """What a piece is written over: its scale, its chords, each held for
    ``bars_per_chord`` 4/4 bars, and its tempo."""

    scale: Scale
    progression: tuple[ChordSymbol, ...]
    bars_per_chord: int
    tempo_bpm: float

    @property
    def n_bars(self) -> int:
        return len(self.progression) * self.bars_per_chord

    @property
    def beat_s(self) -> float:
        return 60.0 / self.tempo_bpm

    @property
    def bar_s(self) -> float:
        return 4.0 * self.beat_s

    def chord_of_bar(self, bar: int) -> ChordSymbol:
        return self.progression[bar // self.bars_per_chord]
