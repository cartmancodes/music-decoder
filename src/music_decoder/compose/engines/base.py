"""The melody engine interface: what an engine is asked and what it declares."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from music_decoder.compose.model import MelodyPick, Piece
from music_decoder.types import Note

# Which terms score an arrangement: the tune statistics' bands, or v5's rules.
ScoreTerms = Literal["bands", "rules"]


@dataclass(frozen=True)
class MelodyRequest:
    """What an engine writes a melody over: the piece, the MIDI pitches each
    bar's hand can reach (the last bar's are the final bar's), the tessitura
    centre and, optionally, a melody model's pitch prior."""

    piece: Piece
    allowed: tuple[frozenset[int], ...]
    center: int
    pitch_prior: tuple[Note, ...] | None = None


class Engine(Protocol):
    def check(self, request: MelodyRequest) -> None:
        """Raise if this engine cannot write ``request``."""
        ...

    def write(self, request: MelodyRequest, seeds: Sequence[int]) -> list[tuple[Note, ...]]:
        """One melody per seed, in order."""
        ...


@dataclass(frozen=True)
class EngineTraits:
    """What an engine declares about itself, readable without loading it."""

    score_terms: ScoreTerms
    phrase_pick: bool  # may be ranked by the phrase model
    default_pick: MelodyPick
    takes_prior: bool  # accepts a melody model's pitch prior
    experimental: bool
    summary: str  # the engine's clause in --melody-engine's help
