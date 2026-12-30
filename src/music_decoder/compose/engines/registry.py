"""The named melody engines, their traits and their lazy creation.

Each engine's module is imported by its factory when ``engine(name)`` first
creates it, so reading names and traits loads nothing. The experimental
engines come wrapped in the copy guard.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import get_args

from music_decoder.compose.engines.base import Engine, EngineTraits
from music_decoder.compose.model import MelodyEngine


def _tune() -> Engine:
    from music_decoder.compose.engines.classic import TuneEngine

    return TuneEngine()


def _rules() -> Engine:
    from music_decoder.compose.engines.classic import RulesEngine

    return RulesEngine()


def _imitation() -> Engine:
    from music_decoder.compose.engines.copyguard import CopyGuard
    from music_decoder.compose.engines.imitation import ImitationEngine

    return CopyGuard(ImitationEngine(), "imitation")


def _diffusion() -> Engine:
    from music_decoder.compose.engines.copyguard import CopyGuard
    from music_decoder.compose.engines.diffusion import DiffusionEngine

    return CopyGuard(DiffusionEngine(), "diffusion")


def _rhythm_pitch() -> Engine:
    from music_decoder.compose.engines.copyguard import CopyGuard
    from music_decoder.compose.engines.rhythm_pitch import RhythmPitchEngine

    return CopyGuard(RhythmPitchEngine(), "rhythm-pitch")


def _experimental(summary: str) -> EngineTraits:
    """The traits the experimental 8-bar engines share."""
    return EngineTraits(
        score_terms="bands",
        phrase_pick=True,
        default_pick="phrase",
        takes_prior=False,
        experimental=True,
        summary=summary,
    )


_TABLE: dict[str, tuple[EngineTraits, Callable[[], Engine]]] = {
    "tune": (
        EngineTraits(
            score_terms="bands",
            phrase_pick=True,
            default_pick="phrase",
            takes_prior=True,
            experimental=False,
            summary="tune builds it from the statistics of real tunes",
        ),
        _tune,
    ),
    "rules": (
        EngineTraits(
            score_terms="rules",
            phrase_pick=False,
            default_pick="bands",
            takes_prior=True,
            experimental=False,
            summary="rules is composer v5's",
        ),
        _rules,
    ),
    "imitation": (
        _experimental("imitation keeps a real passage's rhythm and writes new pitches"),
        _imitation,
    ),
    "diffusion": (
        _experimental("diffusion fills the eight bars with a small network"),
        _diffusion,
    ),
    "rhythm-pitch": (
        _experimental("rhythm-pitch writes the rhythm, then the pitches, with two networks"),
        _rhythm_pitch,
    ),
}

if tuple(_TABLE) != get_args(MelodyEngine):
    raise RuntimeError(
        f"engine table {tuple(_TABLE)} differs from MelodyEngine {get_args(MelodyEngine)}"
    )

_CREATED: dict[str, Engine] = {}


def engine_names() -> tuple[str, ...]:
    """The engine names, in registry order."""
    return tuple(_TABLE)


def traits(name: str) -> EngineTraits:
    """The traits of engine ``name``; ``ValueError`` for an unknown name."""
    if name not in _TABLE:
        raise ValueError(f"melody_engine must be {quoted(engine_names())}, got {name!r}")
    return _TABLE[name][0]


def engine(name: str) -> Engine:
    """Engine ``name``, created on first use, then the same object."""
    if name not in _CREATED:
        traits(name)
        _CREATED[name] = _TABLE[name][1]()
    return _CREATED[name]


def names_with(predicate: Callable[[EngineTraits], bool]) -> tuple[str, ...]:
    """The names whose traits satisfy ``predicate``, in registry order."""
    return tuple(name for name, (t, _) in _TABLE.items() if predicate(t))


def quoted(names: Sequence[str], quote: str = "'") -> str:
    """``'a'``, ``'a' or 'b'``, ``'a', 'b' or 'c'``."""
    items = [f"{quote}{n}{quote}" for n in names]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " or " + items[-1]
