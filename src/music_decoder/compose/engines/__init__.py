"""The melody engines: one interface, a registry of named engines.

Reading the registry (names and traits) imports no engine module; an engine's
module loads when ``engine(name)`` first creates it.
"""

from __future__ import annotations

from music_decoder.compose.engines.base import Engine, EngineTraits, MelodyRequest, ScoreTerms
from music_decoder.compose.engines.registry import engine, engine_names, names_with, quoted, traits

__all__ = [
    "Engine",
    "EngineTraits",
    "MelodyRequest",
    "ScoreTerms",
    "engine",
    "engine_names",
    "names_with",
    "quoted",
    "traits",
]
