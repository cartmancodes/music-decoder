"""The two classic engines behind the interface: ``tune`` (v6) and ``rules`` (v5).

Each calls its generator once per seed with the arguments the composer has
always passed, so a seed writes the same melody as before.
"""

from __future__ import annotations

from collections.abc import Sequence

from music_decoder.compose.engines.base import MelodyRequest
from music_decoder.compose.melody import generate_melody
from music_decoder.compose.tune import generate_tune
from music_decoder.types import Note


class TuneEngine:
    """The tune engine: the statistics of real tunes (v6)."""

    def check(self, request: MelodyRequest) -> None:
        return None

    def write(self, request: MelodyRequest, seeds: Sequence[int]) -> list[tuple[Note, ...]]:
        piece = request.piece
        return [
            tuple(
                generate_tune(
                    scale=piece.scale,
                    progression=piece.progression,
                    bars_per_chord=piece.bars_per_chord,
                    tempo_bpm=piece.tempo_bpm,
                    seed=seed,
                    tessitura_center=request.center,
                    allowed_pitches=request.allowed,
                    final_whole_note=True,
                    pitch_prior=request.pitch_prior,
                )
            )
            for seed in seeds
        ]


class RulesEngine:
    """The rules engine: v5's hooked, arched phrases."""

    def check(self, request: MelodyRequest) -> None:
        return None

    def write(self, request: MelodyRequest, seeds: Sequence[int]) -> list[tuple[Note, ...]]:
        piece = request.piece
        return [
            tuple(
                generate_melody(
                    scale=piece.scale,
                    progression=piece.progression,
                    bars_per_chord=piece.bars_per_chord,
                    tempo_bpm=piece.tempo_bpm,
                    seed=seed,
                    tessitura_center=request.center,
                    allowed_pitches=request.allowed,
                    final_whole_note=True,
                    phrase_shaping=True,
                    pitch_prior=request.pitch_prior,
                )
            )
            for seed in seeds
        ]
