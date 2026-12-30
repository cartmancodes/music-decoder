"""Requests and readings the melody-engine tests share.

The composer's own request for standard tuning, the bar a note sounds in, and
a request that lets every bar sound the research range.
"""

from __future__ import annotations

from music_decoder.compose import api
from music_decoder.compose.engines import MelodyRequest
from music_decoder.compose.harmony import tonic_pc
from music_decoder.compose.model import Piece
from music_decoder.tabs.tuning import STANDARD_EADGBE
from music_decoder.types import ChordSymbol, Scale

SEEDS = [1, 2, 3]


def request_for(scale: str, chords: str, *, bars_per_chord: int, tempo: float) -> MelodyRequest:
    """The composer's request for the piece, in standard tuning."""
    piece = Piece(
        scale=Scale.parse(scale),
        progression=tuple(ChordSymbol.parse(c) for c in chords.split()),
        bars_per_chord=bars_per_chord,
        tempo_bpm=tempo,
    )
    return api._melody_request(piece, STANDARD_EADGBE, None)[0]


REQ = request_for("G:major", "G Em C D", bars_per_chord=2, tempo=76)
REQ_MINOR = request_for("E:minor", "Em Am Em B", bars_per_chord=2, tempo=78)


def bar_of(request: MelodyRequest, start_s: float) -> int:
    """The bar a note starting at ``start_s`` sounds in (a start on a bar line is that bar)."""
    return int(start_s / request.piece.bar_s + 1e-9)


def wide(request: MelodyRequest) -> MelodyRequest:
    """``request``'s piece with the same 30 pitches in every bar, from a
    tonic at or below MIDI 67 (the research range)."""
    piece = request.piece
    tonic = tonic_pc(piece.scale)
    a = max(p for p in range(68) if p % 12 == tonic)
    bars = tuple(frozenset(range(a - 12, a + 18)) for _ in range(piece.n_bars))
    return MelodyRequest(piece=piece, allowed=bars, center=a + 2)
