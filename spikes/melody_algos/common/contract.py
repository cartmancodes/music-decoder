"""The contract every melody-algorithm spike meets: the test pieces, the tune format, checks.

A tune is a list of ``[slot, pitch]`` pairs: ``slot`` an eighth-note slot counted from the
start of the piece (bar ``b`` holds slots ``8*b .. 8*b+7``), ``pitch`` a MIDI number. Slots
rise strictly (one voice, no chords). The last bar holds exactly one note, on its first slot:
the held cadence note, as the shipped composer writes it. A note sounds until the next onset.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from music_decoder.compose.harmony import chord_pcs, tonic_pc
from music_decoder.compose.model import Piece
from music_decoder.compose.phrase_tokens import QUALITIES, anchor_pitch, chord_code
from music_decoder.compose.rules import cadence_pc
from music_decoder.types import ChordSymbol, Note, Scale

ROOT = Path.home() / ".music-decoder/research/melody-algos"  # data, models, outputs (not in git)
REPO = Path(__file__).resolve().parents[3]
PIECES_FILE = REPO / "scripts/data/blind_round_pieces.json"
SLOTS_PER_BAR = 8  # eighths
MIDDLE = 67  # the pitch the piece's anchor sits at or below
REL_LO, REL_HI = -12, 19  # pitches relative to the anchor that the training data holds
READ_LO, READ_HI = (
    -12,
    17,
)  # what both judges can read, from the tonic at or below the tune's median
MIN_NOTES = 8
TUNES_PER_PIECE = 50


@dataclass(frozen=True)
class Spec:
    """One test piece: a key, a chord progression, a tempo."""

    index: int
    scale: str
    progression: str
    tempo: int
    bars_per_chord: int
    seed: int

    @cached_property
    def piece(self) -> Piece:
        chords = tuple(ChordSymbol.parse(c) for c in self.progression.split())
        return Piece(Scale.parse(self.scale), chords, self.bars_per_chord, float(self.tempo))

    @property
    def n_bars(self) -> int:
        return self.piece.n_bars

    @property
    def n_slots(self) -> int:
        return self.n_bars * SLOTS_PER_BAR

    @property
    def mode(self) -> str:
        return self.piece.scale.mode

    @property
    def tonic_pc(self) -> int:
        return tonic_pc(self.piece.scale)

    @property
    def anchor(self) -> int:
        """MIDI pitch of the tonic at or below ``MIDDLE``: relative pitch 0."""
        return anchor_pitch(self.tonic_pc, MIDDLE)

    def chord_of_bar(self, bar: int) -> ChordSymbol:
        return self.piece.progression[bar // self.bars_per_chord]

    def bar_chord_pcs(self) -> list[frozenset[int]]:
        """Each bar's chord as absolute pitch classes."""
        return [frozenset(chord_pcs(self.chord_of_bar(b))) for b in range(self.n_bars)]

    def bar_chord_codes(self) -> list[tuple[int, int]]:
        """Each bar's chord as (root relative to the tonic 0..11, index into QUALITIES):
        the coding of the training data's ``root`` and ``quality`` streams."""
        return [chord_code(pcs, self.tonic_pc) for pcs in self.bar_chord_pcs()]

    def cadence_pitch(self, reference: int) -> int:
        """The shipped composer's final note: the tonic if the last chord holds it, else the
        chord's root, in the octave nearest ``reference`` (ties to the lower)."""
        pc = cadence_pc(self.piece.scale, self.piece.progression[-1])
        pool = [p for p in range(self.anchor + REL_LO, self.anchor + REL_HI + 1) if p % 12 == pc]
        return min(pool, key=lambda p: (abs(p - reference), p))


def pieces() -> list[Spec]:
    return [Spec(i, **raw) for i, raw in enumerate(json.loads(PIECES_FILE.read_text()))]


def problems(spec: Spec, tune: Sequence[Sequence[int]]) -> list[str]:
    """Why ``tune`` breaks the contract; empty when it is fine."""
    out = []
    if len(tune) < MIN_NOTES:
        out.append(f"fewer than {MIN_NOTES} notes")
    slots = [int(s) for s, _ in tune]
    pitches = [int(p) for _, p in tune]
    if any(b <= a for a, b in zip(slots, slots[1:])):
        out.append("slots do not rise strictly")
    if slots and not (0 <= slots[0] and slots[-1] < spec.n_slots):
        out.append("a slot is outside the piece")
    last = (spec.n_bars - 1) * SLOTS_PER_BAR
    if [s for s in slots if s >= last] != [last]:
        out.append("the last bar must hold one note on its first slot")
    if pitches and not (36 <= min(pitches) and max(pitches) <= 96):
        out.append("a pitch is outside MIDI 36..96")
    if pitches and not readable(spec, pitches):
        out.append(
            "a pitch is outside what the judges read (-12..+17 from the tonic at or below the median)"
        )
    return out


def reading_anchor(spec: Spec, pitches: Sequence[int]) -> int:
    """The pitch the judges measure a tune from: the tonic at or below the tune's median pitch."""
    return anchor_pitch(spec.tonic_pc, int(np.median([int(p) for p in pitches])))


def readable(spec: Spec, pitches: Sequence[int]) -> bool:
    """Whether both judges can read these pitches (they place every tune by its own median)."""
    anchor = reading_anchor(spec, pitches)
    return READ_LO <= min(pitches) - anchor and max(pitches) - anchor <= READ_HI


def to_notes(spec: Spec, tune: Sequence[Sequence[int]]) -> list[Note]:
    """The tune as composer notes: each sounds 95% of the time to the next onset."""
    eighth = 30.0 / spec.tempo
    ends = [s for s, _ in tune[1:]] + [spec.n_slots]
    return [
        Note(s * eighth, (s + 0.95 * (e - s)) * eighth, int(p), 80, 1.0)
        for (s, p), e in zip(tune, ends)
    ]


def from_notes(spec: Spec, notes: Iterable[Note]) -> list[list[int]]:
    eighth = 30.0 / spec.tempo
    return [[round(n.start_s / eighth), int(n.pitch)] for n in notes]


def write_tunes(path: Path, rows: Iterable[dict]) -> None:
    """Rows are ``{"piece": index, "k": candidate number, "tune": [[slot, pitch], ...]}``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def read_tunes(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


__all__ = [
    "MIDDLE", "MIN_NOTES", "QUALITIES", "READ_HI", "READ_LO", "REL_HI", "REL_LO", "ROOT", "SLOTS_PER_BAR",
    "TUNES_PER_PIECE", "Spec", "from_notes", "pieces", "problems", "read_tunes", "readable",
    "reading_anchor", "to_notes",
    "write_tunes",
]  # fmt: skip
