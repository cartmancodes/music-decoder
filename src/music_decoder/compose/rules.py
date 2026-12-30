"""The melody rules the rules and tune engines share.

The rules engine (:mod:`music_decoder.compose.melody`) and the tune engine
(:mod:`music_decoder.compose.tune`) forbid the same intervals, end on the same
cadence pitch, reach it by the same smooth moves, draw a bar's pitches from
the same candidates and read a pitch prior the same way. The experimental
engines' shared grid (:mod:`music_decoder.compose.engines.grid`) ends on the
same cadence pitch, and the musicality metrics measure against the same
interval limits and arch.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence

from music_decoder.compose.harmony import chord_pcs, chord_scale_pcs, tonic_pc
from music_decoder.types import ChordSymbol, Note, Scale

FIFTH = 7  # semitones in a perfect fifth: the largest move a melody makes unjustified
FORBIDDEN_INTERVALS = frozenset({6, 10, 11})  # tritone, minor and major seventh
ARCH_PEAK = 0.65  # the arch target rises to its apex here, then falls

# The soft pitch prior (v5 spec 5.5), only with a ``pitch_prior``:
# PRIOR_WEIGHT * exp(-d / PRIOR_WIDTH), d the semitones to the nearest octave
# of the proposed pitch. Small enough that the hard rules, the reach sets and
# the cadence still decide.
PRIOR_WEIGHT = 2.0
PRIOR_WIDTH = 2.0  # semitones
_PRIOR_EPS_S = 1e-6  # onsets this close count as equal


def cadence_pc(scale: Scale, chord: ChordSymbol) -> int:
    """Pitch class of the final note: the tonic if ``chord`` contains it, else its root."""
    return tonic_pc(scale) if tonic_pc(scale) in chord_pcs(chord) else chord.root_pc


def final_target(
    scale: Scale, chord: ChordSymbol, candidates: Sequence[int], reference: int
) -> int:
    """Final pitch: the candidate of :func:`cadence_pc` nearest ``reference``
    (ties -> lower)."""
    target_pc = cadence_pc(scale, chord)
    matches = [p for p in candidates if p % 12 == target_pc]
    if not matches:
        raise ValueError("No cadence target pitch in the requested range.")
    return min(matches, key=lambda p: (abs(p - reference), p))


def smooth(a: int, b: int) -> bool:
    """A move of at most a fifth that is not a tritone."""
    return abs(b - a) <= FIFTH and abs(b - a) != 6


def feasible_sets(
    candidates: Sequence[int], n_free: int, goal: Collection[int]
) -> list[frozenset[int]]:
    """Per free slot, the candidates from which ``goal`` stays reachable by smooth moves.

    Built backward: the last free slot must move smoothly into ``goal``, each
    earlier slot smoothly into the next slot's set.
    """
    sets: list[frozenset[int]] = []
    nxt: Collection[int] = goal
    for _ in range(n_free):
        here = frozenset(c for c in candidates if any(smooth(c, x) for x in nxt))
        sets.append(here)
        nxt = here
    return sets[::-1]


def prior_target(prior: Sequence[Note], onset_s: float, eighth_s: float) -> int | None:
    """The prior's pitch at ``onset_s``: the highest note sounding then, else
    the highest at the nearest onset at most ``eighth_s`` later, else None."""
    sounding = [
        n.pitch
        for n in prior
        if n.start_s <= onset_s + _PRIOR_EPS_S and onset_s < n.end_s - _PRIOR_EPS_S
    ]
    if sounding:
        return max(sounding)
    ahead = [n for n in prior if onset_s < n.start_s <= onset_s + eighth_s + _PRIOR_EPS_S]
    if not ahead:
        return None
    first = min(n.start_s for n in ahead)
    return max(n.pitch for n in ahead if n.start_s <= first + _PRIOR_EPS_S)


def prior_bonus(candidate: int, target: int) -> float:
    """The prior's pull on ``candidate`` toward ``target``, any octave of it. The
    rules engine adds it to a log-weight; the tune engine multiplies by its
    exponential."""
    r = (candidate - target) % 12
    return PRIOR_WEIGHT * math.exp(-min(r, 12 - r) / PRIOR_WIDTH)


def check_allowed(allowed_pitches: Sequence[frozenset[int]], n_bars: int) -> None:
    """``allowed_pitches`` must hold one non-empty set per bar."""
    if len(allowed_pitches) != n_bars:
        raise ValueError("allowed_pitches needs one set per bar.")
    if any(not pitches for pitches in allowed_pitches):
        raise ValueError("allowed_pitches has an empty set.")


def bar_candidates(scale: Scale, chord: ChordSymbol, allowed: Collection[int]) -> list[int]:
    """The ``allowed`` pitches on ``chord``'s scale (:func:`chord_scale_pcs`),
    sorted; all of them when none is."""
    ladder = chord_scale_pcs(scale, chord)
    return sorted(p for p in allowed if p % 12 in ladder) or sorted(allowed)


def arch(x: float) -> float:
    """The arch's height (0 to 1) at ``x``, a fraction of the phrase: a straight
    rise to ``ARCH_PEAK`` and a straight fall to the phrase's end."""
    return x / ARCH_PEAK if x <= ARCH_PEAK else (1.0 - x) / (1.0 - ARCH_PEAK)


def sign(x: int) -> int:
    return (x > 0) - (x < 0)
