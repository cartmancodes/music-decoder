"""Phrase labels for songs that have no human labels, in the shape of POP909's.

POP909's ``human_label1`` marks melodic phrases with capitals and repeats a capital when the
phrase restates an earlier one; lower-case letters are phrases without melody. The composer
reads only that: capital phrases give the roles, the 8-bar windows and the phrase starts, and
a letter seen before marks a restatement. These labels are inferred the same way:

- The labelled bars run from the first bar a note sounds in to the last.
- A phrase starts at the first of them; at a bar whose line falls in a rest of at least
  4 sixteenths (the silence from the end of the notes before the bar line to the next onset,
  which may begin or end on either side of the line); and at a bar 4 bars after the last
  start. A run of bars where no note sounds stays one phrase, cut only by the 4-bar rule, so
  phrases are 1 to 4 bars long.
- A phrase in which no note starts gets ``x``. Any other phrase gets the letter of the first
  earlier melodic phrase whose figure is equal, else the next unused capital. The figure is
  ``phrase_tokens.figure_hashes`` over the phrase's first 6 notes, its intervals and onset
  gaps, so a transposed restatement keeps its letter. A phrase of fewer than 6 notes has no
  figure: it matches nothing and always gets a new capital.
- Capitals run A to Z, then AA, AB, ..., AZ, BA, ... (spreadsheet columns): every label is
  upper case, so ``str.isupper`` marks it melodic, and ``encode_song`` only compares letters
  for equality.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from itertools import count, product
from string import ascii_uppercase

from music_decoder.compose.phrase_tokens import figure_hashes
from music_decoder.compose.tune_corpus import SIXTEENTHS_PER_BAR, Song, SongNote

FIGURE_NOTES = 6
MIN_REST = 4  # sixteenths
MAX_PHRASE_BARS = 4
EMPTY = "x"


def capital_letters() -> Iterator[str]:
    """A, B, ..., Z, AA, AB, ..., AZ, BA, ..., ZZ, AAA, ..."""
    for size in count(1):
        for letters in product(ascii_uppercase, repeat=size):
            yield "".join(letters)


def sounding_bars(notes: tuple[SongNote, ...]) -> set[int]:
    """Bars in which some note sounds."""
    bars: set[int] = set()
    for n in notes:
        last = (n.onset + max(n.duration, 1) - 1) // SIXTEENTHS_PER_BAR
        bars.update(range(n.onset // SIXTEENTHS_PER_BAR, last + 1))
    return bars


def _rest_at(notes: tuple[SongNote, ...], t: int) -> int:
    """Length of the rest the time ``t`` falls in (at its start counts); 0 when a note sounds."""
    before = [n.onset + n.duration for n in notes if n.onset < t]
    end = max(before, default=t)
    if end > t:
        return 0
    after = [n.onset for n in notes if n.onset >= t]
    if not after:
        return 0
    return min(after) - end


def _starts(notes: tuple[SongNote, ...], first: int, last: int, sounding: set[int]) -> list[int]:
    starts = [first]
    for bar in range(first + 1, last + 1):
        empty_run = bar not in sounding and bar - 1 not in sounding
        after_rest = not empty_run and _rest_at(notes, bar * SIXTEENTHS_PER_BAR) >= MIN_REST
        if after_rest or bar - starts[-1] >= MAX_PHRASE_BARS:
            starts.append(bar)
    return starts


def label_phrases(song: Song) -> Song:
    """The song with ``phrases`` filled by the rules in the module docstring."""
    notes = tuple(sorted(song.notes, key=lambda n: n.onset))
    sounding = sounding_bars(notes)
    if not sounding:
        return dataclasses.replace(song, phrases=())
    first, last = min(sounding), max(sounding)
    starts = _starts(notes, first, last, sounding)
    capitals = capital_letters()
    letter_of: dict[int, str] = {}
    phrases: list[tuple[str, int, int]] = []
    for lo, hi in zip(starts, [*starts[1:], last + 1], strict=True):
        inside = [n for n in notes if lo * SIXTEENTHS_PER_BAR <= n.onset < hi * SIXTEENTHS_PER_BAR]
        if not inside:
            phrases.append((EMPTY, lo, hi - lo))
            continue
        head = inside[:FIGURE_NOTES]
        hashes = figure_hashes([n.onset for n in head], [n.pitch for n in head], FIGURE_NOTES)
        if len(hashes) == 0:
            letter = next(capitals)
        else:
            figure = int(hashes[0])
            if figure not in letter_of:
                letter_of[figure] = next(capitals)
            letter = letter_of[figure]
        phrases.append((letter, lo, hi - lo))
    return dataclasses.replace(song, phrases=tuple(phrases))
