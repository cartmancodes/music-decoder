"""Same tune: whether a melody is one already kept, in another key, sequencing or arrangement.

A melody's figures are its runs of ``FIGURE_LENGTH`` consecutive notes, each reduced to its
pitch intervals and onset gaps in sixteenths, so they hold in any key and at any position. A
song is the same tune as the kept song that owns the most of its figures when that count is at
least ``MIN_SHARE`` of the smaller of the two figure sets.
"""

from __future__ import annotations

from collections import Counter

from music_decoder.compose.phrase_tokens import figure_hashes
from music_decoder.compose.tune_corpus import Song

FIGURE_LENGTH = 7
MIN_SHARE = 0.5


def figures(song: Song) -> frozenset[int]:
    """The hashes of the song's runs of ``FIGURE_LENGTH`` notes; empty under that many notes."""
    onsets = [n.onset for n in song.notes]
    pitches = [n.pitch for n in song.notes]
    return frozenset(figure_hashes(onsets, pitches, FIGURE_LENGTH).tolist())


class TuneIndex:
    """The figures of the kept songs, each owned by the first kept song that held it."""

    def __init__(self) -> None:
        self._owner: dict[int, str] = {}
        self._size: dict[str, int] = {}

    def match(self, song: Song) -> str | None:
        """Name of the kept song this one is the same tune as, else None."""
        own = figures(song)
        counts = Counter(self._owner[f] for f in own if f in self._owner)
        if not counts:
            return None
        name, count = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return name if count >= MIN_SHARE * min(len(own), self._size[name]) else None

    def add(self, name: str, song: Song) -> None:
        """Record a kept song; a figure already owned keeps its first owner."""
        own = figures(song)
        self._size[name] = len(own)
        for f in own:
            self._owner.setdefault(f, name)
