"""Listening checks of corpus records: a passage of a song's melody rendered as solo piano.

Both corpus scripts' ``listen`` commands render through here, so a record sounds the same
whichever corpus it comes from.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from music_decoder.compose.tune_corpus import SIXTEENTHS_PER_BAR, Song

LISTEN_BARS = 16
_VELOCITY = 90


def first_phrase_bar(song: Song) -> int:
    """The first bar of the song's first melodic (capital-letter) phrase; with none, the bar
    of its earliest note; with no notes, 0."""
    for letter, first, _ in song.phrases:
        if letter.isupper():
            return first
    return min((n.onset // SIXTEENTHS_PER_BAR for n in song.notes), default=0)


def render_passage(song: Song, wav: Path, *, bars: int = LISTEN_BARS) -> int:
    """Render ``bars`` bars of the melody from :func:`first_phrase_bar` as solo piano to
    ``wav``, the passage starting at time 0; returns the passage's first sixteenth."""
    import pretty_midi

    from music_decoder import synth

    bar = first_phrase_bar(song)
    lo, hi = bar * SIXTEENTHS_PER_BAR, (bar + bars) * SIXTEENTHS_PER_BAR
    sixteenth_s = 60.0 / song.tempo / 4
    piano = pretty_midi.Instrument(program=0, name="Acoustic Grand Piano")
    for note in song.notes:
        if lo <= note.onset < hi:
            start = (note.onset - lo) * sixteenth_s
            end = start + max(note.duration, 1) * sixteenth_s
            piano.notes.append(pretty_midi.Note(_VELOCITY, note.pitch, start, end))
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(song.tempo))
    pm.instruments.append(piano)
    with tempfile.TemporaryDirectory() as tmp:
        midi = Path(tmp) / "melody.mid"
        pm.write(str(midi))
        synth.render_wav(midi, wav)
    return lo
