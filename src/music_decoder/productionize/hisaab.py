"""The reference song the recipe was tuned on: "Hisaab", a boom-bap
instrumental in F# minor.

Its notes come from the final note file when one is given, else they are
rebuilt from the written description of that file. The grid, form, bass
roots and reference master stay in :mod:`music_decoder.productionize.config`
beside the defaults they were measured with; they are imported here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from music_decoder.productionize.config import (
    HISAAB_BAR_ROOTS,
    HISAAB_GRID,
    HISAAB_SECTIONS,
    HISAAB_V3_REFERENCE,
)
from music_decoder.productionize.song import NoteEvent, Song, _onset_order, read_note_file

# MIDI pitches: F#1=30, B1=35, C#2=37, F#2=42, B2=47, C#3=49, F#3=54, G#3=56,
# A3=57, B3=59, C#4=61, D4=62, F4=65, F#4=66, G#4=68, A4=69, B4=71, C#5=73,
# D5=74, F5=77, F#5=78.
_HIT_CHORD = (30, 42, 49, 57, 61, 66, 69, 73)  # the rolled F#m of bar 4 and the tail
_INTRO_LEFT = ((42, 49), (47, 54), (49, 56))
_INTRO_RIGHT = ((69, 73, 78), (71, 74, 78), (71, 73, 77))
_HOOK_LEFT = ((30, 42), (35, 47), (37, 49))
_HOOK_RIGHT = (
    (57, 61, 66, 69, 66, 61, 57),
    (59, 62, 66, 71, 66, 62, 59),
    (61, 65, 68, 73, 68, 65, 61),
)
_VERSE_CHORDS = ((30, 42, 57, 61, 66), (35, 47, 59, 62, 66), (37, 49, 59, 61, 65, 68))
_VERSE_MELODY = (73, 74, 77)
_STRING_CHORDS = ((42, 57, 61, 66), (47, 59, 62, 66), (49, 59, 65), (42, 57, 61, 66))


def _hisaab_notes() -> tuple[tuple[NoteEvent, ...], tuple[NoteEvent, ...]]:
    """The final piano (263 notes) and strings (34 notes) parts, rebuilt from
    the written description of the note file. Velocities are drawn from the
    documented ranges with a fixed seed; pitches and rhythm are as described.
    """
    g = HISAAB_GRID
    beat, step = g.beat_s, g.step_s
    rng = np.random.default_rng(1)
    piano: list[NoteEvent] = []
    strings: list[NoteEvent] = []

    def vel(low: int, high: int) -> int:
        return int(rng.integers(low, high + 1))

    def hit(section: int, low: int, high: int) -> None:
        start = g.time(section, 3)
        for k, pitch in enumerate(_HIT_CHORD):
            piano.append(
                NoteEvent(
                    start + step * k / len(_HIT_CHORD), start + 3.8 * beat, pitch, vel(low, high)
                )
            )

    def held_bars(section: int, low: int, high: int) -> None:
        for bar, chord in enumerate(_VERSE_CHORDS):
            start = g.time(section, bar)
            for k, pitch in enumerate(chord):
                piano.append(
                    NoteEvent(
                        start + step * k / len(chord), start + 3.9 * beat, pitch, vel(low, high)
                    )
                )
            melody_start = g.time(section, bar, 10)
            piano.append(
                NoteEvent(
                    melody_start, melody_start + 1.4 * beat, _VERSE_MELODY[bar], vel(low, high)
                )
            )

    def broken_bars(section: int, low: int, high: int) -> None:
        for bar in range(3):
            for beat_step in (0, 8):  # the octave on beat 1, again on beat 3
                start = g.time(section, bar, beat_step)
                for pitch in _HOOK_LEFT[bar]:
                    piano.append(NoteEvent(start, start + 1.9 * beat, pitch, vel(low, high)))
            for k, pitch in enumerate(_HOOK_RIGHT[bar]):
                start = g.time(section, bar, 2 * (k + 1))
                piano.append(NoteEvent(start, start + 2 * step, pitch, vel(low, high)))

    # Intro: arpeggio over a held left hand.
    for bar in range(3):
        start = g.time(0, bar)
        for pitch in _INTRO_LEFT[bar]:
            piano.append(NoteEvent(start, start + 3.8 * beat, pitch, vel(38, 54)))
        tones = _INTRO_RIGHT[bar]
        for k, index in enumerate((0, 1, 2, 1, 0, 1, 2, 1)):
            start = g.time(0, bar, 2 * k)
            piano.append(NoteEvent(start, start + 2 * step, tones[index], vel(38, 54)))
    hit(0, 76, 92)

    broken_bars(1, 58, 76)
    hit(1, 88, 105)
    for section in (2, 3, 4, 5):
        held_bars(section, 56, 67)
        hit(section, 95, 102)
    broken_bars(6, 62, 80)
    hit(6, 88, 105)
    held_bars(7, 44, 55)
    hit(7, 80, 94)

    tail = g.time(8)
    for k, pitch in enumerate(_HIT_CHORD):
        piano.append(
            NoteEvent(tail + 1.5 * step * k / len(_HIT_CHORD), tail + 8 * beat, pitch, vel(70, 84))
        )

    for section in (6, 7):
        for bar, chord in enumerate(_STRING_CHORDS):
            start = g.time(section, bar)
            strings.extend(NoteEvent(start, start + 4 * beat, p, vel(46, 66)) for p in chord)
    strings.extend(NoteEvent(tail, tail + 8 * beat, p, vel(46, 66)) for p in _STRING_CHORDS[0])

    return tuple(sorted(piano, key=_onset_order)), tuple(sorted(strings, key=_onset_order))


def hisaab_song(notes_midi: Path | None = None) -> Song:
    """ "Hisaab": 1:43 boom-bap instrumental in F# minor at 80.1 BPM.

    Pass the final note file (``hisaab_final_notes.mid``) to play it as is;
    without it the notes are the rebuild from its description.
    """
    if notes_midi is not None:
        piano, strings = read_note_file(notes_midi)
        source = f"note file {notes_midi.name}"
    else:
        piano, strings = _hisaab_notes()
        source = "notes rebuilt from the build spec"
    return Song(
        title="Hisaab (Instrumental)",
        key="F#m",
        grid=HISAAB_GRID,
        sections=HISAAB_SECTIONS,
        bar_roots=HISAAB_BAR_ROOTS,
        piano=piano,
        strings=strings,
        reference=HISAAB_V3_REFERENCE,
        source=source,
    )
