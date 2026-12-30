"""Combine melody + chord voicings into a 2-track PrettyMIDI file.

Accompaniment patterns sit on a straight 4/4 grid and are melody-aware: at
each attack, voicing pitches that would reach within a minor third of the
melody are dropped so the tune stays on top, except that the bass is always
kept and a chord's defining tones (third, seventh, altered fifth, fourth)
are never lost unless the melody itself is sounding them. The last bar is
always a single strummed chord ringing to the end.

This module generates the strum and arpeggio patterns only. The fingerstyle
part is arranged together with its melody by :mod:`music_decoder.compose.fingerstyle`
(through ``api.arrange``); :func:`build_midi` writes it when given as
``accompaniment``.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Literal

import pretty_midi

from music_decoder.compose.harmony import essential_pcs
from music_decoder.compose.model import Style as Style
from music_decoder.compose.voicings import voiced_pitches
from music_decoder.tabs.tuning import STANDARD_EADGBE
from music_decoder.types import Note, Tuning, VoicedChord

GUITAR_PROGRAM = 25  # Steel Acoustic Guitar

THIN_MARGIN_SEMITONES = 3  # accompaniment stays at least a minor third under the melody
STRUM_STAGGER_S = 0.008  # per string, low -> high on a down stroke
FINAL_STAGGER_S = 0.010  # <= 50 ms across six strings
# (eighth-note slot, direction): the "D . D U . U D U" pop strum
STRUM_STROKES: tuple[tuple[int, Literal["down", "up"]], ...] = (
    (0, "down"),
    (2, "down"),
    (3, "up"),
    (5, "up"),
    (6, "down"),
    (7, "up"),
)
UP_STROKE_STRINGS = 3
FINGERSTYLE_NEEDS_ARRANGE = (
    "fingerstyle accompaniment is built with its melody by compose.fingerstyle; use arrange()"
)


def _thin_below(
    pitches: Sequence[int],
    essential: Collection[int],
    melody: Sequence[Note],
    t0: float,
    t1: float,
) -> list[int]:
    """The (sorted) ``pitches`` to play in [t0, t1).

    Register: pitches within a minor third of the lowest melody note sounding
    anywhere in the window are dropped, but the lowest pitch is always kept.
    Identity: each ``essential`` pitch class is then put back at its lowest
    voicing pitch unless a kept pitch has it or the melody note sounding at
    the end of the window does. Only the note that lasts to the end counts as
    supplying it: the accompaniment rings through the window, so a passing
    melody note earlier in it must not stand in for the chord's third or
    seventh under the held note that follows (for the final stroke, the
    cadence note).
    """
    overlapping = [n for n in melody if n.start_s < t1 and n.end_s > t0]
    if not overlapping:
        return list(pitches)
    ceiling = min(n.pitch for n in overlapping) - THIN_MARGIN_SEMITONES
    kept = [p for p in pitches if p <= ceiling] or list(pitches[:1])
    last = max(overlapping, key=lambda n: (n.start_s, n.pitch))
    heard = {p % 12 for p in kept} | {last.pitch % 12}
    for pc in sorted(essential):
        if pc not in heard:
            same = [p for p in pitches if p % 12 == pc]
            if same:
                kept.append(min(same))
                heard.add(pc)
    return sorted(kept)


def _stroke(
    pitches: Sequence[int], start: float, end: float, velocity: int, stagger_s: float
) -> list[pretty_midi.Note]:
    return [
        pretty_midi.Note(velocity=velocity, pitch=int(p), start=start + k * stagger_s, end=end)
        for k, p in enumerate(pitches)
    ]


def _arpeggio_bar(
    pitches: list[int], essential: Collection[int], melody: Sequence[Note], t: float, eighth: float
) -> list[pretty_midi.Note]:
    """Bass on the downbeat, then seven eighths cycling up and down the treble."""
    treble = pitches[1:]
    cycle = treble + treble[-2:0:-1] if len(treble) > 1 else treble
    sequence = [pitches[0]] + [cycle[i % len(cycle)] for i in range(7)] if cycle else pitches[:1]
    out: list[pretty_midi.Note] = []
    for k, p in enumerate(sequence):
        start = t + k * eighth
        if k > 0 and p not in _thin_below(pitches, essential, melody, start, start + eighth):
            continue
        out.append(
            pretty_midi.Note(
                velocity=70 if k == 0 else 62,
                pitch=int(p),
                start=start,
                end=start + 0.95 * eighth,
            )
        )
    return out


def _strum_bar(
    pitches: list[int], essential: Collection[int], melody: Sequence[Note], t: float, eighth: float
) -> list[pretty_midi.Note]:
    """Down strokes play the whole (thinned) voicing; up strokes the top strings."""
    out: list[pretty_midi.Note] = []
    for i, (slot, direction) in enumerate(STRUM_STROKES):
        start = t + slot * eighth
        next_slot = STRUM_STROKES[i + 1][0] if i + 1 < len(STRUM_STROKES) else 8
        end = t + next_slot * eighth
        chord = _thin_below(pitches, essential, melody, start, end)
        if direction == "up":
            out.extend(_stroke(chord[-UP_STROKE_STRINGS:][::-1], start, end, 60, STRUM_STAGGER_S))
        else:
            out.extend(_stroke(chord, start, end, 80 if slot == 0 else 72, STRUM_STAGGER_S))
    return out


def _accompaniment_notes(
    voicings: Sequence[VoicedChord],
    bars_per_chord: int,
    tempo_bpm: float,
    style: Style,
    tuning: Tuning,
    melody: Sequence[Note] = (),
) -> list[pretty_midi.Note]:
    if style == "fingerstyle":
        raise ValueError(FINGERSTYLE_NEEDS_ARRANGE)
    seconds_per_beat = 60.0 / tempo_bpm
    seconds_per_bar = seconds_per_beat * 4.0
    eighth = seconds_per_beat / 2.0
    n_bars = len(voicings) * bars_per_chord
    out: list[pretty_midi.Note] = []
    for bar in range(n_bars):
        voicing = voicings[bar // bars_per_chord]
        pitches = voiced_pitches(voicing, tuning)
        essential = essential_pcs(voicing.chord)
        t = bar * seconds_per_bar
        if not pitches:
            continue
        if bar == n_bars - 1:
            chord = _thin_below(pitches, essential, melody, t, t + seconds_per_bar)
            out.extend(_stroke(chord, t, t + seconds_per_bar, 80, FINAL_STAGGER_S))
        elif style == "arpeggio":
            out.extend(_arpeggio_bar(pitches, essential, melody, t, eighth))
        elif style == "strum":
            out.extend(_strum_bar(pitches, essential, melody, t, eighth))
    return out


def to_pretty_midi(note: Note) -> pretty_midi.Note:
    """``note`` as a ``pretty_midi.Note`` (its confidence dropped)."""
    return pretty_midi.Note(
        velocity=int(note.velocity),
        pitch=int(note.pitch),
        start=float(note.start_s),
        end=float(note.end_s),
    )


def from_pretty_midi(note: pretty_midi.Note) -> Note:
    """A ``pretty_midi.Note`` as a ``Note`` of confidence 1."""
    return Note(
        start_s=float(note.start),
        end_s=float(note.end),
        pitch=int(note.pitch),
        velocity=int(note.velocity),
        confidence=1.0,
    )


def build_midi(
    *,
    melody: Sequence[Note],
    voicings: Sequence[VoicedChord],
    bars_per_chord: int,
    tempo_bpm: float,
    style: Style,
    out_path: Path,
    tuning: Tuning = STANDARD_EADGBE,
    accompaniment: Sequence[Note] | None = None,
) -> Path:
    """Write the melody and accompaniment tracks to ``out_path``.

    ``accompaniment`` is written as given when supplied (fingerstyle, whose
    part :func:`~music_decoder.compose.api.arrange` builds with its melody);
    otherwise the ``style`` pattern is generated around ``melody``.
    """
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo_bpm)
    melody_inst = pretty_midi.Instrument(program=GUITAR_PROGRAM, name="melody")
    melody_inst.notes.extend(to_pretty_midi(n) for n in melody)
    accomp_inst = pretty_midi.Instrument(program=GUITAR_PROGRAM, name="accompaniment")
    if accompaniment is not None:
        accomp_inst.notes.extend(to_pretty_midi(n) for n in accompaniment)
    else:
        accomp_inst.notes.extend(
            _accompaniment_notes(
                voicings,
                bars_per_chord,
                tempo_bpm,
                style,
                tuning,
                melody=melody,
            )
        )
    pm.instruments.extend([melody_inst, accomp_inst])
    pm.write(str(out_path))
    return out_path
