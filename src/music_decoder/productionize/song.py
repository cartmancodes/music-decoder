"""The song a production renders: grid, form, bass roots and notes.

Two sources:

- :func:`song_from_midi` / :func:`song_from_composition` take what the
  composer wrote (one pass over the progression: a ``melody`` and an
  ``accompaniment`` track) and lay it out over the production form.
- :func:`hisaab_song` is the reference song the recipe was tuned on. Its
  notes come from the final note file when one is given, else they are
  rebuilt from the written description of that file.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi

from music_decoder.compose.manifest import MANIFEST_VERSION
from music_decoder.errors import MusicDecoderError
from music_decoder.productionize.config import (
    HISAAB_BAR_ROOTS,
    HISAAB_GRID,
    HISAAB_SECTIONS,
    HISAAB_V3_REFERENCE,
    ComposerArrangeConfig,
    Grid,
    QcReference,
    SectionSpec,
    composer_sections,
)
from music_decoder.productionize.verse import (
    BarHarmony,
    bar_harmonies,
    guide_lines,
    left_hand,
    resolve_voicing,
    skeleton_pitches,
    tonic_harmony,
    voice_led_voicings,
)
from music_decoder.types import VALID_TONICS, ChordSymbol, Composition, Scale


class ProductionError(MusicDecoderError):
    """The production chain could not render the song."""


@dataclass(frozen=True)
class NoteEvent:
    start_s: float
    end_s: float
    pitch: int
    velocity: int


def _onset_order(note: NoteEvent) -> tuple[float, int]:
    return (note.start_s, note.pitch)


@dataclass(frozen=True)
class Song:
    title: str
    key: str  # for the MP3 tag, e.g. "F#m"
    grid: Grid
    sections: tuple[SectionSpec, ...]
    bar_roots: tuple[int, ...]  # bass MIDI pitch for each bar of a section
    piano: tuple[NoteEvent, ...]
    strings: tuple[NoteEvent, ...]
    reference: QcReference | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if not self.sections:
            raise ProductionError("a song needs at least one section")
        if len(self.bar_roots) != self.grid.bars_per_section:
            raise ProductionError(
                f"{len(self.bar_roots)} bass roots for {self.grid.bars_per_section} bars a section"
            )

    @property
    def body_s(self) -> float:
        """Length of the sections, without the tail."""
        return len(self.sections) * self.grid.section_s

    def section_span(self, index: int) -> tuple[int, int]:
        """First and one-past-last sample of section ``index``."""
        g = self.grid
        return g.samples(g.time(index)), g.samples(g.time(index + 1))

    @property
    def verse_sections(self) -> tuple[int, ...]:
        """Sections that levels are measured over: the verses if there are
        any, else every section with full drums, else all of them."""
        verses = tuple(i for i, s in enumerate(self.sections) if s.role == "verse")
        if verses:
            return verses
        full = tuple(i for i, s in enumerate(self.sections) if s.drums == "full")
        return full or tuple(range(len(self.sections)))

    @property
    def strings_sections(self) -> tuple[int, ...]:
        return tuple(i for i, s in enumerate(self.sections) if s.strings)

    @property
    def tail_start_s(self) -> float:
        return self.body_s


# ---- Reading note files ----------------------------------------------------

_STRING_PROGRAMS = range(40, 56)  # General MIDI strings and ensembles


def _events(instrument: pretty_midi.Instrument) -> list[NoteEvent]:
    return [
        NoteEvent(float(n.start), float(n.end), int(n.pitch), int(n.velocity))
        for n in instrument.notes
        if n.end > n.start
    ]


def _load_midi(path: Path) -> pretty_midi.PrettyMIDI:
    try:
        return pretty_midi.PrettyMIDI(str(path))
    except Exception as e:  # pretty_midi raises a mix of OSError/ValueError/EOFError
        raise ProductionError(f"could not read MIDI file {path}: {e}") from e


def read_note_file(path: Path) -> tuple[tuple[NoteEvent, ...], tuple[NoteEvent, ...]]:
    """(piano, strings) notes of a two-part note file, sorted by onset.

    A track is the strings part if its name says so or it uses a General
    MIDI string program; everything else pitched is the piano part.
    Zero-length notes are dropped.
    """
    piano: list[NoteEvent] = []
    strings: list[NoteEvent] = []
    for inst in _load_midi(path).instruments:
        if inst.is_drum:
            continue
        is_strings = "string" in inst.name.lower() or inst.program in _STRING_PROGRAMS
        (strings if is_strings else piano).extend(_events(inst))
    if not piano:
        raise ProductionError(f"{path} has no piano notes")
    return tuple(sorted(piano, key=_onset_order)), tuple(sorted(strings, key=_onset_order))


# ---- Composer output -------------------------------------------------------


def _fold(pitch_class: int, low: int) -> int:
    """The lowest pitch with ``pitch_class`` at or above ``low``."""
    return low + (pitch_class - low) % 12


def _key_label(scale: str) -> str:
    """``"A:minor"`` -> ``"Am"``; ``"C:major"`` -> ``"C"``."""
    tonic, _, mode = scale.partition(":")
    return tonic + ("m" if mode == "minor" else "")


_FLAT_TO_SHARP = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def parse_key_tag(key: str) -> Scale | None:
    """The scale a key tag such as ``"F#m"`` or ``"Bb"`` names (flats map to
    sharps; an ``m``, ``min`` or ``minor`` suffix makes it minor), or ``None``
    when the tag does not parse (``"C major"``, ``"Cmaj"``, ``""``)."""
    match = re.fullmatch(r"([A-G][#b]?)(m|min|minor)?", key.strip()) if key else None
    if not match:
        return None
    tonic = _FLAT_TO_SHARP.get(match.group(1), match.group(1))
    return Scale(tonic, "minor" if match.group(2) is not None else "major")


def scale_title(scale: Scale) -> str:
    """The title a take in ``scale`` gets: ``"Composition in A minor"``."""
    return f"Composition in {scale.tonic} {scale.mode}"


def _tonic(scale: Scale | None, key: str, first_root_pc: int) -> tuple[int, bool]:
    """(pitch class, minor) of the home key: the scale, else a key tag such as
    ``"F#m"`` or ``"Bb"``, else the loop's first bar (loops usually start home)."""
    named = scale if scale is not None else parse_key_tag(key)
    if named is not None:
        return VALID_TONICS.index(named.tonic), named.mode == "minor"
    return first_root_pc, False


def _roll(
    pitches: Sequence[int], start_s: float, spread_s: float, hold_s: float, velocity: int
) -> list[NoteEvent]:
    """The pitches entering one by one, lowest first, all ending together."""
    n = len(pitches)
    return [
        NoteEvent(start_s + spread_s * k / n, start_s + hold_s, int(p), velocity)
        for k, p in enumerate(sorted(pitches))
    ]


def _clamp_velocity(velocity: int) -> int:
    return max(1, min(127, velocity))


def _bar_of(note: NoteEvent, beat_s: float, n_bars: int) -> int:
    """The bar ``note`` starts in. MIDI ticks round note times by a millisecond
    or two, so the bar line is snapped by 1/64 bar."""
    bar = 4.0 * beat_s
    return min(n_bars - 1, max(0, int((note.start_s + bar / 64.0) // bar)))


@dataclass(frozen=True)
class ComposerParts:
    """What the composer wrote, read once and ready to lay out in any form."""

    melody: tuple[NoteEvent, ...]  # sorted by onset, times within one pass
    accompaniment: tuple[NoteEvent, ...]
    beat_s: float
    n_bars: int  # bars in one pass
    chords: tuple[tuple[int, ...], ...]  # per bar: the accompaniment's pitches
    root_pcs: tuple[int, ...]  # per bar
    bar_roots: tuple[int, ...]  # per bar, folded into arrange.bass_low..bass_high
    harmonies: tuple[BarHarmony, ...]  # per bar
    voicings: tuple[tuple[int, ...], ...]  # per bar, voice-led right-hand voicings
    home: BarHarmony  # the tonic chord of the key
    home_voicing: tuple[int, ...]  # right-hand voicing of ``home``, led from the last bar

    def bar_of(self, note: NoteEvent) -> int:
        """The bar ``note`` starts in (with the 1/64-bar snap)."""
        return _bar_of(note, self.beat_s, self.n_bars)


def read_composer_parts(
    midi_path: Path,
    *,
    tempo_bpm: float | None = None,
    progression: Sequence[ChordSymbol] | None = None,
    scale: Scale | None = None,
    key: str = "",
    arrange: ComposerArrangeConfig | None = None,
) -> ComposerParts:
    """Read a composer MIDI file (one pass over its progression).

    The tempo comes from the file unless given. Each bar's bass root is the
    root of ``progression`` when given, else the lowest accompaniment note
    of the bar. ``scale`` (else the pitch classes the file uses) decides
    which ninths a verse line may use; ``scale`` or ``key`` (else the loop's
    first bar) names the home chord.
    """
    cfg = arrange or ComposerArrangeConfig()
    pm = _load_midi(midi_path)
    by_name = {inst.name.lower(): inst for inst in pm.instruments if not inst.is_drum}
    pitched = [inst for inst in pm.instruments if not inst.is_drum]
    if "melody" in by_name and "accompaniment" in by_name:
        melody = _events(by_name["melody"])
        accompaniment = _events(by_name["accompaniment"])
    elif len(pitched) >= 2:
        melody = _events(pitched[0])
        accompaniment = [n for inst in pitched[1:] for n in _events(inst)]
    else:
        raise ProductionError(
            f"{midi_path} is not a composer file: expected a melody and an accompaniment track"
        )
    if not accompaniment:
        raise ProductionError(f"{midi_path} has no accompaniment notes")

    if tempo_bpm is None:
        tempi = pm.get_tempo_changes()[1]
        tempo_bpm = float(tempi[0]) if len(tempi) else 120.0
    if tempo_bpm <= 0:
        raise ProductionError(f"tempo must be positive, got {tempo_bpm}")
    beat = 60.0 / tempo_bpm
    n_bars = max(1, round(max(n.end_s for n in accompaniment) / (4.0 * beat)))

    chords: list[list[int]] = [[] for _ in range(n_bars)]
    for n in accompaniment:
        chords[_bar_of(n, beat, n_bars)].append(n.pitch)
    chords = [sorted(set(c)) for c in chords]
    for i, chord in enumerate(chords):  # an empty bar keeps the previous chord
        if not chord:
            chords[i] = chords[i - 1] if i else next(c for c in chords if c)

    if progression:
        if n_bars % len(progression):
            raise ProductionError(
                f"{len(progression)} chords do not divide the file's {n_bars} bars evenly"
            )
        per_chord = n_bars // len(progression)
        root_pcs = [VALID_TONICS.index(progression[b // per_chord].root) for b in range(n_bars)]
    else:
        root_pcs = [chord[0] % 12 for chord in chords]
    bar_roots = tuple(_fold(pc, cfg.bass_low) for pc in root_pcs)
    if any(r > cfg.bass_high for r in bar_roots):
        raise ProductionError("bass range must span an octave (bass_high >= bass_low + 11)")

    harmonies = bar_harmonies(
        chords,
        root_pcs,
        progression=progression,
        scale=scale,
        all_pitches=[n.pitch for n in (*melody, *accompaniment)],
    )
    voicings = voice_led_voicings(harmonies, cfg)
    # The song ends on its home chord (the loop's last chord is often IV or
    # V), voiced like the verses and moving least from their last chord.
    tonic_pc, minor = _tonic(scale, key, root_pcs[0])
    home = tonic_harmony(harmonies, tonic_pc, minor=minor, scale_pcs=harmonies[0].scale)
    return ComposerParts(
        melody=tuple(sorted(melody, key=_onset_order)),
        accompaniment=tuple(accompaniment),
        beat_s=beat,
        n_bars=n_bars,
        chords=tuple(tuple(c) for c in chords),
        root_pcs=tuple(root_pcs),
        bar_roots=bar_roots,
        harmonies=tuple(harmonies),
        voicings=tuple(tuple(v) for v in voicings),
        home=home,
        home_voicing=tuple(resolve_voicing(home, voicings[-1], cfg)),
    )


RETIME_MIN_BPM = 40.0  # the range a take may be re-timed into
RETIME_MAX_BPM = 240.0


def retime_parts(parts: ComposerParts, tempo_bpm: float) -> ComposerParts:
    """``parts`` played at ``tempo_bpm``: every note's start and end scaled to the new
    beat, so each keeps its pitch and its place in the bar. Nothing else changes."""
    if tempo_bpm <= 0:
        raise ProductionError(f"tempo must be positive, got {tempo_bpm}")
    # Also catches inf and nan; a typo like 8 would otherwise render for an hour.
    if not RETIME_MIN_BPM <= tempo_bpm <= RETIME_MAX_BPM:
        raise ProductionError(
            f"tempo must be between {RETIME_MIN_BPM:.0f} and {RETIME_MAX_BPM:.0f} BPM,"
            f" got {tempo_bpm}"
        )
    beat = 60.0 / tempo_bpm
    k = beat / parts.beat_s

    def scaled(notes: tuple[NoteEvent, ...]) -> tuple[NoteEvent, ...]:
        return tuple(NoteEvent(n.start_s * k, n.end_s * k, n.pitch, n.velocity) for n in notes)

    return replace(
        parts, melody=scaled(parts.melody), accompaniment=scaled(parts.accompaniment), beat_s=beat
    )


def song_from_midi(
    midi_path: Path,
    *,
    tempo_bpm: float | None = None,
    progression: Sequence[ChordSymbol] | None = None,
    scale: Scale | None = None,
    title: str = "Composition (Instrumental)",
    key: str = "",
    sections: tuple[SectionSpec, ...] | None = None,
    arrange: ComposerArrangeConfig | None = None,
) -> Song:
    """Lay a composer MIDI file (one pass over its progression) over the form.

    See :func:`read_composer_parts` for how the file is read. Without
    ``sections`` the form is the composer form with the verse style of
    ``arrange``.
    """
    cfg = arrange or ComposerArrangeConfig()
    if sections is None:
        sections = composer_sections(cfg.verse_style)
    parts = read_composer_parts(
        midi_path,
        tempo_bpm=tempo_bpm,
        progression=progression,
        scale=scale,
        key=key,
        arrange=cfg,
    )
    melody, accompaniment = list(parts.melody), list(parts.accompaniment)
    n_bars, beat = parts.n_bars, parts.beat_s
    bar = 4.0 * beat
    chords = [list(c) for c in parts.chords]
    bar_roots, harmonies, voicings = parts.bar_roots, list(parts.harmonies), list(parts.voicings)
    bar_of = parts.bar_of
    grid = Grid(beat_s=beat, bars_per_section=n_bars)
    last_bar_start = (n_bars - 1) * bar - bar / 64.0

    def with_left_hand(rhs: Sequence[tuple[int, ...]]) -> list[list[int]]:
        return [sorted({*left_hand(h, cfg), *rh}) for h, rh in zip(harmonies, rhs, strict=True)]

    piano_chords = with_left_hand(voicings)
    hook_top = max((n.pitch for n in melody), default=max(chords[0]) + 12)
    hook_pcs = [frozenset(n.pitch % 12 for n in melody if bar_of(n) == b) for b in range(n_bars)]

    def line_for(tops: Sequence[int]) -> tuple[int, ...]:
        floors = [top + cfg.line_min_gap for top in tops]
        return guide_lines(harmonies, floors, hook_top, hook_pcs, limit=1)[0].pitches

    lines = {
        "shapes": line_for([max(c) for c in chords]),
        "voice_led": line_for([max(rh) for rh in voicings]),
    }
    skeleton = skeleton_pitches(
        [(n.start_s, n.end_s, n.pitch) for n in melody], bar, n_bars, cfg.skeleton_steps
    )
    # Under the skeleton the chord stays a minor third below the tune, as the
    # composer's own accompaniment does.
    skeleton_low = [
        min((p for sb, _, p in skeleton if sb == b), default=None) for b in range(n_bars)
    ]
    skeleton_chords = with_left_hand(
        voice_led_voicings(
            harmonies,
            cfg,
            [None if low is None else low - cfg.line_min_gap for low in skeleton_low],
        )
    )
    velocity_at = {(bar_of(n), n.pitch): n.velocity for n in melody}

    piano: list[NoteEvent] = []
    strings: list[NoteEvent] = []
    for index, section in enumerate(sections):
        t0 = grid.time(index)

        def place(notes: Sequence[NoteEvent], offset: int, t0: float = t0) -> list[NoteEvent]:
            return [
                NoteEvent(
                    n.start_s + t0, n.end_s + t0, n.pitch, _clamp_velocity(n.velocity + offset)
                )
                for n in notes
            ]

        offset = section.piano_velocity_offset
        if section.piano_texture == "held_chords":
            voice_led = section.chord_voicing == "voice_led"
            if not voice_led:
                bar_chords = chords
            elif section.verse_melody == "skeleton":
                bar_chords = skeleton_chords
            else:
                bar_chords = piano_chords
            # Shapes keep the composer's own ringing chord in the last bar.
            for b in range(n_bars if voice_led else n_bars - 1):
                piano.extend(
                    _roll(
                        bar_chords[b],
                        t0 + b * bar,
                        cfg.roll_steps * grid.step_s,
                        cfg.held_chord_beats * beat,
                        _clamp_velocity(cfg.held_chord_velocity + offset),
                    )
                )
            if not voice_led:
                piano.extend(
                    place([n for n in accompaniment if n.start_s >= last_bar_start], offset)
                )
            if section.verse_melody == "guide_line":
                for b, pitch in enumerate(lines[section.chord_voicing]):
                    start = t0 + b * bar + cfg.line_step * grid.step_s
                    piano.append(
                        NoteEvent(
                            start,
                            start + cfg.line_beats * beat,
                            pitch,
                            _clamp_velocity(cfg.line_velocity + offset),
                        )
                    )
            elif section.verse_melody == "skeleton":
                for b, step, pitch in skeleton:
                    start = t0 + b * bar + step * grid.step_s
                    velocity = velocity_at.get((b, pitch), cfg.line_velocity)
                    piano.append(
                        NoteEvent(
                            start, start + 2 * beat, pitch, _clamp_velocity(velocity + offset)
                        )
                    )
            else:
                piano.extend(place(melody, offset))
        elif section.piano_texture == "accompaniment_only":
            piano.extend(place(accompaniment, offset))
        else:
            piano.extend(place(accompaniment, offset))
            piano.extend(place(melody, offset))
        if section.strings:
            for b in range(n_bars):
                start = t0 + b * bar
                strings.extend(
                    NoteEvent(start, start + cfg.strings_beats * beat, p, cfg.strings_velocity)
                    for p in chords[b][-cfg.strings_voices :]
                )

    # The song ends on its home chord, voiced like the verses.
    final_chord = sorted({*left_hand(parts.home, cfg), *parts.home_voicing})
    tail = len(sections) * grid.section_s
    piano.extend(
        _roll(
            final_chord,
            tail,
            cfg.tail_roll_steps * grid.step_s,
            cfg.tail_beats * beat,
            cfg.tail_velocity,
        )
    )
    if any(s.strings for s in sections):
        strings_end = tail + min(cfg.tail_beats * beat, cfg.strings_tail_max_s)
        strings.extend(
            NoteEvent(tail, strings_end, p, cfg.strings_velocity)
            for p in final_chord[-cfg.strings_voices :]
        )

    return Song(
        title=title,
        key=key,
        grid=grid,
        sections=sections,
        bar_roots=bar_roots,
        piano=tuple(sorted(piano, key=_onset_order)),
        strings=tuple(sorted(strings, key=_onset_order)),
        source=f"composer file {midi_path.name}",
    )


def manifest_path(midi_path: Path) -> Path:
    """The take manifest ``compose()`` writes beside ``midi_path``."""
    return midi_path.with_suffix(".json")


def read_manifest(midi_path: Path) -> dict[str, Any] | None:
    """The take manifest beside ``midi_path``, or ``None`` if there is none."""
    path = manifest_path(midi_path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise ProductionError(f"could not read {path}: {e}") from e
    if not isinstance(data, dict):
        raise ProductionError(f"{path} is not a take manifest (expected a JSON object)")
    if data.get("manifest_version") != MANIFEST_VERSION:
        raise ProductionError(
            f"{path} has manifest version {data.get('manifest_version')!r}; "
            f"this release reads version {MANIFEST_VERSION}"
        )
    return data


def manifest_kwargs(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The tempo, progression, scale, title and key a take's metadata records."""
    labels = metadata.get("progression") or []
    scale = str(metadata.get("scale", ""))
    tempo = metadata.get("tempo_bpm")
    return {
        "tempo_bpm": float(tempo) if tempo is not None else None,
        "progression": [ChordSymbol.parse(str(label)) for label in labels] or None,
        "scale": Scale.parse(scale) if scale else None,
        "title": f"Composition in {scale.replace(':', ' ')}" if scale else "Composition",
        "key": _key_label(scale) if scale else "",
    }


def composition_kwargs(composition: Composition) -> dict[str, Any]:
    """The tempo, progression, scale, title and key ``compose()`` recorded."""
    return manifest_kwargs(composition.metadata)


def song_from_composition(
    composition: Composition,
    *,
    sections: tuple[SectionSpec, ...] | None = None,
    arrange: ComposerArrangeConfig | None = None,
) -> Song:
    """A :class:`Song` from what ``compose()`` returned (uses its metadata)."""
    return song_from_midi(
        composition.midi_path, **composition_kwargs(composition), sections=sections, arrange=arrange
    )


# ---- The reference song ----------------------------------------------------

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
