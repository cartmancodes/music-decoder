"""The pop-rap boom-bap beat as data: its drum hits and its bass part.

Nothing here makes sound. The beat follows the second reference (youtube
tTA4d3__n28, 88 bpm) as the spike ``spikes/boombap-beat/render.py`` built it:
kick on 16th steps 0, 7 and 8, snare on beats 2 and 4, next to no hats, and in
place of the 808 one held bass root per bar, cut on the snare, with a pickup
into every second bar and a two-note walk down once in four.
"""

from __future__ import annotations

from dataclasses import dataclass

from music_decoder.productionize.config import BoomBapBeatConfig, TrapDrumsConfig
from music_decoder.productionize.poprap import DrumHit, PopRapSection, PopRapSong, is_drum_bar


@dataclass(frozen=True)
class BassNote:
    start_s: float
    length_s: float
    pitch: int
    gain: float = 1.0
    from_pitch: int | None = None  # glides in from this pitch


def fold_bass(pitch: int, low: int) -> int:
    """``pitch`` moved by octaves into ``low`` .. ``low + 11``."""
    return low + (pitch - low) % 12


_FAR_STEPS = (5, 7, 4, 6, 3)  # semitones above the root, best first
_NEAR_STEPS = (1, 2, 3)


def walk_into(root: int, scale: frozenset[int]) -> tuple[int, int] | None:
    """Two notes of ``scale`` falling into ``root``: a fourth above (else the
    fifth, a third, the tritone), then the scale step above (a semitone, else a
    whole tone, else three semitones). ``None`` if ``scale`` lacks either."""
    far = next((root + i for i in _FAR_STEPS if (root + i) % 12 in scale), None)
    near = next((root + i for i in _NEAR_STEPS if (root + i) % 12 in scale), None)
    return None if far is None or near is None else (far, near)


def boombap_hits(
    song: PopRapSong, beat: BoomBapBeatConfig, drums: TrapDrumsConfig, *, riser_bars: int
) -> list[DrumHit]:
    """Every drum hit of the song in absolute seconds, sorted by time. The snare is
    kind ``"clap"``; ``drums`` gives the pans and the riser's gain."""
    grid = song.grid
    step_s = grid.step_s
    hits: list[DrumHit] = []
    for section in song.sections:
        for b in range(section.bars):
            bar_t = (section.start_bar + b) * grid.bar_s
            if is_drum_bar(section, b):
                hits += [DrumHit(bar_t + s * step_s, "kick") for s in beat.kick_steps]
                hits += [
                    DrumHit(bar_t + s * step_s, "clap", beat.snare_gain) for s in beat.snare_steps
                ]
                hits += [
                    DrumHit(bar_t + s * step_s, "hat", beat.hat_gain, pan=drums.hat_pan)
                    for s in beat.hat_steps
                ]
            elif section.hats_from_bar is not None and b >= section.hats_from_bar:
                hits += [
                    DrumHit(bar_t + s * step_s, "hat", beat.intro_hat_gain, pan=drums.hat_pan)
                    for s in range(0, grid.steps_per_bar, 2)
                ]
            if section.crash and b == 0:
                hits.append(DrumHit(bar_t, "crash", pan=drums.crash_pan))
        if section.riser:
            hits.append(
                DrumHit(
                    (section.start_bar + section.bars - riser_bars) * grid.bar_s,
                    "riser",
                    drums.riser_gain,
                    length_s=riser_bars * grid.bar_s,
                )
            )
    return sorted(hits, key=lambda h: h.time_s)


def bass_notes(song: PopRapSong, beat: BoomBapBeatConfig) -> list[BassNote]:
    """The bass part, in bar order. Every drum bar and every intro bar holds its root
    on beat 1; a bar followed by a drum bar adds a pickup (``b % 4`` is 1 or 3) or a
    walk down (``b % 4 == 2``) into the next root. ``b`` counts bars in the section;
    the walk keeps to the scale of the bar it lands in, and a bar whose scale has no
    walk gets the pickup."""
    grid = song.grid
    step_s = grid.step_s
    parts = song.parts

    def root(b: int) -> int:
        return fold_bass(parts.bar_roots[song.pass_bar(b)], beat.bass_low)

    bars: list[tuple[PopRapSection, int]] = [(s, b) for s in song.sections for b in range(s.bars)]
    notes: list[BassNote] = []
    for i, (section, b) in enumerate(bars):
        intro = section.role == "intro"  # as in the reference, the bass comes in before the drums
        if not (is_drum_bar(section, b) or intro):
            continue
        bar_t = (section.start_bar + b) * grid.bar_s
        gain = beat.intro_bass_gain if intro else 1.0
        notes.append(BassNote(bar_t, beat.bass_steps * step_s, root(b), gain))
        if i + 1 == len(bars) or not is_drum_bar(*bars[i + 1]):
            continue
        nb = bars[i + 1][1]
        length = beat.note_steps * step_s
        walk = None
        if b % 4 == 2:
            walk = walk_into(root(nb), parts.harmonies[song.pass_bar(nb)].scale)
        if walk is not None:
            far, near = walk
            notes.append(BassNote(bar_t + beat.walk_step * step_s, length, far))
            notes.append(BassNote(bar_t + beat.pickup_step * step_s, length, near, from_pitch=far))
        elif b % 4 != 0:
            notes.append(BassNote(bar_t + beat.pickup_step * step_s, length, root(nb)))
    return notes
