"""compose() and compose_with_options(), which write a composition's files, and
arrange() and arrange_candidates(), their pure core."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import statistics
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pretty_midi

from music_decoder.compose import engines
from music_decoder.compose.arrangement import (
    THIN_MARGIN_SEMITONES,
    _accompaniment_notes,
    build_midi,
    from_pretty_midi,
)
from music_decoder.compose.fingerstyle import (
    HandShape,
    arrange_fingerstyle,
    final_bar_pitches,
    hand_shape,
    thumb_notes,
)
from music_decoder.compose.harmony import essential_pcs
from music_decoder.compose.manifest import MANIFEST_NAME, MANIFEST_VERSION, MIDI_NAME
from music_decoder.compose.melody import generate_melody
from music_decoder.compose.ml import MelodyProposer
from music_decoder.compose.model import Arrangement as Arrangement
from music_decoder.compose.model import MelodyEngine as MelodyEngine
from music_decoder.compose.model import MelodyPick as MelodyPick
from music_decoder.compose.model import Piece, Sound, Style
from music_decoder.compose.performance import humanize, let_ring, shape_dynamics
from music_decoder.compose.rules import cadence_pc
from music_decoder.compose.scoring import (
    candidate_seeds,
    phrase_distances,
    score_checked,
    validate_pick,
)
from music_decoder.compose.shapes import choose_bar_shapes, repair_identity
from music_decoder.compose.tabtext import render_composition_tab, render_fingerstyle_tab
from music_decoder.compose.tune_stats import load_tune_stats
from music_decoder.compose.voicings import voiced_pitches, voicings_for
from music_decoder.errors import CompositionError, InvalidProgressionError, InvalidScaleError
from music_decoder.synth import render_wav
from music_decoder.synth.plucked import render_plucked, tab_for_midi_notes
from music_decoder.tabs.assigner import assign_tab
from music_decoder.tabs.tuning import STANDARD_EADGBE
from music_decoder.types import (
    ChordSymbol,
    Composition,
    Note,
    Scale,
    TabbedNote,
    TabPosition,
    Tuning,
    VoicedChord,
)

# Bumped whenever the composer changes what a given seed produces.
COMPOSER_VERSION = 8

# A* fingering parameters for the melody tab. Pinned here (values as tuned on
# GuitarSet dev for analyze(), 2026-10) rather than read from
# config/hyperparameters.yaml, so compose output depends only on its inputs,
# its seed and COMPOSER_VERSION.
COMPOSE_TAB_WEIGHTS: dict[str, float] = {
    "w_move": 0.5,
    "w_string": 0.15,
    "w_span": 0.5,
    "w_high": 1.6,
    "w_open": 0.05,
    "w_chord_intra": 0.3,
}
COMPOSE_TAB_MAX_FRET = 22

# How many of the best candidates by symbolic score the opt-in audio re-rank
# renders and scores (v5 spec 5.4).
RANK_AUDIO_TOP_K = 4
DEFAULT_CANDIDATES = 12  # fingerstyle pieces compose_with_options arranges
PHRASE_PICK_CANDIDATES = (
    200  # the same with melody_pick="phrase" (the blind rounds of 2026-11-25/26)
)

MAX_FOLDER_CLAIMS = 1000  # takes one name may have: <name>, <name>-2, ...


def _validate(scale: Scale, progression: Sequence[ChordSymbol], bars_per_chord: int) -> None:
    if scale.mode not in ("major", "minor"):
        raise InvalidScaleError(f"Mode must be major or minor, got {scale.mode!r}")
    if not progression:
        raise InvalidProgressionError("Progression must contain at least one chord.")
    if bars_per_chord < 1:
        raise InvalidProgressionError(f"bars_per_chord must be >= 1, got {bars_per_chord}")


def _validated_piece(
    scale: Scale, progression: Sequence[ChordSymbol], bars_per_chord: int, tempo_bpm: float
) -> Piece:
    """The piece a caller's arguments describe, built only once :func:`_validate`
    has accepted them, so a bad progression is an ``InvalidProgressionError``."""
    _validate(scale, progression, bars_per_chord)
    return Piece(scale, tuple(progression), bars_per_chord, tempo_bpm)


def _validate_candidates(candidates: int) -> None:
    if candidates < 1:
        raise ValueError(f"candidates must be >= 1, got {candidates}")


def _validate_pick(melody_pick: str, melody_engine: str, style: str) -> None:
    """``ValueError`` for an unknown engine (any style), an unknown pick, or,
    for fingerstyle, the phrase pick with an engine it cannot rank."""
    engines.traits(melody_engine)
    validate_pick(melody_pick, melody_engine if style == "fingerstyle" else None, quote="'")


def _validate_prior(wants_prior: bool, melody_engine: str, style: str) -> None:
    """``ValueError`` when a fingerstyle piece wants a melody model's pitch
    prior and ``melody_engine`` takes none (engines spec 6.2)."""
    if style == "fingerstyle" and wants_prior and not engines.traits(melody_engine).takes_prior:
        prior_engines = engines.quoted(engines.names_with(lambda t: t.takes_prior))
        raise ValueError(
            f"a melody model needs melody_engine {prior_engines}, got {melody_engine!r}"
        )


def _lowest_fret_position(pitch: int, tuning: Tuning) -> TabPosition | None:
    """The most playable single position: the string giving the lowest fret."""
    best: tuple[int, int] | None = None  # (fret, string)
    for s, open_pitch in enumerate(tuning.open_pitches):
        fret = pitch - open_pitch
        if 0 <= fret <= COMPOSE_TAB_MAX_FRET and (best is None or fret < best[0]):
            best = (fret, s)
    return None if best is None else TabPosition(string=best[1], fret=best[0])


def _melody_tab(melody: Sequence[Note], tuning: Tuning) -> tuple[TabbedNote, ...]:
    """A* fingering with compose's pinned weights; any note A* drops falls
    back to its lowest-fret position so the tab never loses notes."""
    result = assign_tab(
        melody, tuning=tuning, weights=COMPOSE_TAB_WEIGHTS, max_fret=COMPOSE_TAB_MAX_FRET
    )
    assigned = {(tn.note.start_s, tn.note.pitch): tn for tn in result.tabbed_notes}
    out: list[TabbedNote] = []
    for n in melody:
        tabbed = assigned.get((n.start_s, n.pitch))
        if tabbed is None:
            position = _lowest_fret_position(n.pitch, tuning)
            if position is None:
                continue
            tabbed = TabbedNote(note=n, position=position)
        out.append(tabbed)
    return tuple(out)


def _melody_floor(voicing: VoicedChord, tuning: Tuning) -> int | None:
    """Lowest melody pitch that keeps the shape's defining tones (third,
    seventh…) at least a minor third below the tune."""
    pitches = voiced_pitches(voicing, tuning)
    lows = [
        min(p for p in pitches if p % 12 == pc)
        for pc in essential_pcs(voicing.chord)
        if any(p % 12 == pc for p in pitches)
    ]
    return max(lows) + THIN_MARGIN_SEMITONES if lows else None


def accompany(
    voicings: Sequence[VoicedChord],
    melody: Sequence[Note],
    *,
    bars_per_chord: int,
    tempo_bpm: float,
    style: Style,
    tuning: Tuning,
) -> tuple[Note, ...]:
    """The accompaniment track as ``Note``s, thinned around ``melody``.

    Strum and arpeggio only: the fingerstyle accompaniment is arranged with
    its own melody, so ``style="fingerstyle"`` raises ``ValueError`` (use
    :func:`arrange`).
    """
    return tuple(
        from_pretty_midi(n)
        for n in _accompaniment_notes(
            voicings, bars_per_chord, tempo_bpm, style, tuning, melody=melody
        )
    )


def _thumb_context(
    bar_voicings: Sequence[VoicedChord], tuning: Tuning, *, tempo_bpm: float
) -> tuple[Note, ...]:
    """The thumb pattern of each bar's hand: the root on beats 1 and 3, the
    alternate bass on 2 and 4, as the fingerstyle part plays it before any
    melody exists. A melody model's conditioning (v5 spec 5.5)."""
    beat_s = 60.0 / tempo_bpm
    return tuple(
        t.note
        for b, voicing in enumerate(bar_voicings)
        for t in thumb_notes(hand_shape(voicing, tuning), b * 4 * beat_s, beat_s)
    )


def _bar_shapes(piece: Piece, tuning: Tuning) -> tuple[VoicedChord, ...]:
    """The piece's shape per bar (v5 spec 5.2)."""
    return choose_bar_shapes(piece.progression, bars_per_chord=piece.bars_per_chord, tuning=tuning)


def _propose_melody(
    proposer: MelodyProposer,
    piece: Piece,
    bars: tuple[VoicedChord, ...],
    tuning: Tuning,
    seed: int,
) -> tuple[Note, ...]:
    """``proposer``'s melody over the thumb pattern of the piece's per-bar
    shapes ``bars``, made once per piece (v5 rulings F5a, F5b)."""
    return tuple(
        proposer.propose(
            _thumb_context(bars, tuning, tempo_bpm=piece.tempo_bpm),
            end_s=len(bars) * 4 * 60.0 / piece.tempo_bpm,
            tempo_bpm=piece.tempo_bpm,
            seed=seed,
        )
    )


@dataclasses.dataclass(frozen=True)
class _Hands:
    """What every fingerstyle candidate of a piece shares: a shape per bar
    (v5 spec 5.2) and the hand holding each."""

    bars: tuple[VoicedChord, ...]
    hands: tuple[HandShape, ...]


def _melody_request(
    piece: Piece,
    tuning: Tuning,
    pitch_prior: Sequence[Note] | None,
    bars: tuple[VoicedChord, ...] | None = None,
) -> tuple[engines.MelodyRequest, _Hands]:
    """What a melody engine writes over, built once per piece: the pitches
    each bar's shape can reach (spec 5.5; the final bar's per spec 5.3), the
    median of them as tessitura centre, and ``pitch_prior`` if given (v5 spec
    5.5); with the shapes and hands the guitar part is arranged on. The
    shapes are ``bars`` when the caller has chosen them already. Nothing
    here takes the seed."""
    scale, progression = piece.scale, piece.progression
    if bars is None:
        bars = _bar_shapes(piece, tuning)
    hands = tuple(hand_shape(v, tuning) for v in bars)
    allowed = [hand.allowed for hand in hands]
    allowed[-1] = final_bar_pitches(
        hands[-1], cadence_pc(scale, progression[-1]), essential_pcs(progression[-1])
    )
    center = statistics.median_low([p for pitches in allowed for p in sorted(pitches)])
    request = engines.MelodyRequest(
        piece=piece,
        allowed=tuple(allowed),
        center=center,
        pitch_prior=None if pitch_prior is None else tuple(pitch_prior),
    )
    return request, _Hands(bars=bars, hands=hands)


def _arrange_around(
    piece: Piece, tuning: Tuning, shared: _Hands, melody: tuple[Note, ...]
) -> Arrangement:
    """The fingerstyle arrangement around one candidate's ``melody``: the
    one-guitar part on ``shared``'s shapes and hands, its identity repair
    (v5 spec 5.2) and its performance: dynamics and let-ring (v5 spec 5.1).
    Neither the shapes nor the hands are changed: the repair returns its own."""
    progression = piece.progression
    bars_per_chord, tempo_bpm = piece.bars_per_chord, piece.tempo_bpm
    bars = shared.bars
    n_bars = len(bars)
    # One shape and hand per bar, so the part is arranged bar by bar.
    part = arrange_fingerstyle(bars, melody, shared.hands, bars_per_chord=1, tempo_bpm=tempo_bpm)
    part, bars = repair_identity(
        part,
        bars,
        progression,
        bars_per_chord=bars_per_chord,
        tempo_bpm=tempo_bpm,
        tuning=tuning,
    )
    # v5 spec 5.1: the performance (velocities, then let-ring lengths).
    part = shape_dynamics(part, n_bars=n_bars, tempo_bpm=tempo_bpm)
    part = let_ring(part, progression, bars_per_chord=bars_per_chord, tempo_bpm=tempo_bpm)
    return Arrangement(
        melody=tuple(t.note for t in part.melody_tab),
        voicings=bars[::bars_per_chord],
        accompaniment=tuple(t.note for t in part.accompaniment_tab),
        melody_tab=part.melody_tab,
        accompaniment_tab=part.accompaniment_tab,
        identity_misses=part.identity_misses,
        final_fallback=part.final_fallback,
        bar_voicings=bars,
    )


def arrange_candidates(
    scale: Scale,
    progression: Sequence[ChordSymbol],
    *,
    bars_per_chord: int = 1,
    tempo_bpm: float = 100.0,
    style: Style = "fingerstyle",
    tuning: Tuning = STANDARD_EADGBE,
    seed: int | None = None,
    candidates: int = 1,
    melody_proposer: MelodyProposer | None = None,
    melody_engine: MelodyEngine = "rules",
    melody_pick: MelodyPick = "bands",
) -> tuple[Arrangement, ...]:
    """Every candidate :func:`arrange` considers, best first.

    Fingerstyle arranges ``candidates`` pieces, candidate k from the k-th of
    :func:`candidate_seeds`, each recording its own k (``chosen_candidate``)
    and :func:`score_arrangement` (``score``). They are sorted by score,
    highest first, ties going to the lower k (v5 spec 5.4). With
    ``seed=None`` a base seed is drawn once. With a ``melody_proposer``
    (fingerstyle only), its melody over the thumb pattern of the piece's
    per-bar shapes, seeded with the base seed, is made once and is every
    candidate's ``pitch_prior`` (v5 spec 5.5). ``melody_engine`` picks the
    fingerstyle melody generator and the matching score (v6 spec 5.3, 5.4);
    the default ``"rules"`` is v5's; ``"imitation"``, ``"diffusion"`` and
    ``"rhythm-pitch"`` are experimental, 8-bar pieces only, and take no
    ``melody_proposer`` (engines spec 6.5). ``melody_pick="phrase"`` (every
    engine but ``"rules"``, else ``ValueError``) ranks by the phrase model's
    distance from real tunes in place of the band distance (phrase-model
    spec 5.4). An unknown engine or pick raises ``ValueError`` in any style;
    strum and arpeggio otherwise ignore ``candidates``, ``melody_proposer``,
    ``melody_engine`` and ``melody_pick`` and give their single arrangement,
    its melody from the rules engine.
    """
    piece = _validated_piece(scale, progression, bars_per_chord, tempo_bpm)
    _validate_candidates(candidates)
    _validate_pick(melody_pick, melody_engine, style)
    _validate_prior(melody_proposer is not None, melody_engine, style)
    return _ranked_candidates(
        piece,
        style=style,
        tuning=tuning,
        seed=seed,
        candidates=candidates,
        melody_proposer=melody_proposer,
        melody_engine=melody_engine,
        melody_pick=melody_pick,
    )


def _seed_used(seed: int | None) -> int:
    """``seed``, or one drawn when it is ``None``."""
    return seed if seed is not None else int(np.random.default_rng().integers(2**31))


def _ranked_candidates(
    piece: Piece,
    *,
    style: Style,
    tuning: Tuning,
    seed: int | None,
    candidates: int,
    melody_proposer: MelodyProposer | None,
    melody_engine: MelodyEngine,
    melody_pick: MelodyPick,
) -> tuple[Arrangement, ...]:
    """:func:`arrange_candidates` on arguments already validated."""
    if style != "fingerstyle":
        return (_arrange_single(piece, style, tuning, seed),)
    base = _seed_used(seed)
    # The shapes are chosen once, where they are first needed.
    bars, prior = None, None
    if melody_proposer is not None:
        bars = _bar_shapes(piece, tuning)
        prior = _propose_melody(melody_proposer, piece, bars, tuning, base)
    engine = engines.engine(melody_engine)
    request, shared = _melody_request(piece, tuning, prior, bars)
    engine.check(request)
    melodies = engine.write(request, candidate_seeds(base, candidates))
    arrangements = [_arrange_around(piece, tuning, shared, m) for m in melodies]
    dists: list[float | None] = [None] * len(arrangements)
    if melody_pick == "phrase":  # one batched model run over every candidate
        dists = list(
            phrase_distances(
                [a.melody for a in arrangements],
                scale=piece.scale,
                progression=piece.progression,
                bars_per_chord=piece.bars_per_chord,
                tempo_bpm=piece.tempo_bpm,
            )
        )
    scores = [  # the pick was validated with the request
        score_checked(
            a,
            piece.progression,
            bars_per_chord=piece.bars_per_chord,
            tempo_bpm=piece.tempo_bpm,
            tuning=tuning,
            scale=piece.scale,
            melody_engine=melody_engine,
            melody_pick=melody_pick,
            phrase_dist=d,
        )
        for a, d in zip(arrangements, dists, strict=True)
    ]
    order = sorted(range(candidates), key=lambda k: (-scores[k], k))  # ties: the lower k
    return tuple(
        dataclasses.replace(
            arrangements[k], candidates=candidates, chosen_candidate=k, score=scores[k]
        )
        for k in order
    )


def arrange(
    scale: Scale,
    progression: Sequence[ChordSymbol],
    *,
    bars_per_chord: int = 1,
    tempo_bpm: float = 100.0,
    style: Style = "fingerstyle",
    tuning: Tuning = STANDARD_EADGBE,
    seed: int | None = None,
    candidates: int = 1,
    melody_proposer: MelodyProposer | None = None,
    melody_engine: MelodyEngine = "rules",
    melody_pick: MelodyPick = "bands",
) -> Arrangement:
    """Pure core of compose(): voicings, melody, accompaniment and melody tab.

    Reads no files or configuration: the result depends only on the
    arguments and ``COMPOSER_VERSION``. ``compose()`` and
    :func:`compose_with_options` arrange ``PHRASE_PICK_CANDIDATES`` (200)
    candidates with the phrase pick, else ``DEFAULT_CANDIDATES`` (12);
    ``arrange()`` defaults to ``candidates=1``, a single fingerstyle
    candidate, and to the rules engine, so pass ``melody_engine="tune"``,
    ``melody_pick="phrase"`` and ``candidates=PHRASE_PICK_CANDIDATES`` for
    what ``compose()`` writes.

    Fingerstyle arranges ``candidates`` pieces, candidate k from the k-th of
    :func:`candidate_seeds`, and keeps the one with the best
    :func:`score_arrangement` (ties go to the lowest k; v5 spec 5.4): the
    first of :func:`arrange_candidates`. With ``seed=None`` a base seed is
    drawn once. A ``melody_proposer`` (fingerstyle only) proposes one melody
    per piece, every candidate's soft pitch prior (v5 spec 5.5).
    ``melody_engine`` picks the fingerstyle melody generator: the default
    ``"rules"`` is v5's, note for note; :func:`compose_with_options`
    defaults to ``"tune"`` (v6 spec 5.3); ``"imitation"``, ``"diffusion"``
    and ``"rhythm-pitch"`` are experimental, 8-bar pieces only (engines spec
    6.5). ``melody_pick="phrase"`` (every engine but ``"rules"``, else
    ``ValueError``) ranks by the phrase model's distance from real tunes in
    place of the band distance (phrase-model spec 5.4). An unknown engine or
    pick raises ``ValueError`` in any style; strum and arpeggio otherwise
    ignore ``candidates``, ``melody_proposer``, ``melody_engine`` and
    ``melody_pick``.
    """
    return arrange_candidates(
        scale,
        progression,
        bars_per_chord=bars_per_chord,
        tempo_bpm=tempo_bpm,
        style=style,
        tuning=tuning,
        seed=seed,
        candidates=candidates,
        melody_proposer=melody_proposer,
        melody_engine=melody_engine,
        melody_pick=melody_pick,
    )[0]


def _arrange_single(piece: Piece, style: Style, tuning: Tuning, seed: int | None) -> Arrangement:
    """The strum or arpeggio arrangement: one shape per chord, a melody above
    the shapes' defining tones, the accompaniment thinned around it."""
    voicings = tuple(voicings_for(c, tuning)[0] for c in piece.progression)
    melody = tuple(
        generate_melody(
            scale=piece.scale,
            progression=piece.progression,
            bars_per_chord=piece.bars_per_chord,
            tempo_bpm=piece.tempo_bpm,
            seed=seed,
            chord_floors=[_melody_floor(v, tuning) for v in voicings],
        )
    )
    return Arrangement(
        melody=melody,
        voicings=voicings,
        accompaniment=accompany(
            voicings,
            melody,
            bars_per_chord=piece.bars_per_chord,
            tempo_bpm=piece.tempo_bpm,
            style=style,
            tuning=tuning,
        ),
        melody_tab=_melody_tab(melody, tuning),
    )


def _humanized_tab(tab: Sequence[TabbedNote], seed: int) -> tuple[TabbedNote, ...]:
    """``tab`` with its notes micro-timed by :func:`humanize`, positions kept."""
    notes = humanize([t.note for t in tab], seed=seed)
    return tuple(dataclasses.replace(t, note=n) for t, n in zip(tab, notes, strict=True))


def _midi_notes(midi_path: Path) -> tuple[Note, ...]:
    """Every note of the MIDI file, ordered by onset then pitch."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sorted(
        (n for inst in pm.instruments for n in inst.notes), key=lambda n: (n.start, n.pitch)
    )
    return tuple(from_pretty_midi(n) for n in notes)


def compose(
    scale: Scale,
    progression: Sequence[ChordSymbol],
    *,
    bars_per_chord: int = 1,
    tempo_bpm: float = 100.0,
    style: Style = "fingerstyle",
    tuning: Tuning = STANDARD_EADGBE,
    seed: int | None = None,
    out_dir: Path,
) -> Composition:
    return compose_with_options(
        scale,
        progression,
        bars_per_chord=bars_per_chord,
        tempo_bpm=tempo_bpm,
        style=style,
        tuning=tuning,
        seed=seed,
        out_dir=out_dir,
        sound="soundfont",
    )


def _claim_folder(out_dir: Path, name: str) -> Path:
    """A new folder in ``out_dir``: ``name``, else ``name-2``, ``name-3``, ...
    ``mkdir`` creates it or fails, so two calls never get the same folder, in
    one process or several."""
    for k in range(1, MAX_FOLDER_CLAIMS + 1):
        folder = out_dir / (name if k == 1 else f"{name}-{k}")
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder
    raise CompositionError(f"{out_dir} already holds {MAX_FOLDER_CLAIMS} takes named {name}")


def _render_fingerstyle_wav(
    arrangement: Arrangement,
    wav_path: Path,
    piece: Piece,
    *,
    sound: Sound,
    tuning: Tuning,
    humanize_seed: int,
) -> None:
    """The fingerstyle WAV of ``arrangement``, its strokes micro-timed by
    :func:`humanize` (v5 spec 5.1): plucked from the humanized tab, or the
    soundfont from a temporary performance MIDI next to ``wav_path``,
    deleted after rendering."""
    if sound == "plucked":
        tabbed = [
            *_humanized_tab(arrangement.melody_tab, humanize_seed),
            *_humanized_tab(arrangement.accompaniment_tab, humanize_seed),
        ]
        render_plucked(tabbed, tuning, wav_path, seed=humanize_seed)
        return
    performance_path = wav_path.with_suffix(".performance.mid")
    build_midi(
        melody=humanize(arrangement.melody, seed=humanize_seed),
        voicings=arrangement.voicings,
        bars_per_chord=piece.bars_per_chord,
        tempo_bpm=piece.tempo_bpm,
        style="fingerstyle",
        out_path=performance_path,
        tuning=tuning,
        accompaniment=humanize(arrangement.accompaniment, seed=humanize_seed),
    )
    try:
        render_wav(performance_path, wav_path)
    finally:
        performance_path.unlink(missing_ok=True)


def _rank_by_audio(
    piece: Piece,
    *,
    tuning: Tuning,
    seed: int,
    candidates: int,
    sound: Sound,
    melody_proposer: MelodyProposer | None,
    melody_engine: MelodyEngine,
    melody_pick: MelodyPick,
) -> tuple[Arrangement, dict[str, float]]:
    """The fingerstyle candidate the audio re-rank keeps, and its ``CE`` and
    ``PQ``: the top ``RANK_AUDIO_TOP_K`` by symbolic score are rendered to
    temporary WAVs, removed once scored (v5 spec 5.4)."""
    from music_decoder.compose.ml import aesthetics

    scorer = aesthetics.load_scorer()  # fails before any work without the extra
    top = _ranked_candidates(
        piece,
        style="fingerstyle",
        tuning=tuning,
        seed=seed,
        candidates=candidates,
        melody_proposer=melody_proposer,
        melody_engine=melody_engine,
        melody_pick=melody_pick,
    )[:RANK_AUDIO_TOP_K]
    with tempfile.TemporaryDirectory(prefix="music-decoder-rank-") as tmp:
        wavs = [Path(tmp) / f"candidate-{i}.wav" for i in range(len(top))]
        for candidate, wav in zip(top, wavs, strict=True):
            _render_fingerstyle_wav(
                candidate, wav, piece, sound=sound, tuning=tuning, humanize_seed=seed
            )
        rows = scorer.score(wavs)
    rules_terms = engines.traits(melody_engine).score_terms == "rules"
    scale_s = aesthetics.SYMBOLIC_SCALE_RULES if rules_terms else aesthetics.SYMBOLIC_SCALE
    best = aesthetics.choose_by_audio(top, rows, symbolic_scale=scale_s)
    return top[best], {"CE": rows[best]["CE"], "PQ": rows[best]["PQ"]}


@dataclasses.dataclass(frozen=True)
class _Options:
    """The options of :func:`compose_with_options` once resolved: the defaults
    filled in, and the fingerstyle-only ones off for strum and arpeggio.
    ``seed`` is as given, ``None`` when one is to be drawn."""

    style: Style
    sound: Sound
    candidates: int
    rank_audio: bool
    melody_model: Literal["amt"] | None
    melody_engine: MelodyEngine
    melody_pick: MelodyPick
    tuning: Tuning
    out_dir: Path
    seed: int | None


def _resolve_options(
    *,
    style: Style,
    tuning: Tuning,
    seed: int | None,
    out_dir: Path,
    sound: Sound,
    rank_audio: bool,
    melody_model: Literal["amt"] | None,
    candidates: int | None,
    melody_engine: MelodyEngine,
    melody_pick: MelodyPick | None,
) -> _Options:
    """The options of :func:`compose_with_options` checked and resolved. The
    pick is checked against the engine asked for, before strum and arpeggio
    drop both, and the candidate default follows the pick they keep."""
    if melody_pick is None:
        melody_pick = engines.traits(melody_engine).default_pick
    _validate_pick(melody_pick, melody_engine, style)
    _validate_prior(melody_model is not None, melody_engine, style)
    fingerstyle = style == "fingerstyle"
    pick: MelodyPick = melody_pick if fingerstyle else "bands"
    if candidates is None:
        candidates = PHRASE_PICK_CANDIDATES if pick == "phrase" else DEFAULT_CANDIDATES
    _validate_candidates(candidates)
    return _Options(
        style=style,
        sound=sound,
        candidates=candidates,
        rank_audio=rank_audio and fingerstyle,
        melody_model=melody_model if fingerstyle else None,
        melody_engine=melody_engine if fingerstyle else "rules",
        melody_pick=pick,
        tuning=tuning,
        out_dir=out_dir,
        seed=seed,
    )


def _take_folder(piece: Piece, opts: _Options, phrase_hash: str | None) -> Path:
    """The take's new folder in ``opts.out_dir``, named by the time and a hash
    of everything that decides the take."""
    # The phrase pick enters the hash only when used, so default folders keep their names.
    phrase_tag = f"|{opts.melody_pick}|{phrase_hash}" if opts.melody_pick == "phrase" else ""
    payload_hash = hashlib.sha1(
        (
            f"{piece.scale}|{[c.to_label() for c in piece.progression]}|{piece.tempo_bpm}"
            f"|{opts.style}|{opts.seed}|{opts.melody_engine}|{opts.tuning.name}"
            f"|{opts.candidates}|{opts.sound}|{piece.bars_per_chord}"
            f"|{opts.rank_audio}|{opts.melody_model}{phrase_tag}"
        ).encode()
    ).hexdigest()[:8]
    ts = time.strftime("%Y%m%dT%H%M%S")
    return _claim_folder(opts.out_dir, f"{ts}-{payload_hash}")


def _render_wav(
    arrangement: Arrangement,
    piece: Piece,
    opts: _Options,
    midi_path: Path,
    wav_path: Path,
    *,
    humanize_seed: int,
) -> None:
    """The take's WAV: fingerstyle from its humanized performance; strum and
    arpeggio plucked from the notes of ``midi_path``, or ``midi_path`` itself
    through the soundfont."""
    if opts.style == "fingerstyle":
        _render_fingerstyle_wav(
            arrangement,
            wav_path,
            piece,
            sound=opts.sound,
            tuning=opts.tuning,
            humanize_seed=humanize_seed,
        )
    elif opts.sound == "plucked":
        tabbed = list(tab_for_midi_notes(_midi_notes(midi_path), opts.tuning))
        render_plucked(tabbed, opts.tuning, wav_path, seed=humanize_seed)
    else:
        render_wav(midi_path, wav_path)


def _ascii_tab(arrangement: Arrangement, piece: Piece, opts: _Options) -> str:
    """The take's tab: the one-guitar part for fingerstyle, else the melody
    over the chord shapes."""
    if opts.style == "fingerstyle":
        # One shape per bar, so each bar is named by its own chord.
        return render_fingerstyle_tab(
            [*arrangement.melody_tab, *arrangement.accompaniment_tab],
            arrangement.bar_voicings,
            tempo_bpm=piece.tempo_bpm,
            tuning=opts.tuning,
        )
    return render_composition_tab(
        arrangement.melody_tab,
        arrangement.voicings,
        bars_per_chord=piece.bars_per_chord,
        tempo_bpm=piece.tempo_bpm,
        tuning=opts.tuning,
    )


def _metadata(
    piece: Piece,
    opts: _Options,
    arrangement: Arrangement,
    *,
    seed_used: int,
    audio_scores: dict[str, float] | None,
    melody_model_seconds: float | None,
    phrase_hash: str | None,
) -> dict[str, Any]:
    """``Composition.metadata``, which the take manifest also records: its key
    order is the manifest's."""
    return {
        "scale": f"{piece.scale.tonic}:{piece.scale.mode}",
        "progression": [c.to_label() for c in piece.progression],
        "bars_per_chord": piece.bars_per_chord,
        "tempo_bpm": piece.tempo_bpm,
        "style": opts.style,
        "seed": opts.seed,
        "seed_used": seed_used,
        "tuning": opts.tuning.name,
        "composer_version": COMPOSER_VERSION,
        "sound": opts.sound,
        "candidates": arrangement.candidates,
        "chosen_candidate": arrangement.chosen_candidate,
        "score": arrangement.score,
        "final_fallback": arrangement.final_fallback,
        "identity_misses": (
            list(arrangement.identity_misses) if opts.style == "fingerstyle" else None
        ),
        "rank_audio": opts.rank_audio,
        "audio_scores": audio_scores,
        "melody_model": opts.melody_model,
        "melody_model_seconds": melody_model_seconds,
        "melody_engine": opts.melody_engine,
        "melody_pick": opts.melody_pick,
        "phrase_model": phrase_hash,
        # the tune statistics in use, shipped or MUSIC_DECODER_TUNE_STATS; not in the take hash
        "tune_stats": dict(load_tune_stats().source),
    }


def compose_with_options(
    scale: Scale,
    progression: Sequence[ChordSymbol],
    *,
    bars_per_chord: int = 1,
    tempo_bpm: float = 100.0,
    style: Style = "fingerstyle",
    tuning: Tuning = STANDARD_EADGBE,
    seed: int | None = None,
    out_dir: Path,
    sound: Sound = "soundfont",
    rank_audio: bool = False,
    melody_model: Literal["amt"] | None = None,
    candidates: int | None = None,
    melody_engine: MelodyEngine = "tune",
    melody_pick: MelodyPick | None = None,
) -> Composition:
    """compose() plus the choice of ``sound``, of the number of fingerstyle
    ``candidates`` and of the audio re-rank (v5 spec 5.4; strum and arpeggio
    ignore both).

    ``melody_engine`` picks the fingerstyle melody generator (v6 spec 5.3):
    ``"tune"`` (the default, and what compose() uses) builds it from the
    statistics of real tunes; ``"rules"`` is composer v5's, note for note;
    ``"imitation"``, ``"diffusion"`` and ``"rhythm-pitch"`` are experimental:
    they write 8-bar pieces only (else
    :class:`~music_decoder.errors.InvalidProgressionError`) and refuse
    ``melody_model`` (``ValueError``, before any model loads; engines spec
    6.5). Strum and arpeggio always use the rules engine.
    ``metadata["melody_engine"]`` records the engine that made the melody.

    ``melody_pick`` picks how the best fingerstyle candidate is chosen. With
    ``None`` (the default) it is ``"phrase"`` for the tune engine (composer
    version 8) and the experimental ones, and ``"bands"`` for the rules
    engine. ``"phrase"`` ranks by the phrase model's distance from real tunes
    (every engine but ``"rules"``, else ``ValueError``); ``"bands"`` is
    version 7's band distance. Strum and arpeggio ignore it. ``candidates``
    defaults to ``PHRASE_PICK_CANDIDATES`` (200) with the phrase pick, else
    12. ``metadata["melody_pick"]`` records the rule and
    ``metadata["phrase_model"]`` the weights hash (``None`` without the
    phrase model).

    ``metadata["seed_used"]`` is the seed the piece was made with: ``seed``,
    or the one drawn when ``seed`` is ``None``. Passing it back as ``seed``
    with the same other arguments rebuilds the same piece (MIDI, WAV and
    tab). ``metadata["identity_misses"]`` is ``None`` for strum and arpeggio,
    which do not count them.

    ``composition.mid`` and the tab are the on-grid part, whatever the sound.
    With ``sound="soundfont"`` the fingerstyle WAV is rendered from a
    temporary performance MIDI whose strokes are micro-timed by
    :func:`humanize` (v5 spec 5.1), deleted after rendering. With
    ``sound="plucked"`` the WAV comes from :func:`render_plucked`: for
    fingerstyle from the humanized tab, for strum and arpeggio from the notes
    of ``composition.mid`` on their lowest-fret strings.

    With ``rank_audio`` (fingerstyle only, needs the ``ml`` extra and the
    weights, else :class:`~music_decoder.compose.ml.MLUnavailableError`), the
    top ``RANK_AUDIO_TOP_K`` candidates by symbolic score are rendered with
    ``sound`` to temporary WAVs and scored by Audiobox Aesthetics; only the
    chosen one is written.

    With ``melody_model="amt"`` (fingerstyle only, needs the ``ml`` extra and
    the weights, else :class:`~music_decoder.compose.ml.MLUnavailableError`),
    the Anticipatory Music Transformer proposes one melody per piece over the
    thumb pattern, a soft pitch prior for every candidate (v5 spec 5.5). It
    proposes for the first ``AMT_MAX_SECONDS`` (40 s) of the piece at most;
    ``metadata["melody_model_seconds"]`` says how many seconds it covered
    (``None`` without the model).
    """
    # Every check of the options runs before any model loads; a melody engine's own
    # check of the piece runs when it writes the candidates.
    piece = _validated_piece(scale, progression, bars_per_chord, tempo_bpm)
    opts = _resolve_options(
        style=style,
        tuning=tuning,
        seed=seed,
        out_dir=out_dir,
        sound=sound,
        rank_audio=rank_audio,
        melody_model=melody_model,
        candidates=candidates,
        melody_engine=melody_engine,
        melody_pick=melody_pick,
    )
    phrase_hash: str | None = None
    if opts.melody_pick == "phrase":
        from music_decoder.compose import phrase_model

        phrase_hash = phrase_model.load_phrase_model().weights_hash  # fails before any work
    seed_used = _seed_used(opts.seed)
    proposer: MelodyProposer | None = None
    melody_model_seconds: float | None = None
    if opts.melody_model == "amt":
        from music_decoder.compose.ml import amt

        proposer = amt.load_proposer()  # fails before any work without the extra
        melody_model_seconds = amt.proposal_seconds(piece.n_bars * 4 * 60.0 / piece.tempo_bpm)
    audio_scores: dict[str, float] | None = None
    if opts.rank_audio:
        arrangement, audio_scores = _rank_by_audio(
            piece,
            tuning=opts.tuning,
            seed=seed_used,
            candidates=opts.candidates,
            sound=opts.sound,
            melody_proposer=proposer,
            melody_engine=opts.melody_engine,
            melody_pick=opts.melody_pick,
        )
    else:
        arrangement = _ranked_candidates(
            piece,
            style=opts.style,
            tuning=opts.tuning,
            seed=seed_used,
            candidates=opts.candidates,
            melody_proposer=proposer,
            melody_engine=opts.melody_engine,
            melody_pick=opts.melody_pick,
        )[0]

    work = _take_folder(piece, opts, phrase_hash)
    midi_path = work / MIDI_NAME
    build_midi(
        melody=arrangement.melody,
        voicings=arrangement.voicings,
        bars_per_chord=piece.bars_per_chord,
        tempo_bpm=piece.tempo_bpm,
        style=opts.style,
        out_path=midi_path,
        tuning=opts.tuning,
        accompaniment=arrangement.accompaniment if opts.style == "fingerstyle" else None,
    )
    wav_path = work / "composition.wav"
    _render_wav(arrangement, piece, opts, midi_path, wav_path, humanize_seed=seed_used)
    ascii_tab = _ascii_tab(arrangement, piece, opts)
    metadata = _metadata(
        piece,
        opts,
        arrangement,
        seed_used=seed_used,
        audio_scores=audio_scores,
        melody_model_seconds=melody_model_seconds,
        phrase_hash=phrase_hash,
    )
    (work / MANIFEST_NAME).write_text(
        json.dumps({"manifest_version": MANIFEST_VERSION, **metadata}, indent=2)
    )
    return Composition(
        midi_path=midi_path,
        wav_path=wav_path,
        ascii_tab=ascii_tab,
        melody_notes=arrangement.melody,
        chord_voicings=arrangement.voicings,
        metadata=metadata,
    )
