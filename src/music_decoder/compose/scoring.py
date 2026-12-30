"""The symbolic score that picks the best of N fingerstyle candidates (v5 spec 5.4).

:func:`score_arrangement` is a weighted sum of normalised terms, each one of
the musicality metrics in :mod:`music_decoder.compose.metrics`. A term whose
metric is ``None`` (nothing to count) contributes its neutral value instead.
The weights are pinned here, so a seed always picks the same candidate:

======  ==========================================================  =======
Weight  Term                                                        Neutral
======  ==========================================================  =======
+3.0    P3: share of bars whose accompaniment meets ``bar_identity``
+1.0    A2: ``melody_above_accompaniment_ratio``                    1
+2.0    M1: ``strong_beat_chord_tone_ratio``                        1
+1.0    M2: ``step_ratio``                                          0.5
+1.0    ``min(ioi_entropy / 2, 1)``
-1.5    M3: ``repeat_ratio``                                        0
+1.0    M5: recovered / leaps from ``leap_recovery_counts``         1
+1.0    M11b: ``motif_contour_match``                               0.5
+1.0    hook: ``hook_restatements``                                 0.5
+1.0    peak: ``peak_uniqueness``                                   0.5
+1.0    ``max(contour_arch, 0)``                                    0
+1.0    ``min(ambitus / 14, 1)``
-0.5    ``shape_moves``                                             0
-3.0    1 if ``final_fallback``
======  ==========================================================  =======

The plan pinned the rhythm and range weights at +0.5. On the best-of-12
harness that let validation A3.fingerstyle rise to 0.0771, over the
``test_relative_clash_reduction`` limit of 0.0769 (0.7 x baseline 0.1098);
both are raised to +1.0, which keeps every musicality gate, and the F.M6
targets with more room than the single candidate had (the plan lets this
feature tune its own weights when a gate fails).

That table is the score of the ``"rules"`` melody engine. For the engines
whose ``score_terms`` trait is ``"bands"`` (the v6 ``"tune"`` engine, v6 spec
5.4, and the experimental engines) the melody terms (M1, M2, rhythm, M3, M5,
M11b, hook, peak, arch, range) are replaced by
``-W_CORPUS x band_distance(tune_features(melody), bands[mode])``, the
melody's distance from the 25-75% bands of real melodies in the scale's
mode, or with ``melody_pick="phrase"`` by ``-W_PHRASE x`` its phrase
distance; the identity, melody-above, shape-move and fallback terms are kept.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, get_args

import numpy as np

from music_decoder.compose import engines, metrics
from music_decoder.compose.model import Arrangement, Piece
from music_decoder.compose.model import MelodyEngine as MelodyEngine
from music_decoder.compose.model import MelodyPick as MelodyPick
from music_decoder.compose.tune_metrics import (
    WINDOW_BARS,
    band_distance,
    tune_features,
    window_starts,
)
from music_decoder.compose.tune_stats import load_tune_stats
from music_decoder.types import ChordSymbol, Note, Scale, Tuning

if TYPE_CHECKING:
    from music_decoder.compose.phrase_model import PhraseModel

W_IDENTITY = 3.0
W_ABOVE = 1.0
W_CHORD_TONES = 2.0
W_STEPS = 1.0
W_RHYTHM = 1.0
W_REPEATS = -1.5
W_RECOVERY = 1.0
W_MOTIF = 1.0
W_HOOK = 1.0
W_PEAK = 1.0
W_ARCH = 1.0
W_AMBITUS = 1.0
W_SHAPE_MOVES = -0.5
W_FALLBACK = -3.0
W_CORPUS = 2.0  # tune engine: the score falls by W_CORPUS per band width outside the bands
W_PHRASE = (
    2.0  # --melody-pick phrase: the score falls by W_PHRASE per IQR from real tunes' surprise
)
PHRASE_OUT_OF_RANGE = 10.0  # the phrase distance of a melody the model cannot read

RHYTHM_FULL_BITS = 2.0  # IOI entropy earning the whole rhythm term
AMBITUS_FULL_SEMITONES = 14  # ambitus earning the whole range term


_Term = tuple[float, float]  # (weight, value)


def _or(value: float | None, neutral: float) -> float:
    return neutral if value is None else value


def candidate_seeds(seed: int, n: int) -> tuple[int, ...]:
    """The seeds of candidates k = 0..n-1: ``seed`` itself for k = 0, then a
    :class:`numpy.random.SeedSequence` of ``(seed, k)``. Independent of
    ``PYTHONHASHSEED``."""
    return tuple(
        seed if k == 0 else int(np.random.SeedSequence([seed, k]).generate_state(1)[0])
        for k in range(n)
    )


def validate_pick(melody_pick: str, melody_engine: str | None, *, quote: str = '"') -> None:
    """``ValueError`` unless ``melody_pick`` is a pick that ``melody_engine``'s
    melodies can be ranked by; with ``melody_engine=None`` (nothing is ranked)
    only the pick's name is checked. ``quote`` quotes the names in the message
    of an engine the phrase pick cannot rank."""
    if melody_pick not in get_args(MelodyPick):
        raise ValueError(f"melody_pick must be 'bands' or 'phrase', got {melody_pick!r}")
    if melody_engine is None or melody_pick != "phrase":
        return
    phrase_engines = engines.names_with(lambda t: t.phrase_pick)
    if melody_engine not in phrase_engines:
        names = engines.quoted(phrase_engines, quote=quote)
        raise ValueError(f"melody_pick={quote}phrase{quote} needs melody_engine={names}")


def score_arrangement(
    arr: Arrangement,
    progression: Sequence[ChordSymbol],
    *,
    bars_per_chord: int,
    tempo_bpm: float,
    tuning: Tuning,
    scale: Scale | None = None,
    melody_engine: MelodyEngine = "rules",
    melody_pick: MelodyPick = "bands",
    phrase_dist: float | None = None,
) -> float:
    """The symbolic score of a fingerstyle arrangement (higher is better).

    ``melody_engine``'s ``score_terms`` trait picks the melody terms: v5's
    for ``"rules"``, the distance from real melodies' bands for ``"bands"``
    (the tune engine's and the experimental engines'), which needs ``scale``
    (``ValueError`` without it). With ``melody_pick="phrase"`` (every engine
    but ``"rules"``) the band term is replaced by ``-W_PHRASE x``
    :func:`phrase_distance`; a caller that has it already (from
    :func:`phrase_distances`) passes it as ``phrase_dist``.
    """
    validate_pick(melody_pick, melody_engine)
    return score_checked(
        arr,
        progression,
        bars_per_chord=bars_per_chord,
        tempo_bpm=tempo_bpm,
        tuning=tuning,
        scale=scale,
        melody_engine=melody_engine,
        melody_pick=melody_pick,
        phrase_dist=phrase_dist,
    )


def score_checked(
    arr: Arrangement,
    progression: Sequence[ChordSymbol],
    *,
    bars_per_chord: int,
    tempo_bpm: float,
    tuning: Tuning,
    scale: Scale | None,
    melody_engine: MelodyEngine,
    melody_pick: MelodyPick,
    phrase_dist: float | None,
) -> float:
    """:func:`score_arrangement` of a pick its caller has checked with
    :func:`validate_pick` once for all its candidates."""
    # Membership, not engines.traits(melody_engine): an unknown name stays on the rules path.
    if melody_engine in engines.names_with(lambda t: t.score_terms == "bands"):
        if scale is None:
            raise ValueError(f'score_arrangement(melody_engine="{melody_engine}") needs the scale')
        piece = Piece(scale, tuple(progression), bars_per_chord, tempo_bpm)
        return _tune_score(arr, piece, tuning, melody_pick, phrase_dist)
    melody = arr.melody
    n_bars = len(progression) * bars_per_chord
    leaps, recovered = metrics.leap_recovery_counts(melody)
    m1 = metrics.strong_beat_chord_tone_ratio(melody, progression, bars_per_chord, tempo_bpm)
    # After the melody terms, so an empty progression fails where it always has.
    identity, above, shape_moves, fallback = _part_terms(
        arr, progression, bars_per_chord, tempo_bpm, tuning
    )
    terms = (
        identity,
        above,
        (W_CHORD_TONES, _or(m1, 1.0)),
        (W_STEPS, _or(metrics.step_ratio(melody), 0.5)),
        (W_RHYTHM, min(metrics.ioi_entropy(melody, tempo_bpm) / RHYTHM_FULL_BITS, 1.0)),
        (W_REPEATS, _or(metrics.repeat_ratio(melody), 0.0)),
        (W_RECOVERY, recovered / leaps if leaps else 1.0),
        (W_MOTIF, _or(metrics.motif_contour_match(melody, tempo_bpm, n_bars), 0.5)),
        (W_HOOK, _or(metrics.hook_restatements(melody, tempo_bpm, n_bars), 0.5)),
        (W_PEAK, _or(metrics.peak_uniqueness(melody, tempo_bpm, n_bars), 0.5)),
        (W_ARCH, max(_or(metrics.contour_arch(melody, tempo_bpm, n_bars), 0.0), 0.0)),
        (W_AMBITUS, min(metrics.ambitus(melody) / AMBITUS_FULL_SEMITONES, 1.0)),
        shape_moves,
        fallback,
    )
    return float(sum(weight * value for weight, value in terms))


def _part_terms(
    arr: Arrangement,
    progression: Sequence[ChordSymbol],
    bars_per_chord: int,
    tempo_bpm: float,
    tuning: Tuning,
) -> tuple[_Term, _Term, _Term, _Term]:
    """The terms both engines' scores share: identity, melody above, shape
    moves and final fallback. Each engine adds them in its own order, which
    the float sum keeps."""
    identity = metrics.bar_identity(arr.accompaniment, progression, bars_per_chord, tempo_bpm)
    above = metrics.melody_above_accompaniment_ratio(arr.melody, arr.accompaniment)
    return (
        (W_IDENTITY, sum(identity) / len(identity)),
        (W_ABOVE, _or(above, 1.0)),
        (W_SHAPE_MOVES, _or(metrics.shape_moves(arr.bar_voicings, tuning), 0.0)),
        (W_FALLBACK, float(arr.final_fallback)),
    )


def _tune_score(
    arr: Arrangement,
    piece: Piece,
    tuning: Tuning,
    melody_pick: MelodyPick = "bands",
    phrase_dist: float | None = None,
) -> float:
    """The score of an engine with band terms (the ``"tune"`` engine and the
    experimental engines): v5's part terms minus ``W_CORPUS`` times
    the melody's band distance (v6 spec 5.4), or minus ``W_PHRASE`` times its
    phrase distance with ``melody_pick="phrase"``."""
    if melody_pick == "phrase":
        if phrase_dist is None:
            phrase_dist = phrase_distance(
                arr.melody,
                scale=piece.scale,
                progression=piece.progression,
                bars_per_chord=piece.bars_per_chord,
                tempo_bpm=piece.tempo_bpm,
            )
        melody_term = (-W_PHRASE, phrase_dist)
    else:
        features = tune_features(
            arr.melody, piece.scale, piece.progression, piece.bars_per_chord, piece.tempo_bpm
        )
        bands = load_tune_stats().bands[piece.scale.mode]
        melody_term = (-W_CORPUS, band_distance(features, bands))
    # After the melody term, so an empty progression fails where it always has.
    part = _part_terms(arr, piece.progression, piece.bars_per_chord, piece.tempo_bpm, tuning)
    terms = (*part, melody_term)
    return float(sum(weight * value for weight, value in terms))


def phrase_surprises(
    melodies: Sequence[Sequence[Note]],
    piece: Piece,
    *,
    model: PhraseModel | None = None,
) -> list[float | None]:
    """:func:`phrase_surprise` of each melody, the model run once over all windows."""
    from music_decoder.compose import phrase_model
    from music_decoder.compose.phrase_tokens import SLOTS_PER_BAR, Encoded, encode_piece

    m = model or phrase_model.load_phrase_model()
    n_bars = piece.n_bars
    spans = [(b0, min(b0 + WINDOW_BARS, n_bars)) for b0 in window_starts(n_bars, tail=True)]
    windows: list[Encoded] = []
    readable: list[bool] = []
    for melody in melodies:
        enc = None
        if melody:
            enc = encode_piece(
                melody,
                scale=piece.scale,
                progression=piece.progression,
                bars_per_chord=piece.bars_per_chord,
                tempo_bpm=piece.tempo_bpm,
                middle=int(np.median([n.pitch for n in melody])),
                pitch_lo=m.meta.pitch_lo,
                pitch_hi=m.meta.pitch_hi,
            )
        readable.append(enc is not None and not enc.out_of_range_bars)
        if readable[-1]:
            assert enc is not None
            windows.extend(enc.slots(b0 * SLOTS_PER_BAR, b1 * SLOTS_PER_BAR) for b0, b1 in spans)
    bits = iter(m.slot_bits_many(windows))
    out: list[float | None] = []
    for ok in readable:
        if not ok:
            out.append(None)
            continue
        values = []
        for b0, b1 in spans:
            bars = next(bits).reshape(b1 - b0, SLOTS_PER_BAR).sum(1)
            if b1 == n_bars and len(bars) > 1:
                bars = bars[:-1]
            values.append(float(bars.mean()))
        out.append(float(np.mean(values)))
    return out


def phrase_surprise(
    melody: Sequence[Note],
    *,
    scale: Scale,
    progression: Sequence[ChordSymbol],
    bars_per_chord: int,
    tempo_bpm: float,
    model: PhraseModel | None = None,
) -> float | None:
    """S: the phrase model's mean bits per bar over cold 8-bar windows, the
    final whole-note bar left out; ``None`` when a note is outside the model's
    pitch range (or there are no notes). The pitch anchor is the tonic at or
    below the melody's median pitch."""
    from music_decoder.compose import phrase_model

    # The model loads before the progression is read, so a missing model is the error reported.
    m = model or phrase_model.load_phrase_model()
    return phrase_surprises(
        [melody],
        Piece(scale, tuple(progression), bars_per_chord, tempo_bpm),
        model=m,
    )[0]


def phrase_distances(
    melodies: Sequence[Sequence[Note]],
    *,
    scale: Scale,
    progression: Sequence[ChordSymbol],
    bars_per_chord: int,
    tempo_bpm: float,
    model: PhraseModel | None = None,
) -> list[float]:
    """:func:`phrase_distance` of each melody, the model run once over all windows."""
    from music_decoder.compose import phrase_model

    m = model or phrase_model.load_phrase_model()
    median, iqr = m.meta.surprise[scale.mode]
    surprises = phrase_surprises(
        melodies,
        Piece(scale, tuple(progression), bars_per_chord, tempo_bpm),
        model=m,
    )
    return [PHRASE_OUT_OF_RANGE if s is None else abs(s - median) / iqr for s in surprises]


def phrase_distance(
    melody: Sequence[Note],
    *,
    scale: Scale,
    progression: Sequence[ChordSymbol],
    bars_per_chord: int,
    tempo_bpm: float,
    model: PhraseModel | None = None,
) -> float:
    """``|S - median| / IQR`` against held-out real tunes of the scale's mode,
    or ``PHRASE_OUT_OF_RANGE`` when :func:`phrase_surprise` is ``None``."""
    return phrase_distances(
        [melody],
        scale=scale,
        progression=progression,
        bars_per_chord=bars_per_chord,
        tempo_bpm=tempo_bpm,
        model=model,
    )[0]
