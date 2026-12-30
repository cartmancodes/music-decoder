"""The tune and rules adapters call their generators as the composer always has."""

from music_decoder.compose import engines
from music_decoder.compose.engines import MelodyRequest
from music_decoder.compose.melody import generate_melody
from music_decoder.compose.model import Piece
from music_decoder.compose.tune import generate_tune
from music_decoder.types import ChordSymbol, Note, Scale

P = Piece(
    scale=Scale.parse("C:major"),
    progression=tuple(ChordSymbol.parse(c) for c in ("C", "G", "Am", "F")),
    bars_per_chord=2,
    tempo_bpm=100.0,
)
ALLOWED = tuple(frozenset(range(55, 73)) for _ in range(P.n_bars))
REQUEST = MelodyRequest(piece=P, allowed=ALLOWED, center=64)
PRIOR = tuple(
    Note(start_s=0.6 * i, end_s=0.6 * i + 0.5, pitch=60 + 2 * i, velocity=80, confidence=1.0)
    for i in range(8)
)


def _tune(seed: int, prior: tuple[Note, ...] | None = None) -> tuple[Note, ...]:
    return tuple(
        generate_tune(
            scale=P.scale,
            progression=P.progression,
            bars_per_chord=2,
            tempo_bpm=100.0,
            seed=seed,
            tessitura_center=64,
            allowed_pitches=list(ALLOWED),
            final_whole_note=True,
            pitch_prior=prior,
        )
    )


def _rules(seed: int, prior: tuple[Note, ...] | None = None) -> tuple[Note, ...]:
    return tuple(
        generate_melody(
            scale=P.scale,
            progression=P.progression,
            bars_per_chord=2,
            tempo_bpm=100.0,
            seed=seed,
            tessitura_center=64,
            allowed_pitches=list(ALLOWED),
            final_whole_note=True,
            phrase_shaping=True,
            pitch_prior=prior,
        )
    )


def test_tune_engine_is_generate_tune_per_seed():
    got = engines.engine("tune").write(REQUEST, [3, 11])
    assert got == [_tune(3), _tune(11)]
    assert got[0] != got[1]


def test_rules_engine_is_generate_melody_per_seed():
    got = engines.engine("rules").write(REQUEST, [3, 11])
    assert got == [_rules(3), _rules(11)]
    assert got[0] != got[1]


def test_engines_pass_the_pitch_prior_on():
    request = MelodyRequest(piece=P, allowed=ALLOWED, center=64, pitch_prior=PRIOR)
    tune = engines.engine("tune").write(request, [6])
    rules = engines.engine("rules").write(request, [6])
    assert tune == [_tune(6, PRIOR)]
    assert rules == [_rules(6, PRIOR)]
    # the prior is not ignored: it moves each engine's melody
    assert tune != [_tune(6)]
    assert rules != [_rules(6)]


def test_check_accepts_any_piece():
    assert engines.engine("tune").check(REQUEST) is None
    assert engines.engine("rules").check(REQUEST) is None
