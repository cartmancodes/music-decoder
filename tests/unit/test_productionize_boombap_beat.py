"""The boom-bap beat as data: its drum hits and its bass plan."""

from dataclasses import replace
from itertools import product
from typing import get_args

import pytest

from music_decoder.compose.api import arrange
from music_decoder.compose.arrangement import build_midi
from music_decoder.compose.harmony import chord_scale_pcs
from music_decoder.productionize.boombap_beat import (
    bass_notes,
    boombap_hits,
    fold_bass,
    walk_into,
)
from music_decoder.productionize.config import (
    BoomBapBeatConfig,
    PopRapConfig,
    PopRapFormConfig,
    TrapDrumsConfig,
)
from music_decoder.productionize.poprap import poprap_song
from music_decoder.productionize.verse import fold_up
from music_decoder.types import VALID_TONICS, ChordQuality, ChordSymbol, Scale

BEAT = BoomBapBeatConfig()
DRUMS = TrapDrumsConfig()
FORM = PopRapFormConfig(intro_bars=4, intro_hats_from_bar=2, section_target_bars=8, outro_bars=1)
CFG = replace(PopRapConfig(), form=FORM)


def _song(tmp_path, chords=("Am", "F", "C", "G"), bars_per_chord=2, tempo=88.0):
    progression = [ChordSymbol.parse(c) for c in chords]
    arr = arrange(
        Scale("A", "minor"), progression, bars_per_chord=bars_per_chord, tempo_bpm=tempo, seed=7
    )
    midi = tmp_path / "composition.mid"
    build_midi(
        melody=arr.melody,
        voicings=arr.voicings,
        bars_per_chord=bars_per_chord,
        tempo_bpm=tempo,
        style="fingerstyle",
        accompaniment=arr.accompaniment,
        out_path=midi,
    )
    return poprap_song(midi, cfg=CFG, progression=progression, scale=Scale("A", "minor"), key="Am")


@pytest.fixture(scope="module")
def song(tmp_path_factory):
    return _song(tmp_path_factory.mktemp("boombap_beat"))


def _section(song, name):
    return next(s for s in song.sections if s.name == name)


def _bar_hits(song, hits, section, b, kind=None):
    """{kind: [16th steps]} of the hits in bar ``b`` of ``section``."""
    g = song.grid
    t0 = (section.start_bar + b) * g.bar_s
    out: dict[str, list[int]] = {}
    for h in hits:
        if t0 - 1e-9 <= h.time_s < t0 + g.bar_s - 1e-9 and h.kind != "riser":
            out.setdefault(h.kind, []).append(round((h.time_s - t0) / g.step_s))
    return out if kind is None else out.get(kind, [])


def _bar_bass(song, notes, section, b):
    g = song.grid
    t0 = (section.start_bar + b) * g.bar_s
    return [
        (round((n.start_s - t0) / g.step_s), n)
        for n in notes
        if t0 - 1e-9 <= n.start_s < t0 + g.bar_s - 1e-9
    ]


def test_drum_bar_plays_kick_0_7_8_snare_4_12_hats_2_6_10_14(song):
    hits = boombap_hits(song, BEAT, DRUMS, riser_bars=2)
    hook = _section(song, "Hook 1")
    for b in range(hook.bars):
        bar = _bar_hits(song, hits, hook, b)
        assert bar["kick"] == [0, 7, 8]
        assert bar["clap"] == [4, 12]
        assert bar["hat"] == [2, 6, 10, 14]
    assert [h.time_s for h in hits] == sorted(h.time_s for h in hits)


def test_no_ghosts_rolls_or_open_hats(song):
    hits = boombap_hits(song, BEAT, DRUMS, riser_bars=2)
    assert not [h for h in hits if h.kind == "open_hat"]
    assert {h.velocity for h in hits if h.kind == "clap"} == {0.8}
    verse = _section(song, "Verse")
    assert verse.rolls
    for b in range(verse.bars - 1):
        assert _bar_hits(song, hits, verse, b, "hat") == [2, 6, 10, 14]
    drum_bar_hats = {
        h.velocity for h in hits if h.kind == "hat" and h.time_s >= 4 * song.grid.bar_s
    }
    assert drum_bar_hats == {0.07}
    assert {h.pan for h in hits if h.kind == "hat"} == {DRUMS.hat_pan}


def test_intro_has_8th_hats_from_bar_2_and_no_kick_or_snare(song):
    hits = boombap_hits(song, BEAT, DRUMS, riser_bars=2)
    intro = _section(song, "Intro")
    assert intro.bars == 4
    for b in range(4):
        bar = _bar_hits(song, hits, intro, b)
        assert "kick" not in bar and "clap" not in bar
        assert bar.get("hat", []) == ([] if b < 2 else list(range(0, 16, 2)))
    intro_hats = [h for h in hits if h.kind == "hat" and h.time_s < 4 * song.grid.bar_s]
    assert {h.velocity for h in intro_hats} == {0.3}


def test_verse_break_bar_and_outro_are_silent(song):
    hits = boombap_hits(song, BEAT, DRUMS, riser_bars=2)
    notes = bass_notes(song, BEAT)
    verse, outro = _section(song, "Verse"), _section(song, "Outro")
    assert _bar_hits(song, hits, verse, verse.bars - 1) == {}
    assert _bar_bass(song, notes, verse, verse.bars - 1) == []
    for b in range(outro.bars):
        assert _bar_hits(song, hits, outro, b) == {}
        assert _bar_bass(song, notes, outro, b) == []


def test_crash_on_first_bar_of_crash_sections_and_one_riser(song):
    hits = boombap_hits(song, BEAT, DRUMS, riser_bars=2)
    bar_s = song.grid.bar_s
    crashes = [h for h in hits if h.kind == "crash"]
    assert [h.time_s for h in crashes] == [s.start_bar * bar_s for s in song.sections if s.crash]
    assert {h.velocity for h in crashes} == {1.0}
    assert {h.pan for h in crashes} == {DRUMS.crash_pan}
    risers = [h for h in hits if h.kind == "riser"]
    assert len(risers) == 1
    assert risers[0].time_s == pytest.approx(2 * bar_s)
    assert risers[0].length_s == pytest.approx(2 * bar_s)
    assert risers[0].velocity == DRUMS.riser_gain


def _is_drum_bar(section, b):
    return section.drums == "full" or (section.drums == "drop" and b != section.bars - 1)


def test_bass_root_on_steps_0_to_3_in_every_drum_and_intro_bar(song):
    notes = bass_notes(song, BEAT)
    step = song.grid.step_s
    for section in song.sections:
        for b in range(section.bars):
            at_one = [n for s, n in _bar_bass(song, notes, section, b) if s == 0]
            if not (_is_drum_bar(section, b) or section.role == "intro"):
                assert at_one == []
                continue
            (n,) = at_one
            assert n.pitch == fold_bass(song.parts.bar_roots[song.pass_bar(b)], 31)
            assert 31 <= n.pitch <= 42
            assert n.length_s == pytest.approx(4 * step)
            assert n.gain == (0.8 if section.role == "intro" else 1.0)
            assert n.from_pitch is None


def _next_is_drum_bar(song, section, b):
    bars = [(s, i) for s in song.sections for i in range(s.bars)]
    k = bars.index((section, b))
    return k + 1 < len(bars) and _is_drum_bar(*bars[k + 1])


def _next_root(song, section, b):
    bars = [(s, i) for s in song.sections for i in range(s.bars)]
    _, nb = bars[bars.index((section, b)) + 1]
    return nb, fold_bass(song.parts.bar_roots[song.pass_bar(nb)], 31)


def test_pickup_on_14_when_b_mod_4_is_1_or_3(song):
    notes = bass_notes(song, BEAT)
    step = song.grid.step_s
    seen = 0
    for section in song.sections:
        for b in range(section.bars):
            late = [(s, n) for s, n in _bar_bass(song, notes, section, b) if s != 0]
            has_bass = _is_drum_bar(section, b) or section.role == "intro"
            if b % 4 in (1, 3) and has_bass and _next_is_drum_bar(song, section, b):
                _, root = _next_root(song, section, b)
                assert [s for s, _ in late] == [14]
                assert late[0][1].pitch == root
                assert late[0][1].length_s == pytest.approx(2 * step)
                assert late[0][1].gain == 1.0
                seen += 1
            elif b % 4 != 2:
                assert late == []
    assert seen == 11  # intro bar 3; bars 1, 3, 5, 7 of hook 1; 1, 3, 5 of the verse and hook 2


def test_walk_on_12_and_14_when_b_mod_4_is_2(song):
    notes = bass_notes(song, BEAT)
    seen = 0
    for section in song.sections:
        for b in range(section.bars):
            if b % 4 != 2:
                continue
            late = [(s, n) for s, n in _bar_bass(song, notes, section, b) if s != 0]
            if not _next_is_drum_bar(song, section, b):
                assert late == []
                continue
            nb, root = _next_root(song, section, b)
            far, near = walk_into(root, song.parts.harmonies[song.pass_bar(nb)].scale)
            assert [(s, n.pitch) for s, n in late] == [(12, far), (14, near)]
            assert late[0][1].from_pitch is None and late[1][1].from_pitch == far
            seen += 1
    assert seen == 5  # bars 2 and 6 of each hook, bar 2 of the verse (bar 6 leads to the break)


def test_no_pickup_or_walk_into_a_bar_without_drums(song):
    notes = bass_notes(song, BEAT)
    verse, hook2 = _section(song, "Verse"), _section(song, "Hook 2")
    assert (verse.bars - 2) % 4 == 2  # a walk bar, but the break bar follows
    assert [s for s, _ in _bar_bass(song, notes, verse, verse.bars - 2)] == [0]
    assert (hook2.bars - 1) % 4 == 3  # a pickup bar, but the outro follows
    assert [s for s, _ in _bar_bass(song, notes, hook2, hook2.bars - 1)] == [0]


def test_walk_into_uses_the_given_scale():
    phrygian = frozenset({11, 0, 2, 4, 6, 7, 9})
    assert walk_into(35, phrygian) == (40, 36)  # E, C into B, as the reference plays it
    assert walk_into(35, frozenset({11, 1, 3, 4, 6, 8, 10})) == (40, 37)
    assert walk_into(35, frozenset({11, 0, 2, 6, 7, 9})) == (42, 36)


def test_fold_bass():
    assert [fold_bass(p, 31) for p in (31, 42, 43, 30, 59)] == [31, 42, 31, 42, 35]
    assert fold_bass is fold_up


def test_bass_plan_counts_bars_in_the_section_with_a_2_bar_pass(tmp_path):
    song = _song(tmp_path, chords=("Am", "F"), bars_per_chord=1)
    assert song.parts.n_bars == 2
    notes = bass_notes(song, BEAT)
    hook = _section(song, "Hook 1")
    assert hook.bars == 8
    for b in (2, 6):
        late = [(s, n) for s, n in _bar_bass(song, notes, hook, b) if s != 0]
        nb = b + 1
        root = fold_bass(song.parts.bar_roots[song.pass_bar(nb)], 31)
        far, near = walk_into(root, song.parts.harmonies[song.pass_bar(nb)].scale)
        assert [(s, n.pitch) for s, n in late] == [(12, far), (14, near)]


# ---- The walk stays in the destination bar's pool ------------------------------

ALL_CHORDS = [
    (Scale(tonic, mode), ChordSymbol(root, quality))
    for tonic, mode, root, quality in product(
        VALID_TONICS, ("major", "minor"), VALID_TONICS, get_args(ChordQuality)
    )
]


def _root_and_pool(scale, chord):
    return fold_bass(VALID_TONICS.index(chord.root), 31), chord_scale_pcs(scale, chord)


def test_walk_stays_in_the_pool_for_every_key_and_chord():
    assert len(ALL_CHORDS) == 2304
    misses = []
    for scale, chord in ALL_CHORDS:
        root, pool = _root_and_pool(scale, chord)
        walk = walk_into(root, pool)
        if walk is None or any(p % 12 not in pool for p in walk):
            misses.append((scale, chord, walk))
    assert misses == []


def test_walk_is_unchanged_wherever_it_already_fitted():
    fitted = 0
    for scale, chord in ALL_CHORDS:
        root, pool = _root_and_pool(scale, chord)
        # The rule before 2026-12-01, which did not check its second choices.
        far = root + 5 if (root + 5) % 12 in pool else root + 7
        near = root + 1 if (root + 1) % 12 in pool else root + 2
        if far % 12 in pool and near % 12 in pool:
            fitted += 1
            assert walk_into(root, pool) == (far, near), (scale, chord)
    assert fitted == 2304 - 456


def test_walk_into_g_sharp_aug_in_a_minor():
    pool = chord_scale_pcs(Scale("A", "minor"), ChordSymbol("G#", "aug"))
    assert walk_into(32, pool) == (36, 35)  # C, B into G#; it was D#, A#


@pytest.mark.parametrize(
    ("pool", "want"),
    [
        ({0, 5, 7, 4, 6, 3, 1, 2}, (41, 37)),
        ({0, 7, 4, 6, 3, 2}, (43, 38)),
        ({0, 4, 6, 3}, (40, 39)),
        ({0, 6, 3, 1}, (42, 37)),
        ({0, 3, 1}, (39, 37)),
    ],
)
def test_walk_into_tries_each_interval_in_order(pool, want):
    assert walk_into(36, frozenset(pool)) == want


@pytest.mark.parametrize("pool", [{0}, {0, 5}, {0, 1}, {0, 8, 9, 10, 11}])
def test_walk_into_without_an_approach_note_is_none(pool):
    assert walk_into(36, frozenset(pool)) is None


def test_bass_plays_the_pickup_when_no_walk_fits(song):
    """Pools inferred without a scale can lack an approach note."""
    bare = tuple(replace(h, scale=frozenset({h.root})) for h in song.parts.harmonies)
    stuck = replace(song, parts=replace(song.parts, harmonies=bare))
    notes, before = bass_notes(stuck, BEAT), bass_notes(song, BEAT)
    step = song.grid.step_s
    seen = 0
    for section in song.sections:
        for b in range(section.bars):
            got = _bar_bass(stuck, notes, section, b)
            if b % 4 != 2 or not _next_is_drum_bar(song, section, b):
                assert got == _bar_bass(song, before, section, b)
                continue
            _, root = _next_root(song, section, b)
            ((at, note),) = [(s, n) for s, n in got if s != 0]
            assert (at, note.pitch, note.gain, note.from_pitch) == (14, root, 1.0, None)
            assert note.length_s == pytest.approx(2 * step)
            seen += 1
    assert seen == 5
