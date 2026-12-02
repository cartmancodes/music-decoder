from collections import Counter
from dataclasses import replace

import pretty_midi
import pytest

from music_decoder.compose.api import arrange
from music_decoder.compose.arrangement import build_midi
from music_decoder.compose.harmony import essential_pcs
from music_decoder.productionize.config import (
    HISAAB_GRID,
    ComposerArrangeConfig,
    PianoConfig,
    SectionSpec,
)
from music_decoder.productionize.instruments.piano import nearest_sample
from music_decoder.productionize.song import (
    NoteEvent,
    ProductionError,
    Song,
    composition_kwargs,
    hisaab_song,
    manifest_kwargs,
    read_composer_parts,
    read_note_file,
    song_from_composition,
    song_from_midi,
)
from music_decoder.productionize.take import TakeInfo, read_take
from music_decoder.types import VALID_TONICS, ChordSymbol, Composition, Scale

PROGRESSION = [ChordSymbol.parse(c) for c in ("Am", "F", "C", "G")]


@pytest.fixture
def composer_midi(tmp_path):
    arr = arrange(Scale("A", "minor"), PROGRESSION, tempo_bpm=92.0, style="fingerstyle", seed=7)
    return build_midi(
        melody=arr.melody,
        voicings=arr.voicings,
        bars_per_chord=1,
        tempo_bpm=92.0,
        style="fingerstyle",
        accompaniment=arr.accompaniment,
        out_path=tmp_path / "composition.mid",
    )


def _section(song: Song, index: int, notes) -> list[NoteEvent]:
    start, end = song.grid.time(index), song.grid.time(index + 1)
    snap = song.grid.bar_s / 64
    return [n for n in notes if start - snap <= n.start_s < end - snap]


# ---- The reference song ----------------------------------------------------


def test_the_reference_song_has_its_own_module():
    from music_decoder import productionize
    from music_decoder.productionize import hisaab, song

    assert song.hisaab_song is hisaab.hisaab_song
    assert productionize.hisaab_song is hisaab.hisaab_song


def test_hisaab_has_the_documented_note_counts():
    song = hisaab_song()
    assert len(song.piano) == 263
    assert len(song.strings) == 34
    assert song.key == "F#m" and song.title == "Hisaab (Instrumental)"
    assert song.reference is not None


def test_hisaab_notes_per_section():
    song = hisaab_song()
    counts = [len(_section(song, i, song.piano)) for i in range(8)]
    assert counts == [38, 41, 27, 27, 27, 27, 41, 27]
    assert len([n for n in song.piano if n.start_s >= song.tail_start_s - 0.01]) == 8


def test_hisaab_pitches_sit_within_a_semitone_of_the_14_sampled_pitches():
    used = (30, 36, 42, 48, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81)
    cfg = PianoConfig()
    for note in hisaab_song().piano:
        sample, shift = nearest_sample(note.pitch, cfg)
        assert sample in used and abs(shift) <= 1


def test_hisaab_verses_are_identical_and_the_outro_is_12_softer():
    song = hisaab_song()
    g = song.grid
    verse = [(round(n.start_s - g.time(2), 6), n.pitch) for n in _section(song, 2, song.piano)]
    for index in (3, 4, 5, 7):
        other = [
            (round(n.start_s - g.time(index), 6), n.pitch)
            for n in _section(song, index, song.piano)
        ]
        assert other == verse
    melody = [
        n
        for n in _section(song, 2, song.piano)
        if n.pitch in (73, 74, 77) and n.end_s - n.start_s < 2
    ]
    assert [round((n.start_s - g.time(2)) % g.bar_s / g.step_s) for n in melody] == [10, 10, 10]
    held = [n.velocity for n in _section(song, 2, song.piano)[:5]]
    assert all(56 <= v <= 67 for v in held)
    assert all(
        44 <= n.velocity <= 55
        for n in _section(song, 7, song.piano)
        if n.start_s < g.time(7, 3) - 0.01
    )


def test_hisaab_strings_play_only_from_hook_2():
    song = hisaab_song()
    assert min(n.start_s for n in song.strings) == pytest.approx(song.grid.time(6))
    assert song.strings_sections == (6, 7)
    assert all(46 <= n.velocity <= 66 for n in song.strings)


def test_song_properties():
    song = hisaab_song()
    assert song.verse_sections == (2, 3, 4, 5)
    assert song.body_s == pytest.approx(8 * HISAAB_GRID.section_s)
    start, stop = song.section_span(1)
    assert (stop - start) == pytest.approx(HISAAB_GRID.section_s * 44_100, abs=1)


def test_a_song_needs_sections_and_one_root_per_bar():
    song = hisaab_song()
    with pytest.raises(ProductionError):
        Song("x", "", song.grid, (), song.bar_roots, song.piano, ())
    with pytest.raises(ProductionError):
        Song("x", "", song.grid, song.sections, (30, 35), song.piano, ())


def test_note_file_round_trip(tmp_path):
    pm = pretty_midi.PrettyMIDI(initial_tempo=80.135)
    piano = pretty_midi.Instrument(program=0, name="piano")
    piano.notes.append(pretty_midi.Note(velocity=70, pitch=66, start=0.0, end=1.0))
    piano.notes.append(pretty_midi.Note(velocity=70, pitch=61, start=0.5, end=0.5))  # zero length
    strings = pretty_midi.Instrument(program=49, name="strings")
    strings.notes.append(pretty_midi.Note(velocity=50, pitch=57, start=2.0, end=4.0))
    pm.instruments.extend([piano, strings])
    path = tmp_path / "notes.mid"
    pm.write(str(path))
    piano_notes, string_notes = read_note_file(path)
    assert [(n.pitch, n.velocity) for n in piano_notes] == [(66, 70)]
    assert [(n.pitch, n.velocity) for n in string_notes] == [(57, 50)]
    song = hisaab_song(path)
    assert len(song.piano) == 1 and "notes.mid" in song.source


def test_unreadable_note_file(tmp_path):
    bad = tmp_path / "bad.mid"
    bad.write_bytes(b"not midi")
    with pytest.raises(ProductionError, match="could not read"):
        read_note_file(bad)


# ---- Composer output -------------------------------------------------------


def test_composer_file_sets_grid_and_bass_roots(composer_midi):
    song = song_from_midi(composer_midi, progression=PROGRESSION)
    assert song.grid.tempo_bpm == pytest.approx(92.0, abs=0.01)
    assert song.grid.bars_per_section == 4
    assert song.bar_roots == (33, 29, 36, 31)  # A1 F1 C2 G1
    assert len(song.sections) == 8


def test_bass_roots_are_inferred_from_the_lowest_note_without_a_progression(composer_midi):
    assert song_from_midi(composer_midi).bar_roots == (33, 29, 36, 31)


def test_progression_must_divide_the_bars(composer_midi):
    with pytest.raises(ProductionError, match="do not divide"):
        song_from_midi(composer_midi, progression=PROGRESSION[:3])


def test_hooks_play_the_composition_as_written(composer_midi):
    song = song_from_midi(composer_midi)
    pm = pretty_midi.PrettyMIDI(str(composer_midi))
    written = Counter(n.pitch for inst in pm.instruments for n in inst.notes)
    hook = _section(song, 1, song.piano)
    assert Counter(n.pitch for n in hook) == written
    assert Counter(n.pitch for n in _section(song, 6, song.piano)) == written


def test_intro_is_the_accompaniment_alone_and_softer(composer_midi):
    song = song_from_midi(composer_midi)
    pm = pretty_midi.PrettyMIDI(str(composer_midi))
    accompaniment = next(i for i in pm.instruments if i.name == "accompaniment")
    intro = _section(song, 0, song.piano)
    assert len(intro) == len(accompaniment.notes)
    assert max(n.velocity for n in intro) == max(n.velocity for n in accompaniment.notes) - 14


def test_held_verses_hold_rolled_chords_under_the_melody(composer_midi):
    song = song_from_midi(composer_midi, arrange=ComposerArrangeConfig(verse_style="held"))
    g = song.grid
    verse = _section(song, 2, song.piano)
    for bar in range(3):
        start = g.time(2, bar)
        chord = [n for n in verse if n.end_s == pytest.approx(start + 3.9 * g.beat_s)]
        assert len(chord) >= 3
        onsets = [n.start_s for n in sorted(chord, key=lambda n: n.pitch)]
        assert onsets == sorted(onsets) and onsets[0] == pytest.approx(start)
        assert onsets[-1] - onsets[0] < g.step_s  # rolled across one 16th
    # No more than one chord attack per bar: nothing choppy.
    pm = pretty_midi.PrettyMIDI(str(composer_midi))
    melody = next(i for i in pm.instruments if i.name == "melody")
    final_stroke = [n for n in verse if n.start_s >= g.time(2, 3) - 0.01]
    held = sum(
        1 for n in verse if n.end_s - n.start_s > 3 * g.beat_s and n.start_s < g.time(2, 3) - 0.01
    )
    assert len(verse) <= held + len(melody.notes) + len(final_stroke)


def test_strings_double_the_chords_from_hook_2_and_tail_rings(composer_midi):
    song = song_from_midi(composer_midi)
    g = song.grid
    assert min(n.start_s for n in song.strings) == pytest.approx(g.time(6))
    per_bar = Counter(round(n.start_s / g.bar_s) for n in song.strings)
    assert all(count <= 4 for count in per_bar.values())
    tail = [n for n in song.piano if n.start_s >= song.tail_start_s - 1e-9]
    assert tail and all(n.end_s == pytest.approx(song.tail_start_s + 8 * g.beat_s) for n in tail)


@pytest.mark.parametrize("tempo, held_s", [(70.0, 4.5), (92.0, 4.5), (120.0, 4.0)])
def test_final_strings_chord_ends_before_the_fade_out(composer_midi, tempo, held_s):
    """Strings don't decay; at slow tempos 8 beats would ring into the last 50 ms."""
    song = song_from_midi(composer_midi, tempo_bpm=tempo)
    tail = [n for n in song.strings if n.start_s >= song.tail_start_s - 1e-9]
    assert tail
    assert all(n.end_s - song.tail_start_s == pytest.approx(held_s) for n in tail)


def test_song_from_composition_uses_its_metadata(composer_midi):
    composition = Composition(
        midi_path=composer_midi,
        wav_path=composer_midi.with_suffix(".wav"),
        ascii_tab="",
        melody_notes=(),
        chord_voicings=(),
        metadata={"scale": "A:minor", "progression": ["Am", "F", "C", "G"], "tempo_bpm": 92.0},
    )
    song = song_from_composition(composition)
    assert song.key == "Am"
    assert song.title == "Composition in A minor"
    assert song.grid.beat_s == pytest.approx(60 / 92.0)
    assert song.bar_roots == (33, 29, 36, 31)


def test_composer_parts_match_the_song(composer_midi):
    parts = read_composer_parts(composer_midi, scale=Scale("A", "minor"))
    assert parts.bar_roots == song_from_midi(composer_midi).bar_roots
    assert len(parts.harmonies) == len(parts.voicings) == parts.n_bars == 4
    assert parts.melody
    assert [n.start_s for n in parts.melody] == sorted(n.start_s for n in parts.melody)
    assert parts.home.root == VALID_TONICS.index("A")
    assert all(0 <= parts.bar_of(n) < parts.n_bars for n in parts.melody)


def test_composition_kwargs_parse_the_metadata(composer_midi):
    composition = Composition(
        midi_path=composer_midi,
        wav_path=composer_midi.with_suffix(".wav"),
        ascii_tab="",
        melody_notes=(),
        chord_voicings=(),
        metadata={"scale": "A:minor", "progression": ["Am", "F", "C", "G"], "tempo_bpm": 92},
    )
    kwargs = composition_kwargs(composition)
    assert kwargs["key"] == "Am"
    assert kwargs["title"] == "Composition in A minor"
    assert kwargs["tempo_bpm"] == 92.0
    assert kwargs["scale"] == Scale("A", "minor")
    assert [c.to_label() for c in kwargs["progression"]] == ["Am", "F", "C", "G"]


AM_METADATA = {"scale": "A:minor", "progression": ["Am", "F", "C", "G"], "tempo_bpm": 92}
AM_TAKE = TakeInfo(
    tempo_bpm=92.0,
    progression=PROGRESSION,
    scale=Scale("A", "minor"),
    title="Composition in A minor",
    key="Am",
)


def test_read_take_is_what_the_manifest_records():
    take = read_take(AM_METADATA)
    assert take == AM_TAKE
    assert take.as_kwargs() == manifest_kwargs(AM_METADATA)
    assert list(take.as_kwargs()) == ["tempo_bpm", "progression", "scale", "title", "key"]


def test_a_take_title_keeps_its_flats_while_a_key_tag_maps_them_to_sharps():
    take = read_take({"scale": "Bb:minor"})
    assert (take.title, take.key) == ("Composition in Bb minor", "Bbm")
    assert (take.tempo_bpm, take.progression) == (None, None)
    assert take.with_overrides(progression=None, key="Bbm").title == "Composition in A# minor"


def test_a_key_that_parses_replaces_the_scale_and_title():
    d_minor = [ChordSymbol.parse(c) for c in ("Dm", "G")]
    assert AM_TAKE.with_overrides(progression=d_minor, key="Dm") == TakeInfo(
        tempo_bpm=92.0,
        progression=d_minor,
        scale=Scale("D", "minor"),
        title="Composition in D minor",
        key="Dm",
    )


def test_a_key_that_does_not_parse_is_a_tag_only():
    assert AM_TAKE.with_overrides(progression=None, key="C major") == replace(
        AM_TAKE, key="C major"
    )


def test_no_overrides_keep_the_take():
    assert AM_TAKE.with_overrides(progression=None, key=None) == AM_TAKE


def test_a_take_without_a_manifest_leaves_the_default_title():
    kw = TakeInfo().with_overrides(progression=None, key=None).as_kwargs()
    assert "title" not in kw and kw["key"] == ""
    flat = TakeInfo().with_overrides(progression=None, key="Bb").as_kwargs()
    assert (flat["scale"], flat["title"], flat["key"]) == (
        Scale("A#", "major"),
        "Composition in A# major",
        "Bb",
    )


def test_a_file_without_two_parts_is_rejected(tmp_path):
    pm = pretty_midi.PrettyMIDI()
    only = pretty_midi.Instrument(program=0, name="piano")
    only.notes.append(pretty_midi.Note(velocity=70, pitch=60, start=0.0, end=1.0))
    pm.instruments.append(only)
    path = tmp_path / "one.mid"
    pm.write(str(path))
    with pytest.raises(ProductionError, match="not a composer file"):
        song_from_midi(path)


# ---- The final chord -------------------------------------------------------


def _tail_pitches(song: Song) -> list[int]:
    return sorted(n.pitch for n in song.piano if n.start_s >= song.tail_start_s - 1e-9)


def _tail_strings(song: Song) -> list[int]:
    return sorted(n.pitch for n in song.strings if n.start_s >= song.tail_start_s - 1e-9)


def test_tail_resolves_to_the_tonic(composer_midi):
    # Am F C G ends its loop on G; the song must end on its home chord, Am.
    song = song_from_midi(composer_midi, progression=PROGRESSION, scale=Scale("A", "minor"))
    tail = _tail_pitches(song)
    assert {p % 12 for p in tail} == {9, 0, 4}
    assert tail[0] % 12 == 9
    strings = _tail_strings(song)
    assert strings and {p % 12 for p in strings} <= {9, 0, 4}


def test_tail_uses_the_key_tag_without_a_scale(composer_midi):
    song = song_from_midi(composer_midi, key="Am")
    assert {p % 12 for p in _tail_pitches(song)} == {9, 0, 4}


def test_tail_falls_back_to_the_first_bar(composer_midi):
    # No scale, no key: a loop usually starts on its home chord.
    assert _tail_pitches(song_from_midi(composer_midi))[0] % 12 == 9


def test_tail_is_voiced_like_the_verses(composer_midi):
    cfg = ComposerArrangeConfig()
    song = song_from_midi(composer_midi, progression=PROGRESSION, scale=Scale("A", "minor"))
    tail = _tail_pitches(song)
    left = [p for p in tail if p < cfg.rh_low]
    right = [p for p in tail if p >= cfg.rh_low]
    assert min(tail) >= cfg.lh_low
    assert 1 <= len(left) <= 2 and len(right) == cfg.rh_voices
    assert max(right) <= cfg.rh_high


@pytest.mark.parametrize(
    ("key", "mode", "labels", "seed"),
    [
        ("A", "minor", ("Am", "F", "C", "G"), 7),
        ("D", "major", ("D", "G", "A7", "D"), 3),
        ("C", "major", ("Cmaj7", "Am7", "Dm7", "G7"), 11),
    ],
)
def test_fingerstyle_bars_keep_their_chord_tones_in_productionize(
    tmp_path, key, mode, labels, seed
):
    prog = [ChordSymbol.parse(c) for c in labels]
    arr = arrange(Scale(key, mode), prog, tempo_bpm=92.0, style="fingerstyle", seed=seed)
    midi = build_midi(
        melody=arr.melody,
        voicings=arr.voicings,
        bars_per_chord=1,
        tempo_bpm=92.0,
        style="fingerstyle",
        accompaniment=arr.accompaniment,
        out_path=tmp_path / "c.mid",
    )
    only = SectionSpec(
        "Intro", "intro", drums="none", bass=False, piano_texture="accompaniment_only"
    )
    song = song_from_midi(midi, progression=prog, sections=(only,))
    snap = song.grid.bar_s / 64
    for bar, chord in enumerate(prog):
        t0 = song.grid.time(0, bar)
        heard = {
            n.pitch % 12 for n in song.piano if t0 - snap <= n.start_s < t0 + song.grid.bar_s - snap
        }
        assert essential_pcs(chord) <= heard, (labels, bar)


def _parts_at(tmp_path, tempo=120.0):
    progression = [ChordSymbol.parse(c) for c in ("Am", "F", "C", "G")]
    arr = arrange(Scale("A", "minor"), progression, tempo_bpm=tempo, seed=7)
    midi = tmp_path / "composition.mid"
    build_midi(
        melody=arr.melody,
        voicings=arr.voicings,
        bars_per_chord=1,
        tempo_bpm=tempo,
        style="fingerstyle",
        accompaniment=arr.accompaniment,
        out_path=midi,
    )
    return read_composer_parts(midi, progression=progression, scale=Scale("A", "minor"))


def test_retime_scales_note_times_and_keeps_pitches(tmp_path):
    from music_decoder.productionize.song import retime_parts

    parts = _parts_at(tmp_path)
    out = retime_parts(parts, 88.0)
    assert out.beat_s == pytest.approx(60.0 / 88.0)
    k = 120.0 / 88.0
    for old, new in ((parts.melody, out.melody), (parts.accompaniment, out.accompaniment)):
        assert len(old) == len(new) > 0
        for a, b in zip(old, new, strict=True):
            assert (b.pitch, b.velocity) == (a.pitch, a.velocity)
            assert b.start_s == pytest.approx(a.start_s * k)
            assert b.end_s == pytest.approx(a.end_s * k)
    assert out.n_bars == parts.n_bars
    assert out.bar_roots == parts.bar_roots
    assert out.harmonies == parts.harmonies
    assert out.voicings == parts.voicings
    assert (out.chords, out.root_pcs, out.home) == (parts.chords, parts.root_pcs, parts.home)


def test_retime_to_own_tempo_is_identity(tmp_path):
    from music_decoder.productionize.song import retime_parts

    parts = _parts_at(tmp_path)
    assert retime_parts(parts, 120.0) == parts


@pytest.mark.parametrize("tempo", [0.0, -88.0])
def test_retime_rejects_zero_and_negative_tempo(tmp_path, tempo):
    from music_decoder.productionize.song import ProductionError, retime_parts

    with pytest.raises(ProductionError, match="tempo must be positive"):
        retime_parts(_parts_at(tmp_path), tempo)


def test_poprap_song_retime_keeps_bars_and_roots(tmp_path):
    from music_decoder.productionize.config import PopRapConfig
    from music_decoder.productionize.poprap import poprap_song

    _parts_at(tmp_path)  # writes the file
    midi = tmp_path / "composition.mid"
    progression = [ChordSymbol.parse(c) for c in ("Am", "F", "C", "G")]
    plain = poprap_song(midi, cfg=PopRapConfig(), progression=progression)
    fast = poprap_song(midi, cfg=PopRapConfig(), progression=progression, retime_bpm=88.0)
    assert fast.grid.tempo_bpm == pytest.approx(88.0)
    assert fast.parts.n_bars == plain.parts.n_bars
    assert fast.parts.bar_roots == plain.parts.bar_roots
    assert fast.sections == plain.sections
    assert [n.pitch for n in fast.parts.melody] == [n.pitch for n in plain.parts.melody]


@pytest.mark.parametrize("tempo", [float("inf"), float("nan"), 8.0, 39.9, 240.1, 880.0])
def test_retime_rejects_tempi_outside_40_to_240(tmp_path, tempo):
    """A typo (``--tempo 8``) must not start a render ten times the song's length."""
    from music_decoder.productionize.song import ProductionError, retime_parts

    with pytest.raises(ProductionError, match="tempo must be between 40 and 240 BPM"):
        retime_parts(_parts_at(tmp_path), tempo)


@pytest.mark.parametrize("tempo", [40.0, 240.0])
def test_retime_accepts_the_range_ends(tmp_path, tempo):
    from music_decoder.productionize.song import retime_parts

    assert retime_parts(_parts_at(tmp_path), tempo).beat_s == pytest.approx(60.0 / tempo)
