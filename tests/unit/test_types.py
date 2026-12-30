import pytest

from music_decoder.types import VALID_TONICS, ChordSymbol, Scale, tonic_index


def test_scale_parse_major():
    s = Scale.parse("C:major")
    assert s.tonic == "C"
    assert s.mode == "major"


def test_scale_parse_minor():
    s = Scale.parse("A:minor")
    assert s.tonic == "A"
    assert s.mode == "minor"


def test_scale_parse_invalid_tonic_raises():
    with pytest.raises(ValueError):
        Scale.parse("H:major")


def test_scale_parse_invalid_mode_raises():
    with pytest.raises(ValueError):
        Scale.parse("C:dorian")


def test_chord_symbol_parse_major():
    c = ChordSymbol.parse("C")
    assert c.root == "C"
    assert c.quality == "maj"


def test_chord_symbol_parse_min7():
    c = ChordSymbol.parse("Am7")
    assert c.root == "A"
    assert c.quality == "min7"


def test_chord_symbol_parse_maj7():
    c = ChordSymbol.parse("Cmaj7")
    assert c.root == "C"
    assert c.quality == "maj7"


def test_chord_symbol_parse_seventh():
    c = ChordSymbol.parse("G7")
    assert c.root == "G"
    assert c.quality == "7"


def test_chord_symbol_to_label_roundtrip():
    for label in ["C", "Am", "G7", "Cmaj7", "Dm7", "F#dim", "Bsus4", "Eaug"]:
        assert ChordSymbol.parse(label).to_label() == label


def test_chord_root_pc_is_the_chromatic_index_of_the_root():
    assert ChordSymbol.parse("F#m7").root_pc == 6
    assert ChordSymbol.parse("Bb").root_pc == 10


def test_flat_to_sharp_maps_every_flat_name():
    from music_decoder.types import FLAT_TO_SHARP

    assert FLAT_TO_SHARP["Bb"] == "A#"
    assert set(FLAT_TO_SHARP.values()) <= set(VALID_TONICS)


def test_chord_intervals_cover_exactly_the_detector_qualities():
    from music_decoder.chords.templates import QUALITIES
    from music_decoder.types import CHORD_INTERVALS

    assert CHORD_INTERVALS["min7"] == (0, 3, 7, 10)
    assert set(CHORD_INTERVALS) == set(QUALITIES)


@pytest.mark.parametrize(
    ("name", "index"),
    [
        ("C", 0),
        ("C#", 1),
        ("Db", 1),
        ("D", 2),
        ("D#", 3),
        ("Eb", 3),
        ("E", 4),
        ("F", 5),
        ("F#", 6),
        ("Gb", 6),
        ("G", 7),
        ("G#", 8),
        ("Ab", 8),
        ("A", 9),
        ("A#", 10),
        ("Bb", 10),
        ("B", 11),
    ],
)
def test_tonic_index_reads_all_17_spellings(name, index):
    assert tonic_index(name) == index


def test_tonic_index_refuses_an_unknown_name():
    with pytest.raises(ValueError, match=r"x not in tuple"):
        tonic_index("H")
