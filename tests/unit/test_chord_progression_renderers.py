from music_decoder.types import ChordSegment
from music_decoder.ui.components.chord_progression import render_chord_progression_text


def _seg(start: float, end: float, root: str, quality: str, conf: float = 0.85) -> ChordSegment:
    return ChordSegment(start_s=start, end_s=end, root=root, quality=quality, confidence=conf)


def test_progression_text_pipe_format():
    segments = [
        _seg(0.0, 4.0, "A", "min"),
        _seg(4.0, 8.0, "F", "maj"),
        _seg(8.0, 12.0, "C", "maj"),
        _seg(12.0, 16.0, "G", "maj"),
    ]
    text = render_chord_progression_text(segments)
    assert "Am" in text
    assert "F" in text
    assert "|" in text


def test_progression_text_handles_empty():
    assert render_chord_progression_text([]) == ""
