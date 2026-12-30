from music_decoder.tabs.render import render_ascii_tab
from music_decoder.types import (
    TabbedNote,
    TabPosition,
    TranscribedNote,
)


def _tn(pitch=60, start=0.0, end=0.5, string=4, fret=1, conf=0.9):
    return TabbedNote(
        note=TranscribedNote(start_s=start, end_s=end, pitch=pitch, velocity=80, confidence=conf),
        position=TabPosition(string=string, fret=fret),
        cost_breakdown={},
    )


def test_render_ascii_tab_six_rows_for_eadgbe():
    notes = [_tn(60, 0.0, 0.5, 4, 1), _tn(64, 0.5, 1.0, 5, 0)]
    text = render_ascii_tab(notes, n_strings=6, columns=8)
    rows = text.strip().split("\n")
    assert len(rows) == 6
    assert rows[0].startswith("e|")  # high E
    assert rows[5].startswith("E|")  # low E
