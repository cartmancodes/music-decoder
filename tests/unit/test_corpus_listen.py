"""Listening checks: the passage of a record's melody that is rendered on piano."""

from __future__ import annotations

from pathlib import Path

import pretty_midi
import pytest

from music_decoder.compose.tune_corpus import Song, SongNote
from music_decoder.corpus.listen import LISTEN_BARS, first_phrase_bar, render_passage


def _song(
    notes: tuple[SongNote, ...], phrases: tuple[tuple[str, int, int], ...] = (), tempo: int = 120
) -> Song:
    return Song(
        name="s",
        keys=((0, "major"),),
        tempo=tempo,
        phrases=phrases,
        notes=notes,
        chords=(),
        bar_keys=(),
    )


def test_first_phrase_bar_is_the_first_capital_letter_phrase() -> None:
    song = _song((SongNote(0, 4, 60),), phrases=(("i", 0, 2), ("A", 2, 8), ("B", 10, 8)))
    assert first_phrase_bar(song) == 2


def test_first_phrase_bar_with_only_a_lower_case_phrase_is_the_earliest_notes_bar() -> None:
    song = _song((SongNote(16 * 5 + 3, 4, 62), SongNote(16 * 3 + 8, 4, 60)), phrases=(("x", 0, 4),))
    assert first_phrase_bar(song) == 3


def test_first_phrase_bar_of_an_empty_song_is_0() -> None:
    assert first_phrase_bar(_song(())) == 0


def test_render_passage_renders_the_16_bars_from_the_phrase_shifted_to_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, bar16 = 4, 16  # the phrase starts at bar 4
    notes = (
        SongNote(first * bar16 - 2, 2, 50),  # just before the passage
        SongNote(first * bar16, 2, 60),  # its first sixteenth
        SongNote(first * bar16 + 5, 0, 62),  # no length: one sixteenth
        SongNote((first + LISTEN_BARS) * bar16 - 1, 1, 64),  # its last sixteenth
        SongNote((first + LISTEN_BARS) * bar16, 4, 65),  # just after it
    )
    song = _song(notes, phrases=(("A", first, 8),), tempo=120)  # a sixteenth is 0.125 s
    seen: list[list[tuple[float, float, int]]] = []

    def fake_render(midi: Path, out: Path, **kw: object) -> Path:
        pm = pretty_midi.PrettyMIDI(str(midi))
        seen.append([(n.start, n.end, n.pitch) for i in pm.instruments for n in i.notes])
        out.write_bytes(b"wav")
        return out

    import music_decoder.synth

    monkeypatch.setattr(music_decoder.synth, "render_wav", fake_render)
    wav = tmp_path / "out.wav"
    assert render_passage(song, wav) == first * bar16
    assert wav.read_bytes() == b"wav"
    [rendered] = seen
    expected = [(0.0, 0.25, 60), (0.625, 0.75, 62), (31.875, 32.0, 64)]
    assert [p for _, _, p in rendered] == [p for _, _, p in expected]
    for (start, end, _), (want_start, want_end, _) in zip(rendered, expected, strict=True):
        assert start == pytest.approx(want_start, abs=1e-3)
        assert end == pytest.approx(want_end, abs=1e-3)


def test_render_passage_takes_the_number_of_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    notes = tuple(SongNote(16 * b, 4, 60 + b) for b in range(8))
    seen: list[int] = []

    def fake_render(midi: Path, out: Path, **kw: object) -> Path:
        seen.append(len(pretty_midi.PrettyMIDI(str(midi)).instruments[0].notes))
        return out

    import music_decoder.synth

    monkeypatch.setattr(music_decoder.synth, "render_wav", fake_render)
    assert render_passage(_song(notes), tmp_path / "x.wav", bars=2) == 0
    assert seen == [2]
