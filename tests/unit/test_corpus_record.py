"""Song records: one JSON file per extracted song."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from music_decoder.compose.tune_corpus import Chord, Song, SongNote
from music_decoder.corpus.record import read_records, song_from_dict, song_to_dict, write_record


def _song(name: str = "yt-abcdefghijk") -> Song:
    return Song(
        name=name,
        keys=((9, "minor"),),
        tempo=92,
        phrases=(("A", 0, 4), ("A", 4, 4)),
        notes=(SongNote(0, 4, 69),),
        chords=(Chord(0, 16, frozenset({9, 0, 4})),),
        bar_keys=((9, "minor"),) * 8,
    )


def test_record_round_trip(tmp_path: Path) -> None:
    song = _song()
    write_record(tmp_path / "yt-abcdefghijk.json", song, {"bucket": "hindi"})
    assert read_records(tmp_path) == {"yt-abcdefghijk": song}


def test_dict_round_trip_keeps_extra() -> None:
    song = _song()
    back, extra = song_from_dict(song_to_dict(song, {"bucket": "hindi", "views": 60_000}))
    assert back == song
    assert extra == {"bucket": "hindi", "views": 60_000}


def test_json_is_utf8_sorted_with_sorted_pcs(tmp_path: Path) -> None:
    path = tmp_path / "yt-x.json"
    write_record(path, _song("yt-x"), {"title": "तुम ही हो"})
    text = path.read_bytes().decode("utf-8")
    assert "तुम ही हो" in text
    d = json.loads(text)
    assert list(d) == sorted(d)
    assert d["chords"] == [[0, 16, [0, 4, 9]]]
    assert list(tmp_path.iterdir()) == [path]


def test_a_record_is_written_whole_through_a_part_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replaced: list[tuple[str, str]] = []
    real = os.replace

    def spy(src: Path, dst: Path) -> None:
        replaced.append((Path(src).name, Path(dst).name))
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    path = tmp_path / "yt-x.json"
    write_record(path, _song("yt-x"), {})
    assert not path.read_bytes().endswith(b"\n")
    assert replaced == [("yt-x.json.part", "yt-x.json")]


def test_read_records_sorted_by_name(tmp_path: Path) -> None:
    for name in ("yt-b", "yt-a", "001"):
        write_record(tmp_path / f"{name}.json", _song(name), {})
    assert list(read_records(tmp_path)) == ["001", "yt-a", "yt-b"]
