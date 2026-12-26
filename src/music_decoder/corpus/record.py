"""Song records: one JSON file per extracted song, read back as ``tune_corpus.Song``.

A record holds the song's fields plus an ``extra`` mapping (bucket, rating, extraction
method, ...). Keys are written sorted, text as UTF-8, notes as ``[onset, duration, pitch]``,
phrases as ``[letter, first bar, bars]``, keys as ``[tonic pc, mode]`` and chords as
``[start, end, sorted pcs]``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from music_decoder.compose.tune_corpus import Chord, Key, Song, SongNote
from music_decoder.compose.tune_stats import MODES


def song_to_dict(song: Song, extra: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "name": song.name,
        "keys": [[pc, mode] for pc, mode in song.keys],
        "tempo": song.tempo,
        "phrases": [[letter, first, bars] for letter, first, bars in song.phrases],
        "notes": [[n.onset, n.duration, n.pitch] for n in song.notes],
        "chords": [[c.start, c.end, sorted(c.pcs)] for c in song.chords],
        "bar_keys": [[pc, mode] for pc, mode in song.bar_keys],
        "extra": dict(extra),
    }


def song_from_dict(d: Mapping[str, Any]) -> tuple[Song, dict[str, Any]]:
    song = Song(
        name=str(d["name"]),
        keys=tuple(_key(k) for k in d["keys"]),
        tempo=int(d["tempo"]),
        phrases=tuple((str(p[0]), int(p[1]), int(p[2])) for p in d["phrases"]),
        notes=tuple(SongNote(int(n[0]), int(n[1]), int(n[2])) for n in d["notes"]),
        chords=tuple(
            Chord(int(c[0]), int(c[1]), frozenset(int(pc) for pc in c[2])) for c in d["chords"]
        ),
        bar_keys=tuple(_key(k) for k in d["bar_keys"]),
    )
    return song, dict(d.get("extra", {}))


def write_record(path: Path, song: Song, extra: Mapping[str, Any]) -> None:
    """Write the record whole or not at all, so a killed process leaves no half file."""
    text = json.dumps(song_to_dict(song, extra), ensure_ascii=False, sort_keys=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def read_records(folder: Path) -> dict[str, Song]:
    """Every ``*.json`` record in ``folder``, name -> Song, sorted by name."""
    songs = [
        song_from_dict(json.loads(p.read_text(encoding="utf-8")))[0] for p in folder.glob("*.json")
    ]
    return {s.name: s for s in sorted(songs, key=lambda s: s.name)}


def _key(k: Any) -> Key:
    pc, mode = int(k[0]), str(k[1])
    for m in MODES:
        if m == mode:
            return pc, m
    raise ValueError(f"unknown mode {mode!r}")
