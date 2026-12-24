"""The Lakh MIDI catalogue: one row per song, joining the clean subset and LMD-matched."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from music_decoder.corpus.lakh import (
    DEFAULT_ROOT,
    MAX_FILES,
    MIN_MATCH_SCORE,
    Entry,
    build_catalogue,
    layout,
    norm,
    read_catalogue,
    song_id,
    write_catalogue,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _matched_path(track: str, md5: str) -> str:
    return f"lmd_matched/{track[2]}/{track[3]}/{track[4]}/{track}/{md5}.mid"


def _matched(
    raw: Path,
    tracks: dict[str, tuple[str, str, dict[str, float]]],
    *,
    missing: frozenset[str] = frozenset(),
) -> None:
    """Write the scores, the track list and every matched file not in ``missing``."""
    raw.mkdir(parents=True, exist_ok=True)
    scores = {track: md5s for track, (_, _, md5s) in tracks.items()}
    (raw / "match_scores.json").write_text(json.dumps(scores), encoding="utf-8")
    lines = [f"{t}<SEP>SOX{t[3:]}<SEP>{a}<SEP>{n}" for t, (a, n, _) in tracks.items()]
    lines.append("TRZZZZZ000000000<SEP>SOZZZ<SEP>Not Matched<SEP>Elsewhere")
    (raw / "unique_tracks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for track, (_, _, md5s) in tracks.items():
        for md5 in md5s:
            if md5 not in missing:
                _touch(raw / _matched_path(track, md5))


def test_constants() -> None:
    assert DEFAULT_ROOT == Path.home() / ".music-decoder" / "datasets" / "lakh"
    assert MIN_MATCH_SCORE == 0.6
    assert MAX_FILES == 4


def test_layout_paths(tmp_path: Path) -> None:
    lay = layout(tmp_path / "lakh")
    root = tmp_path / "lakh"
    assert lay.root == root
    assert lay.raw == root / "raw"
    assert lay.catalogue == root / "catalogue.jsonl"
    assert lay.songs == root / "songs"
    assert lay.labels == root / "labels.jsonl"
    assert lay.lookups == root / "lookups.json"
    assert lay.outcomes == root / "outcomes.jsonl"
    assert lay.models == root / "models"
    assert lay.lock == root / ".lock"
    assert lay.raw.is_dir() and lay.songs.is_dir() and lay.models.is_dir()


def test_norm() -> None:
    assert norm("The Beatles \u2013 Hey Jude (Live) [2009]") == "the beatles hey jude"
    assert norm("  AC/DC  ") == "ac dc"
    assert norm("(Intro)") == ""


def test_song_id_formula_and_normalisation() -> None:
    expected = "lmd-" + hashlib.sha1(b"the beatles|hey jude").hexdigest()[:12]
    assert song_id("The Beatles", "Hey Jude") == expected
    assert song_id("THE BEATLES", "Hey Jude (Live)") == expected
    assert song_id("the beatles", "hey jude [Remastered]") == expected
    assert song_id("The Beatles", "Let It Be") != expected


def test_clean_subset_groups_versions(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for name in ("Song.1.mid", "Song.mid", "Other.mid"):
        _touch(raw / "clean_midi" / "A" / name)
    entries = build_catalogue(raw)
    assert len(entries) == 2
    by_title = {e.title: e for e in entries}
    assert by_title["Song"] == Entry(
        song_id=song_id("A", "Song"),
        artist="A",
        title="Song",
        files=("clean_midi/A/Song.mid", "clean_midi/A/Song.1.mid"),
        source="lakh-clean",
    )
    assert by_title["Other"].files == ("clean_midi/A/Other.mid",)
    assert [e.song_id for e in entries] == sorted(e.song_id for e in entries)


def test_clean_versions_sort_numerically(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for name in ("Song.10.mid", "Song.2.mid", "Song.mid"):
        _touch(raw / "clean_midi" / "A" / name)
    (entry,) = build_catalogue(raw)
    assert entry.files == (
        "clean_midi/A/Song.mid",
        "clean_midi/A/Song.2.mid",
        "clean_midi/A/Song.10.mid",
    )


def test_bracketed_suffix_is_the_same_song(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _touch(raw / "clean_midi" / "A" / "Song.mid")
    _touch(raw / "clean_midi" / "A" / "Song (Live).mid")
    (entry,) = build_catalogue(raw)
    assert entry.title == "Song"
    assert entry.files == ("clean_midi/A/Song.mid", "clean_midi/A/Song (Live).mid")


def test_matched_orders_by_score_and_drops_low(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    track = "TRAAAGR128F425B14B"
    _matched(raw, {track: ("Band", "Tune", {"m05": 0.5, "m07": 0.7, "m09": 0.9})})
    (entry,) = build_catalogue(raw)
    assert entry == Entry(
        song_id=song_id("Band", "Tune"),
        artist="Band",
        title="Tune",
        files=(_matched_path(track, "m09"), _matched_path(track, "m07")),
        source="lakh-matched",
    )
    assert entry.files[0].startswith("lmd_matched/A/A/A/")


def test_matched_skips_missing_files(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    one, two = "TRAAAGR128F425B14B", "TRBBBXX128F425B14C"
    _matched(
        raw,
        {
            one: ("Band", "Tune", {"m09": 0.9, "m07": 0.7}),
            two: ("Band", "Gone", {"g09": 0.9}),
        },
        missing=frozenset({"m09", "g09"}),
    )
    (entry,) = build_catalogue(raw)
    assert entry.title == "Tune"
    assert entry.files == (_matched_path(one, "m07"),)


def test_join_puts_clean_first_and_caps_files(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for name in ("Hey Jude.mid", "Hey Jude.1.mid"):
        _touch(raw / "clean_midi" / "The Beatles" / name)
    track = "TRCCCAB128F425B14D"
    _matched(
        raw,
        {track: ("the beatles", "Hey Jude [Remastered]", {"a": 0.95, "b": 0.85, "c": 0.75})},
    )
    (entry,) = build_catalogue(raw)
    assert entry.source == "lakh-clean"
    assert entry.artist == "The Beatles"
    assert entry.title == "Hey Jude"
    assert len(entry.files) == MAX_FILES
    assert entry.files == (
        "clean_midi/The Beatles/Hey Jude.mid",
        "clean_midi/The Beatles/Hey Jude.1.mid",
        _matched_path(track, "a"),
        _matched_path(track, "b"),
    )


def test_empty_title_gives_no_entry(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _touch(raw / "clean_midi" / "A" / "(Untitled).mid")
    _matched(raw, {"TRDDDAB128F425B14E": ("Band", "!!!", {"x": 0.9})})
    assert build_catalogue(raw) == []


def test_absent_sources_give_no_entries(tmp_path: Path) -> None:
    assert build_catalogue(tmp_path / "raw") == []


def test_unique_tracks_bad_bytes_are_replaced(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    track = "TREEEAB128F425B14F"
    _matched(raw, {track: ("Band", "Tune", {"x": 0.9})})
    line = f"{track}<SEP>SOX<SEP>B\xffnd<SEP>Tune\n"
    (raw / "unique_tracks.txt").write_bytes(line.encode("latin-1"))
    (entry,) = build_catalogue(raw)
    assert entry.artist == "B\ufffdnd"


def test_catalogue_round_trip(tmp_path: Path) -> None:
    entries = [
        Entry(song_id("A", "Song"), "A", "Song", ("clean_midi/A/Song.mid",), "lakh-clean"),
        Entry(song_id("Bänd", "Tune"), "Bänd", "Tune", ("lmd_matched/x.mid",), "lakh-matched"),
    ]
    path = tmp_path / "catalogue.jsonl"
    write_catalogue(entries, path)
    assert read_catalogue(path) == entries
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
