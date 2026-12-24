"""The Lakh MIDI catalogue: one row per song, joining the clean subset and LMD-matched."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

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


def _md5(tag: str) -> str:
    """A real-looking md5 for a short test tag; a 32-hex string is kept as it is."""
    if re.fullmatch(r"[0-9a-f]{32}", tag):
        return tag
    return hashlib.md5(tag.encode()).hexdigest()


def _matched_path(track: str, tag: str) -> str:
    return f"lmd_matched/{track[2]}/{track[3]}/{track[4]}/{track}/{_md5(tag)}.mid"


def _matched(
    raw: Path,
    tracks: dict[str, tuple[str, str, dict[str, float]]],
    *,
    missing: frozenset[str] = frozenset(),
) -> None:
    """Write the scores, the track list and every matched file not in ``missing``."""
    raw.mkdir(parents=True, exist_ok=True)
    scores = {
        track: {_md5(tag): score for tag, score in md5s.items()}
        for track, (_, _, md5s) in tracks.items()
    }
    (raw / "match_scores.json").write_text(json.dumps(scores), encoding="utf-8")
    lines = [f"{t}<SEP>SOX{t[3:]}<SEP>{a}<SEP>{n}" for t, (a, n, _) in tracks.items()]
    lines.append("TRZZZZZ000000000<SEP>SOZZZ<SEP>Not Matched<SEP>Elsewhere")
    (raw / "unique_tracks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for track, (_, _, md5s) in tracks.items():
        for tag in md5s:
            if tag not in missing:
                _touch(raw / _matched_path(track, tag))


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


def test_matched_copy_listed_once_at_best_score(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    one, two = "TRAAAGR128F425B14B", "TRBBBXX128F425B14C"
    _matched(
        raw,
        {
            one: ("Band", "Tune", {"same": 0.7, "solo": 0.8}),
            two: ("Band", "Tune (Remix)", {"same": 0.9}),
        },
    )
    (entry,) = build_catalogue(raw)
    assert entry.files == (_matched_path(two, "same"), _matched_path(one, "solo"))


def test_matched_copy_of_a_clean_file_is_dropped(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    clean = raw / "clean_midi" / "Band" / "Tune.mid"
    clean.parent.mkdir(parents=True)
    clean.write_bytes(b"MThd same bytes")
    copy = hashlib.md5(b"MThd same bytes").hexdigest()
    track = "TRAAAGR128F425B14B"
    _matched(raw, {track: ("Band", "Tune", {copy: 0.9, "other": 0.8})})
    (entry,) = build_catalogue(raw)
    assert entry.files == ("clean_midi/Band/Tune.mid", _matched_path(track, "other"))


def test_matched_copy_kept_for_another_song(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _touch(raw / "clean_midi" / "Band" / "Tune.mid")
    copy = hashlib.md5(b"").hexdigest()  # the clean file's bytes, but under another song
    track = "TRAAAGR128F425B14B"
    _matched(raw, {track: ("Band", "Other", {copy: 0.9})})
    entries = build_catalogue(raw)
    assert sorted(len(e.files) for e in entries) == [1, 1]


@pytest.mark.parametrize(
    ("track", "md5"),
    [
        ("TR12", "a" * 32),  # too short to hold the T[2]/T[3]/T[4] folders
        ("XXAAAGR128F425B14B", "a" * 32),
        ("TRaaagr128f425b14b", "a" * 32),
        ("TRAAAGR128F425B14B", "../../../../x"),
        ("TRAAAGR128F425B14B", "A" * 32),
        ("TRAAAGR128F425B14B", "a" * 31),
    ],
)
def test_odd_track_ids_and_md5s_are_skipped(tmp_path: Path, track: str, md5: str) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "match_scores.json").write_text(json.dumps({track: {md5: 0.9}}), encoding="utf-8")
    (raw / "unique_tracks.txt").write_text(f"{track}<SEP>S<SEP>Band<SEP>Tune\n", encoding="utf-8")
    if len(track) >= 5:  # a file where an unchecked path points, so only the check stops it
        _touch(raw / f"lmd_matched/{track[2]}/{track[3]}/{track[4]}/{track}/{md5}.mid")
    assert build_catalogue(raw) == []


def test_odd_score_values_are_skipped(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    track = "TRAAAGR128F425B14B"
    _matched(raw, {track: ("Band", "Tune", {"good": 0.9})})
    scores = json.loads((raw / "match_scores.json").read_text(encoding="utf-8"))
    scores[track].update({"b" * 32: "high", "c" * 32: True, "d" * 32: None})
    scores["TRBBBXX128F425B14C"] = ["not", "a", "dict"]
    (raw / "match_scores.json").write_text(json.dumps(scores), encoding="utf-8")
    for md5 in ("b" * 32, "c" * 32, "d" * 32):
        _touch(raw / _matched_path(track, md5))
    (entry,) = build_catalogue(raw)
    assert entry.files == (_matched_path(track, "good"),)


@pytest.mark.parametrize("keep", ["match_scores.json", "unique_tracks.txt"])
def test_one_matched_index_alone_gives_no_rows(tmp_path: Path, keep: str) -> None:
    raw = tmp_path / "raw"
    _matched(raw, {"TRAAAGR128F425B14B": ("Band", "Tune", {"x": 0.9})})
    other = {"match_scores.json", "unique_tracks.txt"} - {keep}
    (raw / other.pop()).unlink()
    assert build_catalogue(raw) == []
