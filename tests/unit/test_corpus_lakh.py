"""The Lakh MIDI catalogue: one row per song, joining the clean subset and LMD-matched, plus
one row per full-set file in neither."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from music_decoder.corpus.lakh import (
    DEFAULT_ROOT,
    MAX_FILES,
    MIN_MATCH_SCORE,
    CatalogueError,
    Entry,
    build_catalogue,
    full_song_id,
    layout,
    norm,
    read_catalogue,
    song_id,
    title_confirmed,
    write_catalogue,
)


def _touch(path: Path) -> None:
    """A file whose bytes are its own path, so no two test files share content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(str(path).encode())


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
    names: dict[str, list[str]] | None = None,
) -> None:
    """Write the scores, the track list, every matched file not in ``missing`` and the
    original names of the files in ``names`` (tag -> names) as ``md5_to_paths.json``."""
    raw.mkdir(parents=True, exist_ok=True)
    paths = {_md5(tag): list(n) for tag, n in (names or {}).items()}
    (raw / "md5_to_paths.json").write_text(json.dumps(paths), encoding="utf-8")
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
        named=2,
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
        named=0,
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
        Entry(song_id("A", "Song"), "A", "Song", ("clean_midi/A/Song.mid",), 1, "lakh-clean"),
        Entry(song_id("Bänd", "Tune"), "Bänd", "Tune", ("lmd_matched/x.mid",), 0, "lakh-matched"),
        Entry(full_song_id("a" * 32), "", "Tüne", (f"lmd_full/a/{'a' * 32}.mid",), 0, "lakh-full"),
    ]
    path = tmp_path / "catalogue.jsonl"
    write_catalogue(entries, path)
    assert read_catalogue(path) == entries
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["named"] == 1


def test_the_catalogue_is_written_whole_through_a_part_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replaced: list[tuple[str, str]] = []
    real = os.replace

    def spy(src: Path, dst: Path) -> None:
        replaced.append((Path(src).name, Path(dst).name))
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    path = tmp_path / "catalogue.jsonl"
    write_catalogue([Entry("lmd-x", "Bänd", "Tune", ("a.mid",), 1, "lakh-clean")], path)
    assert (
        path.read_bytes()
        == (
            '{"artist": "Bänd", "files": ["a.mid"], "named": 1, "song_id": "lmd-x",'
            ' "source": "lakh-clean", "title": "Tune"}\n'
        ).encode()
    )
    assert replaced == [("catalogue.jsonl.part", "catalogue.jsonl")]
    assert list(tmp_path.iterdir()) == [path]


def test_a_catalogue_without_named_must_be_rebuilt(tmp_path: Path) -> None:
    path = tmp_path / "catalogue.jsonl"
    row = {"song_id": "lmd-x", "artist": "A", "title": "S", "files": ["a.mid"], "source": "x"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(CatalogueError, match="rebuild the catalogue"):
        read_catalogue(path)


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


def test_title_confirmed() -> None:
    assert title_confirmed("Happiness Is a Warm Gun", ["Beatles, The/Happiness-Is-A-Warm-Gun.mid"])
    assert title_confirmed("Hey Jude (Live)", ["misc/HEYJUDE.MID"])  # the title without spaces
    assert title_confirmed("Hey Jude", ["a/Hey.mid", "b/Jude.mid"])  # words from every name
    assert not title_confirmed("Hey Jude", ["Beatles/Let It Be.mid"])
    assert not title_confirmed("Go", ["Go/Go.mid"])  # no word longer than two characters
    assert not title_confirmed("Hey Jude", [])


def test_a_file_matched_to_two_tracks_goes_to_the_confirmed_one(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    one, two = "TRAAAGR128F425B14B", "TRBBBXX128F425B14C"
    _matched(
        raw,
        {one: ("Band", "Tune", {"x": 0.7}), two: ("Other", "Song", {"x": 0.9})},
        names={"x": ["Band - Tune.mid"]},
    )
    (entry,) = build_catalogue(raw)  # Other - Song is left with no file
    assert (entry.title, entry.files, entry.named) == ("Tune", (_matched_path(one, "x"),), 1)


def test_with_no_confirmed_track_the_best_score_wins(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    one, two = "TRAAAGR128F425B14B", "TRBBBXX128F425B14C"
    _matched(
        raw,
        {one: ("Band", "Tune", {"x": 0.7}), two: ("Other", "Song", {"x": 0.9})},
        names={"x": ["unnamed/track01.mid"]},
    )
    (entry,) = build_catalogue(raw)
    assert (entry.title, entry.files, entry.named) == ("Song", (_matched_path(two, "x"),), 0)


def test_a_score_tie_goes_to_the_smaller_track_id(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    one, two = "TRAAAGR128F425B14B", "TRBBBXX128F425B14C"
    _matched(raw, {two: ("Other", "Song", {"x": 0.8}), one: ("Band", "Tune", {"x": 0.8})})
    (entry,) = build_catalogue(raw)
    assert entry.files == (_matched_path(one, "x"),)


def test_a_matched_copy_of_a_clean_file_under_another_artist_spelling_is_not_listed(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    clean = raw / "clean_midi" / "The Beatles" / "Hey Jude.mid"
    clean.parent.mkdir(parents=True)
    clean.write_bytes(b"MThd hey jude")
    copy = hashlib.md5(b"MThd hey jude").hexdigest()
    track = "TRAAAGR128F425B14B"
    _matched(raw, {track: ("Beatles", "Hey Jude", {copy: 0.9})}, names={copy: ["Hey Jude.mid"]})
    (entry,) = build_catalogue(raw)  # the Beatles row is left with no file
    assert (entry.artist, entry.files, entry.named) == (
        "The Beatles",
        ("clean_midi/The Beatles/Hey Jude.mid",),
        1,
    )


def test_identical_clean_files_are_listed_once_with_the_smallest_song_id(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for artist in ("The Beatles", "Beatles"):
        path = raw / "clean_midi" / artist / "Hey Jude.mid"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"MThd hey jude")
    (raw / "clean_midi" / "Beatles" / "Hey Jude.1.mid").write_bytes(b"MThd hey jude")
    (entry,) = build_catalogue(raw)
    owner = min(song_id("The Beatles", "Hey Jude"), song_id("Beatles", "Hey Jude"))
    assert entry.song_id == owner
    assert len(entry.files) == 1 and entry.named == 1


def test_named_counts_clean_then_confirmed_files_listed_before_the_others(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _touch(raw / "clean_midi" / "Band" / "Tune.mid")
    track = "TRAAAGR128F425B14B"
    _matched(
        raw,
        {track: ("Band", "Tune", {"plain": 0.95, "named": 0.7, "low": 0.65})},
        names={"plain": ["x/untitled.mid"], "named": ["Band/Tune.mid"]},
    )
    (entry,) = build_catalogue(raw)
    assert entry.files == (
        "clean_midi/Band/Tune.mid",
        _matched_path(track, "named"),
        _matched_path(track, "plain"),
        _matched_path(track, "low"),
    )
    assert entry.named == 2


def test_lmd_matched_without_md5_to_paths_is_an_error(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _matched(raw, {"TRAAAGR128F425B14B": ("Band", "Tune", {"x": 0.9})})
    (raw / "md5_to_paths.json").unlink()
    with pytest.raises(CatalogueError) as info:
        build_catalogue(raw)
    assert "md5_to_paths.json" in str(info.value)
    assert "https://colinraffel.com/projects/lmd/" in str(info.value)


def _content_md5(raw: Path, rel: str) -> str:
    if rel.startswith("lmd_matched/"):
        return Path(rel).stem
    return hashlib.md5((raw / rel).read_bytes()).hexdigest()


def test_no_file_content_is_listed_in_two_rows(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for artist, title, data in (
        ("The Beatles", "Hey Jude", b"jude"),
        ("Beatles", "Hey Jude", b"jude"),
        ("Beatles", "Let It Be", b"let it be"),
        ("Queen", "Bohemian Rhapsody", b"rhapsody"),
    ):
        path = raw / "clean_midi" / artist / f"{title}.mid"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    jude, rhapsody = hashlib.md5(b"jude").hexdigest(), hashlib.md5(b"rhapsody").hexdigest()
    a, b, c = "TRAAAGR128F425B14B", "TRBBBXX128F425B14C", "TRCCCAB128F425B14D"
    _matched(
        raw,
        {
            a: ("Beatles", "Hey Jude - Remastered", {jude: 0.9, "shared": 0.8, "alone": 0.7}),
            b: ("Queen", "Bohemian Rhapsody", {rhapsody: 0.9, "shared": 0.85}),
            c: ("Queen", "We Will Rock You", {"shared": 0.7, "rock": 0.9}),
        },
        names={"shared": ["Queen/We Will Rock You.mid"]},
    )
    entries = build_catalogue(raw)
    listed = [_content_md5(raw, rel) for e in entries for rel in e.files]
    assert len(listed) == len(set(listed))
    assert len(listed) == 6  # every distinct file is listed once
    by_title = {e.title: e for e in entries}
    assert by_title["We Will Rock You"].files[0] == _matched_path(c, "shared")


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
    (raw / "md5_to_paths.json").write_text("{}", encoding="utf-8")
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
    scores[track].update({"e" * 32: float("nan"), "f" * 32: float("inf")})
    scores["TRBBBXX128F425B14C"] = ["not", "a", "dict"]
    (raw / "match_scores.json").write_text(json.dumps(scores), encoding="utf-8")
    for md5 in ("b" * 32, "c" * 32, "d" * 32, "e" * 32, "f" * 32):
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


def _full(raw: Path, md5: str) -> str:
    """Write the full-set file of ``md5``; its path relative to ``raw``."""
    rel = f"lmd_full/{md5[0]}/{md5}.mid"
    _touch(raw / rel)
    return rel


def _names(raw: Path, names: dict[str, list[str]]) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "md5_to_paths.json").write_text(json.dumps(names), encoding="utf-8")


def test_full_song_id() -> None:
    assert full_song_id("0123456789abcdef0123456789abcdef") == "lmf-0123456789abcdef"


def test_a_full_file_in_no_subset_gets_a_row(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    md5 = _md5("full")
    _names(raw, {md5: ["z/Song B.mid", "A/song a.MID"]})
    _full(raw, md5)
    assert build_catalogue(raw) == [
        Entry(
            song_id=full_song_id(md5),
            artist="",
            title="song a",
            files=(f"lmd_full/{md5[0]}/{md5}.mid",),
            named=0,
            source="lakh-full",
        )
    ]


def test_a_full_file_without_original_names_has_an_empty_title(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    md5 = _md5("full")
    _names(raw, {_md5("other"): ["x/Other.mid"]})
    _full(raw, md5)
    (entry,) = build_catalogue(raw)
    assert (entry.song_id, entry.title, entry.source) == (full_song_id(md5), "", "lakh-full")


def test_a_full_copy_of_a_clean_file_gets_no_row(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    clean = raw / "clean_midi" / "Band" / "Tune.mid"
    clean.parent.mkdir(parents=True)
    clean.write_bytes(b"MThd same bytes")
    copy = hashlib.md5(b"MThd same bytes").hexdigest()
    _names(raw, {copy: ["Band/Tune.mid"]})
    _full(raw, copy)
    (entry,) = build_catalogue(raw)
    assert entry.files == ("clean_midi/Band/Tune.mid",)


def test_a_full_copy_of_a_matched_file_given_to_a_song_gets_no_row(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    one, two = "TRAAAGR128F425B14B", "TRBBBXX128F425B14C"
    five = {f"m{i}": 0.9 - i / 100 for i in range(5)}
    _matched(raw, {one: ("Band", "Tune", {"x": 0.8}), two: ("Band", "Many", five)})
    for tag in ["x", *five]:
        _full(raw, _md5(tag))
    entries = build_catalogue(raw)
    assert [e.source for e in entries] == ["lakh-matched", "lakh-matched"]
    many = next(e for e in entries if e.title == "Many")
    assert _matched_path(two, "m4") not in many.files  # left out by the cap, still no full row


def test_a_full_copy_of_a_matched_file_scoring_under_the_minimum_gets_a_row(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    track = "TRAAAGR128F425B14B"
    _matched(raw, {track: ("Band", "Tune", {"good": 0.9, "low": MIN_MATCH_SCORE - 0.1})})
    _full(raw, _md5("good"))
    rel = _full(raw, _md5("low"))
    entries = build_catalogue(raw)
    assert [(e.source, e.files) for e in entries] == [
        ("lakh-matched", (_matched_path(track, "good"),)),
        ("lakh-full", (rel,)),
    ]


_FULL_MD5 = hashlib.md5(b"full").hexdigest()  # begins with a letter, so its case can change


@pytest.mark.parametrize(
    "rel",
    [
        # each in the folder of its own first character, so only the name rule rejects it
        f"lmd_full/{_FULL_MD5[0].upper()}/{_FULL_MD5.upper()}.mid",
        f"lmd_full/{_FULL_MD5[0]}/{_FULL_MD5}.MID",
        "lmd_full/n/notes.txt",
        "lmd_full/A/ABC.mid",
        # a well-named file outside its first character's folder
        f"lmd_full/{'b' if _FULL_MD5[0] != 'b' else 'c'}/{_FULL_MD5}.mid",
    ],
)
def test_odd_full_file_names_are_skipped(tmp_path: Path, rel: str) -> None:
    raw = tmp_path / "raw"  # one root per name: the file system may ignore case
    _names(raw, {})
    _touch(raw / rel)
    assert build_catalogue(raw) == []


def test_a_folder_with_a_full_file_name_is_skipped(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _names(raw, {})
    (raw / "lmd_full" / _FULL_MD5[0] / f"{_FULL_MD5}.mid").mkdir(parents=True)
    assert build_catalogue(raw) == []


def test_lmd_full_without_md5_to_paths_is_an_error(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _full(raw, _md5("full"))
    with pytest.raises(CatalogueError) as info:
        build_catalogue(raw)
    assert "md5_to_paths.json" in str(info.value)
    assert "https://colinraffel.com/projects/lmd/" in str(info.value)
