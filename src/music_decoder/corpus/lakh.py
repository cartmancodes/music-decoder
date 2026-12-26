"""The Lakh MIDI catalogue: one row per song, from the dataset's two named subsets joined by
artist and title, and from its full set.

The clean subset names its files ``clean_midi/<Artist>/<Title>[.<n>].mid``. LMD-matched names
them by Million Song Dataset track and MIDI md5; ``unique_tracks.txt`` gives each track's artist
and title, ``match_scores.json`` how well each MIDI file matches its track, and
``md5_to_paths.json`` the names each file had when the dataset was collected. A song is the
normalised pair (artist, title).

Each MIDI file (each content md5: a matched file's name, a clean file's hash) belongs to one
song. Content found in several clean files stays once, with the row of the smallest
``song_id``. A matched file whose md5 is some clean file's content is left to the clean row.
Any other matched file goes to one of its tracks scoring at least ``MIN_MATCH_SCORE``: tracks
whose title its original names confirm (``title_confirmed``) first, then the highest score,
then the smaller track id. A row lists its clean files, then its confirmed matched files, then
its other matched files (each group best score first), at most ``MAX_FILES``; ``named`` counts
the leading clean or confirmed ones. A row left with no file is dropped.

The full set names its files ``lmd_full/<first md5 character>/<md5>.mid``. Each one whose md5 is
neither a clean file's content nor a matched file given to a song (listed or left out by the
cap) is a song of its own: ``song_id`` ``lmf-`` plus the md5's first 16 characters, no artist,
the title of the first of its sorted original names (base name without extension, empty when it
has none), the one file, ``named`` 0.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from music_decoder.errors import MusicDecoderError

DEFAULT_ROOT = Path.home() / ".music-decoder" / "datasets" / "lakh"
MIN_MATCH_SCORE = 0.6
MAX_FILES = 4
FULL_PREFIX = "lmf-"
FULL_SOURCE = "lakh-full"  # the source of a full-set song

_BRACKETED = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_NOT_ALNUM = re.compile(r"[^a-z0-9]+")
_VERSION = re.compile(r"^(.*?)(?:\.(\d+))?$", re.DOTALL)
_SEP = "<SEP>"
# match_scores.json is untrusted input: only these shapes become paths under lmd_matched/.
_TRACK_ID = re.compile(r"TR[A-Z0-9]{16}")
_MD5 = re.compile(r"[0-9a-f]{32}")
_FULL_NAME = re.compile(rf"({_MD5.pattern})\.mid")
_WORD = re.compile(r"[a-z0-9]+")
DATASET_PAGE = "https://colinraffel.com/projects/lmd/"


class CatalogueError(MusicDecoderError):
    """The catalogue cannot be built from ``raw/`` or read back as it is."""


@dataclass(frozen=True)
class Layout:
    root: Path
    raw: Path  # downloads: clean_midi/, lmd_matched/, lmd_full/, match_scores.json,
    # unique_tracks.txt, md5_to_paths.json
    catalogue: Path  # catalogue.jsonl
    songs: Path  # <song_id>.json
    songs_picked: Path  # <song_id>.json, the melody track picked by a model
    labels: Path  # labels.jsonl
    lookups: Path  # lookups.json
    outcomes: Path  # outcomes.jsonl
    outcomes_picked: Path  # outcomes-picked.jsonl
    models: Path
    lock: Path  # .lock


def layout(root: Path) -> Layout:
    """The data root's paths, creating its folders."""
    out = Layout(
        root=root,
        raw=root / "raw",
        catalogue=root / "catalogue.jsonl",
        songs=root / "songs",
        songs_picked=root / "songs-picked",
        labels=root / "labels.jsonl",
        lookups=root / "lookups.json",
        outcomes=root / "outcomes.jsonl",
        outcomes_picked=root / "outcomes-picked.jsonl",
        models=root / "models",
        lock=root / ".lock",
    )
    for folder in (out.root, out.raw, out.songs, out.songs_picked, out.models):
        folder.mkdir(parents=True, exist_ok=True)
    return out


@dataclass(frozen=True)
class Entry:
    song_id: str
    artist: str
    title: str
    files: tuple[str, ...]  # POSIX paths relative to raw, best first, at most MAX_FILES
    named: int  # leading files that are clean or have a title confirmed by their names
    source: str  # "lakh-clean" when it has a clean-subset file, "lakh-full" for a full-set
    # song, else "lakh-matched"


def full_song_id(md5: str) -> str:
    return FULL_PREFIX + md5[:16]


def norm(text: str) -> str:
    """Lower case, bracketed text removed, every run outside ``a-z0-9`` one space, trimmed."""
    return _NOT_ALNUM.sub(" ", _BRACKETED.sub(" ", text.lower())).strip()


def song_id(artist: str, title: str) -> str:
    key = f"{norm(artist)}|{norm(title)}"
    return "lmd-" + hashlib.sha1(key.encode()).hexdigest()[:12]


def title_confirmed(title: str, names: Sequence[str]) -> bool:
    """Whether a file's original ``names`` confirm the song ``title``: every word of the
    normalised title longer than two characters is among the ``a-z0-9`` words of the
    lower-cased names, or the normalised title without spaces occurs in a name with everything
    outside ``a-z0-9`` removed. A title with no word longer than two characters never is."""
    words = norm(title).split()
    if not any(len(w) > 2 for w in words):
        return False
    lowered = [n.lower() for n in names]
    found = {w for n in lowered for w in _WORD.findall(n)}
    if all(w in found for w in words if len(w) > 2):
        return True
    squashed = "".join(words)
    return any(squashed in _NOT_ALNUM.sub("", n) for n in lowered)


@dataclass(frozen=True)
class _File:
    artist: str
    title: str
    path: str  # relative to raw
    md5: str | None  # a matched file's name, a clean file's content (None if unreadable)
    score: float = 1.0  # a matched file's score for its track
    track: str = ""  # a matched file's track id
    confirmed: bool = True  # clean, or a matched file whose names confirm the track's title


def _clean_files(raw: Path) -> Iterator[_File]:
    """Clean-subset files, plain names before numbered versions, versions in number order."""
    folder = raw / "clean_midi"
    if not folder.is_dir():
        return
    found: list[tuple[int, str, str, str]] = []
    for artist_dir in folder.iterdir():
        if not artist_dir.is_dir():
            continue
        for path in artist_dir.iterdir():
            if not path.is_file() or path.suffix.lower() != ".mid":
                continue
            match = _VERSION.match(path.stem)
            assert match is not None  # the pattern matches every string
            title, version = match.group(1), int(match.group(2) or 0)
            found.append((version, title, path.relative_to(raw).as_posix(), artist_dir.name))
    for _, title, rel, artist in sorted(found, key=lambda f: f[:3]):
        yield _File(artist, title, rel, _file_md5(raw / rel))


def _track_names(path: Path, wanted: set[str]) -> dict[str, tuple[str, str]]:
    """Artist and title of each track in ``wanted``, from ``unique_tracks.txt``."""
    names: dict[str, tuple[str, str]] = {}
    with path.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            parts = line.rstrip("\r\n").split(_SEP, 3)
            if len(parts) == 4 and parts[0] in wanted:
                names[parts[0]] = (parts[2], parts[3])
    return names


def _original_names(raw: Path) -> dict[str, list[str]]:
    """``md5_to_paths.json``: md5 -> the names the file had when collected. Required when
    ``lmd_matched/`` or ``lmd_full/`` is present; entries of another shape are ignored."""
    path = raw / "md5_to_paths.json"
    if not path.is_file():
        raise CatalogueError(
            f"{path} is missing: LMD-matched and the full set need the dataset's"
            " md5_to_paths.json"
            f" (download it from {DATASET_PAGE} into {raw})"
        )
    data: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise CatalogueError(f"{path} is not an {{md5: [path, ...]}} object")
    return {
        md5: [n for n in names if isinstance(n, str)]
        for md5, names in data.items()
        if isinstance(names, list)
    }


def _matched_files(raw: Path, original: dict[str, list[str]]) -> Iterator[_File]:
    """Every LMD-matched (track, file) pair on disk scoring at least ``MIN_MATCH_SCORE`` whose
    track has a non-empty normalised title, in no particular order."""
    if not (raw / "lmd_matched").is_dir():
        return
    scores_path, tracks_path = raw / "match_scores.json", raw / "unique_tracks.txt"
    if not scores_path.is_file() or not tracks_path.is_file():
        return
    scores: Any = json.loads(scores_path.read_text(encoding="utf-8"))
    if not isinstance(scores, dict):
        return
    wanted = {t for t, m in scores.items() if _TRACK_ID.fullmatch(t) and isinstance(m, dict)}
    names = _track_names(tracks_path, wanted)
    for track in sorted(wanted & names.keys()):
        artist, title = names[track]
        if not norm(title):
            continue
        for md5, score in scores[track].items():
            if not _MD5.fullmatch(md5) or not _is_score(score) or score < MIN_MATCH_SCORE:
                continue
            rel = f"lmd_matched/{track[2]}/{track[3]}/{track[4]}/{track}/{md5}.mid"
            if (raw / rel).is_file():
                confirmed = title_confirmed(title, original.get(md5, []))
                yield _File(artist, title, rel, md5, float(score), track, confirmed)


def _is_score(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _file_md5(path: Path) -> str | None:
    try:
        return hashlib.md5(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _clean_rows(files: Iterator[_File]) -> dict[str, list[_File]]:
    """Song id -> its clean files, each content once, with the row of the smallest song id."""
    rows: dict[str, list[_File]] = {}
    for file in files:
        if norm(file.title):
            rows.setdefault(song_id(file.artist, file.title), []).append(file)
    owner: dict[str, str] = {}
    for sid in sorted(rows):
        for file in rows[sid]:
            if file.md5 is not None:
                owner.setdefault(file.md5, sid)
    kept: dict[str, list[_File]] = {}
    for sid, row in rows.items():
        seen: set[str] = set()
        for file in row:
            if file.md5 is None or (owner[file.md5] == sid and file.md5 not in seen):
                kept.setdefault(sid, []).append(file)
                if file.md5 is not None:
                    seen.add(file.md5)
    return kept


def _matched_rows(files: Iterator[_File], clean: set[str]) -> dict[str, list[_File]]:
    """Song id -> its matched files: each md5 not among ``clean`` goes to one track, confirmed
    first, then best score, then smaller track id."""
    best: dict[str, _File] = {}
    for file in files:
        assert file.md5 is not None
        if file.md5 in clean:
            continue
        held = best.get(file.md5)
        if held is None or _claim(file) < _claim(held):
            best[file.md5] = file
    rows: dict[str, list[_File]] = {}
    for file in best.values():
        rows.setdefault(song_id(file.artist, file.title), []).append(file)
    for row in rows.values():
        row.sort(key=lambda f: (not f.confirmed, -f.score, f.path))
    return rows


def _claim(file: _File) -> tuple[bool, float, str]:
    """Sort key of a matched file's claim on its md5: smaller wins."""
    return (not file.confirmed, -file.score, file.track)


def _full_entries(raw: Path, taken: set[str], original: dict[str, list[str]]) -> list[Entry]:
    """One entry per full-set file ``lmd_full/<md5[0]>/<md5>.mid`` whose md5 is not ``taken``,
    in no particular order; other names are skipped."""
    folder = raw / "lmd_full"
    if not folder.is_dir():
        return []
    entries = []
    for path in folder.glob("*/*"):
        match = _FULL_NAME.fullmatch(path.name)
        if match is None or path.parent.name != path.name[0] or not path.is_file():
            continue
        md5 = match.group(1)
        if md5 in taken:
            continue
        entries.append(
            Entry(
                song_id=full_song_id(md5),
                artist="",
                title=_full_title(original.get(md5, [])),
                files=(f"lmd_full/{md5[0]}/{md5}.mid",),
                named=0,
                source=FULL_SOURCE,
            )
        )
    return entries


def _full_title(names: Sequence[str]) -> str:
    """The base name, without extension, of the first of ``names`` in sorted order; empty
    when there is none."""
    if not names:
        return ""
    base = min(names).split("/")[-1]
    stem, dot, _ = base.rpartition(".")
    return stem if dot else base


def build_catalogue(raw: Path) -> list[Entry]:
    """One entry per song under ``raw``, sorted by ``song_id``. Absent sources add nothing.

    Raises :class:`CatalogueError` when ``lmd_matched/`` or ``lmd_full/`` is present without
    ``md5_to_paths.json``."""
    needs_names = (raw / "lmd_matched").is_dir() or (raw / "lmd_full").is_dir()
    original = _original_names(raw) if needs_names else {}
    clean = _clean_rows(_clean_files(raw))
    clean_md5s = {f.md5 for row in clean.values() for f in row if f.md5 is not None}
    matched = _matched_rows(_matched_files(raw, original), clean_md5s)
    given = {f.md5 for row in matched.values() for f in row if f.md5 is not None}
    entries = _full_entries(raw, clean_md5s | given, original)
    for sid in sorted(clean.keys() | matched.keys()):
        files = (clean.get(sid, []) + matched.get(sid, []))[:MAX_FILES]
        named = next((i for i, f in enumerate(files) if not f.confirmed), len(files))
        first = files[0]
        entries.append(
            Entry(
                song_id=sid,
                artist=first.artist,
                title=first.title,
                files=tuple(f.path for f in files),
                named=named,
                source="lakh-clean" if sid in clean else "lakh-matched",
            )
        )
    return sorted(entries, key=lambda e: e.song_id)


def write_catalogue(entries: Sequence[Entry], path: Path) -> None:
    """Write the catalogue whole or not at all, one JSON object per line."""
    lines = [
        json.dumps(
            {
                "song_id": e.song_id,
                "artist": e.artist,
                "title": e.title,
                "files": list(e.files),
                "named": e.named,
                "source": e.source,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        for e in entries
    ]
    part = path.with_name(path.name + ".part")
    part.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(part, path)


def read_catalogue(path: Path) -> list[Entry]:
    """The catalogue's entries; a row from before ``named`` existed raises
    :class:`CatalogueError`."""
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "named" not in row:
            raise CatalogueError(
                f"{path} has rows without 'named' (an older format): rebuild the catalogue"
                " with the catalogue subcommand"
            )
        entries.append(
            Entry(
                song_id=str(row["song_id"]),
                artist=str(row["artist"]),
                title=str(row["title"]),
                files=tuple(str(f) for f in row["files"]),
                named=int(row["named"]),
                source=str(row["source"]),
            )
        )
    return entries
