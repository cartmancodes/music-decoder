"""The Lakh MIDI catalogue: one row per song, joining the dataset's two subsets by artist and title.

The clean subset names its files ``clean_midi/<Artist>/<Title>[.<n>].mid``. LMD-matched names
them by Million Song Dataset track and MIDI md5; ``unique_tracks.txt`` gives each track's artist
and title, and ``match_scores.json`` how well each MIDI file matches its track. A song is the
normalised pair (artist, title); its files are listed clean subset first, then matched files by
score, at most ``MAX_FILES``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROOT = Path.home() / ".music-decoder" / "datasets" / "lakh"
MIN_MATCH_SCORE = 0.6
MAX_FILES = 4

_BRACKETED = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_NOT_ALNUM = re.compile(r"[^a-z0-9]+")
_VERSION = re.compile(r"^(.*?)(?:\.(\d+))?$", re.DOTALL)
_SEP = "<SEP>"


@dataclass(frozen=True)
class Layout:
    root: Path
    raw: Path  # downloads: clean_midi/, lmd_matched/, match_scores.json, unique_tracks.txt
    catalogue: Path  # catalogue.jsonl
    songs: Path  # <song_id>.json
    labels: Path  # labels.jsonl
    lookups: Path  # lookups.json
    outcomes: Path  # outcomes.jsonl
    models: Path
    lock: Path  # .lock


def layout(root: Path) -> Layout:
    """The data root's paths, creating its folders."""
    out = Layout(
        root=root,
        raw=root / "raw",
        catalogue=root / "catalogue.jsonl",
        songs=root / "songs",
        labels=root / "labels.jsonl",
        lookups=root / "lookups.json",
        outcomes=root / "outcomes.jsonl",
        models=root / "models",
        lock=root / ".lock",
    )
    for folder in (out.root, out.raw, out.songs, out.models):
        folder.mkdir(parents=True, exist_ok=True)
    return out


@dataclass(frozen=True)
class Entry:
    song_id: str
    artist: str
    title: str
    files: tuple[str, ...]  # POSIX paths relative to raw, best first, at most MAX_FILES
    source: str  # "lakh-clean" when it has a clean-subset file, else "lakh-matched"


def norm(text: str) -> str:
    """Lower case, bracketed text removed, every run outside ``a-z0-9`` one space, trimmed."""
    return _NOT_ALNUM.sub(" ", _BRACKETED.sub(" ", text.lower())).strip()


def song_id(artist: str, title: str) -> str:
    key = f"{norm(artist)}|{norm(title)}"
    return "lmd-" + hashlib.sha1(key.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class _File:
    artist: str
    title: str
    path: str  # relative to raw


def _clean_files(raw: Path) -> Iterator[_File]:
    """Clean-subset files, plain names before numbered versions, versions in number order."""
    folder = raw / "clean_midi"
    if not folder.is_dir():
        return
    found: list[tuple[int, str, str, _File]] = []
    for artist_dir in folder.iterdir():
        if not artist_dir.is_dir():
            continue
        for path in artist_dir.iterdir():
            if not path.is_file() or path.suffix.lower() != ".mid":
                continue
            match = _VERSION.match(path.stem)
            assert match is not None  # the pattern matches every string
            title, version = match.group(1), int(match.group(2) or 0)
            rel = path.relative_to(raw).as_posix()
            found.append((version, title, rel, _File(artist_dir.name, title, rel)))
    for _, _, _, file in sorted(found, key=lambda f: f[:3]):
        yield file


def _track_names(path: Path, wanted: set[str]) -> dict[str, tuple[str, str]]:
    """Artist and title of each track in ``wanted``, from ``unique_tracks.txt``."""
    names: dict[str, tuple[str, str]] = {}
    with path.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            parts = line.rstrip("\r\n").split(_SEP, 3)
            if len(parts) == 4 and parts[0] in wanted:
                names[parts[0]] = (parts[2], parts[3])
    return names


def _matched_files(raw: Path) -> Iterator[_File]:
    """LMD-matched files on disk scoring at least ``MIN_MATCH_SCORE``, best score first."""
    scores_path, tracks_path = raw / "match_scores.json", raw / "unique_tracks.txt"
    if not scores_path.is_file() or not tracks_path.is_file():
        return
    scores: dict[str, dict[str, float]] = json.loads(scores_path.read_text(encoding="utf-8"))
    names = _track_names(tracks_path, set(scores))
    found: list[tuple[float, str, _File]] = []
    for track, md5s in scores.items():
        if track not in names:
            continue
        artist, title = names[track]
        for md5, score in md5s.items():
            if score < MIN_MATCH_SCORE:
                continue
            rel = f"lmd_matched/{track[2]}/{track[3]}/{track[4]}/{track}/{md5}.mid"
            if (raw / rel).is_file():
                found.append((-score, rel, _File(artist, title, rel)))
    for _, _, file in sorted(found, key=lambda f: f[:2]):
        yield file


def build_catalogue(raw: Path) -> list[Entry]:
    """One entry per song under ``raw``, sorted by ``song_id``. Absent sources add nothing."""
    clean: dict[str, list[_File]] = {}
    matched: dict[str, list[_File]] = {}
    for groups, source in ((clean, _clean_files(raw)), (matched, _matched_files(raw))):
        for file in source:
            if norm(file.title):
                groups.setdefault(song_id(file.artist, file.title), []).append(file)
    entries = []
    for sid in sorted(clean.keys() | matched.keys()):
        files = clean.get(sid, []) + matched.get(sid, [])
        first = files[0]
        entries.append(
            Entry(
                song_id=sid,
                artist=first.artist,
                title=first.title,
                files=tuple(f.path for f in files[:MAX_FILES]),
                source="lakh-clean" if sid in clean else "lakh-matched",
            )
        )
    return entries


def write_catalogue(entries: Sequence[Entry], path: Path) -> None:
    """Write the catalogue whole or not at all, one JSON object per line."""
    lines = [
        json.dumps(
            {
                "song_id": e.song_id,
                "artist": e.artist,
                "title": e.title,
                "files": list(e.files),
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
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        entries.append(
            Entry(
                song_id=str(row["song_id"]),
                artist=str(row["artist"]),
                title=str(row["title"]),
                files=tuple(str(f) for f in row["files"]),
                source=str(row["source"]),
            )
        )
    return entries
