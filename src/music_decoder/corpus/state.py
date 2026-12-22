"""The corpus state store: one SQLite file that lets every run resume where the last one stopped.

``videos`` holds one row per YouTube video found by search, keyed by ``video_id``, with its
rating, its status in the pipeline and how often it was fetched. ``queries`` records each search
query already run, per bucket, so a search is never repeated. ``daily`` counts the rating
lookups and downloads made on each UTC day, for the daily caps. Every write commits at once,
so a killed process loses at most the step it was in.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

DEFAULT_ROOT = Path.home() / ".music-decoder" / "datasets" / "youtube-good"
MAX_ATTEMPTS = 2

DailyKind = Literal["rating", "download"]


class Status(StrEnum):
    CANDIDATE = "candidate"
    UNAVAILABLE = "unavailable"
    FAILED_BAR = "failed_bar"
    PASSED = "passed"
    DUPLICATE = "duplicate"
    DOWNLOAD_FAILED = "download_failed"
    ANALYSIS_FAILED = "analysis_failed"
    ANALYZED = "analyzed"
    GATED_OUT = "gated_out"
    EXTRACTED = "extracted"


# A song with a video in one of these is already in the corpus or on its way there,
# so a later upload of it is a duplicate.
_TAKEN = (Status.ANALYZED, Status.EXTRACTED)


@dataclass(frozen=True)
class Layout:
    root: Path
    state: Path  # state.sqlite
    analysis: Path  # <id>.npz
    songs: Path  # yt-<id>.json
    eval: Path
    tmp: Path  # per-song temporary folders, never kept


def layout(root: Path) -> Layout:
    """The data root's paths, creating its folders."""
    out = Layout(
        root=root,
        state=root / "state.sqlite",
        analysis=root / "analysis",
        songs=root / "songs",
        eval=root / "eval",
        tmp=root / "tmp",
    )
    for folder in (out.root, out.analysis, out.songs, out.eval, out.tmp):
        folder.mkdir(parents=True, exist_ok=True)
    return out


@dataclass(frozen=True)
class Candidate:
    video_id: str
    bucket: str  # "hindi" or "world"
    title: str
    channel: str
    duration_s: float | None
    query: str  # the search query that found it
    norm_key: str  # the same song across uploads shares this key


@dataclass(frozen=True)
class Row:
    video_id: str
    bucket: str
    title: str
    channel: str
    duration_s: float | None
    query: str
    norm_key: str
    views: int | None
    likes: int | None
    dislikes: int | None
    status: Status
    reason: str | None
    attempts: int
    updated_at: str  # ISO 8601, UTC


_ROW_FIELDS = tuple(f.name for f in fields(Row))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    bucket TEXT NOT NULL,
    title TEXT NOT NULL,
    channel TEXT NOT NULL,
    duration_s REAL,
    query TEXT NOT NULL,
    norm_key TEXT NOT NULL,
    views INTEGER,
    likes INTEGER,
    dislikes INTEGER,
    status TEXT NOT NULL,
    reason TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS videos_status ON videos (status);
CREATE TABLE IF NOT EXISTS queries (
    bucket TEXT NOT NULL,
    query TEXT NOT NULL,
    results INTEGER NOT NULL,
    added INTEGER NOT NULL,
    ran_at TEXT NOT NULL,
    PRIMARY KEY (bucket, query)
);
CREATE TABLE IF NOT EXISTS daily (
    kind TEXT NOT NULL,
    day TEXT NOT NULL,
    n INTEGER NOT NULL,
    PRIMARY KEY (kind, day)
);
"""


def _now() -> datetime:
    return datetime.now(UTC)


class State:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    @classmethod
    def open(cls, path: Path) -> State:
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA journal_mode=WAL")
        with conn:
            conn.executescript(_SCHEMA)
        return cls(conn)

    def close(self) -> None:
        self._conn.close()

    def add_candidates(self, rows: Iterable[Candidate]) -> int:
        """Insert the videos not seen before; returns how many were new."""
        stamp = _now().isoformat()
        added = 0
        with self._conn:
            for c in rows:
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO videos (video_id, bucket, title, channel, duration_s,"
                    " query, norm_key, status, attempts, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)",
                    (
                        c.video_id,
                        c.bucket,
                        c.title,
                        c.channel,
                        c.duration_s,
                        c.query,
                        c.norm_key,
                        Status.CANDIDATE.value,
                        stamp,
                    ),
                )
                added += cur.rowcount
        return added

    def queries_run(self, bucket: str) -> set[str]:
        """The bucket's search queries already run."""
        cur = self._conn.execute("SELECT query FROM queries WHERE bucket = ?", (bucket,))
        return {r[0] for r in cur}

    def record_query(self, bucket: str, query: str, *, results: int, added: int) -> None:
        """Mark a search query as run, with how many results it gave and how many were new."""
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO queries (bucket, query, results, added, ran_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (bucket, query, results, added, _now().isoformat()),
            )

    def forget_queries(self, runs: Iterable[tuple[str, str]]) -> None:
        """Un-record ``(bucket, query)`` runs, so the next search runs them again."""
        with self._conn:
            self._conn.executemany("DELETE FROM queries WHERE bucket = ? AND query = ?", runs)

    def next_unrated(self, limit: int) -> list[str]:
        """Candidates not yet rated, in the order they were found."""
        cur = self._conn.execute(
            "SELECT video_id FROM videos WHERE status = ? ORDER BY rowid LIMIT ?",
            (Status.CANDIDATE.value, limit),
        )
        return [r[0] for r in cur]

    def record_rating(
        self, video_id: str, views: int, likes: int, dislikes: int, passed: bool
    ) -> None:
        status = Status.PASSED if passed else Status.FAILED_BAR
        self._update(
            video_id,
            "views = ?, likes = ?, dislikes = ?, status = ?, reason = NULL",
            (views, likes, dislikes, status.value),
        )

    def mark(self, video_id: str, status: Status, reason: str | None = None) -> None:
        self._update(video_id, "status = ?, reason = ?", (status.value, reason))

    def bump_attempts(self, video_id: str) -> int:
        """Count one more fetch of the video; returns the attempts so far."""
        self._update(video_id, "attempts = attempts + 1", ())
        return self.get(video_id).attempts

    def drop_attempt(self, video_id: str) -> None:
        """Give back an attempt that was not the video's fault (never below zero)."""
        self._update(video_id, "attempts = MAX(attempts - 1, 0)", ())

    def passed_and_tried(self) -> list[tuple[str, int]]:
        """``(video_id, attempts)`` of the PASSED videos fetched at least once, by id."""
        cur = self._conn.execute(
            "SELECT video_id, attempts FROM videos WHERE status = ? AND attempts > 0"
            " ORDER BY video_id",
            (Status.PASSED.value,),
        )
        return [(str(v), int(n)) for v, n in cur]

    def next_to_fetch(self, bucket: str, limit: int) -> list[str]:
        """The bucket's passed videos to fetch next, most viewed first.

        Only videos with fewer than ``MAX_ATTEMPTS`` attempts count. Of the videos sharing a
        ``norm_key`` (one song, several uploads) the most viewed one is kept and the others are
        marked DUPLICATE, across both buckets; so is every one whose song already has an
        analyzed or extracted video. An empty ``norm_key`` never groups videos.
        """
        taken = {
            r[0]
            for r in self._conn.execute(
                "SELECT DISTINCT norm_key FROM videos WHERE norm_key != ''"
                f" AND status IN ({','.join('?' * len(_TAKEN))})",
                tuple(s.value for s in _TAKEN),
            )
        }
        rows = self._conn.execute(
            "SELECT video_id, bucket, norm_key FROM videos"
            " WHERE status = ? AND attempts < ? ORDER BY views DESC, video_id",
            (Status.PASSED.value, MAX_ATTEMPTS),
        ).fetchall()
        keep: list[tuple[str, str]] = []
        duplicates: list[str] = []
        seen: set[str] = set()
        for video_id, row_bucket, key in rows:
            if key and (key in taken or key in seen):
                duplicates.append(video_id)
                continue
            seen.add(key)
            keep.append((video_id, row_bucket))
        if duplicates:
            stamp = _now().isoformat()
            with self._conn:
                self._conn.executemany(
                    "UPDATE videos SET status = ?, reason = NULL, updated_at = ?"
                    " WHERE video_id = ?",
                    [(Status.DUPLICATE.value, stamp, v) for v in duplicates],
                )
        return [v for v, b in keep if b == bucket][:limit]

    def revive_duplicate(self, video_id: str) -> str | None:
        """Mark the most viewed DUPLICATE upload of the video's song PASSED, so a song whose
        kept upload failed is not lost; returns its id, or ``None`` when there is none.
        """
        key = self.get(video_id).norm_key
        if not key:
            return None
        row = self._conn.execute(
            "SELECT video_id FROM videos WHERE norm_key = ? AND status = ? AND video_id != ?"
            " ORDER BY views DESC, video_id LIMIT 1",
            (key, Status.DUPLICATE.value, video_id),
        ).fetchone()
        if row is None:
            return None
        self.mark(row[0], Status.PASSED)
        return str(row[0])

    def siblings(self, video_id: str, status: Status) -> list[Row]:
        """The other uploads of the video's song (same non-empty ``norm_key``) in ``status``."""
        key = self.get(video_id).norm_key
        if not key:
            return []
        cur = self._conn.execute(
            "SELECT video_id FROM videos WHERE norm_key = ? AND status = ? AND video_id != ?"
            " ORDER BY video_id",
            (key, status.value, video_id),
        )
        return [self.get(r[0]) for r in cur.fetchall()]

    def ids_with_status(self, statuses: Iterable[Status], bucket: str | None = None) -> list[str]:
        """Videos in any of ``statuses`` (of one bucket when given), sorted by id."""
        wanted = [s.value for s in statuses]
        sql = f"SELECT video_id FROM videos WHERE status IN ({','.join('?' * len(wanted))})"
        params: list[str] = wanted
        if bucket is not None:
            sql += " AND bucket = ?"
            params = [*wanted, bucket]
        return [r[0] for r in self._conn.execute(sql + " ORDER BY video_id", params)]

    def count_today(self, kind: DailyKind) -> int:
        row = self._conn.execute(
            "SELECT n FROM daily WHERE kind = ? AND day = ?", (kind, _today())
        ).fetchone()
        return int(row[0]) if row else 0

    def log_today(self, kind: DailyKind) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO daily (kind, day, n) VALUES (?, ?, 1)"
                " ON CONFLICT (kind, day) DO UPDATE SET n = n + 1",
                (kind, _today()),
            )

    def counts(self) -> dict[str, dict[str, int]]:
        """bucket -> status -> number of videos."""
        out: dict[str, dict[str, int]] = {}
        for bucket, status, n in self._conn.execute(
            "SELECT bucket, status, COUNT(*) FROM videos GROUP BY bucket, status"
            " ORDER BY bucket, status"
        ):
            out.setdefault(bucket, {})[status] = n
        return out

    def get(self, video_id: str) -> Row:
        row = self._conn.execute(
            f"SELECT {', '.join(_ROW_FIELDS)} FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()
        if row is None:
            raise KeyError(video_id)
        values = dict(zip(_ROW_FIELDS, row, strict=True))
        values["status"] = Status(values["status"])
        return Row(**values)

    def _update(self, video_id: str, assignments: str, params: tuple[object, ...]) -> None:
        with self._conn:
            cur = self._conn.execute(
                f"UPDATE videos SET {assignments}, updated_at = ? WHERE video_id = ?",
                (*params, _now().isoformat(), video_id),
            )
        if cur.rowcount == 0:
            raise KeyError(video_id)


def _today() -> str:
    return _now().date().isoformat()
