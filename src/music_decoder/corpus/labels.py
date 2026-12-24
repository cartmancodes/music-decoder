"""Good-song labels for Lakh catalogue songs, from the votes of matching YouTube uploads.

A song is searched on YouTube as ``"<artist> <title>"``; of the first ``RESULTS`` results, at
most ``MAX_UPLOADS`` whose title holds every word of the song's title longer than two
characters have their votes looked up. The song is ``good`` when any of them passes the bar of
``rating.passes``, ``not-good`` when at least one was rated and none passes, and ``unknown``
when none could be rated. Each label is one row appended to ``labels.jsonl``.

Vote lookups are counted one by one in ``lookups.json`` (``{date: count}``, UTC dates), written
after every lookup, so a stopped run loses none; at most ``DAILY_CAP`` a day.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args

import requests

from music_decoder.corpus.candidates import ytdlp_flat_search
from music_decoder.corpus.lakh import Entry, Layout, norm
from music_decoder.corpus.rating import RateLimited, Votes, fetch_votes, new_session, passes
from music_decoder.errors import MusicDecoderError, YouTubeError
from music_decoder.ingest.youtube import BotBlocked

DAILY_CAP = 10_000
RESULTS = 5
MAX_UPLOADS = 3
GAP_S = 1.0  # between two requests
RETRY_S = (30.0, 60.0, 120.0)  # waits before each retry of a failed vote lookup

Label = Literal["good", "not-good", "unknown"]
Search = Callable[[str, int], list[dict[str, Any]]]
VotesFn = Callable[[str], Votes | None]

_LABELS: frozenset[str] = frozenset(get_args(Label))


class VotesDown(MusicDecoderError):
    """The votes service kept failing: rate-limited, a 5xx or no answer, after every retry."""


class _CapReached(Exception):
    """Today's lookups are used up in the middle of a song."""


class _SearchFailed(Exception):
    """The search failed for a reason other than YouTube refusing it."""


@dataclass(frozen=True)
class LabelReport:
    labelled: int  # rows written this run
    good: int
    stopped_for: Literal["cap", "limit"] | None  # None: every song is labelled or skipped


def utc_today() -> str:
    """Today's UTC date, ``YYYY-MM-DD``."""
    return datetime.now(UTC).date().isoformat()


def title_matches(song_title: str, upload_title: str) -> bool:
    """Every word of the normalised song title longer than two characters is a word of the
    normalised upload title; a song title with no such word never matches."""
    wanted = {w for w in norm(song_title).split() if len(w) > 2}
    return bool(wanted) and wanted <= set(norm(upload_title).split())


def label_song(entry: Entry, *, search: Search, votes: VotesFn, today: str) -> dict[str, Any]:
    """The song's label row: ``{song_id, label, videos, date}``; ``votes`` is called once per
    kept upload."""
    results = search(f"{entry.artist} {entry.title}", RESULTS)
    kept = [
        (str(r["id"]), str(r["title"]))
        for r in results
        if r.get("id") and r.get("title") and title_matches(entry.title, str(r["title"]))
    ][:MAX_UPLOADS]
    videos: list[dict[str, Any]] = []
    for video_id, title in kept:
        answer = votes(video_id)
        if answer is None:
            videos.append(
                {
                    "id": video_id,
                    "title": title,
                    "views": None,
                    "likes": None,
                    "dislikes": None,
                    "passes": False,
                }
            )
        else:
            videos.append(
                {
                    "id": video_id,
                    "title": title,
                    "views": answer.views,
                    "likes": answer.likes,
                    "dislikes": answer.dislikes,
                    "passes": passes(answer.views, answer.likes, answer.dislikes),
                }
            )
    label: Label
    if any(v["passes"] for v in videos):
        label = "good"
    elif any(v["views"] is not None for v in videos):
        label = "not-good"
    else:
        label = "unknown"
    return {"song_id": entry.song_id, "label": label, "videos": videos, "date": today}


def read_labels(path: Path) -> dict[str, Label]:
    """Song id -> label; later rows win, a missing file is empty. A line that is not a label
    row (such as one cut short by a killed process) is ignored."""
    if not path.exists():
        return {}
    out: dict[str, Label] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        song, label = row.get("song_id"), row.get("label")
        if isinstance(song, str) and label in _LABELS:
            out[song] = label
    return out


def _read_lookups(path: Path) -> dict[str, int]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a {{date: count}} object")
    return {str(k): int(v) for k, v in data.items()}


def lookups_used(path: Path, today: str) -> int:
    """Vote lookups counted on ``today`` in ``lookups.json``."""
    return _read_lookups(path).get(today, 0)


def _count_lookup(path: Path, today: str) -> None:
    """One more lookup on ``today``, written whole or not at all."""
    counts = _read_lookups(path)
    counts[today] = counts.get(today, 0) + 1
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(counts, sort_keys=True), encoding="utf-8")
    os.replace(part, path)


def _default_votes() -> VotesFn:
    """``fetch_votes`` with one shared session, created on first use."""
    session: requests.Session | None = None

    def votes(video_id: str) -> Votes | None:
        nonlocal session
        if session is None:
            session = new_session()
        return fetch_votes(video_id, session=session)

    return votes


def _append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()


def run_labels(
    entries: Sequence[Entry],
    lay: Layout,
    *,
    limit: int | None = None,
    search: Search = ytdlp_flat_search,
    votes: VotesFn | None = None,
    sleep: Callable[[float], None] = time.sleep,
    today: Callable[[], str] = utc_today,
) -> LabelReport:
    """Label the songs without a label, in order, until every one is done, ``limit`` rows are
    written or today's lookups run out.

    ``BotBlocked`` from the search propagates; a search failing otherwise skips the song,
    unlabelled. A vote lookup that is rate-limited or fails on the network is retried after
    each wait of ``RETRY_S``, then ``VotesDown`` is raised with the song unlabelled.
    """
    lookup = _default_votes() if votes is None else votes
    done = set(read_labels(lay.labels))
    labelled = good = 0
    wait_first = False  # no wait before the run's first request, nor right after a retry wait

    def pace() -> None:
        nonlocal wait_first
        if wait_first:
            sleep(GAP_S)
        wait_first = True

    def paced_search(query: str, n: int) -> list[dict[str, Any]]:
        pace()
        try:
            return search(query, n)
        except BotBlocked:
            raise
        except YouTubeError as exc:
            raise _SearchFailed(str(exc)) from exc

    def counted_votes(video_id: str) -> Votes | None:
        nonlocal wait_first
        for retry_wait in (*RETRY_S, None):
            day = today()
            if lookups_used(lay.lookups, day) >= DAILY_CAP:
                raise _CapReached
            pace()
            try:
                answer = lookup(video_id)
            except (RateLimited, requests.RequestException) as exc:
                _count_lookup(lay.lookups, day)
                if retry_wait is None:
                    raise VotesDown(
                        f"votes service failed {len(RETRY_S) + 1} times for {video_id}: {exc}"
                    ) from exc
                sleep(retry_wait)
                wait_first = False
                continue
            _count_lookup(lay.lookups, day)
            return answer
        raise AssertionError("unreachable: the last try returns or raises")

    for entry in entries:
        if entry.song_id in done:
            continue
        if limit is not None and labelled >= limit:
            return LabelReport(labelled, good, "limit")
        day = today()
        if DAILY_CAP - lookups_used(lay.lookups, day) < MAX_UPLOADS:
            return LabelReport(labelled, good, "cap")
        try:
            row = label_song(entry, search=paced_search, votes=counted_votes, today=day)
        except _CapReached:
            return LabelReport(labelled, good, "cap")
        except _SearchFailed:
            continue
        _append(lay.labels, row)
        done.add(entry.song_id)
        labelled += 1
        good += row["label"] == "good"
    return LabelReport(labelled, good, None)
