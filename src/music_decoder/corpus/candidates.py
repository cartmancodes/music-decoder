"""Candidate search: find songs on YouTube without downloading them.

The query lists (``data/queries.json``) and the title filters (``data/title_drops.txt``) are
data files. Per bucket, ``queries.json`` holds ``templates`` with ``{year}``, ``{genre}`` and
``{label}`` slots, the ``fills`` for the genre and label slots, the ``years`` and the
``broaden_years`` used once the normal queries run dry. Each template expands to every
combination of the fills of the slots it names. ``title_drops.txt`` holds one
case-insensitive regular expression per line; a title matching any of them is dropped.
"""

from __future__ import annotations

import itertools
import json
import re
import string
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from importlib import resources
from typing import Any, cast

import yt_dlp  # type: ignore[import-untyped]

from music_decoder.corpus.state import Candidate, State
from music_decoder.errors import YouTubeError
from music_decoder.ingest.youtube import BotBlocked, is_block

SearchRunner = Callable[[str, int], list[dict[str, Any]]]

MIN_DURATION_S = 120.0
MAX_DURATION_S = 420.0

_SLOTS = ("year", "genre", "label")

# One song's title, stripped of upload tags, splits into parts such as song and film; the
# part order differs across uploads. A dash splits only when it is not inside a word
# ("T-Series", "K-Pop").
_BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]|\{[^}]*\}")
_SEPARATORS = re.compile(r"\||\s[-\u2013\u2014]|[-\u2013\u2014]\s")  # -, en and em dash
_FEATURING = re.compile(r"\b(?:ft|feat)\b\.?.*")
# Upload tags of more than one word, removed before the title splits so a tag never stays
# behind as a part of its own; the longest alternatives first.
_TAG_PHRASES = re.compile(
    r"\b(?:official music video|music video|lyrical video|lyric video|video song|full video"
    r"|audio song)\b"
)
_TAG_WORDS = re.compile(r"\b(?:official|video|audio|lyrical|lyrics|full song|hd|4k)\b")
_CHANNEL_SUFFIX = re.compile(r"(?:\s*-\s*topic|vevo)$")


def _data(name: str) -> str:
    return (resources.files("music_decoder.corpus") / "data" / name).read_text(encoding="utf-8")


@cache
def load_queries() -> dict[str, Any]:
    """The shipped query lists, from ``corpus/data/queries.json``."""
    return cast(dict[str, Any], json.loads(_data("queries.json")))


@cache
def load_drops() -> tuple[re.Pattern[str], ...]:
    """The shipped title filters, from ``corpus/data/title_drops.txt``."""
    lines = (line.strip() for line in _data("title_drops.txt").splitlines())
    return tuple(re.compile(line, re.IGNORECASE) for line in lines if line and line[0] != "#")


def expand_queries(spec: Mapping[str, Any], bucket: str, *, broaden: bool = False) -> list[str]:
    """The bucket's search queries, in a fixed order, each once.

    With ``broaden`` the normal queries come first, then the year templates over
    ``broaden_years``, so the queries already run keep their place.
    """
    if bucket not in spec:
        raise ValueError(f"no query list for bucket {bucket!r}")
    entry = spec[bucket]
    fills: dict[str, list[Any]] = {**entry["fills"], "year": list(entry["years"])}
    out = _expand(entry["templates"], fills)
    if broaden:
        broad = {**fills, "year": list(entry["broaden_years"])}
        out += _expand([t for t in entry["templates"] if "year" in _slots(t)], broad)
    return list(dict.fromkeys(out))


def _slots(template: str) -> list[str]:
    names = [name for _, name, _, _ in string.Formatter().parse(template) if name is not None]
    for name in names:
        if name not in _SLOTS:
            raise ValueError(f"unknown slot {{{name}}} in query template {template!r}")
    return list(dict.fromkeys(names))


def _expand(templates: Sequence[str], fills: Mapping[str, Sequence[Any]]) -> list[str]:
    out: list[str] = []
    for template in templates:
        names = _slots(template)
        for combo in itertools.product(*(fills.get(n, ()) for n in names)):
            out.append(template.format(**dict(zip(names, combo, strict=True))))
    return out


def norm_key(title: str, channel: str) -> str:
    """One key for the same song across its uploads.

    A title of two or more parts (song plus film or artist) is the key by itself, so one song
    uploaded by several labels shares a key; a one-part title adds the channel, so songs of one
    name by different artists stay apart. Returns ``""`` when nothing of the title is left, so
    the video groups with no other.
    """
    text = _BRACKETS.sub(" ", unicodedata.normalize("NFKC", title).lower())
    text = _TAG_PHRASES.sub(" ", text)
    parts = []
    for raw in _SEPARATORS.split(text):
        part = _letters(_TAG_WORDS.sub(" ", _FEATURING.sub("", raw)))
        if part:
            parts.append(part)
    if not parts:
        return ""
    if len(parts) > 1:
        return "|".join(sorted(parts))
    artist = _CHANNEL_SUFFIX.sub("", unicodedata.normalize("NFKC", channel).lower().strip())
    return parts[0] + "@" + _letters(artist).replace(" ", "")


def _letters(text: str) -> str:
    """Only Unicode letters (with their combining marks) and digits, single-spaced."""
    kept = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return " ".join(kept.split())


def keep_title(title: str, drops: Sequence[re.Pattern[str]]) -> bool:
    """False when the title marks a version that is not the song itself (live, remix, ...)."""
    return not any(p.search(title) for p in drops)


_SEARCH_REFUSED = ("HTTP Error 403", "HTTP Error 429")  # a search refused, not a lost network


def ytdlp_flat_search(query: str, n: int) -> list[dict[str, Any]]:
    """The first ``n`` YouTube search results for ``query``, without downloading anything.

    Raises ``BotBlocked`` when YouTube refuses the search (HTTP 403 or 429, a bot check, the
    rate limit), else ``YouTubeError``.
    """
    try:
        with yt_dlp.YoutubeDL({"extract_flat": True, "quiet": True}) as ydl:
            info = ydl.extract_info(f"ytsearch{n}:{query}", download=False)
    except yt_dlp.utils.DownloadError as e:
        if is_block(str(e)) or any(code in str(e) for code in _SEARCH_REFUSED):
            raise BotBlocked(f"YouTube refused the search for {query!r}: {e}") from e
        raise YouTubeError(f"YouTube search failed for {query!r}: {e}") from e
    return [
        {
            "id": e.get("id"),
            "title": e.get("title"),
            "channel": e.get("channel") or e.get("uploader"),
            "duration": e.get("duration"),
        }
        for e in (info or {}).get("entries") or []
        if e
    ]


def search(query: str, n: int, *, runner: SearchRunner = ytdlp_flat_search) -> list[dict[str, Any]]:
    """Search results as ``{id, title, channel, duration}``; results without id or title dropped."""
    out = []
    for e in runner(query, n):
        if not e.get("id") or not e.get("title"):
            continue
        duration = e.get("duration")
        out.append(
            {
                "id": str(e["id"]),
                "title": str(e["title"]),
                "channel": str(e.get("channel") or ""),
                "duration": None if duration is None else float(duration),
            }
        )
    return out


def _keep_duration(duration: float | None) -> bool:
    # an unknown duration is checked again at download
    return duration is None or MIN_DURATION_S <= duration <= MAX_DURATION_S


def collect(
    state: State,
    bucket: str,
    *,
    per_query: int = 100,
    broaden: bool = False,
    max_queries: int | None = None,
    runner: SearchRunner = ytdlp_flat_search,
) -> int:
    """Run the bucket's queries not yet run and store what passes; returns the new candidates.

    At most ``max_queries`` queries run per call (all of them when ``None``), in list order. A
    query counts as run once its results are stored; a failing search raises and leaves its
    query to the next call.
    """
    drops = load_drops()
    done = state.queries_run(bucket)
    todo = [q for q in expand_queries(load_queries(), bucket, broaden=broaden) if q not in done]
    added = 0
    for query in todo if max_queries is None else todo[:max_queries]:
        results = search(query, per_query, runner=runner)
        new = state.add_candidates(
            Candidate(
                video_id=r["id"],
                bucket=bucket,
                title=r["title"],
                channel=r["channel"],
                duration_s=r["duration"],
                query=query,
                norm_key=norm_key(r["title"], r["channel"]),
            )
            for r in results
            if _keep_duration(r["duration"]) and keep_title(r["title"], drops)
        )
        state.record_query(bucket, query, results=len(results), added=new)
        added += new
    return added
