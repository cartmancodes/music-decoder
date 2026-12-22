"""Rating candidates against the good-song bar with Return YouTube Dislike's vote counts.

A video passes when ``views >= 50_000`` and ``likes >= 100 * max(dislikes, 1)``. Every call to
the service counts against a cap of ``DAILY_LOOKUPS`` per UTC day, kept in the state store so
it holds across runs. A video the service does not know (404) or reports as deleted is marked
UNAVAILABLE for good; a 429 or a network failure backs off and leaves the video unrated, and
the run stops after ``MAX_TRIES`` failures in a row. Requests carry a generic User-Agent and
nothing else about who sends them.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import requests

from music_decoder.corpus.state import State, Status
from music_decoder.errors import MusicDecoderError

VOTES_URL = "https://returnyoutubedislikeapi.com/votes"
USER_AGENT = "music-decoder-corpus/0.1"

DAILY_LOOKUPS = 10_000
MIN_VIEWS = 50_000
LIKES_PER_DISLIKE = 100

MIN_GAP_S = 0.3  # between two calls
BACKOFF_START_S = 60.0
BACKOFF_MAX_S = 3_600.0
MAX_TRIES = 5  # failures in a row before the run stops
TIMEOUT_S = 15.0

_BATCH = 100

StopReason = Literal["daily_cap", "rate_limited", "network"]


@dataclass(frozen=True)
class Votes:
    views: int
    likes: int
    dislikes: int


@dataclass(frozen=True)
class RateReport:
    looked_up: int  # videos answered this run: passed, failed the bar or unavailable
    passed: int
    unavailable: int
    stopped_for: StopReason | None  # None: out of candidates or at ``limit``


class RateLimited(MusicDecoderError):
    """The rating service answered 429 Too Many Requests."""


def passes(views: int, likes: int, dislikes: int) -> bool:
    """The good-song bar."""
    return views >= MIN_VIEWS and likes >= LIKES_PER_DISLIKE * max(dislikes, 1)


def new_session() -> requests.Session:
    """A session that sends only the generic User-Agent."""
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    return session


def fetch_votes(video_id: str, *, session: requests.Session) -> Votes | None:
    """The video's vote counts; ``None`` when the service does not know it or it is deleted.

    Raises ``RateLimited`` on a 429 and ``requests.RequestException`` on a timeout, a lost
    connection or any other error answer.
    """
    resp = session.get(
        VOTES_URL,
        params={"videoId": video_id},
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT_S,
    )
    if resp.status_code == 404:
        return None
    if resp.status_code == 429:
        raise RateLimited(f"rating service rate-limited the lookup of {video_id}")
    resp.raise_for_status()
    body = resp.json()
    if body.get("deleted"):
        return None
    return Votes(
        views=int(body["viewCount"]), likes=int(body["likes"]), dislikes=int(body["dislikes"])
    )


def backoff_s(failures: int) -> float:
    """The wait after ``failures`` failures in a row: 60 s, doubling, at most an hour."""
    return min(BACKOFF_START_S * 2.0 ** (failures - 1), BACKOFF_MAX_S)


def rate(
    state: State,
    *,
    limit: int | None = None,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RateReport:
    """Rate unrated candidates, oldest first, until none are left, ``limit`` videos are
    answered, the daily cap is reached or the service keeps failing.
    """
    session = session or new_session()
    looked_up = passed = unavailable = 0
    first_call = True
    just_backed_off = False

    def done() -> bool:
        return limit is not None and looked_up >= limit

    while not done():
        batch = state.next_unrated(_BATCH if limit is None else min(_BATCH, limit - looked_up))
        if not batch:
            break
        for video_id in batch:
            failures = 0
            while True:
                if state.count_today("rating") >= DAILY_LOOKUPS:
                    return RateReport(looked_up, passed, unavailable, "daily_cap")
                if not first_call and not just_backed_off:
                    sleep(MIN_GAP_S)
                first_call = just_backed_off = False
                state.log_today("rating")
                try:
                    votes = fetch_votes(video_id, session=session)
                except (RateLimited, requests.RequestException) as exc:
                    failures += 1
                    if failures >= MAX_TRIES:
                        reason: StopReason = (
                            "rate_limited" if isinstance(exc, RateLimited) else "network"
                        )
                        return RateReport(looked_up, passed, unavailable, reason)
                    sleep(backoff_s(failures))
                    just_backed_off = True
                    continue
                break
            looked_up += 1
            if votes is None:
                state.mark(video_id, Status.UNAVAILABLE, "not found or deleted")
                unavailable += 1
            else:
                ok = passes(votes.views, votes.likes, votes.dislikes)
                state.record_rating(video_id, votes.views, votes.likes, votes.dislikes, ok)
                passed += ok
            if done():
                break
    return RateReport(looked_up, passed, unavailable, None)
