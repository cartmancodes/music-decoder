"""Rating candidates against the good-song bar through Return YouTube Dislike (faked here)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import requests

from music_decoder.corpus import rating
from music_decoder.corpus.rating import (
    DAILY_LOOKUPS,
    RateLimited,
    Votes,
    fetch_votes,
    passes,
    rate,
)
from music_decoder.corpus.state import Candidate, State, Status


class _Resp:
    def __init__(self, status_code: int, body: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> dict[str, Any]:
        assert self._body is not None
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


def _votes(views: int = 60_000, likes: int = 10_000, dislikes: int = 5, **kw: Any) -> _Resp:
    body = {"id": "x", "viewCount": views, "likes": likes, "dislikes": dislikes, "deleted": False}
    return _Resp(200, {**body, **kw})


class _Session:
    """Answers each GET with the next scripted reply: a response, or an exception to raise."""

    def __init__(self, replies: Sequence[_Resp | Exception]) -> None:
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kw: Any) -> _Resp:
        self.calls.append({"url": url, **kw})
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _state(tmp_path: Path, *ids: str) -> State:
    st = State.open(tmp_path / "s.sqlite")
    st.add_candidates(Candidate(v, "hindi", "T", "C", 200.0, "q", v) for v in ids)
    return st


@pytest.mark.parametrize(
    "views,likes,dislikes,ok",
    [
        (50_000, 100, 0, True),
        (49_999, 10_000, 0, False),
        (60_000, 9_999, 100, False),
        (60_000, 10_000, 100, True),
        (60_000, 99, 0, False),
    ],
)
def test_passes(views: int, likes: int, dislikes: int, ok: bool) -> None:
    assert passes(views, likes, dislikes) is ok


def test_fetch_votes_reads_the_fields() -> None:
    session = _Session([_votes(views=70_000, likes=2_000, dislikes=3)])
    assert fetch_votes("abc", session=session) == Votes(views=70_000, likes=2_000, dislikes=3)  # type: ignore[arg-type]
    (call,) = session.calls
    assert call["url"] == "https://returnyoutubedislikeapi.com/votes"
    assert call["params"] == {"videoId": "abc"}
    assert call["timeout"] > 0


def test_fetch_votes_none_for_404_and_deleted_raises_on_429() -> None:
    session = _Session([_Resp(404), _votes(deleted=True), _Resp(429)])
    assert fetch_votes("a", session=session) is None  # type: ignore[arg-type]
    assert fetch_votes("b", session=session) is None  # type: ignore[arg-type]
    with pytest.raises(RateLimited):
        fetch_votes("c", session=session)  # type: ignore[arg-type]


def test_rate_records_pass_and_fail(tmp_path: Path) -> None:
    st = _state(tmp_path, "good", "poor")
    session = _Session([_votes(likes=10_000, dislikes=5), _votes(likes=50, dislikes=5)])
    sleeps: list[float] = []
    report = rate(st, session=session, sleep=sleeps.append)  # type: ignore[arg-type]
    assert report == rating.RateReport(looked_up=2, passed=1, unavailable=0, stopped_for=None)
    assert st.get("good").status == Status.PASSED
    poor = st.get("poor")
    assert poor.status == Status.FAILED_BAR
    assert (poor.views, poor.likes, poor.dislikes) == (60_000, 50, 5)
    assert sleeps == [rating.MIN_GAP_S]  # the gap between the two calls
    assert st.count_today("rating") == 2


def test_rate_respects_limit(tmp_path: Path) -> None:
    st = _state(tmp_path, "a", "b", "c")
    session = _Session([_votes(), _votes()])
    report = rate(st, limit=2, session=session, sleep=lambda s: None)  # type: ignore[arg-type]
    assert report.looked_up == 2 and report.stopped_for is None
    assert st.next_unrated(10) == ["c"]


def test_rate_stops_at_daily_cap(tmp_path: Path) -> None:
    st = _state(tmp_path, "a", "b", "c")
    for _ in range(DAILY_LOOKUPS - 1):
        st.log_today("rating")
    session = _Session([_votes(), _votes(), _votes()])
    report = rate(st, session=session, sleep=lambda s: None)  # type: ignore[arg-type]
    assert len(session.calls) == 1
    assert report.looked_up == 1 and report.stopped_for == "daily_cap"
    assert st.count_today("rating") == DAILY_LOOKUPS
    assert st.next_unrated(10) == ["b", "c"]


def test_rate_at_cap_makes_no_call(tmp_path: Path) -> None:
    st = _state(tmp_path, "a")
    for _ in range(DAILY_LOOKUPS):
        st.log_today("rating")
    session = _Session([])
    report = rate(st, session=session, sleep=lambda s: None)  # type: ignore[arg-type]
    assert session.calls == [] and report.stopped_for == "daily_cap"
    assert st.get("a").status == Status.CANDIDATE


def test_404_and_deleted_mark_unavailable(tmp_path: Path) -> None:
    st = _state(tmp_path, "gone", "deleted")
    session = _Session([_Resp(404), _votes(deleted=True)])
    report = rate(st, session=session, sleep=lambda s: None)  # type: ignore[arg-type]
    assert report == rating.RateReport(looked_up=2, passed=0, unavailable=2, stopped_for=None)
    for v in ("gone", "deleted"):
        row = st.get(v)
        assert row.status == Status.UNAVAILABLE  # for good, and never FAILED_BAR
        assert row.views is None and row.likes is None
    assert st.next_unrated(10) == []


def test_429_backs_off_and_leaves_unrated(tmp_path: Path) -> None:
    st = _state(tmp_path, "a")
    session = _Session([_Resp(429), _Resp(429), _votes()])
    sleeps: list[float] = []
    report = rate(st, session=session, sleep=sleeps.append)  # type: ignore[arg-type]
    assert sleeps == [60, 120]
    assert st.get("a").status == Status.PASSED
    assert report == rating.RateReport(looked_up=1, passed=1, unavailable=0, stopped_for=None)
    assert st.count_today("rating") == 3  # every call counts against the daily cap


def test_429_five_times_stops_and_leaves_unrated(tmp_path: Path) -> None:
    st = _state(tmp_path, "a")
    session = _Session([_Resp(429)] * 5)
    sleeps: list[float] = []
    report = rate(st, session=session, sleep=sleeps.append)  # type: ignore[arg-type]
    assert sleeps == [60, 120, 240, 480]
    assert report.stopped_for == "rate_limited" and report.looked_up == 0
    assert st.get("a").status == Status.CANDIDATE


def test_timeout_leaves_video_unrated(tmp_path: Path) -> None:
    st = _state(tmp_path, "a", "b")
    session = _Session([requests.Timeout("slow")] * 4 + [requests.ConnectionError("down")])
    sleeps: list[float] = []
    report = rate(st, session=session, sleep=sleeps.append)  # type: ignore[arg-type]
    assert len(session.calls) == 5
    assert report == rating.RateReport(looked_up=0, passed=0, unavailable=0, stopped_for="network")
    assert st.get("a").status == Status.CANDIDATE and st.get("a").reason is None
    assert st.next_unrated(10) == ["a", "b"]
    assert sleeps == [60, 120, 240, 480]


def test_backoff_caps_at_an_hour() -> None:
    assert [rating.backoff_s(n) for n in range(1, 9)] == [
        60,
        120,
        240,
        480,
        960,
        1_920,
        3_600,
        3_600,
    ]


def test_backoff_resets_after_an_answer(tmp_path: Path) -> None:
    st = _state(tmp_path, "a", "b")
    session = _Session([_Resp(429), _votes(), _Resp(429), _votes()])
    sleeps: list[float] = []
    rate(st, session=session, sleep=sleeps.append)  # type: ignore[arg-type]
    assert sleeps == [60, rating.MIN_GAP_S, 60]
    assert st.next_unrated(10) == []


def test_requests_carry_generic_user_agent(tmp_path: Path) -> None:
    st = _state(tmp_path, "a")
    session = _Session([_votes()])
    rate(st, session=session, sleep=lambda s: None)  # type: ignore[arg-type]
    (call,) = session.calls
    assert call["headers"] == {"User-Agent": "music-decoder-corpus/0.1"}


def test_default_session_carries_generic_user_agent() -> None:
    session = rating.new_session()
    assert session.headers["User-Agent"] == "music-decoder-corpus/0.1"
    assert not session.cookies


@pytest.mark.parametrize("code", [400, 403, 410, 422])
def test_other_4xx_marks_unavailable_and_continues(tmp_path: Path, code: int) -> None:
    st = _state(tmp_path, "bad", "next")
    session = _Session([_Resp(code), _votes()])
    sleeps: list[float] = []
    report = rate(st, session=session, sleep=sleeps.append)  # type: ignore[arg-type]
    assert report == rating.RateReport(looked_up=2, passed=1, unavailable=1, stopped_for=None)
    bad = st.get("bad")
    assert bad.status == Status.UNAVAILABLE and bad.reason == f"http-{code}"
    assert st.get("next").status == Status.PASSED
    assert sleeps == [rating.MIN_GAP_S]  # no backoff


def test_5xx_backs_off_like_a_network_failure(tmp_path: Path) -> None:
    st = _state(tmp_path, "a")
    session = _Session([_Resp(503), _votes()])
    sleeps: list[float] = []
    rate(st, session=session, sleep=sleeps.append)  # type: ignore[arg-type]
    assert sleeps == [60] and st.get("a").status == Status.PASSED


@pytest.mark.parametrize(
    "fields",
    [
        {"viewCount": None},
        {"likes": "12"},
        {"dislikes": 1.5},
        {"likes": True},
    ],
)
def test_bad_response_marks_unavailable_and_continues(
    tmp_path: Path, fields: dict[str, Any]
) -> None:
    st = _state(tmp_path, "bad", "next")
    session = _Session([_votes(**fields), _votes()])
    report = rate(st, session=session, sleep=lambda s: None)  # type: ignore[arg-type]
    assert report == rating.RateReport(looked_up=2, passed=1, unavailable=1, stopped_for=None)
    bad = st.get("bad")
    assert bad.status == Status.UNAVAILABLE and bad.reason == "bad-response"
    assert bad.views is None
    assert st.get("next").status == Status.PASSED


def test_missing_field_marks_unavailable(tmp_path: Path) -> None:
    st = _state(tmp_path, "bad")
    session = _Session([_Resp(200, {"id": "x", "likes": 1, "dislikes": 0, "deleted": False})])
    report = rate(st, session=session, sleep=lambda s: None)  # type: ignore[arg-type]
    assert report.unavailable == 1
    assert st.get("bad").reason == "bad-response"


def test_404_and_deleted_reasons(tmp_path: Path) -> None:
    st = _state(tmp_path, "gone", "deleted")
    session = _Session([_Resp(404), _votes(deleted=True)])
    rate(st, session=session, sleep=lambda s: None)  # type: ignore[arg-type]
    assert st.get("gone").reason == "http-404"
    assert st.get("deleted").reason == "deleted"


def test_fetch_votes_none_for_other_4xx_and_bad_response() -> None:
    session = _Session([_Resp(400), _votes(likes=None)])
    assert fetch_votes("a", session=session) is None  # type: ignore[arg-type]
    assert fetch_votes("b", session=session) is None  # type: ignore[arg-type]
