"""Good-song labels for Lakh catalogue songs, from the votes of matching YouTube uploads."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pytest
import requests

from music_decoder.corpus.labels import (
    DAILY_CAP,
    GAP_S,
    MAX_UPLOADS,
    RESULTS,
    RETRY_S,
    SEARCH_FAILURE_STREAK,
    UNAVAILABLE_STREAK,
    LabelReport,
    SearchesFailing,
    VotesDown,
    _count_lookup,
    label_song,
    lookups_used,
    read_labels,
    run_labels,
    title_matches,
)
from music_decoder.corpus.lakh import Entry, Layout, layout
from music_decoder.corpus.rating import RateLimited, Votes
from music_decoder.errors import YouTubeError
from music_decoder.ingest.youtube import BotBlocked

DAY = "2026-12-24"
GOOD = Votes(views=1_000_000, likes=20_000, dislikes=100)
BAD = Votes(views=1_000_000, likes=500, dislikes=100)


def _entry(n: int, artist: str = "The Beatles", title: str = "Hey Jude") -> Entry:
    return Entry(
        song_id=f"lmd-{n:012d}",
        artist=artist,
        title=title,
        files=(f"clean_midi/{artist}/{title}.mid",),
        named=1,
        source="lakh-clean",
    )


def _upload(vid: str, title: str) -> dict[str, Any]:
    return {"id": vid, "title": title, "channel": "chan", "duration": 200.0}


class FakeSearch:
    """Answers each query from ``results`` (a list, or an exception to raise)."""

    def __init__(self, results: dict[str, list[dict[str, Any]] | Exception]) -> None:
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def __call__(self, query: str, n: int) -> list[dict[str, Any]]:
        self.calls.append((query, n))
        answer = self.results.get(query, [])
        if isinstance(answer, Exception):
            raise answer
        return answer


class FakeVotes:
    """Answers each video id from ``answers``; a list is answered in turn, an exception raised."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = {k: list(v) if isinstance(v, list) else [v] for k, v in answers.items()}
        self.calls: list[str] = []

    def __call__(self, video_id: str) -> Votes | None:
        self.calls.append(video_id)
        queue = self.answers.get(video_id, [None])
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, BaseException):
            raise answer
        return answer  # type: ignore[no-any-return]


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def lay(tmp_path: Path) -> Layout:
    return layout(tmp_path / "lakh")


def _run(
    entries: Iterable[Entry],
    lay: Layout,
    search: FakeSearch,
    votes: FakeVotes,
    *,
    slept: list[float] | None = None,
    today: Callable[[], str] = lambda: DAY,
    limit: int | None = None,
) -> LabelReport:
    sleeps = slept if slept is not None else []
    return run_labels(
        list(entries),
        lay,
        limit=limit,
        search=search,
        votes=votes,
        sleep=sleeps.append,
        today=today,
    )


def test_constants() -> None:
    assert (DAILY_CAP, RESULTS, MAX_UPLOADS, GAP_S, RETRY_S) == (
        10_000,
        5,
        3,
        1.0,
        (30.0, 60.0, 120.0),
    )
    assert (UNAVAILABLE_STREAK, SEARCH_FAILURE_STREAK) == (10, 10)


def test_title_matches() -> None:
    assert title_matches("Hey Jude", "The Beatles - Hey Jude (Remastered 2015)")
    assert not title_matches("Hey Jude", "Hey Joe")
    assert not title_matches("Go", "Go")  # no word longer than two characters


def test_title_matches_whole_words_after_normalisation() -> None:
    assert title_matches("Don't Stop Me Now (Live)", "Queen: DON'T STOP me now")
    assert not title_matches("Jude", "Judes")


def test_only_three_matching_uploads_are_looked_up() -> None:
    results = [
        _upload("a", "Hey Jude"),
        _upload("b", "Hey Joe"),
        _upload("c", "hey jude live"),
        _upload("d", "Hey Jude - cover"),
        _upload("e", "HEY JUDE karaoke"),
    ]
    search = FakeSearch({"The Beatles Hey Jude": results})
    votes = FakeVotes({})
    label_song(_entry(1), search=search, votes=votes, today=DAY)
    assert search.calls == [("The Beatles Hey Jude", RESULTS)]
    assert votes.calls == ["a", "c", "d"]


def test_one_passing_upload_is_good() -> None:
    search = FakeSearch(
        {"The Beatles Hey Jude": [_upload("a", "Hey Jude"), _upload("b", "Hey Jude live")]}
    )
    votes = FakeVotes({"a": BAD, "b": GOOD})
    row = label_song(_entry(1), search=search, votes=votes, today=DAY)
    assert row == {
        "song_id": "lmd-000000000001",
        "label": "good",
        "videos": [
            {
                "id": "a",
                "title": "Hey Jude",
                "views": 1_000_000,
                "likes": 500,
                "dislikes": 100,
                "passes": False,
            },
            {
                "id": "b",
                "title": "Hey Jude live",
                "views": 1_000_000,
                "likes": 20_000,
                "dislikes": 100,
                "passes": True,
            },
        ],
        "date": DAY,
    }


def test_rated_and_none_passing_is_not_good() -> None:
    search = FakeSearch(
        {"The Beatles Hey Jude": [_upload("a", "Hey Jude"), _upload("b", "Hey Jude live")]}
    )
    votes = FakeVotes({"a": BAD, "b": None})
    row = label_song(_entry(1), search=search, votes=votes, today=DAY)
    assert row["label"] == "not-good"
    assert row["videos"][1] == {
        "id": "b",
        "title": "Hey Jude live",
        "views": None,
        "likes": None,
        "dislikes": None,
        "passes": False,
    }


def test_no_title_match_is_unknown_without_lookups() -> None:
    search = FakeSearch({"The Beatles Hey Jude": [_upload("a", "Hey Joe")]})
    votes = FakeVotes({})
    row = label_song(_entry(1), search=search, votes=votes, today=DAY)
    assert row["label"] == "unknown"
    assert row["videos"] == []
    assert votes.calls == []


def test_all_votes_unavailable_is_unknown() -> None:
    search = FakeSearch(
        {"The Beatles Hey Jude": [_upload("a", "Hey Jude"), _upload("b", "Hey Jude live")]}
    )
    votes = FakeVotes({"a": None, "b": None})
    row = label_song(_entry(1), search=search, votes=votes, today=DAY)
    assert row["label"] == "unknown"
    assert len(row["videos"]) == 2


def test_results_without_id_or_title_are_ignored() -> None:
    search = FakeSearch(
        {
            "The Beatles Hey Jude": [
                {"id": None, "title": "Hey Jude", "channel": None, "duration": None},
                {"id": "x", "title": None, "channel": None, "duration": None},
                _upload("a", "Hey Jude"),
            ]
        }
    )
    votes = FakeVotes({"a": GOOD})
    row = label_song(_entry(1), search=search, votes=votes, today=DAY)
    assert votes.calls == ["a"]
    assert row["label"] == "good"


def test_run_appends_one_row_per_song_and_skips_them_next_time(lay: Layout) -> None:
    entries = [_entry(1), _entry(2, "Queen", "Bohemian Rhapsody")]
    search = FakeSearch(
        {
            "The Beatles Hey Jude": [_upload("a", "Hey Jude")],
            "Queen Bohemian Rhapsody": [_upload("b", "Bohemian Rhapsody")],
        }
    )
    votes = FakeVotes({"a": GOOD, "b": BAD})
    report = _run(entries, lay, search, votes)
    assert report == LabelReport(labelled=2, good=1, skipped=0, stopped_for=None)
    assert [(r["song_id"], r["label"]) for r in _rows(lay.labels)] == [
        ("lmd-000000000001", "good"),
        ("lmd-000000000002", "not-good"),
    ]
    assert read_labels(lay.labels) == {
        "lmd-000000000001": "good",
        "lmd-000000000002": "not-good",
    }
    assert lookups_used(lay.lookups, DAY) == 2

    search.calls.clear()
    again = _run(entries, lay, search, votes)
    assert again == LabelReport(labelled=0, good=0, skipped=0, stopped_for=None)
    assert search.calls == []
    assert len(_rows(lay.labels)) == 2


def test_run_sleeps_between_requests(lay: Layout) -> None:
    search = FakeSearch(
        {"The Beatles Hey Jude": [_upload("a", "Hey Jude"), _upload("b", "Jude Hey")]}
    )
    slept: list[float] = []
    _run([_entry(1), _entry(2)], lay, search, FakeVotes({}), slept=slept)
    # two songs: search, votes, votes, search, votes, votes; no wait before the first request
    assert slept == [GAP_S] * 5


def test_limit_stops_after_that_many_songs(lay: Layout) -> None:
    search = FakeSearch({})
    report = _run([_entry(1), _entry(2), _entry(3)], lay, search, FakeVotes({}), limit=2)
    assert report == LabelReport(labelled=2, good=0, skipped=0, stopped_for="limit")
    assert len(search.calls) == 2


def test_limit_reached_with_nothing_left_is_not_a_stop(lay: Layout) -> None:
    report = _run([_entry(1)], lay, FakeSearch({}), FakeVotes({}), limit=1)
    assert report == LabelReport(labelled=1, good=0, skipped=0, stopped_for=None)


def test_read_labels_later_rows_win_and_missing_file_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    assert read_labels(path) == {}
    path.write_text(
        json.dumps({"song_id": "s1", "label": "unknown", "videos": [], "date": DAY})
        + "\n"
        + json.dumps({"song_id": "s1", "label": "good", "videos": [], "date": DAY})
        + "\n",
        encoding="utf-8",
    )
    assert read_labels(path) == {"s1": "good"}


def test_each_lookup_rewrites_the_counts_whole_through_a_part_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replaced: list[tuple[str, str]] = []
    real = os.replace

    def spy(src: Path, dst: Path) -> None:
        replaced.append((Path(src).name, Path(dst).name))
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    path = tmp_path / "lookups.json"
    path.write_text(json.dumps({DAY: 7, "2026-12-23": 9}), encoding="utf-8")
    _count_lookup(path, DAY)
    _count_lookup(path, "2026-12-25")
    assert path.read_bytes() == b'{"2026-12-23": 9, "2026-12-24": 8, "2026-12-25": 1}'
    assert replaced == [("lookups.json.part", "lookups.json")] * 2
    assert list(tmp_path.iterdir()) == [path]


def test_lookups_used(tmp_path: Path) -> None:
    path = tmp_path / "lookups.json"
    assert lookups_used(path, DAY) == 0
    path.write_text(json.dumps({DAY: 7, "2026-12-23": 9_000}), encoding="utf-8")
    assert lookups_used(path, DAY) == 7
    assert lookups_used(path, "2026-12-25") == 0


def test_cap_stops_before_searching_and_a_new_day_starts_from_zero(lay: Layout) -> None:
    lay.lookups.write_text(json.dumps({DAY: DAILY_CAP - 2}), encoding="utf-8")
    search = FakeSearch({"The Beatles Hey Jude": [_upload("a", "Hey Jude")]})
    votes = FakeVotes({"a": GOOD})
    report = _run([_entry(1)], lay, search, votes)
    assert report == LabelReport(labelled=0, good=0, skipped=0, stopped_for="cap")
    assert search.calls == []
    assert _rows(lay.labels) == []

    tomorrow = "2026-12-25"
    report = _run([_entry(1)], lay, search, votes, today=lambda: tomorrow)
    assert report == LabelReport(labelled=1, good=1, skipped=0, stopped_for=None)
    assert lookups_used(lay.lookups, tomorrow) == 1
    assert lookups_used(lay.lookups, DAY) == DAILY_CAP - 2


def test_cap_holds_when_retries_use_up_the_day(lay: Layout) -> None:
    lay.lookups.write_text(json.dumps({DAY: DAILY_CAP - MAX_UPLOADS}), encoding="utf-8")
    search = FakeSearch({"The Beatles Hey Jude": [_upload("a", "Hey Jude")]})
    votes = FakeVotes({"a": [RateLimited("429"), RateLimited("429"), RateLimited("429"), GOOD]})
    report = _run([_entry(1)], lay, search, votes)
    assert report == LabelReport(labelled=0, good=0, skipped=0, stopped_for="cap")
    assert len(votes.calls) == MAX_UPLOADS
    assert lookups_used(lay.lookups, DAY) == DAILY_CAP
    assert _rows(lay.labels) == []


def test_interrupted_run_keeps_its_lookups_and_the_song_is_labelled_next_run(
    lay: Layout,
) -> None:
    uploads = [_upload("a", "Hey Jude"), _upload("b", "Hey Jude live"), _upload("c", "Hey Jude!")]
    search = FakeSearch({"The Beatles Hey Jude": uploads})
    lay.lookups.write_text(json.dumps({DAY: 40}), encoding="utf-8")
    votes = FakeVotes({"a": BAD, "b": BAD, "c": [KeyboardInterrupt(), GOOD]})
    with pytest.raises(KeyboardInterrupt):
        _run([_entry(1)], lay, search, votes)
    assert lookups_used(lay.lookups, DAY) == 42
    assert _rows(lay.labels) == []

    report = _run([_entry(1)], lay, search, votes)
    assert report == LabelReport(labelled=1, good=1, skipped=0, stopped_for=None)
    assert [r["label"] for r in _rows(lay.labels)] == ["good"]


def test_bot_blocked_search_propagates_and_leaves_the_song_unlabelled(lay: Layout) -> None:
    search = FakeSearch({"The Beatles Hey Jude": BotBlocked("sign in to confirm")})
    with pytest.raises(BotBlocked):
        _run([_entry(1)], lay, search, FakeVotes({}))
    assert _rows(lay.labels) == []


def test_failed_search_skips_to_the_next_song(lay: Layout) -> None:
    search = FakeSearch(
        {
            "The Beatles Hey Jude": YouTubeError("no answer"),
            "Queen Bohemian Rhapsody": [_upload("b", "Bohemian Rhapsody")],
        }
    )
    votes = FakeVotes({"b": GOOD})
    report = _run([_entry(1), _entry(2, "Queen", "Bohemian Rhapsody")], lay, search, votes)
    assert report == LabelReport(labelled=1, good=1, skipped=1, stopped_for=None)
    assert [r["song_id"] for r in _rows(lay.labels)] == ["lmd-000000000002"]


def test_votes_retried_after_each_wait_then_written(lay: Layout) -> None:
    search = FakeSearch({"The Beatles Hey Jude": [_upload("a", "Hey Jude")]})
    votes = FakeVotes(
        {"a": [RateLimited("429"), requests.ConnectionError("down"), RateLimited("429"), GOOD]}
    )
    slept: list[float] = []
    report = _run([_entry(1)], lay, search, votes, slept=slept)
    assert report == LabelReport(labelled=1, good=1, skipped=0, stopped_for=None)
    assert [s for s in slept if s != GAP_S] == [30.0, 60.0, 120.0]
    assert [r["label"] for r in _rows(lay.labels)] == ["good"]
    assert lookups_used(lay.lookups, DAY) == 4  # every call counts, answered or not


def test_votes_down_after_four_failures_leaves_no_row(lay: Layout) -> None:
    search = FakeSearch({"The Beatles Hey Jude": [_upload("a", "Hey Jude")]})
    votes = FakeVotes({"a": RateLimited("429")})
    slept: list[float] = []
    with pytest.raises(VotesDown):
        _run([_entry(1)], lay, search, votes, slept=slept)
    assert len(votes.calls) == 4
    assert [s for s in slept if s != GAP_S] == [30.0, 60.0, 120.0]
    assert _rows(lay.labels) == []
    assert lookups_used(lay.lookups, DAY) == 4


def _hey_jude_songs(n: int) -> list[Entry]:
    """``n`` songs that each find the one upload ``a``."""
    return [_entry(i) for i in range(1, n + 1)]


def test_ten_unavailable_answers_in_a_row_stop_the_run(lay: Layout) -> None:
    search = FakeSearch({"The Beatles Hey Jude": [_upload("a", "Hey Jude")]})
    votes = FakeVotes({"a": None})
    with pytest.raises(VotesDown, match='"unavailable" 10 times in a row'):
        _run(_hey_jude_songs(12), lay, search, votes)
    assert len(votes.calls) == UNAVAILABLE_STREAK
    rows = _rows(lay.labels)  # the songs before the tenth answer stay labelled
    assert [r["song_id"] for r in rows] == [f"lmd-{i:012d}" for i in range(1, 10)]
    assert read_labels(lay.labels).keys().isdisjoint({"lmd-000000000010", "lmd-000000000011"})


def test_a_rated_answer_resets_the_unavailable_count(lay: Layout) -> None:
    search = FakeSearch({"The Beatles Hey Jude": [_upload("a", "Hey Jude")]})
    votes = FakeVotes({"a": [None] * 9 + [GOOD] + [None] * 9})
    report = _run(_hey_jude_songs(19), lay, search, votes)
    assert report == LabelReport(labelled=19, good=1, skipped=0, stopped_for=None)


def test_ten_failed_searches_in_a_row_stop_the_run(lay: Layout) -> None:
    search = FakeSearch({"The Beatles Hey Jude": YouTubeError("no network")})
    with pytest.raises(SearchesFailing):
        _run(_hey_jude_songs(12), lay, search, FakeVotes({}))
    assert len(search.calls) == SEARCH_FAILURE_STREAK
    assert _rows(lay.labels) == []


def test_a_search_that_works_resets_the_failure_count(lay: Layout) -> None:
    fails = [_entry(i, "Gone", f"Song {i}") for i in range(1, 19)]
    search = FakeSearch({f"Gone Song {i}": YouTubeError("no network") for i in range(1, 19)})
    entries = [*fails[:9], _entry(99), *fails[9:]]
    report = _run(entries, lay, search, FakeVotes({}))
    assert report == LabelReport(labelled=1, good=0, skipped=18, stopped_for=None)


def test_a_row_cut_short_does_not_swallow_the_next_row(lay: Layout) -> None:
    lay.labels.write_text('{"song_id": "lmd-cut", "lab', encoding="utf-8")
    search = FakeSearch({"The Beatles Hey Jude": [_upload("a", "Hey Jude")]})
    _run([_entry(1)], lay, search, FakeVotes({"a": GOOD}))
    lines = lay.labels.read_text(encoding="utf-8").splitlines()
    assert lines[0] == '{"song_id": "lmd-cut", "lab' and len(lines) == 2
    assert read_labels(lay.labels) == {"lmd-000000000001": "good"}
