"""The corpus state store: candidates, ratings, fetch order and daily counters."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from music_decoder.corpus import state as state_mod
from music_decoder.corpus.state import Candidate, State, Status, layout


def _cand(video_id: str, bucket: str = "hindi", norm_key: str = "t") -> Candidate:
    return Candidate(video_id, bucket, "T", "C", 200.0, "q", norm_key)


def _passed(st: State, video_id: str, views: int, **kw: str) -> None:
    st.add_candidates([_cand(video_id, **kw)])
    st.record_rating(video_id, views, 1_000, 5, passed=True)


def test_candidates_insert_once_and_rate(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    c = Candidate("abcdefghijk", "hindi", "T", "C", 200.0, "q", "t")
    assert st.add_candidates([c, c]) == 1
    assert st.next_unrated(10) == ["abcdefghijk"]
    st.record_rating("abcdefghijk", 60_000, 1_000, 5, passed=True)
    assert st.next_unrated(10) == [] and st.get("abcdefghijk").status == Status.PASSED
    row = st.get("abcdefghijk")
    assert (row.views, row.likes, row.dislikes, row.attempts) == (60_000, 1_000, 5, 0)


def test_failed_rating_and_limit(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    assert st.add_candidates([_cand("a"), _cand("b"), _cand("c")]) == 3
    assert st.next_unrated(2) == ["a", "b"]
    st.record_rating("a", 10, 1, 1, passed=False)
    assert st.get("a").status == Status.FAILED_BAR
    assert st.next_unrated(10) == ["b", "c"]


def test_next_to_fetch_keeps_best_viewed_per_song(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    _passed(st, "low", 70_000, norm_key="song")
    _passed(st, "high", 90_000, norm_key="song")
    _passed(st, "tried", 95_000, norm_key="other")
    st.bump_attempts("tried")
    assert st.bump_attempts("tried") == 2
    assert st.next_to_fetch("hindi", 10) == ["high"]
    assert st.get("low").status == Status.DUPLICATE
    assert st.get("tried").status == Status.PASSED


def test_next_to_fetch_filters_bucket_and_orders_by_views(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    _passed(st, "w", 99_000, bucket="world", norm_key="w")
    _passed(st, "h1", 60_000, norm_key="h1")
    _passed(st, "h2", 80_000, norm_key="h2")
    assert st.next_to_fetch("hindi", 10) == ["h2", "h1"]
    assert st.next_to_fetch("hindi", 1) == ["h2"]
    assert st.next_to_fetch("world", 10) == ["w"]


def test_next_to_fetch_drops_songs_already_analyzed(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    _passed(st, "first", 60_000, norm_key="song")
    st.mark("first", Status.EXTRACTED)
    _passed(st, "again", 90_000, norm_key="song")
    assert st.next_to_fetch("hindi", 10) == []
    assert st.get("again").status == Status.DUPLICATE


def test_next_to_fetch_never_groups_empty_keys(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    _passed(st, "a", 60_000, norm_key="")
    _passed(st, "b", 70_000, norm_key="")
    assert st.next_to_fetch("hindi", 10) == ["b", "a"]


def test_mark_sets_status_and_reason(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    st.add_candidates([_cand("a")])
    st.mark("a", Status.GATED_OUT, "coverage")
    row = st.get("a")
    assert (row.status, row.reason) == (Status.GATED_OUT, "coverage")
    st.mark("a", Status.EXTRACTED)
    assert st.get("a").reason is None


def test_unknown_video_raises(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    with pytest.raises(KeyError):
        st.get("nope")
    with pytest.raises(KeyError):
        st.mark("nope", Status.UNAVAILABLE)
    with pytest.raises(KeyError):
        st.bump_attempts("nope")
    with pytest.raises(KeyError):
        st.record_rating("nope", 1, 1, 1, passed=False)


def test_counts_by_bucket_and_status(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    st.add_candidates([_cand("a"), _cand("b"), _cand("c", bucket="world")])
    st.mark("b", Status.UNAVAILABLE)
    assert st.counts() == {
        "hindi": {"candidate": 1, "unavailable": 1},
        "world": {"candidate": 1},
    }


def test_daily_counters_reset_by_utc_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st = State.open(tmp_path / "s.sqlite")
    monkeypatch.setattr(state_mod, "_now", lambda: datetime(2026, 12, 22, 23, 59, tzinfo=UTC))
    for _ in range(3):
        st.log_today("rating")
    st.log_today("download")
    assert st.count_today("rating") == 3 and st.count_today("download") == 1
    monkeypatch.setattr(state_mod, "_now", lambda: datetime(2026, 12, 23, 0, 1, tzinfo=UTC))
    assert st.count_today("rating") == 0


def test_state_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "s.sqlite"
    st = State.open(path)
    st.add_candidates([_cand("a"), _cand("b")])
    st.record_rating("a", 60_000, 1_000, 5, passed=True)
    st.log_today("rating")
    st.close()
    again = State.open(path)
    assert again.get("a").status == Status.PASSED
    assert again.next_unrated(10) == ["b"]
    assert again.count_today("rating") == 1
    assert again.add_candidates([_cand("a")]) == 0


def test_layout_creates_folders(tmp_path: Path) -> None:
    lay = layout(tmp_path / "root")
    assert lay.state == tmp_path / "root" / "state.sqlite"
    for folder in (lay.root, lay.analysis, lay.songs, lay.eval, lay.tmp):
        assert folder.is_dir()
    assert state_mod.DEFAULT_ROOT == Path.home() / ".music-decoder" / "datasets" / "youtube-good"


def test_queries_run_are_kept_per_bucket(tmp_path: Path) -> None:
    path = tmp_path / "s.sqlite"
    st = State.open(path)
    assert st.queries_run("hindi") == set()
    st.record_query("hindi", "bollywood songs 2020", results=100, added=37)
    st.record_query("world", "pop songs 2020", results=90, added=40)
    st.record_query("hindi", "bollywood songs 2020", results=100, added=0)  # a rerun
    st.close()
    again = State.open(path)
    assert again.queries_run("hindi") == {"bollywood songs 2020"}
    assert again.queries_run("world") == {"pop songs 2020"}


def test_forget_queries_lets_them_run_again(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    st.record_query("hindi", "a", results=0, added=0)
    st.record_query("hindi", "b", results=0, added=0)
    st.record_query("world", "a", results=0, added=0)
    st.forget_queries([("hindi", "a"), ("world", "a"), ("world", "never run")])
    assert st.queries_run("hindi") == {"b"}
    assert st.queries_run("world") == set()


def test_drop_attempt_gives_an_attempt_back(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    st.add_candidates([Candidate("v", "hindi", "T", "C", 200.0, "q", "k")])
    st.bump_attempts("v")
    st.drop_attempt("v")
    assert st.get("v").attempts == 0
    st.drop_attempt("v")
    assert st.get("v").attempts == 0


def test_passed_and_tried_lists_passed_videos_fetched_before(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    for vid in ("never", "once", "twice", "done"):
        _passed(st, vid, 10, norm_key=vid)
    st.bump_attempts("once")
    st.bump_attempts("twice")
    st.bump_attempts("twice")
    st.bump_attempts("done")
    st.mark("done", Status.ANALYZED)
    assert st.passed_and_tried() == [("once", 1), ("twice", 2)]


def test_siblings_are_other_uploads_of_the_song_in_a_status(tmp_path: Path) -> None:
    st = State.open(tmp_path / "s.sqlite")
    for vid, key in (("a", "song"), ("b", "song"), ("c", "song"), ("d", "other"), ("e", "")):
        _passed(st, vid, 10, norm_key=key)
    _passed(st, "f", 10, norm_key="")
    for vid in "bcdf":
        st.mark(vid, Status.EXTRACTED)
    st.mark("c", Status.GATED_OUT)
    assert [r.video_id for r in st.siblings("a", Status.EXTRACTED)] == ["b"]
    assert st.siblings("e", Status.EXTRACTED) == []  # an empty key never groups
