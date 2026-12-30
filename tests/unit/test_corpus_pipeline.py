"""The resumable corpus pipeline, with search, rating, download and analysis faked."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import random
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from music_decoder.corpus import candidates, pipeline
from music_decoder.corpus.analysis import Analysis, load_analysis, save_analysis
from music_decoder.corpus.download import DAILY_DOWNLOADS, DurationOutOfRange
from music_decoder.corpus.gates import DEFAULT_GATES, GateConfig
from music_decoder.corpus.record import song_from_dict
from music_decoder.corpus.state import Candidate, Layout, State, Status, layout
from music_decoder.errors import YouTubeError
from music_decoder.ingest.youtube import BotBlocked

ROOT = Path(__file__).resolve().parents[2]
_HOP = 0.01
_BEAT = 0.5  # 120 bpm
_SCALE = (60, 62, 64, 65, 67, 65, 64, 62)


def _analysis(video_id: str = "vid", *, beats: int = 120, meter: int = 4) -> Analysis:
    """A sung line of one note per beat, a short gap after each, over ``beats`` beats."""
    beat_times = 1.0 + _BEAT * np.arange(beats)
    n = round((beat_times[-1] + 2.0) / _HOP)
    f0 = np.full(n, np.nan, dtype=np.float32)
    prob = np.zeros(n, dtype=np.uint8)
    bp = []
    for i, t in enumerate(beat_times[:-1]):
        lo, hi = round(t / _HOP), round((t + _BEAT - 0.06) / _HOP)
        f0[lo:hi] = _SCALE[i % len(_SCALE)]
        prob[lo:hi] = 230
        bp.append((t, t + _BEAT - 0.06, _SCALE[i % len(_SCALE)] + 2, 0.8))
    return Analysis(
        video_id=video_id,
        duration_s=n * _HOP,
        contour_hop_s=_HOP,
        f0_midi=f0,
        voiced_prob=prob,
        bp_notes=np.asarray(bp, dtype=np.float32),
        beat_times_s=beat_times,
        downbeat_times_s=beat_times[::4].copy(),
        meter=meter,
        tempo_bpm=120.0,
        key_tonic_pc=0,
        key_mode="major",
        key_margin=0.3,
        chords=[(0.0, float(beat_times[-1]), 0, "maj")],
    )


def _setup(tmp_path: Path) -> tuple[State, Layout]:
    lay = layout(tmp_path / "root")
    return State.open(lay.state), lay


def _add(
    st: State,
    vid: str,
    *,
    bucket: str = "hindi",
    key: str | None = None,
    views: int = 100_000,
    status: Status = Status.PASSED,
) -> None:
    st.add_candidates([Candidate(vid, bucket, f"Song {vid}", "C", 200.0, "q", key or vid)])
    if status is not Status.CANDIDATE:
        st.record_rating(vid, views, 10_000, 1, True)
        st.mark(vid, status)


class _Fakes:
    """A download that writes a dummy file and an analysis that returns ``_analysis``."""

    def __init__(self, *, analyze_error: BaseException | None = None) -> None:
        self.downloads: list[str] = []
        self.analyses: list[str] = []
        self.tmp_dirs: list[tuple[Path, bool]] = []
        self.analyze_error = analyze_error

    def download(self, video_id: str, dest: Path, *, cookies: object = None) -> Path:
        self.downloads.append(video_id)
        path = dest / f"{video_id}.wav"
        path.write_bytes(b"audio")
        return path

    def analyze(self, wav: Path, video_id: str, *, tmp_dir: Path | None = None) -> Analysis:
        self.analyses.append(video_id)
        assert tmp_dir is not None
        self.tmp_dirs.append((tmp_dir, tmp_dir.is_dir()))
        (tmp_dir / "vocals.wav").write_bytes(b"stem")
        if self.analyze_error is not None:
            raise self.analyze_error
        return _analysis(video_id)


def _fetch(st: State, lay: Layout, vid: str, fakes: _Fakes) -> Status:
    return pipeline.fetch_one(
        st, lay, vid, cookies=None, download=fakes.download, analyze=fakes.analyze
    )


# --- fetch_one ---------------------------------------------------------------------------


def test_fetch_one_saves_the_analysis_and_keeps_no_audio(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _add(st, "a")
    fakes = _Fakes()
    assert _fetch(st, lay, "a", fakes) is Status.ANALYZED
    assert st.get("a").status is Status.ANALYZED
    assert st.get("a").attempts == 1
    assert load_analysis(lay.analysis / "a.npz").video_id == "a"
    assert fakes.tmp_dirs == [(lay.tmp / "a", True)]
    assert list(lay.tmp.iterdir()) == []
    assert st.count_today("download") == 1


def test_a_crash_in_analysis_is_retried_once_and_leaves_no_tmp(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _add(st, "a")
    fakes = _Fakes(analyze_error=RuntimeError("demucs broke"))
    assert _fetch(st, lay, "a", fakes) is Status.PASSED
    row = st.get("a")
    assert (row.status, row.attempts) == (Status.PASSED, 1)
    assert row.reason == "RuntimeError: demucs broke"
    assert list(lay.tmp.iterdir()) == []
    assert st.next_to_fetch("hindi", 5) == ["a"]

    assert _fetch(st, lay, "a", fakes) is Status.ANALYSIS_FAILED
    row = st.get("a")
    assert (row.status, row.attempts) == (Status.ANALYSIS_FAILED, 2)
    assert row.reason == "RuntimeError: demucs broke"
    assert list(lay.tmp.iterdir()) == []
    assert not (lay.analysis / "a.npz").exists()


def test_a_third_try_is_never_made(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _add(st, "a")
    fakes = _Fakes(analyze_error=ValueError("bad"))
    counts = pipeline.fetch_some(
        st,
        lay,
        limit=10,
        cookies=None,
        sleep=lambda s: None,
        download=fakes.download,
        analyze=fakes.analyze,
    )
    assert fakes.analyses == ["a", "a"]
    assert counts == {"analysis_failed": 1, "passed": 1}
    assert st.get("a").status is Status.ANALYSIS_FAILED


def test_a_song_killed_mid_analysis_is_retried_once(tmp_path: Path) -> None:
    """Review Focus 4: the kill leaves the row PASSED with one attempt; one more try is made."""
    st, lay = _setup(tmp_path)
    _add(st, "a")
    fakes = _Fakes(analyze_error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        _fetch(st, lay, "a", fakes)
    (lay.tmp / "a").mkdir()  # as a SIGKILL would leave it
    (lay.tmp / "a" / "a.wav").write_bytes(b"audio")
    assert (st.get("a").status, st.get("a").attempts) == (Status.PASSED, 1)

    script = _script()
    assert script.main(["status", "--root", str(lay.root)]) == 0
    assert list(lay.tmp.iterdir()) == []

    fakes.analyze_error = OSError("disk")
    assert _fetch(st, lay, "a", fakes) is Status.ANALYSIS_FAILED
    assert st.next_to_fetch("hindi", 5) == []


def test_a_download_failure_names_the_exception(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _add(st, "a")

    def broken(video_id: str, dest: Path, *, cookies: object = None) -> Path:
        (dest / "a.part").write_bytes(b"half")
        raise YouTubeError("HTTP 403")

    for expected in (Status.PASSED, Status.DOWNLOAD_FAILED):
        status = pipeline.fetch_one(
            st, lay, "a", cookies=None, download=broken, analyze=_Fakes().analyze
        )
        assert status is expected
        assert list(lay.tmp.iterdir()) == []
    assert st.get("a").reason == "YouTubeError: HTTP 403"


def test_bot_blocked_propagates_from_fetch_one(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _add(st, "a")

    def blocked(video_id: str, dest: Path, *, cookies: object = None) -> Path:
        raise BotBlocked("Sign in to confirm you're not a bot")

    with pytest.raises(BotBlocked):
        pipeline.fetch_one(st, lay, "a", cookies=None, download=blocked, analyze=_Fakes().analyze)
    assert list(lay.tmp.iterdir()) == []


def test_a_bot_block_does_not_use_up_an_attempt(tmp_path: Path) -> None:
    """R24: the block is YouTube's, not the song's."""
    st, lay = _setup(tmp_path)
    _add(st, "a")
    fakes = _Fakes(analyze_error=RuntimeError("x"))
    _fetch(st, lay, "a", fakes)  # one real failed attempt

    def blocked(video_id: str, dest: Path, *, cookies: object = None) -> Path:
        raise BotBlocked("Sign in to confirm you're not a bot")

    for _ in range(3):
        with pytest.raises(BotBlocked):
            pipeline.fetch_one(st, lay, "a", cookies=None, download=blocked, analyze=fakes.analyze)
    row = st.get("a")
    assert (row.status, row.attempts) == (Status.PASSED, 1)
    assert st.next_to_fetch("hindi", 5) == ["a"]


def test_a_failed_upload_revives_its_best_duplicate(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _add(st, "best", key="song", views=900_000)
    _add(st, "second", key="song", views=500_000)
    _add(st, "third", key="song", views=200_000)
    assert st.next_to_fetch("hindi", 5) == ["best"]
    assert st.get("second").status is Status.DUPLICATE
    fakes = _Fakes(analyze_error=RuntimeError("x"))
    _fetch(st, lay, "best", fakes)
    _fetch(st, lay, "best", fakes)
    assert st.get("second").status is Status.PASSED
    assert st.get("third").status is Status.DUPLICATE
    assert st.next_to_fetch("hindi", 5) == ["second"]


def test_fetch_some_keeps_the_daily_cap_and_a_random_gap(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    for vid in ("a", "b", "c"):
        _add(st, vid)
    fakes = _Fakes()
    sleeps: list[float] = []
    pipeline.fetch_some(
        st,
        lay,
        limit=10,
        cookies=None,
        sleep=sleeps.append,
        rng=random.Random(1),
        download=fakes.download,
        analyze=fakes.analyze,
    )
    assert len(fakes.downloads) == 3
    assert len(sleeps) == 2
    assert all(5.0 <= s <= 30.0 for s in sleeps)

    _add(st, "d")
    for _ in range(DAILY_DOWNLOADS - st.count_today("download")):
        st.log_today("download")
    pipeline.fetch_some(
        st, lay, limit=10, cookies=None, download=fakes.download, analyze=fakes.analyze
    )
    assert "d" not in fakes.downloads


def _fetch_all(st: State, lay: Layout, download: Callable[..., Path]) -> dict[str, int]:
    return pipeline.fetch_some(
        st,
        lay,
        limit=None,
        cookies=None,
        sleep=lambda s: None,
        rng=random.Random(0),
        download=download,
        analyze=_Fakes().analyze,
    )


def test_a_song_killed_on_both_attempts_fails_and_revives_its_duplicate(tmp_path: Path) -> None:
    """M1: two kills used to leave the song PASSED for ever, its duplicate never revived."""
    st, lay = _setup(tmp_path)
    _add(st, "a", key="song", views=900_000)
    _add(st, "b", key="song", views=500_000)
    assert st.next_to_fetch("hindi", 5) == ["a"]
    st.bump_attempts("a")  # killed on the first attempt
    st.bump_attempts("a")  # and on the second
    assert st.next_to_fetch("hindi", 5) == []
    fakes = _Fakes()
    assert _fetch_all(st, lay, fakes.download) == {"analyzed": 1}
    assert (st.get("a").status, st.get("a").reason) == (Status.DOWNLOAD_FAILED, "interrupted")
    assert fakes.downloads == ["b"]
    assert st.get("b").status is Status.ANALYZED


def test_a_song_killed_after_its_analysis_was_saved_is_not_downloaded_again(
    tmp_path: Path,
) -> None:
    st, lay = _setup(tmp_path)
    _add(st, "a")
    st.bump_attempts("a")
    save_analysis(_analysis("a"), lay.analysis / "a.npz")  # killed before it was marked
    _add(st, "torn")
    st.bump_attempts("torn")
    st.bump_attempts("torn")
    (lay.analysis / "torn.npz").write_bytes(b"half written")
    fakes = _Fakes()
    assert _fetch_all(st, lay, fakes.download) == {}
    assert fakes.downloads == []
    assert st.get("a").status is Status.ANALYZED
    assert st.get("torn").status is Status.DOWNLOAD_FAILED


@pytest.mark.usefixtures("few_queries")
def test_run_settles_a_song_killed_twice_before_anything_else(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _add(st, "a", key="song", views=900_000)
    _add(st, "b", key="song", views=500_000, status=Status.DUPLICATE)
    st.bump_attempts("a")
    st.bump_attempts("a")
    _add(st, "c", bucket="world")  # balances the buckets, so hindi is fetched next
    st.bump_attempts("c")
    save_analysis(_analysis("c"), lay.analysis / "c.npz")
    fakes = _Fakes()
    report, _ = _run(st, lay, _Searcher(), fakes, target=2)
    assert report.stopped_for == "target"
    assert st.get("a").status is Status.DOWNLOAD_FAILED
    assert st.get("b").status is Status.EXTRACTED and st.get("c").status is Status.EXTRACTED
    assert fakes.downloads == ["b"]


def test_an_age_restricted_song_fails_and_revives_its_duplicate(tmp_path: Path) -> None:
    """R33: it used to raise BotBlocked (exit 3) with its attempt given back, so every rerun
    stopped on the same song."""
    st, lay = _setup(tmp_path)
    _add(st, "adult", key="song", views=900_000)
    _add(st, "other", key="song", views=500_000)
    fakes = _Fakes()

    def age_check(video_id: str, dest: Path, *, cookies: object = None) -> Path:
        if video_id == "adult":
            raise YouTubeError(
                "YouTube download failed: ERROR: [youtube] adult: Sign in to confirm your age."
            )
        return fakes.download(video_id, dest)

    assert _fetch_all(st, lay, age_check) == {"passed": 1, "download_failed": 1, "analyzed": 1}
    assert st.get("adult").status is Status.DOWNLOAD_FAILED
    assert "confirm your age" in (st.get("adult").reason or "")
    assert st.get("other").status is Status.ANALYZED


RATE_LIMITED = (
    "ERROR: [youtube] x: Video unavailable. This content isn't available, try again later."
    " The current session has been rate-limited by YouTube for up to an hour."
)  # yt-dlp 2026.08.19, extractor/youtube/_video.py


@pytest.mark.usefixtures("few_queries")
def test_the_session_rate_limit_stops_the_run_as_a_block(tmp_path: Path) -> None:
    """N1: through the real download path, the rate limit is a block: the run stops (exit 3)
    at the first song, whose attempt is given back (R24), instead of failing songs for good."""
    from unittest import mock

    import yt_dlp

    from music_decoder.corpus import download as corpus_download

    st, lay = _setup(tmp_path)
    vid = "dQw4w9WgXcQ"  # fetch_audio needs a real-looking id
    _add(st, vid, views=900_000)
    fakes = _Fakes()

    def real_download(video_id: str, dest: Path, *, cookies: object = None) -> Path:
        return corpus_download.download(video_id, dest, cookies=None)

    fakes.download = real_download  # type: ignore[method-assign]
    with mock.patch("yt_dlp.YoutubeDL") as ydl_cls:
        ydl = ydl_cls.return_value.__enter__.return_value
        ydl.download.side_effect = yt_dlp.utils.DownloadError(RATE_LIMITED)
        report, _ = _run(st, lay, _Searcher(), fakes)
    assert report.stopped_for == "blocked"
    assert "rate-limited" in report.message
    assert report.fetched == 0
    assert (st.get(vid).status, st.get(vid).attempts) == (Status.PASSED, 0)
    assert not st.ids_with_status([Status.DOWNLOAD_FAILED, Status.ANALYSIS_FAILED])


def test_the_rate_limit_text_is_never_a_video_s_verdict() -> None:
    """Should it ever arrive as a plain YouTubeError, it counts toward the failure streak."""
    assert not pipeline._per_video(YouTubeError(f"YouTube download failed: {RATE_LIMITED}"))
    assert pipeline._per_video(YouTubeError("YouTube download failed: ERROR: x: Video unavailable"))


def test_failures_in_a_row_stop_fetching_and_give_their_attempts_back(tmp_path: Path) -> None:
    """I1: an outage or a broken yt-dlp must not fail the queue for good."""
    st, lay = _setup(tmp_path)
    for i, vid in enumerate("abcdef"):
        _add(st, vid, views=900_000 - i)
    _add(st, "a2", key="a", views=1)  # a's other upload, revived when a fails for good
    tried: list[str] = []

    def offline(video_id: str, dest: Path, *, cookies: object = None) -> Path:
        tried.append(video_id)
        raise YouTubeError("YouTube download failed: Unable to download webpage")

    with pytest.raises(pipeline.KeepsFailing, match=f"{pipeline.FAILURE_STREAK} songs in a row"):
        _fetch_all(st, lay, offline)
    # five songs, each retried at once: a song that always fails counts once
    assert tried == ["a", "a", "b", "b", "c", "c", "d", "d", "e"]
    for vid in "abcdef":
        row = st.get(vid)
        assert (row.status, row.attempts) == (Status.PASSED, 0), vid
    assert st.get("b").reason == "YouTubeError: YouTube download failed: Unable to download webpage"
    assert st.next_to_fetch("hindi", 10) == list("abcdef")
    assert st.get("a2").status is Status.DUPLICATE
    assert st.count_today("download") == 9  # the downloads were made; only the attempts go back


def test_a_success_clears_the_failure_streak(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    order = ["f1", "f2", "f3", "f4", "ok", "f5", "f6", "f7", "f8"]
    for i, vid in enumerate(order):
        _add(st, vid, views=900_000 - i)
    fakes = _Fakes()

    def flaky(video_id: str, dest: Path, *, cookies: object = None) -> Path:
        if video_id != "ok":
            raise YouTubeError("HTTP Error 503")
        return fakes.download(video_id, dest)

    assert pipeline.FAILURE_STREAK == 5
    counts = _fetch_all(st, lay, flaky)  # 4 songs fail, one succeeds, 4 fail: never 5 in a row
    assert counts == {"passed": 8, "download_failed": 8, "analyzed": 1}
    assert st.get("ok").status is Status.ANALYZED
    assert st.get("f8").status is Status.DOWNLOAD_FAILED


@pytest.mark.parametrize(
    "error",
    [
        DurationOutOfRange("x lasts 61 s, outside 120-420 s"),
        YouTubeError("YouTube download failed: ERROR: [youtube] x: Video unavailable"),
        YouTubeError("YouTube download failed: ERROR: [youtube] x: Private video"),
        YouTubeError(  # R33: an age check is the video's verdict
            "YouTube download failed: ERROR: [youtube] x: Sign in to confirm your age."
            " This video may be inappropriate for some users."
        ),
    ],
)
def test_a_video_s_own_verdict_does_not_count_toward_the_streak(
    tmp_path: Path, error: Exception
) -> None:
    st, lay = _setup(tmp_path)
    for i in range(6):  # more than FAILURE_STREAK songs
        _add(st, f"v{i}", views=900_000 - i)

    def verdict(video_id: str, dest: Path, *, cookies: object = None) -> Path:
        raise error

    assert _fetch_all(st, lay, verdict) == {"passed": 6, "download_failed": 6}
    assert all(st.get(f"v{i}").status is Status.DOWNLOAD_FAILED for i in range(6))


# --- extract_all ---------------------------------------------------------------------------


def _analyzed(st: State, lay: Layout, vid: str, *, bucket: str = "hindi", meter: int = 4) -> None:
    _add(st, vid, bucket=bucket, status=Status.ANALYZED)
    save_analysis(_analysis(vid, meter=meter), lay.analysis / f"{vid}.npz")


def _record(lay: Layout, vid: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((lay.songs / f"yt-{vid}.json").read_text(encoding="utf-8"))
    return data


def test_extract_all_writes_records_and_gates_out(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _analyzed(st, lay, "good", bucket="world")
    _analyzed(st, lay, "waltz", meter=3)
    counts = pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=True)
    assert counts["extracted"] == 1 and counts["gated_out"] == 1
    assert counts["gate:meter"] == 1
    assert st.get("good").status is Status.EXTRACTED
    assert (st.get("waltz").status, st.get("waltz").reason) == (Status.GATED_OUT, "meter")
    assert not (lay.songs / "yt-waltz.json").exists()
    rec = _record(lay, "good")
    song, extra = song_from_dict(rec)
    assert song.name == "yt-good" and song.phrases
    assert extra["bucket"] == "world"
    assert (extra["views"], extra["likes"], extra["dislikes"]) == (100_000, 10_000, 1)
    assert extra["method"] == "contour"
    assert extra["gates"]["measures"]["coverage"] == 1.0
    assert extra["gates"]["config"]["min_coverage"] == DEFAULT_GATES.min_coverage


def test_extract_all_only_new_skips_extracted_songs(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _analyzed(st, lay, "a")
    pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=True)
    counts = pipeline.extract_all(st, lay, method="basic-pitch", gates=DEFAULT_GATES, only_new=True)
    assert counts["extracted"] == 0
    assert _record(lay, "a")["extra"]["method"] == "contour"


def test_extract_all_rewrites_records_after_a_method_change(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _analyzed(st, lay, "a")
    _analyzed(st, lay, "b")
    pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=True)
    before = _record(lay, "a")
    counts = pipeline.extract_all(
        st, lay, method="basic-pitch", gates=DEFAULT_GATES, only_new=False
    )
    assert counts["extracted"] == 2
    after = _record(lay, "a")
    assert after["extra"]["method"] == "basic-pitch"
    assert after["notes"] != before["notes"]  # the faked basic-pitch line sits a tone higher

    strict = GateConfig(min_coverage=1.01)
    counts = pipeline.extract_all(st, lay, method="contour", gates=strict, only_new=False)
    assert counts["gated_out"] == 2
    assert st.get("a").status is Status.GATED_OUT
    assert list(lay.songs.iterdir()) == []


def _upload(st: State, lay: Layout, vid: str, *, views: int) -> None:
    """An analysed upload of the song ``song``."""
    _add(st, vid, key="song", views=views, status=Status.ANALYZED)
    save_analysis(_analysis(vid), lay.analysis / f"{vid}.npz")


def test_a_revival_then_a_looser_extract_all_keeps_one_record_per_song(tmp_path: Path) -> None:
    """T8 #15: the gated-out upload passing a looser re-extraction used to give two records."""
    st, lay = _setup(tmp_path)
    _upload(st, lay, "best", views=900_000)
    _add(st, "next", key="song", views=500_000, status=Status.DUPLICATE)
    strict = GateConfig(min_coverage=1.01)
    pipeline.extract_all(st, lay, method="contour", gates=strict, only_new=True)
    assert st.get("best").status is Status.GATED_OUT
    assert st.get("next").status is Status.PASSED  # revived, then fetched
    st.mark("next", Status.ANALYZED)
    save_analysis(_analysis("next"), lay.analysis / "next.npz")
    pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=True)
    assert st.get("next").status is Status.EXTRACTED

    counts = pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=False)
    assert counts["extracted"] == 1
    assert st.get("best").status is Status.EXTRACTED
    assert (st.get("next").status, st.get("next").reason) == (Status.DUPLICATE, "duplicate of best")
    assert [p.name for p in lay.songs.iterdir()] == ["yt-best.json"]


@pytest.mark.parametrize("views", [(900_000, 500_000), (500_000, 900_000)])
def test_two_uploads_of_one_song_extract_to_the_more_viewed_one(
    tmp_path: Path, views: tuple[int, int]
) -> None:
    st, lay = _setup(tmp_path)
    _upload(st, lay, "a", views=views[0])
    _upload(st, lay, "b", views=views[1])
    keep, drop = ("a", "b") if views[0] > views[1] else ("b", "a")
    counts = pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=True)
    assert (counts["extracted"], counts["duplicate"]) == (1, 1)
    assert st.get(keep).status is Status.EXTRACTED
    assert st.get(drop).status is Status.DUPLICATE
    assert [p.name for p in lay.songs.iterdir()] == [f"yt-{keep}.json"]


def test_a_gated_out_song_revives_its_duplicate(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _analyzed(st, lay, "waltz", meter=3)
    st.add_candidates([Candidate("other", "hindi", "T", "C", 200.0, "q", "waltz")])
    st.mark("other", Status.DUPLICATE)
    pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=True)
    assert st.get("other").status is Status.PASSED


def test_a_missing_analysis_fails_the_song_not_the_run(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _add(st, "gone", status=Status.ANALYZED)
    _analyzed(st, lay, "ok")
    counts = pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=True)
    assert counts["failed"] == 1 and counts["extracted"] == 1
    assert st.get("gone").status is Status.ANALYSIS_FAILED
    assert (st.get("gone").reason or "").startswith("FileNotFoundError")


def test_a_song_that_fails_to_extract_stays_analyzed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R27: the analysis is fine, so the song keeps it and a later extract retries it."""
    st, lay = _setup(tmp_path)
    _analyzed(st, lay, "a")
    st.add_candidates([Candidate("other", "hindi", "T", "C", 200.0, "q", "a")])
    st.mark("other", Status.DUPLICATE)
    pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=True)
    assert (lay.songs / "yt-a.json").exists()

    def broken(a: Analysis, method: str) -> Any:
        raise ValueError("no grid")

    monkeypatch.setattr(pipeline, "extract", broken)
    counts = pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=False)
    assert counts["failed"] == 1
    row = st.get("a")
    assert (row.status, row.reason) == (Status.ANALYZED, "ValueError: no grid")
    assert st.get("other").status is Status.DUPLICATE
    assert (lay.analysis / "a.npz").exists()
    assert not (lay.songs / "yt-a.json").exists()

    monkeypatch.undo()
    counts = pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=True)
    assert counts["extracted"] == 1
    assert (st.get("a").status, st.get("a").reason) == (Status.EXTRACTED, None)


# --- pick_bucket, method, status ---------------------------------------------------------------


@pytest.mark.parametrize(
    "counts,bucket",
    [
        ({}, "hindi"),
        ({"hindi": {"extracted": 3}, "world": {"extracted": 3}}, "hindi"),
        ({"hindi": {"extracted": 4}, "world": {"extracted": 3}}, "world"),
        ({"hindi": {"extracted": 2, "passed": 50}, "world": {"extracted": 3}}, "hindi"),
        ({"world": {"extracted": 1}}, "hindi"),
    ],
)
def test_pick_bucket_balances_extracted_songs(
    counts: dict[str, dict[str, int]], bucket: str
) -> None:
    assert pipeline.pick_bucket(counts) == bucket


def test_the_method_defaults_to_contour_until_the_reference_check_writes_one(
    tmp_path: Path,
) -> None:
    assert pipeline.load_method(tmp_path) == "contour"
    (tmp_path / "method.json").write_text(json.dumps({"method": "basic-pitch", "score": 0.7}))
    assert pipeline.load_method(tmp_path) == "basic-pitch"
    (tmp_path / "method.json").write_text(json.dumps({"method": "crepe"}))
    with pytest.raises(ValueError, match="crepe"):
        pipeline.load_method(tmp_path)


def test_status_text_counts_each_bucket(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _analyzed(st, lay, "a")
    _add(st, "b", bucket="world", status=Status.CANDIDATE)
    pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=True)
    text = pipeline.status_text(st)
    assert "hindi" in text and "world" in text
    assert "extracted: 1" in text
    assert "candidate: 1" in text
    assert "Hindi share of extracted: 100%" in text


# --- run ---------------------------------------------------------------------------------


class _Searcher:
    """Each query yields ``per`` fresh results (or what ``answer`` says)."""

    def __init__(self, per: int = 3, answer: Callable[[str], list[dict[str, Any]]] | None = None):
        self.queries: list[str] = []
        self._per = per
        self._answer = answer

    def __call__(self, query: str, n: int) -> list[dict[str, Any]]:
        self.queries.append(query)
        if self._answer is not None:
            return self._answer(query)
        i = len(self.queries)
        title = f"Tune {i} | Film {i}"
        return [
            {"id": f"v{i}x{j}", "title": f"{title} {j}", "channel": "L", "duration": 200}
            for j in range(self._per)
        ]


class _Resp:
    status_code = 200

    def json(self) -> dict[str, Any]:
        return {"viewCount": 80_000, "likes": 9_000, "dislikes": 2, "deleted": False}

    def raise_for_status(self) -> None:
        pass


class _Session:
    def __init__(self) -> None:
        self.calls = 0

    def get(self, url: str, **kw: Any) -> _Resp:
        self.calls += 1
        return _Resp()


@pytest.fixture
def few_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = {
        bucket: {
            "templates": [f"{bucket} songs {{year}}"],
            "fills": {},
            "years": [2001, 2002],
            "broaden_years": [1999] if bucket == "hindi" else [],
        }
        for bucket in ("hindi", "world")
    }
    monkeypatch.setattr(candidates, "load_queries", lambda: spec)


def _run(st: State, lay: Layout, searcher: _Searcher, fakes: _Fakes, **kw: Any) -> Any:
    sleeps: list[float] = []
    report = pipeline.run(
        st,
        lay,
        cookies=None,
        method="contour",
        gates=DEFAULT_GATES,
        clock=lambda: datetime(2026, 12, 22, 12, tzinfo=UTC),
        sleep=sleeps.append,
        rng=random.Random(0),
        runner=searcher,
        session=_Session(),  # type: ignore[arg-type]
        download=fakes.download,
        analyze=fakes.analyze,
        **kw,
    )
    return report, sleeps


@pytest.mark.usefixtures("few_queries")
def test_run_stops_at_the_target(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    fakes = _Fakes()
    report, _ = _run(st, lay, _Searcher(), fakes, target=4)
    assert report.stopped_for == "target"
    assert report.extracted == 4
    assert st.counts()["hindi"]["extracted"] == 2
    assert st.counts()["world"]["extracted"] == 2
    assert len(list(lay.songs.iterdir())) == 4
    assert list(lay.tmp.iterdir()) == []


@pytest.mark.usefixtures("few_queries")
def test_run_broadens_hindi_then_stops_when_everything_is_used_up(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    searcher = _Searcher(per=1)
    report, _ = _run(st, lay, searcher, _Fakes(), target=100)
    assert report.stopped_for == "exhausted"
    hindi = ["hindi songs 2001", "hindi songs 2002", "hindi songs 1999"]
    assert sorted(searcher.queries) == sorted([*hindi, "world songs 2001", "world songs 2002"])
    assert report.extracted == 5


@pytest.mark.usefixtures("few_queries")
def test_run_extracts_a_song_an_earlier_run_left_analyzed(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    _analyzed(st, lay, "left")
    searcher = _Searcher()
    report, _ = _run(st, lay, searcher, _Fakes(), target=1)
    assert report.stopped_for == "target"
    assert st.get("left").status is Status.EXTRACTED
    assert searcher.queries == []


@pytest.mark.usefixtures("few_queries")
def test_run_retries_a_failed_extraction_before_it_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st, lay = _setup(tmp_path)
    write = pipeline.write_record
    calls: list[str] = []

    def flaky(path: Path, song: Any, extra: Any) -> None:
        calls.append(path.name)
        if len(calls) == 1:
            raise OSError("disk full")
        write(path, song, extra)

    monkeypatch.setattr(pipeline, "write_record", flaky)
    report, _ = _run(st, lay, _Searcher(per=1), _Fakes(), target=100)
    assert report.stopped_for == "exhausted"
    assert report.extracted == 5
    assert calls.count(calls[0]) == 2
    assert st.get(calls[0][3:-5]).status is Status.EXTRACTED


@pytest.mark.usefixtures("few_queries")
def test_bot_blocked_stops_the_run(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    fakes = _Fakes()

    def blocked(video_id: str, dest: Path, *, cookies: object = None) -> Path:
        raise BotBlocked("Sign in to confirm you're not a bot")

    fakes.download = blocked  # type: ignore[method-assign]
    report, _ = _run(st, lay, _Searcher(), fakes)
    assert report.stopped_for == "blocked"
    assert "not a bot" in report.message


@pytest.mark.usefixtures("few_queries")
def test_fetches_failing_in_a_row_stop_the_run(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    fakes = _Fakes()

    def offline(video_id: str, dest: Path, *, cookies: object = None) -> Path:
        raise YouTubeError("YouTube download failed: Temporary failure in name resolution")

    fakes.download = offline  # type: ignore[method-assign]
    report, _ = _run(st, lay, _Searcher(), fakes)
    assert report.stopped_for == "failing"
    assert report.fetched == 2 * pipeline.FAILURE_STREAK - 1
    assert "name resolution" in report.message
    passed = st.ids_with_status([Status.PASSED])
    assert passed and all(st.get(v).attempts == 0 for v in passed)
    assert not st.ids_with_status([Status.DOWNLOAD_FAILED, Status.ANALYSIS_FAILED])


def test_ten_empty_searches_in_a_row_stop_the_run(tmp_path: Path) -> None:
    st, lay = _setup(tmp_path)
    searcher = _Searcher(answer=lambda q: [])
    report, _ = _run(st, lay, searcher, _Fakes())
    assert report.stopped_for == "blocked"
    assert len(searcher.queries) == pipeline.SOFT_BLOCK_SEARCHES


@pytest.mark.usefixtures("few_queries")
def test_a_soft_block_leaves_its_empty_searches_to_run_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R25: the searches of the empty streak are un-recorded; earlier ones stay run."""
    st, lay = _setup(tmp_path)
    found = {"hindi songs 2001"}

    def answer(query: str) -> list[dict[str, Any]]:
        if query in found:
            return [{"id": "h2001", "title": query, "channel": "L", "duration": 200}]
        return []

    searcher = _Searcher(answer=answer)
    monkeypatch.setattr(pipeline, "SOFT_BLOCK_SEARCHES", 3)
    report, _ = _run(st, lay, searcher, _Fakes(), target=100)
    assert report.stopped_for == "blocked"
    assert len(searcher.queries) == 4
    assert st.queries_run("hindi") == {"hindi songs 2001"}
    assert st.queries_run("world") == set()


def test_the_search_subcommand_un_records_a_soft_blocked_streak(tmp_path: Path) -> None:
    st, _ = _setup(tmp_path)
    searcher = _Searcher(answer=lambda q: [])
    with pytest.raises(BotBlocked):
        pipeline.search(st, "world", runner=searcher)
    assert len(searcher.queries) == pipeline.SOFT_BLOCK_SEARCHES
    assert st.queries_run("world") == set()


@pytest.mark.usefixtures("few_queries")
def test_a_failed_search_is_run_again(tmp_path: Path) -> None:
    """M2: a search that fails (not one that finds nothing) is not recorded as run."""
    st, lay = _setup(tmp_path)
    failures = ["hindi songs 2001"]

    def answer(query: str) -> list[dict[str, Any]]:
        if query in failures:
            failures.remove(query)
            raise YouTubeError("search failed")
        return [{"id": query[-4:] + query[0], "title": query, "channel": "L", "duration": 200}]

    searcher = _Searcher(answer=answer)
    report, _ = _run(st, lay, searcher, _Fakes(), target=100)
    assert report.stopped_for == "exhausted"
    assert searcher.queries.count("hindi songs 2001") == 2
    assert "hindi songs 2001" in st.queries_run("hindi")
    assert report.extracted == 5


@pytest.mark.usefixtures("few_queries")
def test_the_search_subcommand_leaves_a_failed_search_unrecorded(tmp_path: Path) -> None:
    st, _ = _setup(tmp_path)

    def answer(query: str) -> list[dict[str, Any]]:
        if query == "world songs 2001":
            raise YouTubeError("search failed")
        return [{"id": "w2002", "title": query, "channel": "L", "duration": 200}]

    assert pipeline.search(st, "world", runner=_Searcher(answer=answer)) == 1
    assert st.queries_run("world") == {"world songs 2002"}


def _offline(query: str) -> list[dict[str, Any]]:
    raise YouTubeError("search failed: Temporary failure in name resolution")


def test_searches_failing_in_a_row_stop_as_a_block_naming_the_network_too(
    tmp_path: Path,
) -> None:
    """N2: a refused search may look like any failure, so an all-failed streak is a block
    (exit 3), whose message also names a network fault."""
    st, lay = _setup(tmp_path)
    searcher = _Searcher(answer=_offline)
    with pytest.raises(BotBlocked, match="searches in a row failed") as info:
        pipeline.search(st, "world", runner=searcher)
    assert "network" in str(info.value) and "blocking" in str(info.value)
    assert len(searcher.queries) == pipeline.SOFT_BLOCK_SEARCHES
    assert st.queries_run("world") == set()

    report, _ = _run(st, lay, _Searcher(answer=_offline), _Fakes())
    assert report.stopped_for == "blocked"
    assert "name resolution" in report.message and "network" in report.message
    assert st.queries_run("hindi") == set() and st.queries_run("world") == set()


@pytest.mark.usefixtures("few_queries")
def test_a_failing_streak_across_search_steps_stops_as_a_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st, lay = _setup(tmp_path)
    monkeypatch.setattr(pipeline, "SOFT_BLOCK_SEARCHES", 3)
    searcher = _Searcher(answer=_offline)
    report, _ = _run(st, lay, searcher, _Fakes())
    assert searcher.queries == ["hindi songs 2001", "hindi songs 2002", "hindi songs 2001"]
    assert report.stopped_for == "blocked"
    assert st.queries_run("hindi") == set()


def test_a_streak_of_failed_and_empty_searches_is_still_a_soft_block(tmp_path: Path) -> None:
    """R11 holds: a streak with any empty search stops as a block (exit 3)."""
    st, _ = _setup(tmp_path)
    seen: list[str] = []

    def answer(query: str) -> list[dict[str, Any]]:
        seen.append(query)
        if len(seen) % 2:
            raise YouTubeError("search failed")
        return []

    with pytest.raises(BotBlocked):
        pipeline.search(st, "world", runner=_Searcher(answer=answer))
    assert st.queries_run("world") == set()


def test_the_search_subcommand_exits_3_when_searches_keep_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lay = layout(tmp_path / "root")
    real = pipeline.search

    def offline_search(state: State, bucket: str, *, broaden: bool = False) -> int:
        return real(state, bucket, broaden=broaden, runner=_Searcher(answer=_offline))

    monkeypatch.setattr(pipeline, "search", offline_search)
    assert _script().main(["search", "--root", str(lay.root), "--bucket", "world"]) == 3
    err = capsys.readouterr().err
    assert "name resolution" in err and "network" in err and "--cookies-from-browser" in err


# --- the script ----------------------------------------------------------------------------


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "youtube_corpus", ROOT / "scripts" / "youtube_corpus.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_script_exits_3_when_youtube_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    st, lay = _setup(tmp_path)
    _add(st, "a")
    st.close()

    def blocked(*args: object, **kw: object) -> Status:
        raise BotBlocked("Sign in to confirm you're not a bot")

    monkeypatch.setattr(pipeline, "fetch_one", blocked)
    assert _script().main(["fetch", "--root", str(lay.root)]) == 3
    assert "--cookies-from-browser" in capsys.readouterr().err


def test_the_run_subcommand_exits_3_when_youtube_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run path returns a blocked report instead of raising; it still exits 3."""
    lay = layout(tmp_path / "root")

    def blocked(*args: object, **kw: object) -> pipeline.RunReport:
        return pipeline.RunReport(0, 0, 0, 1, "blocked", "Sign in to confirm you're not a bot")

    monkeypatch.setattr(pipeline, "run", blocked)
    assert _script().main(["run", "--root", str(lay.root)]) == 3
    err = capsys.readouterr().err
    assert "--cookies-from-browser" in err and "not a bot" in err


def test_the_script_exits_4_when_fetches_keep_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    st, lay = _setup(tmp_path)
    _add(st, "a")
    st.close()

    def failing(*args: object, **kw: object) -> Status:
        raise pipeline.KeepsFailing("5 songs in a row failed to fetch")

    monkeypatch.setattr(pipeline, "fetch_one", failing)
    assert _script().main(["fetch", "--root", str(lay.root)]) == 4
    err = capsys.readouterr().err
    assert "5 songs in a row failed to fetch" in err and "yt-dlp" in err
    assert "signed-in" not in err


def test_the_run_subcommand_exits_4_when_fetches_keep_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lay = layout(tmp_path / "root")

    def failing(*args: object, **kw: object) -> pipeline.RunReport:
        return pipeline.RunReport(0, 0, 0, 9, "failing", "5 songs in a row failed to fetch")

    monkeypatch.setattr(pipeline, "run", failing)
    assert _script().main(["run", "--root", str(lay.root)]) == 4
    err = capsys.readouterr().err
    assert "5 songs in a row failed to fetch" in err and "network" in err
    assert "signed-in" not in err


def test_the_script_sweeps_tmp_at_every_start(tmp_path: Path) -> None:
    lay = layout(tmp_path / "root")
    (lay.tmp / "x").mkdir()
    (lay.tmp / "x" / "x.wav").write_bytes(b"audio")
    assert _script().main(["status", "--root", str(lay.root)]) == 0
    assert list(lay.tmp.iterdir()) == []


def test_the_script_leaves_tmp_alone_and_refuses_to_fetch_while_the_root_is_locked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lay = layout(tmp_path / "root")
    (lay.tmp / "x").mkdir()
    with (lay.root / ".lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert _script().main(["status", "--root", str(lay.root)]) == 0
        assert [p.name for p in lay.tmp.iterdir()] == ["x"]
        assert _script().main(["fetch", "--root", str(lay.root)]) == 1
    assert f"another process is working in {lay.root}" in capsys.readouterr().err
    assert _script().main(["status", "--root", str(lay.root)]) == 0  # the lock was let go
    assert list(lay.tmp.iterdir()) == []


def test_listen_renders_the_first_phrase_of_each_pick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st, lay = _setup(tmp_path)
    for i in range(3):
        _analyzed(st, lay, f"h{i}", bucket="hindi")
        _analyzed(st, lay, f"w{i}", bucket="world")
    pipeline.extract_all(st, lay, method="contour", gates=DEFAULT_GATES, only_new=True)
    st.close()
    rendered: list[tuple[Path, Path]] = []

    def fake_render(midi: Path, out: Path, **kw: object) -> Path:
        assert midi.stat().st_size > 0
        out.write_bytes(b"wav")
        rendered.append((midi, out))
        return out

    import music_decoder.synth

    monkeypatch.setattr(music_decoder.synth, "render_wav", fake_render)
    out = tmp_path / "listen"
    assert _script().main(["listen", "--root", str(lay.root), "--n", "4", "--out", str(out)]) == 0
    wavs = sorted(p.name for p in out.glob("*.wav"))
    assert len(wavs) == 4
    assert sum("-hindi-" in w for w in wavs) == 2 and sum("-world-" in w for w in wavs) == 2
    index = (out / "index.md").read_text(encoding="utf-8")
    assert index.count("https://www.youtube.com/watch?v=") == 4
    # the first sung bar starts at the first downbeat, 1 s in
    assert "&t=1" in index
    assert "Song h" in index and "Song w" in index
    assert list(lay.tmp.iterdir()) == []
