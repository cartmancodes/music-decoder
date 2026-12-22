"""The resumable corpus pipeline: search, rate, fetch (download and analyse), extract.

Every step reads and writes the state store, so a run killed at any point resumes where it
stopped. A fetch counts an attempt before it starts, so a song whose run was killed is tried
once more and no song is tried more than ``MAX_ATTEMPTS`` times; a failed song's best-viewed
duplicate upload takes its place. ``BotBlocked`` from YouTube, or ``SOFT_BLOCK_SEARCHES``
searches in a row that find nothing, stop the run; the script exits 3 and asks which browser
and account to use; so do ``SOFT_BLOCK_SEARCHES`` searches in a row that all fail, as a
refused search can look like any failure, with a message that names the network too.
``FAILURE_STREAK`` songs in a row that fail to fetch for reasons not their own (the network,
yt-dlp, the disk) give their attempts back and stop the run with ``KeepsFailing``; the
script exits 4. A failed search is never recorded as run, so it runs again.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import random
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast, get_args

import requests

from music_decoder.corpus import candidates
from music_decoder.corpus.analysis import Analysis, analyze, load_analysis, save_analysis
from music_decoder.corpus.download import (
    DAILY_DOWNLOADS,
    Cookies,
    DurationOutOfRange,
    download,
    song_tmp,
)
from music_decoder.corpus.extract import NoteMethod, extract
from music_decoder.corpus.gates import GateConfig, check
from music_decoder.corpus.phrases import label_phrases
from music_decoder.corpus.rating import DAILY_LOOKUPS, new_session, rate
from music_decoder.corpus.record import write_record
from music_decoder.corpus.state import MAX_ATTEMPTS, Layout, Row, State, Status
from music_decoder.errors import YouTubeError
from music_decoder.ingest.youtube import BotBlocked, is_block

log = logging.getLogger(__name__)

HINDI, WORLD = "hindi", "world"
BUCKETS = (HINDI, WORLD)
MIN_HINDI_SHARE = 0.3  # world songs stand in for missing Hindi ones only down to this share
COLLECT_AHEAD = 2_000  # search runs while fewer candidates than this wait to be rated
COLLECT_SLICE = 5  # queries per search step of the run
RATE_SLICE = 500  # lookups per rating step of the run
MIN_GAP_S, MAX_GAP_S = 5.0, 30.0  # random wait between two downloads
SOFT_BLOCK_SEARCHES = 10
FAILURE_STREAK = 5  # 5 songs in a row failing to fetch: the network, yt-dlp or the disk
# yt-dlp's words for a video YouTube withholds: the video's verdict, not the client's
PER_VIDEO_PHRASES = (
    "Video unavailable",
    "Private video",
    "This video has been removed",
    "confirm your age",  # age-restricted (R33)
)
IDLE_S = 900.0  # wait when every step waits on a daily cap or a rate limit
DEFAULT_METHOD: NoteMethod = "contour"

Download = Callable[..., Path]  # (video_id, dest, *, cookies) -> audio file
Analyze = Callable[..., Analysis]  # (audio, video_id, *, tmp_dir) -> Analysis
Clock = Callable[[], datetime]
Sleep = Callable[[float], None]
Stop = Literal["target", "exhausted", "blocked", "failing"]


class KeepsFailing(RuntimeError):
    """Fetches keep failing for reasons that are not the songs' own."""


@dataclass(frozen=True)
class RunReport:
    extracted: int  # EXTRACTED songs in the store when the run stopped
    collected: int  # new candidates found by this run
    rated: int  # videos rated by this run
    fetched: int  # downloads this run tried
    stopped_for: Stop
    message: str = ""


def load_method(root: Path) -> NoteMethod:
    """The note method the reference evaluation chose (``<root>/method.json``); contour before."""
    path = root / "method.json"
    if not path.exists():
        return DEFAULT_METHOD
    method = json.loads(path.read_text(encoding="utf-8"))["method"]
    if method not in get_args(NoteMethod):
        raise ValueError(f"{path}: unknown note method {method!r}")
    return cast(NoteMethod, method)


def _n(counts: dict[str, dict[str, int]], status: Status, bucket: str | None = None) -> int:
    return sum(c.get(status.value, 0) for b, c in counts.items() if bucket in (None, b))


def pick_bucket(counts: dict[str, dict[str, int]]) -> str:
    """The bucket with the lower share of EXTRACTED songs (``counts`` as ``State.counts``)."""
    hindi, world = (_n(counts, Status.EXTRACTED, b) for b in BUCKETS)
    return WORLD if world < hindi else HINDI


def _order(first: str) -> tuple[str, str]:
    return (first, WORLD if first == HINDI else HINDI)


# --- search ------------------------------------------------------------------------------


class _Searches:
    """Runs ``candidates.collect`` over a search runner. A failing search counts as finding
    nothing but is left unrecorded, so a later call runs it again. ``SOFT_BLOCK_SEARCHES``
    searches in a row that fail or find nothing are un-recorded and stop the search with
    ``BotBlocked``; when every one of them failed, its message names a network fault too, as
    a refused search and a lost network look alike here.
    """

    def __init__(self, state: State, runner: candidates.SearchRunner) -> None:
        self._state, self._runner = state, runner
        self._streak: list[tuple[str, str, bool]] = []  # (bucket, query, failed) in a row
        self._failed: list[tuple[str, str]] = []  # (bucket, query) failed, not to stay recorded
        self._last_error: YouTubeError | None = None

    def collect(self, bucket: str, *, broaden: bool, max_queries: int | None) -> int:
        try:
            return candidates.collect(
                self._state,
                bucket,
                broaden=broaden,
                max_queries=max_queries,
                runner=self._bucket_runner(bucket),
            )
        finally:
            self._state.forget_queries(self._failed)
            self._failed = []

    def _bucket_runner(self, bucket: str) -> candidates.SearchRunner:
        def search_bucket(query: str, n: int) -> list[dict[str, Any]]:
            failed = False
            try:
                results = self._runner(query, n)
            except BotBlocked:
                raise
            except YouTubeError as e:
                log.warning("search %r failed, left to run again: %s", query, e)
                self._failed.append((bucket, query))
                self._last_error = e
                results, failed = [], True
            self._streak = [] if results else [*self._streak, (bucket, query, failed)]
            if len(self._streak) >= SOFT_BLOCK_SEARCHES:
                self._stop()
            return results

        return search_bucket

    def _stop(self) -> None:
        streak, self._streak = self._streak, []
        self._state.forget_queries((bucket, query) for bucket, query, _ in streak)
        if all(failed for _, _, failed in streak):
            raise BotBlocked(
                f"{SOFT_BLOCK_SEARCHES} searches in a row failed, the last with"
                f" {type(self._last_error).__name__}: {self._last_error}. YouTube may be"
                " blocking this client, or the network is down: check the network first"
            )
        raise BotBlocked(
            f"{SOFT_BLOCK_SEARCHES} searches in a row failed or found nothing;"
            " YouTube may be blocking this client"
        )


def _broaden(state: State, bucket: str) -> bool | None:
    """How to search the bucket next: ``False`` for its normal queries, ``True`` once those
    are all run and broadened ones are left, ``None`` when every query is run.
    """
    spec = candidates.load_queries()
    done = state.queries_run(bucket)
    for broaden in (False, True):
        if any(q not in done for q in candidates.expand_queries(spec, bucket, broaden=broaden)):
            return broaden
    return None


def search(
    state: State,
    bucket: str,
    *,
    broaden: bool = False,
    max_queries: int | None = None,
    runner: candidates.SearchRunner = candidates.ytdlp_flat_search,
) -> int:
    """Run the bucket's queries not yet run; returns the new candidates. A failed search
    stays unrecorded; a streak of them raises ``BotBlocked``.
    """
    return _Searches(state, runner).collect(bucket, broaden=broaden, max_queries=max_queries)


# --- fetch -------------------------------------------------------------------------------


def _per_video(e: Exception) -> bool:
    """Whether the failure is the video's own verdict: its length, or YouTube withholding it.
    YouTube refusing the client is never one, though its rate limit reads "Video unavailable"."""
    if is_block(str(e)):
        return False
    return isinstance(e, DurationOutOfRange) or any(p in str(e) for p in PER_VIDEO_PHRASES)


class FailureStreak:
    """Fetches failed in a row. When they span ``FAILURE_STREAK`` songs (a song retried at once
    counts once, so one song that always fails cannot trip it), every one of them gets its
    attempt back, the songs are left PASSED and ``KeepsFailing`` is raised. A success clears
    the streak; a video's own verdict (``_per_video``) neither counts nor clears it.
    """

    def __init__(self, state: State) -> None:
        self._state = state
        self._ids: list[str] = []

    def succeeded(self) -> None:
        self._ids = []

    def failed(self, video_id: str, e: Exception) -> None:
        if _per_video(e):
            return
        self._ids.append(video_id)
        if len(set(self._ids)) < FAILURE_STREAK:
            return
        ids, self._ids = self._ids, []
        for vid in ids:
            self._state.drop_attempt(vid)
        for vid in dict.fromkeys(ids):
            row = self._state.get(vid)
            if row.status is not Status.PASSED:  # failed for good on its second try
                self._state.mark(vid, Status.PASSED, row.reason)
        raise KeepsFailing(
            f"{FAILURE_STREAK} songs in a row failed to fetch, the last with"
            f" {type(e).__name__}: {e}; they got their attempts back"
        )


def fetch_one(
    state: State,
    layout: Layout,
    video_id: str,
    *,
    cookies: Cookies | None,
    download: Download = download,
    analyze: Analyze = analyze,
    streak: FailureStreak | None = None,
) -> Status:
    """Download the song into its ``tmp/`` folder, analyse it and keep only the analysis.

    Returns ANALYZED; on a failure PASSED (left to be tried again) while attempts remain,
    else DOWNLOAD_FAILED or ANALYSIS_FAILED, with the exception as the reason. ``BotBlocked``
    propagates without using up an attempt. The download counts against the day's cap. With
    a ``streak``, the failure is counted there, which may raise ``KeepsFailing``.
    """
    attempts = state.bump_attempts(video_id)
    state.log_today("download")
    failed = Status.DOWNLOAD_FAILED
    try:
        with song_tmp(layout, video_id) as folder:
            wav = download(video_id, folder, cookies=cookies)
            failed = Status.ANALYSIS_FAILED
            a = analyze(wav, video_id, tmp_dir=folder)
            save_analysis(a, layout.analysis / f"{video_id}.npz")
    except BotBlocked:
        state.drop_attempt(video_id)  # the block is YouTube's, not the song's (R24)
        raise
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
        log.warning("%s: %s (attempt %d)", video_id, reason, attempts)
        status = Status.PASSED if attempts < MAX_ATTEMPTS else failed
        _settle(state, video_id, status, reason)
        if streak is not None:
            streak.failed(video_id, e)
        return status
    finally:
        if (layout.tmp / video_id).exists():
            log.warning("%s: could not remove %s", video_id, layout.tmp / video_id)
    state.mark(video_id, Status.ANALYZED)
    if streak is not None:
        streak.succeeded()
    return Status.ANALYZED


def settle_interrupted(state: State, layout: Layout) -> int:
    """Settle the songs a killed run left PASSED in the middle of a fetch: ANALYZED when their
    analysis was saved and loads, else, once out of attempts, DOWNLOAD_FAILED with the reason
    ``interrupted``, which revives a duplicate upload. Returns how many were settled.
    """
    settled = 0
    for video_id, attempts in state.passed_and_tried():
        path = layout.analysis / f"{video_id}.npz"
        try:
            load_analysis(path)
        except Exception:
            if attempts < MAX_ATTEMPTS:
                continue
            log.info("%s: killed on its last attempt", video_id)
            _settle(state, video_id, Status.DOWNLOAD_FAILED, "interrupted")
        else:
            log.info("%s: its analysis was saved before the kill", video_id)
            state.mark(video_id, Status.ANALYZED)
        settled += 1
    return settled


def _settle(state: State, video_id: str, status: Status, reason: str | None = None) -> None:
    """Mark the video; a song lost to a failure or a gate gets its best duplicate back."""
    state.mark(video_id, status, reason)
    if status in (Status.DOWNLOAD_FAILED, Status.ANALYSIS_FAILED, Status.GATED_OUT):
        revived = state.revive_duplicate(video_id)
        if revived:
            log.info("%s %s; its duplicate %s takes its place", video_id, status.value, revived)


def _next_fetch(state: State) -> str | None:
    """The next video to fetch, from the bucket ``pick_bucket`` names; from the other bucket
    when that one has none, unless the Hindi share would fall below ``MIN_HINDI_SHARE`` while
    Hindi songs may still come.
    """
    counts = state.counts()
    first = pick_bucket(counts)
    for bucket in _order(first):
        if bucket == WORLD and first == HINDI and not _world_may_fill_in(state, counts):
            return None
        ids = state.next_to_fetch(bucket, 1)
        if ids:
            return ids[0]
    return None


def _world_may_fill_in(state: State, counts: dict[str, dict[str, int]]) -> bool:
    hindi, world = (_n(counts, Status.EXTRACTED, b) for b in BUCKETS)
    if hindi / (hindi + world + 1) >= MIN_HINDI_SHARE:
        return True
    return _n(counts, Status.CANDIDATE, HINDI) == 0 and _broaden(state, HINDI) is None


class _Pacer:
    """A random wait of ``MIN_GAP_S``-``MAX_GAP_S`` before every download but the first."""

    def __init__(self, sleep: Sleep, rng: random.Random) -> None:
        self._sleep, self._rng, self._first = sleep, rng, True

    def wait(self) -> None:
        if not self._first:
            self._sleep(self._rng.uniform(MIN_GAP_S, MAX_GAP_S))
        self._first = False


def _fetch_next(
    state: State, layout: Layout, pacer: _Pacer, **kw: Any
) -> tuple[str, Status] | None:
    """Fetch the next video; ``None`` at the daily cap or when there is none to fetch."""
    if state.count_today("download") >= DAILY_DOWNLOADS:
        return None
    video_id = _next_fetch(state)
    if video_id is None:
        return None
    pacer.wait()
    return video_id, fetch_one(state, layout, video_id, **kw)


def fetch_some(
    state: State,
    layout: Layout,
    *,
    limit: int | None,
    cookies: Cookies | None,
    sleep: Sleep = time.sleep,
    rng: random.Random | None = None,
    download: Download = download,
    analyze: Analyze = analyze,
) -> dict[str, int]:
    """Fetch up to ``limit`` songs (attempts), after ``settle_interrupted``; returns how many
    ended in each status. Raises ``KeepsFailing`` after ``FAILURE_STREAK`` failures in a row.
    """
    settle_interrupted(state, layout)
    pacer = _Pacer(sleep, rng or random.Random())
    streak = FailureStreak(state)
    out: Counter[str] = Counter()
    while limit is None or out.total() < limit:
        done = _fetch_next(
            state,
            layout,
            pacer,
            cookies=cookies,
            download=download,
            analyze=analyze,
            streak=streak,
        )
        if done is None:
            break
        out[done[1].value] += 1
    return dict(out)


# --- extract -----------------------------------------------------------------------------


def _more_viewed(row: Row) -> tuple[int, str]:
    """Sort key: the most viewed upload first, then by id (as ``State.next_to_fetch``)."""
    return -(row.views or 0), row.video_id


def _extract_one(
    state: State, layout: Layout, video_id: str, method: NoteMethod, gates: GateConfig
) -> tuple[Status, tuple[str, ...]]:
    """Extract one song. An unreadable analysis fails the song (ANALYSIS_FAILED); a failure
    after that leaves it ANALYZED, with the exception as the reason, for a later retry. One
    record per song: when another upload of the song is EXTRACTED, the more viewed one is
    kept and the other becomes a DUPLICATE without a record.
    """
    record = layout.songs / f"yt-{video_id}.json"
    rivals: list[Row] = []
    try:
        a = load_analysis(layout.analysis / f"{video_id}.npz")
    except Exception as e:
        log.warning("%s: unreadable analysis: %s: %s", video_id, type(e).__name__, e)
        record.unlink(missing_ok=True)
        _settle(state, video_id, Status.ANALYSIS_FAILED, f"{type(e).__name__}: {e}")
        return Status.ANALYSIS_FAILED, ()
    try:
        song = label_phrases(extract(a, method))
        result = check(song, a, gates)
        if result.passed:
            row = state.get(video_id)
            rivals = state.siblings(video_id, Status.EXTRACTED)
            kept = min([row, *rivals], key=_more_viewed)
            if kept is not row:
                record.unlink(missing_ok=True)
                state.mark(video_id, Status.DUPLICATE, f"duplicate of {kept.video_id}")
                return Status.DUPLICATE, ()
            extra = {
                "bucket": row.bucket,
                "views": row.views,
                "likes": row.likes,
                "dislikes": row.dislikes,
                "method": method,
                "gates": {"measures": result.measures, "config": dataclasses.asdict(gates)},
            }
            write_record(record, song, extra)
    except Exception as e:
        log.warning("%s: extraction failed: %s: %s", video_id, type(e).__name__, e)
        record.unlink(missing_ok=True)
        state.mark(video_id, Status.ANALYZED, f"{type(e).__name__}: {e}")
        return Status.ANALYZED, ()
    if not result.passed:
        record.unlink(missing_ok=True)
        _settle(state, video_id, Status.GATED_OUT, ",".join(result.reasons))
        return Status.GATED_OUT, result.reasons
    state.mark(video_id, Status.EXTRACTED)
    for rival in rivals:
        (layout.songs / f"yt-{rival.video_id}.json").unlink(missing_ok=True)
        state.mark(rival.video_id, Status.DUPLICATE, f"duplicate of {video_id}")
    return Status.EXTRACTED, ()


def extract_all(
    state: State, layout: Layout, *, method: NoteMethod, gates: GateConfig, only_new: bool
) -> dict[str, int]:
    """Extract the ANALYZED songs, or with ``only_new=False`` every song with an analysis
    (ANALYZED, EXTRACTED, GATED_OUT) again. Returns how many ended ``extracted``,
    ``gated_out``, ``duplicate`` (another upload of the song kept) and ``failed`` (left
    ANALYZED or ANALYSIS_FAILED), and ``gate:<reason>`` per gate failed.
    """
    wanted = [Status.ANALYZED]
    if not only_new:
        wanted += [Status.EXTRACTED, Status.GATED_OUT]
    out: Counter[str] = Counter(extracted=0, gated_out=0, failed=0)
    done: list[str] = []
    for video_id in state.ids_with_status(wanted):
        if state.get(video_id).status not in wanted:
            continue  # made a duplicate by an upload of its song extracted before it
        _, reasons = _extract_one(state, layout, video_id, method, gates)
        done.append(video_id)
        out.update(f"gate:{r}" for r in reasons)
    for video_id in done:  # counted at the end: a later upload may have made it a duplicate
        status = state.get(video_id).status
        failed = status in (Status.ANALYZED, Status.ANALYSIS_FAILED)
        out["failed" if failed else status.value] += 1
    return dict(out)


# --- run ---------------------------------------------------------------------------------


def _to_next_day(now: datetime) -> float:
    tomorrow = (now.astimezone(UTC) + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return (tomorrow - now).total_seconds()


def run(
    state: State,
    layout: Layout,
    *,
    target: int = 10_000,
    cookies: Cookies | None,
    method: NoteMethod,
    gates: GateConfig,
    clock: Clock = lambda: datetime.now(UTC),
    sleep: Sleep = time.sleep,
    rng: random.Random | None = None,
    runner: candidates.SearchRunner = candidates.ytdlp_flat_search,
    session: requests.Session | None = None,
    download: Download = download,
    analyze: Analyze = analyze,
) -> RunReport:
    """Search, rate, fetch and extract in turn until ``target`` songs are EXTRACTED, every
    query is run and nothing is left to rate or fetch, YouTube blocks the client, or fetches
    keep failing (``KeepsFailing``).

    Search runs while fewer than ``COLLECT_AHEAD`` candidates wait, from the bucket
    ``pick_bucket`` names (the other when that one's queries are all run). When every step
    waits on a daily cap or a rate limit the run sleeps, at most ``IDLE_S`` at a time. Songs
    left ANALYZED (by a killed run or a failed extraction) are extracted at the start and
    again before the run stops for want of work; songs a killed run left mid-fetch are
    settled first (``settle_interrupted``).
    """
    searches = _Searches(state, runner)
    streak = FailureStreak(state)
    session = session or new_session()
    pacer = _Pacer(sleep, rng or random.Random())
    collected = rated = fetched = 0

    def report(why: Stop, message: str = "") -> RunReport:
        extracted = _n(state.counts(), Status.EXTRACTED)
        return RunReport(extracted, collected, rated, fetched, why, message)

    def extract_left() -> int:
        """Extract songs an earlier run or a failed extraction left ANALYZED."""
        return extract_all(state, layout, method=method, gates=gates, only_new=True)["extracted"]

    settle_interrupted(state, layout)
    extract_left()
    try:
        while True:
            counts = state.counts()
            if _n(counts, Status.EXTRACTED) >= target:
                return report("target")
            order = _order(pick_bucket(counts))
            plans = [(b, broaden) for b in order if (broaden := _broaden(state, b)) is not None]
            progressed = False
            if plans and _n(counts, Status.CANDIDATE) < COLLECT_AHEAD:
                bucket, broaden = plans[0]
                collected += searches.collect(bucket, broaden=broaden, max_queries=COLLECT_SLICE)
                progressed = True
            looked_up = rate(state, limit=RATE_SLICE, session=session, sleep=sleep).looked_up
            rated += looked_up
            progressed |= looked_up > 0
            try:
                done = _fetch_next(
                    state,
                    layout,
                    pacer,
                    cookies=cookies,
                    download=download,
                    analyze=analyze,
                    streak=streak,
                )
            except KeepsFailing:
                fetched += 1
                raise
            if done is not None:
                fetched += 1
                progressed = True
                if done[1] is Status.ANALYZED:
                    _extract_one(state, layout, done[0], method, gates)
            if progressed:
                continue
            if not plans and _n(state.counts(), Status.CANDIDATE) == 0:
                if not any(state.next_to_fetch(b, 1) for b in BUCKETS):
                    if extract_left():
                        continue
                    return report("exhausted")
            sleep(min(IDLE_S, _to_next_day(clock())))
    except BotBlocked as e:
        return report("blocked", str(e))
    except KeepsFailing as e:
        return report("failing", str(e))


# --- status ------------------------------------------------------------------------------


def status_text(state: State) -> str:
    """How far the corpus has come: videos per bucket and status, searches, today's caps."""
    counts = state.counts()
    spec = candidates.load_queries()
    lines = []
    for bucket in BUCKETS:
        c = counts.get(bucket, {})
        total = sum(c.values())
        all_queries = candidates.expand_queries(spec, bucket, broaden=True)
        ran = len(state.queries_run(bucket) & set(all_queries))
        lines.append(f"{bucket}: {total} videos, {ran}/{len(all_queries)} searches run")
        lines += [f"  {s.value}: {c[s.value]}" for s in Status if s.value in c]
    hindi, world = (_n(counts, Status.EXTRACTED, b) for b in BUCKETS)
    share = f"{hindi / (hindi + world):.0%}" if hindi + world else "-"
    lines.append(f"Hindi share of extracted: {share}")
    lines.append(
        f"today (UTC): {state.count_today('rating')}/{DAILY_LOOKUPS} rating lookups,"
        f" {state.count_today('download')}/{DAILY_DOWNLOADS} downloads"
    )
    return "\n".join(lines)
