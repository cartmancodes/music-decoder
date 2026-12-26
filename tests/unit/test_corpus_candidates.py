"""Candidate search: query lists, title filters, the dedupe key and the collect loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from music_decoder.corpus import candidates as cand_mod
from music_decoder.corpus.candidates import (
    collect,
    expand_queries,
    keep_title,
    load_drops,
    load_queries,
    norm_key,
    search,
    ytdlp_flat_search,
)
from music_decoder.corpus.state import State, Status
from music_decoder.errors import YouTubeError
from music_decoder.ingest.youtube import BotBlocked

# ---- norm_key ----


def test_norm_key_same_song_across_uploads() -> None:
    a = norm_key("Tum Hi Ho | Aashiqui 2", "T-Series")
    b = norm_key("Tum Hi Ho (Official Video) - Aashiqui 2", "T-Series")
    assert a == b


def test_norm_key_keeps_devanagari() -> None:
    key = norm_key("तुम ही हो | आशिकी 2", "T-Series")
    assert "तुम" in key and "आशिकी" in key  # vowel signs (marks) survive too


def test_norm_key_drops_tags_and_featuring() -> None:
    plain = norm_key("Kesariya - Brahmastra", "Sony Music India")
    for title in (
        "Kesariya ft. Arijit Singh - Brahmastra",
        "Kesariya feat. Arijit Singh | Brahmastra | Full Song HD 4K",
        "KESARIYA [Lyrical] - Brahmastra - Official Audio",
        "Brahmastra \u2013 Kesariya {Lyrics Video}",  # en dash,
    ):
        assert norm_key(title, "Sony Music India") == plain, title


def test_norm_key_one_part_title_adds_the_channel() -> None:
    # different artists' songs of one name must not collide
    assert norm_key("Hello", "Adele") != norm_key("Hello", "Lionel Richie")
    assert norm_key("Hello", "AdeleVEVO") == norm_key("Hello (Official Video)", "Adele - Topic")
    assert norm_key("(Official Video)", "T-Series") == ""  # never groups videos


def test_norm_key_two_part_title_ignores_the_channel() -> None:
    # one song uploaded by two labels shares one key
    assert norm_key("Tum Hi Ho | Aashiqui 2", "T-Series") == norm_key(
        "Aashiqui 2 - Tum Hi Ho", "Zee Music Company"
    )


@pytest.mark.parametrize(
    "title",
    [
        "Song - Official Music Video",
        "Song (Official Video) | Music Video",
        "Song | Lyric Video",
        "Song - Lyrical Video",
        "Song Video Song",
        "Song | Full Video",
        "Song - Audio Song",
    ],
)
def test_norm_key_drops_video_tag_phrases(title: str) -> None:
    assert norm_key(title, "C") == norm_key("Song | Official Video", "C") == norm_key("Song", "C")


def test_norm_key_keeps_in_word_hyphens() -> None:
    assert norm_key("K-Pop Song", "C") != norm_key("Pop | K Song", "C")


# ---- title drops ----


def test_keep_title_drops_marked_versions() -> None:
    drops = load_drops()
    assert not keep_title("Kesariya (Slowed + Reverb)", drops)
    assert not keep_title("Arijit Singh Live in Concert", drops)
    assert keep_title("Kesariya - Brahmastra | Official Video", drops)


@pytest.mark.parametrize(
    "title",
    [
        "Song LIVE at Wembley",
        "Song (DJ Remix)",
        "Song Remixes",
        "Song slowed",
        "Song + reverb",
        "Song (Sped Up)",
        "Song sped-up",
        "Song Nightcore",
        "Song 8D Audio",
        "Song lofi",
        "Song Lo-Fi Flip",
        "Song lo fi",
        "Song Karaoke Version",
        "Song (Instrumental)",
        "Arijit Singh Jukebox",
        "Bollywood Mashup 2024",
        "Bollywood Mash-Up",
        "Nonstop Party Songs",
        "Non-Stop Hits",
        "Album - Full Album",
        "Song 10 Hours Long",
        "Song 1 hour long",
    ],
)
def test_keep_title_drops_every_listed_marker(title: str) -> None:
    assert not keep_title(title, load_drops())


@pytest.mark.parametrize(
    "title", ["Deliver Me", "Olive Tree", "Liver", "Sunflower", "Hourglass", "Instrument"]
)
def test_keep_title_matches_whole_words_only(title: str) -> None:
    assert keep_title(title, load_drops())


# ---- query lists ----


def test_expand_queries_is_deterministic_and_broadens() -> None:
    spec = load_queries()
    assert expand_queries(spec, "hindi") == expand_queries(spec, "hindi")
    assert len(expand_queries(spec, "hindi", broaden=True)) > len(expand_queries(spec, "hindi"))


def test_expand_queries_order_product_and_dedupe() -> None:
    spec = {
        "b": {
            "templates": ["{genre} songs {year}", "{label} hits", "plain", "plain"],
            "fills": {"genre": ["pop", "rock"], "label": ["A"]},
            "years": [2001, 2002],
            "broaden_years": [1999],
        }
    }
    assert expand_queries(spec, "b") == [
        "pop songs 2001",
        "pop songs 2002",
        "rock songs 2001",
        "rock songs 2002",
        "A hits",
        "plain",
    ]
    broad = expand_queries(spec, "b", broaden=True)
    assert broad[:6] == expand_queries(spec, "b")
    assert broad[6:] == ["pop songs 1999", "rock songs 1999"]


def test_expand_queries_rejects_unknown_bucket_and_slot() -> None:
    with pytest.raises(ValueError, match="bucket"):
        expand_queries(load_queries(), "nope")
    bad = {"b": {"templates": ["{mood} songs"], "fills": {}, "years": [], "broaden_years": []}}
    with pytest.raises(ValueError, match="mood"):
        expand_queries(bad, "b")


def test_shipped_query_lists_are_broad() -> None:
    spec = load_queries()
    for bucket in ("hindi", "world"):
        assert spec[bucket]["years"] == list(range(2000, 2027))
        # at 100 results a query, each list gives well over 50,000 raw results
        assert len(expand_queries(spec, bucket)) * 100 > 60_000, bucket
    assert spec["hindi"]["broaden_years"] == list(range(1990, 2000))
    world_genres = set(spec["world"]["fills"]["genre"])
    assert {"pop", "rock", "r&b", "rap", "indie", "acoustic", "country", "latin", "k-pop"} <= (
        world_genres
    )
    labels = " ".join(spec["hindi"]["fills"]["label"]).lower()
    for name in ("t-series", "zee music", "sony music india", "saregama", "tips", "yrf"):
        assert name in labels
    hindi = " ".join(expand_queries(spec, "hindi")).lower()
    for kind in ("bollywood", "hindi pop", "hindi indie"):
        assert kind in hindi


# ---- search ----


class _FakeYDL:
    """Stands in for ``yt_dlp.YoutubeDL``; ``calls`` records what it was opened and asked with."""

    def __init__(self, info: dict[str, Any], error: Exception | None = None) -> None:
        self.info, self.error = info, error
        self.calls: list[object] = []

    def __call__(self, opts: dict[str, Any]) -> _FakeYDL:
        self.calls.append(opts)
        return self

    def __enter__(self) -> _FakeYDL:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
        self.calls.append((url, download))
        if self.error is not None:
            raise self.error
        return self.info


def test_ytdlp_flat_search_reads_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeYDL(
        {
            "entries": [
                {"id": "a", "title": "A", "channel": "C", "duration": 200.0, "url": "x"},
                {"id": "b", "title": "B", "uploader": "U", "duration": None},
                None,
            ]
        }
    )
    monkeypatch.setattr(cand_mod.yt_dlp, "YoutubeDL", fake)
    out = ytdlp_flat_search("hindi pop songs 2020", 5)
    assert fake.calls == [
        {"extract_flat": True, "quiet": True},
        ("ytsearch5:hindi pop songs 2020", False),
    ]
    assert out == [
        {"id": "a", "title": "A", "channel": "C", "duration": 200.0},
        {"id": "b", "title": "B", "channel": "U", "duration": None},
    ]


def test_ytdlp_flat_search_wraps_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeYDL({}, error=cand_mod.yt_dlp.utils.DownloadError("blocked"))
    monkeypatch.setattr(cand_mod.yt_dlp, "YoutubeDL", fake)
    with pytest.raises(YouTubeError, match="blocked"):
        ytdlp_flat_search("q", 5)


@pytest.mark.parametrize(
    "message",
    [
        "ERROR: Unable to download API page: HTTP Error 429: Too Many Requests",
        "ERROR: Unable to download API page: HTTP Error 403: Forbidden",
        "ERROR: [youtube] x: Sign in to confirm you're not a bot.",
        "ERROR: [youtube:search] x: This content isn't available, try again later.",
    ],
)
def test_ytdlp_flat_search_raises_bot_blocked_when_youtube_refuses(
    monkeypatch: pytest.MonkeyPatch, message: str
) -> None:
    """N2: a refused search is a block (exit 3), not a network failure."""
    fake = _FakeYDL({}, error=cand_mod.yt_dlp.utils.DownloadError(message))
    monkeypatch.setattr(cand_mod.yt_dlp, "YoutubeDL", fake)
    with pytest.raises(BotBlocked):
        ytdlp_flat_search("q", 5)


def test_ytdlp_flat_search_leaves_other_failures_unblocked(monkeypatch: pytest.MonkeyPatch) -> None:
    error = cand_mod.yt_dlp.utils.DownloadError("Unable to download API page: <urlopen error>")
    monkeypatch.setattr(cand_mod.yt_dlp, "YoutubeDL", _FakeYDL({}, error=error))
    with pytest.raises(YouTubeError) as info:
        ytdlp_flat_search("q", 5)
    assert not isinstance(info.value, BotBlocked)


def test_search_cleans_runner_entries() -> None:
    def runner(query: str, n: int) -> list[dict[str, Any]]:
        assert (query, n) == ("q", 3)
        return [
            {"id": "a", "title": "A", "channel": None, "duration": 200},
            {"id": None, "title": "no id", "channel": "C", "duration": 200},
            {"id": "c", "title": "", "channel": "C", "duration": 200},
        ]

    assert search("q", 3, runner=runner) == [
        {"id": "a", "title": "A", "channel": "", "duration": 200.0}
    ]


# ---- collect ----

_TINY = {
    "hindi": {
        "templates": ["q {year}"],
        "fills": {},
        "years": [2001, 2002],
        "broaden_years": [1999],
    }
}


def _runner(calls: list[str]) -> Any:
    def run(query: str, n: int) -> list[dict[str, Any]]:
        calls.append(query)
        tag = query.replace(" ", "")
        return [
            {"id": f"{tag}-90", "title": f"Short {tag}", "channel": "C", "duration": 90},
            {"id": f"{tag}-200", "title": f"Song {tag}", "channel": "C", "duration": 200},
            {"id": f"{tag}-none", "title": f"Unknown {tag}", "channel": "C", "duration": None},
            {"id": f"{tag}-500", "title": f"Long {tag}", "channel": "C", "duration": 500},
            {"id": f"{tag}-rmx", "title": f"Song {tag} (Remix)", "channel": "C", "duration": 200},
        ]

    return run


def test_collect_filters_duration_and_skips_run_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cand_mod, "load_queries", lambda: _TINY)
    st = State.open(tmp_path / "s.sqlite")
    calls: list[str] = []
    assert collect(st, "hindi", per_query=7, runner=_runner(calls)) == 4
    assert calls == ["q 2001", "q 2002"]
    assert set(st.next_unrated(100)) == {"q2001-200", "q2001-none", "q2002-200", "q2002-none"}
    row = st.get("q2001-200")
    assert (row.bucket, row.query, row.duration_s, row.status) == (
        "hindi",
        "q 2001",
        200.0,
        Status.CANDIDATE,
    )
    assert row.norm_key == norm_key("Song q2001", "C")
    assert st.get("q2001-none").duration_s is None
    # a second call runs nothing; broadening runs only the new years
    assert collect(st, "hindi", runner=_runner(calls)) == 0
    assert calls == ["q 2001", "q 2002"]
    assert collect(st, "hindi", broaden=True, runner=_runner(calls)) == 2
    assert calls == ["q 2001", "q 2002", "q 1999"]
    assert st.queries_run("hindi") == {"q 2001", "q 2002", "q 1999"}


def test_collect_runs_at_most_max_queries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = {"hindi": {**_TINY["hindi"], "years": [2001, 2002, 2003]}}
    monkeypatch.setattr(cand_mod, "load_queries", lambda: spec)
    st = State.open(tmp_path / "s.sqlite")
    calls: list[str] = []
    assert collect(st, "hindi", max_queries=2, runner=_runner(calls)) == 4
    assert calls == ["q 2001", "q 2002"]
    assert collect(st, "hindi", max_queries=2, runner=_runner(calls)) == 2
    assert calls == ["q 2001", "q 2002", "q 2003"]
    assert collect(st, "hindi", max_queries=0, broaden=True, runner=_runner(calls)) == 0
    assert collect(st, "hindi", max_queries=None, broaden=True, runner=_runner(calls)) == 2
    assert calls == ["q 2001", "q 2002", "q 2003", "q 1999"]


def test_collect_leaves_failed_query_to_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cand_mod, "load_queries", lambda: _TINY)
    st = State.open(tmp_path / "s.sqlite")
    ok = _runner([])

    def flaky(query: str, n: int) -> list[dict[str, Any]]:
        if query == "q 2002":
            raise YouTubeError("network down")
        return ok(query, n)

    with pytest.raises(YouTubeError):
        collect(st, "hindi", runner=flaky)
    assert st.queries_run("hindi") == {"q 2001"}
    calls: list[str] = []
    assert collect(st, "hindi", runner=_runner(calls)) == 2
    assert calls == ["q 2002"]
