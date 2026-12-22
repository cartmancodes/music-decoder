"""Downloads into throwaway per-song folders (yt-dlp faked through the fetch function)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from music_decoder.corpus.download import (
    DAILY_DOWNLOADS,
    DurationOutOfRange,
    download,
    parse_cookie_option,
    song_tmp,
    sweep_tmp,
)
from music_decoder.corpus.state import layout
from music_decoder.errors import IngestError

_SR = 1_000  # a low rate keeps the fake files small; only the duration matters


def _fake_fetch(seconds: float, calls: list[dict[str, object]] | None = None):
    def fetch(url: str, *, cache_dir: Path, cookies_from_browser=None) -> Path:
        if calls is not None:
            calls.append({"url": url, "cache_dir": cache_dir, "cookies": cookies_from_browser})
        out = cache_dir / "song.wav"
        sf.write(out, np.zeros(int(seconds * _SR), dtype=np.float32), _SR)
        return out

    return fetch


def test_daily_download_cap():
    assert DAILY_DOWNLOADS == 1_000


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (None, None),
        ("", None),
        ("chrome", ("chrome", None)),
        ("chrome:Profile 2", ("chrome", "Profile 2")),
        ("firefox:", ("firefox", None)),
    ],
)
def test_parse_cookie_option(text, expected):
    assert parse_cookie_option(text) == expected


def test_parse_cookie_option_rejects_a_missing_browser():
    with pytest.raises(ValueError):
        parse_cookie_option(":Profile 2")


def test_song_tmp_removes_its_folder_on_success(tmp_path):
    lay = layout(tmp_path / "root")
    with song_tmp(lay, "abc") as folder:
        assert folder == lay.tmp / "abc"
        assert folder.is_dir()
        (folder / "audio.wav").write_bytes(b"x")
    assert not folder.exists()
    assert lay.tmp.is_dir()


def test_song_tmp_removes_its_folder_after_an_exception_and_reraises(tmp_path):
    lay = layout(tmp_path / "root")
    with pytest.raises(RuntimeError, match="boom"):
        with song_tmp(lay, "abc") as folder:
            (folder / "stems").mkdir()
            (folder / "stems" / "vocals.wav").write_bytes(b"x")
            raise RuntimeError("boom")
    assert not (lay.tmp / "abc").exists()


def test_sweep_tmp_deletes_leftovers(tmp_path):
    lay = layout(tmp_path / "root")
    (lay.tmp / "a").mkdir()
    (lay.tmp / "a" / "audio.wav").write_bytes(b"x")
    (lay.tmp / "b" / "stems").mkdir(parents=True)
    (lay.tmp / "stray.part").write_bytes(b"x")
    assert sweep_tmp(lay) == 3
    assert list(lay.tmp.iterdir()) == []
    assert sweep_tmp(lay) == 0


def test_download_returns_the_file_and_sends_no_cookies_by_default(tmp_path):
    calls: list[dict[str, object]] = []
    out = download("dQw4w9WgXcQ", tmp_path, fetch=_fake_fetch(200, calls))
    assert out.exists()
    assert calls == [
        {
            "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "cache_dir": tmp_path,
            "cookies": None,
        }
    ]


def test_download_passes_cookies_when_given(tmp_path):
    calls: list[dict[str, object]] = []
    download(
        "dQw4w9WgXcQ", tmp_path, cookies=("chrome", "Profile 2"), fetch=_fake_fetch(200, calls)
    )
    assert calls[0]["cookies"] == ("chrome", "Profile 2")


@pytest.mark.parametrize("seconds", [120, 420])
def test_download_keeps_the_edges_of_the_duration_range(tmp_path, seconds):
    assert download("dQw4w9WgXcQ", tmp_path, fetch=_fake_fetch(seconds)).exists()


@pytest.mark.parametrize("seconds", [100, 421])
def test_download_rejects_a_duration_outside_120_to_420_s(tmp_path, seconds):
    with pytest.raises(DurationOutOfRange):
        download("dQw4w9WgXcQ", tmp_path, fetch=_fake_fetch(seconds))
    assert issubclass(DurationOutOfRange, IngestError)
