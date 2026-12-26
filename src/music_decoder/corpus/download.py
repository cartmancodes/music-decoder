"""Downloading a song's audio into a throwaway folder; no audio is ever kept.

Each song gets ``<data root>/tmp/<video id>/`` for its download and stems, removed when the
song's step ends, whether it succeeded or failed; ``sweep_tmp`` clears what a killed run left
behind. Browser cookies go to YouTube only when ``--cookies-from-browser BROWSER[:PROFILE]``
names them. A video kept for the corpus lasts 120-420 s, measured from the downloaded file.
The daily cap and the pacing between downloads are the runner's job.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import soundfile as sf

from music_decoder.corpus.state import Layout
from music_decoder.errors import IngestError
from music_decoder.ingest.youtube import fetch_audio

DAILY_DOWNLOADS = 1_000
MIN_DURATION_S = 120.0
MAX_DURATION_S = 420.0

Cookies = tuple[str, str | None]
Fetch = Callable[..., Path]


class DurationOutOfRange(IngestError):
    """The downloaded audio is shorter than 120 s or longer than 420 s."""


def parse_cookie_option(text: str | None) -> Cookies | None:
    """``"chrome:Profile 2"`` -> ``("chrome", "Profile 2")``; ``"chrome"`` -> ``("chrome", None)``.

    No text means no cookies.
    """
    if not text:
        return None
    browser, _, profile = text.partition(":")
    if not browser:
        raise ValueError(f"--cookies-from-browser needs BROWSER[:PROFILE], got {text!r}")
    return browser, profile or None


@contextmanager
def song_tmp(layout: Layout, video_id: str) -> Iterator[Path]:
    """A fresh ``tmp/<video_id>/`` folder for one song, removed however the block ends."""
    folder = layout.tmp / video_id
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def sweep_tmp(layout: Layout) -> int:
    """Delete everything under ``tmp/`` (left by a killed run); returns how many entries went."""
    removed = 0
    for entry in layout.tmp.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        removed += 1
    return removed


def download(
    video_id: str,
    dest: Path,
    *,
    cookies: Cookies | None = None,
    fetch: Fetch = fetch_audio,
) -> Path:
    """Download the video's audio into ``dest`` and check its length.

    Raises ``DurationOutOfRange`` outside 120-420 s, and lets ``BotBlocked`` and other
    ``YouTubeError``s from ``fetch`` through.
    """
    url = f"https://www.youtube.com/watch?v={video_id}"
    path = fetch(url, cache_dir=dest, cookies_from_browser=cookies)
    duration = float(sf.info(str(path)).duration)
    if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
        span = f"{MIN_DURATION_S:.0f}-{MAX_DURATION_S:.0f} s"
        raise DurationOutOfRange(f"{video_id} lasts {duration:.0f} s, outside {span}")
    return path
