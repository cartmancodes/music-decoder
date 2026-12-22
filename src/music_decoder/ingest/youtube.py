"""YouTube ingestion via yt-dlp.

Audio is downloaded as 'bestaudio', extracted to WAV via the ffmpeg
post-processor, and cached under <cache_dir>/<video_id>.wav. Cache hits
short-circuit the download. Browser cookies are sent only when the caller
names a browser; a "confirm you're not a bot" refusal or YouTube's session rate limit
raises BotBlocked.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import yt_dlp  # type: ignore[import-untyped]

from music_decoder.errors import YouTubeError

# "Sign in to confirm you're not a bot"; never bare "Sign in to confirm", which also opens
# "Sign in to confirm your age", the verdict on one age-restricted video
_BOT_CHECK_PHRASES = ("not a bot", "Sign in to confirm you're", "Sign in to confirm you\u2019re")
# yt-dlp's words for YouTube's session rate limit: "Video unavailable. This content isn't
# available, try again later. The current session has been rate-limited by YouTube ..."
_RATE_LIMIT_PHRASES = ("try again later", "rate-limited by YouTube")


class BotBlocked(YouTubeError):
    """YouTube refused this client: it asked to sign in to prove it is not a bot, or it
    rate-limited the session."""


def is_block(message: str) -> bool:
    """Whether a yt-dlp error is YouTube refusing this client (a bot check or the session rate
    limit) rather than one video; the rate limit starts "Video unavailable", so callers check
    this before any per-video wording."""
    return any(p in message for p in (*_BOT_CHECK_PHRASES, *_RATE_LIMIT_PHRASES))


_YT_RE = re.compile(r"^https?://(?:www\.)?(?:youtube\.com/watch\?v=|youtu\.be/)([\w-]{11})")


def is_youtube_url(s: str) -> bool:
    return bool(_YT_RE.match(s or ""))


def extract_video_id(url: str) -> str:
    m = _YT_RE.match(url)
    if not m:
        raise YouTubeError(f"Not a recognizable YouTube URL: {url!r}")
    return m.group(1)


def fetch_audio(
    url: str,
    *,
    cache_dir: Path,
    cookies_from_browser: tuple[str, str | None] | None = None,
) -> Path:
    """Download (or read from cache) the audio of `url` as WAV. Returns the path.

    `cookies_from_browser` is `(browser, profile)`; when given, yt-dlp reads that
    browser profile's cookies. Without it no cookies are sent.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    video_id = extract_video_id(url)
    out_path = cache_dir / f"{video_id}.wav"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "format": "bestaudio/best",
        # Ignore any &list=... playlist context (e.g. YouTube radio mixes
        # under RD...) — we only want the single video referenced by ?v=.
        "noplaylist": True,
        "outtmpl": str(cache_dir / f"{video_id}.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "0",
            }
        ],
    }
    if cookies_from_browser is not None:
        browser, profile = cookies_from_browser
        ydl_opts["cookiesfrombrowser"] = (browser, profile, None, None)
    # YouTube now requires JavaScript challenge solving for many audio
    # formats. yt-dlp delegates that to a local JS runtime plus its EJS
    # challenge solver, which it fetches from GitHub on demand. Keep this
    # conditional so local-file workflows and hosts without Node still work.
    node = shutil.which("node")
    if node:
        ydl_opts["js_runtimes"] = {"node": {"path": node}}
        ydl_opts["remote_components"] = ["ejs:github"]
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except yt_dlp.utils.DownloadError as e:
        if is_block(str(e)):
            raise BotBlocked(f"YouTube refused this client (bot check or rate limit): {e}") from e
        raise YouTubeError(f"YouTube download failed: {e}") from e
    if not out_path.exists():
        raise YouTubeError(f"yt-dlp did not produce {out_path}")
    return out_path
