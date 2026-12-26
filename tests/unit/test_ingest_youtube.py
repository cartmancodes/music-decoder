from unittest import mock

import pytest

from music_decoder.errors import YouTubeError
from music_decoder.ingest.youtube import (
    BotBlocked,
    extract_video_id,
    fetch_audio,
    is_block,
    is_youtube_url,
)


def test_is_youtube_url_positive():
    for url in [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "http://youtu.be/dQw4w9WgXcQ",
    ]:
        assert is_youtube_url(url), url


def test_is_youtube_url_negative():
    for url in [
        "https://example.com",
        "/local/path.mp3",
        "https://www.youtube.com/",
        "",
    ]:
        assert not is_youtube_url(url), url


def test_extract_video_id():
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10") == "dQw4w9WgXcQ"


def test_fetch_audio_uses_cache(tmp_path):
    cache_dir = tmp_path / "yt_cache"
    cache_dir.mkdir()
    cached = cache_dir / "dQw4w9WgXcQ.wav"
    cached.write_bytes(b"FAKEWAV")
    out = fetch_audio("https://youtu.be/dQw4w9WgXcQ", cache_dir=cache_dir)
    assert out == cached


def test_fetch_audio_calls_yt_dlp_when_not_cached(tmp_path):
    cache_dir = tmp_path / "yt_cache"
    cache_dir.mkdir()

    def fake_download(self, urls):
        out = cache_dir / "dQw4w9WgXcQ.wav"
        out.write_bytes(b"FAKEWAV")
        return 0

    with mock.patch("yt_dlp.YoutubeDL") as ydl_cls:
        instance = ydl_cls.return_value.__enter__.return_value
        instance.download.side_effect = lambda urls: fake_download(instance, urls)
        out = fetch_audio("https://youtu.be/dQw4w9WgXcQ", cache_dir=cache_dir)
    assert out.exists()
    assert out.name == "dQw4w9WgXcQ.wav"


def test_fetch_audio_raises_youtube_error_on_failure(tmp_path):
    import yt_dlp

    cache_dir = tmp_path / "yt_cache"
    cache_dir.mkdir()
    with mock.patch("yt_dlp.YoutubeDL") as ydl_cls:
        instance = ydl_cls.return_value.__enter__.return_value
        instance.download.side_effect = yt_dlp.utils.DownloadError("private")
        with pytest.raises(YouTubeError):
            fetch_audio("https://youtu.be/dQw4w9WgXcQ", cache_dir=cache_dir)


def _opts_passed_to_ydl(tmp_path, **kwargs):
    # A fresh folder per call, so no call is served from an earlier call's cache.
    cache_dir = tmp_path / f"yt_cache_{len(list(tmp_path.iterdir()))}"
    with mock.patch("yt_dlp.YoutubeDL") as ydl_cls:
        instance = ydl_cls.return_value.__enter__.return_value
        instance.download.side_effect = lambda urls: (cache_dir / "dQw4w9WgXcQ.wav").write_bytes(
            b"FAKEWAV"
        )
        fetch_audio("https://youtu.be/dQw4w9WgXcQ", cache_dir=cache_dir, **kwargs)
    return ydl_cls.call_args.args[0]


def test_fetch_audio_sends_no_cookies_by_default(tmp_path):
    assert "cookiesfrombrowser" not in _opts_passed_to_ydl(tmp_path)
    assert "cookiesfrombrowser" not in _opts_passed_to_ydl(tmp_path, cookies_from_browser=None)


def test_fetch_audio_uses_browser_cookies_only_when_asked(tmp_path):
    opts = _opts_passed_to_ydl(tmp_path, cookies_from_browser=("chrome", "Profile 2"))
    assert opts["cookiesfrombrowser"] == ("chrome", "Profile 2", None, None)
    opts = _opts_passed_to_ydl(tmp_path, cookies_from_browser=("firefox", None))
    assert opts["cookiesfrombrowser"] == ("firefox", None, None, None)


@pytest.mark.parametrize(
    "message",
    [
        "ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm you're not a bot. Use --cookies",
        "ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm you\u2019re not a bot.",
        "ERROR: please confirm you are not a bot",
    ],
)
def test_fetch_audio_raises_bot_blocked_on_bot_check(tmp_path, message):
    import yt_dlp

    with mock.patch("yt_dlp.YoutubeDL") as ydl_cls:
        instance = ydl_cls.return_value.__enter__.return_value
        instance.download.side_effect = yt_dlp.utils.DownloadError(message)
        with pytest.raises(BotBlocked):
            fetch_audio("https://youtu.be/dQw4w9WgXcQ", cache_dir=tmp_path / "yt_cache")


def test_bot_blocked_is_a_youtube_error_and_other_failures_are_not_bot_blocked(tmp_path):
    import yt_dlp

    assert issubclass(BotBlocked, YouTubeError)
    with mock.patch("yt_dlp.YoutubeDL") as ydl_cls:
        instance = ydl_cls.return_value.__enter__.return_value
        instance.download.side_effect = yt_dlp.utils.DownloadError("Video unavailable")
        with pytest.raises(YouTubeError) as info:
            fetch_audio("https://youtu.be/dQw4w9WgXcQ", cache_dir=tmp_path / "yt_cache")
    assert not isinstance(info.value, BotBlocked)


def test_an_age_check_is_not_a_bot_block(tmp_path):
    """R33: "Sign in to confirm your age" is the video's verdict, not a block of the client."""
    import yt_dlp

    message = (
        "ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm your age. This video may be"
        " inappropriate for some users."
    )
    with mock.patch("yt_dlp.YoutubeDL") as ydl_cls:
        instance = ydl_cls.return_value.__enter__.return_value
        instance.download.side_effect = yt_dlp.utils.DownloadError(message)
        with pytest.raises(YouTubeError) as info:
            fetch_audio("https://youtu.be/dQw4w9WgXcQ", cache_dir=tmp_path / "yt_cache")
    assert not isinstance(info.value, BotBlocked)
    assert "confirm your age" in str(info.value)


RATE_LIMITED = (
    "ERROR: [youtube] dQw4w9WgXcQ: Video unavailable. This content isn't available, try again"
    " later. The current session has been rate-limited by YouTube for up to an hour. It is"
    " recommended to use `-t sleep` to add a delay between video requests"
)  # yt-dlp 2026.08.19, extractor/youtube/_video.py


def test_the_session_rate_limit_is_a_block(tmp_path):
    """N1: the rate limit starts "Video unavailable" but is YouTube refusing the client."""
    import yt_dlp

    with mock.patch("yt_dlp.YoutubeDL") as ydl_cls:
        instance = ydl_cls.return_value.__enter__.return_value
        instance.download.side_effect = yt_dlp.utils.DownloadError(RATE_LIMITED)
        with pytest.raises(BotBlocked, match="rate-limited"):
            fetch_audio("https://youtu.be/dQw4w9WgXcQ", cache_dir=tmp_path / "yt_cache")


@pytest.mark.parametrize(
    ("message", "blocked"),
    [
        (RATE_LIMITED, True),
        ("ERROR: [youtube] x: Sign in to confirm you're not a bot.", True),
        ("ERROR: [youtube] x: Video unavailable", False),
        ("ERROR: [youtube] x: Video unavailable. This video is private", False),
        ("ERROR: [youtube] x: Sign in to confirm your age.", False),
    ],
)
def test_is_block_tells_a_refused_client_from_a_refused_video(message, blocked):
    assert is_block(message) is blocked
