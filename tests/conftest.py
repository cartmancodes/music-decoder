from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _shipped_compose_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests use the package's phrase model and tune statistics, whatever the shell sets."""
    monkeypatch.delenv("MUSIC_DECODER_PHRASE_MODEL", raising=False)
    monkeypatch.delenv("MUSIC_DECODER_TUNE_STATS", raising=False)


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "music_decoder_data"
    d.mkdir()
    return d
