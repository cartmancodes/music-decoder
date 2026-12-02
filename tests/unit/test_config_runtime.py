from pathlib import Path

import pytest

from music_decoder.config.runtime import RuntimeConfig, load_runtime_config


def test_load_runtime_config_reads_yaml(tmp_path: Path):
    cfg_path = tmp_path / "runtime.yaml"
    cfg_path.write_text(
        """
        youtube_cache_dir: /tmp/yt_cache
        composition_out_dir: /tmp/compositions
        """
    )
    cfg = load_runtime_config(cfg_path)
    assert isinstance(cfg, RuntimeConfig)
    assert cfg.youtube_cache_dir == Path("/tmp/yt_cache")
    assert cfg.composition_out_dir == Path("/tmp/compositions")


def test_env_overrides_yaml(tmp_path: Path, monkeypatch):
    cfg_path = tmp_path / "runtime.yaml"
    cfg_path.write_text(
        "youtube_cache_dir: /tmp/yt_cache\n"
        "composition_out_dir: /tmp/compositions\n"
        "log_level: INFO\n"
    )
    monkeypatch.setenv("MUSIC_DECODER_YOUTUBE_CACHE_DIR", "/tmp/override_yt")
    cfg = load_runtime_config(cfg_path)
    assert cfg.youtube_cache_dir == Path("/tmp/override_yt")


def test_missing_required_key_raises(tmp_path: Path):
    cfg_path = tmp_path / "runtime.yaml"
    cfg_path.write_text("composition_out_dir: /tmp/c\n")
    with pytest.raises(ValueError, match="youtube_cache_dir"):
        load_runtime_config(cfg_path)


def test_runtime_config_has_youtube_cache_dir(tmp_path, monkeypatch):
    yaml_path = tmp_path / "runtime.yaml"
    yaml_path.write_text(
        "data_dir: ~/.music-decoder\n"
        "log_level: INFO\n"
        "youtube_cache_dir: ~/.music-decoder/yt_cache\n"
        "composition_out_dir: ~/.music-decoder/compositions\n"
    )
    from music_decoder.config.runtime import load_runtime_config

    cfg = load_runtime_config(yaml_path)
    assert str(cfg.youtube_cache_dir).endswith("yt_cache")
    assert str(cfg.composition_out_dir).endswith("compositions")


def test_runtime_config_exposes_full_schema(tmp_path: Path):
    cfg_path = tmp_path / "runtime.yaml"
    cfg_path.write_text(
        "data_dir: /tmp/md\n"
        "fluidsynth_soundfont: GeneralUser-GS.sf2\n"
        "youtube_cache_dir: ${data_dir}/yt_cache\n"
        "composition_out_dir: ${data_dir}/compositions\n"
    )
    cfg = load_runtime_config(cfg_path)
    assert cfg.data_dir == Path("/tmp/md")
    assert cfg.fluidsynth_soundfont == "GeneralUser-GS.sf2"
    # ${data_dir} interpolation resolves into nested paths.
    assert cfg.youtube_cache_dir == Path("/tmp/md/yt_cache")
    assert cfg.composition_out_dir == Path("/tmp/md/compositions")


def test_runtime_config_defaults_for_optional_fields(tmp_path: Path):
    cfg_path = tmp_path / "runtime.yaml"
    cfg_path.write_text(
        "youtube_cache_dir: /tmp/yt_cache\n"
        "composition_out_dir: /tmp/compositions\n"
        "log_level: INFO\n"
    )
    cfg = load_runtime_config(cfg_path)
    # Old YAMLs without the new keys still load with defaults.
    assert cfg.data_dir == Path("~/.music-decoder")
    assert cfg.fluidsynth_soundfont == "GeneralUser-GS.sf2"


def test_runtime_yaml_still_carrying_removed_keys_loads(tmp_path: Path):
    cfg_path = tmp_path / "runtime.yaml"
    cfg_path.write_text(
        "youtube_cache_dir: /tmp/yt_cache\n"
        "composition_out_dir: /tmp/compositions\n"
        "log_level: INFO\n"
        "ffmpeg_path: ffmpeg\n"
        "model_cache_dir: /tmp/models\n"
        "fixture_dir: /tmp/fixtures\n"
        "sample_rate_hz: 22050\n"
    )
    cfg = load_runtime_config(cfg_path)
    assert cfg.youtube_cache_dir == Path("/tmp/yt_cache")
    for removed in ("log_level", "ffmpeg_path", "model_cache_dir", "fixture_dir", "sample_rate_hz"):
        assert not hasattr(cfg, removed)


def test_runtime_yaml_without_log_level_loads(tmp_path: Path):
    cfg_path = tmp_path / "runtime.yaml"
    cfg_path.write_text("youtube_cache_dir: /tmp/yt\ncomposition_out_dir: /tmp/c\n")
    assert load_runtime_config(cfg_path).composition_out_dir == Path("/tmp/c")
