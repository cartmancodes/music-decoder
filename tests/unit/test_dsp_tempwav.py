from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile

from music_decoder.dsp.tempwav import temp_wav, write_wav_pcm16


def test_temp_wav_roundtrip_and_cleanup() -> None:
    x = np.linspace(-1, 1, 2205, dtype=np.float32)
    with temp_wav(x, 22050) as p:
        sr, data = wavfile.read(p)
        assert sr == 22050
        assert data.dtype == np.int16
        assert data.shape == (2205,)
    assert not p.exists()


def test_temp_wav_cleans_up_on_error() -> None:
    x = np.zeros(100, dtype=np.float32)
    try:
        with temp_wav(x, 22050) as p:
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert not p.exists()


def test_write_wav_pcm16_scales_to_the_requested_peak(tmp_path: Path) -> None:
    x = np.array([0.0, 0.25, -0.5, 0.1], dtype=np.float32)
    out = tmp_path / "a.wav"
    write_wav_pcm16(out, x, 22050, peak=0.9)
    sr, data = wavfile.read(out)
    assert sr == 22050
    assert data.dtype == np.int16
    assert int(np.abs(data).max()) == int(0.9 * 32767)


def test_write_wav_pcm16_silent_signal_stays_silent(tmp_path: Path) -> None:
    out = tmp_path / "s.wav"
    write_wav_pcm16(out, np.zeros(64, dtype=np.float32), 22050, peak=0.9)
    _, data = wavfile.read(out)
    assert data.dtype == np.int16
    assert not data.any()


def test_write_wav_pcm16_without_peak_writes_the_samples_as_given(tmp_path: Path) -> None:
    x = np.array([0.0, 0.5, -0.25], dtype=np.float32)
    out = tmp_path / "raw.wav"
    write_wav_pcm16(out, x, 8000)
    _, data = wavfile.read(out)
    assert data.tolist() == (x * 32767).astype(np.int16).tolist()
