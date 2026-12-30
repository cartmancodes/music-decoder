# tests/unit/test_separation.py
import numpy as np


def test_separate_vocals_accompaniment_is_mix_minus_vocals(monkeypatch):
    from music_decoder.separation import demucs

    samples = np.random.randn(22050).astype(np.float32) * 0.1
    seen = {}

    def fake_stem(samples, sr, stem, *, allow_mps):
        seen.update(stem=stem, sr=sr, allow_mps=allow_mps)
        return samples * 0.3

    monkeypatch.setattr(demucs, "_demucs_stem", fake_stem)
    vocals, accompaniment = demucs.separate_vocals(samples, 22050)
    assert seen == {"stem": "vocals", "sr": 22050, "allow_mps": True}
    np.testing.assert_allclose(vocals, samples * 0.3)
    np.testing.assert_allclose(accompaniment, samples - samples * 0.3, atol=1e-7)
    assert vocals.dtype == accompaniment.dtype == np.float32


def test_guitar_stem_stays_off_mps(monkeypatch):
    from music_decoder.separation import demucs

    seen = {}

    def fake_stem(samples, sr, stem, *, allow_mps):
        seen.update(stem=stem, allow_mps=allow_mps)
        return samples

    monkeypatch.setattr(demucs, "_demucs_stem", fake_stem)
    demucs._apply_demucs(np.zeros(10, dtype=np.float32), 22050)
    assert seen == {"stem": "guitar", "allow_mps": False}
