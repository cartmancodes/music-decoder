"""The boom-bap beat's sounds, against the reference's measured shapes and the spike."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import hilbert

from music_decoder.productionize.config import BoomBapBeatConfig
from music_decoder.productionize.instruments import boombap_kit as kit

SR = 44_100
CFG = BoomBapBeatConfig()
SPIKE = Path(__file__).resolve().parents[2] / "spikes" / "boombap-beat" / "sounds.py"


def _rms_db(x, t, width=0.010):
    a = int(t * SR)
    return 20 * np.log10(np.sqrt(np.mean(x[a : a + int(width * SR)] ** 2)) + 1e-12)


def _env_db(x, t, ref_t):
    """Level at ``t`` against ``ref_t``, from the Hilbert envelope (no window phase)."""
    e = np.abs(hilbert(x))
    return 20 * np.log10(e[int(t * SR)] / e[int(ref_t * SR)])


def _cycle_hz(x, t):
    """Frequency of the first full cycle after ``t``, from its zero crossings."""
    z = np.where(np.diff(np.signbit(x)))[0]
    z = z[z >= int(t * SR)]
    return SR / (z[2] - z[0])


def test_kick_pitch_falls_from_92_to_about_40_hz():
    x = kit.kick(SR)
    assert len(x) == int(0.5 * SR)
    # 92 Hz at the hit; the first whole cycle (6-18 ms) averages about 83 Hz.
    assert 80.0 <= _cycle_hz(x, 0.0) <= 92.0
    assert 45.0 <= _cycle_hz(x, 0.060) <= 60.0
    assert 40.0 <= _cycle_hz(x, 0.130) <= 45.0


def test_kick_level_is_flat_then_gone():
    x = kit.kick(SR)
    assert abs(_env_db(x, 0.100, 0.050)) < 1.5
    assert _env_db(x, 0.200, 0.050) == pytest.approx(-19.0, abs=3.0)
    assert _env_db(x, 0.300, 0.050) == pytest.approx(-30.0, abs=4.0)
    assert np.abs(x).max() == pytest.approx(1.0)


def test_snare_is_20_db_down_by_about_110_ms():
    x = kit.snare(SR, np.random.default_rng(1))
    assert len(x) == int(0.3 * SR)
    assert _rms_db(x, 0.110, 0.020) <= _rms_db(x, 0.0) - 18.0


def test_snare_and_hat_are_reproducible_per_seed():
    for sound in (kit.snare, kit.hat):
        a = sound(SR, np.random.default_rng(3))
        assert np.array_equal(a, sound(SR, np.random.default_rng(3)))
        assert not np.array_equal(a, sound(SR, np.random.default_rng(4)))
    assert len(kit.hat(SR, np.random.default_rng(3))) == int(0.06 * SR)


def test_bass_second_harmonic_is_5_db_down():
    x = kit.bass(35, 1.0, SR, CFG)[int(0.1 * SR) : int(0.9 * SR)]
    t = np.arange(len(x)) / SR
    f0 = 440.0 * 2 ** ((35 - 69) / 12)

    def amplitude(f):  # projection on the exact frequency: no FFT-bin scalloping
        return np.hypot(x @ np.cos(2 * np.pi * f * t), x @ np.sin(2 * np.pi * f * t))

    assert 20 * np.log10(amplitude(2 * f0) / amplitude(f0)) == pytest.approx(-5.0, abs=0.5)


def test_bass_stops_after_its_length():
    x = kit.bass(35, 0.4, SR, CFG)
    assert len(x) == int(0.48 * SR)
    assert _rms_db(x, 0.4 + 0.06, 0.010) <= _rms_db(x, 0.2) - 40.0


def test_bass_glides_from_start_pitch():
    x = kit.bass(35, 0.5, SR, CFG, start_pitch=40)
    f0 = 440.0 * 2 ** ((35 - 69) / 12)
    assert _cycle_hz(x, 0.0) > f0 * 1.1
    assert _cycle_hz(x, 0.15) == pytest.approx(f0, rel=0.02)


@pytest.mark.skipif(not SPIKE.is_file(), reason="the spike's sounds.py is not here")
def test_kit_matches_the_spike():
    spec = importlib.util.spec_from_file_location("spike_sounds", SPIKE)
    assert spec is not None and spec.loader is not None
    spike = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(spike)
    np.testing.assert_array_equal(kit.kick(SR), spike.kick(SR, np.random.default_rng(5)))
    for name in ("snare", "hat"):
        ours = getattr(kit, name)(SR, np.random.default_rng(5))
        np.testing.assert_array_equal(ours, getattr(spike, name)(SR, np.random.default_rng(5)))
    np.testing.assert_array_equal(kit.bass(35, 0.5, SR, CFG), spike.bass(35, 0.5, SR))
    np.testing.assert_array_equal(
        kit.bass(35, 0.2, SR, CFG, start_pitch=40), spike.bass(35, 0.2, SR, start_pitch=40)
    )
