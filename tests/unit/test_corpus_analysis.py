"""Heavy analysis of one song: every model step is faked, so no model runs here."""

from __future__ import annotations

import dataclasses
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from music_decoder.corpus import analysis as analysis_module
from music_decoder.corpus.analysis import (
    ANALYSIS_VERSION,
    CONTOUR_HOP_S,
    DEFAULT_STEPS,
    Analysis,
    analyze,
    load_analysis,
    save_analysis,
)
from music_decoder.dsp.tempwav import temp_wav
from music_decoder.errors import BeatTrackingError
from music_decoder.types import BeatGrid, ChordSegment, KeyEstimate

_SR = 22_050
_SECONDS = 2.0


def _wav(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    path = tmp_path / "song.wav"
    sf.write(path, (rng.standard_normal(int(_SECONDS * _SR)) * 0.1).astype(np.float32), _SR)
    return path


_GRID = BeatGrid(
    tempo_bpm=120.0,
    beat_times_s=np.array([0.1, 0.6, 1.1, 1.6]),
    downbeat_times_s=np.array([0.1]),
    ts_numerator=4,
    ts_denominator=4,
    ts_confidence=0.8,
    ts_assumed=False,
)
_F0 = np.array([np.nan, 60.0, 60.2, np.nan, 67.5], dtype=np.float32)
_VOICED = np.array([3, 200, 255, 0, 140], dtype=np.uint8)
_NOTES = np.array([[0.1, 0.5, 60.0, 0.7], [0.6, 1.0, 67.0, 0.4]], dtype=np.float32)
_SEGMENTS = [
    ChordSegment(start_s=0.0, end_s=1.0, root="N", quality="", confidence=0.0),
    ChordSegment(start_s=1.0, end_s=2.0, root="A", quality="min", confidence=0.9),
]
_KEY = KeyEstimate(tonic="A", mode="minor", profile="fusion", correlation=0.8, margin=0.12)


def _fake_steps(calls: dict[str, object] | None = None) -> object:
    seen: dict[str, object] = calls if calls is not None else {}

    def vocals(samples, sr):
        seen["vocals_sr"] = sr
        return samples * 0.25, samples * 0.75

    def contour(vocals, sr):
        seen["contour_in"] = vocals
        return _F0, _VOICED

    def bp_notes(vocals, sr):
        seen["bp_in"] = vocals
        return _NOTES

    def beats(mix, sr):
        seen["beats_in"] = mix
        return _GRID

    def chroma(accompaniment, sr):
        seen["chroma_in"] = accompaniment
        return np.ones((12, 4), dtype=np.float32)

    def chords(accompaniment, sr, chroma, grid):
        seen["chords_grid"] = grid
        return _SEGMENTS

    def key(accompaniment, sr, chroma, segments):
        seen["key_chords"] = segments
        return _KEY

    return dataclasses.replace(
        DEFAULT_STEPS,
        vocals=vocals,
        contour=contour,
        bp_notes=bp_notes,
        beats=beats,
        chroma=chroma,
        chords=chords,
        key=key,
    )


def test_analyze_returns_the_steps_values(tmp_path: Path) -> None:
    calls: dict[str, object] = {}
    a = analyze(_wav(tmp_path), "abc123XYZ_-", steps=_fake_steps(calls))

    assert a.video_id == "abc123XYZ_-"
    assert a.duration_s == pytest.approx(_SECONDS)
    assert a.contour_hop_s == CONTOUR_HOP_S == 0.01
    np.testing.assert_array_equal(a.f0_midi, _F0)
    assert a.f0_midi.dtype == np.float32
    np.testing.assert_array_equal(a.voiced_prob, _VOICED)
    assert a.voiced_prob.dtype == np.uint8
    np.testing.assert_array_equal(a.bp_notes, _NOTES)
    np.testing.assert_array_equal(a.beat_times_s, _GRID.beat_times_s)
    np.testing.assert_array_equal(a.downbeat_times_s, _GRID.downbeat_times_s)
    assert a.meter == 4
    assert a.tempo_bpm == 120.0
    assert (a.key_tonic_pc, a.key_mode, a.key_margin) == (9, "minor", 0.12)
    assert a.chords == [(0.0, 1.0, -1, ""), (1.0, 2.0, 9, "min")]

    # The vocal steps get the vocal stem, the beats the mix, harmony the accompaniment.
    mix = calls["beats_in"]
    np.testing.assert_allclose(calls["contour_in"], mix * 0.25)
    np.testing.assert_allclose(calls["bp_in"], mix * 0.25)
    np.testing.assert_allclose(calls["chroma_in"], mix * 0.75)
    assert calls["chords_grid"] is _GRID
    assert calls["key_chords"] == _SEGMENTS


def test_flat_tonic_maps_to_its_pitch_class(tmp_path: Path) -> None:
    steps = dataclasses.replace(
        _fake_steps(),
        key=lambda *_: dataclasses.replace(_KEY, tonic="Bb", mode="major"),
        chords=lambda *_: [ChordSegment(0.0, 2.0, "Eb", "maj", 1.0)],
    )
    a = analyze(_wav(tmp_path), "v", steps=steps)
    assert (a.key_tonic_pc, a.key_mode) == (10, "major")
    assert a.chords == [(0.0, 2.0, 3, "maj")]


def test_no_beats_is_a_clear_error(tmp_path: Path) -> None:
    steps = dataclasses.replace(_fake_steps(), beats=lambda *_: None)
    with pytest.raises(BeatTrackingError, match="no beats"):
        analyze(_wav(tmp_path), "v", steps=steps)


def _synthetic(seconds: float = 210.0) -> Analysis:
    """A song-sized analysis with realistic value ranges."""
    rng = np.random.default_rng(1)
    t = int(seconds / CONTOUR_HOP_S) + 1
    f0 = (60 + 7 * np.sin(np.arange(t) / 50.0) + rng.normal(0, 0.1, t)).astype(np.float32)
    f0[rng.random(t) < 0.4] = np.nan
    voiced = rng.integers(0, 256, t).astype(np.uint8)
    starts = np.sort(rng.uniform(0, seconds, 900))
    notes = np.stack(
        [starts, starts + 0.3, rng.integers(48, 80, 900), rng.random(900)], axis=1
    ).astype(np.float32)
    beats = np.arange(0.2, seconds, 0.5)
    chords = [
        (float(s), float(s + 2.0), int(rng.integers(-1, 12)), "min")
        for s in np.arange(0, seconds, 2.0)
    ]
    return Analysis(
        video_id="dQw4w9WgXcQ",
        duration_s=seconds,
        contour_hop_s=CONTOUR_HOP_S,
        f0_midi=f0,
        voiced_prob=voiced,
        bp_notes=notes,
        beat_times_s=beats,
        downbeat_times_s=beats[::4],
        meter=4,
        tempo_bpm=120.0,
        key_tonic_pc=9,
        key_mode="minor",
        key_margin=0.0731,
        chords=chords,
    )


def _assert_same(a: Analysis, b: Analysis) -> None:
    for field in dataclasses.fields(Analysis):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, np.ndarray):
            assert x.dtype == y.dtype, field.name
            np.testing.assert_array_equal(x, y, err_msg=field.name)  # NaNs compare equal
        else:
            assert x == y, field.name
            assert type(x) is type(y), field.name


def test_save_load_round_trips_exactly(tmp_path: Path) -> None:
    a = _synthetic()
    path = tmp_path / "dQw4w9WgXcQ.npz"
    save_analysis(a, path)
    b = load_analysis(path)
    _assert_same(a, b)
    assert np.isnan(b.f0_midi).any()


def test_round_trip_with_no_notes_and_no_chords(tmp_path: Path) -> None:
    a = dataclasses.replace(
        _synthetic(10.0), bp_notes=np.zeros((0, 4), dtype=np.float32), chords=[]
    )
    path = tmp_path / "x.npz"
    save_analysis(a, path)
    _assert_same(a, load_analysis(path))


def test_saved_file_holds_no_audio(tmp_path: Path) -> None:
    a = _synthetic()
    path = tmp_path / "a.npz"
    save_analysis(a, path)
    frames = a.duration_s / a.contour_hop_s + 1
    with np.load(path, allow_pickle=False) as z:
        assert z.files  # something was saved
        for name in z.files:
            arr = z[name]
            rows = arr.shape[0] if arr.ndim else 1
            assert rows <= frames or rows <= 10_000, name


def test_a_210_s_analysis_is_under_400_kb(tmp_path: Path) -> None:
    path = tmp_path / "a.npz"
    save_analysis(_synthetic(210.0), path)
    assert path.stat().st_size < 400_000


def test_save_leaves_no_part_file_and_keeps_the_name(tmp_path: Path) -> None:
    path = tmp_path / "abc.npz"
    save_analysis(_synthetic(5.0), path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["abc.npz"]


def test_load_rejects_another_version(tmp_path: Path) -> None:
    path = tmp_path / "a.npz"
    save_analysis(_synthetic(5.0), path)
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = str(arrays["meta"]).replace(
        f'"version": {ANALYSIS_VERSION}', f'"version": {ANALYSIS_VERSION + 1}'
    )
    arrays["meta"] = np.array(meta)
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="version"):
        load_analysis(path)


def _recording_temp_files(seen: list[Path]):
    """A bp_notes fake that writes a temp WAV the way the real steps do."""

    def bp_notes(vocals, sr):
        with temp_wav(vocals, sr) as path:
            seen.append(path)
        with tempfile.TemporaryDirectory() as folder:
            seen.append(Path(folder))
        return _NOTES

    return bp_notes


def test_temp_files_land_in_the_given_folder(tmp_path: Path) -> None:
    wav = _wav(tmp_path)
    song_tmp = tmp_path / "tmp" / "vid"
    song_tmp.mkdir(parents=True)
    before = tempfile.tempdir
    seen: list[Path] = []
    steps = dataclasses.replace(_fake_steps(), bp_notes=_recording_temp_files(seen))
    analyze(wav, "vid", steps=steps, tmp_dir=song_tmp)
    assert seen
    for path in seen:
        assert path.resolve().parent == song_tmp.resolve(), path
    assert tempfile.tempdir == before


def test_temp_folder_is_restored_when_analysis_fails(tmp_path: Path) -> None:
    before = tempfile.tempdir
    steps = dataclasses.replace(_fake_steps(), beats=lambda *_: None)
    with pytest.raises(BeatTrackingError):
        analyze(_wav(tmp_path), "v", steps=steps, tmp_dir=tmp_path)
    assert tempfile.tempdir == before


def test_save_goes_through_a_part_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replaced: list[tuple[str, str]] = []
    real = os.replace

    def spy(src: Path, dst: Path) -> None:
        replaced.append((Path(src).name, Path(dst).name))
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    save_analysis(_synthetic(5.0), tmp_path / "a.npz")
    assert replaced == [("a.npz.part", "a.npz")]
    assert [p.name for p in tmp_path.iterdir()] == ["a.npz"]


def test_failed_save_leaves_no_part_file(tmp_path: Path, monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(analysis_module.np, "savez_compressed", boom)
    with pytest.raises(OSError, match="disk full"):
        save_analysis(_synthetic(5.0), tmp_path / "a.npz")
    assert list(tmp_path.iterdir()) == []
