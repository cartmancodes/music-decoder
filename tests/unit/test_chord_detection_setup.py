# tests/unit/test_chord_detection_setup.py
"""How the public adapter and the corpus analysis set chord detection up.

Both hand detect_chords the templated vocabulary, hop 512 and, for a madmom
backend, the samples in a temporary WAV; each keeps its own minimum segment
length (the adapter 0.25 s, the corpus the YAML's value).
"""

from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import yaml

from music_decoder.chords.templates import QUALITIES
from music_decoder.config.hyperparameters import ChordDetectionParams
from music_decoder.types import BeatGrid, ChordRecognitionResult, ChordSegment

SR = 22050
_HPSS = "music_decoder.dsp.chroma.compute_chroma_with_hpss"
_SEGMENT = ChordSegment(start_s=0.0, end_s=4.0, root="C", quality="maj", confidence=0.9)


def _grid() -> BeatGrid:
    beats = [0.0, 1.0, 2.0, 3.0, 4.0]
    return BeatGrid(
        tempo_bpm=60.0,
        beat_times_s=np.asarray(beats, dtype=float),
        downbeat_times_s=np.asarray(beats[::4], dtype=float),
        ts_numerator=4,
        ts_denominator=4,
        ts_confidence=0.6,
        ts_assumed=False,
    )


def _samples() -> np.ndarray:
    return np.zeros(SR * 4, dtype=np.float32)


def _chroma() -> np.ndarray:
    return np.ones((12, 200), dtype=np.float32)


class _Spy:
    """Stands in for detect_chords; notes its arguments and whether the WAV exists."""

    def __init__(self) -> None:
        self.kwargs: dict = {}
        self.wav_existed = False

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        path = kwargs["audio_path"]
        self.wav_existed = path is not None and Path(path).is_file()
        return ChordRecognitionResult(
            segments=[_SEGMENT], median_confidence=0.9, skipped_reason=None
        )


def _yaml(tmp_path: Path, chord_detection: str) -> Path:
    """The bundled YAML with its chord_detection section replaced."""
    from music_decoder.config.hyperparameters import _PROJECT_ROOT_HP

    raw = yaml.safe_load(_PROJECT_ROOT_HP.read_text())
    raw["chord_detection"] = yaml.safe_load(chord_detection)
    path = tmp_path / "hp.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize(
    ("backend", "wants_wav"),
    [("madmom_deep_chroma", True), ("madmom_cnn", True), ("template_hmm", False)],
)
def test_recognize_chords_sets_detection_up(backend, wants_wav):
    from music_decoder.chords import recognize_chords

    spy = _Spy()
    chroma = _chroma()
    grid = _grid()
    with (
        mock.patch("music_decoder.chords._resolve_backend", return_value=backend),
        mock.patch("music_decoder.chords.api.detect_chords", spy),
    ):
        segs = recognize_chords(_samples(), SR, beat_grid=grid, chroma=chroma)
    assert segs == (_SEGMENT,)
    assert spy.kwargs["params"] == ChordDetectionParams(
        qualities=list(QUALITIES),
        hmm_self_transition_prob=0.9,
        no_chord_threshold=0.3,
        min_segment_duration_s=0.25,
        backend=backend,
    )
    assert spy.kwargs["hop_length"] == 512
    assert spy.kwargs["sr"] == SR
    assert spy.kwargs["chroma"] is chroma
    assert spy.kwargs["beat_grid"] is grid
    assert spy.wav_existed is wants_wav
    if wants_wav:
        assert str(spy.kwargs["audio_path"]).endswith(".wav")
        assert not Path(spy.kwargs["audio_path"]).exists()
    else:
        assert spy.kwargs["audio_path"] is None


def test_recognize_chords_computes_hpss_chroma_with_margin_8():
    from music_decoder.chords import recognize_chords

    spy = _Spy()
    chroma = _chroma()
    samples = _samples()
    with (
        mock.patch("music_decoder.chords._resolve_backend", return_value="template_hmm"),
        mock.patch("music_decoder.chords.api.detect_chords", spy),
        mock.patch(_HPSS, return_value=chroma) as hpss,
    ):
        recognize_chords(samples, SR, beat_grid=_grid())
    hpss.assert_called_once_with(samples, sr=SR, hpss_margin=8.0)
    assert spy.kwargs["chroma"] is chroma


def test_corpus_chroma_is_hpss_chroma_with_margin_8():
    from music_decoder.corpus import analysis

    samples = _samples()
    chroma = _chroma()
    with mock.patch(_HPSS, return_value=chroma) as hpss:
        assert analysis.DEFAULT_STEPS.chroma(samples, SR) is chroma
    hpss.assert_called_once_with(samples, sr=SR, hpss_margin=8.0)


def test_corpus_chords_take_the_bundled_yaml_with_the_templated_vocabulary(monkeypatch):
    from music_decoder.corpus import analysis

    monkeypatch.delenv("MUSIC_DECODER_HYPERPARAMETERS", raising=False)
    spy = _Spy()
    chroma = _chroma()
    grid = _grid()
    with mock.patch("music_decoder.chords.api.detect_chords", spy):
        segs = analysis.DEFAULT_STEPS.chords(_samples(), SR, chroma, grid)
    assert list(segs) == [_SEGMENT]
    assert spy.kwargs["params"] == ChordDetectionParams(
        qualities=list(QUALITIES),
        hmm_self_transition_prob=0.9,
        no_chord_threshold=0.3,
        min_segment_duration_s=0.4,
        backend="madmom_deep_chroma",
    )
    assert spy.kwargs["hop_length"] == 512
    assert spy.kwargs["chroma"] is chroma
    assert spy.kwargs["beat_grid"] is grid
    assert spy.wav_existed is True
    assert not Path(spy.kwargs["audio_path"]).exists()


def test_corpus_chords_keep_every_other_yaml_value(tmp_path, monkeypatch):
    from music_decoder.corpus import analysis

    path = _yaml(
        tmp_path,
        "{backend: template_hmm, qualities: [maj], min_segment_duration_s: 0.7,"
        " hmm_self_transition_prob: 0.6, no_chord_threshold: 0.2}",
    )
    monkeypatch.setenv("MUSIC_DECODER_HYPERPARAMETERS", str(path))
    spy = _Spy()
    with mock.patch("music_decoder.chords.api.detect_chords", spy):
        analysis.DEFAULT_STEPS.chords(_samples(), SR, _chroma(), _grid())
    assert spy.kwargs["params"] == ChordDetectionParams(
        qualities=list(QUALITIES),
        hmm_self_transition_prob=0.6,
        no_chord_threshold=0.2,
        min_segment_duration_s=0.7,
        backend="template_hmm",
    )
    assert spy.kwargs["audio_path"] is None
