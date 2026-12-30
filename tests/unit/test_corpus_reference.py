"""Reference evaluation: Hooktheory sections against the extracted melody, with faked fetches."""

from __future__ import annotations

import gzip
import importlib.util
import json
import random
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from music_decoder.compose.tune_corpus import Song, SongNote
from music_decoder.corpus import reference
from music_decoder.corpus.analysis import Analysis
from music_decoder.corpus.extract import Grid
from music_decoder.corpus.pipeline import load_method
from music_decoder.corpus.reference import RefSection, evaluate, load_reference, score
from music_decoder.corpus.state import Layout, layout
from music_decoder.errors import YouTubeError
from music_decoder.ingest.youtube import BotBlocked

ROOT = Path(__file__).resolve().parents[2]
_HOP = 0.01
_BEAT = 0.5  # 120 bpm
_T0 = 1.0  # the first beat and downbeat
_SCALE = (60, 62, 64, 65, 67, 65, 64, 62)
_METHODS = ("contour", "basic-pitch")


# --- Hooktheory fixtures -------------------------------------------------------------------


def _entry(
    video_id: str | None = "vidA",
    *,
    split: str = "TEST",
    tags: tuple[str, ...] = ("MELODY", "HARMONY", "AUDIO_AVAILABLE", "REFINED_ALIGNMENT"),
    beats_per_bar: int = 4,
    melody: list[dict[str, Any]] | None = None,
    refined: tuple[list[int], list[float]] = ([0, 100], [_T0, _T0 + 100 * _BEAT]),
) -> dict[str, Any]:
    if melody is None:
        melody = [{"onset": 0.0, "offset": 1.0, "octave": 0, "pitch_class": 0}]
    return {
        "tags": list(tags),
        "split": split,
        "youtube": {"id": video_id, "url": f"https://youtu.be/{video_id}", "duration": 200.0},
        "alignment": {
            "swing": False,
            "user": {"beats": [0, 1], "times": [0.0, 1.0]},
            "refined": {"beats": refined[0], "times": refined[1]},
        },
        "annotations": {
            "num_beats": 100,
            "meters": [{"beat": 0, "beats_per_bar": beats_per_bar, "beat_unit": 4}],
            "keys": [{"beat": 0, "tonic_pitch_class": 0, "scale_degree_intervals": [2, 2, 1]}],
            "melody": melody,
            "harmony": [],
        },
    }


def _write(path: Path, data: dict[str, Any]) -> Path:
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f)
    else:
        path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _scale_melody(first_beat: int, beats: int, shift: int = 0) -> list[dict[str, Any]]:
    """One note per beat on the fake analysis's scale, from ``first_beat``."""
    out = []
    for i in range(first_beat, first_beat + beats):
        midi = _SCALE[i % len(_SCALE)] + shift
        out.append(
            {
                "onset": float(i),
                "offset": float(i + 1),
                "octave": midi // 12 - 5,
                "pitch_class": midi % 12,
            }
        )
    return out


# --- load_reference ------------------------------------------------------------------------


def test_load_reference_keeps_only_clean_4_4_test_sections(tmp_path: Path) -> None:
    data = {
        "good1": _entry("v1"),
        "good2": _entry("v2"),
        "train": _entry("v3", split="TRAIN"),
        "valid": _entry("v3", split="VALID"),
        "no_audio": _entry("v4", tags=("MELODY", "REFINED_ALIGNMENT")),
        "no_melody": _entry("v4", tags=("HARMONY", "AUDIO_AVAILABLE", "REFINED_ALIGNMENT")),
        "unrefined": _entry("v4", tags=("MELODY", "AUDIO_AVAILABLE")),
        "tempo": _entry(
            "v5", tags=("MELODY", "AUDIO_AVAILABLE", "REFINED_ALIGNMENT", "TEMPO_CHANGES")
        ),
        "meter": _entry(
            "v5", tags=("MELODY", "AUDIO_AVAILABLE", "REFINED_ALIGNMENT", "METER_CHANGES")
        ),
        "key": _entry("v5", tags=("MELODY", "AUDIO_AVAILABLE", "REFINED_ALIGNMENT", "KEY_CHANGES")),
        "waltz": _entry("v6", beats_per_bar=3),
        "no_video": _entry(None),
    }
    path = _write(tmp_path / "Hooktheory.json", data)
    got = load_reference(path, n=50)
    assert sorted(s.key for s in got) == ["good1", "good2"]
    assert {s.key: s.video_id for s in got} == {"good1": "v1", "good2": "v2"}


def test_load_reference_reads_gzip_and_samples_with_a_seed(tmp_path: Path) -> None:
    data = {f"s{i:02d}": _entry(f"v{i}") for i in range(30)}
    path = _write(tmp_path / "Hooktheory.json.gz", data)
    first = [s.key for s in load_reference(path, n=10)]
    assert len(first) == len(set(first)) == 10
    assert [s.key for s in load_reference(path, n=10)] == first
    assert [s.key for s in load_reference(path, n=10, seed=1)] != first
    assert len(load_reference(path, n=100)) == 30


def test_beats_map_to_seconds_over_a_two_point_alignment(tmp_path: Path) -> None:
    melody = [
        {"onset": 1.0, "offset": 2.5, "octave": 0, "pitch_class": 0},
        {"onset": 2.5, "offset": 3.0, "octave": -1, "pitch_class": 9},
        {"onset": 9.0, "offset": 10.0, "octave": 1, "pitch_class": 4},  # past the last point
        {"onset": 4.0, "offset": 4.0, "octave": 0, "pitch_class": 2},  # no length: dropped
    ]
    entry = _entry("v1", melody=melody, refined=([0, 8], [2.0, 6.0]))
    (section,) = load_reference(_write(tmp_path / "h.json", {"k": entry}), n=1)
    assert section.notes_s == [(2.5, 3.25, 60), (3.25, 3.5, 57), (6.5, 7.0, 76)]
    assert section.beat_s == pytest.approx(0.5)


def test_beats_map_piecewise_over_a_longer_alignment(tmp_path: Path) -> None:
    melody = [{"onset": 3.0, "offset": 5.0, "octave": 0, "pitch_class": 0}]
    entry = _entry("v1", melody=melody, refined=([0, 4, 8], [0.0, 2.0, 6.0]))
    (section,) = load_reference(_write(tmp_path / "h.json", {"k": entry}), n=1)
    assert section.notes_s == [(1.5, 3.0, 60)]


# --- score ---------------------------------------------------------------------------------


def _ref(pitches: list[int], *, start_s: float = 10.0, beat_s: float = _BEAT) -> RefSection:
    notes = [(start_s + i * beat_s, start_s + (i + 1) * beat_s, p) for i, p in enumerate(pitches)]
    return RefSection(key="k", video_id="v", notes_s=notes, beat_s=beat_s)


def _grid(n_sixteenths: int = 400, sixteenth_s: float = _BEAT / 4) -> Grid:
    times = sixteenth_s * np.arange(n_sixteenths + 1, dtype=np.float64)
    return Grid(times_s=times, first_downbeat=0, tempo_bpm=60.0 / (4 * sixteenth_s))


def _song(notes: list[tuple[int, int, int]]) -> Song:
    """``notes`` as (onset, duration, pitch) in sixteenths."""
    return Song(
        name="yt-v",
        keys=((0, "major"),),
        tempo=120,
        phrases=(),
        notes=tuple(SongNote(onset=o, duration=d, pitch=p) for o, d, p in notes),
        chords=(),
        bar_keys=((0, "major"),),
    )


def _est(pitches: list[int], *, start_sixteenth: int = 80, shift: int = 0) -> Song:
    """One note a beat (four sixteenths); sixteenth 80 is at 10 s on ``_grid()``."""
    return _song([(start_sixteenth + 4 * i, 4, p + shift) for i, p in enumerate(pitches)])


_PITCHES = [60, 62, 64, 65, 67, 69, 71, 72]


def test_score_is_one_for_an_estimate_equal_to_the_reference() -> None:
    assert score(_ref(_PITCHES), _est(_PITCHES), _grid()) == pytest.approx(1.0)


def test_score_is_zero_for_an_estimate_a_whole_tone_off() -> None:
    assert score(_ref(_PITCHES), _est(_PITCHES, shift=2), _grid()) == 0.0


@pytest.mark.parametrize("shift", [12, -12, 24, -36])
def test_score_folds_the_reference_to_the_estimates_octave(shift: int) -> None:
    assert score(_ref(_PITCHES), _est(_PITCHES, shift=shift), _grid()) == pytest.approx(1.0)


def test_score_ignores_estimates_more_than_half_a_beat_outside_the_reference() -> None:
    inside = [(80 + 4 * i, 4, p) for i, p in enumerate(_PITCHES)]
    # The reference spans 10-14 s at 0.5 s a beat, so estimates count from 9.75 s to 14.25 s;
    # 9.625 s (77) and 14.375 s (115) are just outside, and so is the singing around them.
    outside = [(4, 4, 40), (20, 4, 90), (72, 4, 61), (77, 3, 61), (115, 5, 61), (120, 4, 90)]
    song = _song(sorted(outside + inside))
    assert score(_ref(_PITCHES), song, _grid()) == pytest.approx(1.0)
    # within half a beat, a stray note costs precision
    for stray in (79, 113):  # 9.875 s and 14.125 s
        near = _song(sorted([*inside, (stray, 1, 61)]))
        assert score(_ref(_PITCHES), near, _grid()) == pytest.approx(2 * (8 / 9) / (8 / 9 + 1))


def test_score_allows_onsets_off_by_less_than_a_sixteenth() -> None:
    # On a grid offset by 0.1 s (under the 0.125 s sixteenth) every onset still matches.
    grid = Grid(times_s=_grid().times_s + 0.1, first_downbeat=0, tempo_bpm=120.0)
    assert score(_ref(_PITCHES), _est(_PITCHES), grid) == pytest.approx(1.0)
    late = Grid(times_s=_grid().times_s + 0.2, first_downbeat=0, tempo_bpm=120.0)
    assert score(_ref(_PITCHES), _est(_PITCHES), late) == 0.0


def test_score_rejoins_a_note_extraction_split_at_a_bar_line() -> None:
    ref = RefSection(
        key="k", video_id="v", notes_s=[(10.0, 11.5, 60), (11.5, 12.5, 64)], beat_s=_BEAT
    )
    # 64 from sixteenth 92 to 100 comes out of extraction as two notes, cut at the bar line 96
    held = _song([(80, 12, 60), (92, 4, 64), (96, 4, 64)])
    assert score(ref, held, _grid()) == pytest.approx(1.0)
    # a new pitch on the bar line, or the same pitch sung again off it, is a note of its own
    new_pitch = _song([(80, 12, 60), (92, 4, 64), (96, 4, 67)])
    assert score(ref, new_pitch, _grid()) == pytest.approx(2 * (2 / 3) / (2 / 3 + 1))
    again = _song([(80, 12, 60), (92, 2, 64), (94, 6, 64)])
    assert score(ref, again, _grid()) == pytest.approx(2 * (2 / 3) / (2 / 3 + 1))


def test_score_is_zero_without_estimated_notes_near_the_reference() -> None:
    assert score(_ref(_PITCHES), _song([(300, 4, 60)]), _grid()) == 0.0
    assert score(_ref(_PITCHES), _song([]), _grid()) == 0.0


# --- evaluate ------------------------------------------------------------------------------


def _analysis(video_id: str, *, beats: int = 120) -> Analysis:
    """A sung scale, one note a beat from 1 s; basic-pitch hears it a whole tone high."""
    beat_times = _T0 + _BEAT * np.arange(beats)
    n = round((beat_times[-1] + 2.0) / _HOP)
    f0 = np.full(n, np.nan, dtype=np.float32)
    prob = np.zeros(n, dtype=np.uint8)
    bp = []
    for i, t in enumerate(beat_times[:-1]):
        lo, hi = round(t / _HOP), round((t + _BEAT - 0.06) / _HOP)
        f0[lo:hi] = _SCALE[i % len(_SCALE)]
        prob[lo:hi] = 230
        bp.append((t, t + _BEAT - 0.06, _SCALE[i % len(_SCALE)] + 2, 0.8))
    return Analysis(
        video_id=video_id,
        duration_s=n * _HOP,
        contour_hop_s=_HOP,
        f0_midi=f0,
        voiced_prob=prob,
        bp_notes=np.asarray(bp, dtype=np.float32),
        beat_times_s=beat_times,
        downbeat_times_s=beat_times[::4].copy(),
        meter=4,
        tempo_bpm=120.0,
        key_tonic_pc=0,
        key_mode="major",
        key_margin=0.3,
        chords=[(0.0, float(beat_times[-1]), 0, "maj")],
    )


class _Fakes:
    def __init__(self, *, fail: dict[str, BaseException] | None = None) -> None:
        self.downloads: list[str] = []
        self.analyses: list[str] = []
        self.sleeps: list[float] = []
        self.fail = fail or {}
        self.tmp_seen: list[Path] = []

    def download(self, video_id: str, dest: Path, *, cookies: object) -> Path:
        self.downloads.append(video_id)
        if video_id in self.fail:
            raise self.fail[video_id]
        wav = dest / "audio.wav"
        wav.write_bytes(b"audio")
        return wav

    def analyze(self, wav: Path, video_id: str, *, tmp_dir: Path) -> Analysis:
        assert wav.parent == tmp_dir
        self.tmp_seen.append(tmp_dir)
        self.analyses.append(video_id)
        return _analysis(video_id)

    def kw(self) -> dict[str, Any]:
        return {"download": self.download, "analyze": self.analyze, "sleep": self.sleeps.append}


def _sections(tmp_path: Path, entries: dict[str, dict[str, Any]]) -> list[RefSection]:
    return load_reference(_write(tmp_path / "h.json", entries), n=len(entries))


def _f(beats: int) -> float:
    """Contour F of a section of ``beats`` sung beats: the voice goes on around the section,
    and the one beat within half a beat of it (the note starting where it ends) is a false
    positive.
    """
    return 2 * beats / (2 * beats + 1)


_CONTOUR_F = (_f(16) + _f(16) + _f(24)) / 3


def _contour_sections(tmp_path: Path, shift: int = 0) -> list[RefSection]:
    return _sections(
        tmp_path,
        {
            "a1": _entry("vidA", melody=_scale_melody(8, 16, shift)),
            "a2": _entry("vidA", melody=_scale_melody(40, 16, shift)),
            "b1": _entry("vidB", melody=_scale_melody(16, 24, shift)),
        },
    )


def test_evaluate_picks_the_better_method_and_writes_method_json(tmp_path: Path) -> None:
    lay = layout(tmp_path / "root")
    fakes = _Fakes()
    out = evaluate(_contour_sections(tmp_path), lay, methods=_METHODS, **fakes.kw())
    assert out["methods"]["contour"]["f"] == pytest.approx(_CONTOUR_F)
    assert out["methods"]["contour"]["n"] == 3
    assert out["methods"]["basic-pitch"]["f"] == 0.0
    assert out["methods"]["basic-pitch"]["n"] == 3
    assert len(out["rows"]) == 6
    assert out["method"] == "contour"

    method = json.loads((lay.root / "method.json").read_text(encoding="utf-8"))
    assert method["method"] == "contour"
    assert method["f"] == pytest.approx(_CONTOUR_F)
    assert method["n"] == 3
    assert method["date"] == out["date"]
    assert load_method(lay.root) == "contour"

    report = json.loads((lay.eval / "report.json").read_text(encoding="utf-8"))
    assert report["methods"] == out["methods"]
    assert len(report["rows"]) == 6

    # each video once, analysed in a tmp/ folder that is gone; nothing in songs/
    assert sorted(fakes.downloads) == ["vidA", "vidB"]
    assert sorted(p.name for p in (lay.eval / "analysis").iterdir()) == ["vidA.npz", "vidB.npz"]
    assert all(not p.exists() for p in fakes.tmp_seen)
    assert list(lay.tmp.iterdir()) == []
    assert list(lay.songs.iterdir()) == []
    assert list(lay.analysis.iterdir()) == []
    assert not lay.state.exists()
    assert len(fakes.sleeps) == 1  # a gap before every download but the first


def test_evaluate_reuses_saved_analyses(tmp_path: Path) -> None:
    lay = layout(tmp_path / "root")
    sections = _contour_sections(tmp_path)
    evaluate(sections, lay, methods=_METHODS, **_Fakes().kw())
    again = _Fakes()
    out = evaluate(sections, lay, methods=_METHODS, **again.kw())
    assert again.downloads == [] and again.sleeps == []
    assert out["methods"]["contour"]["f"] == pytest.approx(_CONTOUR_F)


def test_evaluate_waits_a_seeded_gap_before_every_download_but_the_first(tmp_path: Path) -> None:
    lay = layout(tmp_path / "root")
    entries = {
        "a1": _entry("vidA", melody=_scale_melody(8, 16)),
        "b1": _entry("vidB", melody=_scale_melody(8, 16)),
        "c1": _entry("vidC", melody=_scale_melody(8, 16)),
        "d1": _entry("vidD", melody=_scale_melody(8, 16)),
    }
    sections = sorted(_sections(tmp_path, entries), key=lambda s: s.key)
    evaluate(sections[:1], lay, methods=_METHODS, **_Fakes().kw())  # vidA's analysis is kept
    fakes = _Fakes(fail={"vidB": YouTubeError("Video unavailable")})
    evaluate(sections, lay, methods=_METHODS, rng=random.Random(7), **fakes.kw())
    assert fakes.downloads == ["vidB", "vidC", "vidD"]  # a failed download counts as one
    rng = random.Random(7)
    assert fakes.sleeps == [rng.uniform(5.0, 30.0), rng.uniform(5.0, 30.0)]


def test_evaluate_writes_no_method_json_below_half(tmp_path: Path) -> None:
    lay = layout(tmp_path / "root")
    # a fourth off the contour and a minor third off basic-pitch: neither matches
    out = evaluate(_contour_sections(tmp_path, shift=5), lay, methods=_METHODS, **_Fakes().kw())
    assert out["methods"]["contour"]["f"] == 0.0
    assert out["methods"]["basic-pitch"]["f"] == 0.0
    assert out["method"] is None
    assert not (lay.root / "method.json").exists()
    assert load_method(lay.root) == "contour"
    assert (lay.eval / "report.json").exists()


def test_evaluate_records_a_failed_video_and_goes_on(tmp_path: Path) -> None:
    lay = layout(tmp_path / "root")
    fakes = _Fakes(fail={"vidA": YouTubeError("Video unavailable")})
    out = evaluate(_contour_sections(tmp_path), lay, methods=_METHODS, **fakes.kw())
    failed = [r for r in out["rows"] if r["video_id"] == "vidA"]
    assert len(failed) == 4  # two sections, two methods
    assert all(r["f"] is None and "Video unavailable" in r["error"] for r in failed)
    assert out["methods"]["contour"] == {"f": pytest.approx(_f(24)), "n": 1}
    assert not (lay.eval / "analysis" / "vidA.npz").exists()
    assert list(lay.tmp.iterdir()) == []


def test_evaluate_records_a_failed_extraction(tmp_path: Path) -> None:
    lay = layout(tmp_path / "root")
    fakes = _Fakes()

    def silent(wav: Path, video_id: str, *, tmp_dir: Path) -> Analysis:
        a = _analysis(video_id)
        if video_id == "vidB":
            a.voiced_prob[:] = 0  # the contour has nothing to place the grid on
        return a

    kw = fakes.kw() | {"analyze": silent}
    out = evaluate(_contour_sections(tmp_path), lay, methods=_METHODS, **kw)
    (row,) = [r for r in out["rows"] if r["video_id"] == "vidB" and r["method"] == "contour"]
    assert row["f"] is None and "ValueError" in row["error"]
    assert out["methods"]["contour"]["n"] == 2
    assert out["methods"]["basic-pitch"]["n"] == 3


def test_evaluate_stops_when_youtube_blocks(tmp_path: Path) -> None:
    lay = layout(tmp_path / "root")
    fakes = _Fakes(fail={"vidA": BotBlocked("Sign in to confirm you're not a bot")})
    with pytest.raises(BotBlocked):
        evaluate(_contour_sections(tmp_path), lay, methods=_METHODS, **fakes.kw())
    assert fakes.downloads == ["vidA"]
    assert list(lay.tmp.iterdir()) == []
    assert not (lay.root / "method.json").exists()


# --- the script ----------------------------------------------------------------------------


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "youtube_corpus", ROOT / "scripts" / "youtube_corpus.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _faked_evaluate(monkeypatch: pytest.MonkeyPatch, fakes: _Fakes, seen: dict[str, Any]) -> None:
    real = reference.evaluate

    def fake(sections: list[RefSection], lay: Layout, **kw: Any) -> dict[str, Any]:
        seen.update(kw, n=len(sections))
        return real(sections, lay, methods=kw["methods"], cookies=kw["cookies"], **fakes.kw())

    monkeypatch.setattr(reference, "evaluate", fake)


def test_the_script_evaluates_and_prints_each_methods_f(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    entries = {
        "a1": _entry("vidA", melody=_scale_melody(16, 24)),
        "b1": _entry("vidB", melody=_scale_melody(16, 24)),
        "c1": _entry("vidC", melody=_scale_melody(16, 24)),
    }
    hooktheory = _write(tmp_path / "Hooktheory.json.gz", entries)
    root = tmp_path / "root"
    seen: dict[str, Any] = {}
    _faked_evaluate(monkeypatch, _Fakes(), seen)
    argv = ["eval-reference", "--root", str(root), "--hooktheory", str(hooktheory), "--n", "2"]
    rc = _script().main([*argv, "--cookies-from-browser", "firefox:work"])
    assert rc == 0
    assert seen["n"] == 2
    assert seen["cookies"] == ("firefox", "work")
    assert tuple(seen["methods"]) == _METHODS
    out = capsys.readouterr().out
    assert f"contour: F {_f(24):.3f} over 2 sections" in out
    assert "basic-pitch: F 0.000 over 2 sections" in out
    assert "method.json: contour" in out
    assert not (root / "state.sqlite").exists()


def test_the_script_exits_3_when_youtube_blocks_the_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hooktheory = _write(tmp_path / "h.json", {"a1": _entry("vidA", melody=_scale_melody(8, 16))})
    _faked_evaluate(monkeypatch, _Fakes(fail={"vidA": BotBlocked("Sign in")}), {})
    argv = ["eval-reference", "--root", str(tmp_path / "root"), "--hooktheory", str(hooktheory)]
    assert _script().main(argv) == 3
    assert "--cookies-from-browser" in capsys.readouterr().err
