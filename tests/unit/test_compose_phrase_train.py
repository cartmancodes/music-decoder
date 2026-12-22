"""Phrase model training on the mini corpus."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from music_decoder.compose import phrase_train as ptr
from music_decoder.compose.phrase_model import WEIGHTS_PATH, PhraseMeta, load_phrase_model
from music_decoder.compose.phrase_tokens import SLOTS_PER_BAR, Encoded, encode_song
from music_decoder.compose.tune_corpus import Song, SongNote
from music_decoder.corpus.record import write_record

MINI = Path(__file__).parents[1] / "fixtures" / "compose" / "pop909_mini"


def test_build_on_the_mini_corpus_writes_a_loadable_model(tmp_path):
    out = tmp_path / "m.npz"
    meta = ptr.build(
        MINI,
        out,
        arch={"d": 16, "layers": 1, "heads": 2},
        steps=3,
        seed=0,
        temperature=1.0,
        nucleus=1.0,
        figure_length=4,
        device="cpu",
    )
    assert isinstance(meta, PhraseMeta)
    m = load_phrase_model(out)
    assert m.meta == meta
    assert meta.split_seed == ptr.SPLIT_SEED == 909
    assert meta.licence == "MIT" and meta.sources == ptr.SOURCES
    assert meta.aim == "all held-out songs"
    assert meta.pitch_lo <= meta.pitch_hi and m.vocab == meta.pitch_hi - meta.pitch_lo + 2
    assert np.isfinite(meta.heldout_bits) and meta.heldout_bits > 0
    assert set(meta.surprise) <= {"major", "minor"}
    assert all(iqr >= 0 for _, iqr in meta.surprise.values())
    assert meta.figure_length == 4
    assert len(m.figures) > 0


def test_split_is_by_song_and_seeded():
    names = [f"{i:03d}" for i in range(100)]
    a, b = ptr.split(names, 909), ptr.split(names, 909)
    assert a == b
    assert [len(a[k]) for k in ("train", "valid", "heldout")] == [80, 10, 10]
    assert sorted(a["train"] + a["valid"] + a["heldout"]) == names
    assert ptr.split(names, 1) != a


def test_pitch_range_is_the_narrowest_covering_window():
    vals = np.array([0] * 995 + [40] * 5)
    assert ptr.pitch_range(vals, 0.995) == (0, 0)
    assert ptr.pitch_range(np.arange(-5, 6), 1.0) == (-5, 5)


BARS = 40
MAJOR_LINE = [60, 62, 64, 65, 67, 65, 64, 62]
MINOR_LINE = [57, 59, 60, 62, 64, 62, 60, 59]


def _song(name: str, *, minor: bool, every: int) -> Song:
    """A 40-bar song with a capital phrase on every bar and a note every ``every`` sixteenths."""
    key = (9, "minor") if minor else (0, "major")
    line = MINOR_LINE if minor else MAJOR_LINE
    onsets = range(0, BARS * SLOTS_PER_BAR, every)
    return Song(
        name=name,
        keys=(key,),
        tempo=100,
        phrases=tuple(("A", b, 1) for b in range(BARS)),
        notes=tuple(SongNote(t, every, line[i % len(line)]) for i, t in enumerate(onsets)),
        chords=(),
        bar_keys=(key,) * BARS,
    )


def _window_bits(model, song: Song) -> list[float]:
    """Bits per bar of each 8-bar window of ``song``, read by the saved model."""
    enc = encode_song(song, model.meta.pitch_lo, model.meta.pitch_hi)
    wins = []
    for b in range(BARS - ptr.WINDOW_BARS + 1):
        sl = slice(b * SLOTS_PER_BAR, (b + ptr.WINDOW_BARS) * SLOTS_PER_BAR)
        wins.append(Encoded(enc.tokens[sl], {k: v[sl] for k, v in enc.cond.items()}, frozenset()))
    return [float(x.sum()) / ptr.WINDOW_BARS for x in model.slot_bits_many(wins)]


def test_build_songs_aims_the_surprise_target_at_the_aimed_songs(tmp_path):
    names = [f"{i:03d}" for i in range(23)] + [f"yt-{i:02d}" for i in range(9)]
    held = ptr.split(sorted(names), ptr.SPLIT_SEED)["heldout"]
    aimed = [n for n in held if n.startswith("yt-")]
    other = sorted(n for n in held if not n.startswith("yt-"))
    assert len(aimed) == 1 and len(other) == 3  # these names hold out one aimed song

    # aimed songs: dense major; the rest sparse: held-out ones major but the last, which is
    # minor, training ones alternating
    def minor(i: int, n: str) -> bool:
        return n == other[-1] or (n not in held and not n.startswith("yt-") and i % 2 == 1)

    songs = {
        n: _song(n, minor=minor(i, n), every=2 if n.startswith("yt-") else 8)
        for i, n in enumerate(names)
    }
    out = tmp_path / "yt.npz"
    meta = ptr.build_songs(
        songs,
        out,
        aim=lambda n: n.startswith("yt-"),
        sources=["test songs"],
        licence="test",
        arch={"d": 16, "layers": 2, "heads": 2},
        steps=24,  # 20 would hit OneCycleLR's zero-length warm-up (0.05 * 20 - 1 == 0)
        seed=0,
        temperature=1.0,
        nucleus=1.0,
        figure_length=4,
        device="cpu",
    )
    m = load_phrase_model(out)
    assert m.meta == meta and meta.sources == ["test songs"] and meta.licence == "test"
    aimed_major = _window_bits(m, songs[aimed[0]])
    all_major = aimed_major + [x for n in other[:-1] for x in _window_bits(m, songs[n])]
    all_minor = _window_bits(m, songs[other[-1]])
    assert len(aimed_major) >= ptr.MIN_AIMED_WINDOWS
    target, _ = meta.surprise["major"]
    assert abs(target - float(np.median(aimed_major))) < 0.05
    assert abs(target - float(np.median(all_major))) > 0.5
    # no aimed minor song is held out: minor falls back to every held-out minor window
    assert abs(meta.surprise["minor"][0] - float(np.median(all_minor))) < 0.05
    assert "minor" in meta.aim and "major" not in meta.aim


def test_shipped_weights_have_no_aim_and_load_with_the_default():
    with np.load(WEIGHTS_PATH, allow_pickle=False) as z:
        assert "aim" not in json.loads(str(z["meta"][0]))
    assert load_phrase_model(WEIGHTS_PATH).meta.aim == "all held-out songs"


def _script(name: str):
    path = Path(__file__).parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", ["train_phrase_model", "build_tune_stats"])
def test_scripts_refuse_an_empty_youtube_folder(name, tmp_path, monkeypatch, capsys):
    empty = tmp_path / "songs"
    empty.mkdir()
    pop = ["--pop909", str(MINI)] if name == "build_tune_stats" else [str(MINI)]
    out = ["--out", str(tmp_path / "out")]
    monkeypatch.setattr("sys.argv", [name, *pop, *out, "--youtube", str(empty)])
    with pytest.raises(SystemExit) as exc:
        _script(name).main()
    assert exc.value.code != 0
    assert f"no song records in {empty}" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_build_tune_stats_counts_the_youtube_songs(tmp_path, monkeypatch):
    songs_dir = tmp_path / "songs"
    songs_dir.mkdir()
    for n in ("yt-aaaaaaaaaaa", "yt-bbbbbbbbbbb"):
        write_record(songs_dir / f"{n}.json", _song(n, minor=False, every=4), {})
    out = tmp_path / "stats.json"
    base = ["build_tune_stats", "--pop909", str(MINI), "--out"]
    monkeypatch.setattr("sys.argv", [*base, str(tmp_path / "base.json")])
    _script("build_tune_stats").main()
    monkeypatch.setattr("sys.argv", [*base, str(out), "--youtube", str(songs_dir)])
    _script("build_tune_stats").main()
    before = json.loads((tmp_path / "base.json").read_text())["meta"]
    after = json.loads(out.read_text())["meta"]
    assert after["songs"] == before["songs"] + 2
    assert after["sources"] == [*before["sources"], ptr.youtube_source(2)]


def test_train_script_refuses_to_write_corpus_weights_into_the_package(
    tmp_path, monkeypatch, capsys
):
    songs_dir = tmp_path / "songs"
    songs_dir.mkdir()
    write_record(
        songs_dir / "yt-aaaaaaaaaaa.json", _song("yt-aaaaaaaaaaa", minor=False, every=4), {}
    )
    script = _script("train_phrase_model")

    def never(*_a, **_k):
        raise AssertionError("trained into the package")

    monkeypatch.setattr(script, "build_songs", never)  # a failing run must not really train
    monkeypatch.setattr("sys.argv", ["train_phrase_model", str(MINI), "--youtube", str(songs_dir)])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code != 0 and "--out" in capsys.readouterr().err


def test_surprise_names_each_fallback_and_every_mode_falling_back():
    few = [("major", True, 1.0)] * 5 + [("major", False, 9.0)] * 40 + [("minor", False, 2.0)] * 3
    surprise, note = ptr._surprise(few, aimed=True)
    assert surprise["major"][0] == 9.0 and surprise["minor"][0] == 2.0
    assert note == "all held-out songs (fewer than 30 aimed windows in every mode)"
    many = [("major", True, 1.0)] * 30 + [("major", False, 9.0)] * 40 + [("minor", False, 2.0)]
    surprise, note = ptr._surprise(many, aimed=True)
    assert surprise["major"][0] == 1.0
    assert note == (
        "aimed held-out songs; all held-out songs for minor (fewer than 30 aimed windows)"
    )
    assert ptr._surprise(few, aimed=False)[1] == "all held-out songs"


def test_the_package_files_are_used_whatever_the_shell_says():
    import os

    from music_decoder.compose.phrase_model import WEIGHTS_ENV
    from music_decoder.compose.tune_stats import STATS_ENV

    assert WEIGHTS_ENV not in os.environ and STATS_ENV not in os.environ


def test_build_tune_stats_refuses_to_write_corpus_stats_into_the_package(tmp_path, monkeypatch):
    songs_dir = tmp_path / "songs"
    songs_dir.mkdir()
    write_record(
        songs_dir / "yt-aaaaaaaaaaa.json", _song("yt-aaaaaaaaaaa", minor=False, every=4), {}
    )
    script = _script("build_tune_stats")

    def never(*_a, **_k):
        raise AssertionError("built stats bound for the package")

    monkeypatch.setattr(script, "build_stats", never)  # a regressed guard must not write
    before = script.SHIPPED.read_bytes()
    argv = ["build_tune_stats", "--pop909", str(MINI), "--out", str(script.SHIPPED)]
    monkeypatch.setattr("sys.argv", [*argv, "--youtube", str(songs_dir)])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code != 0 and script.SHIPPED.read_bytes() == before
