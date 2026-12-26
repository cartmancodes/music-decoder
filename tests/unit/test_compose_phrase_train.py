"""Phrase model training on the mini corpus."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from music_decoder.compose import phrase_train as ptr
from music_decoder.compose.phrase_model import (
    WEIGHTS_PATH,
    PhraseMeta,
    PhraseModelError,
    load_phrase_model,
)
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


def _song(name: str, *, minor: bool, every: int, bars: int = BARS) -> Song:
    """A song of ``bars`` bars with a capital phrase on every bar and a note every ``every``
    sixteenths."""
    key = (9, "minor") if minor else (0, "major")
    line = MINOR_LINE if minor else MAJOR_LINE
    onsets = range(0, bars * SLOTS_PER_BAR, every)
    return Song(
        name=name,
        keys=(key,),
        tempo=100,
        phrases=tuple(("A", b, 1) for b in range(bars)),
        notes=tuple(SongNote(t, every, line[i % len(line)]) for i, t in enumerate(onsets)),
        chords=(),
        bar_keys=(key,) * bars,
    )


def _window_bits(model, song: Song) -> list[float]:
    """Bits per bar of each 8-bar window of ``song``, read by the saved model."""
    enc = encode_song(song, model.meta.pitch_lo, model.meta.pitch_hi)
    wins = []
    for b in range(BARS - ptr.WINDOW_BARS + 1):
        sl = slice(b * SLOTS_PER_BAR, (b + ptr.WINDOW_BARS) * SLOTS_PER_BAR)
        wins.append(Encoded(enc.tokens[sl], {k: v[sl] for k, v in enc.cond.items()}, frozenset()))
    return [float(x.sum()) / ptr.WINDOW_BARS for x in model.slot_bits_many(wins)]


def _is_yt(name: str) -> bool:
    return name.startswith("yt-")


def test_split_aimed_halves_the_aimed_names_and_splits_the_others_as_today():
    names = [f"{i:03d}" for i in range(90)] + [f"yt-{i:02d}" for i in range(10)]
    a = ptr.split_aimed(names, _is_yt, 909)
    assert a == ptr.split_aimed(names, _is_yt, 909)
    aimed = {k: [n for n in v if _is_yt(n)] for k, v in a.items()}
    others = {k: [n for n in v if not _is_yt(n)] for k, v in a.items()}
    assert [len(aimed[k]) for k in ("train", "valid", "heldout")] == [5, 0, 5]
    assert [len(others[k]) for k in ("train", "valid", "heldout")] == [72, 9, 9]
    assert others == ptr.split(names[:90], 909)
    assert sorted(a["train"] + a["valid"] + a["heldout"]) == names  # no name in two parts
    assert ptr.split_aimed(names, _is_yt, 1) != a


def test_split_aimed_rounds_the_aimed_train_half_down():
    names = [f"{i:03d}" for i in range(20)] + [f"yt-{i:02d}" for i in range(5)]
    a = ptr.split_aimed(names, _is_yt, 909)
    assert [sum(_is_yt(n) for n in a[k]) for k in ("train", "valid", "heldout")] == [2, 0, 3]


def test_split_aimed_with_no_aimed_name_is_todays_split():
    names = [f"{i:03d}" for i in range(37)]
    assert ptr.split_aimed(names, _is_yt, 909) == ptr.split(names, 909)


def test_build_songs_aims_the_surprise_target_at_the_aimed_songs(tmp_path):
    names = [f"{i:03d}" for i in range(23)] + [f"yt-{i:02d}" for i in range(2)]
    held = ptr.split_aimed(sorted(names), _is_yt, ptr.SPLIT_SEED)["heldout"]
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
        aim=_is_yt,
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


TINY = {
    "sources": ["test songs"],
    "licence": "test",
    "arch": {"d": 16, "layers": 1, "heads": 2},
    "steps": 24,
    "seed": 0,
    "temperature": 1.0,
    "nucleus": 1.0,
    "figure_length": 4,
    "device": "cpu",
}


class _Reached(Exception):
    """The run got as far as the call it was stopped at."""


def _stop(*_a, **_k):
    raise _Reached


def _aim_songs(*, aimed_bars: int, minor_held: bool) -> dict[str, Song]:
    """23 plain songs and 2 aimed ``yt-`` ones; with ``minor_held`` the last held-out plain
    song is minor, every other song major."""
    names = [f"{i:03d}" for i in range(23)] + [f"yt-{i:02d}" for i in range(2)]
    held = ptr.split_aimed(sorted(names), _is_yt, ptr.SPLIT_SEED)["heldout"]
    other = sorted(n for n in held if not _is_yt(n))
    assert sum(_is_yt(n) for n in held) == 1 and len(other) == 3
    return {
        n: _song(n, minor=minor_held and n == other[-1], every=2, bars=aimed_bars)
        if _is_yt(n)
        else _song(n, minor=minor_held and n == other[-1], every=8)
        for n in names
    }


@pytest.mark.parametrize(
    ("aimed_bars", "minor_held", "named", "unnamed"),
    [
        (20, False, "major 13", "minor"),  # a 20-bar song holds 13 eight-bar windows
        (BARS, True, "minor 0", "major"),
    ],
)
def test_require_aim_refuses_before_training_naming_each_mode_short_of_aimed_windows(
    aimed_bars, minor_held, named, unnamed, tmp_path, monkeypatch
):
    monkeypatch.setattr(ptr, "_train", _stop)  # the check must come before any training
    out = tmp_path / "m.npz"
    songs = _aim_songs(aimed_bars=aimed_bars, minor_held=minor_held)
    with pytest.raises(PhraseModelError) as exc:
        ptr.build_songs(songs, out, aim=_is_yt, require_aim=True, **TINY)
    assert named in str(exc.value) and unnamed not in str(exc.value)
    assert list(tmp_path.iterdir()) == []


def test_require_aim_trains_when_every_held_out_mode_has_enough_aimed_windows(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ptr, "_train", _stop)
    songs = _aim_songs(aimed_bars=BARS, minor_held=False)  # no minor window is held out at all
    with pytest.raises(_Reached):
        ptr.build_songs(songs, tmp_path / "m.npz", aim=_is_yt, require_aim=True, **TINY)


def test_require_aim_needs_an_aim(tmp_path, monkeypatch):
    monkeypatch.setattr(ptr, "_train", _stop)
    songs = _aim_songs(aimed_bars=BARS, minor_held=False)
    with pytest.raises(ValueError, match="aim"):
        ptr.build_songs(songs, tmp_path / "m.npz", aim=None, require_aim=True, **TINY)


def _records(folder: Path, names: list[str]) -> Path:
    folder.mkdir()
    for n in names:
        write_record(folder / f"{n}.json", _song(n, minor=False, every=4), {})
    return folder


def _labels(path: Path, labels: dict[str, str]) -> Path:
    path.write_text(
        "".join(json.dumps({"song_id": n, "label": v}) + "\n" for n, v in labels.items())
    )
    return path


def _run_trainer(monkeypatch, *args: str) -> dict:
    """Run the trainer script with ``args``; returns what reached ``build_songs``, which is
    stopped there so nothing trains."""
    script = _script("train_phrase_model")
    seen: dict = {}

    def build_songs(songs, out, **kw):
        seen.update(kw, songs=songs, out=out)
        raise _Reached

    monkeypatch.setattr(script, "build_songs", build_songs)
    monkeypatch.setattr("sys.argv", ["train_phrase_model", str(MINI), *args])
    with pytest.raises(_Reached):
        script.main()
    return seen


_LAKH_META = ("--source-line", "Lakh, 3 songs", "--licence", "POP909: MIT; Lakh: CC BY 4.0")


def test_train_script_with_good_aims_at_exactly_the_good_songs(tmp_path, monkeypatch):
    songs = _records(tmp_path / "songs", ["lmd-a", "lmd-b", "lmd-c", "lmd-d"])
    good = _labels(  # lmd-d has no label row
        tmp_path / "labels.jsonl",
        {"lmd-a": "good", "lmd-b": "not-good", "lmd-c": "unknown", "lmd-z": "good"},
    )
    out = tmp_path / "m.npz"
    seen = _run_trainer(
        monkeypatch, "--songs", str(songs), "--good", str(good), "--out", str(out), *_LAKH_META
    )
    assert {"lmd-a", "lmd-b", "lmd-c", "lmd-d"} < set(seen["songs"])
    assert {n for n in seen["songs"] if seen["aim"](n)} == {"lmd-a"}
    assert not seen["aim"]("lmd-d")
    assert seen["require_aim"] is True and seen["out"] == out


def test_train_script_without_good_aims_at_youtube_songs_through_the_youtube_alias(
    tmp_path, monkeypatch
):
    songs = _records(tmp_path / "songs", ["lmd-a", "yt-aaaaaaaaaaa"])
    seen = _run_trainer(monkeypatch, "--youtube", str(songs), "--out", str(tmp_path / "m.npz"))
    assert {n for n in seen["songs"] if seen["aim"](n)} == {"yt-aaaaaaaaaaa"}
    assert seen["require_aim"] is False
    assert seen["sources"] == [*ptr.SOURCES, ptr.youtube_source(2)]
    assert seen["licence"] == ptr.YOUTUBE_LICENCE


def test_train_script_source_line_and_licence_reach_build_songs(tmp_path, monkeypatch):
    songs = _records(tmp_path / "songs", ["lmd-a"])
    seen = _run_trainer(
        monkeypatch,
        *("--songs", str(songs), "--out", str(tmp_path / "m.npz")),
        *("--source-line", "Lakh, 1 songs", "--licence", "POP909: MIT; Lakh: CC BY 4.0"),
    )
    assert seen["sources"] == [*ptr.SOURCES, "Lakh, 1 songs"]
    assert seen["licence"] == "POP909: MIT; Lakh: CC BY 4.0"
    assert seen["aim"] is None  # no yt- song and no --good: nothing to aim at


@pytest.mark.parametrize(
    "given",
    [(), ("--source-line", "Lakh, 1 songs"), ("--licence", "CC BY 4.0")],
)
def test_train_script_needs_source_line_and_licence_without_youtube_songs(
    given, tmp_path, monkeypatch, capsys
):
    songs = _records(tmp_path / "songs", ["lmd-a"])
    script = _script("train_phrase_model")
    monkeypatch.setattr(script, "build_songs", _stop)
    argv = ["train_phrase_model", str(MINI), "--songs", str(songs)]
    monkeypatch.setattr("sys.argv", [*argv, "--out", str(tmp_path / "m.npz"), *given])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 2
    assert "YouTube defaults would be wrong" in capsys.readouterr().err


def test_build_tune_stats_needs_source_line_without_youtube_songs(tmp_path, monkeypatch, capsys):
    songs = _records(tmp_path / "songs", ["lmd-a"])
    script = _script("build_tune_stats")
    monkeypatch.setattr(script, "build_stats", _stop)
    out = tmp_path / "stats.json"
    argv = ["build_tune_stats", "--pop909", str(MINI), "--out", str(out), "--songs", str(songs)]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 2
    assert "YouTube defaults would be wrong" in capsys.readouterr().err
    assert not out.exists()


def test_train_script_reports_a_refused_aim_in_one_line(tmp_path, monkeypatch, capsys):
    songs = _records(tmp_path / "songs", ["yt-aaaaaaaaaaa"])
    script = _script("train_phrase_model")

    def refuse(*_a, **_k):
        raise PhraseModelError("aimed held-out windows: major 3, short of 30")

    monkeypatch.setattr(script, "build_songs", refuse)
    argv = ["train_phrase_model", str(MINI), "--songs", str(songs)]
    monkeypatch.setattr("sys.argv", [*argv, "--out", str(tmp_path / "m.npz")])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "aimed held-out windows: major 3, short of 30" in err and "Traceback" not in err


def test_train_script_refuses_labels_naming_no_song_as_good(tmp_path, monkeypatch, capsys):
    songs = _records(tmp_path / "songs", ["lmd-a", "lmd-b"])
    good = _labels(tmp_path / "labels.jsonl", {"lmd-a": "not-good", "lmd-z": "good"})
    script = _script("train_phrase_model")

    def never(*_a, **_k):
        raise AssertionError("trained with no good song")

    monkeypatch.setattr(script, "build_songs", never)
    argv = ["train_phrase_model", str(MINI), "--songs", str(songs), "--good", str(good)]
    monkeypatch.setattr("sys.argv", [*argv, "--out", str(tmp_path / "m.npz"), *_LAKH_META])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code != 0
    assert f"no song of {songs} is labelled good in {good}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "option"),
    [
        ("train_phrase_model", "--good"),
        ("train_phrase_model", "--source-line"),
        ("train_phrase_model", "--licence"),
        ("build_tune_stats", "--source-line"),
    ],
)
def test_scripts_refuse_corpus_options_without_songs(name, option, tmp_path, monkeypatch, capsys):
    script = _script(name)
    monkeypatch.setattr(
        script, "build_songs" if name == "train_phrase_model" else "build_stats", _stop
    )
    pop = ["--pop909", str(MINI)] if name == "build_tune_stats" else [str(MINI)]
    argv = [name, *pop, "--out", str(tmp_path / "out"), option, str(tmp_path / "x")]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code != 0 and f"{option} needs --songs" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_build_tune_stats_source_line_reaches_the_sources(tmp_path, monkeypatch):
    songs = _records(tmp_path / "songs", ["lmd-a", "lmd-b"])
    out = tmp_path / "stats.json"
    argv = ["build_tune_stats", "--pop909", str(MINI), "--out", str(out), "--songs", str(songs)]
    monkeypatch.setattr("sys.argv", [*argv, "--source-line", "Lakh, CC BY 4.0, 2 songs"])
    _script("build_tune_stats").main()
    sources = json.loads(out.read_text())["meta"]["sources"]
    assert sources[-1] == "Lakh, CC BY 4.0, 2 songs"
    assert ptr.youtube_source(2) not in sources


_REAL_BITS, _REAL_SPANS, _REAL_WINDOWS = ptr._bits, ptr._spans, ptr._windows


def _untrained(arch, vocab: int, seed: int):
    """The net :func:`ptr._train` starts from, untrained."""
    import torch

    from music_decoder.compose.phrase_model import init_arrays, make_net

    net = make_net(arch, vocab, ptr.DROPOUT)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in init_arrays(arch, vocab, seed).items()})
    return net


def _watched_run(monkeypatch, songs, out: Path, *, aim=None, train_only=None) -> tuple:
    """build_songs with an untrained net; returns (meta, what it handed on): the train and valid
    spans given to _train, the held-out spans first given to _bits, the held-out song names
    (those whose windows are cut) and the names whose spans were cut with overlap (training)."""
    seen: dict = {"bits": [], "windows": [], "overlap": []}

    def train(arch, train, valid, vocab, steps, seed, device):
        seen.update(train=train, valid=valid)
        return _untrained(arch, vocab, seed)

    def bits(net, items, vocab, device):
        seen["bits"].append(items)
        return _REAL_BITS(net, items, vocab, device)

    def spans(piece, overlap):
        if overlap:
            seen["overlap"].append(piece.song.name)
        return _REAL_SPANS(piece, overlap)

    def windows(piece):
        seen["windows"].append(piece.song.name)
        return _REAL_WINDOWS(piece)

    monkeypatch.setattr(ptr, "_train", train)
    monkeypatch.setattr(ptr, "_bits", bits)
    monkeypatch.setattr(ptr, "_spans", spans)
    monkeypatch.setattr(ptr, "_windows", windows)
    meta = ptr.build_songs(songs, out, aim=aim, train_only=train_only, **TINY)
    seen["held"] = seen["bits"][0]
    return meta, seen


def _same(spans) -> list:
    """Spans in a form == compares."""
    return [(tok.tobytes(), tuple((k, c[k].tobytes()) for k in sorted(c))) for tok, c in spans]


def _corpus(n: int = 20) -> dict[str, Song]:
    return {f"{i:03d}": _song(f"{i:03d}", minor=False, every=8) for i in range(n)}


def _picked(names: list[str], *, every: int = 4, leap: int = 0) -> dict[str, Song]:
    """Train-only songs: a note every ``every`` sixteenths, every other one ``leap`` semitones
    up (pitches count from each song's own median, so only a leap within a song is wider)."""
    out = {}
    for n in names:
        s = _song(n, minor=False, every=every)
        notes = tuple(
            SongNote(x.onset, x.duration, x.pitch + leap * (i % 2)) for i, x in enumerate(s.notes)
        )
        out[n] = Song(s.name, s.keys, s.tempo, s.phrases, notes, s.chords, s.bar_keys)
    return out


def test_train_only_songs_join_the_training_part_only(tmp_path, monkeypatch):
    corpus = _corpus()
    extra = _picked([f"pk-{i}" for i in range(5)])
    silent = _picked(["pk-silent"])["pk-silent"]
    silent = Song(silent.name, silent.keys, 100, silent.phrases, (), (), silent.bar_keys)
    meta, without = _watched_run(monkeypatch, corpus, tmp_path / "a.npz")
    _, with_ = _watched_run(
        monkeypatch, corpus, tmp_path / "b.npz", train_only={**extra, "pk-silent": silent}
    )
    assert _same(with_["valid"]) == _same(without["valid"])
    assert _same(with_["held"]) == _same(without["held"])
    grown = [
        x
        for n in sorted(extra)
        for x in _REAL_SPANS(
            ptr._Piece(
                extra[n],
                encode_song(extra[n], meta.pitch_lo, meta.pitch_hi),
                ptr.phrase_starts(extra[n]),
            ),
            overlap=True,
        )
    ]
    assert grown
    assert _same(with_["train"]) == _same(without["train"]) + _same(grown)
    assert "pk-silent" not in with_["overlap"]  # a song without notes is dropped


def test_train_only_does_not_move_the_surprise_target_songs(tmp_path, monkeypatch):
    songs = _aim_songs(aimed_bars=BARS, minor_held=False)
    extra = _picked(["yt-picked", "pk-0"])  # the aim accepts yt-picked
    a, without = _watched_run(monkeypatch, songs, tmp_path / "a.npz", aim=_is_yt)
    b, with_ = _watched_run(monkeypatch, songs, tmp_path / "b.npz", aim=_is_yt, train_only=extra)
    assert with_["windows"] == without["windows"]
    assert any(_is_yt(n) for n in without["windows"])
    assert {"yt-picked", "pk-0"} <= set(with_["overlap"])
    assert not {"yt-picked", "pk-0"} & set(with_["windows"])
    assert _same(with_["valid"]) == _same(without["valid"])
    assert (b.surprise, b.aim, b.heldout_bits) == (a.surprise, a.aim, a.heldout_bits)


def test_a_name_in_both_sets_stops_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(ptr, "_train", _stop)
    extra = _picked(["011", "003", "pk-0"])
    with pytest.raises(PhraseModelError) as exc:
        ptr.build_songs(_corpus(), tmp_path / "m.npz", aim=None, train_only=extra, **TINY)
    assert str(exc.value) == ("2 songs are in both the corpus and the train-only set (first: 003)")
    assert list(tmp_path.iterdir()) == []


def test_train_only_songs_do_not_move_the_pitch_range(tmp_path, monkeypatch):
    corpus = _corpus()
    high = _picked([f"pk-{i}" for i in range(5)], every=8, leap=24)
    a, without = _watched_run(monkeypatch, corpus, tmp_path / "a.npz")
    b, with_ = _watched_run(monkeypatch, corpus, tmp_path / "b.npz", train_only=high)
    assert (b.pitch_lo, b.pitch_hi) == (a.pitch_lo, a.pitch_hi)
    assert _same(with_["valid"]) == _same(without["valid"])
    assert _same(with_["held"]) == _same(without["held"])
    # every bar of the leaping songs has an out-of-range note, so none of their spans trains
    assert _same(with_["train"]) == _same(without["train"])


def test_train_only_songs_are_in_the_copy_check_figures(tmp_path, monkeypatch):
    corpus = _corpus()
    extra = _picked(["pk-0"], every=4)
    song = extra["pk-0"]
    hashes = ptr.figure_hashes(
        [x.onset for x in song.notes], [x.pitch for x in song.notes], TINY["figure_length"]
    )
    _watched_run(monkeypatch, corpus, tmp_path / "a.npz")
    _watched_run(monkeypatch, corpus, tmp_path / "b.npz", train_only=extra)
    assert not np.isin(hashes, load_phrase_model(tmp_path / "a.npz").figures).all()
    assert np.isin(hashes, load_phrase_model(tmp_path / "b.npz").figures).all()


def test_script_train_only_needs_songs(tmp_path, monkeypatch, capsys):
    picked = _records(tmp_path / "picked", ["lmd-p"])
    script = _script("train_phrase_model")
    monkeypatch.setattr(script, "build_songs", _stop)
    argv = ["train_phrase_model", str(MINI), "--out", str(tmp_path / "m.npz")]
    monkeypatch.setattr("sys.argv", [*argv, "--train-only", str(picked)])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 2 and "--train-only needs --songs" in capsys.readouterr().err
    assert not (tmp_path / "m.npz").exists()


def test_script_train_only_with_no_records_is_refused(tmp_path, monkeypatch, capsys):
    songs = _records(tmp_path / "songs", ["lmd-a"])
    empty = tmp_path / "picked"
    empty.mkdir()
    script = _script("train_phrase_model")
    monkeypatch.setattr(script, "build_songs", _stop)
    argv = ["train_phrase_model", str(MINI), "--songs", str(songs), *_LAKH_META]
    monkeypatch.setattr(
        "sys.argv", [*argv, "--out", str(tmp_path / "m.npz"), "--train-only", str(empty)]
    )
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 2 and f"no song records in {empty}" in capsys.readouterr().err
    assert not (tmp_path / "m.npz").exists()


def test_script_train_only_songs_reach_build_songs_apart_from_the_corpus(tmp_path, monkeypatch):
    songs = _records(tmp_path / "songs", ["lmd-a"])
    picked = _records(tmp_path / "picked", ["lmd-p", "lmd-q"])
    seen = _run_trainer(
        monkeypatch,
        *("--songs", str(songs), "--out", str(tmp_path / "m.npz"), *_LAKH_META),
        *("--train-only", str(picked)),
    )
    assert sorted(seen["train_only"]) == ["lmd-p", "lmd-q"]
    assert "lmd-a" in seen["songs"] and not {"lmd-p", "lmd-q"} & set(seen["songs"])
    assert seen["sources"] == [*ptr.SOURCES, "Lakh, 3 songs"]
