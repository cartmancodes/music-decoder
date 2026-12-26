"""The Lakh corpus command line: catalogue, convert, label, status and listen on a tiny raw/."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import random
from collections.abc import Iterator
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import ModuleType
from typing import Any

import pretty_midi
import pytest

from music_decoder.corpus import labels, midi_song
from music_decoder.corpus.labels import LabelReport, SearchesFailing, VotesDown, utc_today
from music_decoder.corpus.lakh import Entry, layout, read_catalogue, song_id, write_catalogue
from music_decoder.corpus.record import song_from_dict
from music_decoder.ingest.youtube import BotBlocked

ROOT = Path(__file__).resolve().parents[2]

_BPM = 120.0
_EIGHTH = 60.0 / _BPM / 2
_LINE = (60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62)
_TRIADS = ((48, 52, 55), (43, 47, 55), (45, 48, 52), (41, 45, 48))
_SCALE = (60, 62, 64, 65, 67, 69, 71, 72, 74, 76)


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "lakh_corpus", ROOT / "scripts" / "lakh_corpus.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tune(bars: int, tune: int) -> list[tuple[int, int, int]]:
    """(onset, length, pitch) of the melody, onset and length in eighths: tune 0 runs eighth
    notes up and down ``_LINE``; any other is a random walk on ``_SCALE`` in eighths, quarters
    and dotted quarters, seeded by ``tune``, so two tunes share none of their 7-note figures."""
    if tune == 0:
        return [(i, 1, _LINE[i % len(_LINE)]) for i in range(bars * 8)]
    rng = random.Random(tune)
    out, onset, step = [], 0, 4
    while onset < bars * 8:
        length = rng.choice((1, 1, 2, 2, 3))
        step = min(max(step + rng.choice((-2, -1, 1, 2)), 0), len(_SCALE) - 1)
        out.append((onset, min(length, bars * 8 - onset), _SCALE[step]))
        onset += length
    return out


def _write_midi(
    path: Path,
    *,
    melody_name: str = "Melody",
    bars: int = 40,
    tune: int = 0,
    transpose: int = 0,
    notes: list[tuple[int, int, int]] | None = None,
    line_below: bool = False,
    late_s: float = 0.0,
) -> None:
    """A 4/4 file at 120 bpm: melody ``notes`` (as ``_tune`` gives them), by default tune
    ``tune``, on a track named ``melody_name`` over piano triads, all ``transpose`` semitones up.
    With ``line_below``, an unnamed track of quarter notes alternating 59 and 61 (mean pitch 60,
    a second melody candidate below the first); ``late_s`` delays every melody note."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pm = pretty_midi.PrettyMIDI(initial_tempo=_BPM)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(4, 4, 0.0))
    melody = pretty_midi.Instrument(program=0, name=melody_name)
    for onset, length, pitch in _tune(bars, tune) if notes is None else notes:
        start, end = onset * _EIGHTH + late_s, (onset + length) * _EIGHTH + late_s
        melody.notes.append(pretty_midi.Note(90, pitch + transpose, start, end))
    piano = pretty_midi.Instrument(program=0, name="Piano")
    for h in range(bars * 2):
        for p in _TRIADS[h % len(_TRIADS)]:
            piano.notes.append(pretty_midi.Note(70, p + transpose, h * 1.0, h * 1.0 + 1.0))
    pm.instruments.extend([melody, piano])
    if line_below:
        line = pretty_midi.Instrument(program=0, name="")
        for q in range(bars * 4):
            pitch = (59, 61)[q % 2] + transpose
            line.notes.append(pretty_midi.Note(70, pitch, q * 2 * _EIGHTH, (q + 1) * 2 * _EIGHTH))
        pm.instruments.append(line)
    pm.write(str(path))


def _raw(root: Path) -> Path:
    """Four clean-subset songs: one good, one with no melody track, one unreadable, and one
    whose first version is unreadable and second good (its own tune, not the first's)."""
    clean = root / "raw" / "clean_midi"
    _write_midi(clean / "Alpha" / "One.mid")
    _write_midi(clean / "Alpha" / "Two.mid", melody_name="Strings")
    (clean / "Beta").mkdir(parents=True)
    (clean / "Beta" / "Three.mid").write_bytes(bytes(range(256)) * 4)
    (clean / "Beta" / "Four.mid").write_bytes(b"not a midi file")
    _write_midi(clean / "Beta" / "Four.1.mid", bars=44, tune=1)
    return root


def _outcomes(root: Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in (root / "outcomes.jsonl").read_text().splitlines()]
    return {row["song_id"]: row for row in rows}


def _run(*argv: str) -> int:
    code: int = _script().main(list(argv))
    return code


def test_catalogue_then_convert_keeps_the_good_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _raw(tmp_path / "root")
    assert _run("catalogue", "--root", str(root)) == 0
    assert "lakh-clean: 4" in capsys.readouterr().out
    assert len(read_catalogue(root / "catalogue.jsonl")) == 4

    assert _run("convert", "--root", str(root)) == 0
    out = capsys.readouterr().out
    one, two = song_id("Alpha", "One"), song_id("Alpha", "Two")
    three, four = song_id("Beta", "Three"), song_id("Beta", "Four")
    assert sorted(p.name for p in (root / "songs").glob("*.json")) == sorted(
        [f"{one}.json", f"{four}.json"]
    )
    rows = _outcomes(root)
    assert rows[one] == {"song_id": one, "outcome": "kept", "file": "clean_midi/Alpha/One.mid"}
    assert rows[two]["outcome"] == "no-melody-track"
    assert rows[three] == {
        "song_id": three,
        "outcome": "unreadable",
        "file": "clean_midi/Beta/Three.mid",
    }
    # the first version fails, the second converts
    assert rows[four] == {"song_id": four, "outcome": "kept", "file": "clean_midi/Beta/Four.1.mid"}
    assert "kept 2 of 4" in out and "no-melody-track: 1" in out and "unreadable: 1" in out
    assert "other outcomes:\n" in out and "failures" not in out

    song, extra = song_from_dict(json.loads((root / "songs" / f"{four}.json").read_text()))
    assert song.name == four
    assert extra == {
        "source": "lakh-clean",
        "artist": "Beta",
        "title": "Four",
        "midi": "clean_midi/Beta/Four.1.mid",
        "method": "midi",
        "melody_signal": "name",
        "melody_track": "Melody",
        "identity": "name",
    }


def test_a_second_convert_converts_nothing_and_limit_counts_songs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _raw(tmp_path / "root")
    assert _run("catalogue", "--root", str(root)) == 0
    assert _run("convert", "--root", str(root), "--limit", "1") == 0
    assert len(_outcomes(root)) == 1
    assert _run("convert", "--root", str(root)) == 0
    assert len(_outcomes(root)) == 4
    lines_before = (root / "outcomes.jsonl").read_text()
    capsys.readouterr()
    assert _run("convert", "--root", str(root)) == 0
    assert (root / "outcomes.jsonl").read_text() == lines_before
    assert "kept 0 of 0" in capsys.readouterr().out


def test_missing_files_are_skipped_and_a_song_with_none_is_missing(tmp_path: Path) -> None:
    root = tmp_path / "root"
    lay = layout(root)
    _write_midi(lay.raw / "clean_midi" / "Alpha" / "One.mid")
    one = ("gone/a.mid", "clean_midi/Alpha/One.mid")
    entries = [
        Entry("lmd-aaaaaaaaaaaa", "Alpha", "One", one, 2, "x"),
        Entry("lmd-bbbbbbbbbbbb", "Gamma", "None", ("gone/b.mid", "gone/c.mid"), 2, "x"),
    ]
    write_catalogue(entries, lay.catalogue)
    assert _run("convert", "--root", str(root)) == 0
    rows = _outcomes(root)
    assert rows["lmd-aaaaaaaaaaaa"]["outcome"] == "kept"
    assert rows["lmd-aaaaaaaaaaaa"]["file"] == "clean_midi/Alpha/One.mid"
    assert rows["lmd-bbbbbbbbbbbb"] == {
        "song_id": "lmd-bbbbbbbbbbbb",
        "outcome": "missing",
        "file": "gone/c.mid",
    }


def test_an_unexpected_error_is_recorded_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _raw(tmp_path / "root")
    assert _run("catalogue", "--root", str(root)) == 0
    real = midi_song.midi_to_song

    def flaky(path: Path, sid: str, *args: Any, **kw: Any) -> Any:
        if path.name == "One.mid":
            raise ValueError("no downbeat")
        return real(path, sid, *args, **kw)

    monkeypatch.setattr(midi_song, "midi_to_song", flaky)
    assert _run("convert", "--root", str(root)) == 0
    rows = _outcomes(root)
    assert rows[song_id("Alpha", "One")]["outcome"] == "error:ValueError"
    assert rows[song_id("Beta", "Four")]["outcome"] == "kept"
    assert "error:ValueError: 1" in capsys.readouterr().out


def test_convert_without_a_catalogue_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run("convert", "--root", str(tmp_path / "root")) == 1
    assert "catalogue" in capsys.readouterr().err


def test_convert_exits_1_while_another_process_holds_the_lock(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _raw(tmp_path / "root")
    assert _run("catalogue", "--root", str(root)) == 0
    with (root / ".lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert _run("convert", "--root", str(root)) == 1
        assert _run("label", "--root", str(root)) == 1
    assert "another process" in capsys.readouterr().err
    assert not (root / "outcomes.jsonl").exists()


def _converted(tmp_path: Path) -> Path:
    root = _raw(tmp_path / "root")
    assert _run("catalogue", "--root", str(root)) == 0
    assert _run("convert", "--root", str(root)) == 0
    return root


def _set_identity(root: Path, sid: str, identity: str | None) -> None:
    path = root / "songs" / f"{sid}.json"
    record = json.loads(path.read_text())
    if identity is None:
        del record["extra"]["identity"]
    else:
        record["extra"]["identity"] = identity
    path.write_text(json.dumps(record))


def test_label_passes_only_songs_whose_record_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _raw(tmp_path / "root")
    _write_midi(root / "raw" / "clean_midi" / "Gamma" / "Five.mid", bars=48, tune=2)
    _write_midi(root / "raw" / "clean_midi" / "Gamma" / "Six.mid", bars=52, tune=3)
    _write_midi(root / "raw" / "clean_midi" / "Gamma" / "Seven.mid", tune=4)
    assert _run("catalogue", "--root", str(root)) == 0
    assert _run("convert", "--root", str(root)) == 0
    _set_identity(root, song_id("Gamma", "Five"), "score")
    _set_identity(root, song_id("Gamma", "Six"), None)  # a record from before identity
    _set_identity(root, song_id("Gamma", "Seven"), "none")  # as from a full-set song
    seen: list[tuple[list[str], int | None]] = []

    def fake(entries: list[Entry], lay: Any, *, limit: int | None = None) -> LabelReport:
        seen.append(([e.song_id for e in entries], limit))
        return LabelReport(labelled=2, good=1, skipped=3, stopped_for=None)

    monkeypatch.setattr(labels, "run_labels", fake)
    assert _run("label", "--root", str(root), "--limit", "5") == 0
    ids = sorted([song_id("Alpha", "One"), song_id("Beta", "Four")])
    assert seen == [(ids, 5)]
    out = capsys.readouterr().out
    assert "labelled 2" in out and "skipped 3" in out


@pytest.mark.parametrize(
    ("error", "code", "words"),
    [
        (BotBlocked("Sign in to confirm you're not a bot"), 3, "not a bot"),
        (VotesDown("votes service failed 4 times for abc"), 4, "votes service failed"),
        (SearchesFailing("10 searches in a row failed"), 3, "check the network first"),
    ],
)
def test_label_stops_with_its_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    code: int,
    words: str,
) -> None:
    root = _converted(tmp_path)

    def fake(*args: Any, **kw: Any) -> LabelReport:
        raise error

    monkeypatch.setattr(labels, "run_labels", fake)
    assert _run("label", "--root", str(root)) == code
    assert words in capsys.readouterr().err


def _same_notes_twice(root: Path) -> tuple[Entry, Entry]:
    """Two catalogue songs whose files hold the same notes: the first named by score only,
    the second by name."""
    lay = layout(root)
    for rel in ("lmd_matched/a.mid", "clean_midi/B/Copy.mid"):
        _write_midi(lay.raw / rel)
    by_score = Entry("lmd-000000000001", "A", "Copy", ("lmd_matched/a.mid",), 0, "lakh-matched")
    by_name = Entry("lmd-000000000002", "B", "Copy", ("clean_midi/B/Copy.mid",), 1, "lakh-clean")
    write_catalogue([by_score, by_name], lay.catalogue)
    return by_score, by_name


def test_named_songs_convert_first_and_a_repeated_melody_is_a_duplicate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "root"
    by_score, by_name = _same_notes_twice(root)
    assert _run("convert", "--root", str(root)) == 0
    lines = (root / "outcomes.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [
        {"song_id": by_name.song_id, "outcome": "kept", "file": "clean_midi/B/Copy.mid"},
        {"song_id": by_score.song_id, "outcome": "duplicate", "file": "lmd_matched/a.mid"},
    ]
    assert [p.name for p in (root / "songs").glob("*.json")] == [f"{by_name.song_id}.json"]
    _, extra = song_from_dict(json.loads((root / "songs" / f"{by_name.song_id}.json").read_text()))
    assert extra["identity"] == "name"
    assert "duplicate: 1" in capsys.readouterr().out

    assert _run("convert", "--root", str(root)) == 0  # a duplicate is done
    assert (root / "outcomes.jsonl").read_text().splitlines() == lines


def test_records_written_before_the_run_count_as_duplicates(tmp_path: Path) -> None:
    root = tmp_path / "root"
    by_score, by_name = _same_notes_twice(root)
    assert _run("convert", "--root", str(root), "--limit", "1") == 0
    assert _outcomes(root)[by_name.song_id]["outcome"] == "kept"
    assert _run("convert", "--root", str(root)) == 0
    assert _outcomes(root)[by_score.song_id]["outcome"] == "duplicate"


_TUNE = Entry("lmd-000000000010", "A", "Tune", ("clean_midi/A/Tune.mid",), 1, "lakh-clean")
_UP = Entry("lmd-000000000011", "B", "Up", ("clean_midi/B/Up.mid",), 1, "lakh-clean")
_MATCHED = Entry("lmd-000000000012", "C", "Other", ("lmd_matched/c.mid",), 0, "lakh-matched")
_FULL = Entry("lmf-0000000000000001", "", "Full", ("lmd_full/0/01.mid",), 0, "lakh-full")


def _tunes(root: Path, entries: list[Entry], **kw_by_id: dict[str, int]) -> None:
    """Each entry's file, written with the ``_write_midi`` keywords given under its song id;
    then the catalogue of ``entries``."""
    lay = layout(root)
    for e in entries:
        _write_midi(lay.raw / e.files[0], **kw_by_id.get(e.song_id, {}))
    write_catalogue(entries, lay.catalogue)


def _records(root: Path) -> list[str]:
    return sorted(p.stem for p in (root / "songs").glob("*.json"))


def test_a_transposed_copy_is_the_same_tune(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "root"
    _tunes(root, [_TUNE, _UP], **{_UP.song_id: {"transpose": 3}})
    assert _run("convert", "--root", str(root)) == 0
    assert _records(root) == [_TUNE.song_id]
    assert _outcomes(root)[_UP.song_id] == {
        "song_id": _UP.song_id,
        "outcome": "same-tune",
        "file": "clean_midi/B/Up.mid",
        "same_as": _TUNE.song_id,
    }
    assert "same-tune: 1" in capsys.readouterr().out


def test_same_tune_survives_a_rerun(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _tunes(root, [_TUNE])
    assert _run("convert", "--root", str(root)) == 0
    _tunes(root, [_TUNE, _UP], **{_UP.song_id: {"transpose": 3}})
    assert _run("convert", "--root", str(root)) == 0
    row = _outcomes(root)[_UP.song_id]
    assert (row["outcome"], row["same_as"]) == ("same-tune", _TUNE.song_id)
    assert _records(root) == [_TUNE.song_id]


def test_full_songs_convert_last_with_identity_none(tmp_path: Path) -> None:
    root = tmp_path / "root"
    tunes = {_MATCHED.song_id: {"tune": 1}, _FULL.song_id: {"tune": 2}}
    _tunes(root, [_FULL, _MATCHED, _TUNE], **tunes)
    assert _run("convert", "--root", str(root)) == 0
    rows = [json.loads(line) for line in (root / "outcomes.jsonl").read_text().splitlines()]
    assert [(r["song_id"], r["outcome"]) for r in rows] == [
        (_TUNE.song_id, "kept"),
        (_MATCHED.song_id, "kept"),
        (_FULL.song_id, "kept"),
    ]
    _, extra = song_from_dict(json.loads((root / "songs" / f"{_FULL.song_id}.json").read_text()))
    assert (extra["identity"], extra["source"]) == ("none", "lakh-full")


def test_a_named_song_keeps_the_tune_over_a_full_copy(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _tunes(root, [_FULL, _TUNE], **{_FULL.song_id: {"transpose": -2}})
    assert _run("convert", "--root", str(root)) == 0
    assert _records(root) == [_TUNE.song_id]
    row = _outcomes(root)[_FULL.song_id]
    assert (row["outcome"], row["same_as"]) == ("same-tune", _TUNE.song_id)
    _, extra = song_from_dict(json.loads((root / "songs" / f"{_TUNE.song_id}.json").read_text()))
    assert extra["identity"] == "name"


def test_a_song_kept_from_a_file_past_named_has_identity_score(tmp_path: Path) -> None:
    root = tmp_path / "root"
    lay = layout(root)
    _write_midi(lay.raw / "clean_midi" / "A" / "Song.mid", melody_name="Strings")
    _write_midi(lay.raw / "lmd_matched" / "b.mid")
    files = ("clean_midi/A/Song.mid", "lmd_matched/b.mid")
    write_catalogue([Entry("lmd-000000000003", "A", "Song", files, 1, "lakh-clean")], lay.catalogue)
    assert _run("convert", "--root", str(root)) == 0
    record = json.loads((root / "songs" / "lmd-000000000003.json").read_text())
    assert (record["extra"]["midi"], record["extra"]["identity"]) == ("lmd_matched/b.mid", "score")


def _six_songs(root: Path) -> None:
    """Six songs covering every path of convert: kept from the first file, kept from the second
    after an unreadable first, no file converting, an exact duplicate, a transposed copy (same
    tune) and a full-set song."""
    lay = layout(root)
    raw = lay.raw
    _write_midi(raw / "clean_midi/A/First.mid", tune=1)
    (raw / "clean_midi/B").mkdir(parents=True)
    (raw / "clean_midi/B/Second.mid").write_bytes(b"not a midi file")
    _write_midi(raw / "clean_midi/B/Second.1.mid", tune=2)
    _write_midi(raw / "clean_midi/C/None.mid", melody_name="Strings", tune=3)
    _write_midi(raw / "lmd_matched/d.mid", tune=1)
    _write_midi(raw / "lmd_matched/e.mid", tune=2, transpose=3)
    _write_midi(raw / "lmd_full/f/f.mid", tune=4)
    entries = [
        Entry("lmd-00000000000f", "", "Full", ("lmd_full/f/f.mid",), 0, "lakh-full"),
        Entry("lmd-00000000000d", "D", "Copy", ("lmd_matched/d.mid",), 0, "lakh-matched"),
        Entry("lmd-00000000000a", "A", "First", ("clean_midi/A/First.mid",), 1, "lakh-clean"),
        Entry(
            "lmd-00000000000b",
            "B",
            "Second",
            ("clean_midi/B/Second.mid", "clean_midi/B/Second.1.mid"),
            2,
            "lakh-clean",
        ),
        Entry("lmd-00000000000c", "C", "None", ("clean_midi/C/None.mid",), 1, "lakh-clean"),
        Entry("lmd-00000000000e", "E", "Up", ("lmd_matched/e.mid",), 0, "lakh-matched"),
    ]
    write_catalogue(entries, lay.catalogue)


def test_two_jobs_give_the_same_records_and_outcomes_as_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    _six_songs(one)
    _six_songs(two)
    script = _script()
    monkeypatch.setattr(script, "CHUNK", 1)  # six chunks, so the order spans chunks and workers
    assert script.main(["convert", "--root", str(one), "--jobs", "1"]) == 0
    assert script.main(["convert", "--root", str(two), "--jobs", "2"]) == 0
    rows = (one / "outcomes.jsonl").read_bytes()
    assert (two / "outcomes.jsonl").read_bytes() == rows
    outcomes = {r["song_id"]: r["outcome"] for r in map(json.loads, rows.splitlines())}
    assert outcomes == {
        "lmd-00000000000a": "kept",
        "lmd-00000000000b": "kept",
        "lmd-00000000000c": "no-melody-track",
        "lmd-00000000000d": "duplicate",
        "lmd-00000000000e": "same-tune",
        "lmd-00000000000f": "kept",
    }
    names = sorted(p.name for p in (one / "songs").glob("*.json"))
    assert names == sorted(p.name for p in (two / "songs").glob("*.json"))
    assert len(names) == 3
    for name in names:
        assert (two / "songs" / name).read_bytes() == (one / "songs" / name).read_bytes()


@pytest.mark.parametrize("jobs", ["0", "x", "1.5"])
def test_jobs_below_one_or_not_a_whole_number_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], jobs: str
) -> None:
    with pytest.raises(SystemExit) as info:
        _run("convert", "--root", str(tmp_path / "root"), "--jobs", jobs)
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert "--jobs: must be a whole number of at least 1" in err
    assert "_at_least_one" not in err


def test_a_dead_worker_process_stops_convert_with_the_song_to_look_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _raw(tmp_path / "root")
    assert _run("catalogue", "--root", str(root)) == 0
    script = _script()
    real = script._first_songs

    def dies_after_two(*args: Any) -> Iterator[midi_song.FirstSong]:
        found = real(*args)
        yield next(found)
        yield next(found)
        raise BrokenProcessPool("A process in the process pool was terminated abruptly")

    monkeypatch.setattr(script, "_first_songs", dies_after_two)
    capsys.readouterr()
    assert script.main(["convert", "--root", str(root), "--jobs", "2"]) == 1
    rows = (root / "outcomes.jsonl").read_text().splitlines()
    assert len(rows) == 2  # the rows written so far stay
    done = {json.loads(row)["song_id"] for row in rows}
    order = [e.song_id for e in read_catalogue(root / "catalogue.jsonl")]
    next_song = next(sid for sid in order if sid not in done)
    err = capsys.readouterr().err
    assert "a worker process died" in err
    assert next_song in err
    assert "--jobs 1 --limit 1" in err and "Traceback" not in err
    assert _run("convert", "--root", str(root)) == 0  # a rerun goes on from there
    assert len(_outcomes(root)) == 4


def test_convert_starts_a_new_line_after_a_row_cut_short(tmp_path: Path) -> None:
    root = _raw(tmp_path / "root")
    assert _run("catalogue", "--root", str(root)) == 0
    (root / "outcomes.jsonl").write_text('{"song_id": "lmd-cut", "outc')
    assert _run("convert", "--root", str(root), "--limit", "1") == 0
    lines = (root / "outcomes.jsonl").read_text().splitlines()
    assert lines[0] == '{"song_id": "lmd-cut", "outc'
    assert len(lines) == 2 and json.loads(lines[1])["outcome"]


@pytest.mark.parametrize("command", ["convert", "status"])
def test_a_catalogue_from_before_named_asks_for_a_rebuild(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    lay = layout(tmp_path / "root")
    row = {"song_id": "lmd-x", "artist": "A", "title": "S", "files": ["a.mid"], "source": "x"}
    lay.catalogue.write_text(json.dumps(row) + "\n")
    assert _run(command, "--root", str(lay.root)) == 1
    assert "rebuild the catalogue" in capsys.readouterr().err


def test_catalogue_without_md5_to_paths_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lay = layout(tmp_path / "root")
    (lay.raw / "lmd_matched").mkdir()
    assert _run("catalogue", "--root", str(lay.root)) == 1
    assert "md5_to_paths.json" in capsys.readouterr().err
    assert not lay.catalogue.exists()


def test_status_prints_the_counts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _converted(tmp_path)
    one = song_id("Alpha", "One")
    (root / "labels.jsonl").write_text(
        json.dumps({"song_id": one, "label": "good", "videos": [], "date": "x"}) + "\n"
    )
    (root / "lookups.json").write_text(json.dumps({utc_today(): 7, "2000-01-01": 99}))
    capsys.readouterr()
    assert _run("status", "--root", str(root)) == 0
    out = capsys.readouterr().out
    assert "catalogue songs: 4" in out
    assert "records: 2" in out
    assert "kept: 2" in out and "no-melody-track: 1" in out and "unreadable: 1" in out
    assert "good: 1" in out
    assert "lookups used today: 7" in out
    assert "records by identity:\n  name: 2\n" in out


def test_status_counts_duplicates_and_records_by_identity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "root"
    _same_notes_twice(root)
    assert _run("convert", "--root", str(root)) == 0
    capsys.readouterr()
    assert _run("status", "--root", str(root)) == 0
    out = capsys.readouterr().out
    assert "kept: 1" in out and "duplicate: 1" in out
    assert "records by identity:\n  name: 1\n" in out


def test_status_counts_same_tune_and_identity_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "root"
    _tunes(root, [_TUNE, _UP, _FULL], **{_UP.song_id: {"transpose": 3}, _FULL.song_id: {"tune": 1}})
    assert _run("convert", "--root", str(root)) == 0
    capsys.readouterr()
    assert _run("status", "--root", str(root)) == 0
    out = capsys.readouterr().out
    assert "kept: 2" in out and "same-tune: 1" in out
    assert "records by identity:\n  name: 1\n  none: 1\n" in out


def test_status_counts_a_record_without_identity_as_unset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _converted(tmp_path)
    _set_identity(root, song_id("Alpha", "One"), None)  # a record from before identity
    capsys.readouterr()
    assert _run("status", "--root", str(root)) == 0
    assert "records by identity:\n  name: 1\n  unset: 1\n" in capsys.readouterr().out


def test_status_on_an_empty_root(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run("status", "--root", str(tmp_path / "root")) == 0
    out = capsys.readouterr().out
    assert "catalogue songs: 0" in out and "records: 0" in out


def test_listen_renders_one_record_with_its_artist_and_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _converted(tmp_path)
    rendered: list[Path] = []

    def fake_render(midi: Path, out: Path, **kw: object) -> Path:
        notes = pretty_midi.PrettyMIDI(str(midi)).instruments[0].notes
        assert notes and max(n.end for n in notes) <= 16 * 2.0 + 1e-6  # 16 bars at 120 bpm
        out.write_bytes(b"wav")
        rendered.append(out)
        return out

    import music_decoder.synth

    monkeypatch.setattr(music_decoder.synth, "render_wav", fake_render)
    out = tmp_path / "listen"
    assert _run("listen", "--root", str(root), "--n", "1", "--out", str(out)) == 0
    wavs = [p.name for p in out.glob("*.wav")]
    assert len(wavs) == 1 and rendered == [out / wavs[0]]
    index = (out / "index.md").read_text(encoding="utf-8")
    assert wavs[0] in index
    assert ("Alpha" in index and "One" in index) or ("Beta" in index and "Four" in index)


def _fake_render(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_render(midi: Path, out: Path, **kw: object) -> Path:
        out.write_bytes(b"wav")
        return out

    import music_decoder.synth

    monkeypatch.setattr(music_decoder.synth, "render_wav", fake_render)


def test_listen_source_samples_only_that_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    _tunes(root, [_TUNE, _FULL], **{_FULL.song_id: {"tune": 1}})
    assert _run("convert", "--root", str(root)) == 0
    assert _records(root) == sorted([_TUNE.song_id, _FULL.song_id])
    _fake_render(monkeypatch)
    out = tmp_path / "listen"
    argv = ["listen", "--root", str(root), "--n", "5", "--out", str(out)]
    assert _run(*argv, "--source", "lakh-full") == 0
    wavs = [p.name for p in out.glob("*.wav")]
    assert wavs == [f"01-{_FULL.song_id}.wav"]
    index = (out / "index.md").read_text(encoding="utf-8").splitlines()
    assert index[2:] == [f"1. `{wavs[0]}` Full (from bar 1, lmd_full/0/01.mid)"]


def test_listen_without_source_samples_every_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    _tunes(root, [_TUNE, _FULL], **{_FULL.song_id: {"tune": 1}})
    assert _run("convert", "--root", str(root)) == 0
    _fake_render(monkeypatch)
    out = tmp_path / "listen"
    assert _run("listen", "--root", str(root), "--n", "5", "--out", str(out)) == 0
    assert len(list(out.glob("*.wav"))) == 2
    index = (out / "index.md").read_text(encoding="utf-8")
    assert "A - Tune (from bar" in index and "` Full (from bar" in index


def test_listen_refuses_an_unknown_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["listen", "--root", str(tmp_path / "root"), "--n", "1", "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit) as info:
        _run(*argv, "--source", "lakh-other")
    assert info.value.code == 2
    assert "--source: invalid choice" in capsys.readouterr().err


def _beats(seed: int, bars: int) -> list[tuple[int, int]]:
    """(length in eighths, pitch) of a random walk on ``_SCALE``, each beat one quarter or two
    eighths, so no note crosses a beat and the walk's figures hold wherever a bar starts it."""
    rng = random.Random(seed)
    out, step = [], 4
    for _ in range(bars * 4):
        for length in rng.choice(((2,), (1, 1))):
            step = min(max(step + rng.choice((-2, -1, 1, 2)), 0), len(_SCALE) - 1)
            out.append((length, _SCALE[step]))
    return out


def _joined(*parts: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """The parts one after another, as (onset, length, pitch) in eighths."""
    out, onset = [], 0
    for part in parts:
        for length, pitch in part:
            out.append((onset, length, pitch))
            onset += length
    return out


def _owner_order_case(root: Path) -> tuple[Entry, Entry, Entry]:
    """Three named songs, converted in catalogue order ``first``, ``second``, ``third``, where
    ``second`` sorts before ``first`` by name. ``first`` is parts a+s+b and ``second`` c+s: they
    share s, too little to be one tune. ``third`` is s+a+d: with s owned by ``first`` (the write
    order) it is the same tune as ``first``; with s owned by ``second`` (name order) no song
    owns half of its figures and it is kept."""
    s, a, b, c, d = (_beats(100 + i, bars) for i, bars in enumerate((12, 12, 12, 18, 6)))
    first = Entry("lmd-000000000022", "X", "First", ("clean_midi/X/First.mid",), 1, "lakh-clean")
    second = Entry("lmd-000000000021", "Y", "Second", ("clean_midi/Y/Second.mid",), 1, "lakh-clean")
    third = Entry("lmd-000000000023", "Z", "Third", ("clean_midi/Z/Third.mid",), 1, "lakh-clean")
    lay = layout(root)
    for entry, parts in ((first, (a, s, b)), (second, (c, s)), (third, (s, a, d))):
        notes = _joined(*parts)
        bars = (notes[-1][0] + notes[-1][1]) // 8 + 2
        _write_midi(lay.raw / entry.files[0], bars=bars, notes=notes)
    write_catalogue([first, second, third], lay.catalogue)
    return first, second, third


def test_a_resumed_convert_decides_as_an_uninterrupted_one(tmp_path: Path) -> None:
    whole, resumed = tmp_path / "whole", tmp_path / "resumed"
    first, _, third = _owner_order_case(whole)
    _owner_order_case(resumed)
    assert _run("convert", "--root", str(whole)) == 0
    assert _run("convert", "--root", str(resumed), "--limit", "2") == 0
    assert _run("convert", "--root", str(resumed)) == 0
    row = _outcomes(whole)[third.song_id]
    assert (row["outcome"], row["same_as"]) == ("same-tune", first.song_id)
    assert (resumed / "outcomes.jsonl").read_bytes() == (whole / "outcomes.jsonl").read_bytes()
    assert _records(resumed) == _records(whole)
    for name in _records(whole):
        path = Path("songs") / f"{name}.json"
        assert (resumed / path).read_bytes() == (whole / path).read_bytes()


_STUMP = {"feature": [20, -2, -2], "threshold": [0.5, 0.0, 0.0], "left": [1, -1, -1]}
_STUMP |= {"right": [2, -1, -1], "value": [0.0, -10.0, 10.0]}


def _stump_picker(path: Path) -> Path:
    """A picker model of one stump on the rank of a track's mean pitch: the highest of two or
    more candidates is picked, a lone candidate (rank 0) is declined."""
    model = {"features_version": 1, "init": 0.0, "rate": 1.0, "trees": [_STUMP], "card": {}}
    path.write_text(json.dumps(model))
    return path


_ANON = Entry("lmd-000000000030", "P", "Anon", ("clean_midi/P/Anon.mid",), 1, "lakh-clean")
_ANON_UP = Entry("lmd-000000000031", "Q", "Up", ("lmd_matched/q.mid",), 0, "lakh-matched")
_NAMED: dict[str, Any] = {"melody_name": "Melody", "line_below": False}  # a certain record


def _anon_tunes(root: Path, entries: list[Entry], **kw_by_id: dict[str, Any]) -> None:
    """Each entry's file with an unnamed melody over a lower unnamed line (a melody the stump
    picks), changed by the ``_write_midi`` keywords given under its song id; then the
    catalogue of ``entries``."""
    lay = layout(root)
    for e in entries:
        kw = {"melody_name": "", "line_below": True} | kw_by_id.get(e.song_id, {})
        _write_midi(lay.raw / e.files[0], **kw)
    write_catalogue(entries, lay.catalogue)


def _picked_rows(root: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (root / "outcomes-picked.jsonl").read_text().splitlines()]


def _picked_records(root: Path) -> list[str]:
    return sorted(p.stem for p in (root / "songs-picked").glob("*.json"))


def _convert_picked(root: Path, picker: Path, *argv: str) -> int:
    return _run("convert-picked", "--root", str(root), "--picker", str(picker), *argv)


def test_convert_picked_keeps_a_no_melody_song_apart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "root"
    _anon_tunes(root, [_ANON])
    assert _run("convert", "--root", str(root)) == 0
    assert _outcomes(root)[_ANON.song_id]["outcome"] == "no-melody-track"
    before = (root / "outcomes.jsonl").read_bytes()
    picker = _stump_picker(tmp_path / "picker.json")
    capsys.readouterr()
    assert _convert_picked(root, picker) == 0
    out = capsys.readouterr().out
    assert "kept 1 of 1 songs" in out and "other outcomes: none" in out
    song, extra = song_from_dict(
        json.loads((root / "songs-picked" / f"{_ANON.song_id}.json").read_text())
    )
    assert song.name == _ANON.song_id
    assert extra == {
        "source": "lakh-clean",
        "artist": "P",
        "title": "Anon",
        "midi": "clean_midi/P/Anon.mid",
        "method": "midi",
        "melody_signal": "picked",
        "melody_track": "",
        "identity": "name",
    }
    assert _records(root) == []
    assert (root / "outcomes.jsonl").read_bytes() == before
    assert _picked_rows(root) == [
        {"song_id": _ANON.song_id, "outcome": "kept", "file": "clean_midi/P/Anon.mid"}
    ]


def test_convert_picked_leaves_other_outcomes_alone(tmp_path: Path) -> None:
    ids = [f"lmd-00000000004{i}" for i in range(6)]
    entries = [Entry(sid, "X", sid, (f"clean_midi/X/{sid}.mid",), 1, "lakh-clean") for sid in ids]
    root = tmp_path / "root"
    _anon_tunes(root, entries, **{sid: {"tune": i + 1} for i, sid in enumerate(ids)})
    latest = ["kept", "short", "meter", "no-melody-track", "short", "no-melody-track"]
    rows = [
        {"song_id": sid, "outcome": o, "file": None} for sid, o in zip(ids, latest, strict=True)
    ]
    rows[4:4] = [{"song_id": ids[4], "outcome": "no-melody-track", "file": None}]  # then short
    rows[:0] = [{"song_id": ids[5], "outcome": "short", "file": None}]  # then no-melody-track
    (root / "outcomes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert _convert_picked(root, _stump_picker(tmp_path / "picker.json")) == 0
    assert [r["song_id"] for r in _picked_rows(root)] == [ids[3], ids[5]]
    assert _picked_records(root) == [ids[3], ids[5]]


def test_a_declined_song_is_no_melody_track_again_and_not_retried(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "root"
    _anon_tunes(root, [_ANON], **{_ANON.song_id: {"line_below": False}})
    assert _run("convert", "--root", str(root)) == 0
    picker = _stump_picker(tmp_path / "picker.json")
    assert _convert_picked(root, picker) == 0
    assert _picked_rows(root) == [
        {"song_id": _ANON.song_id, "outcome": "no-melody-track", "file": "clean_midi/P/Anon.mid"}
    ]
    assert _picked_records(root) == []
    capsys.readouterr()
    assert _convert_picked(root, picker) == 0
    assert "kept 0 of 0 songs" in capsys.readouterr().out
    assert len(_picked_rows(root)) == 1


def test_a_picked_copy_of_a_certain_record_is_the_same_tune(tmp_path: Path) -> None:
    root = tmp_path / "root"
    by_id = {_TUNE.song_id: _NAMED, _ANON_UP.song_id: {"transpose": 3}}
    _anon_tunes(root, [_TUNE, _ANON_UP], **by_id)
    assert _run("convert", "--root", str(root)) == 0
    assert _records(root) == [_TUNE.song_id]
    assert _outcomes(root)[_ANON_UP.song_id]["outcome"] == "no-melody-track"
    certain = (root / "songs" / f"{_TUNE.song_id}.json").read_bytes()
    assert _convert_picked(root, _stump_picker(tmp_path / "picker.json")) == 0
    assert _picked_rows(root) == [
        {
            "song_id": _ANON_UP.song_id,
            "outcome": "same-tune",
            "file": "lmd_matched/q.mid",
            "same_as": _TUNE.song_id,
        }
    ]
    assert _picked_records(root) == []
    assert (root / "songs" / f"{_TUNE.song_id}.json").read_bytes() == certain


def test_two_picked_songs_of_one_tune_keep_the_first_also_after_a_rerun(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _anon_tunes(root, [_ANON, _ANON_UP], **{_ANON_UP.song_id: {"transpose": 3}})
    assert _run("convert", "--root", str(root)) == 0
    picker = _stump_picker(tmp_path / "picker.json")
    assert _convert_picked(root, picker, "--limit", "1") == 0
    assert [(r["song_id"], r["outcome"]) for r in _picked_rows(root)] == [(_ANON.song_id, "kept")]
    assert _convert_picked(root, picker) == 0
    row = _picked_rows(root)[-1]
    assert (row["song_id"], row["outcome"], row["same_as"]) == (
        _ANON_UP.song_id,
        "same-tune",
        _ANON.song_id,
    )
    assert _picked_records(root) == [_ANON.song_id]


def _six_unnamed_songs(root: Path) -> None:
    """Six songs with no melody track by name: kept, kept from a second file after an
    unreadable first, a transposed copy of the first (same tune), a lone candidate the picker
    declines, an unquantised melody, and a full-set song."""
    raw = layout(root).raw
    (raw / "clean_midi/B").mkdir(parents=True)
    (raw / "clean_midi/B/Second.mid").write_bytes(b"not a midi file")
    _write_midi(raw / "clean_midi/B/Second.1.mid", melody_name="", line_below=True, tune=2)
    entries = [
        Entry("lmd-00000000005a", "A", "First", ("clean_midi/A/First.mid",), 1, "lakh-clean"),
        Entry(
            "lmd-00000000005b",
            "B",
            "Second",
            ("clean_midi/B/Second.mid", "clean_midi/B/Second.1.mid"),
            2,
            "lakh-clean",
        ),
        Entry("lmd-00000000005c", "C", "Copy", ("lmd_matched/c.mid",), 0, "lakh-matched"),
        Entry("lmd-00000000005d", "D", "Lone", ("lmd_matched/d.mid",), 0, "lakh-matched"),
        Entry("lmd-00000000005e", "E", "Late", ("lmd_matched/e.mid",), 0, "lakh-matched"),
        Entry("lmf-00000000000f", "", "Full", ("lmd_full/f/f.mid",), 0, "lakh-full"),
    ]
    by_id: dict[str, dict[str, Any]] = {
        "lmd-00000000005a": {"tune": 1},
        "lmd-00000000005c": {"tune": 1, "transpose": 3},
        "lmd-00000000005d": {"tune": 3, "line_below": False},
        "lmd-00000000005e": {"tune": 4, "late_s": 0.05},
        "lmf-00000000000f": {"tune": 5},
    }
    _anon_tunes(root, [e for e in entries if e.song_id in by_id], **by_id)
    write_catalogue(entries, layout(root).catalogue)


def test_convert_picked_two_jobs_equal_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    picker = _stump_picker(tmp_path / "picker.json")
    script = _script()
    monkeypatch.setattr(script, "CHUNK", 1)  # six chunks, so the order spans chunks and workers
    for root, jobs in ((one, "1"), (two, "2")):
        _six_unnamed_songs(root)
        assert script.main(["convert", "--root", str(root)]) == 0
        argv = ["convert-picked", "--root", str(root), "--picker", str(picker), "--jobs", jobs]
        assert script.main(argv) == 0
    rows = (one / "outcomes-picked.jsonl").read_bytes()
    assert (two / "outcomes-picked.jsonl").read_bytes() == rows
    outcomes = {r["song_id"]: r["outcome"] for r in map(json.loads, rows.splitlines())}
    assert outcomes == {
        "lmd-00000000005a": "kept",
        "lmd-00000000005b": "kept",
        "lmd-00000000005c": "same-tune",
        "lmd-00000000005d": "no-melody-track",
        "lmd-00000000005e": "unquantised",
        "lmf-00000000000f": "kept",
    }
    names = _picked_records(one)
    assert names == _picked_records(two) and len(names) == 3
    for name in names:
        path = Path("songs-picked") / f"{name}.json"
        assert (two / path).read_bytes() == (one / path).read_bytes()


@pytest.mark.parametrize("content", [None, "not json", '{"features_version": 2}'])
def test_convert_picked_refuses_a_picker_it_cannot_load(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str | None
) -> None:
    root = tmp_path / "root"
    _anon_tunes(root, [_ANON])
    assert _run("convert", "--root", str(root)) == 0
    picker = tmp_path / "picker.json"
    if content is not None:
        picker.write_text(content)
    capsys.readouterr()
    assert _convert_picked(root, picker) == 1
    assert str(picker) in capsys.readouterr().err
    assert not (root / "outcomes-picked.jsonl").exists()


def test_convert_picked_holds_the_lock(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "root"
    _anon_tunes(root, [_ANON])
    assert _run("convert", "--root", str(root)) == 0
    with (root / ".lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert _convert_picked(root, _stump_picker(tmp_path / "picker.json")) == 1
    assert "another process" in capsys.readouterr().err
    assert not (root / "outcomes-picked.jsonl").exists()


def test_status_counts_picked_records(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "root"
    lone = {"lmd-00000000005d": {"line_below": False, "tune": 3}}
    lone_entry = Entry("lmd-00000000005d", "D", "Lone", ("lmd_matched/d.mid",), 0, "lakh-matched")
    _anon_tunes(root, [_ANON, lone_entry], **lone)
    assert _run("convert", "--root", str(root)) == 0
    assert _convert_picked(root, _stump_picker(tmp_path / "picker.json")) == 0
    capsys.readouterr()
    assert _run("status", "--root", str(root)) == 0
    out = capsys.readouterr().out
    assert "records: 0\n" in out and "picked records: 1\n" in out
    assert "picked outcomes:\n  kept: 1\n  no-melody-track: 1\n" in out


def test_listen_picked_samples_songs_picked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    _anon_tunes(root, [_TUNE, _ANON], **{_TUNE.song_id: _NAMED, _ANON.song_id: {"tune": 1}})
    assert _run("convert", "--root", str(root)) == 0
    assert _convert_picked(root, _stump_picker(tmp_path / "picker.json")) == 0
    assert _records(root) == [_TUNE.song_id] and _picked_records(root) == [_ANON.song_id]
    _fake_render(monkeypatch)
    out = tmp_path / "listen"
    assert _run("listen", "--root", str(root), "--n", "5", "--out", str(out), "--picked") == 0
    assert [p.name for p in out.glob("*.wav")] == [f"01-{_ANON.song_id}.wav"]
    assert "P - Anon (from bar" in (out / "index.md").read_text(encoding="utf-8")
