"""Whole-file writes, tolerant JSON-lines reads, cut-short rows, the root lock and the
whole-number argument type that the corpus modules and scripts share."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path

import pytest

from music_decoder.corpus.files import (
    at_least_one,
    ends_mid_line,
    hold_lock,
    read_jsonl,
    whole_file,
    write_whole,
)


@pytest.fixture
def replaced(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """The (source, destination) names of every ``os.replace``, which still runs."""
    calls: list[tuple[str, str]] = []
    real = os.replace

    def spy(src: Path, dst: Path) -> None:
        calls.append((Path(src).name, Path(dst).name))
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    return calls


# --- whole-file write ----------------------------------------------------------------------


def test_write_whole_writes_the_text_as_utf8_through_a_part_file(
    tmp_path: Path, replaced: list[tuple[str, str]]
) -> None:
    path = tmp_path / "lookups.json"
    write_whole(path, '{"तुम": 1}')
    assert path.read_bytes() == '{"तुम": 1}'.encode()  # no newline added
    assert replaced == [("lookups.json.part", "lookups.json")]
    assert list(tmp_path.iterdir()) == [path]


def test_write_whole_takes_the_suffix(tmp_path: Path, replaced: list[tuple[str, str]]) -> None:
    path = tmp_path / "melody_picker.json"
    write_whole(path, "{}\n", suffix=".tmp")
    assert path.read_bytes() == b"{}\n"
    assert replaced == [("melody_picker.json.tmp", "melody_picker.json")]
    assert list(tmp_path.iterdir()) == [path]


def test_write_whole_replaces_an_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "catalogue.jsonl"
    path.write_text("old\nrows\n", encoding="utf-8")
    write_whole(path, "new\n")
    assert path.read_text(encoding="utf-8") == "new\n"


def test_a_failed_text_write_keeps_its_part_file_and_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.json"
    path.write_text("old", encoding="utf-8")

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("rename failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="rename failed"):
        write_whole(path, "new")
    assert path.read_text(encoding="utf-8") == "old"
    assert (tmp_path / "a.json.part").read_text(encoding="utf-8") == "new"


def test_whole_file_moves_what_the_block_wrote_over_the_path(
    tmp_path: Path, replaced: list[tuple[str, str]]
) -> None:
    path = tmp_path / "a.npz"
    with whole_file(path, remove_on_error=True) as part:
        assert part == tmp_path / "a.npz.part"
        part.write_bytes(b"\x00\x01")
    assert path.read_bytes() == b"\x00\x01"
    assert replaced == [("a.npz.part", "a.npz")]


@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()])
def test_whole_file_removes_the_part_file_on_error_when_asked(
    tmp_path: Path, error: BaseException, replaced: list[tuple[str, str]]
) -> None:
    path = tmp_path / "a.npz"
    with pytest.raises(type(error)), whole_file(path, remove_on_error=True) as part:
        part.write_bytes(b"half")
        raise error
    assert list(tmp_path.iterdir()) == []
    assert replaced == []


def test_whole_file_removes_no_part_file_that_was_never_made(tmp_path: Path) -> None:
    path = tmp_path / "a.npz"
    with pytest.raises(OSError, match="disk full"), whole_file(path, remove_on_error=True):
        raise OSError("disk full")
    assert list(tmp_path.iterdir()) == []


def test_whole_file_keeps_the_part_file_on_error_unless_asked(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    with pytest.raises(OSError, match="disk full"), whole_file(path, remove_on_error=False) as part:
        part.write_text("half", encoding="utf-8")
        raise OSError("disk full")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json.part"]


# --- tolerant JSON-lines read --------------------------------------------------------------


def test_read_jsonl_keeps_the_object_rows_in_order(tmp_path: Path) -> None:
    path = tmp_path / "outcomes.jsonl"
    path.write_text(
        '{"song_id": "s1", "outcome": "kept"}\n'
        "\n"  # a blank line
        "[1, 2]\n"  # not an object
        "7\n"
        '{"song_id": "s2", "outcome": "dup'  # cut short by a killed process
        '{"song_id": "s3", "outcome": "kept"}\n'
        '{"song_id": "s2", "outcome": "kept"}\n',
        encoding="utf-8",
    )
    assert read_jsonl(path, missing_ok=True) == [
        {"song_id": "s1", "outcome": "kept"},
        {"song_id": "s2", "outcome": "kept"},
    ]
    assert read_jsonl(path, missing_ok=False) == read_jsonl(path, missing_ok=True)


def test_read_jsonl_reads_utf8(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_bytes('{"title": "तुम ही हो"}\n'.encode())
    assert read_jsonl(path, missing_ok=False) == [{"title": "तुम ही हो"}]


def test_a_missing_jsonl_file_is_empty_only_when_allowed(tmp_path: Path) -> None:
    path = tmp_path / "missing.jsonl"
    assert read_jsonl(path, missing_ok=True) == []
    with pytest.raises(FileNotFoundError):
        read_jsonl(path, missing_ok=False)


# --- a row cut short -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "expected"),
    [(None, False), (b"", False), (b'{"a": 1}\n', False), (b'{"a": 1}\n{"b"', True), (b"x", True)],
)
def test_ends_mid_line(tmp_path: Path, content: bytes | None, expected: bool) -> None:
    path = tmp_path / "rows.jsonl"
    if content is not None:
        path.write_bytes(content)
    assert ends_mid_line(path) is expected


# --- the lock ------------------------------------------------------------------------------


def test_hold_lock_holds_the_file_until_closed(tmp_path: Path) -> None:
    path = tmp_path / ".lock"
    first = hold_lock(path)
    assert first is not None and path.exists()
    assert hold_lock(path) is None  # another holder is refused
    first.close()
    again = hold_lock(path)
    assert again is not None
    again.close()


def test_hold_lock_is_refused_while_another_handle_holds_it(tmp_path: Path) -> None:
    path = tmp_path / ".lock"
    with path.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert hold_lock(path) is None


# --- a whole number of at least 1 ----------------------------------------------------------


@pytest.mark.parametrize(("text", "n"), [("1", 1), ("12", 12), (" 3 ", 3)])
def test_at_least_one_takes_a_whole_number_from_1(text: str, n: int) -> None:
    assert at_least_one(text) == n


@pytest.mark.parametrize("text", ["0", "-3", "x", "1.5", ""])
def test_at_least_one_refuses_anything_else(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError) as info:
        at_least_one(text)
    assert str(info.value) == "must be a whole number of at least 1"
    assert info.value.__cause__ is None
    assert info.value.__context__ is None or info.value.__suppress_context__
