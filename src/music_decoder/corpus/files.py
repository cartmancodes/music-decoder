"""File helpers the corpus modules and scripts share: whole-file writes, tolerant JSON-lines
reads, a row cut short, the root's lock and a whole-number command-line argument.

A whole-file write goes to ``<name><suffix>`` beside the file and is then moved over it, so a
killed process leaves the old file or the new one, never half of one.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any


@contextmanager
def whole_file(path: Path, *, suffix: str = ".part", remove_on_error: bool) -> Iterator[Path]:
    """The file to write ``path``'s new content into; moved over ``path`` when the block ends.
    A block that raises leaves ``path`` as it was; with ``remove_on_error`` the half-written
    file goes too."""
    part = path.with_name(path.name + suffix)
    try:
        yield part
    except BaseException:
        if remove_on_error:
            part.unlink(missing_ok=True)
        raise
    os.replace(part, path)


def write_whole(path: Path, text: str, *, suffix: str = ".part") -> None:
    """Write ``text`` (UTF-8) to ``path`` whole or not at all."""
    with whole_file(path, suffix=suffix, remove_on_error=False) as part:
        part.write_text(text, encoding="utf-8")


def read_jsonl(path: Path, *, missing_ok: bool) -> list[dict[str, Any]]:
    """The object rows of a JSON-lines file; a line cut short by a killed process is skipped.
    A missing file has no rows with ``missing_ok``, else raises ``FileNotFoundError``."""
    if missing_ok and not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def ends_mid_line(path: Path) -> bool:
    """Whether ``path`` exists and its last byte is not a newline (a row cut short)."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1) != b"\n"


def hold_lock(path: Path) -> IO[str] | None:
    """Hold the lock file ``path`` for this process; ``None`` when another process holds it."""
    handle = path.open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def at_least_one(text: str) -> int:
    """An ``argparse`` type: a whole number of at least 1."""
    message = "must be a whole number of at least 1"
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if n < 1:
        raise argparse.ArgumentTypeError(message)
    return n
