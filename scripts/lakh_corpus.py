"""Build the corpus of song melodies from the Lakh MIDI Dataset, labelled by YouTube votes.

    python scripts/lakh_corpus.py catalogue
    python scripts/lakh_corpus.py convert [--limit N] [--jobs N]
    python scripts/lakh_corpus.py convert-picked --picker FILE [--limit N] [--jobs N]
    python scripts/lakh_corpus.py label [--limit N]
    python scripts/lakh_corpus.py status
    python scripts/lakh_corpus.py listen --n N --out DIR [--seed S] [--source SOURCE] [--picked]

catalogue lists the songs of raw/ in catalogue.jsonl, each MIDI file in one song only: those of
the clean subset and LMD-matched, and each full-set file (raw/lmd_full/) in neither as a song of
its own, with no artist (LMD-matched and the full set need raw/md5_to_paths.json); a song's
"named" files are those whose title is known from a name.
convert makes a song record from the first of each song's MIDI files that converts, songs with
a named file first, then the other clean and matched songs, then the full-set songs, noting
every song's outcome in outcomes.jsonl so a rerun goes on where the last stopped. A record's
"identity" is "name" when it comes from a named file, "none" for a full-set song (trained on,
never labelled), else "score" (its title rests on the audio match alone). A song whose notes
equal those of a record already written is not written again: its outcome is "duplicate". Nor
is a song that is the same tune as a record already written (corpus.same_tune: in another key,
sequencing or arrangement): its outcome is "same-tune", the row's "same_as" naming that record.
A rerun tries neither again. --jobs N reads and converts the files in N worker processes; the
main process alone compares and writes, so the records and outcomes are the same for any N.
convert-picked is a second pass over the songs whose latest outcome is "no-melody-track": each
is tried as convert tries it, with the melody-track picker of --picker FILE (a model of
train_melody_picker.py, corpus.melody_pick) asked when no track is named the melody and no
lyrics mark it. Its records (melody_signal "picked") go to songs-picked/ and its outcomes to
outcomes-picked.jsonl, in the same form; a song the picker declines is "no-melody-track" there.
Neither songs/ nor outcomes.jsonl is written, and the records of songs/ count as written before
those of songs-picked/: a picked song that repeats a record of convert is its duplicate or
same-tune, never the other way round. A rerun tries only songs with no row in
outcomes-picked.jsonl; --jobs N works as for convert. A picker file that cannot be read or used
exits 1 before anything is written.
label gives each song whose record has identity "name" a good-song label from the votes of its
YouTube uploads (at most 10,000 vote lookups a UTC day); status prints the counts, records by
identity among them, then the picked records and the counts of outcomes-picked.jsonl; listen
renders random records, of one source with --source, of songs-picked/ with --picked, on piano
for a listening check.
Every subcommand takes --root (default ~/.music-decoder/datasets/lakh/). convert, convert-picked
and label hold the root's lock: a second one exits 1. Exit code 3: YouTube refused the searches
(sign-in or rate limit), or ten searches in a row failed (check the network first); exit code 4:
the votes service kept failing, or answered "unavailable" ten times in a row. Each leaves the
unlabelled songs for the next run.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from pathlib import Path
from typing import IO, Any

from music_decoder.compose.tune_corpus import SIXTEENTHS_PER_BAR, Song
from music_decoder.corpus import labels, melody_pick, midi_song
from music_decoder.corpus.lakh import (
    DEFAULT_ROOT,
    FULL_SOURCE,
    CatalogueError,
    Entry,
    Layout,
    build_catalogue,
    layout,
    read_catalogue,
    write_catalogue,
)
from music_decoder.corpus.listen import render_passage
from music_decoder.corpus.record import song_from_dict, write_record
from music_decoder.corpus.same_tune import TuneIndex
from music_decoder.ingest.youtube import BotBlocked

EXIT_BUSY = 1
EXIT_BLOCKED = 3
EXIT_FAILING = 4
LISTEN_SEED = 0
PROGRESS_EVERY = 1000  # songs between two progress lines of convert and convert-picked
CHUNK = 16  # songs handed to a worker process at a time


def _lock(path: Path) -> IO[str] | None:
    """Hold the lock file ``path`` for this process; ``None`` when another process holds it."""
    handle = path.open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "catalogue",
        parents=[common],
        help="list the songs of raw/ (clean subset, LMD-matched, full set), each file in one song",
    )
    p = sub.add_parser(
        "convert",
        parents=[common],
        help="song records from the MIDI files, songs with a named file first and full-set"
        " songs last; a repeated melody is a duplicate, a known tune in another key or"
        " arrangement is same-tune",
    )
    p.add_argument("--limit", type=int, help="handle at most this many songs")
    p.add_argument(
        "--jobs",
        type=_at_least_one,
        default=1,
        help="worker processes that read and convert the files (default 1)",
    )
    p = sub.add_parser(
        "convert-picked",
        parents=[common],
        help="a second pass over the no-melody-track songs with a melody-track picker, into"
        " songs-picked/ and outcomes-picked.jsonl; songs/ and outcomes.jsonl stay as they are",
    )
    p.add_argument(
        "--picker", type=Path, required=True, help="the picker model (train_melody_picker.py)"
    )
    p.add_argument("--limit", type=int, help="handle at most this many songs")
    p.add_argument(
        "--jobs",
        type=_at_least_one,
        default=1,
        help="worker processes that read and convert the files (default 1)",
    )
    p = sub.add_parser(
        "label",
        parents=[common],
        help="good-song labels from YouTube votes, for records with identity name",
    )
    p.add_argument("--limit", type=int, help="write at most this many labels")
    sub.add_parser(
        "status",
        parents=[common],
        help="progress so far, with records by identity and the picked records",
    )
    p = sub.add_parser("listen", parents=[common], help="render random records on piano")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=LISTEN_SEED)
    p.add_argument(
        "--source",
        choices=("lakh-clean", "lakh-matched", FULL_SOURCE),
        help="sample only the records of this source",
    )
    p.add_argument(
        "--picked", action="store_true", help="sample the records of songs-picked/, not songs/"
    )
    return ap


def _at_least_one(text: str) -> int:
    message = "must be a whole number of at least 1"
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if n < 1:
        raise argparse.ArgumentTypeError(message)
    return n


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    lay = layout(args.root.expanduser())
    try:
        return _command(args, lay)
    except CatalogueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _command(args: argparse.Namespace, lay: Layout) -> int:
    if args.command == "catalogue":
        return catalogue(lay)
    if args.command == "status":
        return status(lay)
    if args.command == "listen":
        return listen(
            lay, n=args.n, out=args.out, seed=args.seed, source=args.source, picked=args.picked
        )
    lock = _lock(lay.lock)
    if lock is None:
        print(f"another process is working in {lay.root}", file=sys.stderr)
        return EXIT_BUSY
    try:
        if args.command == "convert":
            return convert(lay, limit=args.limit, jobs=args.jobs)
        if args.command == "convert-picked":
            picker = args.picker.expanduser()
            return convert_picked(lay, picker=picker, limit=args.limit, jobs=args.jobs)
        return label(lay, limit=args.limit)
    finally:
        lock.close()


def catalogue(lay: Layout) -> int:
    entries = build_catalogue(lay.raw)
    write_catalogue(entries, lay.catalogue)
    by_source = Counter(e.source for e in entries)
    parts = ", ".join(f"{source}: {n}" for source, n in sorted(by_source.items()))
    print(f"{len(entries)} songs in {lay.catalogue} ({parts or 'none'})")
    return 0


def _catalogue_or_none(lay: Layout) -> list[Entry] | None:
    if not lay.catalogue.exists():
        print(f"no {lay.catalogue}: run the catalogue subcommand first", file=sys.stderr)
        return None
    return read_catalogue(lay.catalogue)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """The object rows of a JSON-lines file; a line cut short by a killed process is skipped."""
    if not path.exists():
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


def _outcomes(path: Path) -> dict[str, str]:
    """Song id -> outcome of the outcomes file ``path``; a later row wins."""
    return {
        str(row["song_id"]): str(row["outcome"])
        for row in _read_jsonl(path)
        if "song_id" in row and "outcome" in row
    }


def _notes_key(song: Song) -> str:
    """A digest of the song's notes: onset, pitch and duration of every note."""
    notes = [[n.onset, n.pitch, n.duration] for n in song.notes]
    return hashlib.sha1(json.dumps(notes).encode()).hexdigest()


def _record_extra(path: Path) -> dict[str, Any]:
    extra = json.loads(path.read_text(encoding="utf-8")).get("extra", {})
    return extra if isinstance(extra, dict) else {}


def _identity_of(entry: Entry, index: int) -> str:
    """The ``identity`` of a record made from the entry's file number ``index``."""
    if entry.source == FULL_SOURCE:
        return "none"
    return "name" if index < entry.named else "score"


def _convert_song(
    records: Path,
    entry: Entry,
    found: midi_song.FirstSong,
    written: set[str],
    tunes: TuneIndex,
) -> tuple[str, str | None, str | None]:
    """The outcome of the song whose files gave ``found`` (``kept``, ``duplicate``,
    ``same-tune`` or the last file's reason), the file it is about, and for ``same-tune`` the
    kept song it is. A kept song's record is written to the folder ``records`` and the song
    added to ``written`` and ``tunes``; a song whose notes are in ``written`` already is a
    ``duplicate``, else one that ``tunes`` matches is ``same-tune``."""
    song, rel = found.song, found.file
    if song is None or rel is None:
        return found.outcome, rel, None
    key = _notes_key(song)
    if key in written:
        return "duplicate", rel, None
    same_as = tunes.match(song)
    if same_as is not None:
        return "same-tune", rel, same_as
    extra = {
        "source": entry.source,
        "artist": entry.artist,
        "title": entry.title,
        "midi": rel,
        "method": "midi",
        **found.facts,
        "identity": _identity_of(entry, found.index),
    }
    write_record(records / f"{entry.song_id}.json", song, extra)
    written.add(key)
    tunes.add(entry.song_id, song)
    return "kept", rel, None


FirstSongOf = Callable[[str, Sequence[str]], midi_song.FirstSong]


def _first_songs(
    todo: list[Entry], executor: ProcessPoolExecutor | None, first: FirstSongOf
) -> Iterator[midi_song.FirstSong]:
    """``first(song_id, files)`` of each entry, in order: here with no executor, else in its
    processes (``first`` must then pickle: a partial of a package module's function)."""
    if executor is None:
        return (first(e.song_id, e.files) for e in todo)
    return executor.map(first, [e.song_id for e in todo], [e.files for e in todo], chunksize=CHUNK)


def _written_order(records: Path, outcomes: Path) -> list[Path]:
    """The records of the folder ``records`` in the order a run wrote them: those with a
    ``kept`` row in the outcomes file ``outcomes`` in the order of those rows (a song's later
    row wins), then any other record in name order."""
    last: dict[str, str] = {}
    for row in _read_jsonl(outcomes):
        if "song_id" in row and "outcome" in row:
            sid = str(row["song_id"])
            last.pop(sid, None)  # a later row moves the song to its place
            last[sid] = str(row["outcome"])
    on_disk = {p.stem: p for p in records.glob("*.json")}
    kept = [on_disk[sid] for sid, outcome in last.items() if outcome == "kept" and sid in on_disk]
    seen = {p.stem for p in kept}
    return kept + [on_disk[sid] for sid in sorted(on_disk) if sid not in seen]


def _written_before(stores: Sequence[tuple[Path, Path]]) -> tuple[set[str], TuneIndex]:
    """The notes keys and tune index of the records of each (records folder, outcomes file),
    store after store, each in the order a run wrote it (``_written_order``)."""
    written: set[str] = set()
    tunes = TuneIndex()
    for records, outcomes in stores:
        for p in _written_order(records, outcomes):
            song = song_from_dict(json.loads(p.read_text(encoding="utf-8")))[0]
            written.add(_notes_key(song))
            tunes.add(p.stem, song)
    return written, tunes


def _ends_mid_line(path: Path) -> bool:
    """Whether ``path`` exists and its last byte is not a newline (a row cut short)."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1) != b"\n"


def _convert_all(
    todo: list[Entry],
    *,
    records: Path,
    outcomes: Path,
    written: set[str],
    tunes: TuneIndex,
    first: FirstSongOf,
    jobs: int,
    rerun: str,
) -> int:
    """Convert the songs of ``todo`` in order, reading each one's files with ``first`` and
    deciding with ``_convert_song``: records into the folder ``records``, one row a song
    appended to ``outcomes``, then the summary. With ``jobs`` > 1 the files are read in that
    many worker processes; this process alone compares and writes, in the same order. A worker
    process that dies stops the run with exit code 1, naming the first song without an outcome
    and the command (``rerun``) that shows its error."""
    counts: Counter[str] = Counter()
    cut_short = _ends_mid_line(outcomes)
    executor = ProcessPoolExecutor(jobs) if jobs > 1 else None
    try:
        with outcomes.open("a", encoding="utf-8") as out:
            if cut_short:
                out.write("\n")
            found_all = _first_songs(todo, executor, first)
            handled = 0
            try:
                for entry, found in zip(todo, found_all, strict=True):
                    outcome, rel, same_as = _convert_song(records, entry, found, written, tunes)
                    row = {"song_id": entry.song_id, "outcome": outcome, "file": rel}
                    if same_as is not None:
                        row["same_as"] = same_as
                    out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    out.flush()
                    counts[outcome] += 1
                    handled += 1
                    if handled % PROGRESS_EVERY == 0:
                        print(
                            f"{handled} of {len(todo)} songs, {counts['kept']} kept",
                            file=sys.stderr,
                        )
            except BrokenProcessPool:
                print(
                    f"stopped: a worker process died after {handled} of {len(todo)} songs; the"
                    f" first song without an outcome is {todo[handled].song_id}. A rerun goes on"
                    f" from there; {rerun} --jobs 1 --limit 1 shows that song's own error.",
                    file=sys.stderr,
                )
                return 1
    finally:
        if executor is not None:
            executor.shutdown(cancel_futures=True)  # a stopped run waits only for running work
    print(f"kept {counts['kept']} of {len(todo)} songs")
    _print_counts("other outcomes", Counter({k: n for k, n in counts.items() if k != "kept"}))
    return 0


def convert(lay: Layout, *, limit: int | None, jobs: int = 1) -> int:
    """Convert the songs without an outcome: songs with a named file first, then the other
    non-full-set songs, then the full-set songs, each group in catalogue order. The notes and
    tunes of the records on disk count as written before the run, in the order a run wrote them
    (``_written_order``), so a resumed run decides as an uninterrupted one. ``jobs`` and a dead
    worker process are as in ``_convert_all``."""
    entries = _catalogue_or_none(lay)
    if entries is None:
        return 1
    done = _outcomes(lay.outcomes)
    todo = [e for e in entries if e.song_id not in done]
    todo = (
        [e for e in todo if e.named > 0]
        + [e for e in todo if e.named == 0 and e.source != FULL_SOURCE]
        + [e for e in todo if e.named == 0 and e.source == FULL_SOURCE]
    )
    if limit is not None:
        todo = todo[: max(limit, 0)]
    written, tunes = _written_before([(lay.songs, lay.outcomes)])
    return _convert_all(
        todo,
        records=lay.songs,
        outcomes=lay.outcomes,
        written=written,
        tunes=tunes,
        first=partial(midi_song.first_song, lay.raw),
        jobs=jobs,
        rerun="convert",
    )


def convert_picked(lay: Layout, *, picker: Path, limit: int | None, jobs: int = 1) -> int:
    """The second pass: convert, in catalogue order, the songs whose latest outcome in
    outcomes.jsonl is ``no-melody-track`` and that have no row in outcomes-picked.jsonl, asking
    the picker of the model file ``picker`` for the melody track
    (``melody_pick.first_song_picked``, which each worker process loads itself). Records go to
    songs-picked/, rows to outcomes-picked.jsonl. The records of songs/ count as written before
    those of songs-picked/, each in the order a run wrote them, so a picked song that is a
    certain record's tune is ``same-tune``, never the reverse. A picker file that cannot be
    loaded exits 1 before anything is written."""
    try:
        melody_pick.load_picker(picker)
    except melody_pick.MelodyPickError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    entries = _catalogue_or_none(lay)
    if entries is None:
        return 1
    latest, done = _outcomes(lay.outcomes), _outcomes(lay.outcomes_picked)
    todo = [
        e for e in entries if latest.get(e.song_id) == "no-melody-track" and e.song_id not in done
    ]
    if limit is not None:
        todo = todo[: max(limit, 0)]
    stores = [(lay.songs, lay.outcomes), (lay.songs_picked, lay.outcomes_picked)]
    written, tunes = _written_before(stores)
    return _convert_all(
        todo,
        records=lay.songs_picked,
        outcomes=lay.outcomes_picked,
        written=written,
        tunes=tunes,
        first=partial(melody_pick.first_song_picked, picker, lay.raw),
        jobs=jobs,
        rerun="convert-picked --picker FILE",
    )


def _print_counts(heading: str, counts: Counter[str]) -> None:
    print(f"{heading}:" + ("" if counts else " none"))
    for key, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {key}: {n}")


def label(lay: Layout, *, limit: int | None) -> int:
    entries = _catalogue_or_none(lay)
    if entries is None:
        return 1
    named = [e for e in entries if _identity(lay, e.song_id) == "name"]
    try:
        report = labels.run_labels(named, lay, limit=limit)
    except BotBlocked as e:
        print(
            f"stopped: {e}\nYouTube refused the searches (sign-in or rate limit; if the"
            " network is down, check it first). Wait, then rerun label: labelled songs are kept.",
            file=sys.stderr,
        )
        return EXIT_BLOCKED
    except labels.SearchesFailing as e:
        print(
            f"stopped: {e}\nTen searches in a row failed: check the network first, then whether"
            " YouTube is refusing the client. Rerun label: labelled songs are kept.",
            file=sys.stderr,
        )
        return EXIT_BLOCKED
    except labels.VotesDown as e:
        print(
            f"stopped: {e}\nThe Return YouTube Dislike service keeps failing. Check the"
            " connection, wait, then rerun label: labelled songs are kept.",
            file=sys.stderr,
        )
        return EXIT_FAILING
    print(
        f"labelled {report.labelled} songs, {report.good} good;"
        f" skipped {report.skipped} whose search failed"
    )
    if report.stopped_for == "cap":
        print(f"today's {labels.DAILY_CAP} vote lookups are used: rerun tomorrow (UTC)")
    elif report.stopped_for == "limit":
        print("stopped at --limit")
    return 0


def _identity(lay: Layout, sid: str) -> str | None:
    """The ``identity`` of the song's record; ``None`` with no record or none in it."""
    path = lay.songs / f"{sid}.json"
    if not path.exists():
        return None
    identity = _record_extra(path).get("identity")
    return identity if isinstance(identity, str) else None


def status(lay: Layout) -> int:
    n_catalogue = len(read_catalogue(lay.catalogue)) if lay.catalogue.exists() else 0
    identities = Counter(
        str(_record_extra(p).get("identity", "unset")) for p in lay.songs.glob("*.json")
    )
    print(f"catalogue songs: {n_catalogue}")
    print(f"records: {identities.total()}")
    _print_counts("records by identity", identities)
    _print_counts("outcomes", Counter(_outcomes(lay.outcomes).values()))
    print(f"picked records: {sum(1 for _ in lay.songs_picked.glob('*.json'))}")
    _print_counts("picked outcomes", Counter(_outcomes(lay.outcomes_picked).values()))
    _print_counts("labels", Counter(labels.read_labels(lay.labels).values()))
    used = labels.lookups_used(lay.lookups, labels.utc_today())
    print(f"lookups used today: {used} of {labels.DAILY_CAP}")
    return 0


def listen(
    lay: Layout, *, n: int, out: Path, seed: int, source: str | None = None, picked: bool = False
) -> int:
    """Render the first melodic phrase of ``n`` random records, of songs-picked/ when ``picked``
    else of songs/, of ``source`` only when given, as solo piano
    (``corpus.listen.render_passage``), with ``index.md`` naming each one's artist and title
    (the title alone when the artist is empty) and MIDI file."""
    paths = sorted((lay.songs_picked if picked else lay.songs).glob("*.json"))
    if source is not None:
        paths = [p for p in paths if _record_extra(p).get("source") == source]
    picks = random.Random(seed).sample(paths, min(max(n, 0), len(paths)))
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Lakh melodies, solo piano", ""]
    for i, path in enumerate(picks, start=1):
        song, extra = song_from_dict(json.loads(path.read_text(encoding="utf-8")))
        wav = out / f"{i:02d}-{song.name}.wav"
        bar = render_passage(song, wav) // SIXTEENTHS_PER_BAR
        artist, title, midi_file = (extra.get(k, "?") for k in ("artist", "title", "midi"))
        name = f"{artist} - {title}" if artist else title
        lines.append(f"{i}. `{wav.name}` {name} (from bar {bar + 1}, {midi_file})")
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(picks)} renderings and index.md to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
