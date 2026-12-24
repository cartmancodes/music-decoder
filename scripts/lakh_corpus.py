"""Build the corpus of song melodies from the Lakh MIDI Dataset, labelled by YouTube votes.

    python scripts/lakh_corpus.py catalogue
    python scripts/lakh_corpus.py convert [--limit N]
    python scripts/lakh_corpus.py label [--limit N]
    python scripts/lakh_corpus.py status
    python scripts/lakh_corpus.py listen --n N --out DIR [--seed S]

catalogue lists the songs of raw/ in catalogue.jsonl; convert makes a song record from the
first of each song's MIDI files that converts, noting every song's outcome in outcomes.jsonl so
a rerun goes on where the last stopped; label gives each song with a record a good-song label
from the votes of its YouTube uploads (at most 10,000 vote lookups a UTC day); status prints
the counts; listen renders random records on piano for a listening check.
Every subcommand takes --root (default ~/.music-decoder/datasets/lakh/). convert and label
hold the root's lock: a second one exits 1. Exit code 3: YouTube refused the searches (sign-in
or rate limit); exit code 4: the votes service kept failing. Both leave the unlabelled songs
for the next run.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import random
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

from music_decoder.compose.tune_corpus import SIXTEENTHS_PER_BAR, Song
from music_decoder.corpus import labels, midi_song
from music_decoder.corpus.lakh import (
    DEFAULT_ROOT,
    Entry,
    Layout,
    build_catalogue,
    layout,
    read_catalogue,
    write_catalogue,
)
from music_decoder.corpus.record import song_from_dict, write_record
from music_decoder.ingest.youtube import BotBlocked

EXIT_BUSY = 1
EXIT_BLOCKED = 3
EXIT_FAILING = 4
LISTEN_BARS = 16
LISTEN_SEED = 0
PROGRESS_EVERY = 1000  # songs between two progress lines of convert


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
    sub.add_parser("catalogue", parents=[common], help="list the songs of raw/")
    p = sub.add_parser("convert", parents=[common], help="song records from the MIDI files")
    p.add_argument("--limit", type=int, help="handle at most this many songs")
    p = sub.add_parser("label", parents=[common], help="good-song labels from YouTube votes")
    p.add_argument("--limit", type=int, help="write at most this many labels")
    sub.add_parser("status", parents=[common], help="progress so far")
    p = sub.add_parser("listen", parents=[common], help="render random records on piano")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=LISTEN_SEED)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    lay = layout(args.root.expanduser())
    if args.command == "catalogue":
        return catalogue(lay)
    if args.command == "status":
        return status(lay)
    if args.command == "listen":
        return listen(lay, n=args.n, out=args.out, seed=args.seed)
    lock = _lock(lay.lock)
    if lock is None:
        print(f"another process is working in {lay.root}", file=sys.stderr)
        return EXIT_BUSY
    try:
        if args.command == "convert":
            return convert(lay, limit=args.limit)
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


def _outcomes(lay: Layout) -> dict[str, str]:
    """Song id -> outcome; a later row wins."""
    return {
        str(row["song_id"]): str(row["outcome"])
        for row in _read_jsonl(lay.outcomes)
        if "song_id" in row and "outcome" in row
    }


def _convert_song(lay: Layout, entry: Entry) -> tuple[str, str | None]:
    """Try the song's files in order; the outcome (``kept`` or the last file's reason) and the
    file it is about. A kept song's record is written here."""
    outcome, tried = "missing", None
    for rel in entry.files:
        tried, path = rel, lay.raw / rel
        if not path.is_file():
            outcome = "missing"
            continue
        try:
            song, facts = midi_song.midi_to_song(path, entry.song_id)
        except midi_song.MidiRejected as e:
            outcome = e.reason
            continue
        except Exception as e:  # one bad file must not stop the run
            outcome = f"error:{type(e).__name__}"
            continue
        extra = {
            "source": entry.source,
            "artist": entry.artist,
            "title": entry.title,
            "midi": rel,
            "method": "midi",
            **facts,
        }
        write_record(lay.songs / f"{entry.song_id}.json", song, extra)
        return "kept", rel
    return outcome, tried


def convert(lay: Layout, *, limit: int | None) -> int:
    entries = _catalogue_or_none(lay)
    if entries is None:
        return 1
    done = _outcomes(lay)
    todo = [e for e in entries if e.song_id not in done]
    if limit is not None:
        todo = todo[: max(limit, 0)]
    counts: Counter[str] = Counter()
    with lay.outcomes.open("a", encoding="utf-8") as out:
        for i, entry in enumerate(todo, start=1):
            outcome, rel = _convert_song(lay, entry)
            row = {"song_id": entry.song_id, "outcome": outcome, "file": rel}
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            out.flush()
            counts[outcome] += 1
            if i % PROGRESS_EVERY == 0:
                print(f"{i} of {len(todo)} songs, {counts['kept']} kept", file=sys.stderr)
    print(f"kept {counts['kept']} of {len(todo)} songs")
    _print_counts("failures", Counter({k: n for k, n in counts.items() if k != "kept"}))
    return 0


def _print_counts(heading: str, counts: Counter[str]) -> None:
    print(f"{heading}:" + ("" if counts else " none"))
    for key, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {key}: {n}")


def label(lay: Layout, *, limit: int | None) -> int:
    entries = _catalogue_or_none(lay)
    if entries is None:
        return 1
    with_record = [e for e in entries if (lay.songs / f"{e.song_id}.json").exists()]
    try:
        report = labels.run_labels(with_record, lay, limit=limit)
    except BotBlocked as e:
        print(
            f"stopped: {e}\nYouTube refused the searches (sign-in or rate limit; if the"
            " network is down, check it first). Wait, then rerun label: labelled songs are kept.",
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
    print(f"labelled {report.labelled} songs, {report.good} good")
    if report.stopped_for == "cap":
        print(f"today's {labels.DAILY_CAP} vote lookups are used: rerun tomorrow (UTC)")
    elif report.stopped_for == "limit":
        print("stopped at --limit")
    return 0


def status(lay: Layout) -> int:
    n_catalogue = len(read_catalogue(lay.catalogue)) if lay.catalogue.exists() else 0
    n_records = sum(1 for _ in lay.songs.glob("*.json"))
    print(f"catalogue songs: {n_catalogue}")
    print(f"records: {n_records}")
    _print_counts("outcomes", Counter(_outcomes(lay).values()))
    _print_counts("labels", Counter(labels.read_labels(lay.labels).values()))
    used = labels.lookups_used(lay.lookups, labels.utc_today())
    print(f"lookups used today: {used} of {labels.DAILY_CAP}")
    return 0


def _first_phrase_bar(song: Song) -> int:
    for letter, first, _ in song.phrases:
        if letter.isupper():
            return first
    return min((n.onset // SIXTEENTHS_PER_BAR for n in song.notes), default=0)


def listen(lay: Layout, *, n: int, out: Path, seed: int) -> int:
    """Render ``LISTEN_BARS`` bars from the first melodic phrase of ``n`` random records as
    solo piano, with ``index.md`` naming each one's artist and title."""
    import pretty_midi

    from music_decoder import synth

    paths = sorted(lay.songs.glob("*.json"))
    picks = random.Random(seed).sample(paths, min(max(n, 0), len(paths)))
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Lakh melodies, solo piano", ""]
    for i, path in enumerate(picks, start=1):
        song, extra = song_from_dict(json.loads(path.read_text(encoding="utf-8")))
        bar = _first_phrase_bar(song)
        lo, hi = bar * SIXTEENTHS_PER_BAR, (bar + LISTEN_BARS) * SIXTEENTHS_PER_BAR
        sixteenth_s = 60.0 / song.tempo / 4
        piano = pretty_midi.Instrument(program=0, name="Acoustic Grand Piano")
        for note in song.notes:
            if lo <= note.onset < hi:
                start = (note.onset - lo) * sixteenth_s
                end = start + max(note.duration, 1) * sixteenth_s
                piano.notes.append(pretty_midi.Note(90, note.pitch, start, end))
        pm = pretty_midi.PrettyMIDI(initial_tempo=float(song.tempo))
        pm.instruments.append(piano)
        wav = out / f"{i:02d}-{song.name}.wav"
        with tempfile.TemporaryDirectory() as tmp:
            midi = Path(tmp) / "melody.mid"
            pm.write(str(midi))
            synth.render_wav(midi, wav)
        artist, title, midi_file = (extra.get(k, "?") for k in ("artist", "title", "midi"))
        lines.append(f"{i}. `{wav.name}` {artist} - {title} (from bar {bar + 1}, {midi_file})")
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(picks)} renderings and index.md to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
