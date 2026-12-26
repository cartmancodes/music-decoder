"""Build the composer's melody statistics from POP909.

    python scripts/build_tune_stats.py \
        --pop909 ~/.music-decoder/datasets/pop909-hsa/POP909 \
        --out src/music_decoder/compose/data/tune_stats.json [--pilot FILE...] \
        [--songs ~/.music-decoder/datasets/youtube-good/songs [--source-line TEXT]]

``--pop909`` is the ``POP909`` folder of the hierarchical-structure release
(one folder per song). Only the derived statistics are written. ``--pilot``
takes one or more JSON-lines files of vocal lines (``spikes/preference-pilot/
extract_vocal_lines.py``): their ``pilot_stats`` are stored under ``"pilot"``
and, from 100 songs on, merged into the pitch statistics. ``--songs`` (alias
``--youtube``) adds a corpus's song records to the songs counted, and its sources line
(``--source-line``, by default the YouTube corpus's, required when no record is a YouTube
one, ``yt-…``) to the metadata; the tables have no licence field, so that line carries the
corpus's licence. Such a file is not shipped: write
it outside the package and point ``MUSIC_DECODER_TUNE_STATS`` at it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from music_decoder.compose import tune_stats
from music_decoder.compose.phrase_train import youtube_source
from music_decoder.compose.tune_corpus import Song, build_stats, pilot_stats, read_song
from music_decoder.compose.tune_metrics import FEATURES
from music_decoder.corpus.record import read_records

SHIPPED = Path(tune_stats.__file__).parent / "data" / "tune_stats.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pop909", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, nargs="+")
    parser.add_argument(
        "--songs", "--youtube", type=Path, metavar="SONGS_DIR", help="corpus song records"
    )
    parser.add_argument("--source-line", metavar="TEXT", help="the corpus's sources line")
    args = parser.parse_args()
    if args.songs is None and args.source_line is not None:
        parser.error("--source-line needs --songs")
    if args.songs is not None and args.out.expanduser().resolve() == SHIPPED.resolve():
        parser.error("with --songs, give --out outside the package: these stats are not shipped")
    extra = read_records(args.songs.expanduser()) if args.songs is not None else {}
    if args.songs is not None and not extra:
        parser.error(f"no song records in {args.songs}")
    if extra and args.source_line is None and not any(n.startswith("yt-") for n in extra):
        parser.error(
            f"no record in {args.songs} is a YouTube one (yt-...): give --source-line, the"
            " YouTube defaults would be wrong for these records"
        )

    folders = sorted(p for p in args.pop909.expanduser().iterdir() if p.is_dir())
    songs: list[Song] = []
    skipped: list[str] = []
    for folder in folders:
        song = read_song(folder)
        if song is None:
            skipped.append(folder.name)
        else:
            songs.append(song)
    songs += extra.values()
    pilot = None
    if args.pilot:
        lines = [
            json.loads(line)
            for path in args.pilot
            for line in path.expanduser().read_text().splitlines()
            if line.strip()
        ]
        pilot = pilot_stats(lines)
    stats = build_stats(songs, pilot)
    pilot_merged = len(stats["meta"]["sources"]) > 1
    if extra:
        stats["meta"]["sources"].append(
            args.source_line if args.source_line is not None else youtube_source(len(extra))
        )

    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")

    meta = stats["meta"]
    print(f"songs: {meta['songs']} read, {len(skipped)} skipped {skipped}")
    print(f"windows: {meta['windows']}")
    n_patterns = len({p for counts in stats["rhythm"].values() for p in counts})
    print(f"patterns kept: {n_patterns}")
    print("chord_tone: " + ", ".join(f"{c} {v:.3f}" for c, v in stats["chord_tone"].items()))
    nps = stats["notes_per_second"]
    print(f"notes_per_second: {nps['low']:.3f} {nps['mid']:.3f} {nps['high']:.3f}")
    for mode, bands in stats["bands"].items():
        print(f"bands[{mode}]  (25th / 50th / 75th)")
        for feature in FEATURES:
            if feature in bands:
                b = bands[feature]
                print(f"  {feature:<18} {b['low']:8.3f} {b['mid']:8.3f} {b['high']:8.3f}")
    if pilot is not None:
        print(f"pilot: {pilot['songs']} songs, merged: {pilot_merged}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
