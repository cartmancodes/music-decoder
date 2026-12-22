"""Build the corpus of sung melodies from YouTube songs that pass the good-song bar.

    python scripts/youtube_corpus.py run [--target 10000] [--cookies-from-browser B[:P]]
    python scripts/youtube_corpus.py status
    python scripts/youtube_corpus.py eval-reference --hooktheory Hooktheory.json.gz [--n 200]

Subcommands run one step each (search, rate, fetch, extract) or all of them in turn (run);
status reports progress and listen renders extracted melodies on piano for a listening check;
eval-reference scores each note method on Hooktheory sections and writes the best to
method.json when its mean F reaches 0.5.
Every subcommand takes --root (default ~/.music-decoder/datasets/youtube-good/) and starts by
clearing the root's tmp/ folder of what a killed run left behind. Exit code 3: YouTube asked
to sign in or rate-limited the client (or every search in a row failed: check the network
first); rerun with --cookies-from-browser once the browser and account are chosen. Exit
code 4: fetches keep failing for reasons not the songs' own (the network, yt-dlp, the disk);
fix that and rerun.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import random
import sys
import tempfile
from pathlib import Path
from typing import IO, get_args

from music_decoder.compose.tune_corpus import SIXTEENTHS_PER_BAR, Song
from music_decoder.corpus import pipeline, reference
from music_decoder.corpus.analysis import load_analysis
from music_decoder.corpus.download import parse_cookie_option, sweep_tmp
from music_decoder.corpus.extract import NoteMethod, build_grid
from music_decoder.corpus.gates import DEFAULT_GATES
from music_decoder.corpus.rating import rate
from music_decoder.corpus.record import song_from_dict
from music_decoder.corpus.state import DEFAULT_ROOT, Layout, State, Status, layout
from music_decoder.ingest.youtube import BotBlocked

EXIT_BLOCKED = 3
EXIT_FAILING = 4
LISTEN_BARS = 16
LISTEN_SEED = 0

log = logging.getLogger("youtube_corpus")


def _blocked(e: BaseException) -> int:
    print(
        f"stopped: {e}\nYouTube wants a signed-in browser (or, if only searches failed, the"
        " network may be down: check it first). Say which browser and account to use, then"
        " rerun with --cookies-from-browser BROWSER[:PROFILE].",
        file=sys.stderr,
    )
    return EXIT_BLOCKED


def _failing(message: str) -> int:
    print(
        f"stopped: {message}\nThe network, yt-dlp or the disk looks broken, not the songs."
        " Check the connection, upgrade yt-dlp (pip install -U yt-dlp), check the browser"
        " given to --cookies-from-browser and the free disk space, then rerun.",
        file=sys.stderr,
    )
    return EXIT_FAILING


def _lock(root: Path) -> IO[str] | None:
    """Hold ``root/.lock`` for this process; ``None`` when another process holds it."""
    handle = (root / ".lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    methods = list(get_args(NoteMethod))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("search", parents=[common], help="find candidates without downloading")
    p.add_argument("--bucket", choices=pipeline.BUCKETS, required=True)
    p.add_argument("--broaden", action="store_true")
    p = sub.add_parser("rate", parents=[common], help="rate candidates against the bar")
    p.add_argument("--limit", type=int)
    p = sub.add_parser("fetch", parents=[common], help="download and analyse passing songs")
    p.add_argument("--limit", type=int)
    p.add_argument("--cookies-from-browser", metavar="BROWSER[:PROFILE]")
    p = sub.add_parser("extract", parents=[common], help="melody records from the analyses")
    p.add_argument("--method", choices=methods)
    p.add_argument("--all", action="store_true", help="redo every analysed song")
    p = sub.add_parser("run", parents=[common], help="every step in turn until the target")
    p.add_argument("--target", type=int, default=10_000)
    p.add_argument("--method", choices=methods)
    p.add_argument("--cookies-from-browser", metavar="BROWSER[:PROFILE]")
    sub.add_parser("status", parents=[common], help="progress so far")
    p = sub.add_parser("listen", parents=[common], help="render extracted melodies on piano")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("eval-reference", parents=[common], help="pick the note method")
    p.add_argument("--hooktheory", type=Path, required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--cookies-from-browser", metavar="BROWSER[:PROFILE]")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    lay = layout(args.root.expanduser())
    lock = _lock(lay.root)
    try:
        return _start(args, lay, busy=lock is None)
    finally:
        if lock is not None:
            lock.close()


def _start(args: argparse.Namespace, lay: Layout, *, busy: bool) -> int:
    if busy:
        if args.command in ("fetch", "run", "eval-reference"):
            print(f"another process is working in {lay.root}", file=sys.stderr)
            return 1
        log.info("another process is working in %s; tmp/ left alone", lay.root)
    else:
        swept = sweep_tmp(lay)
        if swept:
            log.info("removed %d leftovers from tmp/", swept)
    if args.command == "eval-reference":
        try:
            return eval_reference(args, lay)
        except BotBlocked as e:
            return _blocked(e)
    state = State.open(lay.state)
    try:
        return _command(args, state, lay)
    except BotBlocked as e:
        return _blocked(e)
    except pipeline.KeepsFailing as e:
        return _failing(str(e))
    finally:
        state.close()


def _command(args: argparse.Namespace, state: State, lay: Layout) -> int:
    cookies = parse_cookie_option(getattr(args, "cookies_from_browser", None))
    if args.command == "search":
        added = pipeline.search(state, args.bucket, broaden=args.broaden)
        print(f"{added} new candidates")
    elif args.command == "rate":
        print(rate(state, limit=args.limit))
    elif args.command == "fetch":
        print(pipeline.fetch_some(state, lay, limit=args.limit, cookies=cookies))
    elif args.command == "extract":
        method = args.method or pipeline.load_method(lay.root)
        only_new = not args.all
        gates = DEFAULT_GATES
        print(pipeline.extract_all(state, lay, method=method, gates=gates, only_new=only_new))
    elif args.command == "run":
        method = args.method or pipeline.load_method(lay.root)
        report = pipeline.run(
            state, lay, target=args.target, cookies=cookies, method=method, gates=DEFAULT_GATES
        )
        print(report)
        if report.stopped_for == "blocked":
            return _blocked(BotBlocked(report.message))
        if report.stopped_for == "failing":
            return _failing(report.message)
    elif args.command == "status":
        print(pipeline.status_text(state))
    elif args.command == "listen":
        listen(state, lay, n=args.n, out=args.out)
    return 0


def eval_reference(args: argparse.Namespace, lay: Layout) -> int:
    """Score each note method on ``--n`` Hooktheory sections; the state store is not opened."""
    sections = reference.load_reference(args.hooktheory, args.n)
    cookies = parse_cookie_option(args.cookies_from_browser)
    methods = get_args(NoteMethod)
    out = reference.evaluate(sections, lay, methods=methods, cookies=cookies)
    for method, result in out["methods"].items():
        f = "-" if result["f"] is None else f"{result['f']:.3f}"
        print(f"{method}: F {f} over {result['n']} sections")
    if out["method"] is not None:
        print(f"method.json: {out['method']}")
    else:
        print(f"no method reached F {reference.MIN_F}; method.json not written")
    print(f"report: {lay.eval / 'report.json'}")
    return 0


def _first_phrase_bar(song: Song) -> int:
    for letter, first, _ in song.phrases:
        if letter.isupper():
            return first
    return min((n.onset // SIXTEENTHS_PER_BAR for n in song.notes), default=0)


def listen(state: State, lay: Layout, *, n: int, out: Path, seed: int = LISTEN_SEED) -> None:
    """Render ``LISTEN_BARS`` bars from the first melodic phrase of ``n`` EXTRACTED songs, half
    Hindi and half world, as solo piano, with ``index.md`` linking each to the same moment of
    its video.
    """
    import pretty_midi

    from music_decoder import synth

    rng = random.Random(seed)
    picks: list[tuple[str, str]] = []
    for bucket, k in ((pipeline.HINDI, n // 2), (pipeline.WORLD, n - n // 2)):
        ids = state.ids_with_status([Status.EXTRACTED], bucket)
        picks += [(bucket, v) for v in rng.sample(ids, min(k, len(ids)))]
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Extracted melodies, solo piano", ""]
    for i, (bucket, video_id) in enumerate(picks, start=1):
        data = json.loads((lay.songs / f"yt-{video_id}.json").read_text(encoding="utf-8"))
        song, extra = song_from_dict(data)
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
        wav = out / f"{i:02d}-{bucket}-{video_id}.wav"
        with tempfile.TemporaryDirectory(dir=lay.tmp) as tmp:
            midi = Path(tmp) / "melody.mid"
            pm.write(str(midi))
            synth.render_wav(midi, wav)
        grid = build_grid(load_analysis(lay.analysis / f"{video_id}.npz"), extra["method"])
        seconds = int(grid.times_s[min(lo, len(grid.times_s) - 1)])
        title = state.get(video_id).title
        url = f"https://www.youtube.com/watch?v={video_id}&t={seconds}"
        lines.append(f"{i}. `{wav.name}` ({bucket}) {title}: {url}")
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(picks)} renderings and index.md to {out}")


if __name__ == "__main__":
    sys.exit(main())
