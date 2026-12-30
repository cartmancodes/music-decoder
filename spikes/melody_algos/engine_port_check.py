"""The melody engines through the research harness (design 7.3 and 7.4).

    python spikes/melody_algos/engine_port_check.py research   # bare engines, research conditions
    python spikes/melody_algos/engine_port_check.py guitar     # guarded engines, standard tuning
    python spikes/melody_algos/engine_port_check.py overlap    # imitation against its seed songs

Each of the three engines writes 50 melodies on each of the eight test pieces (seeds
``spec.seed * 1000 + k``), scored as the research tunes were. ``research``: every bar may sound
-12..+17 semitones from the piece's anchor and no copy guard is put around the engine (``imitation``
keeps its own checks). ``guitar``: the composer's own request for standard tuning, through
``engines.engine(name)`` with its copy guard. Writes ``ROOT/out/engine_check_<mode>.json``.

A tune is unreadable when its only problem is the readability one or a judge gives it no
distance; the mean rating (0 for a duplicate) is over the readable tunes. The research means are
those of ``ROOT/table.json``; PASS when the port's mean is within 0.30 of it. Also over the
readable tunes: the mean without the copied tunes, and per tune its pitch span (highest minus
lowest) and mean step (mean absolute interval), in semitones.

``overlap``: the bare ``imitation`` engine over the guitar request, one ``write`` of the 50
seeds per piece. Each melody is compared with its own seed song (``last_seed_songs[i]``, that
line of ``ROOT/data/songs_train.jsonl``) and, as a baseline, with the next melody's seed song
of the same piece (cyclically): the longest run of consecutive notes whose pitch steps and onset
gaps (sixteenths) both equal a run of the song, so a transposed run counts, and the longest
whose onset gaps alone do. Writes ``ROOT/out/engine_check_overlap.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import contract, evaluate
from common.contract import ROOT, TUNES_PER_PIECE, Spec

from music_decoder.compose import api, engines
from music_decoder.compose.engines.base import MelodyRequest
from music_decoder.tabs.tuning import STANDARD_EADGBE

RESEARCH = {  # engine: (research algorithm, its mean rating in ROOT/table.json)
    "imitation": ("structure_imitation", 5.77),
    "diffusion": ("masked_diffusion", 5.69),
    "rhythm-pitch": ("rhythm_pitch_transformer", 5.52),
}
GATE = 0.30
READ_PROBLEM = "a pitch is outside what the judges read"


def bare(name: str):
    from music_decoder.compose.engines.diffusion import DiffusionEngine
    from music_decoder.compose.engines.imitation import ImitationEngine
    from music_decoder.compose.engines.rhythm_pitch import RhythmPitchEngine

    kinds = {
        "imitation": ImitationEngine,
        "diffusion": DiffusionEngine,
        "rhythm-pitch": RhythmPitchEngine,
    }
    return kinds[name]()


def research_request(spec: Spec) -> MelodyRequest:
    a = spec.anchor
    allowed = frozenset(range(a - 12, a + 18))
    return MelodyRequest(spec.piece, (allowed,) * spec.n_bars, a + 2)


def guitar_request(spec: Spec) -> MelodyRequest:
    return api._melody_request(spec.piece, STANDARD_EADGBE, None)[0]


def unreadable(row: dict) -> bool:
    if not row["ok"]:
        return all(p.startswith(READ_PROBLEM) for p in row["problems"])
    return row["d_new"] is None or row["d_v8"] is None


def run(name: str, engine, request_of) -> list[dict]:
    """The engine's scored rows over the eight pieces, duplicates marked."""
    rows = []
    for spec in contract.pieces():
        request = request_of(spec)
        engine.check(request)
        seeds = [spec.seed * 1000 + k for k in range(TUNES_PER_PIECE)]
        tunes = [contract.from_notes(spec, m) for m in engine.write(request, seeds)]
        for k, (tune, row) in enumerate(zip(tunes, evaluate.score_tunes(spec, tunes), strict=True)):
            rows.append({"engine": name, "piece": spec.index, "k": k, "tune": tune, **row})
    evaluate.mark_duplicates(rows)
    return rows


def research_notes(algo: str) -> float:
    rows = [json.loads(line) for line in (ROOT / "out" / algo / "scores.jsonl").open()]
    return float(np.mean([r["n_notes"] for r in rows if r.get("ok")]))


def summary(name: str, rows: list[dict], seconds: float) -> dict:
    algo, research_mean = RESEARCH[name]
    readable = [r for r in rows if not unreadable(r)]
    ratings = [0.0 if r["duplicate"] else evaluate.rating(r) for r in readable]
    mean = float(np.mean(ratings))
    pitches = [np.array([p for _, p in r["tune"]]) for r in readable if r["ok"]]
    return {
        "engine": name,
        "tunes": len(rows),
        "unreadable": 1 - len(readable) / len(rows),
        "other_problems": float(np.mean([not r["ok"] for r in readable])),
        "mean": mean,
        "copy_free_mean": float(
            np.mean([x for r, x in zip(readable, ratings, strict=True) if not r.get("copied")])
        ),
        "copied": float(np.mean([bool(r.get("copied")) for r in readable])),
        "duplicate": float(np.mean([r["duplicate"] for r in readable])),
        "notes": float(np.mean([r["n_notes"] for r in readable if r["ok"]])),
        "span": float(np.mean([p.max() - p.min() for p in pitches])),
        "step": float(np.mean([np.abs(np.diff(p)).mean() for p in pitches])),
        "research_algo": algo,
        "research_mean": research_mean,
        "research_notes": research_notes(algo),
        "difference": mean - research_mean,
        "seconds": seconds,
    }


def report(mode: str, rows: list[dict], last: str) -> None:
    """Write the rows and print them; ``last`` is the mode's own column (gate or redraws)."""
    (ROOT / "out" / f"engine_check_{mode}.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{mode} mode, {rows[0]['tunes']} tunes per engine")
    print(
        f"{'engine':13s} unreadable  mean  no-copy  copied  dupl  notes  span  step"
        f"  research  notes   diff  {last}"
    )
    for r in rows:
        own = ("PASS" if r["pass"] else "FAIL") if last == "gate" else f"{r['redraws']:7d}"
        print(
            f"{r['engine']:13s} {r['unreadable']:10.1%} {r['mean']:5.2f} {r['copy_free_mean']:8.2f}"
            f" {r['copied']:7.1%} {r['duplicate']:5.1%} {r['notes']:6.1f} {r['span']:5.1f}"
            f" {r['step']:5.2f}  {r['research_mean']:8.2f}"
            f" {r['research_notes']:6.1f} {r['difference']:+6.2f}  {own}"
        )


def research() -> None:
    out = []
    for name in RESEARCH:
        t0 = time.perf_counter()
        rows = run(name, bare(name), research_request)
        row = summary(name, rows, time.perf_counter() - t0)
        out.append({**row, "pass": abs(row["difference"]) <= GATE})
    report("research", out, "gate")


def guitar() -> None:
    out = []
    for name in RESEARCH:
        engine = engines.engine(name)
        before = engine.redraws
        t0 = time.perf_counter()
        rows = run(name, engine, guitar_request)
        row = summary(name, rows, time.perf_counter() - t0)
        out.append({**row, "redraws": engine.redraws - before})
    report("guitar", out, "redraws")


def longest_shared_run(a: np.ndarray, b: np.ndarray) -> int:
    """Notes in the longest run whose moves ``a`` [n, k] (one row per move into the next
    note) equal consecutive moves of ``b`` [m, k]: the longest common substring, plus one."""
    eq = (a[:, None, :] == b[None, :, :]).all(-1)
    best, prev = 0, np.zeros(len(b) + 1, dtype=np.int64)
    for row in eq:
        cur = np.zeros_like(prev)
        cur[1:] = np.where(row, prev[:-1] + 1, 0)
        best, prev = max(best, int(cur.max())), cur
    return best + 1


def moves(onsets16, pitches) -> np.ndarray:
    """[n - 1, 2]: the pitch step and onset gap into each note after the first."""
    return np.stack([np.diff(np.asarray(pitches)), np.diff(np.asarray(onsets16))], axis=1)


def overlap() -> None:
    from music_decoder.compose.engines.imitation import ImitationEngine

    class Counted(ImitationEngine):
        """The engine, counting the rows of each ``_draw``."""

        def __init__(self) -> None:
            super().__init__()
            self.draws: list[int] = []

        def _draw(self, grid, rngs):
            self.draws.append(len(rngs))
            return super()._draw(grid, rngs)

    songs = []
    with (ROOT / "data" / "songs_train.jsonl").open() as fh:
        for line in fh:
            notes = json.loads(line)["notes"]
            songs.append(moves([n[0] for n in notes], [n[2] for n in notes]))
    rows = []
    for spec in contract.pieces():
        engine = Counted()
        request = guitar_request(spec)
        engine.check(request)
        seeds = [spec.seed * 1000 + k for k in range(TUNES_PER_PIECE)]
        melodies = engine.write(request, seeds)
        seed_songs = list(engine.last_seed_songs)
        # one _draw of every seed: last_seed_songs[i] is melody i's seed song
        assert engine.draws == [len(seeds)], engine.draws
        assert len(seed_songs) == len(melodies) == len(seeds)
        tempo = spec.piece.tempo_bpm
        for k, melody in enumerate(melodies):
            mine = moves([round(n.start_s * tempo / 15) for n in melody], [n.pitch for n in melody])
            own, other = songs[seed_songs[k]], songs[seed_songs[(k + 1) % len(melodies)]]
            rows.append(
                {
                    "piece": spec.index,
                    "k": k,
                    "notes": len(melody),
                    "seed_song": seed_songs[k],
                    "melodic": longest_shared_run(mine, own),
                    "rhythm": longest_shared_run(mine[:, 1:], own[:, 1:]),
                    "baseline_song": seed_songs[(k + 1) % len(melodies)],
                    "baseline_melodic": longest_shared_run(mine, other),
                    "baseline_rhythm": longest_shared_run(mine[:, 1:], other[:, 1:]),
                }
            )

    def stats(key: str) -> dict:
        x = np.array([r[key] for r in rows])
        return {
            "median": float(np.median(x)),
            "max": int(x.max()),
            "min": int(x.min()),
            "share_6": float((x >= 6).mean()),
            "share_8": float((x >= 8).mean()),
            "share_10": float((x == 10).mean()),
            "share_11": float((x >= 11).mean()),
        }

    keys = ("melodic", "baseline_melodic", "rhythm", "baseline_rhythm")
    summary = {"melodies": len(rows), **{key: stats(key) for key in keys}}
    out = {"summary": summary, "rows": rows}
    (ROOT / "out" / "engine_check_overlap.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"overlap mode, imitation, {len(rows)} melodies (guitar request, bare engine)")
    print(f"{'longest run (notes)':28s} median  min  max  >=6    >=8    ==10   >=11")
    labels = {
        "melodic": "steps+gaps, own seed song",
        "baseline_melodic": "steps+gaps, another's song",
        "rhythm": "gaps only, own seed song",
        "baseline_rhythm": "gaps only, another's song",
    }
    for key in keys:
        st = summary[key]
        print(
            f"{labels[key]:28s} {st['median']:6.1f} {st['min']:4d} {st['max']:4d}"
            f" {st['share_6']:6.1%} {st['share_8']:6.1%} {st['share_10']:6.1%}"
            f" {st['share_11']:6.1%}"
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["research"]:
        research()
    elif sys.argv[1:] == ["guitar"]:
        guitar()
    elif sys.argv[1:] == ["overlap"]:
        overlap()
    else:
        raise SystemExit(__doc__)
