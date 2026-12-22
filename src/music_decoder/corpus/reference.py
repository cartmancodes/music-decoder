"""Reference evaluation: how well each note method finds the sung melody, measured on
Hooktheory sections whose melodies people transcribed against the YouTube recording.

``load_reference`` reads the Sheet Sage release's ``Hooktheory.json.gz`` and keeps a seeded
sample of clean 4/4 TEST sections. ``evaluate`` downloads and analyses each section's video
once (the analysis is kept under ``eval/analysis/`` so a rerun reuses it; the audio is not),
extracts the melody with every method and scores it with ``score``: the note F-measure on
onsets and pitch. It writes ``eval/report.json`` and, when the best method's mean F reaches
``MIN_F``, ``<data root>/method.json`` naming that method for the pipeline. It never touches
``songs/`` or the state store.
"""

from __future__ import annotations

import gzip
import json
import logging
import random
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any

import mir_eval
import numpy as np

from music_decoder.compose.tune_corpus import SIXTEENTHS_PER_BAR, Song
from music_decoder.corpus.analysis import Analysis, analyze, load_analysis, save_analysis
from music_decoder.corpus.download import Cookies, download, song_tmp
from music_decoder.corpus.extract import Grid, NoteMethod, build_grid, extract
from music_decoder.corpus.pipeline import MAX_GAP_S, MIN_GAP_S, Analyze, Download
from music_decoder.corpus.state import Layout
from music_decoder.ingest.youtube import BotBlocked

log = logging.getLogger(__name__)

SEED = 909
REQUIRED_TAGS = frozenset({"MELODY", "AUDIO_AVAILABLE", "REFINED_ALIGNMENT"})
EXCLUDED_TAGS = frozenset({"TEMPO_CHANGES", "METER_CHANGES", "KEY_CHANGES"})
BEATS_PER_BAR = 4
PITCH_TOLERANCE_CENTS = 50.0
SPAN_MARGIN_BEATS = 0.5  # estimates count from half a beat before the reference to half after
MIN_F = 0.5  # the best method is written to method.json only from this mean F up

Note = tuple[float, float, int]  # onset_s, offset_s, MIDI


@dataclass(frozen=True)
class RefSection:
    key: str  # the Hooktheory annotation id
    video_id: str
    notes_s: list[Note]  # in onset order
    beat_s: float  # seconds per beat over the refined alignment


def _open(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data: dict[str, Any] = json.load(f)
            return data
    data = json.loads(path.read_text(encoding="utf-8"))
    return data


def _eligible(entry: dict[str, Any]) -> bool:
    tags = set(entry.get("tags", ()))
    meters = entry["annotations"].get("meters") or []
    return (
        entry.get("split") == "TEST"
        and REQUIRED_TAGS <= tags
        and not tags & EXCLUDED_TAGS
        and bool(meters)
        and all(m["beats_per_bar"] == BEATS_PER_BAR for m in meters)
        and bool((entry.get("youtube") or {}).get("id"))
    )


def beats_to_seconds(beats: Any, align_beats: Sequence[float], align_times: Sequence[float]) -> Any:
    """Beat positions in seconds, linear between alignment points and extended past the ends
    along the first and last segments.
    """
    xb = np.asarray(align_beats, dtype=np.float64)
    xt = np.asarray(align_times, dtype=np.float64)
    b = np.asarray(beats, dtype=np.float64)
    out = np.interp(b, xb, xt)
    before, after = b < xb[0], b > xb[-1]
    out[before] = xt[0] + (b[before] - xb[0]) * (xt[1] - xt[0]) / (xb[1] - xb[0])
    out[after] = xt[-1] + (b[after] - xb[-1]) * (xt[-1] - xt[-2]) / (xb[-1] - xb[-2])
    return out


def _section(key: str, entry: dict[str, Any]) -> RefSection | None:
    refined = entry["alignment"]["refined"]
    points = sorted(dict(zip(refined["beats"], refined["times"], strict=True)).items())
    if len(points) < 2 or points[0][0] == points[-1][0]:
        return None
    align_beats = [float(b) for b, _ in points]
    align_times = [float(t) for _, t in points]
    melody = entry["annotations"]["melody"] or []
    onsets = beats_to_seconds([n["onset"] for n in melody], align_beats, align_times)
    offsets = beats_to_seconds([n["offset"] for n in melody], align_beats, align_times)
    notes = sorted(
        (float(on), float(off), 60 + 12 * int(n["octave"]) + int(n["pitch_class"]))
        for n, on, off in zip(melody, onsets, offsets, strict=True)
        if off > on
    )
    if not notes:
        return None
    beat_s = (align_times[-1] - align_times[0]) / (align_beats[-1] - align_beats[0])
    return RefSection(key=key, video_id=entry["youtube"]["id"], notes_s=notes, beat_s=beat_s)


def load_reference(path: Path, n: int, seed: int = SEED) -> list[RefSection]:
    """A seeded sample of ``n`` clean sections: TEST split, with melody, audio and a refined
    alignment, no tempo, meter or key change, 4 beats a bar, a YouTube id and at least one note.
    Beats become seconds by linear interpolation over the refined alignment; a note's MIDI
    pitch is ``60 + 12 * octave + pitch_class``.
    """
    data = _open(path)
    sections = [
        s
        for key in sorted(data)
        if _eligible(data[key]) and (s := _section(key, data[key])) is not None
    ]
    return random.Random(seed).sample(sections, min(n, len(sections)))


def _hz(midi: Iterable[float]) -> Any:
    return 440.0 * 2.0 ** ((np.asarray(list(midi), dtype=np.float64) - 69.0) / 12.0)


def _estimated_notes(est: Song, grid: Grid) -> list[Note]:
    """The song's notes in seconds, with notes that extraction cut at a bar line joined again."""
    joined: list[list[int]] = []  # [onset, end, pitch] in sixteenths
    for note in sorted(est.notes, key=lambda n: n.onset):
        end = note.onset + note.duration
        if (
            joined
            and note.onset % SIXTEENTHS_PER_BAR == 0
            and joined[-1][1] == note.onset
            and joined[-1][2] == note.pitch
        ):
            joined[-1][1] = end
        else:
            joined.append([note.onset, end, note.pitch])
    last = len(grid.times_s) - 1
    return [
        (float(grid.times_s[min(on, last)]), float(grid.times_s[min(end, last)]), pitch)
        for on, end, pitch in joined
        if min(on, last) < min(end, last)
    ]


def score(ref: RefSection, est: Song, grid: Grid) -> float:
    """Note F-measure of ``est`` against the reference section (``mir_eval`` onset matching:
    onsets within one sixteenth at the section's tempo, pitch within 50 cents, offsets
    ignored). Only estimated notes starting within half a beat of the reference's span count,
    so singing just outside the annotated section is no false positive. The reference is moved
    by the whole number of octaves that brings its median pitch nearest the estimate's.
    """
    margin = SPAN_MARGIN_BEATS * ref.beat_s
    lo = ref.notes_s[0][0] - margin
    hi = max(off for _, off, _ in ref.notes_s) + margin
    notes = [n for n in _estimated_notes(est, grid) if lo <= n[0] <= hi]
    if not notes:
        return 0.0
    ref_pitch = np.asarray([p for _, _, p in ref.notes_s], dtype=np.float64)
    est_pitch = np.asarray([p for _, _, p in notes], dtype=np.float64)
    octaves = round(float(np.median(est_pitch) - np.median(ref_pitch)) / 12.0)
    _, _, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        np.asarray([(on, off) for on, off, _ in ref.notes_s], dtype=np.float64),
        _hz(ref_pitch + 12 * octaves),
        np.asarray([(on, off) for on, off, _ in notes], dtype=np.float64),
        _hz(est_pitch),
        onset_tolerance=ref.beat_s / 4,
        pitch_tolerance=PITCH_TOLERANCE_CENTS,
        offset_ratio=None,
    )
    return float(f)


def _analysis(
    layout: Layout,
    video_id: str,
    *,
    cookies: Cookies | None,
    download: Download,
    analyze: Analyze,
    wait: Callable[[], None],
) -> Analysis:
    """The video's saved evaluation analysis, or a fresh one from a download into ``tmp/``."""
    path = layout.eval / "analysis" / f"{video_id}.npz"
    if path.exists():
        try:
            return load_analysis(path)
        except Exception as e:
            log.warning("%s: unreadable analysis, fetched again: %s", video_id, e)
            path.unlink()
    wait()
    with song_tmp(layout, video_id) as folder:
        wav = download(video_id, folder, cookies=cookies)
        a = analyze(wav, video_id, tmp_dir=folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_analysis(a, path)
    return a


def _row(section: RefSection, method: str, f: float | None, error: str | None) -> dict[str, Any]:
    return {
        "key": section.key,
        "video_id": section.video_id,
        "method": method,
        "f": f,
        "error": error,
    }


def evaluate(
    sections: Sequence[RefSection],
    layout: Layout,
    *,
    methods: Sequence[NoteMethod],
    cookies: Cookies | None = None,
    download: Download = download,
    analyze: Analyze = analyze,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Score every method on every section; returns ``{"date", "methods": {method: {"f",
    "n"}}, "method", "rows"}`` with one row per section and method, and writes it to
    ``eval/report.json``. A section whose video or extraction fails gets a row with the error
    and counts in no mean. ``BotBlocked`` stops the evaluation. ``"method"`` is the best
    method when its mean F is at least ``MIN_F``, and only then is it written to
    ``method.json``; else ``None``.
    """
    rng = rng or random.Random()
    downloads = 0

    def wait() -> None:
        nonlocal downloads
        if downloads:
            sleep(rng.uniform(MIN_GAP_S, MAX_GAP_S))
        downloads += 1

    by_video: dict[str, list[RefSection]] = {}
    for s in sections:
        by_video.setdefault(s.video_id, []).append(s)

    rows: list[dict[str, Any]] = []
    for video_id, group in by_video.items():
        try:
            a = _analysis(
                layout, video_id, cookies=cookies, download=download, analyze=analyze, wait=wait
            )
        except BotBlocked:
            raise
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
            log.warning("%s: %s", video_id, reason)
            rows += [_row(s, m, None, reason) for s in group for m in methods]
            continue
        for method in methods:
            try:
                song, grid = extract(a, method), build_grid(a, method=method)
            except Exception as e:
                reason = f"{type(e).__name__}: {e}"
                log.warning("%s: %s extraction failed: %s", video_id, method, reason)
                rows += [_row(s, method, None, reason) for s in group]
                continue
            rows += [_row(s, method, score(s, song, grid), None) for s in group]

    summary: dict[str, dict[str, Any]] = {}
    for method in methods:
        fs = [r["f"] for r in rows if r["method"] == method and r["f"] is not None]
        summary[method] = {"f": fmean(fs) if fs else None, "n": len(fs)}
    date = datetime.now(UTC).date().isoformat()
    scored = [(m, v) for m, v in summary.items() if v["f"] is not None]
    best, value = max(scored, key=lambda mv: mv[1]["f"]) if scored else (None, None)
    chosen = best if value is not None and value["f"] >= MIN_F else None
    out = {"date": date, "methods": summary, "method": chosen, "rows": rows}
    layout.eval.mkdir(parents=True, exist_ok=True)
    (layout.eval / "report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if chosen is not None and value is not None:
        record = {"method": chosen, "f": value["f"], "n": value["n"], "date": date}
        (layout.root / "method.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
    return out
