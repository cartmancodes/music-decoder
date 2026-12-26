"""Train the melody-track picker from the Lakh files whose melody track is known (spec 5.2).

    python scripts/train_melody_picker.py [--root ROOT] [--n N] [--seed S] [--jobs N] [--out FILE]

Truth files are the files of the outcomes.jsonl rows whose song's latest outcome is kept,
duplicate, same-tune, unquantised or gates:..., the files where convert found the melody track
by its name or by the lyrics; --n takes a sample of N of them, seeded by --seed (default 0).
Each file is read once (--jobs worker processes, default 1) for its candidates' track features
(corpus.melody_pick.track_features), the index of the track midi_song.pick_melody returns and
the signal that found it; a file that is short, not 4/4 throughout or has no melody track now
is left out. Gradient boosting (scikit-learn, random_state 0) learns "is the melody track",
one row per candidate. For the picker's rule (corpus.melody_pick.decision) the script prints and
records in the model's card the files answered and answered right in a 5-fold check by file on
the name-truth files (at least 5 needed, else exit 1), and the same on the lyric-truth files for
a model fitted on the name-truth files alone. It then fits on all truth files, checks that the
exported trees give scikit-learn's probabilities on every row (else exit 1, no file) and writes
the model (default ROOT/models/melody_picker.json) whole. --root defaults to
~/.music-decoder/datasets/lakh/.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import random
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import sklearn  # type: ignore[import-untyped]
from sklearn.ensemble import GradientBoostingClassifier  # type: ignore[import-untyped]
from sklearn.model_selection import GroupKFold  # type: ignore[import-untyped]

from music_decoder.corpus import melody_pick, midi_song
from music_decoder.corpus.lakh import DEFAULT_ROOT, layout
from music_decoder.corpus.melody_pick import Tree, TreeModel, decision, track_features
from music_decoder.corpus.midi_song import F64, I64, MidiRejected

TRUTH_OUTCOMES = frozenset({"kept", "duplicate", "same-tune", "unquantised"})
TRUTH_PREFIX = "gates:"
FOLDS = 5
MAX_EXPORT_ERROR = 1e-9
SEED = 0
CHUNK = 16  # files handed to a worker process at a time
MODEL_FILE = "melody_picker.json"


@dataclasses.dataclass(frozen=True, eq=False)
class FileRows:
    """One truth file: its candidates' ``features`` (one row each), the index ``truth`` of its
    melody track among them, the ``signal`` that found it and the candidates' programs and
    names."""

    features: F64
    truth: int
    signal: str
    programs: list[int]
    names: list[str]


@dataclasses.dataclass(frozen=True)
class Tally:
    """Of ``files`` files, those :func:`decision` answers, those it answers right and those
    whose most probable candidate is the melody track."""

    answered: int
    right: int
    files: int
    top1: int

    def card(self) -> dict[str, int]:
        return {"answered": self.answered, "right": self.right, "files": self.files}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """The object rows of a JSON-lines file; a line cut short by a killed process is skipped."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def truth_files(outcomes: Path) -> list[str]:
    """The ``file`` of each song whose latest row has a truth outcome (``TRUTH_OUTCOMES`` or one
    starting with ``TRUTH_PREFIX``), in the order of those latest rows."""
    latest: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(outcomes):
        if "song_id" in row and "outcome" in row:
            sid = str(row["song_id"])
            latest.pop(sid, None)  # a later row moves the song to its place
            latest[sid] = row
    return [
        row["file"]
        for row in latest.values()
        if isinstance(row.get("file"), str)
        and (str(row["outcome"]) in TRUTH_OUTCOMES or str(row["outcome"]).startswith(TRUTH_PREFIX))
    ]


def file_rows(path: Path) -> FileRows | None:
    """The rows of one file; ``None`` when it is unreadable, short, not 4/4 throughout or has no
    melody track that ``pick_melody`` finds."""
    try:
        pm = midi_song._parse(path)
        end_s, beats, _ = midi_song._timing(pm)
        if end_s < midi_song.MIN_SECONDS or len(beats) < 2:
            return None
        if any(ts.numerator != 4 or ts.denominator != 4 for ts in pm.time_signature_changes):
            return None
        melody, signal = midi_song.pick_melody(pm)
    except MidiRejected:
        return None
    found = midi_song.candidates(pm)
    return FileRows(
        features=track_features(pm, found),
        truth=next(i for i, inst in enumerate(found) if inst is melody),
        signal=signal,
        programs=[inst.program for inst in found],
        names=[inst.name or "" for inst in found],
    )


def export(fitted: GradientBoostingClassifier, card: Mapping[str, Any]) -> TreeModel:
    """The numpy model of a fitted binary classifier, carrying ``card``."""
    rate = float(fitted.learning_rate)
    estimators = list(fitted.estimators_[:, 0])
    trees = tuple(
        Tree(
            feature=np.asarray(est.tree_.feature, dtype=np.int64),
            threshold=np.asarray(est.tree_.threshold, dtype=np.float64),
            left=np.asarray(est.tree_.children_left, dtype=np.int64),
            right=np.asarray(est.tree_.children_right, dtype=np.int64),
            value=np.asarray(est.tree_.value[:, 0, 0], dtype=np.float64),
        )
        for est in estimators
    )
    x0 = np.zeros((1, fitted.n_features_in_), dtype=np.float64)
    leaves = sum(float(est.predict(x0)[0]) for est in estimators)
    init = float(np.ravel(fitted.decision_function(x0))[0]) - rate * leaves
    return TreeModel(init, rate, trees, dict(card))


def _matrix(files: Sequence[FileRows]) -> tuple[F64, I64, I64]:
    """Rows, targets (1 for the melody track) and groups (the file's index) of ``files``."""
    x = np.concatenate([f.features for f in files])
    y = np.concatenate([np.arange(len(f.programs)) == f.truth for f in files]).astype(np.int64)
    groups = np.repeat(np.arange(len(files)), [len(f.programs) for f in files])
    return x, y, groups


def _per_file(files: Sequence[FileRows], p: F64) -> list[F64]:
    return np.split(p, np.cumsum([len(f.programs) for f in files])[:-1])


def _fit(files: Sequence[FileRows]) -> GradientBoostingClassifier:
    x, y, _ = _matrix(files)
    return GradientBoostingClassifier(random_state=SEED).fit(x, y)


def _probabilities(fitted: GradientBoostingClassifier, files: Sequence[FileRows]) -> list[F64]:
    x, _, _ = _matrix(files)
    return _per_file(files, fitted.predict_proba(x)[:, 1])


def _cross_validated(files: Sequence[FileRows]) -> list[F64]:
    """Each file's probabilities from the model of the ``FOLDS``-fold split (by file) that
    left it out."""
    x, y, groups = _matrix(files)
    p = np.zeros(len(y), dtype=np.float64)
    for train, test in GroupKFold(FOLDS).split(x, y, groups):
        fitted = GradientBoostingClassifier(random_state=SEED).fit(x[train], y[train])
        p[test] = fitted.predict_proba(x[test])[:, 1]
    return _per_file(files, p)


def _tally(files: Sequence[FileRows], probabilities: Sequence[F64]) -> Tally:
    answered = right = top1 = 0
    for f, p in zip(files, probabilities, strict=True):
        best = decision(p, f.features[:, 0].tolist(), f.programs, f.names)
        answered += best is not None
        right += best is not None and best == f.truth
        top1 += int(np.argmax(p)) == f.truth
    return Tally(answered, right, len(files), top1)


def _all_rows(paths: Sequence[Path], jobs: int) -> list[FileRows | None]:
    """``file_rows`` of each path, in order: here with one job, else in ``jobs`` processes."""
    if jobs == 1:
        return [file_rows(path) for path in paths]
    with ProcessPoolExecutor(jobs) as executor:
        return list(executor.map(file_rows, paths, chunksize=CHUNK))


def _share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "-"


def _sentence(t: Tally) -> str:
    return (
        f"{t.answered} of {t.files} files answered ({_share(t.answered, t.files)}),"
        f" {t.right} of them right ({_share(t.right, t.answered)})"
    )


def _write_whole(path: Path, d: Mapping[str, Any]) -> None:
    """Write ``d`` as JSON to ``path`` through a temporary file, so ``path`` is never partial."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(d) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--n", type=_at_least_one, help="train on a sample of this many truth files")
    ap.add_argument("--seed", type=int, default=SEED, help="seed of the --n sample (default 0)")
    ap.add_argument(
        "--jobs",
        type=_at_least_one,
        default=1,
        help="worker processes that read the files (default 1)",
    )
    ap.add_argument("--out", type=Path, help=f"the model file (default ROOT/models/{MODEL_FILE})")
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
    out: Path = args.out.expanduser() if args.out else lay.models / MODEL_FILE
    if not lay.outcomes.exists():
        print(f"error: no {lay.outcomes}: run lakh_corpus.py convert first", file=sys.stderr)
        return 1
    rels = truth_files(lay.outcomes)
    if args.n is not None and args.n < len(rels):
        chosen = set(random.Random(args.seed).sample(range(len(rels)), args.n))
        rels = [rel for i, rel in enumerate(rels) if i in chosen]
    files = [f for f in _all_rows([lay.raw / rel for rel in rels], args.jobs) if f is not None]
    named = [f for f in files if f.signal == "name"]
    lyric = [f for f in files if f.signal == "lyrics"]
    if len(named) < FOLDS:
        print(
            f"error: {len(named)} name-truth files; the {FOLDS}-fold check needs at least {FOLDS}",
            file=sys.stderr,
        )
        return 1

    name_cv = _tally(named, _cross_validated(named))
    name_model = _fit(named)
    lyric_tally = _tally(lyric, _probabilities(name_model, lyric)) if lyric else None
    final = _fit(files) if lyric else name_model
    x, _, _ = _matrix(files)
    card = {
        "date": datetime.date.today().isoformat(),
        "sklearn": sklearn.__version__,
        "files": {"name": len(named), "lyrics": len(lyric)},
        "rows": len(x),
        "rule": {
            "min_probability": melody_pick.MIN_PROBABILITY,
            "min_margin": melody_pick.MIN_MARGIN,
            "min_mean_pitch": melody_pick.MIN_MEAN_PITCH,
        },
        "name_truth_5fold": name_cv.card(),
        "lyric_truth": None if lyric_tally is None else lyric_tally.card(),
        "top1_5fold": name_cv.top1 / name_cv.files,
    }
    model = export(final, card)
    error = float(np.abs(model.probabilities(x) - final.predict_proba(x)[:, 1]).max())
    if error >= MAX_EXPORT_ERROR:
        print(
            f"error: the exported trees differ from scikit-learn by {error:.3g}"
            f" (at most {MAX_EXPORT_ERROR:g} allowed); no model written",
            file=sys.stderr,
        )
        return 1
    _write_whole(out, model.to_dict())

    print(
        f"name truth, {FOLDS}-fold by file: {_sentence(name_cv)};"
        f" the most probable track is the melody in {_share(name_cv.top1, name_cv.files)}"
    )
    if lyric_tally is None:
        print("lyric truth: no files")
    else:
        print(f"lyric truth, model fitted on the name truth only: {_sentence(lyric_tally)}")
    print(
        f"wrote {out}: {len(model.trees)} trees fitted on {len(x)} tracks of {len(files)} files"
        f" (largest difference from scikit-learn {error:.2g})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
