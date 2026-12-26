"""Picking the melody track of a file whose tracks name none (spec 5.1).

Each candidate of :func:`~music_decoder.corpus.midi_song.candidates` becomes a row of
``N_FEATURES`` track features (:func:`track_features`). A gradient-boosted tree ensemble, stored as
JSON and evaluated here with numpy alone (:class:`TreeModel`), gives each row the probability that
it is the melody. :func:`decision` takes the most probable candidate only when it is sure, clearly
ahead of the next and not a bass, low or accompaniment-named track; :class:`MelodyPicker` puts the
three together and :func:`load_picker` reads one from a file. :func:`first_song_picked` is
:func:`~music_decoder.corpus.midi_song.first_song` with the picker of a file, for worker processes.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi

from music_decoder.corpus.midi_song import F64, I64, FirstSong, first_song, monophony
from music_decoder.errors import MusicDecoderError

FEATURES_VERSION = 1
N_FEATURES = 25
MIN_PROBABILITY = 0.8
MIN_MARGIN = 0.7
MIN_MEAN_PITCH = 55.0
BASS_PROGRAMS = range(32, 40)
NOT_MELODY_NAME = re.compile(
    r"bass|drum|perc|kick|snare|hat|pad|string|chord|rhythm|comp|piano|guitar|gtr|organ|brass"
    r"|horn|harm|back|choir|arp",
    re.I,
)

_BIN_S = 4.0
_STEP = 2  # intervals of at most a whole tone are steps
_LEAP = 7  # intervals above a fifth are leaps
_EPS = 1e-9
_TREE_KEYS = ("feature", "threshold", "left", "right", "value")
_MODEL_KEYS = ("features_version", "init", "rate", "trees", "card")


class MelodyPickError(MusicDecoderError):
    """A picker model that cannot be used: missing, not JSON, or not a model of these features."""


def _rank(values: F64) -> F64:
    """Each value's rank among ``values`` (ties in order), scaled to 0..1."""
    order = values.argsort(kind="stable").argsort(kind="stable")
    return order.astype(np.float64) / max(len(values) - 1, 1)


def _own_features(inst: pretty_midi.Instrument, end_s: float) -> list[float]:
    """Features 0-2 and 5-16 and 19 of one track; 3, 4, 17, 18 are filled in by the caller."""
    notes = sorted(inst.notes, key=lambda n: (n.start, n.end))
    p = np.asarray([n.pitch for n in notes], dtype=np.float64)
    starts = np.asarray([n.start for n in notes], dtype=np.float64)
    durations = np.asarray([n.end - n.start for n in notes], dtype=np.float64)
    bins = np.zeros(int(end_s // _BIN_S) + 1, dtype=bool)
    bins[np.clip((starts // _BIN_S).astype(np.int64), 0, len(bins) - 1)] = True
    gaps = np.diff(starts)
    steps = np.abs(np.diff(p))
    has_steps = len(steps) > 0
    return [
        float(p.mean()),
        float(p.std()),
        float(p.max() - p.min()),
        0.0,
        0.0,
        float(bins.mean()),
        float(durations.sum()) / end_s,
        float(np.median(durations)),
        float(np.median(gaps)) if len(gaps) else 0.0,
        float(steps.mean()) if has_steps else 0.0,
        float(np.mean(steps == 0)) if has_steps else 0.0,
        float(np.mean(steps <= _STEP)) if has_steps else 0.0,
        float(np.mean(steps > _LEAP)) if has_steps else 0.0,
        monophony(inst.notes),
        float(len(np.unique(p))),
        float(np.mean([n.velocity for n in notes])),
        float(inst.program // 8),
        0.0,
        0.0,
        len(p) / end_s,
    ]


def track_features(pm: pretty_midi.PrettyMIDI, candidates: Sequence[pretty_midi.Instrument]) -> F64:
    """``(len(candidates), N_FEATURES)``: the track features of spec 5.1, one row per candidate.

    "Pitched" tracks are the file's non-drum tracks with at least one note; every candidate is
    one. Features 20-24 compare a candidate with the others, so a lone candidate has them all 0.
    """
    x = np.zeros((len(candidates), N_FEATURES), dtype=np.float64)
    if not candidates:
        return x
    end_s = max(float(pm.get_end_time()), _EPS)
    pitched = [inst for inst in pm.instruments if not inst.is_drum and inst.notes]
    all_pitches = np.asarray([n.pitch for inst in pitched for n in inst.notes], dtype=np.float64)
    track_means = np.asarray([np.mean([n.pitch for n in inst.notes]) for inst in pitched])
    for row, inst in enumerate(candidates):
        x[row, :20] = _own_features(inst, end_s)
        x[row, 3] = x[row, 0] - float(all_pitches.mean())
        x[row, 4] = len(inst.notes) / len(all_pitches)
        x[row, 17] = float(len(pitched))
        x[row, 18] = float(np.count_nonzero(track_means > x[row, 0]))
    for column, source in ((20, 0), (21, 4), (22, 5)):
        x[:, column] = _rank(x[:, source])
    x[:, 23] = x[:, 0].max() - x[:, 0]
    x[:, 24] = x[:, 5].max() - x[:, 5]
    return x


@dataclasses.dataclass(frozen=True, eq=False)
class Tree:
    """One regression tree as parallel node arrays; a node with ``left == -1`` is a leaf."""

    feature: I64
    threshold: F64
    left: I64
    right: I64
    value: F64

    def leaf(self, row: F64) -> float:
        """The value of the leaf ``row`` reaches from node 0, going left when
        ``row[feature] <= threshold``."""
        node = 0
        while self.left[node] != -1:
            go_left = row[self.feature[node]] <= self.threshold[node]
            node = int(self.left[node] if go_left else self.right[node])
        return float(self.value[node])


@dataclasses.dataclass(frozen=True)
class TreeModel:
    """A gradient-boosted tree ensemble: ``sigmoid(init + rate * sum of the trees' leaves)``.

    ``card`` is what the training script records about the model (files, accuracies,
    thresholds, scikit-learn version, date).
    """

    init: float
    rate: float
    trees: tuple[Tree, ...]
    card: Mapping[str, Any]

    def probabilities(self, x: F64) -> F64:
        """The probability of each row of ``x`` (rows of :func:`track_features`)."""
        scores = np.asarray(
            [self.init + self.rate * sum(tree.leaf(row) for tree in self.trees) for row in x],
            dtype=np.float64,
        )
        out: F64 = 1.0 / (1.0 + np.exp(-scores))
        return out

    def to_dict(self) -> dict[str, Any]:
        """The JSON form, ``features_version`` first."""
        return {
            "features_version": FEATURES_VERSION,
            "init": self.init,
            "rate": self.rate,
            "trees": [
                {key: getattr(tree, key).tolist() for key in _TREE_KEYS} for tree in self.trees
            ],
            "card": dict(self.card),
        }

    @classmethod
    def from_dict(cls, d: Any) -> TreeModel:
        """The model of :meth:`to_dict`'s form; raises :class:`MelodyPickError` for another
        ``features_version``, a missing key or nodes that do not make a tree."""
        if not isinstance(d, Mapping):
            raise MelodyPickError("a picker model is a JSON object")
        missing = [key for key in _MODEL_KEYS if key not in d]
        if missing:
            raise MelodyPickError(f"picker model lacks {', '.join(missing)}")
        if d["features_version"] != FEATURES_VERSION:
            raise MelodyPickError(
                f"picker model has features_version {d['features_version']!r},"
                f" not {FEATURES_VERSION}"
            )
        try:
            trees = tuple(_tree(t) for t in d["trees"])
            return cls(float(d["init"]), float(d["rate"]), trees, dict(d["card"]))
        except (TypeError, ValueError) as e:
            raise MelodyPickError(f"picker model is malformed: {e}") from e


def _tree(t: Any) -> Tree:
    if not isinstance(t, Mapping):
        raise TypeError("a tree is a JSON object")
    missing = [key for key in _TREE_KEYS if key not in t]
    if missing:
        raise MelodyPickError(f"picker tree lacks {', '.join(missing)}")
    tree = Tree(
        feature=np.asarray(t["feature"], dtype=np.int64),
        threshold=np.asarray(t["threshold"], dtype=np.float64),
        left=np.asarray(t["left"], dtype=np.int64),
        right=np.asarray(t["right"], dtype=np.int64),
        value=np.asarray(t["value"], dtype=np.float64),
    )
    arrays = [getattr(tree, key) for key in _TREE_KEYS]
    if any(a.ndim != 1 for a in arrays) or len({len(a) for a in arrays}) != 1 or not len(arrays[0]):
        raise ValueError("a tree's node arrays must be non-empty and of equal length")
    inner = tree.left != -1
    n = len(tree.left)
    children = np.concatenate([tree.left[inner], tree.right[inner]])
    features = tree.feature[inner]
    if np.any((children < 1) | (children >= n)) or np.any(
        (features < 0) | (features >= N_FEATURES)
    ):
        raise ValueError("a tree's split nodes must name a feature and two nodes of the tree")
    return tree


def decision(
    probabilities: F64,
    mean_pitches: Sequence[float],
    programs: Sequence[int],
    names: Sequence[str],
) -> int | None:
    """The index of the most probable candidate (the first on a tie), or ``None`` unless its
    probability is at least ``MIN_PROBABILITY``, it leads the next by at least ``MIN_MARGIN``
    (a lone candidate's margin is its probability), its program is not in ``BASS_PROGRAMS``,
    its mean pitch is at least ``MIN_MEAN_PITCH`` and its name does not match
    ``NOT_MELODY_NAME``. The runner-up never stands in for an excluded winner."""
    if len(probabilities) == 0:
        return None
    best = int(np.argmax(probabilities))
    top = float(probabilities[best])
    others = np.delete(probabilities, best)
    margin = top - float(others.max()) if len(others) else top
    sure = top >= MIN_PROBABILITY - _EPS and margin >= MIN_MARGIN - _EPS
    melodic = (
        programs[best] not in BASS_PROGRAMS
        and mean_pitches[best] >= MIN_MEAN_PITCH
        and not NOT_MELODY_NAME.search(names[best] or "")
    )
    return best if sure and melodic else None


class MelodyPicker:
    """Picks a file's melody track among its candidates with a :class:`TreeModel`."""

    def __init__(self, model: TreeModel) -> None:
        self.model = model

    def __call__(
        self, pm: pretty_midi.PrettyMIDI, candidates: Sequence[pretty_midi.Instrument]
    ) -> pretty_midi.Instrument | None:
        """The candidate :func:`decision` takes, else ``None`` (always for no candidates)."""
        if not candidates:
            return None
        x = track_features(pm, candidates)
        best = decision(
            self.model.probabilities(x),
            x[:, 0].tolist(),
            [inst.program for inst in candidates],
            [inst.name or "" for inst in candidates],
        )
        return None if best is None else candidates[best]


def load_picker(path: Path) -> MelodyPicker:
    """The picker of a model file; raises :class:`MelodyPickError` naming ``path`` when the file
    is missing, is not JSON or holds no usable model."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise MelodyPickError(f"{path}: cannot read the picker model ({e})") from e
    except ValueError as e:
        raise MelodyPickError(f"{path}: the picker model is not JSON ({e})") from e
    try:
        return MelodyPicker(TreeModel.from_dict(d))
    except MelodyPickError as e:
        raise MelodyPickError(f"{path}: {e}") from e


@functools.lru_cache(maxsize=4)
def _picker_of(path: Path) -> MelodyPicker:
    """:func:`load_picker` of ``path``, read once per process."""
    return load_picker(path)


def first_song_picked(picker: Path, raw: Path, song_id: str, files: Sequence[str]) -> FirstSong:
    """:func:`~music_decoder.corpus.midi_song.first_song` with the picker of the model file
    ``picker``, which each process reads once; a module function, so worker processes can be
    handed it."""
    return first_song(raw, song_id, files, _picker_of(picker))
