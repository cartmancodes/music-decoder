"""Build the melody engines' shipped data from the research export and models.

    PYTHONPATH=src python scripts/build_engine_data.py TARGET

with TARGET one of grid, copy, imitation, diffusion, rhythm-pitch or all,

writes, under ``src/music_decoder/compose/data/engines/``:

``grid.npz``
    ``rel_hist`` float64 [2, 32]: per mode (0 major, 1 minor), the share of the
    training passages' onsets at each pitch relative to the anchor (-12..19).
``copy_runs.npz``
    ``mult`` uint64 [20], odd, and ``keys``: the sorted distinct uint32 keys of
    every 11-note run (intervals, then onset gaps in sixteenths) of the
    training songs.
``imitation.npz``
    the research count tables (``models/structure_imitation/stats.npz``) under
    their names, and the library of seed structures, one row per usable
    training passage in the order of ``windows_train.npz``: ``lib_window``
    int32 (the passage's row there), ``lib_mode`` int8, ``lib_song`` int32,
    ``lib_onset`` bool [M, 56] (the seven sung bars), ``lib_dir`` int8 [M, 56]
    (the direction of the move into each onset, 0 where there is none) and
    ``lib_change`` bool [M, 56] (the chord differs from the slot before). No
    pitch and no chord of any passage.
``diffusion.npz``
    the masked-diffusion network's state dict as float32 under ``w.<name>``,
    and ``meta``, one JSON string: its size, tempo edges and temperature.
``rhythm_pitch.npz``
    the rhythm and pitch networks' state dicts as float32 under ``rhythm.<name>``
    and ``pitch.<name>``, and ``meta``, one JSON string: their sizes, tempo
    edges and the cap on the slots to the next chord change.

This is the only code that reads ``~/.music-decoder/research/``; it reads, never
writes, there.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

from music_decoder.compose.engines.grid import GRID_PATH, N_PITCH, REL_HI, REL_LO

RESEARCH = Path.home() / ".music-decoder/research/melody-algos"
DATA = RESEARCH / "data"
OUT = GRID_PATH.parent
NO_ONSET = -128  # the export's value of a slot with no onset
MULT_SEED = 11


def _report(path: Path, extra: str = "") -> None:
    print(f"{path}: {path.stat().st_size:,} bytes{extra}")


def build_grid() -> None:
    with np.load(DATA / "windows_train.npz", allow_pickle=False) as z:
        pitch, mode = np.asarray(z["pitch"], dtype=np.int64), np.asarray(z["mode"], dtype=np.int64)
    hist = np.zeros((2, N_PITCH), dtype=np.float64)
    for m in (0, 1):
        rows = pitch[mode == m]
        onsets = rows[rows != NO_ONSET]
        assert REL_LO <= onsets.min() and onsets.max() <= REL_HI
        counts = np.bincount(onsets - REL_LO, minlength=N_PITCH).astype(np.float64)
        hist[m] = counts / counts.sum()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(GRID_PATH, rel_hist=hist)
    _report(GRID_PATH)


def _smaller_npz(path: Path, **arrays: np.ndarray) -> None:
    """Write ``arrays`` compressed or not, whichever file is smaller."""
    plain, packed = io.BytesIO(), io.BytesIO()
    np.savez(plain, **arrays)
    np.savez_compressed(packed, **arrays)
    best = min(plain, packed, key=lambda b: b.getbuffer().nbytes)
    path.write_bytes(best.getvalue())
    print(
        f"  ({'compressed' if best is packed else 'uncompressed'}: "
        f"{plain.getbuffer().nbytes:,} plain, {packed.getbuffer().nbytes:,} compressed)"
    )


def build_copy() -> None:
    from music_decoder.compose.engines.copyguard import COPY_PATH, RUN, run_keys

    rng = np.random.default_rng(MULT_SEED)
    width = 2 * (RUN - 1)  # a run's intervals, then its onset gaps
    mult = rng.integers(1, 2**62, size=width, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    parts = []
    with (DATA / "songs_train.jsonl").open() as fh:
        for line in fh:
            if not line.strip():
                continue
            notes = json.loads(line)["notes"]
            parts.append(run_keys([n[0] for n in notes], [n[2] for n in notes], mult))
    keys = np.unique(np.concatenate(parts))
    OUT.mkdir(parents=True, exist_ok=True)
    _smaller_npz(COPY_PATH, mult=mult, keys=keys)
    _report(COPY_PATH, f", {len(keys):,} keys from {len(parts):,} songs")


def build_imitation() -> None:
    from music_decoder.compose.engines.imitation import (
        IMITATION_PATH,
        STATS_SHAPES,
        SUNG,
        read_data,
        structure_of,
        usable,
    )

    source = RESEARCH / "models/structure_imitation/stats.npz"
    with np.load(source, allow_pickle=False) as z:
        stats = {k: np.asarray(z[k]) for k in z.files}
    assert sorted(stats) == sorted(STATS_SHAPES), sorted(stats)
    with np.load(DATA / "windows_train.npz", allow_pickle=False) as z:
        pitch = np.asarray(z["pitch"][:, :SUNG], dtype=np.int64)
        root, quality = z["root"][:, :SUNG], z["quality"][:, :SUNG]
        mode, song = z["mode"], z["song"]
    onset = pitch != NO_ONSET
    dirs = np.zeros(onset.shape, dtype=np.int8)
    for i in range(len(pitch)):
        slots = np.flatnonzero(onset[i])
        dirs[i, slots[1:]] = np.sign(np.diff(pitch[i, slots]))
    change = np.zeros(onset.shape, dtype=bool)
    change[:, 1:] = (root[:, 1:] != root[:, :-1]) | (quality[:, 1:] != quality[:, :-1])
    keep = np.array([usable(structure_of(onset[i], dirs[i])) for i in range(len(pitch))])
    rows = np.flatnonzero(keep)
    OUT.mkdir(parents=True, exist_ok=True)
    _smaller_npz(
        IMITATION_PATH,
        **stats,
        lib_window=rows.astype(np.int32),
        lib_mode=mode[rows].astype(np.int8),
        lib_song=song[rows].astype(np.int32),
        lib_onset=onset[rows],
        lib_dir=dirs[rows],
        lib_change=change[rows],
    )
    read_data(IMITATION_PATH)
    _report(IMITATION_PATH, f", {len(rows):,} usable passages of {len(pitch):,}")


def build_diffusion() -> None:
    import torch

    from music_decoder.compose.engines.diffusion import (
        DIFFUSION_PATH,
        SIZE,
        TEMPERATURE,
        TEMPO_EDGES,
        WEIGHT_PREFIX,
        read_model,
    )

    source = RESEARCH / "models/masked_diffusion/model.pt"
    state = torch.load(source, map_location="cpu", weights_only=True)
    meta = {k: SIZE[k] for k in ("d", "layers", "heads", "ff")}
    meta |= {"tempo_edges": list(TEMPO_EDGES), "temperature": TEMPERATURE}
    arrays = {WEIGHT_PREFIX + k: v.numpy().astype(np.float32) for k, v in state.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    _smaller_npz(DIFFUSION_PATH, meta=np.array([json.dumps(meta)]), **arrays)
    loaded = read_model(DIFFUSION_PATH).net.state_dict()
    assert loaded.keys() == state.keys(), sorted(set(loaded) ^ set(state))
    for k, v in state.items():
        assert torch.equal(loaded[k], v), k
    _report(DIFFUSION_PATH, f", {len(state)} tensors equal to {source.name}'s")


def build_rhythm_pitch() -> None:
    import torch

    from music_decoder.compose.engines.rhythm_pitch import (
        META,
        PREFIXES,
        RHYTHM_PITCH_PATH,
        read_models,
    )

    folder = RESEARCH / "models/rhythm_pitch_transformer"
    states = {
        prefix: torch.load(folder / f"{prefix}.pt", map_location="cpu", weights_only=True)
        for prefix in PREFIXES
    }
    arrays = {
        f"{prefix}.{k}": v.numpy().astype(np.float32)
        for prefix, state in states.items()
        for k, v in state.items()
    }
    OUT.mkdir(parents=True, exist_ok=True)
    _smaller_npz(RHYTHM_PITCH_PATH, meta=np.array([json.dumps(META)]), **arrays)
    models = read_models(RHYTHM_PITCH_PATH)
    for prefix, net in (("rhythm", models.rhythm), ("pitch", models.pitch)):
        loaded, state = net.state_dict(), states[prefix]
        assert loaded.keys() == state.keys(), sorted(set(loaded) ^ set(state))
        for k, v in state.items():
            assert torch.equal(loaded[k], v), f"{prefix}.{k}"
    counts = " and ".join(f"{len(states[p])} {p}.pt" for p in PREFIXES)
    _report(RHYTHM_PITCH_PATH, f", tensors equal to {counts}'s")


TARGETS = {
    "grid": build_grid,
    "copy": build_copy,
    "imitation": build_imitation,
    "diffusion": build_diffusion,
    "rhythm-pitch": build_rhythm_pitch,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", choices=[*TARGETS, "all"])
    target = parser.parse_args().target
    for name, build in TARGETS.items():
        if target in (name, "all"):
            build()


if __name__ == "__main__":
    main()
