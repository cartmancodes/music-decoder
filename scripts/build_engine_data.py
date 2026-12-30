"""Build the melody engines' shipped data from the research export and models.

    PYTHONPATH=src python scripts/build_engine_data.py {grid,copy,diffusion,all}

writes, under ``src/music_decoder/compose/data/engines/``:

``grid.npz``
    ``rel_hist`` float64 [2, 32]: per mode (0 major, 1 minor), the share of the
    training passages' onsets at each pitch relative to the anchor (-12..19).
``copy_runs.npz``
    ``mult`` uint64 [20], odd, and ``keys``: the sorted distinct uint32 keys of
    every 11-note run (intervals, then onset gaps in sixteenths) of the
    training songs.
``diffusion.npz``
    the masked-diffusion network's state dict as float32 under ``w.<name>``,
    and ``meta``, one JSON string: its size, tempo edges and temperature.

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


TARGETS = {"grid": build_grid, "copy": build_copy, "diffusion": build_diffusion}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", choices=[*TARGETS, "all"])
    target = parser.parse_args().target
    for name, build in TARGETS.items():
        if target in (name, "all"):
            build()


if __name__ == "__main__":
    main()
