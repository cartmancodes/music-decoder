"""The diffusion engine: masked diffusion over the 8-bar grid, on the shipped weights.

What every new engine promises is tested in ``test_compose_engines_contract.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from music_decoder.compose.engines import diffusion
from music_decoder.compose.engines.diffusion import DiffusionEngine
from music_decoder.compose.engines.grid import N_PITCH, N_SLOTS, NO, make_grid
from tests.engine_helpers import REQ, REQ_MINOR, wide


def test_the_mask_does_not_change_the_chance_of_no_onset():
    net = diffusion.read_model(diffusion.DIFFUSION_PATH).net
    grid = make_grid(REQ, "diffusion")
    x = np.full((1, N_SLOTS), NO, dtype=np.int64)
    x[0, [0, 8, 16, 24]] = [12, 16, 19, 14]
    x[0, [3, 10, 25, 40, 56]] = diffusion.MASK
    every = np.ones((N_SLOTS, diffusion.N_CLASSES), dtype=bool)
    half = every.copy()
    half[:, 0:N_PITCH:2] = False  # every other pitch hidden in every slot
    cond = diffusion.grid_cond(grid, 1)
    p_every = diffusion.probabilities(net, x, cond, every, diffusion.TEMPERATURE)
    p_half = diffusion.probabilities(net, x, cond, half, diffusion.TEMPERATURE)
    np.testing.assert_allclose(p_half[..., NO], p_every[..., NO], rtol=0, atol=1e-12)
    np.testing.assert_allclose(p_half.sum(-1), 1.0, rtol=0, atol=1e-12)
    assert (p_half[..., 0:N_PITCH:2] == 0).all()


def _q(seed: int) -> np.ndarray:
    """One slot's class probabilities [33], none zero."""
    q = np.random.default_rng(seed).random(diffusion.N_CLASSES) + 0.01
    return q / q.sum()


def test_the_limit_with_nothing_hidden_keeps_the_probabilities():
    q = _q(1)
    out = diffusion.limit(q, np.ones(diffusion.N_CLASSES, dtype=bool))
    np.testing.assert_allclose(out, q, rtol=1e-12, atol=0)


def test_the_limit_without_no_onset_gives_the_pitches_everything():
    q = _q(2)
    allowed = np.ones(diffusion.N_CLASSES, dtype=bool)
    allowed[NO] = False
    out = diffusion.limit(q, allowed)
    assert out[NO] == 0
    np.testing.assert_allclose(out[:N_PITCH], q[:N_PITCH] / q[:N_PITCH].sum(), rtol=1e-12)


def test_the_limit_shares_evenly_when_the_allowed_pitches_have_no_chance():
    q = np.zeros(diffusion.N_CLASSES)
    q[[0, 1]] = 0.3  # all the pitch chance on pitches the mask hides
    q[NO] = 0.4
    allowed = np.zeros(diffusion.N_CLASSES, dtype=bool)
    allowed[[5, 9, 20, NO]] = True
    out = diffusion.limit(q, allowed)
    assert out[NO] == 0.4
    np.testing.assert_allclose(out[[5, 9, 20]], 0.2, rtol=1e-12)
    assert out[~allowed].sum() == 0


def test_the_guitar_limit_does_not_thin_the_melody():
    # A coarse guard that the mask does not thin the rhythm; the exact rule is in limit's tests.
    seeds = list(range(50))
    notes = [
        np.mean([len(m) for m in DiffusionEngine().write(r, seeds)])
        for r in (REQ_MINOR, wide(REQ_MINOR))
    ]
    assert abs(notes[0] - notes[1]) <= 1.5, notes


def test_the_shipped_file_holds_the_meta_the_engine_runs_with():
    path: Path = diffusion.DIFFUSION_PATH
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"][0]))
    assert meta == {
        "d": 128,
        "layers": 4,
        "heads": 4,
        "ff": 512,
        "tempo_edges": [85, 95, 105, 115, 125, 135, 150],
        "temperature": 0.95,
    }
