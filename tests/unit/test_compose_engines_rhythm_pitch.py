"""The rhythm-pitch engine: a rhythm model, then a pitch model, on the shipped weights.

What every new engine promises is tested in ``test_compose_engines_contract.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from music_decoder.compose.engines import rhythm_pitch as rp
from music_decoder.compose.engines.grid import N_PITCH
from music_decoder.compose.engines.rhythm_pitch import RhythmPitchEngine
from music_decoder.errors import CompositionError
from tests.engine_helpers import REQ, REQ_MINOR, SEEDS, wide


def test_a_tie_for_the_last_note_goes_to_the_lower_pitch():
    row = np.zeros(N_PITCH, dtype=bool)
    row[[2, 14, 26]] = True
    assert rp.cadence_index(row, 8) == 2
    assert rp.cadence_index(row, 9) == 14
    assert rp.cadence_index(row, 31) == 26


def test_the_guitar_limit_does_not_change_the_rhythm():
    seeds = list(range(20))
    starts = [
        [tuple(n.start_s for n in m) for m in RhythmPitchEngine().write(r, seeds)]
        for r in (REQ_MINOR, wide(REQ_MINOR))
    ]
    assert starts[0] == starts[1]


def test_masked_pitches_get_no_chance_and_an_underflow_shares_the_allowed_evenly():
    allowed = torch.zeros(N_PITCH, dtype=torch.bool)
    allowed[[3, 5, 9]] = True
    logits = torch.stack([torch.linspace(-2.0, 2.0, N_PITCH), torch.full((N_PITCH,), -np.inf)])
    p = rp.pitch_probs(logits, allowed)
    assert (p[:, ~allowed] == 0).all()
    torch.testing.assert_close(p.sum(-1), torch.ones(2))
    torch.testing.assert_close(p[1, allowed], torch.full((3,), 1 / 3))


def test_a_rhythm_short_of_seven_notes_fifty_times_is_an_error(monkeypatch):
    def sparse(model, cond, u):
        out = torch.zeros(cond.shape[:2], dtype=torch.long)
        out[:, :6] = 1
        return out

    monkeypatch.setattr(rp, "sample_rhythm", sparse)
    message = "melody_engine 'rhythm-pitch': no rhythm with 7 notes after 50 draws"
    with pytest.raises(CompositionError, match=re.escape(message)):
        RhythmPitchEngine().write(REQ, SEEDS)


def test_the_shipped_file_holds_the_meta_the_engine_runs_with():
    path: Path = rp.RHYTHM_PITCH_PATH
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"][0]))
    assert meta == {
        "d": 128,
        "heads": 4,
        "rhythm_layers": 4,
        "pitch_enc_layers": 2,
        "pitch_dec_layers": 4,
        "tempo_edges": [80, 95, 110, 125, 140],
        "max_dist": 16,
    }
