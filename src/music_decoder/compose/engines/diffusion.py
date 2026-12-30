"""The ``diffusion`` engine: masked (absorbing-state) diffusion over the 8-bar grid.

Ported from ``spikes/melody_algos/masked_diffusion`` (spec 6.5). Each of the 64
eighth slots is one of 33 classes, 32 relative pitches or "no onset"; the
network also reads MASK. A melody starts with slots 0..56 MASK and 57..63 "no
onset" and is written one slot per step in a random order at temperature 0.95.
The grid's mask limits pitch, not rhythm: a slot's chance of "no onset" is the
network's, and its allowed pitches share the rest (slot 56 must sound, so its
allowed pitches share all of it). The weights ship in ``diffusion.npz`` and
load on the first draw.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from music_decoder.compose.engines.grid import (
    LAST,
    N_PITCH,
    N_SLOTS,
    NO,
    Grid,
    GridEngine,
    limited_threads,
)
from music_decoder.compose.phrase_tokens import QUALITIES
from music_decoder.errors import CompositionError

MASK = N_PITCH + 1  # input-only token 33
N_CLASSES = N_PITCH + 1  # 32 pitches and "no onset"
TEMPO_EDGES = (85, 95, 105, 115, 125, 135, 150)  # 8 tempo buckets
SIZE = {"d": 128, "layers": 4, "heads": 4, "ff": 512, "drop": 0.0}
TEMPERATURE = 0.95

DIFFUSION_PATH = Path(__file__).resolve().parent.parent / "data" / "engines" / "diffusion.npz"
WEIGHT_PREFIX = "w."


def tempo_bucket(tempo: float) -> int:
    """The tempo's bucket, 0..7, by TEMPO_EDGES (an edge opens the next bucket)."""
    return int(np.searchsorted(np.asarray(TEMPO_EDGES), np.asarray(tempo), side="right"))


class Block(nn.Module):
    """One pre-norm transformer layer: attention over all 64 slots, then a feed-forward."""

    def __init__(self, d: int, heads: int, ff: int, drop: float) -> None:
        super().__init__()
        self.heads, self.p = heads, drop
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, t, d)))
        x = x + self.drop(self.ff(self.n2(x)))
        return x


class Net(nn.Module):
    """Bidirectional transformer: tokens [B, 64] and conditions in, class logits [B, 64, 33] out."""

    slot_i: torch.Tensor  # [64] slot in bar, a non-persistent buffer
    bar_i: torch.Tensor  # [64] bar number, a non-persistent buffer

    def __init__(
        self, d: int = 128, layers: int = 4, heads: int = 4, ff: int = 512, drop: float = 0.1
    ) -> None:
        super().__init__()
        self.tok = nn.Embedding(N_CLASSES + 1, d)
        self.root, self.quality = nn.Embedding(12, d), nn.Embedding(len(QUALITIES), d)
        self.slot, self.bar = nn.Embedding(8, d), nn.Embedding(8, d)
        self.mode, self.tempo = nn.Embedding(2, d), nn.Embedding(len(TEMPO_EDGES) + 1, d)
        self.n_in, self.n_out = nn.LayerNorm(d), nn.LayerNorm(d)
        self.blocks = nn.ModuleList(Block(d, heads, ff, drop) for _ in range(layers))
        self.head = nn.Linear(d, N_CLASSES)
        self.drop = nn.Dropout(drop)
        pos = torch.arange(N_SLOTS)
        self.register_buffer("slot_i", pos % 8, persistent=False)
        self.register_buffer("bar_i", pos // 8, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        root: torch.Tensor,
        quality: torch.Tensor,
        mode: torch.Tensor,
        tempo: torch.Tensor,
    ) -> torch.Tensor:
        h: torch.Tensor = self.tok(x) + self.root(root) + self.quality(quality)
        h = h + (self.slot(self.slot_i) + self.bar(self.bar_i))[None]
        h = h + (self.mode(mode) + self.tempo(tempo))[:, None]
        h = self.drop(self.n_in(h))
        for block in self.blocks:
            h = block(h)
        logits: torch.Tensor = self.head(self.n_out(h))
        return logits


@dataclass(frozen=True, eq=False)
class DiffusionModel:
    """The network, in eval mode, and the temperature it samples at."""

    net: Net
    temperature: float


def read_model(path: Path) -> DiffusionModel:
    """The network of the weights file at ``path``; CompositionError names the path on failure."""
    if not path.is_file():
        raise CompositionError(f"melody engine data not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"][0]))
            state = {
                k[len(WEIGHT_PREFIX) :]: torch.from_numpy(np.asarray(z[k], dtype=np.float32))
                for k in z.files
                if k.startswith(WEIGHT_PREFIX)
            }
        if tuple(meta["tempo_edges"]) != TEMPO_EDGES:
            raise ValueError(f"tempo_edges {meta['tempo_edges']}, expected {list(TEMPO_EDGES)}")
        net = Net(meta["d"], meta["layers"], meta["heads"], meta["ff"], drop=0.0)
        net.load_state_dict(state, strict=True)
        net.eval()
        temperature = float(meta["temperature"])
    except Exception as exc:
        raise CompositionError(f"melody engine data not readable: {path} ({exc})") from exc
    return DiffusionModel(net=net, temperature=temperature)


_cached_model = cache(read_model)


@torch.no_grad()
def probabilities(
    net: Net,
    x: npt.NDArray[np.int64],
    cond: dict[str, torch.Tensor],
    allowed: npt.NDArray[np.bool_],
    temp: float,
) -> npt.NDArray[np.float64]:
    """[B, 64, 33]: the network's class probabilities at temperature ``temp``,
    limited to ``allowed`` by :func:`limit`."""
    logits = net(torch.from_numpy(x), cond["root"], cond["quality"], cond["mode"], cond["tempo"])
    scaled: npt.NDArray[np.float64] = logits.double().numpy() / temp
    scaled -= scaled.max(-1, keepdims=True)
    p = np.exp(scaled)
    return limit(p / p.sum(-1, keepdims=True), allowed)


def limit(q: npt.NDArray[np.float64], allowed: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
    """``q`` [..., 33] limited to ``allowed`` (broadcast to it) in pitch, not in rhythm.

    Where "no onset" is allowed it keeps its probability and the allowed
    pitches share the rest in proportion to theirs; where it is not, the
    allowed pitches share all of it. Allowed pitches whose probabilities sum
    to 0 share equally. Every slot is taken to allow some pitch (the grid
    guarantees it)."""
    allowed = np.broadcast_to(allowed, q.shape)
    pitch_ok, no_ok = allowed[..., :N_PITCH], allowed[..., NO]
    pitches = np.where(pitch_ok, q[..., :N_PITCH], 0.0)
    total = pitches.sum(-1, keepdims=True)
    uniform = pitch_ok / np.maximum(pitch_ok.sum(-1, keepdims=True), 1)
    share = np.where(total > 0, pitches / np.where(total > 0, total, 1.0), uniform)
    no = np.where(no_ok, q[..., NO], 0.0)
    out = np.empty_like(q)
    out[..., :N_PITCH] = share * (1.0 - no)[..., None]
    out[..., NO] = no
    return out


def draw(
    p: npt.NDArray[np.float64], u: npt.NDArray[np.float64], allowed: npt.NDArray[np.bool_]
) -> npt.NDArray[np.int64]:
    """One class per slot from ``p`` [B, 64, 33] by the uniform numbers ``u`` [B, 64]."""
    cand = (p.cumsum(-1) <= u[..., None]).sum(-1)
    top = N_CLASSES - 1 - np.argmax(np.broadcast_to(allowed, p.shape)[..., ::-1], -1)
    out: npt.NDArray[np.int64] = np.minimum(cand, top).astype(np.int64)
    return out


def sample(
    net: Net,
    cond: dict[str, torch.Tensor],
    x0: npt.NDArray[np.int64],
    allowed: npt.NDArray[np.bool_],
    rngs: Sequence[np.random.Generator],
    temp: float,
) -> npt.NDArray[np.int64]:
    """Fill the MASK slots of ``x0`` [B, 64] (the same slots in every row), one
    slot per step in a random order per row; row b draws from ``rngs[b]``.

    ``allowed`` [64, 33] switches classes off per slot."""
    x = x0.copy()
    free = x0[0] == MASK
    assert ((x0 == MASK) == free).all()
    pos = np.flatnonzero(free)
    rows = np.arange(len(x))[:, None]
    perms = np.stack([rng.permutation(pos) for rng in rngs])
    for done in range(len(pos)):
        p = probabilities(net, x, cond, allowed, temp)
        cand = draw(p, np.stack([rng.random(N_SLOTS) for rng in rngs]), allowed)
        pick = perms[:, done : done + 1]
        x[rows, pick] = cand[rows, pick]
    return x


def cadence_start(grid: Grid, n: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """``n`` rows of MASK with the last bar's rhythm clamped (slot 56 must be an
    onset, 57..63 hold it), and per slot the classes allowed (see
    :func:`limit`): the grid's mask and "no onset", which slot 56 may not take."""
    x0 = np.full((n, N_SLOTS), MASK, np.int64)
    x0[:, LAST + 1 :] = NO
    allowed = np.zeros((N_SLOTS, N_CLASSES), bool)
    allowed[:, :N_PITCH] = grid.mask
    allowed[:, NO] = True
    allowed[LAST, NO] = False
    return x0, allowed


def grid_cond(grid: Grid, n: int) -> dict[str, torch.Tensor]:
    """The network's conditions for ``n`` rows over ``grid``."""
    return {
        "root": torch.from_numpy(np.tile(grid.root, (n, 1))).long(),
        "quality": torch.from_numpy(np.tile(grid.quality, (n, 1))).long(),
        "mode": torch.full((n,), grid.mode),
        "tempo": torch.full((n,), tempo_bucket(grid.tempo_bpm)),
    }


class DiffusionEngine(GridEngine):
    """Masked diffusion over the grid; the weights load on the first draw."""

    name = "diffusion"

    def __init__(self) -> None:
        self._model: DiffusionModel | None = None

    def _draw(self, grid: Grid, rngs: Sequence[np.random.Generator]) -> npt.NDArray[np.int64]:
        if self._model is None:
            self._model = _cached_model(DIFFUSION_PATH)
        x0, allowed = cadence_start(grid, len(rngs))
        with limited_threads():
            return sample(
                self._model.net,
                grid_cond(grid, len(rngs)),
                x0,
                allowed,
                rngs,
                self._model.temperature,
            )
