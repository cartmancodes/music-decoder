"""The ``rhythm-pitch`` engine: a rhythm model writes where notes start, then a
pitch model writes the pitches with the whole rhythm known (the CMT design).

Ported from ``spikes/melody_algos/rhythm_pitch_transformer`` (spec 6.5). Both
models read each slot's context: the chord, the next different chord and the
slots until it, the slot in its bar, the bar, the mode and a tempo bucket. The
rhythm model is causal over the onset bits of slots 0..55; a rhythm with fewer
than 7 onsets is drawn again from the same generator, and slot 56 is an onset.
The pitch model's encoder reads that whole rhythm and its causal decoder draws
a pitch at each onset of slots 0..55, from the pitches the grid's mask allows
in that slot. The last note is the pitch of mask row 56 nearest the note before
it. Both stages sample at temperature 1.0 by inverse CDF on one uniform number
per slot. The weights ship in ``rhythm_pitch.npz`` and load on the first draw.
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
    SLOTS_PER_BAR,
    Grid,
    GridEngine,
    limited_threads,
)
from music_decoder.compose.phrase_tokens import QUALITIES
from music_decoder.errors import CompositionError

NO_PITCH, BOS_PITCH = NO, N_PITCH + 1  # pitch-stream tokens for "no onset" and "start"
TEMPO_EDGES = (80, 95, 110, 125, 140)  # six tempo buckets
NO_ROOT, NO_QUALITY = 12, len(QUALITIES)  # "no further chord in this passage"
MAX_DIST = 16  # slots to the next chord change, capped; 0 = no change ahead
D, HEADS, DROPOUT = 128, 4, 0.05
RHYTHM_LAYERS, PITCH_ENC_LAYERS, PITCH_DEC_LAYERS = 4, 2, 4
MIN_ONSETS = 7  # drawn onsets needed before the last note
MAX_RHYTHM_DRAWS = 50

META = {
    "d": D,
    "heads": HEADS,
    "rhythm_layers": RHYTHM_LAYERS,
    "pitch_enc_layers": PITCH_ENC_LAYERS,
    "pitch_dec_layers": PITCH_DEC_LAYERS,
    "tempo_edges": list(TEMPO_EDGES),
    "max_dist": MAX_DIST,
}

RHYTHM_PITCH_PATH = Path(__file__).resolve().parent.parent / "data" / "engines" / "rhythm_pitch.npz"
PREFIXES = ("rhythm", "pitch")  # the weights of each model are under "<prefix>.<name>"


def conditioning(
    root: npt.NDArray[np.int64],
    quality: npt.NDArray[np.int64],
    mode: npt.NDArray[np.int64],
    tempo: npt.NDArray[np.float64],
) -> npt.NDArray[np.uint8]:
    """[N, 64, 7]: root, quality, next chord's root and quality, slots to the
    change, mode, tempo bucket. ``root``/``quality`` are [N, 64]; ``mode``/``tempo`` [N]."""
    root, quality = root.astype(np.int64), quality.astype(np.int64)
    n = root.shape[0]
    nroot = np.full((n, N_SLOTS), NO_ROOT)
    nqual = np.full((n, N_SLOTS), NO_QUALITY)
    dist = np.zeros((n, N_SLOTS), dtype=np.int64)
    for t in range(N_SLOTS - 2, -1, -1):
        change = (root[:, t + 1] != root[:, t]) | (quality[:, t + 1] != quality[:, t])
        nroot[:, t] = np.where(change, root[:, t + 1], nroot[:, t + 1])
        nqual[:, t] = np.where(change, quality[:, t + 1], nqual[:, t + 1])
        ahead = np.where(dist[:, t + 1] > 0, np.minimum(dist[:, t + 1] + 1, MAX_DIST), 0)
        dist[:, t] = np.where(change, 1, ahead)
    bucket = np.searchsorted(np.array(TEMPO_EDGES), np.asarray(tempo), side="right")
    ones = np.ones((1, N_SLOTS), dtype=np.int64)
    cols = [root, quality, nroot, nqual, dist]
    cols += [np.asarray(mode)[:, None] * ones, bucket[:, None] * ones]
    out: npt.NDArray[np.uint8] = np.stack(cols, axis=-1).astype(np.uint8)
    return out


def grid_cond(grid: Grid, n: int) -> torch.Tensor:
    """The models' context [n, 64, 7] for ``n`` rows over ``grid``."""
    cond = conditioning(
        np.tile(grid.root, (n, 1)),
        np.tile(grid.quality, (n, 1)),
        np.full(n, grid.mode, dtype=np.int64),
        np.full(n, grid.tempo_bpm, dtype=np.float64),
    )
    return torch.from_numpy(cond).long()


class Block(nn.Module):
    """One pre-norm transformer layer; ``mask`` None attends to every slot."""

    def __init__(self) -> None:
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        b, t, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4)
        p = DROPOUT if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, t, D)))
        out: torch.Tensor = x + self.drop(self.mlp(self.n2(x)))
        return out


class CondEmbed(nn.Module):
    """Sum of the embeddings of a slot's known context: chord, next chord, position, mode, tempo."""

    SIZES = (12, len(QUALITIES), NO_ROOT + 1, NO_QUALITY + 1, MAX_DIST + 1, 2, len(TEMPO_EDGES) + 1)

    def __init__(self) -> None:
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(n, D) for n in self.SIZES)
        self.pos = nn.Embedding(SLOTS_PER_BAR, D)
        self.bar = nn.Embedding(N_SLOTS // SLOTS_PER_BAR, D)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        slots = torch.arange(cond.shape[1], device=cond.device)
        x: torch.Tensor = self.pos(slots % SLOTS_PER_BAR) + self.bar(slots // SLOTS_PER_BAR)
        for i, emb in enumerate(self.embs):
            x = x + emb(cond[..., i])
        return x


def causal_mask(t: int, device: torch.device) -> torch.Tensor:
    """[t, t]: slot i attends to slots 0..i."""
    return torch.ones(t, t, dtype=torch.bool, device=device).tril()


class RhythmModel(nn.Module):
    """Causal: P(onset at slot t | onsets before t, the slot's context up to t)."""

    def __init__(self) -> None:
        super().__init__()
        self.cond, self.prev = CondEmbed(), nn.Embedding(3, D)  # no onset, onset, start
        self.blocks = nn.ModuleList(Block() for _ in range(RHYTHM_LAYERS))
        self.norm, self.head = nn.LayerNorm(D), nn.Linear(D, 1)

    def forward(self, cond: torch.Tensor, onset: torch.Tensor) -> torch.Tensor:
        prev = torch.cat([torch.full_like(onset[:, :1], 2), onset[:, :-1]], dim=1)
        x = self.cond(cond) + self.prev(prev)
        mask = causal_mask(x.shape[1], x.device)
        for block in self.blocks:
            x = block(x, mask)
        logit: torch.Tensor = self.head(self.norm(x)).squeeze(-1)  # onset logit per slot
        return logit


class PitchModel(nn.Module):
    """A bidirectional encoder reads the whole rhythm and the chords; a causal decoder predicts
    the pitch at each slot from the encoder's output there and the pitches before it."""

    def __init__(self) -> None:
        super().__init__()
        self.cond, self.onset = CondEmbed(), nn.Embedding(2, D)
        self.enc = nn.ModuleList(Block() for _ in range(PITCH_ENC_LAYERS))
        self.enc_norm = nn.LayerNorm(D)
        self.prev, self.last = nn.Embedding(N_PITCH + 2, D), nn.Embedding(N_PITCH + 1, D)
        self.dec = nn.ModuleList(Block() for _ in range(PITCH_DEC_LAYERS))
        self.norm, self.head = nn.LayerNorm(D), nn.Linear(D, N_PITCH)

    def encode(self, cond: torch.Tensor, onset: torch.Tensor) -> torch.Tensor:
        x = self.cond(cond) + self.onset(onset)
        for block in self.enc:
            x = block(x, None)
        out: torch.Tensor = self.enc_norm(x)
        return out

    def decode(self, enc: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
        t = tok.shape[1]
        prev = torch.cat([torch.full_like(tok[:, :1], BOS_PITCH), tok[:, :-1]], dim=1)
        # the last sounded pitch before each slot (NO_PITCH before the first note)
        slots = torch.arange(t, device=tok.device)
        idx = torch.where(prev < N_PITCH, slots, -1).cummax(dim=1).values
        last = torch.where(idx >= 0, prev.gather(1, idx.clamp(min=0)), NO_PITCH)
        x = enc + self.prev(prev) + self.last(last)
        mask = causal_mask(t, x.device)
        for block in self.dec:
            x = block(x, mask)
        logits: torch.Tensor = self.head(self.norm(x))  # [B, 64, 32] pitch logits
        return logits

    def forward(self, cond: torch.Tensor, onset: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(cond, onset), tok)


def draw(p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Inverse-CDF draw from each row of ``p`` [B, V] with the uniform numbers ``u`` [B]."""
    c = p.double().cumsum(-1)
    c = c / c[:, -1:]
    return (c < u.double().clamp(min=1e-12)[:, None]).sum(-1).clamp(max=p.shape[-1] - 1)


def pitch_probs(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """[B, 32]: the softmax of ``logits`` over the pitches ``allowed`` [32] (the
    others get minus infinity); a row whose allowed pitches all underflow to 0
    shares evenly over them."""
    p = F.softmax(logits.masked_fill(~allowed, float("-inf")), dim=-1)
    even = allowed.to(p.dtype) / allowed.sum()
    return torch.where(p.sum(-1, keepdim=True) > 0, p, even)


@torch.no_grad()
def sample_rhythm(model: RhythmModel, cond: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Onsets [B, 64] drawn slot by slot for slots 0..55 (zeros after), at temperature 1.0."""
    onset = torch.zeros(cond.shape[:2], dtype=torch.long, device=cond.device)
    for t in range(LAST):
        logit = model(cond[:, : t + 1], onset[:, : t + 1])[:, t]  # causal: the prefix is enough
        p = F.softmax(torch.stack([torch.zeros_like(logit), logit], dim=-1), dim=-1)
        onset[:, t] = draw(p, u[:, t])
    return onset


@torch.no_grad()
def sample_pitch(
    model: PitchModel,
    cond: torch.Tensor,
    onset: torch.Tensor,
    u: torch.Tensor,
    allowed: torch.Tensor,
) -> torch.Tensor:
    """Pitch tokens [B, 64] drawn at the onsets of slots 0..55, at temperature
    1.0 over the pitches ``allowed`` [64, 32] in each slot; the encoder sees
    the whole rhythm."""
    enc = model.encode(cond, onset)
    tok = torch.full_like(onset, NO_PITCH)
    for t in range(LAST):
        here = onset[:, t] == 1
        if not bool(here.any()):
            continue
        logits = model.decode(enc[:, : t + 1], tok[:, : t + 1])[:, t]
        choice = draw(pitch_probs(logits, allowed[t]), u[:, t])
        tok[:, t] = torch.where(here, choice, NO_PITCH)
    return tok


def draw_rhythms(
    rhythm: RhythmModel, cond: torch.Tensor, rngs: Sequence[np.random.Generator]
) -> torch.Tensor:
    """Onsets [n, 64]: slots 0..55 sampled and an onset on slot 56. A rhythm
    with fewer than MIN_ONSETS onsets is drawn again from the same generator."""
    onset = torch.zeros(cond.shape[:2], dtype=torch.long)
    pending = list(range(len(rngs)))
    for _ in range(MAX_RHYTHM_DRAWS):
        if not pending:
            break
        u = torch.from_numpy(np.stack([rngs[i].random(LAST) for i in pending]))
        drawn = sample_rhythm(rhythm, cond[pending], u)
        onset[pending] = drawn
        pending = [i for i, row in zip(pending, drawn, strict=True) if int(row.sum()) < MIN_ONSETS]
    if pending:
        raise CompositionError(
            f"melody_engine 'rhythm-pitch': no rhythm with {MIN_ONSETS} notes "
            f"after {MAX_RHYTHM_DRAWS} draws"
        )
    onset[:, LAST] = 1
    return onset


def cadence_index(row: npt.NDArray[np.bool_], prev: int) -> int:
    """The allowed pitch index of ``row`` [32] nearest ``prev``; ties go to the lower."""
    return min((int(j) for j in np.flatnonzero(row)), key=lambda j: (abs(j - prev), j))


@dataclass(frozen=True, eq=False)
class RhythmPitchModels:
    """The two networks, in eval mode."""

    rhythm: RhythmModel
    pitch: PitchModel


def read_models(path: Path) -> RhythmPitchModels:
    """The networks of the weights file at ``path``; CompositionError names the path on failure."""
    if not path.is_file():
        raise CompositionError(f"melody engine data not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"][0]))
            states = {
                prefix: {
                    k[len(prefix) + 1 :]: torch.from_numpy(np.asarray(z[k], dtype=np.float32))
                    for k in z.files
                    if k.startswith(prefix + ".")
                }
                for prefix in PREFIXES
            }
        if meta != META:
            raise ValueError(f"meta {meta}, expected {META}")
        rhythm, pitch = RhythmModel(), PitchModel()
        rhythm.load_state_dict(states["rhythm"], strict=True)
        pitch.load_state_dict(states["pitch"], strict=True)
        rhythm.eval()
        pitch.eval()
    except Exception as exc:
        raise CompositionError(f"melody engine data not readable: {path} ({exc})") from exc
    return RhythmPitchModels(rhythm=rhythm, pitch=pitch)


_cached_models = cache(read_models)


class RhythmPitchEngine(GridEngine):
    """The rhythm model, then the pitch model, over the grid; the weights load on the first draw."""

    name = "rhythm-pitch"

    def __init__(self) -> None:
        self._models: RhythmPitchModels | None = None

    def _draw(self, grid: Grid, rngs: Sequence[np.random.Generator]) -> npt.NDArray[np.int64]:
        if self._models is None:
            self._models = _cached_models(RHYTHM_PITCH_PATH)
        cond = grid_cond(grid, len(rngs))
        with limited_threads():
            onset = draw_rhythms(self._models.rhythm, cond, rngs)
            u = torch.from_numpy(np.stack([rng.random(LAST) for rng in rngs]))
            tok = sample_pitch(self._models.pitch, cond, onset, u, torch.from_numpy(grid.mask))
        rows: npt.NDArray[np.int64] = tok.numpy().astype(np.int64)
        for row in rows:
            prev = int(row[np.flatnonzero(row[:LAST] != NO)[-1]])
            row[LAST] = cadence_index(grid.mask[LAST], prev)
        return rows
