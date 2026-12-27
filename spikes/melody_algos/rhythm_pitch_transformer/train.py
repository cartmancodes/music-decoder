"""Train the rhythm model and the pitch model of the two-stage melody transformer (CMT design),
then choose the sampler of each stage on the validation passages.

    python spikes/melody_algos/rhythm_pitch_transformer/train.py
        [--only rhythm|pitch|sampler] [--minutes-rhythm 5] [--minutes-pitch 12.5] [--out DIR]

Writes rhythm.pt, pitch.pt, train_log.json and sampler.json to
~/.music-decoder/research/melody-algos/models/rhythm_pitch_transformer/. The training loops are
time-boxed (the budget includes the validation passes); the best validation checkpoint is kept.
This module also holds what generate.py shares: the features, the models and the samplers.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract, data  # noqa: E402

ALGO = "rhythm_pitch_transformer"
MODELS = contract.ROOT / "models" / ALGO
N_SLOTS, BAR = 64, contract.SLOTS_PER_BAR
N_PITCH = contract.REL_HI - contract.REL_LO + 1  # 32 relative pitches, index 0 = REL_LO
NO_PITCH, BOS_PITCH = N_PITCH, N_PITCH + 1  # pitch-stream tokens for "no onset" and "start"
TEMPO_EDGES = (80, 95, 110, 125, 140)  # six tempo buckets
NO_ROOT, NO_QUALITY = 12, len(contract.QUALITIES)  # "no further chord in this passage"
MAX_DIST = 16  # slots to the next chord change, capped; 0 = no change ahead
D, HEADS, DROPOUT = 128, 4, 0.05
RHYTHM_LAYERS, PITCH_ENC_LAYERS, PITCH_DEC_LAYERS = 4, 2, 4
SAMPLERS = ("temp1.0", "temp0.9", "typical0.9")
LN2 = math.log(2.0)


# ---------------------------------------------------------------- features


def conditioning(root: np.ndarray, quality: np.ndarray, mode: np.ndarray, tempo: np.ndarray) -> np.ndarray:
    """[N, 64, 7] uint8: root, quality, next chord's root and quality, slots to the change, mode,
    tempo bucket. ``root``/``quality`` are [N, 64]; ``mode``/``tempo`` are [N]."""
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
    cols = [root, quality, nroot, nqual, dist, np.asarray(mode)[:, None] * ones, bucket[:, None] * ones]
    return np.stack(cols, axis=-1).astype(np.uint8)


def window_arrays(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cond [N,64,7], onset [N,64] 0/1, tok [N,64] pitch index or NO_PITCH) of the passages."""
    w = data.windows(split)
    cond = conditioning(w["root"], w["quality"], w["mode"], w["tempo"])
    onset = w["pitch"] != data.NO_ONSET
    tok = np.where(onset, w["pitch"].astype(np.int64) - contract.REL_LO, NO_PITCH)
    return cond, onset.astype(np.uint8), tok.astype(np.uint8)


# ---------------------------------------------------------------- models


class Block(nn.Module):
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
        return x + self.drop(self.mlp(self.n2(x)))


class CondEmbed(nn.Module):
    """Sum of the embeddings of a slot's known context: chord, next chord, position, mode, tempo."""

    SIZES = (12, len(contract.QUALITIES), NO_ROOT + 1, NO_QUALITY + 1, MAX_DIST + 1, 2, len(TEMPO_EDGES) + 1)

    def __init__(self) -> None:
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(n, D) for n in self.SIZES)
        self.pos, self.bar = nn.Embedding(BAR, D), nn.Embedding(N_SLOTS // BAR, D)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        slots = torch.arange(cond.shape[1], device=cond.device)
        x = self.pos(slots % BAR) + self.bar(slots // BAR)
        for i, emb in enumerate(self.embs):
            x = x + emb(cond[..., i])
        return x


def causal_mask(t: int, device) -> torch.Tensor:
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
        return self.head(self.norm(x)).squeeze(-1)  # onset logit per slot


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
        return self.enc_norm(x)

    def decode(self, enc: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
        t = tok.shape[1]
        prev = torch.cat([torch.full_like(tok[:, :1], BOS_PITCH), tok[:, :-1]], dim=1)
        # the last sounded pitch before each slot (NO_PITCH before the first note)
        idx = torch.where(prev < N_PITCH, torch.arange(t, device=tok.device), -1).cummax(dim=1).values
        last = torch.where(idx >= 0, prev.gather(1, idx.clamp(min=0)), NO_PITCH)
        x = enc + self.prev(prev) + self.last(last)
        mask = causal_mask(t, x.device)
        for block in self.dec:
            x = block(x, mask)
        return self.head(self.norm(x))  # [B, 64, 32] pitch logits

    def forward(self, cond: torch.Tensor, onset: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(cond, onset), tok)


def rhythm_bits(model: RhythmModel, cond, onset) -> torch.Tensor:
    """Per passage: bits per slot of ``onset`` under the rhythm model."""
    return F.binary_cross_entropy_with_logits(model(cond, onset), onset.float(), reduction="none").mean(1) / LN2


def pitch_bits(model: PitchModel, cond, onset, tok) -> tuple[torch.Tensor, torch.Tensor]:
    """(total bits over the notes, number of notes) of ``tok`` under the pitch model."""
    logits = model(cond, onset, tok)
    target = tok.clamp(max=N_PITCH - 1)
    nll = F.cross_entropy(logits.transpose(1, 2), target, reduction="none") * (tok < N_PITCH)
    return nll.sum() / LN2, (tok < N_PITCH).sum()


def load_models(folder: Path = MODELS, device: str = "cpu") -> tuple[RhythmModel, PitchModel]:
    rhythm, pitch = RhythmModel(), PitchModel()
    rhythm.load_state_dict(torch.load(folder / "rhythm.pt", map_location="cpu"))
    pitch.load_state_dict(torch.load(folder / "pitch.pt", map_location="cpu"))
    return rhythm.to(device).eval(), pitch.to(device).eval()


# ---------------------------------------------------------------- samplers


def sampler_probs(logits: torch.Tensor, sampler: str) -> torch.Tensor:
    """The distribution [B, V] a sampler draws from: plain temperature, or locally typical
    sampling (Meister et al. 2022) keeping the tokens whose information content is nearest the
    distribution's entropy until they hold the given mass."""
    if sampler.startswith("temp"):
        return F.softmax(logits / float(sampler[4:]), dim=-1)
    mass = float(sampler[len("typical") :])
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    entropy = -(p * logp.clamp(min=-1e9)).nan_to_num(0.0).sum(-1, keepdim=True)
    order = ((-logp) - entropy).abs().argsort(dim=-1)
    sorted_p = p.gather(-1, order)
    keep = (sorted_p.cumsum(-1) - sorted_p) < mass
    kept = torch.zeros_like(p).scatter(-1, order, sorted_p * keep)
    return kept / kept.sum(-1, keepdim=True)


def draw(p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Inverse-CDF draw from each row of ``p`` with the uniform numbers ``u``."""
    c = p.cpu().double().cumsum(-1)  # on the CPU: MPS has no float64
    c = c / c[:, -1:]
    idx = (c < u.cpu().double().clamp(min=1e-12)[:, None]).sum(-1).clamp(max=p.shape[-1] - 1)
    return idx.to(p.device)


@torch.no_grad()
def sample_rhythm(model: RhythmModel, cond, u, sampler: str, n_slots: int = N_SLOTS) -> torch.Tensor:
    """Onsets [B, 64] drawn slot by slot for the first ``n_slots`` slots (zeros after)."""
    onset = torch.zeros(cond.shape[:2], dtype=torch.long, device=cond.device)
    for t in range(n_slots):
        logit = model(cond[:, : t + 1], onset[:, : t + 1])[:, t]  # causal: the prefix is enough
        p = sampler_probs(torch.stack([torch.zeros_like(logit), logit], dim=-1), sampler)
        onset[:, t] = draw(p, u[:, t])
    return onset


@torch.no_grad()
def sample_pitch(
    model: PitchModel, cond, onset, u, sampler: str, n_slots: int = N_SLOTS, window: tuple[int, int] | None = None
) -> torch.Tensor:
    """Pitch tokens [B, 64] drawn at the onsets of the first ``n_slots`` slots; the encoder sees
    the whole rhythm. ``window`` (lowest, highest pitch relative to the anchor) removes the
    pitches outside it before the sampler is applied."""
    enc = model.encode(cond, onset)
    tok = torch.full_like(onset, NO_PITCH)
    grid = torch.arange(N_PITCH, device=onset.device)[None, :] + contract.REL_LO
    for t in range(n_slots):
        here = onset[:, t] == 1
        if not bool(here.any()):
            continue
        logits = model.decode(enc[:, : t + 1], tok[:, : t + 1])[:, t]
        if window is not None:
            logits = logits.masked_fill((grid < window[0]) | (grid > window[1]), float("-inf"))
        choice = draw(sampler_probs(logits, sampler), u[:, t])
        tok[:, t] = torch.where(here, choice, NO_PITCH)
    return tok


# ---------------------------------------------------------------- training


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train_model(name: str, minutes: float, device: str, out: Path) -> dict:
    """Train one model for ``minutes`` of wall time (validation passes included); save the
    checkpoint with the lowest validation loss. Returns the log."""
    torch.manual_seed(0)
    model = (RhythmModel() if name == "rhythm" else PitchModel()).to(device)
    tr = [torch.from_numpy(a).to(device) for a in window_arrays("train")]
    va = [torch.from_numpy(a).to(device) for a in window_arrays("valid")]

    def loss_of(batch) -> tuple[torch.Tensor, torch.Tensor]:  # (total bits, units)
        cond, onset, tok = (a.long() for a in batch)
        if name == "rhythm":
            bits = rhythm_bits(model, cond, onset)
            return bits.sum() * N_SLOTS, torch.tensor(bits.numel() * N_SLOTS, device=device)
        return pitch_bits(model, cond, onset, tok)

    @torch.no_grad()
    def validate() -> float:
        model.eval()
        total, units = 0.0, 0
        for i in range(0, va[0].shape[0], 1024):
            bits, n = loss_of([a[i : i + 1024] for a in va])
            total, units = total + float(bits), units + int(n)
        model.train()
        return total / units

    peak, batch, every = 1e-3, 256, 200
    opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.05, betas=(0.9, 0.98))
    gen = torch.Generator().manual_seed(0)
    n, budget = tr[0].shape[0], minutes * 60.0
    log = {"model": name, "params": sum(p.numel() for p in model.parameters()), "evals": []}
    best, best_state, step, running, start = float("inf"), None, 0, [], time.time()
    model.train()
    done = False
    while not done:
        perm = torch.randperm(n, generator=gen).to(device)
        for i in range(0, n - batch + 1, batch):
            frac = (time.time() - start) / budget
            if frac >= 1.0:
                done = True
                break
            lr = peak * (frac / 0.02 if frac < 0.02 else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            for group in opt.param_groups:
                group["lr"] = lr
            idx = perm[i : i + batch]
            bits, units = loss_of([a[idx] for a in tr])
            loss = bits / units
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            running.append(loss.detach())
            if step % every == 0:
                valid = validate()
                train = float(torch.stack(running).mean())
                running = []
                if valid < best:
                    best = valid
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                row = {"step": step, "epoch": round(step * batch / n, 2), "seconds": round(time.time() - start, 1),
                       "train_bits": round(train, 4), "valid_bits": round(valid, 4)}  # fmt: skip
                log["evals"].append(row)
                print(name, row, flush=True)
    valid = validate()
    if valid < best:
        best, best_state = valid, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    log.update(steps=step, seconds=round(time.time() - start, 1), final_valid_bits=round(valid, 4),
               best_valid_bits=round(best, 4), device=device)  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / f"{name}.pt")
    print(name, "done", {k: v for k, v in log.items() if k != "evals"}, flush=True)
    return log


@torch.no_grad()
def choose_samplers(device: str, out: Path, n: int = 512) -> dict:
    """For each stage and sampler: the mean negative log-likelihood, under the model itself, of
    samples drawn on validation passages' chords, against that of the real passages (Bjare et
    al. 2023). The sampler whose samples sit closest to the real passages is chosen per stage."""
    start = time.time()
    rhythm, pitch = load_models(out, device)
    cond, onset, tok = window_arrays("valid")
    pick = np.random.default_rng(0).permutation(cond.shape[0])[:n]
    cond, onset, tok = (torch.from_numpy(a[pick]).long().to(device) for a in (cond, onset, tok))
    u = torch.from_numpy(np.random.default_rng(1).random((2, n, N_SLOTS))).float().to(device)
    real_r = float(rhythm_bits(rhythm, cond, onset).mean())
    bits, notes = pitch_bits(pitch, cond, onset, tok)
    real_p = float(bits / notes)
    table = {"passages": n, "real": {"rhythm_bits_per_slot": real_r, "pitch_bits_per_note": real_p}}
    for s in SAMPLERS:
        drawn = sample_rhythm(rhythm, cond, u[0], s)
        r = float(rhythm_bits(rhythm, cond, drawn).mean())
        drawn_tok = sample_pitch(pitch, cond, onset, u[1], s)  # pitches on the real rhythms
        bits, notes = pitch_bits(pitch, cond, onset, drawn_tok)
        table[s] = {"rhythm_bits_per_slot": r, "pitch_bits_per_note": float(bits / notes),
                    "onsets_per_passage": float(drawn.sum(1).float().mean())}  # fmt: skip
        print("sampler", s, table[s], flush=True)
    table["real"]["onsets_per_passage"] = float(onset.sum(1).float().mean())
    choice = {
        "rhythm": min(SAMPLERS, key=lambda s: abs(table[s]["rhythm_bits_per_slot"] - real_r)),
        "pitch": min(SAMPLERS, key=lambda s: abs(table[s]["pitch_bits_per_note"] - real_p)),
    }
    # the chosen pair end to end: sampled rhythm, then pitches on it
    drawn = sample_rhythm(rhythm, cond, u[0], choice["rhythm"])
    drawn_tok = sample_pitch(pitch, cond, drawn, u[1], choice["pitch"])
    bits, notes = pitch_bits(pitch, cond, drawn, drawn_tok)
    table["chosen_pipeline_pitch_bits_per_note"] = float(bits / notes)
    result = {**choice, "table": table, "seconds": round(time.time() - start, 1)}
    (out / "sampler.json").write_text(json.dumps(result, indent=1))
    print("real", table["real"], "\nchosen", choice, "pipeline pitch bits/note",
          table["chosen_pipeline_pitch_bits_per_note"], flush=True)  # fmt: skip
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("rhythm", "pitch", "sampler"))
    ap.add_argument("--minutes-rhythm", type=float, default=5.0)
    ap.add_argument("--minutes-pitch", type=float, default=12.5)
    ap.add_argument("--device", default=pick_device())
    ap.add_argument("--out", type=Path, default=MODELS)
    args = ap.parse_args()
    torch.set_num_threads(4)
    began = time.time()
    logs = {}
    if args.only in (None, "rhythm"):
        logs["rhythm"] = train_model("rhythm", args.minutes_rhythm, args.device, args.out)
    if args.only in (None, "pitch"):
        logs["pitch"] = train_model("pitch", args.minutes_pitch, args.device, args.out)
    if logs:
        log_file = args.out / "train_log.json"
        old = json.loads(log_file.read_text()) if log_file.exists() and args.only else {}
        log_file.write_text(json.dumps({**old, **logs}, indent=1))
    if args.only in (None, "sampler"):
        choose_samplers(args.device, args.out)
    print("train.py wall seconds", round(time.time() - began, 1), flush=True)
