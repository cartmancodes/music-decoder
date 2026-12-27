"""Masked (absorbing-state) discrete diffusion over the 64 eighth slots: the network and its training.

    python spikes/melody_algos/masked_diffusion/train.py [--minutes 16] [--name model]

Each slot is one of 33 classes (32 relative pitches -12..19, or "no onset"); the network also reads
MASK. Training hides a uniformly drawn number of slots (1..64) of a real passage and asks for them back
(Coconet's orderless objective, which is the absorbing-state diffusion bound with a uniform mask rate).
The checkpoint kept is the one with the lowest loss on the validation passages.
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

MODELS = contract.ROOT / "models/masked_diffusion"
N_SLOTS = 64
N_PITCH = contract.REL_HI - contract.REL_LO + 1  # 32 relative pitches
NO = N_PITCH  # class 32: no onset in this slot
MASK = N_PITCH + 1  # input-only token 33
N_CLASSES = N_PITCH + 1
TEMPO_EDGES = (85, 95, 105, 115, 125, 135, 150)  # 8 tempo buckets
SIZE = {"d": 128, "layers": 4, "heads": 4, "ff": 512, "drop": 0.0}


def tempo_bucket(tempo) -> np.ndarray:
    return np.searchsorted(np.asarray(TEMPO_EDGES), np.asarray(tempo), side="right")


def tokens(pitch: np.ndarray) -> np.ndarray:
    """Exported ``pitch`` rows (relative pitch or NO_ONSET) as class indices."""
    return np.where(pitch == data.NO_ONSET, NO, pitch.astype(np.int64) - contract.REL_LO).astype(np.int64)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, drop: float):
        super().__init__()
        self.heads, self.p = heads, drop
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, t, d)))
        return x + self.drop(self.ff(self.n2(x)))


class Net(nn.Module):
    """Bidirectional transformer: tokens [B, 64] and conditions in, class logits [B, 64, 33] out."""

    def __init__(self, d=128, layers=4, heads=4, ff=512, drop=0.1):
        super().__init__()
        self.tok = nn.Embedding(N_CLASSES + 1, d)
        self.root, self.quality = nn.Embedding(12, d), nn.Embedding(len(contract.QUALITIES), d)
        self.slot, self.bar = nn.Embedding(8, d), nn.Embedding(8, d)
        self.mode, self.tempo = nn.Embedding(2, d), nn.Embedding(len(TEMPO_EDGES) + 1, d)
        self.n_in, self.n_out = nn.LayerNorm(d), nn.LayerNorm(d)
        self.blocks = nn.ModuleList(Block(d, heads, ff, drop) for _ in range(layers))
        self.head = nn.Linear(d, N_CLASSES)
        self.drop = nn.Dropout(drop)
        pos = torch.arange(N_SLOTS)
        self.register_buffer("slot_i", pos % 8, persistent=False)
        self.register_buffer("bar_i", pos // 8, persistent=False)

    def forward(self, x, root, quality, mode, tempo):
        h = self.tok(x) + self.root(root) + self.quality(quality)
        h = h + (self.slot(self.slot_i) + self.bar(self.bar_i))[None]
        h = h + (self.mode(mode) + self.tempo(tempo))[:, None]
        h = self.drop(self.n_in(h))
        for block in self.blocks:
            h = block(h)
        return self.head(self.n_out(h))


def load(name: str = "model", device: str = "cpu") -> Net:
    net = Net(**SIZE)
    net.load_state_dict(torch.load(MODELS / f"{name}.pt", map_location="cpu"))
    return net.to(device).eval()


def tensors(split: str) -> dict[str, torch.Tensor]:
    """The passages of a split as CPU tensors (small integer types; batches are moved to the device)."""
    w = data.windows(split)
    return {
        "x": torch.from_numpy(tokens(w["pitch"]).astype(np.uint8)),
        "root": torch.from_numpy(w["root"].astype(np.uint8)),
        "quality": torch.from_numpy(w["quality"].astype(np.uint8)),
        "mode": torch.from_numpy(w["mode"].astype(np.uint8)),
        "tempo": torch.from_numpy(tempo_bucket(w["tempo"]).astype(np.uint8)),
    }


def hide(n: int, k: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """[n, 64] bool: for row i, a uniformly random set of k[i] slots."""
    rank = torch.rand(n, N_SLOTS, generator=gen).argsort(1).argsort(1)
    return rank < k[:, None]


def masked_loss(net: Net, batch: dict[str, torch.Tensor], hidden: torch.Tensor, device) -> torch.Tensor:
    """Per passage: mean cross-entropy (nats) over its hidden slots."""
    x = batch["x"].to(device).long()
    hidden = hidden.to(device)
    logits = net(
        torch.where(hidden, MASK, x), batch["root"].to(device).long(), batch["quality"].to(device).long(),
        batch["mode"].to(device).long(), batch["tempo"].to(device).long(),
    )  # fmt: skip
    ce = F.cross_entropy(logits.transpose(1, 2), x, reduction="none")
    return (ce * hidden).sum(1) / hidden.sum(1)


@torch.no_grad()
def loss_by_rate(net: Net, t: dict[str, torch.Tensor], device, seed: int = 7, draws: int = 1) -> np.ndarray:
    """Validation loss in eight mask-rate bands (1-8 hidden slots, 9-16, ..., 57-64), fixed masks."""
    net.eval()
    gen = torch.Generator().manual_seed(seed)
    n = len(t["x"])
    out = np.zeros(8)
    for band in range(8):
        total = 0.0
        for _ in range(draws):
            k = torch.randint(8 * band + 1, 8 * band + 9, (n,), generator=gen)
            hidden = hide(n, k, gen)
            for i in range(0, n, 1024):
                sl = slice(i, i + 1024)
                total += float(masked_loss(net, {a: b[sl] for a, b in t.items()}, hidden[sl], device).sum())
        out[band] = total / (n * draws)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=16.0)
    p.add_argument("--name", default="model")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    device = torch.device(args.device)
    start = time.time()
    budget = args.minutes * 60
    train, valid = tensors("train"), tensors("valid")
    n = len(train["x"])
    net = Net(**SIZE).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"{n} train, {len(valid['x'])} valid passages; {n_params} parameters; {device}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    gen = torch.Generator().manual_seed(0)
    MODELS.mkdir(parents=True, exist_ok=True)
    best, step, run, next_eval, history = math.inf, 0, None, 45.0, []
    while True:
        elapsed = time.time() - start
        if elapsed >= budget or elapsed >= next_eval:
            bands = loss_by_rate(net, valid, device)
            val = float(bands.mean())
            keep = val < best
            if keep:
                best = val
                torch.save({k: v.cpu() for k, v in net.state_dict().items()}, MODELS / f"{args.name}.pt")
            history.append({"step": step, "seconds": round(elapsed), "train": run, "valid": val})
            print(
                f"{elapsed:6.0f}s step {step:6d} epoch {step * args.batch / n:5.1f} train {run or 0:.4f} "
                f"valid {val:.4f}{' *' if keep else ''}  bands {' '.join(f'{b:.3f}' for b in bands)}",
                flush=True,
            )
            next_eval = elapsed + 45.0
            if elapsed >= budget:
                break
        # the learning rate follows the clock: 3% warm-up, then a cosine to zero at the budget
        frac = elapsed / budget
        lr = args.lr * (frac / 0.03 if frac < 0.03 else 0.5 * (1 + math.cos(math.pi * (frac - 0.03) / 0.97)))
        for g in opt.param_groups:
            g["lr"] = max(lr, 1e-6)
        net.train()
        idx = torch.randint(0, n, (args.batch,), generator=gen)
        k = torch.randint(1, N_SLOTS + 1, (args.batch,), generator=gen)
        loss = masked_loss(net, {a: b[idx] for a, b in train.items()}, hide(args.batch, k, gen), device).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            v = float(loss.detach())
            run = v if run is None else 0.98 * run + 0.02 * v
    seconds = time.time() - start
    net = load(args.name, args.device)
    bands = loss_by_rate(net, valid, device, seed=11, draws=4)
    report = {
        "parameters": n_params, "steps": step, "batch": args.batch, "train_seconds": round(seconds),
        "best_valid": best, "valid_by_rate": [round(float(b), 4) for b in bands],
        "valid_mean": round(float(bands.mean()), 4), "history": history,
    }  # fmt: skip
    if device.type == "mps":
        report["mps_peak_mb"] = round(torch.mps.driver_allocated_memory() / 2**20)
    (MODELS / f"{args.name}.json").write_text(json.dumps(report, indent=1))
    print(f"done in {seconds:.0f}s, {step} steps; best valid {best:.4f}", flush=True)
    print("valid loss by mask rate (4 draws):", " ".join(f"{b:.4f}" for b in bands), flush=True)


if __name__ == "__main__":
    main()
