"""Train the two networks of the ``rhythm-pitch`` engine: the rhythm model, then the pitch model
(the CMT design).

    python -m spikes.melody_algos.rhythm_pitch_transformer.train
        [--only rhythm|pitch] [--minutes-rhythm 5] [--minutes-pitch 12.5] [--out DIR]

Writes rhythm.pt, pitch.pt and train_log.json, by default to
~/.music-decoder/research/melody-algos/models/rhythm_pitch_transformer/. The training loops are
time-boxed (the budget includes the validation passes); the best validation checkpoint is kept.
The features and the networks are those of ``music_decoder.compose.engines.rhythm_pitch``;
``scripts/build_engine_data.py`` turns the two checkpoints into the shipped ``rhythm_pitch.npz``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from music_decoder.compose.engines.grid import N_PITCH, N_SLOTS, REL_LO
from music_decoder.compose.engines.rhythm_pitch import (
    NO_PITCH,
    PitchModel,
    RhythmModel,
    conditioning,
)
from spikes.melody_algos.common import contract, data

MODELS = contract.ROOT / "models/rhythm_pitch_transformer"
LN2 = math.log(2.0)


def window_arrays(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cond [N,64,7], onset [N,64] 0/1, tok [N,64] pitch index or NO_PITCH) of the passages."""
    w = data.windows(split)
    cond = conditioning(w["root"], w["quality"], w["mode"], w["tempo"])
    onset = w["pitch"] != data.NO_ONSET
    tok = np.where(onset, w["pitch"].astype(np.int64) - REL_LO, NO_PITCH)
    return cond, onset.astype(np.uint8), tok.astype(np.uint8)


def rhythm_bits(model: RhythmModel, cond, onset) -> torch.Tensor:
    """Per passage: bits per slot of ``onset`` under the rhythm model."""
    return (
        F.binary_cross_entropy_with_logits(
            model(cond, onset), onset.float(), reduction="none"
        ).mean(1)
        / LN2
    )


def pitch_bits(model: PitchModel, cond, onset, tok) -> tuple[torch.Tensor, torch.Tensor]:
    """(total bits over the notes, number of notes) of ``tok`` under the pitch model."""
    logits = model(cond, onset, tok)
    target = tok.clamp(max=N_PITCH - 1)
    nll = F.cross_entropy(logits.transpose(1, 2), target, reduction="none") * (tok < N_PITCH)
    return nll.sum() / LN2, (tok < N_PITCH).sum()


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
            lr = peak * (
                frac / 0.02 if frac < 0.02 else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac))
            )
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
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                row = {
                    "step": step,
                    "epoch": round(step * batch / n, 2),
                    "seconds": round(time.time() - start, 1),
                    "train_bits": round(train, 4),
                    "valid_bits": round(valid, 4),
                }
                log["evals"].append(row)
                print(name, row, flush=True)
    valid = validate()
    if valid < best:
        best, best_state = (
            valid,
            {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        )
    log.update(steps=step, seconds=round(time.time() - start, 1), final_valid_bits=round(valid, 4),
               best_valid_bits=round(best, 4), device=device)  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / f"{name}.pt")
    print(name, "done", {k: v for k, v in log.items() if k != "evals"}, flush=True)
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("rhythm", "pitch"))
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
    log_file = args.out / "train_log.json"
    old = json.loads(log_file.read_text()) if log_file.exists() and args.only else {}
    log_file.write_text(json.dumps({**old, **logs}, indent=1))
    print("train.py wall seconds", round(time.time() - began, 1), flush=True)


if __name__ == "__main__":
    main()
