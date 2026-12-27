"""chord_vae: a chord-conditioned VAE of 2-bar melody segments with a rhythm and a pitch latent.

After EC2-VAE (Yang et al., ISMIR 2019). One bidirectional GRU reads a 2-bar segment (16 eighth
slots) with its chords and gives a rhythm latent z_r and a pitch latent z_p. A small GRU decodes
the onset pattern from z_r alone; the main GRU decodes the pitches from z_p, that onset pattern
and the chords.

    python spikes/melody_algos/chord_vae/train.py train --beta 1.0 --minutes 12.5 --tag final
    # (the model in use was trained in two legs, see NOTES.md: the run above stopped at 451 s, then
    #  train --beta 1.0 --anneal 0 --init final_part1 --lr 1.5e-3 --minutes 5.4 --seed 1 --tag final)
    python spikes/melody_algos/chord_vae/train.py measure --tag final   # validation numbers, latent-zeroed ablation
    python spikes/melody_algos/chord_vae/train.py link --tag final      # how the four segments of a tune relate
    python spikes/melody_algos/chord_vae/train.py tune --tag final      # decoder temperatures, by own statistics

Nothing here reads the judge: only ``common.contract`` and ``common.data``.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract, data  # noqa: E402

MODELS = contract.ROOT / "models/chord_vae"
SEG = 16  # slots in a 2-bar segment
N_SEG = 4  # segments in an 8-bar passage
N_PITCH = contract.REL_HI - contract.REL_LO + 1  # 32 relative pitches, index = pitch - REL_LO
HOLD = N_PITCH  # encoder token "no onset here"; also the decoder's "no pitch yet" input
N_QUAL = len(contract.QUALITIES)
QUALITY_INTERVALS = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10), "7": (0, 4, 7, 10),
    "dim": (0, 3, 6), "sus4": (0, 5, 7), "aug": (0, 4, 8), "other": (0,), "none": (),
}  # fmt: skip
N_COND = 12 + N_QUAL + 12 + 1 + N_SEG + N_PITCH + 1  # root, quality, chroma, mode, segment number, pitch before


def chroma_table() -> torch.Tensor:
    """[12 roots, qualities, 12]: the chord's pitch classes relative to the tonic."""
    table = torch.zeros(12, N_QUAL, 12)
    for q, name in enumerate(contract.QUALITIES):
        for root in range(12):
            for iv in QUALITY_INTERVALS.get(name, (0,)):
                table[root, q, (root + iv) % 12] = 1.0
    return table


# ---------------------------------------------------------------------------------------------
# data


def previous_pitch(tok: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Per slot, the pitch index of the last onset before it; ``before`` [M] is the pitch that
    sounds when the segment begins (HOLD when there is none)."""
    prev = np.full_like(tok, HOLD)
    last = before.astype(tok.dtype).copy()
    for t in range(tok.shape[1]):
        prev[:, t] = last
        last = np.where(tok[:, t] != HOLD, tok[:, t], last)
    return prev


def segments(split: str) -> dict[str, np.ndarray]:
    """Every 8-bar passage cut into its four 2-bar segments (row = passage * 4 + segment)."""
    w = data.windows(split)
    n = len(w["pitch"])
    pitch = w["pitch"].reshape(n * N_SEG, SEG).astype(np.int16)
    tok = np.where(pitch == data.NO_ONSET, HOLD, pitch - contract.REL_LO).astype(np.int64)
    # the pitch sounding when a segment begins: the passage's last onset before it (none for segment 0)
    whole = tok.reshape(n, N_SEG * SEG)
    before = np.full((n, N_SEG), HOLD, dtype=np.int64)
    last = np.full(n, HOLD, dtype=np.int64)
    for t in range(N_SEG * SEG):
        if t % SEG == 0:
            before[:, t // SEG] = last
        last = np.where(whole[:, t] != HOLD, whole[:, t], last)
    before = before.reshape(-1)
    return {
        "tok": tok,
        "before": before,
        "prev": previous_pitch(tok, before),
        "root": w["root"].reshape(n * N_SEG, SEG).astype(np.int64),
        "qual": w["quality"].reshape(n * N_SEG, SEG).astype(np.int64),
        "mode": np.repeat(w["mode"].astype(np.int64), N_SEG),
        "seg": np.tile(np.arange(N_SEG, dtype=np.int64), n),
    }


def to_torch(seg: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v) for k, v in seg.items()}


# ---------------------------------------------------------------------------------------------
# model


class ChordVAE(nn.Module):
    def __init__(self, hidden: int = 192, z_r: int = 16, z_p: int = 32, hidden_r: int = 128, emb: int = 48):
        super().__init__()
        self.dims = {"hidden": hidden, "z_r": z_r, "z_p": z_p, "hidden_r": hidden_r, "emb": emb}
        self.z_r, self.z_p = z_r, z_p
        self.register_buffer("chroma", chroma_table(), persistent=False)
        self.register_buffer("pos", torch.eye(SEG), persistent=False)
        # encoder: melody tokens + chords -> both latents
        self.tok = nn.Embedding(N_PITCH + 1, emb)
        self.enc = nn.GRU(emb + N_COND, hidden, batch_first=True, bidirectional=True)
        self.to_z = nn.Linear(2 * hidden, 2 * (z_r + z_p))
        # rhythm decoder: z_r alone -> onset pattern
        self.r_prev = nn.Embedding(3, 8)  # previous slot: no onset, onset, start
        self.r_h0 = nn.Linear(z_r, hidden_r)
        self.r_gru = nn.GRU(8 + SEG + z_r, hidden_r, batch_first=True)
        self.r_out = nn.Linear(hidden_r, 1)
        # pitch decoder: z_p + the onset pattern + chords -> pitches
        self.ctx = nn.Sequential(nn.Linear(SEG, 64), nn.Tanh())  # the whole onset pattern, seen at every slot
        self.p_prev = nn.Embedding(N_PITCH + 1, emb)
        self.p_h0 = nn.Linear(z_p, hidden)
        self.p_gru = nn.GRU(emb + 1 + 64 + N_COND + SEG + z_p, hidden, batch_first=True)
        self.p_out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, N_PITCH))

    # conditioning ------------------------------------------------------------------------
    def cond(self, root, qual, mode, seg, before) -> torch.Tensor:
        """[B, 16, N_COND] from root [B,16], quality [B,16], mode [B], segment number [B] and the
        pitch index sounding when the segment begins [B] (HOLD for none)."""
        b = root.shape[0]
        has_chord = (qual != N_QUAL - 1).float().unsqueeze(-1)
        return torch.cat(
            [
                F.one_hot(root, 12).float() * has_chord,
                F.one_hot(qual, N_QUAL).float(),
                self.chroma[root, qual],
                mode.float().view(b, 1, 1).expand(b, SEG, 1),
                F.one_hot(seg, N_SEG).float().view(b, 1, N_SEG).expand(b, SEG, N_SEG),
                F.one_hot(before, N_PITCH + 1).float().view(b, 1, N_PITCH + 1).expand(b, SEG, N_PITCH + 1),
            ],
            -1,
        )

    # teacher-forced passes -----------------------------------------------------------------
    def encode(self, tok, cond):
        _, h = self.enc(torch.cat([self.tok(tok), cond], -1))
        mu, logvar = self.to_z(torch.cat([h[0], h[1]], -1)).chunk(2, -1)
        return mu, logvar.clamp(-10.0, 4.0)

    def rhythm_logits(self, z_r, onset):
        """[B,16] onset logits; ``onset`` [B,16] bool is the teacher."""
        b = z_r.shape[0]
        prev = torch.cat([torch.full((b, 1), 2, device=z_r.device), onset[:, :-1].long()], 1)
        x = torch.cat([self.r_prev(prev), self.pos.expand(b, SEG, SEG), z_r.unsqueeze(1).expand(b, SEG, -1)], -1)
        out, _ = self.r_gru(x, torch.tanh(self.r_h0(z_r)).unsqueeze(0))
        return self.r_out(out).squeeze(-1)

    def _pitch_static(self, z_p, onset, cond):
        b = z_p.shape[0]
        on = onset.float().unsqueeze(-1)
        pos = self.pos.expand(b, SEG, SEG)
        ctx = self.ctx(onset.float()).unsqueeze(1).expand(b, SEG, -1)
        return torch.cat([on, ctx, cond, pos, z_p.unsqueeze(1).expand(b, SEG, -1)], -1)

    def pitch_logits(self, z_p, onset, cond, prev):
        """[B,16,32] pitch logits (read at onset slots); ``prev`` [B,16] is the teacher."""
        x = torch.cat([self.p_prev(prev), self._pitch_static(z_p, onset, cond)], -1)
        out, _ = self.p_gru(x, torch.tanh(self.p_h0(z_p)).unsqueeze(0))
        return self.p_out(out)

    # free-running decoders -----------------------------------------------------------------
    @torch.no_grad()
    def sample_rhythm(self, z_r, u=None, temp: float = 1.0):
        """Onset pattern [B,16] bool. ``u`` [B,16] uniform numbers; None decodes greedily."""
        b = z_r.shape[0]
        h = torch.tanh(self.r_h0(z_r)).unsqueeze(0)
        prev = torch.full((b,), 2, device=z_r.device)
        out = []
        for t in range(SEG):
            x = torch.cat([self.r_prev(prev), self.pos[t].expand(b, SEG), z_r], -1).unsqueeze(1)
            o, h = self.r_gru(x, h)
            logit = self.r_out(o[:, 0]).squeeze(-1)
            on = logit > 0 if u is None else u[:, t] < torch.sigmoid(logit / temp)
            out.append(on)
            prev = on.long()
        return torch.stack(out, 1)

    @torch.no_grad()
    def sample_pitch(self, z_p, onset, cond, before, u=None, temp: float = 1.0, allow=None):
        """Tokens [B,16] (HOLD where no onset). ``before`` [B] is the pitch index sounding when the
        segment begins. ``u`` [B,16] uniform numbers, the n-th note of a segment uses ``u[:, n]``;
        None decodes greedily. ``allow`` [32] bool masks pitches."""
        b = z_p.shape[0]
        static = self._pitch_static(z_p, onset, cond)
        h = torch.tanh(self.p_h0(z_p)).unsqueeze(0)
        prev = before
        count = torch.zeros(b, dtype=torch.long, device=z_p.device)
        out = []
        for t in range(SEG):
            o, h = self.p_gru(torch.cat([self.p_prev(prev), static[:, t]], -1).unsqueeze(1), h)
            logits = self.p_out(o[:, 0])
            if allow is not None:
                logits = logits.masked_fill(~allow, float("-inf"))
            if u is None:
                pick = logits.argmax(-1)
            else:
                cdf = torch.softmax(logits.double() / temp, -1).cumsum(-1)
                cdf = cdf / cdf[:, -1:]
                pick = (u.gather(1, count.unsqueeze(1)).double() >= cdf).sum(-1).clamp(max=N_PITCH - 1)
            on = onset[:, t]
            out.append(torch.where(on, pick, torch.full_like(pick, HOLD)))
            prev = torch.where(on, pick, prev)
            count = count + on.long()
        return torch.stack(out, 1)


def load(tag: str, device: str = "cpu") -> tuple[ChordVAE, dict]:
    ck = torch.load(MODELS / f"{tag}.pt", map_location="cpu", weights_only=False)
    model = ChordVAE(**ck["dims"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), ck


# ---------------------------------------------------------------------------------------------
# training


def terms(model: ChordVAE, batch: dict[str, torch.Tensor], sample: bool, drop: float = 0.0, eps=None):
    """Per-example reconstruction (rhythm, pitch) and KL (rhythm, pitch) in nats, plus logits.
    ``sample`` draws z from the posterior (with ``eps`` as the noise when given); else z is its mean."""
    tok, prev = batch["tok"], batch["prev"]
    onset = tok != HOLD
    cond = model.cond(batch["root"], batch["qual"], batch["mode"], batch["seg"], batch["before"])
    mu, logvar = model.encode(tok, cond)
    z = mu + (torch.randn_like(mu) if eps is None else eps) * torch.exp(0.5 * logvar) if sample else mu
    z_r, z_p = z[:, : model.z_r], z[:, model.z_r :]
    if drop > 0:  # hide some of the teacher's previous pitches so the decoder leans on z_p
        prev = torch.where(torch.rand(prev.shape, device=prev.device) < drop, torch.full_like(prev, HOLD), prev)
    r_logits = model.rhythm_logits(z_r, onset)
    p_logits = model.pitch_logits(z_p, onset, cond, prev)
    rec_r = F.binary_cross_entropy_with_logits(r_logits, onset.float(), reduction="none").sum(1)
    target = torch.where(onset, tok, torch.zeros_like(tok))
    rec_p = (F.cross_entropy(p_logits.transpose(1, 2), target, reduction="none") * onset).sum(1)
    kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)
    return rec_r, rec_p, kl, r_logits, p_logits, (mu, logvar, cond, onset)


def to_device(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def valid_loss(model, valid, device, beta, free, bs=2048) -> dict[str, float]:
    """The training objective on the validation segments, z drawn from the posterior with the
    same noise at every call (so two calls compare like with like)."""
    model.eval()
    tot = np.zeros(5)
    n = len(valid["tok"])
    noise = torch.randn(n, model.z_r + model.z_p, generator=torch.Generator().manual_seed(1))
    for i in range(0, n, bs):
        batch = to_device({k: v[i : i + bs] for k, v in valid.items()}, device)
        rec_r, rec_p, kl, *_ = terms(model, batch, sample=True, eps=noise[i : i + bs].to(device))
        kl_r, kl_p = kl[:, : model.z_r].sum(1), kl[:, model.z_r :].sum(1)
        obj = rec_r + rec_p + beta * ((kl_r - free[0]).clamp(min=0) + (kl_p - free[1]).clamp(min=0))
        tot += [x.sum().item() for x in (rec_r, rec_p, kl_r, kl_p, obj)]
    model.train()
    return dict(zip(("rec_r", "rec_p", "kl_r", "kl_p", "objective"), (tot / n).round(4).tolist()))


def train(args) -> None:
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = args.device
    MODELS.mkdir(parents=True, exist_ok=True)
    train_set, valid_set = to_torch(segments("train")), to_torch(segments("valid"))
    n = len(train_set["tok"])
    model = ChordVAE(hidden=args.hidden, z_r=args.z_r, z_p=args.z_p).to(device)
    if args.init:  # carry on from a saved checkpoint (the optimiser starts fresh)
        model.load_state_dict(torch.load(MODELS / f"{args.init}.pt", map_location="cpu", weights_only=False)["state"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n} train segments, {len(valid_set['tok'])} valid segments, {n_params} parameters, {device}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    free = (args.free_r, args.free_p)
    budget = args.minutes * 60.0
    gen = torch.Generator().manual_seed(args.seed)
    start = time.time()
    step, best, next_eval, done = 0, None, args.eval_every, False
    log = []
    while not done:
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n - args.batch + 1, args.batch):
            frac = (time.time() - start) / budget
            if frac >= 1.0:
                done = True
                break
            beta = args.beta * (min(1.0, frac / args.anneal) if args.anneal > 0 else 1.0)
            lr = float(args.lr_end + 0.5 * (args.lr - args.lr_end) * (1 + np.cos(np.pi * frac)))
            for group in opt.param_groups:
                group["lr"] = lr
            idx = perm[i : i + args.batch]
            batch = to_device({k: v[idx] for k, v in train_set.items()}, device)
            rec_r, rec_p, kl, *_ = terms(model, batch, sample=True, drop=args.drop)
            kl_r, kl_p = kl[:, : model.z_r].sum(1), kl[:, model.z_r :].sum(1)
            loss = (
                rec_r + rec_p + beta * ((kl_r - free[0]).clamp(min=0) + (kl_p - free[1]).clamp(min=0))
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if time.time() - start >= next_eval or step == 1:
                v = valid_loss(model, valid_set, device, args.beta, free)
                row = {
                    "step": step, "s": round(time.time() - start), "beta": round(beta, 4), "lr": round(lr, 6),
                    "train_rec_r": round(rec_r.mean().item(), 3), "train_rec_p": round(rec_p.mean().item(), 3),
                    "train_kl_r": round(kl_r.mean().item(), 3), "train_kl_p": round(kl_p.mean().item(), 3), **v,
                }  # fmt: skip
                log.append(row)
                print(json.dumps(row), flush=True)
                if step > 1:
                    next_eval += args.eval_every
                # a checkpoint counts only once the KL weight has reached its final value
                if frac >= args.anneal and (best is None or v["objective"] < best["objective"]):
                    best = {**v, "step": step}
                    save(model, args, best, log, time.time() - start)
    v = valid_loss(model, valid_set, device, args.beta, free)
    print("end", json.dumps({"step": step, **v}), flush=True)
    if best is None or v["objective"] < best["objective"]:
        best = {**v, "step": step}
        save(model, args, best, log, time.time() - start)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    mps = torch.mps.driver_allocated_memory() / 2**30 if device == "mps" else 0.0
    print(f"kept step {best['step']} objective {best['objective']}; {step} steps in {time.time() - start:.0f} s; "
          f"peak resident {peak:.2f} GB, MPS driver {mps:.2f} GB", flush=True)  # fmt: skip


def save(model, args, best, log, seconds) -> None:
    torch.save(
        {
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "dims": model.dims, "args": vars(args), "best": best, "log": log, "seconds": seconds,
        },
        MODELS / f"{args.tag}.pt",
    )  # fmt: skip


# ---------------------------------------------------------------------------------------------
# validation numbers and the latent-zeroed ablation


@torch.no_grad()
def measure(args) -> None:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model, ck = load(args.tag)
    valid = to_torch(segments("valid"))
    n = len(valid["tok"])
    sums: dict[str, float] = {}
    kl_dims = torch.zeros(model.z_r + model.z_p)

    def add(name: str, value: torch.Tensor) -> None:
        sums[name] = sums.get(name, 0.0) + float(value.sum())

    for i in range(0, n, 4096):
        batch = {k: v[i : i + 4096] for k, v in valid.items()}
        tok = batch["tok"]
        rec_r, rec_p, kl, *_ = terms(model, batch, sample=True)  # one posterior draw: the ELBO's terms
        add("rec_r", rec_r), add("rec_p", rec_p)
        add("kl_r", kl[:, : model.z_r].sum(1)), add("kl_p", kl[:, model.z_r :].sum(1))
        kl_dims += kl.sum(0)
        _, _, _, r_logits, p_logits, (mu, _, cond, onset) = terms(model, batch, sample=False)
        z_r, z_p = mu[:, : model.z_r], mu[:, model.z_r :]
        zero_r, zero_p = torch.zeros_like(z_r), torch.zeros_like(z_p)
        add("onsets", onset), add("slots", torch.ones_like(onset))
        # teacher-forced
        add("tf_onset_ok", (r_logits > 0) == onset)
        add("tf_pitch_ok", (p_logits.argmax(-1) == tok) & onset)
        add("tf_onset_ok_zero_r", (model.rhythm_logits(zero_r, onset) > 0) == onset)
        add("tf_pitch_ok_zero_p", (model.pitch_logits(zero_p, onset, cond, batch["prev"]).argmax(-1) == tok) & onset)
        # free-running (the decoder hears its own output), greedy
        for name, a, b in (("", z_r, z_p), ("_zero_r", zero_r, z_p), ("_zero_p", z_r, zero_p), ("_zero_both", zero_r, zero_p)):  # fmt: skip
            on_hat = model.sample_rhythm(a)
            tok_hat = model.sample_pitch(b, on_hat, cond, batch["before"])
            add("free_onset_ok" + name, on_hat == onset)
            add("free_token_ok" + name, tok_hat == tok)
            add("free_segment_ok" + name, (tok_hat == tok).all(1))
        for name, b in (("", z_p), ("_zero_p", zero_p)):  # pitches on the true rhythm
            add("free_pitch_ok" + name, (model.sample_pitch(b, onset, cond, batch["before"]) == tok) & onset)
    slots, onsets = sums.pop("slots"), sums.pop("onsets")
    out = {"segments": n, "checkpoint": ck["best"], "train_seconds": round(ck["seconds"]), "beta": ck["args"]["beta"]}
    for k in ("rec_r", "rec_p", "kl_r", "kl_p"):
        out[k + "_nats_per_segment"] = round(sums[k] / n, 3)
    out["neg_elbo_nats_per_segment"] = round(sum(sums[k] for k in ("rec_r", "rec_p", "kl_r", "kl_p")) / n, 3)
    for k, v in sums.items():
        if "segment_ok" in k:
            out[k.replace("_ok", "_exact")] = round(v / n, 4)
        elif "pitch_ok" in k:
            out[k.replace("_ok", "_acc")] = round(v / onsets, 4)
        elif "_ok" in k:
            out[k.replace("_ok", "_acc")] = round(v / slots, 4)
    kl_dims = (kl_dims / n).numpy().astype(np.float64)
    out["kl_per_dim_r"] = kl_dims[: model.z_r].round(3).tolist()
    out["kl_per_dim_p"] = kl_dims[model.z_r :].round(3).tolist()
    out["active_dims_r"] = int((kl_dims[: model.z_r] > 0.05).sum())
    out["active_dims_p"] = int((kl_dims[model.z_r :] > 0.05).sum())
    out["onset_rate"] = round(onsets / slots, 4)
    (MODELS / f"{args.tag}.measure.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------------------------
# how the four segments of a tune relate: forms and latent correlations


def forms_of(tok4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per passage, two labellings of its four segments (``tok4`` is [N, 4, 16]).

    ``lab_r[k]`` is the first earlier segment with the same onset pattern (else k); ``lab_x[k]``
    the first earlier segment with the same notes (else k). A pattern needs at least two onsets
    to count. Segment 3 is compared on its first bar only: the tune's last bar is the cadence note.
    """
    n = len(tok4)
    onset = tok4 != HOLD
    lab_r = np.tile(np.arange(N_SEG), (n, 1))
    lab_x = lab_r.copy()
    for k in range(1, N_SEG):
        width = SEG // 2 if k == N_SEG - 1 else SEG
        enough = onset[:, k, :width].sum(1) >= 2
        for j in range(k - 1, -1, -1):  # downwards, so the earliest match wins
            same_r = enough & (onset[:, k, :width] == onset[:, j, :width]).all(1)
            same_x = enough & (tok4[:, k, :width] == tok4[:, j, :width]).all(1)
            lab_r[:, k] = np.where(same_r, lab_r[:, j], lab_r[:, k])
            lab_x[:, k] = np.where(same_x, lab_x[:, j], lab_x[:, k])
    return lab_r, lab_x


@torch.no_grad()
def posterior(model: ChordVAE, seg: dict[str, torch.Tensor], bs: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    mus, vars_ = [], []
    for i in range(0, len(seg["tok"]), bs):
        batch = {k: v[i : i + bs] for k, v in seg.items()}
        cond = model.cond(batch["root"], batch["qual"], batch["mode"], batch["seg"], batch["before"])
        mu, logvar = model.encode(batch["tok"], cond)
        mus.append(mu.numpy()), vars_.append(logvar.exp().numpy())
    return np.concatenate(mus), np.concatenate(vars_)


def latent_correlation(mu: np.ndarray, var: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Per latent dimension, the correlation of two segments' sampled latents within a passage,
    over the pairs of segments the form does not already tie (``lab`` differs)."""
    mu4 = mu.reshape(-1, N_SEG, mu.shape[1])
    centred = mu4 - mu.mean(0)
    cov, pairs = np.zeros(mu.shape[1]), 0
    for i in range(N_SEG):
        for j in range(i + 1, N_SEG):
            free = lab[:, i] != lab[:, j]
            cov += (centred[free, i] * centred[free, j]).sum(0)
            pairs += int(free.sum())
    return (cov / pairs) / (mu.var(0) + var.mean(0)).astype(np.float64)


def link(args) -> None:
    torch.set_num_threads(4)
    model, _ = load(args.tag)
    out = {}
    for split in ("train", "valid"):
        seg = segments(split)
        lab_r, lab_x = forms_of(seg["tok"].reshape(-1, N_SEG, SEG))
        mu, var = posterior(model, to_torch(seg))
        rho_r = latent_correlation(mu[:, : model.z_r], var[:, : model.z_r], lab_r)
        rho_p = latent_correlation(mu[:, model.z_r :], var[:, model.z_r :], lab_x)
        forms, counts = np.unique(np.concatenate([lab_r, lab_x], 1), axis=0, return_counts=True)
        order = np.argsort(-counts)
        out[split] = {
            "forms": forms[order].tolist(), "counts": counts[order].tolist(),
            "rho_r": rho_r.round(4).tolist(), "rho_p": rho_p.round(4).tolist(),
            "aggregate_var_r": (mu[:, : model.z_r].var(0) + var[:, : model.z_r].mean(0)).astype(np.float64).round(3).tolist(),
            "aggregate_var_p": (mu[:, model.z_r :].var(0) + var[:, model.z_r :].mean(0)).astype(np.float64).round(3).tolist(),
            "share_rhythm_restated": {f"{j}->{k}": round(float((lab_r[:, k] == j).mean()), 4) for k in range(1, 4) for j in range(k)},
            "share_notes_restated": {f"{j}->{k}": round(float((lab_x[:, k] == j).mean()), 4) for k in range(1, 4) for j in range(k)},
        }  # fmt: skip
        print(split, "forms", len(forms), "top", [(forms[o].tolist(), int(counts[o])) for o in order[:6]])
        print(split, "rhythm restated", out[split]["share_rhythm_restated"])
        print(split, "notes restated", out[split]["share_notes_restated"])
        print(split, "rho_r", rho_r.round(2).tolist())
        print(split, "rho_p", rho_p.round(2).tolist())
        print(split, "aggregate variance r", out[split]["aggregate_var_r"], "p", out[split]["aggregate_var_p"])
    (MODELS / f"{args.tag}.link.json").write_text(json.dumps(out))


class Link:
    """The tune-level prior: each segment's latents are N(0, I) on their own; across the four
    segments of a tune every dimension is correlated as the encoder found it on the training
    passages, and segments restate earlier ones as often as the training passages do."""

    def __init__(self, tag: str):
        raw = json.loads((MODELS / f"{tag}.link.json").read_text())["train"]
        self.forms = np.array(raw["forms"])
        self.probs = np.array(raw["counts"]) / np.sum(raw["counts"])
        self.rho_r = np.clip(np.array(raw["rho_r"]), 0.0, 0.95)
        self.rho_p = np.clip(np.array(raw["rho_p"]), 0.0, 0.95)

    def draw(self, rng: np.random.Generator, related: bool = True, restate: bool = True) -> dict[str, np.ndarray]:
        """One tune's randomness: latents z_r [4, Zr], z_p [4, Zp] and decoder numbers u_r, u_p [4, 16].
        The same numbers are drawn in the same order whatever the switches."""
        form = self.forms[rng.choice(len(self.forms), p=self.probs)]
        shared_r, shared_p = rng.standard_normal(len(self.rho_r)), rng.standard_normal(len(self.rho_p))
        own_r = rng.standard_normal((N_SEG, len(self.rho_r)))
        own_p = rng.standard_normal((N_SEG, len(self.rho_p)))
        u_r, u_p = rng.random((N_SEG, SEG)), rng.random((N_SEG, SEG))
        rho_r, rho_p = (self.rho_r, self.rho_p) if related else (0.0 * self.rho_r, 0.0 * self.rho_p)
        z_r = np.sqrt(rho_r) * shared_r + np.sqrt(1 - rho_r) * own_r
        z_p = np.sqrt(rho_p) * shared_p + np.sqrt(1 - rho_p) * own_p
        if not restate:
            form = np.tile(np.arange(N_SEG), 2)
        for k in range(N_SEG):
            z_r[k], u_r[k] = z_r[form[k]], u_r[form[k]]
            z_p[k], u_p[k] = z_p[form[N_SEG + k]], u_p[form[N_SEG + k]]
        return {"z_r": z_r, "z_p": z_p, "u_r": u_r, "u_p": u_p, "form": form}


@torch.no_grad()
def decode_tunes(model: ChordVAE, draws: list[dict], root, qual, mode, temp_r: float, temp_p: float, allow=None,
                 joined: bool = True):
    """Decode tunes: ``draws`` one per tune, ``root``/``qual`` [T, 4, 16] long, ``mode`` [T] long.
    Returns tokens [T, 4, 16] (relative pitch index, HOLD where no onset)."""
    t = len(draws)
    part = lambda key: torch.from_numpy(np.stack([d[key] for d in draws])).float()  # noqa: E731  [T, 4, .]
    z_r, u_r, z_p, u_p = part("z_r"), part("u_r"), part("z_p"), part("u_p")
    onset = model.sample_rhythm(z_r.reshape(t * N_SEG, -1), u_r.reshape(t * N_SEG, -1), temp_r).reshape(t, N_SEG, SEG)
    source = torch.from_numpy(np.stack([d["form"][N_SEG:] for d in draws])).long()  # [T, 4] whose notes k restates
    before = torch.full((t,), HOLD)  # the pitch sounding when the next segment begins
    out, told = [], []
    for k in range(N_SEG):  # in order: each segment is told the pitch the one before it ended on
        if not joined:
            before = torch.full((t,), HOLD)
        # a segment that restates an earlier one is decoded as that one was (same latents, same
        # numbers, same segment number and pitch before): only the chords under it are new
        seg = source[:, k]
        for j in range(k):
            before = torch.where(seg == j, told[j], before)
        told.append(before)
        cond = model.cond(root[:, k], qual[:, k], mode, seg, before)
        tok = model.sample_pitch(z_p[:, k], onset[:, k], cond, before, u_p[:, k], temp_p, allow)
        out.append(tok)
        for s in range(SEG):
            before = torch.where(tok[:, s] != HOLD, tok[:, s], before)
    return torch.stack(out, 1).numpy()


# ---------------------------------------------------------------------------------------------
# decoder temperatures and the tune-level prior, checked against validation passages


def js(p: np.ndarray, q: np.ndarray) -> float:
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log(np.maximum(a, 1e-12) / np.maximum(b, 1e-12)), 0.0)))  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def passage_statistics(tok4: np.ndarray, root4: np.ndarray, qual4: np.ndarray) -> dict:
    """Own statistics of 7-bar tunes ([N, 4, 16] tokens; the eighth bar is left out)."""
    chroma = chroma_table().numpy()
    tok = tok4.reshape(len(tok4), -1)[:, : 7 * 8]
    root, qual = root4.reshape(len(tok4), -1)[:, : 7 * 8], qual4.reshape(len(tok4), -1)[:, : 7 * 8]
    onset = tok != HOLD
    seg_onsets = onset.reshape(len(tok), 7, 8).sum(2)
    intervals, joins, spans, chord_tone, pcs = [], [], [], [], np.zeros(12)
    for row, on, rt, ql in zip(tok, onset, root, qual):
        slots = np.flatnonzero(on)
        if len(slots) < 2:
            continue
        pitch = row[slots]
        step = np.diff(pitch)
        intervals.append(step)
        joins.append(step[(slots[1:] // SEG) != (slots[:-1] // SEG)])
        spans.append(pitch.max() - pitch.min())
        chord_tone.append(chroma[rt[slots], ql[slots], (pitch + contract.REL_LO) % 12])
        pcs += np.bincount((pitch + contract.REL_LO) % 12, minlength=12)
    intervals, joins = np.concatenate(intervals), np.concatenate(joins)
    return {
        "bar_onsets_hist": np.bincount(seg_onsets.ravel(), minlength=9).astype(float),
        "slot_rate": onset.reshape(len(tok), 7, 8).mean((0, 1)),
        "interval_hist": np.bincount(np.clip(intervals, -12, 12) + 12, minlength=25).astype(float),
        "pc_hist": pcs,
        "onset_rate": float(onset.mean()),
        "abs_interval": float(np.abs(intervals).mean()),
        "repeat_share": float((intervals == 0).mean()),
        "chord_tone_share": float(np.concatenate(chord_tone).mean()),
        "join_abs_interval": float(np.abs(joins).mean()),
        "span": float(np.mean(spans)),
        "rhythm_02_same": float((onset[:, 0:16] == onset[:, 32:48]).all(1).mean()),
        "notes_02_same": float((tok[:, 0:16] == tok[:, 32:48]).all(1).mean()),
    }


def compare(real: dict, made: dict) -> dict:
    out = {
        "js_bar_onsets": js(real["bar_onsets_hist"], made["bar_onsets_hist"]),
        "js_interval": js(real["interval_hist"], made["interval_hist"]),
        "js_pc": js(real["pc_hist"], made["pc_hist"]),
        "slot_rate_gap": float(np.abs(real["slot_rate"] - made["slot_rate"]).mean()),
    }
    for k in ("onset_rate", "abs_interval", "repeat_share", "chord_tone_share", "join_abs_interval", "span",
              "rhythm_02_same", "notes_02_same"):  # fmt: skip
        out[k] = made[k]
    return {k: round(v, 4) for k, v in out.items()}


def tune(args) -> None:
    torch.set_num_threads(4)
    model, _ = load(args.tag)
    lk = Link(args.tag)
    valid = segments("valid")
    n = min(args.n, len(valid["tok"]) // N_SEG)
    pick = np.random.default_rng(0).choice(len(valid["tok"]) // N_SEG, n, replace=False)
    shape = lambda a: a.reshape(-1, N_SEG, SEG)[pick]  # noqa: E731
    tok4, root4, qual4 = shape(valid["tok"]), shape(valid["root"]), shape(valid["qual"])
    mode = torch.from_numpy(valid["mode"].reshape(-1, N_SEG)[pick, 0])
    real = passage_statistics(tok4, root4, qual4)
    show = {k: round(v, 4) for k, v in real.items() if isinstance(v, float)}
    print("real", json.dumps(show), flush=True)
    rows = {"real": show}
    root_t, qual_t = torch.from_numpy(root4), torch.from_numpy(qual4)

    def run(name, temp_r, temp_p, related=True, restate=True, joined=True):
        draws = [lk.draw(np.random.default_rng(10_000 + i), related, restate) for i in range(n)]
        made = decode_tunes(model, draws, root_t, qual_t, mode, temp_r, temp_p, joined=joined)
        rows[name] = compare(real, passage_statistics(made, root4, qual4))
        print(name, json.dumps(rows[name]), flush=True)

    for temp_r in (0.6, 0.8, 1.0):
        for temp_p in (0.6, 0.8, 1.0):
            run(f"temp_r={temp_r} temp_p={temp_p}", temp_r, temp_p)
    run("independent latents (temp 1.0)", 1.0, 1.0, related=False, restate=False)
    run("correlated, no restatement (temp 1.0)", 1.0, 1.0, related=True, restate=False)
    run("segments not told the pitch before (temp 1.0)", 1.0, 1.0, joined=False)
    (MODELS / f"{args.tag}.tune.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["train", "measure", "link", "tune"])
    p.add_argument("--tag", default="final")
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--free-r", type=float, default=2.0, help="free nats of the rhythm latent")
    p.add_argument("--free-p", type=float, default=4.0, help="free nats of the pitch latent")
    p.add_argument("--anneal", type=float, default=0.3, help="share of the time over which beta rises from 0")
    p.add_argument("--minutes", type=float, default=12.0)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-end", type=float, default=2e-4)
    p.add_argument("--drop", type=float, default=0.2, help="share of teacher pitches hidden from the pitch decoder")
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--z-r", type=int, default=16)
    p.add_argument("--z-p", type=int, default=32)
    p.add_argument("--eval-every", type=float, default=45.0, help="seconds between validation passes")
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", default="", help="tag of a checkpoint to carry on from")
    p.add_argument("--n", type=int, default=3000, help="validation passages used by `tune`")
    a = p.parse_args()
    {"train": train, "measure": measure, "link": link, "tune": tune}[a.what](a)
