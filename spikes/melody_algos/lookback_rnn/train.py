"""Lookback RNN with chords (Magenta's Lookback RNN + Improv RNN) on the eighth grid.

    python spikes/melody_algos/lookback_rnn/train.py train [--epochs 10] [--minutes 7.0]
    python spikes/melody_algos/lookback_rnn/train.py sampling     # choose the temperature

``train`` fits two LSTMs of the same size on ``data.windows("train")``, one after the other:
``lookback`` (look-back inputs and the two repeat labels) and ``basic`` (neither), keeps for
each the epoch with the lowest validation loss, and writes them to
``~/.music-decoder/research/melody-algos/models/lookback_rnn/``. ``sampling`` picks, for each
model, the temperature whose samples have a mean negative log-likelihood under the model
nearest to that of real validation passages, and measures bar-rhythm repetition.

Nothing here reads the judge: only ``common.contract`` and ``common.data``.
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
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract, data  # noqa: E402

MODELS = contract.ROOT / "models/lookback_rnn"
BAR = contract.SLOTS_PER_BAR  # 8 eighths
N_SLOTS = 64
V = contract.REL_HI - contract.REL_LO + 2  # 33 tokens: 0 = no onset, 1..32 = onset at REL_LO..REL_HI
START = V  # input-only symbol: "before the passage"
REP1, REP2 = V, V + 1  # output-only labels: repeat the token one bar / two bars back
TEMPO_EDGES = (90, 105, 120, 135, 150)
N_ROOT, N_QUAL = 13, len(contract.QUALITIES) + 1  # the last index of each: "no next chord known"
INTERVALS = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10),
    "7": (0, 4, 7, 10), "dim": (0, 3, 6), "sus4": (0, 5, 7), "aug": (0, 4, 8),
}  # fmt: skip
TEMPERATURES = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2)
HIDDEN, LAYERS, DROPOUT = 256, 2, 0.4
LR = 3e-3


def _pc_table() -> torch.Tensor:
    """[root, quality, 12]: the chord's pitch classes relative to the tonic (Improv RNN's
    chord_pitches idea); zeros for "other", "none" and the unknown next chord."""
    table = torch.zeros(N_ROOT, N_QUAL, 12)
    for q, name in enumerate(contract.QUALITIES):
        for root in range(12):
            for i in INTERVALS.get(name, ()):
                table[root, q, (root + i) % 12] = 1.0
    return table


PCS = _pc_table()
N_CHORD = N_ROOT + N_QUAL + 12
N_COMMON = (V + 1) + 4 + 2 * N_CHORD + 1 + (len(TEMPO_EDGES) + 1)
N_LOOKBACK = 2 * (V + 1) + 2


def encode_pitch(pitch: np.ndarray) -> np.ndarray:
    """Relative pitches (or ``data.NO_ONSET``) -> tokens."""
    return np.where(pitch == data.NO_ONSET, 0, pitch.astype(np.int64) - contract.REL_LO + 1)


def next_chord(root: np.ndarray, quality: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per slot, the first later chord that differs from the slot's own; (12, 10) when the
    passage ends before any change."""
    root, quality = root.astype(np.int64), quality.astype(np.int64)
    nroot = np.full_like(root, N_ROOT - 1)
    nqual = np.full_like(quality, N_QUAL - 1)
    for t in range(root.shape[-1] - 2, -1, -1):
        change = (root[..., t + 1] != root[..., t]) | (quality[..., t + 1] != quality[..., t])
        nroot[..., t] = np.where(change, root[..., t + 1], nroot[..., t + 1])
        nqual[..., t] = np.where(change, quality[..., t + 1], nqual[..., t + 1])
    return nroot, nqual


def make_cond(root, quality, mode, tempo) -> dict[str, torch.Tensor]:
    """Conditioning tensors from chord streams [N, T], mode [N] (0 major, 1 minor), tempo [N]."""
    root, quality = np.asarray(root), np.asarray(quality)
    nroot, nqual = next_chord(root, quality)
    return {
        "root": torch.from_numpy(root.astype(np.int64)),
        "qual": torch.from_numpy(quality.astype(np.int64)),
        "nroot": torch.from_numpy(nroot),
        "nqual": torch.from_numpy(nqual),
        "mode": torch.from_numpy(np.asarray(mode).astype(np.int64)),
        "tempo": torch.from_numpy(np.digitize(np.asarray(tempo), TEMPO_EDGES).astype(np.int64)),
    }


def spec_cond(spec: contract.Spec) -> dict[str, torch.Tensor]:
    """Conditioning of a test piece, one row."""
    codes = spec.bar_chord_codes()
    root = np.repeat([c[0] for c in codes], BAR)[None]
    quality = np.repeat([c[1] for c in codes], BAR)[None]
    return make_cond(root, quality, [int(spec.mode == "minor")], [spec.tempo])


def _shift(tok: torch.Tensor, by: int) -> torch.Tensor:
    """``tok`` delayed by ``by`` slots, ``START`` where the passage has not begun."""
    pad = torch.full_like(tok[:, :by], START)
    return torch.cat([pad, tok[:, : tok.shape[1] - by]], dim=1)


def build_inputs(tok: torch.Tensor, cond: dict[str, torch.Tensor], lookback: bool) -> torch.Tensor:
    """[B, T, F] inputs; row t is what the model sees to predict ``tok[:, t]`` and depends on
    tokens before t only."""
    B, T = tok.shape
    dev = tok.device
    oh = nn.functional.one_hot
    prev = _shift(tok, 1)
    t = torch.arange(T, device=dev)
    counter = (((t % (2 * BAR))[:, None] >> torch.arange(4, device=dev)) & 1).float() * 2 - 1
    pcs = PCS.to(dev)
    parts = [
        oh(prev, V + 1).float(),
        counter[None].expand(B, T, 4),  # the slot in a two-bar cycle (Magenta's counter)
        oh(cond["root"], N_ROOT).float(), oh(cond["qual"], N_QUAL).float(),
        pcs[cond["root"], cond["qual"]],
        oh(cond["nroot"], N_ROOT).float(), oh(cond["nqual"], N_QUAL).float(),
        pcs[cond["nroot"], cond["nqual"]],
        cond["mode"].float()[:, None, None].expand(B, T, 1),
        oh(cond["tempo"], len(TEMPO_EDGES) + 1).float()[:, None].expand(B, T, -1),
    ]  # fmt: skip
    if lookback:
        back1, back2 = _shift(tok, BAR), _shift(tok, 2 * BAR)
        was1 = (prev == _shift(tok, BAR + 1)) & (t >= BAR + 1)
        was2 = (prev == _shift(tok, 2 * BAR + 1)) & (t >= 2 * BAR + 1)
        parts += [
            oh(back1, V + 1).float(), oh(back2, V + 1).float(),
            was1.float()[..., None], was2.float()[..., None],
        ]  # fmt: skip
    return torch.cat(parts, dim=-1)


def repeats(tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per slot: does the token equal the one a bar back / two bars back."""
    t = torch.arange(tok.shape[1], device=tok.device)
    return (tok == _shift(tok, BAR)) & (t >= BAR), (tok == _shift(tok, 2 * BAR)) & (t >= 2 * BAR)


def labels(tok: torch.Tensor, lookback: bool) -> torch.Tensor:
    """Training targets: repeat-two-bars-back when it applies, else repeat-one-bar-back when
    it applies, else the token (the Lookback RNN's priority)."""
    if not lookback:
        return tok
    rep1, rep2 = repeats(tok)
    return torch.where(rep2, REP2, torch.where(rep1, REP1, tok))


class Net(nn.Module):
    def __init__(self, lookback: bool):
        super().__init__()
        self.lookback = lookback
        n_in = N_COMMON + (N_LOOKBACK if lookback else 0)
        self.lstm = nn.LSTM(n_in, HIDDEN, LAYERS, batch_first=True, dropout=DROPOUT)
        self.drop = nn.Dropout(DROPOUT)
        self.out = nn.Linear(HIDDEN, V + (2 if lookback else 0))

    def forward(self, x, state=None):
        h, state = self.lstm(x, state)
        return self.out(self.drop(h)), state


def mask_labels(logits: torch.Tensor, first_slot: int = 0) -> torch.Tensor:
    """Look-back logits [.., T, V + 2] with the repeat labels that cannot apply (the bar they
    point at is before the passage) set to -inf. ``first_slot`` is the slot of column 0."""
    t = first_slot + torch.arange(logits.shape[-2], device=logits.device)
    logits = logits.clone()
    logits[..., REP1] = logits[..., REP1].masked_fill(t < BAR, -math.inf)
    logits[..., REP2] = logits[..., REP2].masked_fill(t < 2 * BAR, -math.inf)
    return logits


def token_logp(logits: torch.Tensor, tok: torch.Tensor, lookback: bool) -> torch.Tensor:
    """Natural-log probability of every class decoded to a token: [.., V]. With look-back, a
    repeat label's mass is added to the token it copies, so both models are measured alike."""
    if not lookback:
        return torch.log_softmax(logits, dim=-1)
    lp = torch.log_softmax(mask_labels(logits), dim=-1)
    out = lp[..., :V]
    for label, lag in ((REP1, BAR), (REP2, 2 * BAR)):
        src = _shift(tok, lag)  # START where the lag reaches before the passage
        ok = src != START
        add = torch.full_like(out, -math.inf)
        add.scatter_(-1, src.clamp(max=V - 1)[..., None], lp[..., label : label + 1])
        add = torch.where(ok[..., None], add, torch.full_like(add, -math.inf))
        out = torch.logaddexp(out, add)
    return out


LN2 = math.log(2.0)


@torch.no_grad()
def measure(model: Net, tok: torch.Tensor, cond: dict, batch: int = 1024) -> dict[str, float]:
    """Bits on passages: per slot (the token), per slot (onset or not), per note (the pitch
    given an onset), and per slot of the training labels. Also the per-passage token bits."""
    model.eval()
    tot = {"token": 0.0, "rhythm": 0.0, "pitch": 0.0, "label": 0.0}
    notes, per_passage = 0, []
    for i in range(0, len(tok), batch):
        tk = tok[i : i + batch]
        cd = {k: v[i : i + batch] for k, v in cond.items()}
        logits, _ = model(build_inputs(tk, cd, model.lookback))
        lp = token_logp(logits, tk, model.lookback)
        own = lp.gather(-1, tk[..., None])[..., 0]
        rest = lp[..., 0]
        onset = torch.log1p(-rest.exp().clamp(max=1 - 1e-7))
        is_on = tk > 0
        tot["token"] += -own.sum().item()
        tot["rhythm"] += -torch.where(is_on, onset, rest).sum().item()
        tot["pitch"] += -(own - onset)[is_on].sum().item()
        tot["label"] += nn.functional.cross_entropy(
            (mask_labels(logits) if model.lookback else logits).flatten(0, 1), labels(tk, model.lookback).flatten(), reduction="sum"
        ).item()
        notes += int(is_on.sum())
        per_passage.append((-own.sum(1) / LN2 / tk.shape[1]).cpu())
    slots = tok.numel()
    return {
        "token_bits_per_slot": tot["token"] / LN2 / slots,
        "rhythm_bits_per_slot": tot["rhythm"] / LN2 / slots,
        "pitch_bits_per_note": tot["pitch"] / LN2 / max(notes, 1),
        "label_bits_per_slot": tot["label"] / LN2 / slots,
        "per_passage": torch.cat(per_passage).numpy(),
    }


def load_split(split: str, device) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    w = data.windows(split)
    tok = torch.from_numpy(encode_pitch(w["pitch"])).to(device)
    cond = {k: v.to(device) for k, v in make_cond(w["root"], w["quality"], w["mode"], w["tempo"]).items()}
    return tok, cond


def load_model(name: str) -> Net:
    blob = torch.load(MODELS / f"{name}.pt", map_location="cpu")
    model = Net(blob["lookback"])
    model.load_state_dict(blob["state"])
    return model.eval()


def train_one(name: str, lookback: bool, epochs: int, minutes: float, device, log) -> dict:
    torch.manual_seed(20261227)
    tok, cond = load_split("train", device)
    vtok, vcond = load_split("valid", device)
    model = Net(lookback).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    batch = 256
    steps = epochs * (len(tok) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    log(f"== {name}: lookback={lookback} params={n_params} epochs={epochs} steps={steps}")
    began, best, history = time.time(), None, []
    gen = torch.Generator().manual_seed(20261227)
    step, stopped = 0, False
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(tok), generator=gen).to(device)
        run, seen = 0.0, 0
        for i in range(0, len(order) - batch + 1, batch):
            # warm-up then cosine, over the share of the steps or of the time limit used,
            # whichever is further on: a slow machine still ends on a small step size
            done = max(step / steps, (time.time() - began) / (minutes * 60))
            if done >= 1.0:
                stopped = step < steps
                break
            lr = LR * min(1.0, done / 0.04) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * done)))
            for group in opt.param_groups:
                group["lr"] = lr
            idx = order[i : i + batch]
            tk = tok[idx]
            logits, _ = model(build_inputs(tk, {k: v[idx] for k, v in cond.items()}, lookback))
            if lookback:
                logits = mask_labels(logits)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels(tk, lookback).flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                run += loss.item()
                seen += 1
        m = measure(model, vtok, vcond)
        row = {
            "epoch": epoch + 1,
            "train_label_bits": run / max(seen, 1) / LN2,
            **{k: round(v, 5) for k, v in m.items() if k != "per_passage"},
            "minutes": round((time.time() - began) / 60, 2),
        }
        history.append(row)
        log(json.dumps(row))
        if best is None or m["token_bits_per_slot"] < best["token_bits_per_slot"]:
            best = {**row}
            MODELS.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"lookback": lookback, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "valid": row},
                MODELS / f"{name}.pt",
            )
        if stopped or step >= steps:
            if stopped:
                log(f"   stopped at the time limit after step {step} of {steps}")
            break
    out = {"name": name, "params": n_params, "best": best, "history": history,
           "train_minutes": round((time.time() - began) / 60, 2), "stopped_early": stopped}  # fmt: skip
    log(f"== {name}: best epoch {best['epoch']} valid {best['token_bits_per_slot']:.4f} bits/slot, "
        f"{out['train_minutes']} min")  # fmt: skip
    return out


@torch.no_grad()
def sample_batch(model: Net, cond: dict, temperature: float, gen: torch.Generator, n_slots: int = N_SLOTS):
    """Free-running samples for a batch of conditionings (CPU): tokens [B, n_slots] and how
    many slots were written by a repeat label."""
    B = cond["root"].shape[0]
    tok = torch.zeros(B, N_SLOTS, dtype=torch.long)
    state, by_repeat = None, torch.zeros(B, N_SLOTS, dtype=torch.bool)
    for t in range(n_slots):
        x = build_inputs(tok, cond, model.lookback)[:, t : t + 1]
        logits, state = model(x, state)
        if model.lookback:
            logits = mask_labels(logits, t)
        logits = logits[:, 0] / temperature
        pick = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen)[:, 0]
        if model.lookback:
            by_repeat[:, t] = pick >= V
            pick = torch.where(pick == REP1, tok[:, t - BAR], pick)
            pick = torch.where(pick == REP2, tok[:, t - 2 * BAR], pick)
        tok[:, t] = pick
    return tok, by_repeat


def rhythm_repeat_share(tok: np.ndarray, bars: int = 7) -> dict[str, float]:
    """Over bars 2..``bars`` (1-based) that hold at least one onset: the share whose onset
    pattern equals that of the bar one or two back; the same for the whole bar (pitches too)."""
    on = (np.asarray(tok)[:, : bars * BAR] > 0).reshape(len(tok), bars, BAR)
    full = np.asarray(tok)[:, : bars * BAR].reshape(len(tok), bars, BAR)
    n = r1 = r2 = either = exact = 0
    for b in range(1, bars):
        live = on[:, b].any(1)
        a1 = (on[:, b] == on[:, b - 1]).all(1)
        a2 = (on[:, b] == on[:, b - 2]).all(1) if b >= 2 else np.zeros(len(tok), bool)
        e1 = (full[:, b] == full[:, b - 1]).all(1)
        e2 = (full[:, b] == full[:, b - 2]).all(1) if b >= 2 else np.zeros(len(tok), bool)
        n += live.sum()
        r1 += (a1 & live).sum()
        r2 += (a2 & live).sum()
        either += ((a1 | a2) & live).sum()
        exact += ((e1 | e2) & live).sum()
    return {"bars": int(n), "one_back": r1 / n, "two_back": r2 / n, "one_or_two_back": either / n,
            "exact_bar_one_or_two_back": exact / n}  # fmt: skip


def choose_sampling(log) -> None:
    """Per model: the temperature whose samples' mean bits per slot under the model is nearest
    to that of real validation passages (Bjare et al. 2023's argument)."""
    torch.set_num_threads(4)
    vtok, vcond = load_split("valid", "cpu")
    pick = np.random.default_rng(7).permutation(len(vtok))[:2000]
    tk, cd = vtok[pick], {k: v[pick] for k, v in vcond.items()}
    real_rep = rhythm_repeat_share(tk.numpy())
    all_rep = rhythm_repeat_share(vtok.numpy())
    out = {"real_valid_rhythm_repeat_2000": real_rep, "real_valid_rhythm_repeat_all": all_rep,
           "real_valid_notes_per_passage": float((tk > 0).sum(1).float().mean())}  # fmt: skip
    log("real validation passages (2000): " + json.dumps({k: round(float(v), 4) for k, v in real_rep.items()}))
    for name in ("lookback", "basic"):
        model = load_model(name)
        real = measure(model, tk, cd)["token_bits_per_slot"]
        rows = []
        for T in TEMPERATURES:
            gen = torch.Generator().manual_seed(1000 + int(round(T * 100)))
            s, by_rep = sample_batch(model, cd, T, gen)
            m = measure(model, s, cd)
            rep = rhythm_repeat_share(s.numpy())
            rows.append({
                "temperature": T,
                "sample_bits_per_slot": m["token_bits_per_slot"],
                "gap_to_real": m["token_bits_per_slot"] - real,
                "notes_per_passage": float((s > 0).sum(1).float().mean()),
                "rhythm_one_or_two_back": rep["one_or_two_back"],
                "exact_bar_one_or_two_back": rep["exact_bar_one_or_two_back"],
                "slots_by_repeat_label": float(by_rep.float().mean()),
            })  # fmt: skip
            log(f"{name} T={T}: " + json.dumps({k: round(float(v), 4) for k, v in rows[-1].items()}))
        best = min(rows, key=lambda r: abs(r["gap_to_real"]))
        out[name] = {"real_bits_per_slot": real, "temperature": best["temperature"], "grid": rows}
        log(f"{name}: real {real:.4f} bits/slot -> temperature {best['temperature']}")
    (MODELS / "sampling.json").write_text(json.dumps(out, indent=1, default=float))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("train", "sampling"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minutes", type=float, default=7.0, help="time limit per model")
    p.add_argument("--only", choices=("lookback", "basic"))
    p.add_argument("--device", default="mps")
    p.add_argument("--dry", action="store_true", help="speed test: do not keep the result")
    args = p.parse_args()
    torch.set_num_threads(4)

    def log(msg: str) -> None:
        print(msg, flush=True)

    if args.what == "sampling":
        choose_sampling(log)
        return
    device = torch.device(args.device)
    began = time.time()
    results = [
        train_one(name, name == "lookback", args.epochs, args.minutes, device, log)
        for name in ("lookback", "basic")
        if args.only in (None, name)
    ]
    log(f"total {round((time.time() - began) / 60, 2)} min")
    if not args.dry:
        (MODELS / "training.json").write_text(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
