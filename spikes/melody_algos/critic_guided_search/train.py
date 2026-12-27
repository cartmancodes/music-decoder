"""critic_guided_search, training: a count-based base model and two real-versus-sample critics.

    python spikes/melody_algos/critic_guided_search/train.py            # everything, about 19 minutes
    python spikes/melody_algos/critic_guided_search/train.py base       # only the base model (seconds)

Writes, under ``~/.music-decoder/research/melody-algos/models/critic_guided_search/``:
``base.npz`` (the count tables), ``critic.pt`` (the critic the search uses), ``critic_b.pt`` (a second
critic with another seed that the search never sees: the measuring stick for the search settings) and
``train_log.json``. ``generate.py`` imports the model classes from this file.

Nothing here reads the project's judge: only ``common.contract`` and ``common.data``.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy's small products: one thread, no spinning

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract, data  # noqa: E402

ALGO = "critic_guided_search"
MODELS = contract.ROOT / "models" / ALGO
LO, HI = contract.READ_LO, contract.READ_HI  # -12..17 from the tune's own reading anchor
V = HI - LO + 2  # tokens per eighth slot: 0 = no onset, 1..30 = pitch LO..HI
SLOTS = 64
MIN_ONSETS = 8
AGE = 8  # slots since the last onset, capped


def prepare(split: str) -> dict[str, np.ndarray]:
    """The passages of ``split`` as slot tokens, read the way a finished tune is read: from the
    tonic at or below the passage's own median pitch. Passages with fewer than 8 onsets or with a
    pitch outside -12..17 from that tonic are left out."""
    w = data.windows(split)
    p = w["pitch"].astype(np.int16)
    on = p != data.NO_ONSET
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # passages without a note have no median; they are dropped below
        med = np.nanmedian(np.where(on, p, np.nan).astype(np.float64), axis=1)
    shift = (12 * np.floor(np.nan_to_num(med) / 12)).astype(np.int16)
    q = p - shift[:, None]
    keep = (on.sum(1) >= MIN_ONSETS) & (np.where(on, q, 0).min(1) >= LO) & (np.where(on, q, 0).max(1) <= HI)
    tok = np.where(on, q - LO + 1, 0).astype(np.int64)[keep]
    return {
        "tok": tok,
        "root": w["root"].astype(np.int64)[keep],
        "qual": w["quality"].astype(np.int64)[keep],
        "mode": w["mode"].astype(np.int64)[keep],
        "kept": float(keep.mean()),
    }


# ----------------------------------------------------------------------------- base model


def history(tok: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per slot, what the base model knows of the past: the last onset's token ``p1`` (0 before
    the first), the onset before it ``p2``, and ``age``, the slots since the last onset (since
    the start before the first), minus one, capped at 7."""
    n, s = tok.shape
    p1 = np.zeros((n, s), np.int64)
    p2 = np.zeros((n, s), np.int64)
    age = np.zeros((n, s), np.int64)
    a = np.zeros(n, np.int64)
    b = np.zeros(n, np.int64)
    g = np.zeros(n, np.int64)
    for t in range(s):
        p1[:, t], p2[:, t], age[:, t] = a, b, np.minimum(g, AGE - 1)
        hit = tok[:, t] > 0
        b = np.where(hit, a, b)
        a = np.where(hit, tok[:, t], a)
        g = np.where(hit, 0, g + 1)
    return p1, p2, age


def level_keys(mode, root, qual, pos, age, p1, p2) -> list[np.ndarray]:
    """The context of each back-off level as one integer, coarsest first."""
    k0 = mode * 8 + pos
    k1 = (k0 * AGE + age) * V + p1
    k2 = ((((mode * 12 + root) * 10 + qual) * 8 + pos) * AGE + age) * V + p1
    k3 = k2 * V + p2
    return [k0, k1, k2, k3]


class Base:
    """Next slot token given (mode, bar position, chord root and quality, the last two onsets'
    pitches, slots since the last onset): counts with interpolated back-off
    ``p_k = (count_k + alpha_k * p_{k-1}) / (total_k + alpha_k)`` from the uniform distribution
    through four levels (see ``level_keys``)."""

    def __init__(self, keys: list[np.ndarray], counts: list[np.ndarray], alphas: list[float]):
        self.keys, self.counts, self.alphas = keys, counts, list(alphas)
        self.totals = [c.sum(1) for c in counts]

    @classmethod
    def fit(cls, d: dict[str, np.ndarray]) -> Base:
        tok = d["tok"]
        p1, p2, age = history(tok)
        pos = np.broadcast_to(np.arange(SLOTS) % 8, tok.shape)
        mode = np.broadcast_to(d["mode"][:, None], tok.shape)
        keys, counts = [], []
        for k in level_keys(mode, d["root"], d["qual"], pos, age, p1, p2):
            pair, c = np.unique(k.ravel() * V + tok.ravel(), return_counts=True)
            ctx, inv = np.unique(pair // V, return_inverse=True)
            table = np.zeros((len(ctx), V), np.float32)
            table[inv, pair % V] = c
            keys.append(ctx)
            counts.append(table)
        return cls(keys, counts, [1.0] * 4)

    def lookups(self, mode, root, qual, pos, age, p1, p2) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for K, C, T, key in zip(self.keys, self.counts, self.totals, level_keys(mode, root, qual, pos, age, p1, p2)):
            i = np.searchsorted(K, key).clip(max=len(K) - 1)
            hit = K[i] == key
            out.append((C[i] * hit[..., None], T[i] * hit))
        return out

    def mix(self, lookups, alphas=None, upto: int = 4) -> np.ndarray:
        p = np.full(lookups[0][0].shape, 1.0 / V, np.float64)
        for (c, n), a in zip(lookups[:upto], alphas or self.alphas):
            p = (c + a * p) / (n[..., None] + a)
        return p

    def probs(self, mode, root, qual, pos, age, p1, p2) -> np.ndarray:
        return self.mix(self.lookups(mode, root, qual, pos, age, p1, p2))

    def sample(self, mode: np.ndarray, root: np.ndarray, qual: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One sample per row over that row's chords: tokens [N, slots]."""
        n, s = root.shape
        tok = np.zeros((n, s), np.int64)
        a = np.zeros(n, np.int64)
        b = np.zeros(n, np.int64)
        g = np.zeros(n, np.int64)
        for t in range(s):
            pos = np.full(n, t % 8)
            p = self.probs(mode, root[:, t], qual[:, t], pos, np.minimum(g, AGE - 1), a, b)
            x = (p.cumsum(1) < rng.random(n)[:, None] * p.sum(1, keepdims=True)).sum(1).clip(max=V - 1)
            tok[:, t] = x
            hit = x > 0
            b = np.where(hit, a, b)
            a = np.where(hit, x, a)
            g = np.where(hit, 0, g + 1)
        return tok

    def save(self, path: Path) -> None:
        arrays = {"alphas": np.array(self.alphas)}
        for i, (k, c) in enumerate(zip(self.keys, self.counts)):
            rows, cols = np.nonzero(c)
            arrays |= {f"k{i}": k, f"r{i}": rows.astype(np.int32), f"c{i}": cols.astype(np.int8), f"v{i}": c[rows, cols]}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> Base:
        with np.load(path) as z:
            keys, counts = [], []
            for i in range(4):
                table = np.zeros((len(z[f"k{i}"]), V), np.float32)
                table[z[f"r{i}"], z[f"c{i}"]] = z[f"v{i}"]
                keys.append(z[f"k{i}"])
                counts.append(table)
            return cls(keys, counts, z["alphas"].tolist())


def fit_base(train: dict, valid: dict, log: dict) -> Base:
    """Counts from the training passages; the four back-off weights by coordinate descent on the
    validation passages' bits per slot."""
    base = Base.fit(train)
    tok = valid["tok"][::3]  # every third validation passage: enough for four numbers, and light
    p1, p2, age = history(tok)
    pos = np.broadcast_to(np.arange(SLOTS) % 8, tok.shape)
    mode = np.broadcast_to(valid["mode"][::3, None], tok.shape)
    flat = [x.ravel() for x in (mode, valid["root"][::3], valid["qual"][::3], pos, age, p1, p2)]
    looks = base.lookups(*flat)
    target = tok.ravel()

    def bits(alphas, upto=4):
        p = base.mix(looks, alphas, upto)
        return float(-np.log2(p[np.arange(len(target)), target]).mean())

    grid = [2.0**i for i in range(0, 13)]
    alphas = [1.0] * 4
    for _ in range(2):
        for i in range(4):
            alphas[i] = min(grid, key=lambda a: bits(alphas[:i] + [a] + alphas[i + 1 :]))
    base.alphas = alphas
    log["base"] = {
        "alphas": alphas,
        "contexts_per_level": [len(k) for k in base.keys],
        "valid_bits_per_slot": {
            "uniform": float(np.log2(V)),
            "metre_only": bits(alphas, 1),
            "plus_last_pitch_and_age": bits(alphas, 2),
            "plus_chord": bits(alphas, 3),
            "plus_second_last_pitch": bits(alphas, 4),
        },
    }
    print("base", json.dumps(log["base"]), flush=True)
    return base


# ----------------------------------------------------------------------------- critic


def critic_class():
    import torch
    from torch import nn

    class Critic(nn.Module):
        """A causal GRU over the slots. Output at slot t: the logit that the tune up to and
        including slot t is a real passage (so every prefix has a value)."""

        def __init__(self, hidden: int = 128, layers: int = 2):
            super().__init__()
            self.tok = nn.Embedding(V, 40)
            self.deg = nn.Embedding(13, 12)  # pitch class above the chord root, 12 = no onset
            self.root = nn.Embedding(12, 8)
            self.qual = nn.Embedding(10, 8)
            self.pos = nn.Embedding(8, 8)
            self.mode = nn.Embedding(2, 4)
            self.gru = nn.GRU(80, hidden, layers, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

        def features(self, tok, root, qual, mode, first_slot: int = 0):
            """tok, root, qual [B, L]; mode [B]; the slots are first_slot .. first_slot + L - 1."""
            pos = (torch.arange(tok.shape[1], device=tok.device) + first_slot) % 8
            deg = torch.where(tok > 0, (tok - 1 + LO - root) % 12, torch.full_like(tok, 12))
            return torch.cat(
                [
                    self.tok(tok),
                    self.deg(deg),
                    self.root(root),
                    self.qual(qual),
                    self.pos(pos).expand(tok.shape[0], -1, -1),
                    self.mode(mode)[:, None].expand(-1, tok.shape[1], -1),
                ],
                dim=-1,
            )

        def forward(self, tok, root, qual, mode, h=None, first_slot: int = 0):
            out, h = self.gru(self.features(tok, root, qual, mode, first_slot), h)
            return self.head(out).squeeze(-1), h

        def step(self, tok, root, qual, mode, h, slot: int):
            """One slot by hand (the same arithmetic as ``forward``; ``nn.GRU`` with a given state
            and one step fails on MPS): tok, root, qual, mode [B]; h [layers, B, hidden].
            Returns the logits [B] and the new state."""
            x = self.features(tok[:, None], root[:, None], qual[:, None], mode, slot)[:, 0]
            out = []
            for k in range(self.gru.num_layers):
                gi = x @ getattr(self.gru, f"weight_ih_l{k}").T + getattr(self.gru, f"bias_ih_l{k}")
                gh = h[k] @ getattr(self.gru, f"weight_hh_l{k}").T + getattr(self.gru, f"bias_hh_l{k}")
                ir, iz, inn = gi.chunk(3, 1)
                hr, hz, hn = gh.chunk(3, 1)
                z = torch.sigmoid(iz + hz)
                x = (1 - z) * torch.tanh(inn + torch.sigmoid(ir + hr) * hn) + z * h[k]
                out.append(x)
            return self.head(x).squeeze(-1), torch.stack(out)

    return Critic


def load_critic(path: Path):
    import torch

    critic = critic_class()()
    critic.load_state_dict(torch.load(path, map_location="cpu"))
    return critic.eval()


def guided_samples(base: Base, critic, mode, root, qual, beta: np.ndarray, rng, device, top: int = 8) -> np.ndarray:
    """Samples of the base model tilted by the critic one slot ahead: at every slot the ``top``
    likeliest tokens are each tried, and one is drawn with weight
    ``p_base * exp(beta * logit(prefix + token))``. A cheap stand-in for what a search does with
    the critic, used to make negatives the critic has not yet seen."""
    import torch

    n, s = root.shape
    tok = np.zeros((n, s), np.int64)
    a = np.zeros(n, np.int64)
    b = np.zeros(n, np.int64)
    g = np.zeros(n, np.int64)
    layers, hidden = critic.gru.num_layers, critic.gru.hidden_size
    h = torch.zeros(layers, n, hidden, device=device)
    mode_d = torch.as_tensor(mode, device=device).repeat_interleave(top)
    root_d, qual_d = torch.as_tensor(root, device=device), torch.as_tensor(qual, device=device)
    beta_d = torch.as_tensor(beta, device=device, dtype=torch.float32)[:, None]
    rows = torch.arange(n, device=device)
    with torch.no_grad():
        for t in range(s):
            p = base.probs(mode, root[:, t], qual[:, t], np.full(n, t % 8), np.minimum(g, AGE - 1), a, b)
            cand = np.argsort(-p, axis=1, kind="stable")[:, :top]
            cand_d = torch.as_tensor(cand, device=device)
            logit, h_all = critic.step(
                cand_d.reshape(-1),
                root_d[:, t].repeat_interleave(top),
                qual_d[:, t].repeat_interleave(top),
                mode_d,
                h.repeat_interleave(top, dim=1),
                t,
            )
            p_d = torch.as_tensor(np.take_along_axis(p, cand, 1), device=device, dtype=torch.float32)
            w = p_d.clamp_min(1e-9).log() + beta_d * logit.view(n, top)
            j = torch.multinomial(torch.softmax(w, 1), 1, generator=rng).squeeze(1)
            h = h_all.view(layers, n, top, hidden)[:, rows, j]
            x = cand[np.arange(n), j.cpu().numpy()]
            tok[:, t] = x
            hit = x > 0
            b = np.where(hit, a, b)
            a = np.where(hit, x, a)
            g = np.where(hit, 0, g + 1)
    return tok


def train_critic(name, base, train, valid, valid_fake, seed, plain_s, hard_s, log, device):
    """Real passages against the base model's samples over the same chords, a loss at every slot
    (every prefix length). After ``plain_s`` seconds, for ``hard_s`` more seconds, a quarter of the
    negatives are ``guided_samples`` of the critic as it then stands."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    critic = critic_class()().to(device)
    total_s = plain_s + hard_s
    opt = torch.optim.AdamW(critic.parameters(), lr=2e-3, weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    n, batch, chunk = len(train["tok"]), 256, 16384
    started, step, rows = time.time(), 0, []

    def evaluate(tok, lab):
        critic.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(tok), 1024):
                j = np.arange(i, min(i + 1024, len(tok))) % len(valid["tok"])  # the fakes share the chords
                x = (tok[i : i + 1024], valid["root"][j], valid["qual"][j], valid["mode"][j])
                logit, _ = critic(*(torch.as_tensor(a, device=device) for a in x))
                outs.append(logit.cpu().numpy())
        critic.train()
        logit = np.concatenate(outs)
        return logit, ((logit > 0) == lab[:, None]).mean(0)

    v_tok = np.concatenate([valid["tok"], valid_fake])
    v_lab = np.concatenate([np.ones(len(valid["tok"]), bool), np.zeros(len(valid_fake), bool)])
    done, last_eval = False, time.time()
    while not done:
        elapsed = time.time() - started
        hard = elapsed >= plain_s
        pick = rng.permutation(n)[:chunk]
        fake = base.sample(train["mode"][pick], train["root"][pick], train["qual"][pick], rng)
        if hard:  # a quarter of the negatives come from the critic-tilted sampler
            m = chunk // 4
            critic.eval()
            beta = rng.uniform(0.2, 2.0, m)
            fake[:m] = guided_samples(base, critic, train["mode"][pick[:m]], train["root"][pick[:m]], train["qual"][pick[:m]], beta, gen, device)  # fmt: skip
            critic.train()
            if device.type == "mps":
                torch.mps.empty_cache()
        real_pick = rng.permutation(n)[:chunk]
        order = rng.permutation(chunk)
        for i in range(0, chunk, batch):
            frac = (time.time() - started) / total_s
            if frac >= 1:
                done = True
                break
            for group in opt.param_groups:
                group["lr"] = 2e-3 * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
            r, f = real_pick[i : i + batch], pick[order[i : i + batch]]
            tok = np.concatenate([train["tok"][r], fake[order[i : i + batch]]])
            rows_ = np.concatenate([r, f])
            lab = torch.zeros(len(tok), SLOTS, device=device)
            lab[: len(r)] = 1
            logit, _ = critic(*(torch.as_tensor(x, device=device) for x in (tok, train["root"][rows_], train["qual"][rows_], train["mode"][rows_])))  # fmt: skip
            loss = loss_fn(logit, lab)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
            step += 1
        if not done and time.time() - last_eval < 30:
            continue
        last_eval = time.time()
        logit, acc = evaluate(v_tok, v_lab)
        bce = float(np.mean(np.logaddexp(0, np.where(v_lab[:, None], -logit, logit))))
        row = {
            "seconds": round(time.time() - started),
            "steps": step,
            "hard": bool(hard),
            "train_loss": round(loss.item(), 4),
            "valid_bce": round(bce, 4),
            "valid_acc_by_bar": [round(float(acc[8 * b + 7]), 3) for b in range(8)],
        }
        rows.append(row)
        print(name, json.dumps(row), flush=True)
    log[name] = {"seed": seed, "plain_seconds": plain_s, "hard_seconds": hard_s, "parameters": sum(p.numel() for p in critic.parameters()), "curve": rows}  # fmt: skip
    critic = critic.cpu().eval()
    torch.save(critic.state_dict(), MODELS / f"{name}.pt")
    return critic


def main() -> None:
    started = time.time()
    log: dict = {}
    train, valid = prepare("train"), prepare("valid")
    log["data"] = {"train": len(train["tok"]), "valid": len(valid["tok"]), "train_kept": train["kept"], "valid_kept": valid["kept"]}  # fmt: skip
    print("data", log["data"], flush=True)
    base = fit_base(train, valid, log)
    base.save(MODELS / "base.npz")
    print("base done", round(time.time() - started), "s", flush=True)
    if sys.argv[1:] == ["base"]:
        return

    import torch

    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    plain_s, hard_s, b_s = (float(x) for x in sys.argv[1:4]) if len(sys.argv) >= 4 else (390.0, 390.0, 270.0)
    valid_fake = base.sample(valid["mode"], valid["root"], valid["qual"], np.random.default_rng(7))
    train_critic("critic", base, train, valid, valid_fake, 1, plain_s, hard_s, log, device)
    train_critic("critic_b", base, train, valid, valid_fake, 2, b_s, 0.0, log, device)
    log["total_seconds"] = round(time.time() - started)
    (MODELS / "train_log.json").write_text(json.dumps(log, indent=1))
    print("total", log["total_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
