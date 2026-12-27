"""chord_vae: write 50 tunes per test piece by drawing latents from the prior and decoding.

    python spikes/melody_algos/chord_vae/generate.py             # writes out/chord_vae/tunes.jsonl
    python spikes/melody_algos/chord_vae/generate.py --samples   # also renders the three feature samples

A tune is four 2-bar segments. Each segment has a rhythm latent and a pitch latent, each N(0, I)
on its own; ``train.Link`` relates the four segments of a tune (see NOTES.md). The decoder runs
on the CPU and every random number of tune k comes from ``default_rng(spec.seed * 1000 + k)``.
Reads only the contract and this folder's model: not the judge.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train as T  # noqa: E402
from common import contract  # noqa: E402

OUT = contract.ROOT / "out/chord_vae"
TEMP_R, TEMP_P = 1.0, 1.0  # decoder temperatures, chosen by `train.py tune` (NOTES.md)
MAX_TRIES = 200
# relative pitches the decoder may write: above READ_HI no judge reads the note
ALLOW = torch.tensor([i + contract.REL_LO <= contract.READ_HI for i in range(T.N_PITCH)])


def piece_chords(spec: contract.Spec) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """root [4, 16], quality [4, 16] and mode [] of a test piece, as the training data codes them."""
    codes = np.repeat(np.array(spec.bar_chord_codes()), contract.SLOTS_PER_BAR, axis=0)  # [64, 2]
    root = torch.from_numpy(codes[:, 0].reshape(T.N_SEG, T.SEG)).long()
    qual = torch.from_numpy(codes[:, 1].reshape(T.N_SEG, T.SEG)).long()
    return root, qual, torch.tensor(int(spec.mode == "minor"))


def to_tune(spec: contract.Spec, tok4: np.ndarray) -> list[list[int]]:
    """Seven decoded bars plus the held cadence note."""
    last = (spec.n_bars - 1) * contract.SLOTS_PER_BAR
    tok = tok4.reshape(-1)[:last]
    tune = [[int(s), int(spec.anchor + contract.REL_LO + tok[s])] for s in np.flatnonzero(tok != T.HOLD)]
    tune.append([last, spec.cadence_pitch(tune[-1][1] if tune else spec.anchor)])
    return tune


def decode(model, spec, draws, temp_r, temp_p) -> list[list[list[int]]]:
    root, qual, mode = piece_chords(spec)
    n = len(draws)
    tok = T.decode_tunes(
        model, draws, root.expand(n, T.N_SEG, T.SEG), qual.expand(n, T.N_SEG, T.SEG), mode.expand(n),
        temp_r, temp_p, ALLOW,
    )  # fmt: skip
    return [to_tune(spec, t) for t in tok]


def write_piece(model, link, spec, n, temp_r, temp_p):
    """Tunes 0..n-1 of a piece with the draws that made them. A draw whose tune breaks the
    contract (too few notes, unreadable range) is replaced by the next draw of the same generator."""
    rngs = [np.random.default_rng(spec.seed * 1000 + k) for k in range(n)]
    tunes: list = [None] * n
    kept: list = [None] * n
    tries = np.zeros(n, dtype=int)
    pending = list(range(n))
    while pending:
        draws = [link.draw(rngs[k]) for k in pending]
        for k, draw, tune in zip(pending, draws, decode(model, spec, draws, temp_r, temp_p)):
            tries[k] += 1
            if not contract.problems(spec, tune):
                tunes[k], kept[k] = tune, draw
            elif tries[k] >= MAX_TRIES:
                raise RuntimeError(f"piece {spec.index} tune {k}: no valid tune in {MAX_TRIES} draws")
        pending = [k for k in pending if tunes[k] is None]
    return tunes, kept, tries


def slerp(a: np.ndarray, b: np.ndarray, t: float = 0.5) -> np.ndarray:
    """Spherical interpolation per segment (rows), so the midpoint keeps a prior-like length."""
    out = np.empty_like(a)
    for i, (x, y) in enumerate(zip(a, b)):
        cos = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
        omega = np.arccos(np.clip(cos, -1.0, 1.0))
        out[i] = x if omega < 1e-6 else (np.sin((1 - t) * omega) * x + np.sin(t * omega) * y) / np.sin(omega)
    return out


def show(name: str, spec, tune) -> None:
    bars = [[] for _ in range(spec.n_bars)]
    for s, p in tune:
        bars[s // 8].append(f"{s % 8}:{p - spec.anchor:+d}")
    print(name, " | ".join(" ".join(b) for b in bars), flush=True)


def feature_samples(model, link, spec, tunes, kept, temp_r, temp_p) -> None:
    """(1) tune 0 of the piece as written; (2) its pitch latents with a second rhythm latent;
    (3) the midpoint of its latents and another tune's. Fixed choices, nothing is picked by ear."""
    from common.render import render_mp3

    out = OUT / "samples"
    first = kept[0]
    show("feature-1", spec, tunes[0])
    render_mp3(spec, tunes[0], out / "feature-1.mp3")
    # (2) same form, same pitch latents and pitch numbers; rhythm latents from a second generator
    rng = np.random.default_rng(spec.seed * 1000 + 900)
    for attempt in range(MAX_TRIES):
        other = link.draw(rng)
        z_r, u_r = other["z_r"].copy(), other["u_r"].copy()
        for k in range(T.N_SEG):  # keep tune 0's rhythm form
            z_r[k], u_r[k] = z_r[first["form"][k]], u_r[first["form"][k]]
        second = decode(model, spec, [{**first, "z_r": z_r, "u_r": u_r}], temp_r, temp_p)[0]
        if not contract.problems(spec, second):
            break
    print("feature-2: rhythm draw", attempt + 1, "problems", contract.problems(spec, second))
    show("feature-2", spec, second)
    render_mp3(spec, second, out / "feature-2.mp3")
    # (3) midpoint with the next tune of the piece that gives a valid tune
    for k in range(1, len(kept)):
        mid = {**first, "z_r": slerp(first["z_r"], kept[k]["z_r"]), "z_p": slerp(first["z_p"], kept[k]["z_p"])}
        third = decode(model, spec, [mid], temp_r, temp_p)[0]
        if not contract.problems(spec, third):
            break
    print("feature-3: midpoint of tunes 0 and", k, "problems", contract.problems(spec, third))
    show(f"tune {k}   ", spec, tunes[k])
    show("feature-3", spec, third)
    render_mp3(spec, third, out / "feature-3.mp3")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="final")
    p.add_argument("--n", type=int, default=contract.TUNES_PER_PIECE)
    p.add_argument("--temp-r", type=float, default=TEMP_R)
    p.add_argument("--temp-p", type=float, default=TEMP_P)
    p.add_argument("--samples", action="store_true", help="also render the three feature samples")
    p.add_argument("--sample-piece", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    start = time.time()
    model, _ = T.load(args.tag)
    link = T.Link(args.tag)
    rows, all_tries, per_piece = [], [], {}
    for spec in contract.pieces():
        tunes, kept, tries = write_piece(model, link, spec, args.n, args.temp_r, args.temp_p)
        per_piece[spec.index] = (spec, tunes, kept)
        all_tries.append(tries)
        for k, tune in enumerate(tunes):
            assert not contract.problems(spec, tune)
            rows.append({"piece": spec.index, "k": k, "tune": tune})
    contract.write_tunes(OUT / "tunes.jsonl", rows)
    tries = np.concatenate(all_tries)
    notes = [len(r["tune"]) for r in rows]
    print(f"{len(rows)} tunes in {time.time() - start:.1f} s; first draw kept for {(tries == 1).mean():.1%}, "
          f"most draws {tries.max()}, mean draws {tries.mean():.2f}; notes per tune {np.mean(notes):.1f} "
          f"({min(notes)}..{max(notes)})")  # fmt: skip
    if args.samples:
        feature_samples(model, link, *per_piece[args.sample_piece], args.temp_r, args.temp_p)


if __name__ == "__main__":
    main()
