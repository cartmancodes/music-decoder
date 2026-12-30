"""Train the phrase model on POP909 (and optionally more songs) and save the weights file.

torch is needed.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from music_decoder.compose.phrase_model import (
    ALL_HELD_OUT,
    PhraseMeta,
    PhraseModelError,
    init_arrays,
    make_net,
    save_phrase_model,
)
from music_decoder.compose.phrase_tokens import (
    CONDITION_KEYS,
    CONTEXT_SLOTS,
    SLOTS_PER_BAR,
    Encoded,
    eighth_only,
    encode_song,
    figure_hashes,
    phrase_starts,
    song_relative_pitches,
)
from music_decoder.compose.tune_corpus import Song, read_song
from music_decoder.compose.tune_metrics import WINDOW_BARS

SPLIT_SEED = 909
COVER = 0.995
BATCH = 32
LR = 1e-3
DROPOUT = 0.1
EVAL_EVERY = 250
SOURCES = [
    "POP909 (Wang, Chen, Jiang, Dai, Xia et al., ISMIR 2020), "
    "cleaned release pop909-hsa by Shuqi Dai"
]
LICENCE = "MIT"
YOUTUBE_LICENCE = "POP909: MIT; YouTube-derived melodies: not redistributed"
MIN_AIMED_WINDOWS = 30  # fewer aimed held-out windows in a mode: that mode uses all of them

Span = tuple[npt.NDArray[np.int64], dict[str, npt.NDArray[np.int64]]]


@dataclass(frozen=True)
class _Piece:
    song: Song
    enc: Encoded
    starts: list[int]


def split(names: Sequence[str], seed: int) -> dict[str, list[str]]:
    """80/10/10 train/valid/held-out by song, in a seeded order."""
    order = np.random.default_rng(seed).permutation(len(names))
    n_tr, n_va = int(0.8 * len(names)), int(0.1 * len(names))

    def pick(idx: npt.NDArray[np.int64]) -> list[str]:
        return [names[int(i)] for i in idx]

    return {
        "train": pick(order[:n_tr]),
        "valid": pick(order[n_tr : n_tr + n_va]),
        "heldout": pick(order[n_tr + n_va :]),
    }


def split_aimed(
    names: Sequence[str], aim: Callable[[str], bool], seed: int
) -> dict[str, list[str]]:
    """The aimed names half to train (rounded down) and half to held-out, in a seeded order;
    every other name through :func:`split`. With no aimed name, exactly :func:`split`'s parts.
    """
    aimed = [n for n in names if aim(n)]
    order = [aimed[int(i)] for i in np.random.default_rng(seed).permutation(len(aimed))]
    half = len(aimed) // 2
    rest = split([n for n in names if not aim(n)], seed)
    return {
        "train": order[:half] + rest["train"],
        "valid": rest["valid"],
        "heldout": order[half:] + rest["heldout"],
    }


def pitch_range(values: npt.NDArray[np.int64], cover: float = COVER) -> tuple[int, int]:
    """The narrowest [lo, hi] holding at least ``cover`` of ``values``."""
    vals = np.sort(np.asarray(values))
    need = math.ceil(cover * len(vals))
    widths = vals[need - 1 :] - vals[: len(vals) - need + 1]
    i = int(np.argmin(widths))
    return int(vals[i]), int(vals[i + need - 1])


def youtube_source(n_songs: int) -> str:
    """The sources line for ``n_songs`` corpus songs."""
    return (
        "YouTube songs passing the good-song bar (>=100:1 likes:dislikes, >=50,000 views, "
        f"Return YouTube Dislike), melodies extracted locally; {n_songs} songs"
    )


def pop909_songs(root: Path) -> dict[str, Song]:
    """POP909's songs with notes, by folder name."""
    out = {}
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        song = read_song(d)
        if song is not None and song.notes:
            out[d.name] = song
    return out


def _spans(piece: _Piece, overlap: bool) -> list[Span]:
    """Spans of up to 32 bars from capital-letter phrase starts, with no out-of-range note."""
    tok, out, free = piece.enc.tokens, [], 0
    for b in piece.starts:
        if not overlap and b < free:
            continue
        a, e = b * SLOTS_PER_BAR, min(b * SLOTS_PER_BAR + CONTEXT_SLOTS, len(tok))
        if e - a < SLOTS_PER_BAR:
            continue
        if any(
            a // SLOTS_PER_BAR <= x < -(-e // SLOTS_PER_BAR) for x in piece.enc.out_of_range_bars
        ):
            continue
        out.append((tok[a:e], {k: v[a:e] for k, v in piece.enc.cond.items()}))
        free = e // SLOTS_PER_BAR
    return out


def _windows(piece: _Piece) -> list[tuple[int, Span]]:
    """Held-out 8-bar windows at phrase starts: eighth-only, in range."""
    out = []
    for b in piece.starts:
        if not eighth_only(piece.enc, b, WINDOW_BARS):
            continue
        if any(b <= x < b + WINDOW_BARS for x in piece.enc.out_of_range_bars):
            continue
        sl = slice(b * SLOTS_PER_BAR, (b + WINDOW_BARS) * SLOTS_PER_BAR)
        out.append((b, (piece.enc.tokens[sl], {k: v[sl] for k, v in piece.enc.cond.items()})))
    return out


def _batch(items: Sequence[Span], vocab: int, device: Any) -> tuple[Any, dict[str, Any], Any]:
    import torch

    t = max(len(tok) for tok, _ in items)
    prev = torch.full((len(items), t), vocab, dtype=torch.long)
    tgt = torch.full((len(items), t), -100, dtype=torch.long)
    cond = {k: torch.zeros((len(items), t), dtype=torch.long) for k in CONDITION_KEYS}
    for i, (tok, c) in enumerate(items):
        n = len(tok)
        tgt[i, :n] = torch.from_numpy(tok)
        prev[i, 1:n] = torch.from_numpy(tok[:-1])
        for k in CONDITION_KEYS:
            cond[k][i, :n] = torch.from_numpy(c[k])
    return prev.to(device), {k: v.to(device) for k, v in cond.items()}, tgt.to(device)


def _bits(net: Any, items: Sequence[Span], vocab: int, device: Any) -> tuple[float, list[float]]:
    """(bits per bar over all items, each item's bits per bar)."""
    import torch
    import torch.nn.functional as F

    net.eval()
    total, slots, each = 0.0, 0, []
    with torch.no_grad():
        for i in range(0, len(items), 64):
            prev, cond, tgt = _batch(items[i : i + 64], vocab, device)
            logp = F.log_softmax(net(prev, cond).float(), -1)
            m = tgt != -100
            b = -logp.gather(-1, tgt.clamp(min=0)[..., None])[..., 0] * m / math.log(2)
            total += float(b.sum())
            slots += int(m.sum())
            each += (b.sum(1) / (m.sum(1) / SLOTS_PER_BAR)).cpu().tolist()
    return total / max(slots / SLOTS_PER_BAR, 1e-9), each


def _train(
    arch: Mapping[str, int],
    train: list[Span],
    valid: list[Span],
    vocab: int,
    steps: int,
    seed: int,
    device: Any,
) -> Any:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net(arch, vocab, DROPOUT).to(device)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in init_arrays(arch, vocab, seed).items()})
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    prev_all, cond_all, tgt_all = _batch(train, vocab, device)
    best, best_state = math.inf, None
    for step in range(1, steps + 1):
        net.train()
        i = torch.as_tensor(rng.integers(len(train), size=BATCH), device=device)
        logits = net(prev_all[i], {k: v[i] for k, v in cond_all.items()})
        loss: Any = F.cross_entropy(
            logits.reshape(-1, vocab), tgt_all[i].reshape(-1), ignore_index=-100
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % EVAL_EVERY == 0 or step == steps:
            v, _ = _bits(net, valid, vocab, device)
            print(f"step {step} loss {loss.item():.3f} valid {v:.3f} bits/bar", flush=True)
            if v < best:
                best = v
                best_state = {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net


def _mode(cond: Mapping[str, npt.NDArray[np.int64]]) -> str:
    return "minor" if cond["mode"][0] else "major"


def _short_of_aim(
    windows: Mapping[str, Sequence[tuple[int, Span]]], aim: Callable[[str], bool]
) -> dict[str, int]:
    """Mode -> aimed window count, for each mode with held-out windows but fewer than
    MIN_AIMED_WINDOWS of them aimed: the modes :func:`_surprise` would fall back in."""
    every: Counter[str] = Counter()
    aimed: Counter[str] = Counter()
    for n, wins in windows.items():
        modes = [_mode(cond) for _, (_, cond) in wins]
        every.update(modes)
        if aim(n):
            aimed.update(modes)
    return {m: aimed[m] for m in ("major", "minor") if every[m] and aimed[m] < MIN_AIMED_WINDOWS}


def _surprise(
    windows: Sequence[tuple[str, bool, float]], aimed: bool
) -> tuple[dict[str, tuple[float, float]], str]:
    """(mode -> (median, IQR) of bits per bar, what set them) from (mode, aimed, bits) windows.

    With ``aimed``, a mode with fewer than MIN_AIMED_WINDOWS aimed windows uses all of its
    windows, and the description names it (or says every mode did).
    """
    surprise, fell_back = {}, []
    for mode in ("major", "minor"):
        every = [bits for m, _, bits in windows if m == mode]
        chosen = [bits for m, hit, bits in windows if m == mode and hit]
        if aimed and len(chosen) < MIN_AIMED_WINDOWS and every:
            chosen = every
            fell_back.append(mode)
        if chosen:
            surprise[mode] = (
                float(np.median(chosen)),
                float(np.subtract(*np.percentile(chosen, [75, 25]))),
            )
    if not aimed:
        return surprise, ALL_HELD_OUT
    if fell_back and set(fell_back) == set(surprise):
        return (
            surprise,
            f"{ALL_HELD_OUT} (fewer than {MIN_AIMED_WINDOWS} aimed windows in every mode)",
        )
    note = "aimed held-out songs"
    if fell_back:
        note += (
            f"; {ALL_HELD_OUT} for {' and '.join(fell_back)}"
            f" (fewer than {MIN_AIMED_WINDOWS} aimed windows)"
        )
    return surprise, note


def build(
    root: Path,
    out: Path,
    *,
    arch: Mapping[str, int],
    steps: int,
    seed: int,
    temperature: float,
    nucleus: float,
    figure_length: int,
    device: str | None = None,
) -> PhraseMeta:
    """Train on POP909's songs (see :func:`build_songs`)."""
    return build_songs(
        pop909_songs(root),
        out,
        aim=None,
        sources=SOURCES,
        licence=LICENCE,
        arch=arch,
        steps=steps,
        seed=seed,
        temperature=temperature,
        nucleus=nucleus,
        figure_length=figure_length,
        device=device,
    )


def build_songs(
    songs: Mapping[str, Song],
    out: Path,
    *,
    aim: Callable[[str], bool] | None,
    sources: Sequence[str],
    licence: str,
    arch: Mapping[str, int],
    steps: int,
    seed: int,
    temperature: float,
    nucleus: float,
    figure_length: int,
    device: str | None = None,
    require_aim: bool = False,
    train_only: Mapping[str, Song] | None = None,
) -> PhraseMeta:
    """Split, measure the pitch range, train, measure, and save the weights file.

    With ``aim``, the songs it accepts are split by :func:`split_aimed` and the surprise
    target comes from the held-out ones (all held-out songs when ``aim`` is None); see
    :func:`_surprise` for a mode with too few. With ``require_aim`` such a mode is instead a
    PhraseModelError, raised before training, and nothing is written.

    ``train_only`` songs join the training part (and the copy-check figures) after the split
    and the pitch range are made without them, so the vocabulary and the scored validation and
    held-out passages are those of a run without them. A name in both sets is a
    PhraseModelError, raised before training.
    """
    import torch

    if require_aim and aim is None:
        raise ValueError("require_aim needs an aim")
    dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    songs = {n: s for n, s in songs.items() if s.notes}
    extra = {n: s for n, s in (train_only or {}).items() if s.notes}
    if both := sorted(songs.keys() & extra.keys()):
        raise PhraseModelError(
            f"{len(both)} songs are in both the corpus and the train-only set (first: {both[0]})"
        )
    names = sorted(songs)
    parts = split(names, SPLIT_SEED) if aim is None else split_aimed(names, aim, SPLIT_SEED)
    lo, hi = pitch_range(np.concatenate([song_relative_pitches(songs[n]) for n in parts["train"]]))
    parts["train"] = parts["train"] + sorted(extra)
    songs = {**songs, **extra}
    vocab = hi - lo + 2
    pieces = {n: _Piece(s, encode_song(s, lo, hi), phrase_starts(s)) for n, s in songs.items()}
    windows = {n: _windows(pieces[n]) for n in parts["heldout"]}
    if require_aim and aim is not None and (short := _short_of_aim(windows, aim)):
        counts = ", ".join(f"{m} {k}" for m, k in short.items())
        raise PhraseModelError(
            f"too few aimed held-out windows to aim the surprise target ({counts};"
            f" {MIN_AIMED_WINDOWS} needed in each mode): no weights written"
        )
    train = [x for n in parts["train"] for x in _spans(pieces[n], overlap=True)]
    valid = [x for n in parts["valid"] for x in _spans(pieces[n], overlap=False)] or train
    held = [x for n in parts["heldout"] for x in _spans(pieces[n], overlap=False)] or valid
    net = _train(dict(arch), train, valid, vocab, steps, seed, dev)
    heldout_bits, _ = _bits(net, held, vocab, dev)
    scored: list[tuple[str, bool, float]] = []  # (mode, aimed, bits per bar) per window
    for n, wins in windows.items():
        if wins:
            _, each = _bits(net, [w for _, w in wins], vocab, dev)
            hit = aim is None or aim(n)
            for (_, (_, cond)), bits in zip(wins, each, strict=True):
                scored.append((_mode(cond), hit, bits))
    surprise, aim_note = _surprise(scored, aimed=aim is not None)
    figures = np.concatenate(
        [
            figure_hashes(
                [x.onset for x in songs[n].notes], [x.pitch for x in songs[n].notes], figure_length
            )
            for n in parts["train"]
        ]
    )
    meta = PhraseMeta(
        sources=list(sources),
        licence=licence,
        split_seed=SPLIT_SEED,
        pitch_lo=lo,
        pitch_hi=hi,
        arch=dict(arch),
        heldout_bits=float(heldout_bits),
        surprise=surprise,
        figure_length=figure_length,
        temperature=temperature,
        nucleus=nucleus,
        aim=aim_note,
    )
    arrays = {k: v.detach().cpu().float().numpy() for k, v in net.state_dict().items()}
    save_phrase_model(Path(out), arrays, meta, figures)
    return meta
