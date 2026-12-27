"""Write 50 tunes per test piece with the two-stage transformer: the rhythm first, then the
pitches on that rhythm (the CMT design). Needs the models and sampler.json written by train.py.

    python spikes/melody_algos/rhythm_pitch_transformer/generate.py            # tunes.jsonl
    python spikes/melody_algos/rhythm_pitch_transformer/generate.py --samples  # feature-1..3.mp3
    python spikes/melody_algos/rhythm_pitch_transformer/generate.py --report   # own statistics

Tune k of a piece draws all its random numbers from ``numpy.random.default_rng(seed * 1000 + k)``.
Nothing here reads the judge.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train as T  # noqa: E402
from common import contract, data  # noqa: E402

OUT = contract.ROOT / "out" / T.ALGO
LAST = (T.N_SLOTS // T.BAR - 1) * T.BAR  # slot 56: the held cadence note
MIN_ONSETS = contract.MIN_NOTES - 1  # sampled notes needed before the cadence note
WINDOW = None  # optional (lowest, highest) sampled pitch relative to spec.anchor, e.g. (-5, 14);
# off: without it 4 of the 400 tunes needed a pitch redraw to be readable, so the redraw is enough
SPAN = 19  # a span the own statistics count (98.7% of training passages are narrower or equal)
REDRAWS = {"rhythm": 0, "pitch": 0}  # counted over a run, printed with the tunes
HAND_BAR = (1, 0, 1, 1, 0, 1, 1, 0)  # feature sample 3: long-short-long-short-long, every bar
PIECE_12, PIECE_3 = 1, 5  # the pieces of feature samples 1-2 and 3


def piece_cond(spec: contract.Spec, n: int) -> torch.Tensor:
    codes = spec.bar_chord_codes()
    root = np.repeat([c[0] for c in codes], T.BAR)[None].repeat(n, 0)
    quality = np.repeat([c[1] for c in codes], T.BAR)[None].repeat(n, 0)
    mode = np.full(n, 0 if spec.mode == "major" else 1)
    return torch.from_numpy(T.conditioning(root, quality, mode, np.full(n, spec.tempo))).long()


def draw_rhythms(rhythm, cond, rngs, sampler: str) -> torch.Tensor:
    """Onsets [n, 64]: seven sampled bars and the cadence onset. A rhythm with too few notes
    for the contract is drawn again from the same tune's random stream."""
    onset = torch.zeros(cond.shape[:2], dtype=torch.long)
    pending = list(range(len(rngs)))
    for _ in range(50):
        if not pending:
            break
        u = torch.from_numpy(np.stack([rngs[i].random(LAST) for i in pending]))
        drawn = T.sample_rhythm(rhythm, cond[pending], u, sampler, n_slots=LAST)
        onset[pending] = drawn
        pending = [i for i, row in zip(pending, drawn) if int(row.sum()) < MIN_ONSETS]
        REDRAWS["rhythm"] += len(pending)
    if pending:
        raise SystemExit(f"no rhythm with {MIN_ONSETS} notes after 50 draws")
    onset[:, LAST] = 1
    return onset


def to_tune(spec: contract.Spec, onset_row, tok_row) -> list[list[int]] | None:
    """The sampled notes and the cadence note: the contract's cadence pitch class in the octave
    nearest the previous note that leaves the tune readable by the judges (the tonic at or below
    the tune's median, -12..+17 from it). None when no octave does."""
    tune = [[t, spec.anchor + contract.REL_LO + int(tok_row[t])] for t in range(LAST) if int(onset_row[t])]
    body, prev = [p for _, p in tune], tune[-1][1]
    pc = spec.cadence_pitch(prev) % 12
    pool = [p for p in range(spec.anchor + contract.REL_LO, spec.anchor + contract.REL_HI + 1) if p % 12 == pc]
    for p in sorted(pool, key=lambda p: (abs(p - prev), p)):
        if contract.readable(spec, body + [p]):
            return tune + [[LAST, p]]
    return None


def draw_tunes(pitch, spec: contract.Spec, cond, onset, rngs, sampler: str):
    """(pitch tokens [n, 64], tunes): pitches drawn on the given rhythms inside WINDOW. A tune
    the judges could not read has its pitches drawn again from the same tune's random stream."""
    tok = torch.full_like(onset, T.NO_PITCH)
    tunes: list = [None] * len(rngs)
    pending = list(range(len(rngs)))
    for _ in range(50):
        if not pending:
            break
        u = torch.from_numpy(np.stack([rngs[i].random(LAST) for i in pending]))
        drawn = T.sample_pitch(pitch, cond[pending], onset[pending], u, sampler, n_slots=LAST, window=WINDOW)
        tok[pending] = drawn
        for i, row in zip(pending, drawn):
            tunes[i] = to_tune(spec, onset[i], row)
        pending = [i for i in pending if tunes[i] is None]
        REDRAWS["pitch"] += len(pending)
    if pending:
        raise SystemExit("no readable tune after 50 pitch draws")
    return tok, tunes


def generate_piece(models, choice: dict, spec: contract.Spec, ks):
    rhythm, pitch = models
    rngs = [np.random.default_rng(spec.seed * 1000 + k) for k in ks]
    cond = piece_cond(spec, len(rngs))
    onset = draw_rhythms(rhythm, cond, rngs, choice["rhythm"])
    tok, tunes = draw_tunes(pitch, spec, cond, onset, rngs, choice["pitch"])
    return cond, onset, tok, tunes


def checked(spec: contract.Spec, tune: list[list[int]]) -> list[list[int]]:
    bad = contract.problems(spec, tune)
    if bad:
        raise SystemExit(f"piece {spec.index}: {bad}")
    return tune


def write_tunes(models, choice: dict) -> None:
    start, rows = time.time(), []
    for spec in contract.pieces():
        *_, tunes = generate_piece(models, choice, spec, range(contract.TUNES_PER_PIECE))
        rows += [{"piece": spec.index, "k": k, "tune": checked(spec, t)} for k, t in enumerate(tunes)]
    contract.write_tunes(OUT / "tunes.jsonl", rows)
    print(len(rows), "tunes in", round(time.time() - start, 1), "s; samplers", choice, "; redraws", REDRAWS, flush=True)


# ---------------------------------------------------------------- feature samples


@torch.no_grad()
def own_bits(models, cond, onset, tok) -> tuple[np.ndarray, np.ndarray]:
    """Per tune, over the seven sampled bars: rhythm bits per slot and pitch bits per note."""
    rhythm, pitch = models
    r = F.binary_cross_entropy_with_logits(rhythm(cond, onset), onset.float(), reduction="none")
    noted = tok[:, :LAST] < T.N_PITCH
    logits = pitch(cond, onset, tok)[:, :LAST]
    nll = F.cross_entropy(logits.transpose(1, 2), tok[:, :LAST].clamp(max=T.N_PITCH - 1), reduction="none")
    p = (nll * noted).sum(1) / noted.sum(1)
    return (r[:, :LAST].mean(1) / T.LN2).numpy(), (p / T.LN2).numpy()


def write_samples(models, choice: dict) -> None:
    from common.render import render_mp3

    _, pitch = models
    spec = contract.pieces()[PIECE_12]
    cond, onset, tok, tunes = generate_piece(models, choice, spec, range(contract.TUNES_PER_PIECE))
    _, bits = own_bits(models, cond, onset, tok)
    k = int(np.argsort(bits, kind="stable")[len(bits) // 2])  # the model's own median tune
    render_mp3(spec, tunes[k], OUT / "samples/feature-1.mp3")
    print(f"feature-1: piece {spec.index} tune {k}, pitch {bits[k]:.2f} bits/note (median of 50)", tunes[k])

    rng = np.random.default_rng(spec.seed * 1000 + 500 + k)  # a second pitch stream for tune k
    _, (second,) = draw_tunes(pitch, spec, cond[k : k + 1], onset[k : k + 1], [rng], choice["pitch"])
    checked(spec, second)
    same = sum(a == b for a, b in zip(tunes[k][:-1], second[:-1]))
    render_mp3(spec, second, OUT / "samples/feature-2.mp3")
    print(f"feature-2: same rhythm, second pitch draw; {same} of {len(second) - 1} pitches equal", second)

    spec = contract.pieces()[PIECE_3]
    hand = torch.tensor([HAND_BAR * (LAST // T.BAR) + (1,) + (0,) * (T.BAR - 1)])
    rng = np.random.default_rng(spec.seed * 1000 + 900)
    _, (third,) = draw_tunes(pitch, spec, piece_cond(spec, 1), hand, [rng], choice["pitch"])
    checked(spec, third)
    render_mp3(spec, third, OUT / "samples/feature-3.mp3")
    print(f"feature-3: piece {spec.index}, hand rhythm {HAND_BAR} in every bar", third)


# ---------------------------------------------------------------- own statistics

CHORD = {0: (0, 4, 7), 1: (0, 3, 7), 2: (0, 4, 7, 11), 3: (0, 3, 7, 10), 4: (0, 4, 7, 10),
         5: (0, 3, 6), 6: (0, 5, 7), 7: (0, 4, 8)}  # fmt: skip
SCALE = {0: (0, 2, 4, 5, 7, 9, 11), 1: (0, 2, 3, 5, 7, 8, 10)}
NONE = data.NO_ONSET


def statistics(pitch: np.ndarray, root: np.ndarray, quality: np.ndarray, mode: np.ndarray) -> dict:
    """Statistics of the first seven bars. ``pitch`` [N, 56] relative to the anchor or NONE."""
    on = pitch != NONE
    member = np.zeros((10, 12), dtype=bool)
    for q, steps in CHORD.items():
        member[q, list(steps)] = True
    in_scale = np.zeros((2, 12), dtype=bool)
    for m, steps in SCALE.items():
        in_scale[m, list(steps)] = True
    known = on & (quality < 8)
    chord_tone = member[quality, (pitch - root) % 12]
    scale_tone = in_scale[mode[:, None], pitch % 12]
    moves, spans, bar_rep, rhythm_rep = [], [], [], []
    for row in pitch:
        notes = row[row != NONE].astype(int)
        if len(notes) < 2:
            continue
        moves.append(np.abs(np.diff(notes)))
        spans.append(notes.max() - notes.min())
        bars = [tuple(row[b : b + T.BAR]) for b in range(0, LAST, T.BAR)]
        shapes = [tuple(x != NONE for x in bar) for bar in bars]
        bar_rep.append(np.mean([bars[i] in bars[:i] for i in range(1, len(bars))]))
        rhythm_rep.append(np.mean([shapes[i] in shapes[:i] for i in range(1, len(bars))]))
    moves = np.concatenate(moves)
    return {
        "notes in 7 bars": on.sum(1).mean(),
        "onsets on the beat (share)": on[:, ::2].sum() / on.sum(),
        "chord tones (share)": chord_tone[known].mean(),
        "scale tones (share)": scale_tone[on].mean(),
        "mean interval (semitones)": moves.mean(),
        "repeated notes (share)": (moves == 0).mean(),
        "steps of 1-2 (share)": ((moves > 0) & (moves <= 2)).mean(),
        "leaps of 5+ (share)": (moves >= 5).mean(),
        "span (semitones)": np.mean(spans),
        "span of 19 or more (share)": np.mean(np.array(spans) >= SPAN),
        "bars equal to an earlier bar (share)": np.mean(bar_rep),
        "bar rhythms equal to an earlier bar's (share)": np.mean(rhythm_rep),
    }


def longest_shared(pitch: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Per row of ``pitch``: the most notes in one unbroken stretch of slots that is identical
    (same slots, same relative pitches) to some training passage at the same position."""
    out = []
    for row in pitch:
        run = np.zeros(train.shape[0], dtype=np.int16)
        best = np.zeros_like(run)
        for t in range(row.shape[0]):
            run = (run + (row[t] != NONE)) * (train[:, t] == row[t])
            np.maximum(best, run, out=best)
        out.append(int(best.max()))
    return np.array(out)


def report() -> None:
    specs = contract.pieces()
    rows = contract.read_tunes(OUT / "tunes.jsonl")
    n = len(rows)
    pitch = np.full((n, LAST), NONE, dtype=np.int64)
    root, quality = np.zeros((n, LAST), dtype=np.int64), np.zeros((n, LAST), dtype=np.int64)
    mode = np.zeros(n, dtype=np.int64)
    for i, row in enumerate(rows):
        spec = specs[row["piece"]]
        for slot, p in row["tune"][:-1]:
            pitch[i, slot] = p - spec.anchor
        codes = spec.bar_chord_codes()[: LAST // T.BAR]
        root[i], quality[i] = np.repeat([c[0] for c in codes], T.BAR), np.repeat([c[1] for c in codes], T.BAR)
        mode[i] = 0 if spec.mode == "major" else 1
    v, tr = data.windows("valid"), data.windows("train")
    cut = lambda w, k: w[k][:, :LAST].astype(np.int64)  # noqa: E731
    ours = statistics(pitch, root, quality, mode)
    real = statistics(cut(v, "pitch"), cut(v, "root"), cut(v, "quality"), v["mode"].astype(np.int64))
    print(f"{'own statistic (first seven bars)':48s} {'tunes':>8s} {'valid':>8s}")
    for key in ours:
        print(f"{key:48s} {ours[key]:8.3f} {real[key]:8.3f}")
    tunes = [json.dumps(r["tune"]) for r in rows]
    shapes = [tuple(s for s, _ in r["tune"]) for r in rows]
    print("distinct tunes", len(set(tunes)), "of", n, "| distinct rhythms", len(set(shapes)))
    train = cut(tr, "pitch")
    pick = np.random.default_rng(0).permutation(v["pitch"].shape[0])[:n]
    for name, arr in (("tunes", pitch), ("valid", cut(v, "pitch")[pick])):
        shared = longest_shared(arr, train)
        notes = (arr != NONE).sum(1)
        print(f"longest stretch shared with a training passage, notes ({name}): median "
              f"{np.median(shared):.0f}, 95th pct {np.percentile(shared, 95):.0f}, max {shared.max()}; "
              f"tunes sharing half their notes or more: {(shared >= notes / 2).mean():.3f}")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.report:
        report()
    else:
        models = T.load_models()  # on the CPU, in eval mode
        choice = json.loads((T.MODELS / "sampler.json").read_text())
        choice = {"rhythm": choice["rhythm"], "pitch": choice["pitch"]}
        write_samples(models, choice) if args.samples else write_tunes(models, choice)
