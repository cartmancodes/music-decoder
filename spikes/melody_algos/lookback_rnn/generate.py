"""Write the 400 tunes of the Lookback RNN (and, for the comparison, of the model without it).

    python spikes/melody_algos/lookback_rnn/generate.py                 # out/lookback_rnn/tunes.jsonl
    python spikes/melody_algos/lookback_rnn/generate.py --model basic   # out/lookback_rnn/ablation/tunes_basic.jsonl
    python spikes/melody_algos/lookback_rnn/generate.py --stats         # bar-rhythm repetition of both files
    python spikes/melody_algos/lookback_rnn/generate.py --samples       # the three feature samples

Tune k of a piece is sampled on the CPU from ``numpy.random.default_rng(spec.seed * 1000 + k)``,
slot by slot for seven bars, at the temperature ``train.py sampling`` chose; the eighth bar is the
contract's held cadence note. A draw that breaks the contract (too few notes, or a range the
judges cannot read) is thrown away and the same generator draws again.

Reads no judge: only ``common.contract``, the two trained models and ``sampling.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import contract  # noqa: E402

import train as T  # noqa: E402

OUT = contract.ROOT / "out/lookback_rnn"
FILES = {"lookback": OUT / "tunes.jsonl", "basic": OUT / "ablation/tunes_basic.jsonl"}
BODY = (contract.pieces()[0].n_bars - 1) * T.BAR  # 56 slots are sampled
MAX_DRAWS = 200
SAMPLE_PIECE = 1
# A two-bar opening for feature 3, as pitches relative to the tonic per eighth slot (None = no
# onset): mi . so . la so . mi | re . mi . do . . .
OPENING = [4, None, 7, None, 9, 7, None, 4, 2, None, 4, None, 0, None, None, None]


@torch.no_grad()
def draw(model: T.Net, cond: dict, rng: np.random.Generator, temperature: float, primer=()):
    """One free-running draw of ``BODY`` slots: tokens and the slots a repeat label wrote."""
    tok = torch.zeros(1, T.N_SLOTS, dtype=torch.long)
    state, by_repeat = None, np.zeros(BODY, dtype=bool)
    for t in range(BODY):
        logits, state = model(T.build_inputs(tok, cond, model.lookback)[:, t : t + 1], state)
        if t < len(primer):
            tok[0, t] = int(primer[t])
            continue
        if model.lookback:
            logits = T.mask_labels(logits, t)
        p = torch.softmax(logits[0, 0].double() / temperature, -1).numpy()
        pick = int(rng.choice(len(p), p=p / p.sum()))
        if pick >= T.V:
            by_repeat[t] = True
            pick = int(tok[0, t - (T.BAR if pick == T.REP1 else 2 * T.BAR)])
        tok[0, t] = pick
    return tok[0, :BODY].numpy(), by_repeat


def to_tune(spec: contract.Spec, tok: np.ndarray) -> list[list[int]]:
    tune = [[int(s), int(spec.anchor + contract.REL_LO + tok[s] - 1)] for s in np.flatnonzero(tok)]
    tune.append([BODY, int(spec.cadence_pitch(tune[-1][1] if tune else spec.anchor))])
    return tune


def write_one(model, spec, cond, seed: int, temperature: float, primer=()):
    """The first draw of this seed's generator that meets the contract."""
    rng = np.random.default_rng(seed)
    thrown: list[str] = []
    for _ in range(MAX_DRAWS):
        tok, by_repeat = draw(model, cond, rng, temperature, primer)
        tune = to_tune(spec, tok)
        why = contract.problems(spec, tune)
        if not why:
            return tune, tok, by_repeat, thrown
        thrown += why
    raise RuntimeError(f"piece {spec.index} seed {seed}: no valid tune in {MAX_DRAWS} draws ({why})")


def grid(tune) -> np.ndarray:
    """A tune's seven sampled bars per slot: the pitch where a note starts, else 0."""
    g = np.zeros(BODY, dtype=np.int64)
    for s, p in tune:
        if s < BODY:
            g[s] = p
    return g


def generate(name: str) -> None:
    began = time.time()
    model = T.load_model(name)
    temperature = json.loads((T.MODELS / "sampling.json").read_text())[name]["temperature"]
    rows, draws, rep_slots, rep_onsets, notes, reasons = [], [], 0, 0, 0, {}
    for spec in contract.pieces():
        cond = T.spec_cond(spec)
        for k in range(contract.TUNES_PER_PIECE):
            tune, tok, by_repeat, thrown = write_one(model, spec, cond, spec.seed * 1000 + k, temperature)
            rows.append({"piece": spec.index, "k": k, "tune": tune})
            draws.append(len(thrown))
            for why in thrown:
                reasons[why] = reasons.get(why, 0) + 1
            rep_slots += int(by_repeat.sum())
            rep_onsets += int((by_repeat & (tok > 0)).sum())
            notes += int((tok > 0).sum())
    assert all(not contract.problems(contract.pieces()[r["piece"]], r["tune"]) for r in rows)
    contract.write_tunes(FILES[name], rows)
    info = {
        "model": name, "temperature": temperature, "tunes": len(rows),
        "seconds": round(time.time() - began, 1),
        "tunes_needing_a_second_draw": int(sum(d > 0 for d in draws)),
        "most_draws_thrown_away_for_one_tune": int(max(draws)),
        "reasons_of_thrown_draws": reasons,
        "notes_per_tune": notes / len(rows) + 1,
        "slots_written_by_a_repeat_label": rep_slots / (len(rows) * BODY),
        "notes_written_by_a_repeat_label": rep_onsets / max(notes, 1),
        "distinct_tunes": len({json.dumps(r["tune"]) for r in rows}),
    }  # fmt: skip
    (OUT / f"generation_{name}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def stats() -> None:
    out = {}
    for name, path in FILES.items():
        rows = contract.read_tunes(path)
        tok = np.stack([grid(r["tune"]) for r in rows])
        out[name] = {k: float(v) for k, v in T.rhythm_repeat_share(tok).items()}
        out[name]["by_piece_one_or_two_back"] = [
            round(float(T.rhythm_repeat_share(tok[[r["piece"] == i for r in rows]])["one_or_two_back"]), 3)
            for i in range(len(contract.pieces()))
        ]
    sampling = json.loads((T.MODELS / "sampling.json").read_text())
    out["real_validation_passages"] = sampling["real_valid_rhythm_repeat_all"]
    (OUT / "repetition.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def samples() -> None:
    from common.render import render_mp3

    spec = contract.pieces()[SAMPLE_PIECE]
    files = {n: [r for r in contract.read_tunes(p) if r["piece"] == spec.index] for n, p in FILES.items()}
    # the look-back tune of this piece with the most typical amount of rhythm repetition:
    # its own share nearest to the mean over the piece's 50 tunes (lowest k on a tie)
    share = [T.rhythm_repeat_share(grid(r["tune"])[None])["one_or_two_back"] for r in files["lookback"]]
    k = int(np.argmin(np.abs(np.array(share) - np.mean(share))))
    temperature = json.loads((T.MODELS / "sampling.json").read_text())["lookback"]["temperature"]
    primer = [0 if p is None else p - contract.REL_LO + 1 for p in OPENING]
    primed, _, by_repeat, thrown = write_one(
        T.load_model("lookback"), spec, T.spec_cond(spec), spec.seed * 1000 + k, temperature, primer
    )
    tunes = {1: files["lookback"][k]["tune"], 2: files["basic"][k]["tune"], 3: primed}
    info = {"piece": spec.index, "k": k, "rhythm_repeat_share_of_feature_1": float(share[k]),
            "piece_mean": float(np.mean(share)), "feature_3_draws_thrown_away": len(thrown),
            "feature_3_slots_by_repeat_label": int(by_repeat.sum()), "tunes": tunes}  # fmt: skip
    for i, tune in tunes.items():
        assert not contract.problems(spec, tune)
        info[f"feature_{i}_rhythm_repeat"] = float(T.rhythm_repeat_share(grid(tune)[None])["one_or_two_back"])
        render_mp3(spec, tune, OUT / f"samples/feature-{i}.mp3")
    (OUT / "samples/samples.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k_: v for k_, v in info.items() if k_ != "tunes"}, indent=1))
    for i, tune in tunes.items():
        print(i, tune)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=tuple(FILES), default="lookback")
    p.add_argument("--stats", action="store_true")
    p.add_argument("--samples", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.stats:
        stats()
    elif args.samples:
        samples()
    else:
        generate(args.model)


if __name__ == "__main__":
    main()
