"""The comparison's deliverables: the ranking with a sensitivity check, the five best songs of the
five best algorithms as MP3s, and the delivered tunes as one small JSON.

    python spikes/melody_algos/common/deliver.py ranking          # print the ranking and checks
    python spikes/melody_algos/common/deliver.py render OUT_DIR   # 25 MP3s + delivered.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import contract, evaluate  # noqa: E402
from common.contract import ROOT  # noqa: E402

BASELINES = ("baseline_v8", "baseline_random")
TOP = 5


def _rows(algo: str) -> list[dict]:
    rows = [json.loads(line) for line in (ROOT / "out" / algo / "scores.jsonl").open()]
    evaluate.mark_duplicates(rows)
    return rows


def _no_copy_gate(row: dict) -> float:
    """The rating with the copy gate switched off (the other gates stay)."""
    return 0.0 if row["duplicate"] else evaluate.rating(dict(row, copied=False))


def ranking() -> list[dict]:
    """The table's rows for the algorithms (no anchors), with per-piece scores, the score without
    the copy gate and a bootstrap interval of the score over tunes."""
    out = []
    rng = np.random.default_rng(0)
    for row in evaluate.table():
        algo = row["algo"]
        if not (ROOT / "out" / algo / "scores.jsonl").is_file():
            continue
        rows = _rows(algo)
        ratings = np.array([0.0 if r["duplicate"] else evaluate.rating(r) for r in rows])
        pieces = np.array([r["piece"] for r in rows])
        boots = [ratings[rng.integers(0, len(ratings), len(ratings))].mean() for _ in range(2000)]
        out.append({
            **row,
            "baseline": algo in BASELINES,
            "no_copy_gate": float(np.mean([_no_copy_gate(r) for r in rows])),
            "low": float(np.percentile(boots, 2.5)),
            "high": float(np.percentile(boots, 97.5)),
            "by_piece": {int(p): float(ratings[pieces == p].mean()) for p in sorted(set(pieces.tolist()))},
            "share_8_or_more": float((ratings >= 8).mean()),
        })  # fmt: skip
    return out


def print_ranking() -> None:
    rows = ranking()
    print(f"{'algorithm':28s} {'score':>5s} {'95% interval':>13s} {'no copy gate':>12s} {'>=8':>5s}  by piece")
    for r in rows:
        by = " ".join(f"{v:4.1f}" for v in r["by_piece"].values())
        print(
            f"{r['algo']:28s} {r['score']:5.2f} {r['low']:6.2f}-{r['high']:<6.2f} "
            f"{r['no_copy_gate']:12.2f} {r['share_8_or_more']:5.0%}  {by}"
        )
    order = [r["algo"] for r in rows if not r["baseline"]]
    other = [r["algo"] for r in sorted(rows, key=lambda r: -r["no_copy_gate"]) if not r["baseline"]]
    print("order by score:        ", ", ".join(order))
    print("order without copy gate:", ", ".join(other))


def render(out_dir: Path) -> None:
    from common.render import render_mp3

    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {s.index: s for s in contract.pieces()}
    best = [r for r in ranking() if not r["baseline"]][:TOP]
    delivered = []
    for rank, row in enumerate(best, start=1):
        tunes = {(t["piece"], t["k"]): t["tune"] for t in contract.read_tunes(ROOT / "out" / row["algo"] / "tunes.jsonl")}
        for n, song in enumerate(row["top5"], start=1):
            spec = specs[song["piece"]]
            name = f"{rank}-{row['algo']}-song{n}.mp3"
            render_mp3(spec, tunes[(song["piece"], song["k"])], out_dir / name)
            delivered.append({
                "file": name, "rank": rank, "algo": row["algo"], "algo_score": round(row["score"], 2),
                "song": n, "rating": song["rating"], "piece": song["piece"], "k": song["k"],
                "scale": spec.scale, "progression": spec.progression, "tempo": spec.tempo,
                "tune": tunes[(song["piece"], song["k"])],
            })  # fmt: skip
            print(name, song["rating"], spec.scale, spec.tempo)
    (out_dir / "delivered.json").write_text(json.dumps(delivered, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "ranking":
        print_ranking()
    elif sys.argv[1] == "render":
        render(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
