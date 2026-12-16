"""Run master and this checkout on real takes, samples and audio, and compare.

    python scripts/refactor_compare_master.py --master-src WT/src --work DIR JOB [options]

``WT`` is a ``git worktree`` of master. Master runs with ``PYTHONPATH=WT/src``,
which comes before the editable install's ``.pth`` entry; this checkout runs
as installed. Every job first shows which ``music_decoder`` each side imports
and stops if they are the same. The jobs:

- ``takes``: re-run each stored take of a ``make_hooks.py`` folder (``plan.csv``
  plus ``takes/NNN/<take>/``) through ``music-decoder compose`` on this checkout
  and compare the MIDI and manifest bytes, the WAV samples and the take hash.
- ``compose``: ``compose_with_options`` over styles, sounds, engines, picks,
  ``rank_audio``, ``melody_model="amt"``, tunings and seeds on both sides
  (``--full`` for every combination; by default every combination for the first
  tuning and seed and a subset for the others). Errors are compared as text.
- ``render``: ``music-decoder productionize`` of given take folders with the
  real sample store on both sides; master WAV samples, MP3 bytes, stems, raw
  mix, report and stdout (``--full`` for every case on every take; by default
  every case on the first take and a subset on the others), and the reference
  song. Both sides write to the same folder, one after the other, so paths in
  the output agree.
- ``analyze``: ``music-decoder analyze --format json`` of WAV files, full mix
  and solo guitar without separation, on both sides; everything but the key's
  correlation and margin, whose low digits come from madmom's CNN and vary
  between runs. Demucs shifts its input by a random offset (``apply_model``'s
  ``shifts=1``, from Python's unseeded ``random``), so a full-mix analysis
  differs from run to run on any code; ``--seed N`` seeds ``random`` before
  each analysis so the two sides separate alike.
- ``cli``: ``--help`` of every command, ``doctor``, ``fetch-samples --list`` and
  the Streamlit module import.
- ``quirks``: the cases where the refactor changed behaviour on purpose
  (``analyze`` on unreadable input; a one-shot iterator as the progression; a
  ``None`` progression given to the scoring functions), recorded on both sides.

Each job writes ``results.jsonl`` (one line per case, ``same`` true or false)
in its folder under ``--work`` and prints a summary; finished cases are skipped
when a job is run again. Outputs that match are deleted; outputs that differ
are kept for inspection. A render with no output or a failed analysis counts
as a difference, even when both sides fail alike. Audio can differ between machines (FluidSynth, the
soundfont, ffmpeg), so both sides must run on the same one: this is a
refactoring tool, not a test.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import io
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
SIDES = ("master", "branch")
CLI_PROG = (
    "import sys; from music_decoder.cli.main import main; sys.exit(main(prog_name='music-decoder'))"
)
NOISY_KEY_FIELDS = ("correlation", "margin")


# ---- running a side ------------------------------------------------------------


def _env(side: str, master_src: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if side == "master":
        env["PYTHONPATH"] = str(master_src)
    return env


def _which(side: str, master_src: Path) -> str:
    probe = "import music_decoder; print(music_decoder.__file__)"
    out = subprocess.run(
        [sys.executable, "-c", probe],
        env=_env(side, master_src),
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def _check_sides(master_src: Path) -> dict[str, str]:
    """Which ``music_decoder`` each side imports; exits unless master's comes from
    ``master_src`` and this checkout's from its own ``src``."""
    which = {side: _which(side, master_src) for side in SIDES}
    for side, path in which.items():
        print(f"{side}: {path}", flush=True)
    ok = (
        which["master"] != which["branch"]
        and Path(which["master"]).is_relative_to(master_src.resolve())
        and Path(which["branch"]).is_relative_to(REPO / "src")
    )
    if not ok:
        sys.exit("master and branch do not import their own music_decoder")
    return which


def _cli(side: str, master_src: Path, args: Sequence[str], timeout: float = 3600) -> dict[str, Any]:
    """``music-decoder ARGS`` on one side: exit code, stdout, stderr, seconds."""
    start = time.monotonic()
    out = subprocess.run(
        [sys.executable, "-c", CLI_PROG, *args],
        env=_env(side, master_src),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return {
        "rc": out.returncode,
        "stdout": out.stdout,
        "stderr": out.stderr,
        "seconds": round(time.monotonic() - start, 1),
    }


def _worker(side: str, master_src: Path, job: str, spec: Any, out: Path) -> None:
    """Run ``worker JOB`` of this script in one process on ``side``."""
    out.mkdir(parents=True, exist_ok=True)
    spec_path = out / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=1))
    cmd = [sys.executable, str(Path(__file__).resolve()), "worker", job, str(spec_path), str(out)]
    subprocess.run(cmd, env=_env(side, master_src), check=True)
    if (out / "which.txt").read_text().strip() != _which(side, master_src):
        sys.exit(f"the {side} worker imported another music_decoder")


# ---- comparing -----------------------------------------------------------------


def _wav(path: Path) -> tuple[int, str, np.ndarray]:
    audio, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return sr, sf.info(str(path)).subtype, audio


def file_difference(a: Path, b: Path) -> str | None:
    """``None`` if ``a`` and ``b`` hold the same: a WAV's rate, sample format and
    samples (``numpy.array_equal``), any other file's bytes."""
    if a.suffix.lower() == ".wav":
        (sr_a, sub_a, x), (sr_b, sub_b, y) = _wav(a), _wav(b)
        if (sr_a, sub_a, x.shape) != (sr_b, sub_b, y.shape):
            return f"{a.name}: {(sr_a, sub_a, x.shape)} vs {(sr_b, sub_b, y.shape)}"
        if not np.array_equal(x, y):
            n = int(np.count_nonzero(x != y))
            return f"{a.name}: {n} samples differ, max {float(np.max(np.abs(x - y))):.3g}"
        return None
    if a.read_bytes() != b.read_bytes():
        return f"{a.name}: bytes differ ({a.stat().st_size} vs {b.stat().st_size})"
    return None


def tree_differences(a: Path, b: Path) -> tuple[int, list[str]]:
    """(files compared, differences) of two folders, file by file."""
    files_a = sorted(str(p.relative_to(a)) for p in a.rglob("*") if p.is_file())
    files_b = sorted(str(p.relative_to(b)) for p in b.rglob("*") if p.is_file())
    if files_a != files_b:
        return 0, [f"files: {files_a} vs {files_b}"]
    diffs = [d for f in files_a if (d := file_difference(a / f, b / f)) is not None]
    return len(files_a), diffs


def _without_noisy_key(text: str) -> Any:
    """The analysis JSON without the key's correlation and margin."""
    data = json.loads(text)
    for field in NOISY_KEY_FIELDS:
        data["key"].pop(field, None)
    return data


class Results:
    """``results.jsonl`` of a job: one line per finished case."""

    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "results.jsonl"
        lines = self.path.read_text().splitlines() if self.path.exists() else []
        self.rows: dict[str, dict[str, Any]] = {}
        for line in lines:
            row = json.loads(line)
            self.rows[row["case"]] = row

    def done(self, case: str) -> bool:
        return case in self.rows

    def add(self, case: str, same: bool, **info: Any) -> None:
        row = {"case": case, "same": same, **info}
        self.rows[case] = row
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{'same' if same else 'DIFFERS'}  {case}  {info.get('note', '')}", flush=True)

    def summary(self, job: str) -> int:
        differ = [c for c, r in self.rows.items() if not r["same"]]
        print(f"{job}: {len(self.rows) - len(differ)} of {len(self.rows)} cases identical")
        for case in differ:
            print(f"  DIFFERS {case}: {self.rows[case].get('diffs')}")
        return 1 if differ else 0


# ---- takes: stored takes against this checkout -----------------------------------


def job_takes(args: argparse.Namespace) -> int:
    hooks_dir: Path = args.hooks_dir
    work = args.work / "takes"
    results = Results(work)
    rows = list(csv.DictReader((hooks_dir / "plan.csv").open()))
    for r in rows:
        if args.limit and int(r["hook"]) > args.limit:
            break
        case = r["hook"]
        if results.done(case):
            continue
        (stored,) = (hooks_dir / "takes" / case).iterdir()
        out = work / "run" / case
        shutil.rmtree(out, ignore_errors=True)
        cmd = [
            "compose", "--scale", r["scale"], "--progression", r["progression"],
            "--style", "fingerstyle", "--tempo", r["tempo"], "--bars", r["bars_per_chord"],
            "--seed", r["seed"], "--out", str(out), "--format", "json",
        ]  # fmt: skip
        run = _cli("branch", args.master_src, cmd)
        if run["rc"] != 0:
            results.add(case, False, diffs=[f"exit {run['rc']}: {run['stderr'][-500:]}"])
            continue
        (new,) = out.iterdir()
        diffs = []
        # The folder name is <time>-<hash of every option>; the hash must agree.
        if new.name.split("-", 1)[1] != stored.name.split("-", 1)[1]:
            diffs.append(f"take hash: {new.name} vs stored {stored.name}")
        n, file_diffs = tree_differences(stored, new)
        diffs += file_diffs
        results.add(case, not diffs, files=n, diffs=diffs, seconds=run["seconds"])
        if not diffs:
            shutil.rmtree(out)
    return results.summary("takes")


# ---- compose: the option matrix -------------------------------------------------

COMPOSE_INPUT = {"scale": "A:minor", "progression": "Am G F G", "bars_per_chord": 2, "tempo": 88.0}
STYLES = ("fingerstyle", "strum", "arpeggio")
SOUNDS = ("soundfont", "plucked")
ENGINES = ("tune", "rules")
PICKS = ("phrase", "bands")
TUNINGS = ("EADGBE", "Drop_D", "DADGAD")
SEEDS = (1, 7, 120201)


def compose_cases(full: bool) -> list[dict[str, Any]]:
    """Every combination with ``full``; otherwise every combination for the
    first tuning and seed, and for the others every style, sound, engine and
    pick without the models plus fingerstyle with each model and both."""
    cases = []
    for style, sound, engine, pick, rank, amt, tuning, seed in itertools.product(
        STYLES, SOUNDS, ENGINES, PICKS, (False, True), (False, True), TUNINGS, SEEDS
    ):
        first = (tuning, seed) == (TUNINGS[0], SEEDS[0])
        models = rank or amt
        default = (style, sound, engine, pick) == ("fingerstyle", "soundfont", "tune", "phrase")
        if not (full or first or not models or default):
            continue
        name = f"{style} {sound} {engine} {pick} rank={rank:d} amt={amt:d} {tuning} seed={seed}"
        cases.append(
            {
                "case": name,
                "style": style,
                "sound": sound,
                "melody_engine": engine,
                "melody_pick": pick,
                "rank_audio": rank,
                "melody_model": "amt" if amt else None,
                "tuning": tuning,
                "seed": seed,
            }
        )
    return cases


def job_compose(args: argparse.Namespace) -> int:
    work = args.work / "compose"
    results = Results(work)
    cases = [c for c in compose_cases(args.full) if not results.done(c["case"])]
    if args.limit:
        cases = cases[: args.limit]
    print(f"compose: {len(cases)} cases to run on each side", flush=True)
    for side in SIDES:
        _worker(side, args.master_src, "compose", cases, work / side)
    for i, c in enumerate(cases):
        a, b = (work / side / f"case-{_case_slug(c['case'])}" for side in SIDES)
        n, diffs = tree_differences(a, b)
        outcome = json.loads((a / "result.json").read_text())
        note = outcome["error"] if "error" in outcome else ""
        results.add(c["case"], not diffs, files=n, diffs=diffs, note=note, order=i)
        if not diffs:
            shutil.rmtree(a)
            shutil.rmtree(b)
    return results.summary("compose")


def _case_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def _plain(x: Any, root: Path) -> Any:
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _plain(getattr(x, f.name), root) for f in dataclasses.fields(x)}
    if isinstance(x, Path):
        return str(x.relative_to(root))
    if isinstance(x, list | tuple):
        return [_plain(v, root) for v in x]
    if isinstance(x, dict):
        return {k: _plain(v, root) for k, v in x.items()}
    return x


@contextlib.contextmanager
def _fixed_clock() -> Iterator[None]:
    """The take folder's time stamp fixed, so its name compares."""
    from unittest import mock

    from music_decoder.compose import api as compose_api

    with mock.patch.object(compose_api.time, "strftime", lambda fmt, *a: "20261203T000000"):
        yield


def _compose_one(c: dict[str, Any], out: Path, progression: Any = None) -> dict[str, Any]:
    from music_decoder.compose.api import compose_with_options
    from music_decoder.tabs.tuning import PRESETS
    from music_decoder.types import ChordSymbol, Scale

    chords = [ChordSymbol.parse(s) for s in COMPOSE_INPUT["progression"].split()]
    try:
        with _fixed_clock(), contextlib.redirect_stdout(io.StringIO()):
            comp = compose_with_options(
                Scale.parse(COMPOSE_INPUT["scale"]),
                chords if progression is None else progression(chords),
                bars_per_chord=COMPOSE_INPUT["bars_per_chord"],
                tempo_bpm=COMPOSE_INPUT["tempo"],
                style=c["style"],
                tuning=PRESETS[c["tuning"]],
                seed=c["seed"],
                out_dir=out,
                sound=c["sound"],
                rank_audio=c["rank_audio"],
                melody_model=c["melody_model"],
                melody_engine=c["melody_engine"],
                melody_pick=c["melody_pick"],
            )
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    return {"composition": _plain(comp, out)}


def worker_compose(cases: list[dict[str, Any]], out: Path) -> None:
    for c in cases:
        case_dir = out / f"case-{_case_slug(c['case'])}"
        if (case_dir / "result.json").exists():
            continue
        shutil.rmtree(case_dir, ignore_errors=True)
        case_dir.mkdir(parents=True)
        start = time.monotonic()
        result = _compose_one(c, case_dir)
        # The serialized Composition holds the ASCII tab, melody, voicings and metadata.
        (case_dir / "result.json").write_text(json.dumps(result, indent=1))
        print(f"  {time.monotonic() - start:6.1f} s  {c['case']}", flush=True)


# ---- render: productionize with the real samples ---------------------------------

D_MINOR = "Dm Bb F C"


def render_cases(full: bool) -> list[tuple[str, list[str]]]:
    """(name, productionize options) per case; ``full`` for every one, else a
    subset (the default verse, percussion, two pop-rap leads and the tempo)."""
    cases: list[tuple[str, list[str]]] = [
        (f"boom-bap verse={v}", ["--verse", v]) for v in ("build", "held", "guide-line", "skeleton")
    ]
    cases.append(("boom-bap percussion", ["--percussion", "shaker", "--percussion", "congas@1,6"]))
    for lead, beat in itertools.product(("guitar", "synth", "piano"), ("trap", "boom-bap")):
        cases.append(
            (
                f"pop-rap lead={lead} beat={beat}",
                ["--style", "pop-rap", "--lead", lead, "--beat", beat],
            )
        )
    cases.append(("pop-rap tempo=96", ["--style", "pop-rap", "--tempo", "96"]))
    override = ["--key", "Dm", "--progression", D_MINOR]
    cases.append(("boom-bap key/progression override", override))
    cases.append(("pop-rap key/progression override", ["--style", "pop-rap", *override]))
    if full:
        return cases
    subset = {
        "boom-bap verse=build",
        "boom-bap percussion",
        "pop-rap lead=guitar beat=trap",
        "pop-rap lead=piano beat=boom-bap",
        "pop-rap tempo=96",
    }
    return [c for c in cases if c[0] in subset]


def _stderr_lines(text: str) -> list[str]:
    # The progress lines; warnings name each side's own source paths.
    return [line for line in text.splitlines() if line.startswith("  ") and line.endswith(" ...")]


def _render_pair(
    args: argparse.Namespace, results: Results, case: str, cli_args: list[str]
) -> None:
    work = args.work / "render"
    run_dir = work / "run"
    kept = {side: work / side / _case_slug(case) for side in SIDES}
    runs = {}
    for side in SIDES:
        shutil.rmtree(run_dir, ignore_errors=True)
        shutil.rmtree(kept[side], ignore_errors=True)
        runs[side] = _cli(
            side,
            args.master_src,
            ["productionize", *cli_args, "--out", str(run_dir), "--format", "json"],
        )
        kept[side].parent.mkdir(parents=True, exist_ok=True)
        if run_dir.exists():
            run_dir.rename(kept[side])
        else:
            kept[side].mkdir()
    m, b = runs["master"], runs["branch"]
    diffs = []
    if m["rc"] != b["rc"]:
        diffs.append(f"exit {m['rc']} vs {b['rc']}")
    if m["stdout"] != b["stdout"]:
        diffs.append("stdout differs")
    if _stderr_lines(m["stderr"]) != _stderr_lines(b["stderr"]):
        diffs.append("progress lines differ")
    n, file_diffs = tree_differences(kept["master"], kept["branch"])
    diffs += file_diffs
    if n == 0:
        diffs.append(f"no output; master stderr: {m['stderr'][-300:]}")
    for side in SIDES:
        (work / side / f"{_case_slug(case)}.log").write_text(json.dumps(runs[side], indent=1))
    qc = _qc_summary(m["stdout"])
    note = f"exit {m['rc']}, {n} files, {m['seconds']}+{b['seconds']} s{qc}"
    results.add(case, not diffs, files=n, diffs=diffs, rc=m["rc"], note=note)
    if not diffs:
        for side in SIDES:
            shutil.rmtree(kept[side])
            (work / side / f"{_case_slug(case)}.log").unlink()


def _qc_summary(stdout: str) -> str:
    try:
        qc = json.loads(stdout).get("qc") or {}
    except ValueError:
        return ", stdout is not JSON"
    checks = qc.get("checks", [])
    failed = [c["name"] for c in checks if c.get("passed") is False]
    return f", {len(checks)} QC rows" + (f", failed: {failed}" if failed else "")


def job_render(args: argparse.Namespace) -> int:
    work = args.work / "render"
    results = Results(work)
    takes_dir = work / "takes"
    for i, take in enumerate(args.take):
        # A copy, so nothing can write into the stored take; named by its parent
        # (the hook number of a make_hooks.py take).
        src = takes_dir / take.parent.name / take.name
        if not src.exists():
            shutil.copytree(take, src)
        for name, opts in render_cases(full=i == 0 or args.full):
            case = f"{take.parent.name} {name}"
            if not results.done(case):
                _render_pair(args, results, case, [str(src), *opts])
    if not results.done("hisaab"):
        _render_pair(args, results, "hisaab", ["--hisaab"])
    return results.summary("render")


# ---- analyze --------------------------------------------------------------------

ANALYZE_MODES = {"full-mix": ["--full-mix"], "solo-guitar": ["--solo-guitar", "--no-separation"]}


def job_analyze(args: argparse.Namespace) -> int:
    work = args.work / "analyze"
    results = Results(work)
    files = [str(p) for p in args.wav]
    cases = [
        {
            "case": f"{Path(f).name} {mode}",
            "file": f,
            "args": ANALYZE_MODES[mode],
            "seed": args.seed,
        }
        for f in files
        for mode in args.modes
    ]
    cases = [c for c in cases if not results.done(c["case"])]
    print(f"analyze: {len(cases)} cases to run on each side", flush=True)
    if not cases:
        return results.summary("analyze")
    for side in SIDES:
        _worker(side, args.master_src, "analyze", cases, work / side)
    for c in cases:
        out = {
            side: json.loads((work / side / f"{_case_slug(c['case'])}.json").read_text())
            for side in SIDES
        }
        m, b = out["master"], out["branch"]
        diffs = []
        if m["rc"] != b["rc"]:
            diffs.append(f"exit {m['rc']} vs {b['rc']}")
        if m["rc"] == 0 and b["rc"] == 0:
            ma, ba = _without_noisy_key(m["output"]), _without_noisy_key(b["output"])
            if ma != ba:
                fields = sorted(k for k in ma.keys() | ba.keys() if ma.get(k) != ba.get(k))
                diffs.append(f"fields differ: {fields}")
            corr = [json.loads(side["output"])["key"]["correlation"] for side in (m, b)]
            note = (
                f"{len(ma['chord_progression'])} chords, {len(ma['tab'])} tab notes, key "
                f"{ma['key']['tonic']} {ma['key']['mode']}; correlation {corr[0]} vs {corr[1]}"
            )
        else:
            # A failed analysis proves nothing, even when both sides fail alike.
            diffs.append(f"analysis failed: {m.get('exception', m['output'])[-300:]}")
            note = ""
        results.add(c["case"], not diffs, diffs=diffs, note=note)
    return results.summary("analyze")


def worker_analyze(cases: list[dict[str, Any]], out: Path) -> None:
    from click.testing import CliRunner

    from music_decoder.cli.main import main as cli_main

    runner = CliRunner()
    for c in cases:
        path = out / f"{_case_slug(c['case'])}.json"
        if path.exists():
            continue
        start = time.monotonic()
        if c["seed"] is not None:
            random.seed(c["seed"])
        result = runner.invoke(
            cli_main,
            ["analyze", c["file"], *c["args"], "--format", "json"],
            prog_name="music-decoder",
        )
        record = {"rc": result.exit_code, "output": result.stdout}
        if result.exception is not None and not isinstance(result.exception, SystemExit):
            record["exception"] = "".join(traceback.format_exception(result.exception))
        path.write_text(json.dumps(record))
        print(f"  {time.monotonic() - start:6.1f} s  {c['case']}", flush=True)


# ---- cli ------------------------------------------------------------------------

CLI_COMMANDS = (
    "analyze", "compose", "ui", "productionize", "doctor", "fetch-models", "fetch-samples",
)  # fmt: skip


def job_cli(args: argparse.Namespace) -> int:
    results = Results(args.work / "cli")
    runs: list[tuple[str, list[str]]] = [
        ("--help", ["--help"]),
        *((f"{c} --help", [c, "--help"]) for c in CLI_COMMANDS),
        ("doctor", ["doctor"]),
        ("fetch-samples --list", ["fetch-samples", "--list"]),
        ("fetch-samples --list --piano", ["fetch-samples", "--list", "--piano"]),
    ]
    for case, cli_args in runs:
        m, b = (_cli(side, args.master_src, cli_args) for side in SIDES)
        same = (m["rc"], m["stdout"]) == (b["rc"], b["stdout"])
        results.add(case, same, rc=m["rc"], lines=m["stdout"].count("\n"),
                    diffs=[] if same else [m["stdout"], b["stdout"]],
                    note=f"exit {m['rc']}, {m['stdout'].count(chr(10))} lines")  # fmt: skip
    probe = "import music_decoder.ui.streamlit_app as m; print(m.__file__)"
    for side in SIDES:
        run = subprocess.run(
            [sys.executable, "-c", probe],
            env=_env(side, args.master_src),
            capture_output=True,
            text=True,
        )
        results.add(
            f"import music_decoder.ui.streamlit_app ({side})",
            run.returncode == 0,
            diffs=[] if run.returncode == 0 else [run.stderr[-2000:]],
            note=run.stdout.strip(),
        )
    return results.summary("cli")


# ---- quirks: the intended differences ----------------------------------------------


def job_quirks(args: argparse.Namespace) -> int:
    """Not a pass/fail comparison: records each side's outcome for the report."""
    work = args.work / "quirks"
    inputs = work / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    sr = 22_050
    sf.write(inputs / "silent.wav", np.zeros(sr * 5), sr)
    sf.write(inputs / "too-short.wav", np.zeros(64), sr)
    (inputs / "corrupt.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVEnot really audio" * 50)
    files = {
        "missing": inputs / "missing.wav",
        "corrupt": inputs / "corrupt.wav",
        "silent": inputs / "silent.wav",
        "too-short": inputs / "too-short.wav",
    }
    record: dict[str, Any] = {"analyze": {}}
    for name, path in files.items():
        for side in SIDES:
            run = _cli(side, args.master_src, ["analyze", str(path), "--format", "json"])
            lines = run["stderr"].strip().splitlines()
            record["analyze"][f"{name} ({side})"] = {
                "rc": run["rc"],
                "traceback": "Traceback (most recent call last):" in run["stderr"],
                "last stderr line": lines[-1] if lines else "",
                "stdout": run["stdout"][-300:],
            }
    for side in SIDES:
        _worker(side, args.master_src, "quirks", [], work / side)
        record[side] = json.loads((work / side / "quirks.json").read_text())
    (work / "quirks.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    same_take = tree_differences(work / "master" / "list", work / "branch" / "iterator")
    print(f"branch iterator take vs master list take: {same_take}")
    return 0


def worker_quirks(out: Path) -> None:
    from music_decoder.compose import scoring
    from music_decoder.types import Scale

    record: dict[str, Any] = {}
    case = {
        "style": "fingerstyle", "sound": "soundfont", "melody_engine": "tune",
        "melody_pick": "phrase", "rank_audio": False, "melody_model": None,
        "tuning": "EADGBE", "seed": 1,
    }  # fmt: skip
    for name, wrap in (("list", None), ("iterator", iter)):
        folder = out / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        result = _compose_one(case, folder, wrap)
        record[f"compose_with_options progression={name}"] = result.get("error", "ok")
    common = {"scale": Scale.parse("A:minor"), "progression": None, "bars_per_chord": 1,
              "tempo_bpm": 100.0}  # fmt: skip
    calls = {
        "phrase_surprise": lambda: scoring.phrase_surprise([], **common),
        "phrase_distance": lambda: scoring.phrase_distance([], **common),
        "phrase_distances": lambda: scoring.phrase_distances([[]], **common),
    }
    for name, call in calls.items():
        try:
            call()
            record[f"{name}(progression=None)"] = "no error"
        except Exception as e:
            record[f"{name}(progression=None)"] = f"{type(e).__name__}: {e}"
    (out / "quirks.json").write_text(json.dumps(record, indent=1))


# ---- main -------------------------------------------------------------------------

WORKERS = {"compose": worker_compose, "analyze": worker_analyze}


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["worker"]:
        job, spec, out = argv[1], Path(argv[2]), Path(argv[3])
        import music_decoder

        (out / "which.txt").write_text(music_decoder.__file__ + "\n")
        if job == "quirks":
            worker_quirks(out)
        else:
            WORKERS[job](json.loads(spec.read_text()), out)
        return 0

    parser = argparse.ArgumentParser(description="Compare master and this checkout.")
    parser.add_argument("--master-src", type=Path, required=True, help="src/ of a master worktree")
    parser.add_argument("--work", type=Path, required=True, help="folder for outputs and results")
    jobs = parser.add_subparsers(dest="job", required=True)
    takes = jobs.add_parser("takes", help="stored takes against this checkout")
    takes.add_argument("hooks_dir", type=Path, help="folder with plan.csv and takes/")
    takes.add_argument("--limit", type=int, default=0, help="only hooks up to this number")
    compose = jobs.add_parser("compose", help="compose_with_options option matrix")
    compose.add_argument("--full", action="store_true", help="every combination")
    compose.add_argument("--limit", type=int, default=0, help="only the first N cases")
    render = jobs.add_parser("render", help="productionize with the real samples")
    render.add_argument("take", type=Path, nargs="+", help="take folders; all cases on the first")
    render.add_argument("--full", action="store_true", help="all cases on every take")
    analyze = jobs.add_parser("analyze", help="analyze WAV files")
    analyze.add_argument("wav", type=Path, nargs="+")
    modes = tuple(ANALYZE_MODES)
    analyze.add_argument("--modes", nargs="+", choices=modes, default=list(modes))
    analyze.add_argument("--seed", type=int, default=None, help="seed random before each analysis")
    jobs.add_parser("cli", help="help texts, doctor, the Streamlit import")
    jobs.add_parser("quirks", help="record the intended differences")
    args = parser.parse_args(argv)
    args.master_src = args.master_src.resolve()
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    _check_sides(args.master_src)
    start = time.monotonic()
    job = {
        "takes": job_takes,
        "compose": job_compose,
        "render": job_render,
        "analyze": job_analyze,
        "cli": job_cli,
        "quirks": job_quirks,
    }[args.job]
    rc = job(args)
    print(f"{args.job}: {time.monotonic() - start:.0f} s")
    return rc


if __name__ == "__main__":
    sys.exit(main())
