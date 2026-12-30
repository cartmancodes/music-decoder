# Research Code Tidy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `spikes/melody_algos/` holds only what rebuilds and checks the three shipped melody engines, with every network and constant defined once, in its engine module.

**Architecture:** Delete the seven unshipped algorithms, the baselines, the three research generators and the clip tools. The three trainers import their networks and constants from `music_decoder.compose.engines`. Files run as modules from the repository root and import each other by full name.

**Tech Stack:** Python 3, numpy, torch; ruff, mypy, pytest. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-30-research-code-tidy-design.md`

## Global Constraints

- Work in `.worktrees/research-code-tidy` on branch `refactor/research-code-tidy`. Commands run from the worktree root with `export PYTHONPATH=src` and `../../.venv/bin/python` (also `ruff`, `mypy`).
- `git diff master -- src` stays empty. No file under `src/music_decoder/compose/data/engines/` changes.
- Nothing writes into `~/.music-decoder/research/melody-algos/models/`. Every trial run of a trainer passes `--out` with a folder under the scratchpad `/private/tmp/claude-501/s/500378824478/scratchpad/tidy/`.
- No file under `spikes/melody_algos/` contains `sys.path`.
- The three kept folders keep their names: `structure_imitation`, `masked_diffusion`, `rhythm_pitch_transformer`.
- Gates before each commit that changes Python: `ruff check src tests spikes/melody_algos` and the new unit test. Full gates in Task 5.
- Commit messages end with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`. Stage files by name.
- At most four heavy jobs at once; `torch.set_num_threads(4)` stays in the trainers.
- The export `~/.music-decoder/research/melody-algos/data/` is rebuilt for Task 5 and deleted at its end. No dataset under `~/.music-decoder/datasets/` is deleted.

## Review Focus

1. A trial run overwrites a kept model: the diffusion trainer has no `--out` today and writes to the kept folder. Its new `--out` and the imitation trainer's `--out` are exercised in Task 5 with the kept files' modification times compared before and after.
2. An engine module later renames a class or constant a trainer imports: the unit test of Task 2 imports all three trainers.
3. The trimmed rating changes a number: Task 5 reruns `engine_port_check.py research` and expects 5.76, 5.61, 5.49.
4. The cut-out `learn()` drifts from the research one (the `SCALE` table is keyed by mode number in the engine, by name in the research file): Task 5 compares every array with the kept `stats.npz`.
5. A deleted file is still named by a kept one: Task 5 greps the kept files and `docs/reports/2026-12-melody-engines.md` for every deleted path.

---

### Task 1: Delete what did not ship

**Files:**
- Delete: `spikes/melody_algos/{chord_vae,constrained_markov,critic_guided_search,lookback_rnn,skeleton_embellish,unit_recombination,viewpoint_markov,baseline_random,baseline_v8}/`
- Delete: `spikes/melody_algos/common/{deliver,render}.py`

- [ ] **Step 1:** `git rm -r` the nine folders and the two files.
- [ ] **Step 2:** `git status --short | grep -v '^D'` prints nothing; `ls spikes/melody_algos` shows `README.md common engine_port_check.py masked_diffusion rhythm_pitch_transformer structure_imitation`.
- [ ] **Step 3:** Commit `refactor(research): drop the seven unshipped algorithms, the baselines and the clip tools`.

### Task 2: Trainers on the engine modules, imports by full name

**Files:**
- Modify: `spikes/melody_algos/masked_diffusion/train.py`, `spikes/melody_algos/rhythm_pitch_transformer/train.py`
- Create: `spikes/melody_algos/structure_imitation/train.py`
- Delete: `spikes/melody_algos/{masked_diffusion,rhythm_pitch_transformer,structure_imitation}/generate.py`
- Modify (imports and usage lines only): `spikes/melody_algos/common/data.py`, `spikes/melody_algos/engine_port_check.py`
- Test: `tests/unit/test_research_trainers.py`

**Interfaces:**
- Consumes from `music_decoder.compose.engines.grid`: `N_SLOTS, N_PITCH, NO, REL_LO, SLOTS_PER_BAR`.
- Consumes from `.engines.diffusion`: `Net, SIZE, TEMPO_EDGES, MASK`.
- Consumes from `.engines.rhythm_pitch`: `conditioning, RhythmModel, PitchModel, NO_PITCH`.
- Consumes from `.engines.imitation`: `STRENGTH, LONG, GAP_EDGES, MAX_LEAP, SUNG_BARS, SCALE, NP, STATS_SHAPES`.
- Produces: each trainer has `main() -> None`, is run as `python -m spikes.melody_algos.<folder>.train`, and takes `--out DIR` (default: its folder under `contract.ROOT / "models"`). `structure_imitation.train.learn() -> dict[str, np.ndarray]` with exactly the keys of `STATS_SHAPES`.

- [ ] **Step 1: Write the failing test** `tests/unit/test_research_trainers.py`:

```python
"""The research trainers build the networks the engines ship (design 2026-12-30)."""

import importlib

import pytest

TRAINERS = ("masked_diffusion", "rhythm_pitch_transformer", "structure_imitation")


@pytest.mark.parametrize("folder", TRAINERS)
def test_a_trainer_imports_and_has_a_main(folder: str) -> None:
    module = importlib.import_module(f"spikes.melody_algos.{folder}.train")
    assert callable(module.main)


def test_the_trainers_define_no_network_of_their_own() -> None:
    from torch import nn

    for folder in TRAINERS[:2]:
        module = importlib.import_module(f"spikes.melody_algos.{folder}.train")
        own = [
            name
            for name, value in vars(module).items()
            if isinstance(value, type) and issubclass(value, nn.Module) and value.__module__ == module.__name__
        ]
        assert own == [], own


def test_the_diffusion_trainer_uses_the_engine_network() -> None:
    from music_decoder.compose.engines import diffusion
    from spikes.melody_algos.masked_diffusion import train

    assert train.Net is diffusion.Net


def test_the_rhythm_pitch_trainer_uses_the_engine_networks() -> None:
    from music_decoder.compose.engines import rhythm_pitch
    from spikes.melody_algos.rhythm_pitch_transformer import train

    assert train.RhythmModel is rhythm_pitch.RhythmModel
    assert train.PitchModel is rhythm_pitch.PitchModel


def test_no_research_file_patches_the_import_path() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "spikes/melody_algos"
    assert [p.name for p in root.rglob("*.py") if "sys.path" in p.read_text()] == []
```

- [ ] **Step 2:** Run `../../.venv/bin/python -m pytest tests/unit/test_research_trainers.py -q`. Expected: FAIL (`structure_imitation.train` missing, `sys.path` present, local `Net`).
- [ ] **Step 3: `masked_diffusion/train.py`.** Remove `Block`, `Net`, `SIZE`, `TEMPO_EDGES`, `MASK`, `N_SLOTS`, `N_PITCH`, `NO`, `N_CLASSES` and import them (those still used) from the engine modules. Keep `tokens`, `tensors`, `hide`, `masked_loss`, `loss_by_rate`, `load`, `main`. `tempo_bucket` stays local as the array form, built on the imported `TEMPO_EDGES`. Add `--out` (type `Path`, default `MODELS`); `main` and `load` write and read there (`load(name, device, folder=MODELS)`).
- [ ] **Step 4: `rhythm_pitch_transformer/train.py`.** Remove `conditioning`, the four network classes, `causal_mask`, the network constants, `load_models`, `sampler_probs`, `draw`, `sample_rhythm`, `sample_pitch`, `choose_samplers`, `SAMPLERS` and the `--only sampler` choice (the build script reads no sampler file; the engine's sampler is fixed). Import `conditioning`, `RhythmModel`, `PitchModel`, `NO_PITCH` and the grid constants. Keep `window_arrays`, `rhythm_bits`, `pitch_bits`, `pick_device`, `train_model`; move the `__main__` body into `main()`.
- [ ] **Step 5: `structure_imitation/train.py`.** Move `note_table`, `bar_shapes`, `literal_rates` and `learn` out of `generate.py`, with `KAPPA` and `TONES` as its only local constants; the rest come from the engine module. The diatonic count loops over the engine's `SCALE` (keyed 0 and 1). `main()` takes `--out` and writes `stats.npz` there with `np.savez_compressed`, after asserting the keys and shapes equal `STATS_SHAPES`.
- [ ] **Step 6:** `git rm` the three `generate.py`. In `common/data.py`, `common/evaluate.py` and `engine_port_check.py` replace the `sys.path` lines and `from common ...` imports with `from spikes.melody_algos.common ...`, and the usage lines in the docstrings with the `python -m` form.
- [ ] **Step 7:** Run the test of Step 2 and `../../.venv/bin/ruff check src tests spikes/melody_algos`. Expected: 6 passed; ruff clean (fix what it reports in the kept files).
- [ ] **Step 8:** Commit `refactor(research): trainers import the engine networks; modules run by full name`.

### Task 3: Trim the rating and the contract to what is still called

**Files:**
- Modify: `spikes/melody_algos/common/evaluate.py`, `spikes/melody_algos/common/contract.py`

- [ ] **Step 1:** In `evaluate.py` remove `score_algo`, `overlap`, `feature_match`, `algo_summary`, `reference_summary`, `table`, `OVERLAP_BINS` and the `score` and `table` commands. Keep `run_hashes`, `training_runs`, `known_share`, `judge`, `score_tunes`, `reference`, `rating`, `mark_duplicates`, `_summary` and the `reference` command. Update the docstring.
- [ ] **Step 2:** In `contract.py` remove each public function that no kept file calls: check each of `write_tunes`, `read_tunes`, `readable`, `reading_anchor`, `from_notes`, `to_notes`, `problems` with `grep -rn "<name>" spikes/melody_algos tests scripts` and remove only those with no caller outside their own definition.
- [ ] **Step 3:** `../../.venv/bin/ruff check spikes/melody_algos` and `../../.venv/bin/python -c "import spikes.melody_algos.engine_port_check"` both succeed.
- [ ] **Step 4:** Commit `refactor(research): the rating keeps what the port check and the reference use`.

### Task 4: README and notes

**Files:**
- Modify: `spikes/melody_algos/README.md`, the three kept `NOTES.md`

- [ ] **Step 1:** Rewrite `README.md` (about a page): what the folder is for; the chain with one command per step and where its files land (`common.data export` → three trainers → `scripts/build_engine_data.py` → `engine_port_check.py research|guitar|overlap`); that the network trainers are time-boxed on the wall clock and so do not reproduce the shipped weights bit for bit; the two reports; a table of the seven removed algorithms with their rating from `docs/reports/2026-12-melody-algorithm-table.json`, one line each on the method; and that everything removed is in git at 21238f8.
- [ ] **Step 2:** Add one line under the title of each kept `NOTES.md`: the notes describe the research run of 2026-12-28; the generator they mention is now `src/music_decoder/compose/engines/<module>.py`, and the research version is in git at 21238f8.
- [ ] **Step 3:** Commit `docs(research): README for the tidied folder; notes point at the engine modules`.

### Task 5: Verify

No file changes except fixes this task finds. Record each result; they go into the hand-over.

- [ ] **Step 1: Gates.** `ruff check src tests spikes/melody_algos`; `mypy --strict src`; `python -m pytest tests/unit -q -n 4`. Expected: clean; no issues; 2556 + 6 passed, 1 skipped.
- [ ] **Step 2:** `git diff master --stat -- src` prints nothing. `grep -rn "sys.path" spikes/melody_algos` prints nothing.
- [ ] **Step 3: Deleted names.** For each deleted folder and file name, `grep -rn` over `spikes/melody_algos` (outside the README's table of removed algorithms and the kept NOTES), `scripts`, `tests`, `src` and `docs/reports/2026-12-melody-engines.md` finds no path that no longer exists.
- [ ] **Step 4: Export.** Record the modification times of every file under `~/.music-decoder/research/melody-algos/models/{masked_diffusion,rhythm_pitch_transformer,structure_imitation}`. Run `python -m spikes.melody_algos.common.data export`. Expected: 9,952 train and 867 valid songs, 88,728 and 7,188 passages.
- [ ] **Step 5: Imitation tables.** `python -m spikes.melody_algos.structure_imitation.train --out <scratch>/imitation`; then compare every array of `<scratch>/imitation/stats.npz` with the kept `stats.npz` using `np.array_equal`. Expected: all eight equal.
- [ ] **Step 6: Trial runs.** `python -m spikes.melody_algos.masked_diffusion.train --minutes 1 --out <scratch>/diffusion` and `python -m spikes.melody_algos.rhythm_pitch_transformer.train --minutes-rhythm 0.5 --minutes-pitch 0.5 --out <scratch>/rhythm_pitch`. Then load each written `.pt` into a fresh engine network with `load_state_dict` (strict). Expected: both finish; three files load with no missing or unexpected key.
- [ ] **Step 7: Shipped data.** Run `python scripts/build_engine_data.py` for all five files. Expected: `git status --short src` prints nothing (byte for byte). If a file differs only in its container bytes, compare arrays and report that instead.
- [ ] **Step 8: Port check.** `python -m spikes.melody_algos.engine_port_check research`. Expected: imitation 5.76, diffusion 5.61, rhythm-pitch 5.49, all PASS.
- [ ] **Step 9:** The kept models' modification times equal those recorded in Step 4.
- [ ] **Step 10: Clean up.** Delete `~/.music-decoder/research/melody-algos/data/`, `out/engine_check_research.json` and the scratch folder. Commit any fix made in this task.
