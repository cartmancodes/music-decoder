# Research code tidy: keep only what shipped

Date: 2026-12-30. Branch `refactor/research-code-tidy`, cut from master at 21238f8.

This is design 2 of the three agreed on 2026-12-29: (1) the melody engines, merged; (2) this one;
(3) a DRY / YAGNI / SOLID pass over the older code.

## 1. Why

`spikes/melody_algos/` holds the December research round: ten melody algorithms, two baselines and a
shared harness, about 11,000 lines. The round is finished and its three best algorithms now ship as the
engines `imitation`, `diffusion` and `rhythm-pitch`. What is left in the folder has three problems:

- the three shipped algorithms define their networks and sampling twice, once here and once in
  `src/music_decoder/compose/engines/`;
- helpers are repeated across the algorithm folders (five tune converters, four model loaders, nine
  command-line entry points);
- 23 files patch `sys.path` by hand to reach `common/`.

The owner chose, of three options, to keep only what shipped (2026-12-30).

## 2. Goals, non-goals, anti-goals

**Goals**

- The folder holds only what is needed to rebuild and check the three shipped engines: the data export,
  one trainer per engine, the rating, and the port check.
- Each network and each constant is defined once, in its engine module; the trainers import them.
- No file patches `sys.path`.
- A reader can follow the chain from corpus to shipped data file from the folder's README alone.

**Non-goals**

- Retraining any model, or changing any shipped data file under `compose/data/engines/`.
- Changing any behaviour of the package. `src/` changes are limited to comments, if any.
- Renaming the three kept folders. They keep their research names (`structure_imitation`,
  `masked_diffusion`, `rhythm_pitch_transformer`), which the reports, the kept model folders and
  `scripts/build_engine_data.py` use.
- The other spikes (`spikes/boombap-beat`, `spikes/desi-beat-poprap`) and older code (design 3).

**Anti-goals** (the work has failed if any of these happens, even with every check green)

- Any engine gives different music for a seed.
- A kept model under `~/.music-decoder/research/melody-algos/models/` is overwritten by a test run.
- A trainer no longer produces a model that the build script can read.

## 3. Approaches

1. **Keep only what shipped (chosen).** Delete the seven unshipped algorithms and the research
   generators of the three shipped ones. About 11,000 lines become about 1,900. The full comparison can
   no longer be re-run without checking out 21238f8.
2. Keep all ten runnable on shared parts. About 8,000 lines stay, for a comparison nobody plans to repeat.
3. Freeze the folder as a record and only point the three trainers at the engine networks. Least work,
   and all three problems above remain for seven of the ten folders.

## 4. What the folder holds afterwards

```
spikes/melody_algos/
  README.md                          rewritten (section 6)
  common/contract.py                 the 8 test pieces and the tune format        (unchanged)
  common/data.py                     export of the training passages              (imports only)
  common/evaluate.py                 the rating                                   (trimmed)
  masked_diffusion/train.py          trains the `diffusion` network               (network imported)
  masked_diffusion/NOTES.md
  rhythm_pitch_transformer/train.py  trains the two `rhythm-pitch` networks       (networks imported)
  rhythm_pitch_transformer/NOTES.md
  structure_imitation/train.py       counts the `imitation` tables                (new, cut from generate.py)
  structure_imitation/NOTES.md
  engine_port_check.py               engines against the research ratings         (imports only)
```

**Deleted**

- The folders `chord_vae`, `constrained_markov`, `critic_guided_search`, `lookback_rnn`,
  `skeleton_embellish`, `unit_recombination`, `viewpoint_markov`, with their notes.
- `baseline_random`, `baseline_v8`.
- `generate.py` of the three shipped algorithms: the engine modules are their successors.
- `common/deliver.py` and `common/render.py`: they cut the clips of the research hand-over.

Everything deleted stays in git at 21238f8, and the README says so. The two research reports under
`docs/reports/` are not touched; they hold the ranking and the reasons.

## 5. The kept files

- **Imports.** Files are run as modules from the repository root, for example
  `python -m spikes.melody_algos.masked_diffusion.train`, and import each other by full name
  (`from spikes.melody_algos.common import contract`). No `sys.path` lines remain.
- **`masked_diffusion/train.py`** imports `Block`, `Net`, `SIZE`, `TEMPO_EDGES`, `MASK`, `N_CLASSES` and
  the grid constants from `compose/engines/diffusion.py` and `grid.py`. It keeps what only training
  needs: reading the export into tensors, the masking, the loss, the loop and its validation.
- **`rhythm_pitch_transformer/train.py`** imports `conditioning`, `Block`, `CondEmbed`, `causal_mask`,
  `RhythmModel`, `PitchModel`, the samplers and the constants from `compose/engines/rhythm_pitch.py`. It
  keeps the two training loops. The sampler comparison goes if the build script does not read its
  output; the engine has its sampler fixed.
- **`structure_imitation/train.py`** is new: `learn()` and the helpers it needs, cut from
  `generate.py`, writing `stats.npz`. Constants come from `compose/engines/imitation.py`.
- **`common/evaluate.py`** keeps what the port check calls (`score_tunes`, `rating`,
  `mark_duplicates` and what they use) and the `reference` command that builds the real-tune scores.
  The per-algorithm scoring and the ranking table go: nothing writes their input any more.
- Where a trainer needs a form the engine does not have (the engine's `tempo_bucket` takes one tempo,
  training buckets an array), the trainer keeps a one-line local version built on the engine's constant.

## 6. README

Rewritten to about a page: what the folder is for; the chain `common/data.py export` → the three
trainers → `scripts/build_engine_data.py` → `engine_port_check.py`, with the command for each step and
where its files land; the two reports; and a table of the seven removed algorithms with their rating,
one line each, and the commit that still has them.

## 7. Files outside git

`~/.music-decoder/research/melody-algos/` is 63 MB. After this change the models of the seven removed
algorithms (18 MB), the tune and score files of the nine removed folders (3.4 MB) and the hand-over clips
(23 MB, already sent in chat) are read by no code. The score files of the three shipped algorithms
(`out/<algorithm>/scores.jsonl`) stay: the port check reads the research note counts from them (found
while verifying; the first version of this section counted them as unread). **Deleting them is the owner's call and is not part of the
branch.** The three shipped algorithms' models (11 MB) stay either way: the build script reads them. So
do `reference.jsonl`, which `evaluate.py reference` writes, and `table.json`, the record of the research
ratings that the port check quotes.

## 8. How it is checked

- `ruff check src tests spikes/melody_algos`, `mypy --strict src` and the unit suite pass.
- `git diff master -- src` shows comment changes at most.
- Each trainer builds its networks from the engine classes and loads the kept research weights with
  strict key matching.
- A one-minute smoke run of each network trainer, writing to a scratch folder, finishes and
  `scripts/build_engine_data.py` logic can read what it wrote. The trainers are time-boxed on the wall
  clock, so a full retrain cannot reproduce the shipped weights bit for bit and is not attempted.
- `structure_imitation/train.py` is counting, so it is checked exactly: on a fresh export its tables
  equal the kept `stats.npz` array for array.
- `scripts/build_engine_data.py` rebuilds the five shipped data files byte for byte.
- `engine_port_check.py research` gives the figures of the report again: 5.76, 5.61, 5.49.
- One unit test imports the three trainers, so a renamed engine class breaks a test and not a later
  training run.
- The export needed for these checks (122 MB) is rebuilt from the Lakh corpus and deleted afterwards.

## 9. Left to the builder

- The exact split of each trainer between imported and local names.
- Whether the sampler comparison in the rhythm trainer stays (section 5 gives the rule).
- The wording of the README and the one-line descriptions of the removed algorithms.
- One line at the top of each kept `NOTES.md` saying that its generator now lives in the engine module.

## 10. Calls made here without asking

- The seven algorithms' `NOTES.md` are deleted with their folders (the reports and git keep the record).
- Folder names stay as in the research; only the contents change.
- `ruff` is run over the kept research files; `mypy --strict` is not extended to them.
