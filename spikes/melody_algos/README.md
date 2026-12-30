# Melody engine research code

What is left of the melody-algorithm research round of December 2026: the code that trains the three
algorithms that shipped as melody engines, and the code that checks the engines against the research
results. It is research code: one unit test file (`tests/unit/test_research_trainers.py`), linted by `make lint`,
not type-checked, and not part of the installed package.

| Folder | Engine (`--melody-engine`) | Engine module |
|---|---|---|
| `structure_imitation/` | `imitation` | `src/music_decoder/compose/engines/imitation.py` |
| `masked_diffusion/` | `diffusion` | `src/music_decoder/compose/engines/diffusion.py` |
| `rhythm_pitch_transformer/` | `rhythm-pitch` | `src/music_decoder/compose/engines/rhythm_pitch.py` |

Each network and each constant is defined once, in its engine module. The trainers import them. Each
folder's `NOTES.md` describes the method and the research run.

## From the corpus to a shipped data file

Run everything from the repository root, with `PYTHONPATH=src` and the project's Python. Files outside
git live under `~/.music-decoder/research/melody-algos/` (called ROOT below).

| Step | Command | Reads | Writes |
|---|---|---|---|
| 1. Export the training passages | `python -m spikes.melody_algos.common.data export` | POP909 and the Lakh records under `~/.music-decoder/datasets/` | `ROOT/data/` (about 122 MB) |
| 2a. Count the `imitation` tables | `python -m spikes.melody_algos.structure_imitation.train` | `ROOT/data/` | `ROOT/models/structure_imitation/stats.npz` |
| 2b. Train the `diffusion` network | `python -m spikes.melody_algos.masked_diffusion.train` | `ROOT/data/` | `ROOT/models/masked_diffusion/model.pt` |
| 2c. Train the `rhythm-pitch` networks | `python -m spikes.melody_algos.rhythm_pitch_transformer.train` | `ROOT/data/` | `ROOT/models/rhythm_pitch_transformer/{rhythm,pitch}.pt` |
| 3. Build the shipped files | `python scripts/build_engine_data.py all` | `ROOT/data/`, `ROOT/models/` | `src/music_decoder/compose/data/engines/*.npz` |
| 4. Check the engines | `python -m spikes.melody_algos.engine_port_check research` (also `guitar`, `overlap`) | the engines, `ROOT/data/`, the research scores `ROOT/out/<folder>/scores.jsonl`, the two phrase models (below) | `ROOT/out/engine_check_<mode>.json`, and a cache `ROOT/data/runs_*.npy` |

Every trainer takes `--out DIR`. Use it for a trial run: without it a trainer overwrites the model that
the shipped data file was built from.

Step 2a is counting: the same export gives the same tables. Steps 2b and 2c are time-boxed on the wall
clock (16 minutes, and 5 plus 12.5 minutes), so a retrain gives a different network from the shipped
one, and the port check of step 4 has to be run again on it.

The export of step 1 is large and can be deleted once steps 2 to 4 are done; step 1 rebuilds it.

## The rating

`common/evaluate.py` rates a melody from 0 to 10 with the project's two phrase models, as the research
round did: the shipped one (`src/music_decoder/compose/data/phrase_model.npz`) and the one trained on
the larger corpus (`~/.music-decoder/datasets/lakh/models/phrase_model_picked.npz`, with
`tune_stats_full.json` beside it); `common/contract.py` holds the eight test pieces and the tune format. The rating favours
sparse tunes, and nobody has listened to most of what it rated: read
`docs/reports/2026-12-melody-algorithm-comparison.md` before relying on it.

## Reports

- `docs/reports/2026-12-melody-algorithm-comparison.md`: the ten algorithms compared, and the ranking.
- `docs/reports/2026-12-melody-engines.md`: the three engines against their research versions, the
  effect of the guitar limit, and what `imitation` reuses from its seed song.

## What was removed

The research round built ten algorithms and two baselines. Seven algorithms did not ship, and their
code was removed on 2026-12-30, together with the baselines, the research generators of the three that
shipped (the engine modules replace them) and the tools that cut the hand-over clips. All of it is in
git at commit `21238f8`: `git show 21238f8:spikes/melody_algos/<folder>/generate.py`.

| Removed folder | Method | Rating |
|---|---|---|
| `unit_recombination` | recombination of real bars | 4.89 |
| `critic_guided_search` | tree search with a learned critic | 4.89 |
| `skeleton_embellish` | skeleton first, then decoration | 4.16 |
| `chord_vae` | latent model (VAE) | 4.04 |
| `lookback_rnn` | note-by-note LSTM | 3.67 |
| `viewpoint_markov` | Markov model over several viewpoints | 3.61 |
| `constrained_markov` | Markov model with constraints | 3.59 |
| `baseline_v8` | the shipped `tune` engine's raw candidates | 2.63 |
| `baseline_random` | random notes of the scale | 0.29 |

For scale: the three shipped algorithms rated 5.77, 5.69 and 5.52, and real held-out tunes 5.41.
