# Melody Algorithm Proofs of Concept Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:dispatching-parallel-agents. Each task is
> an independent spike built by one agent in its own folder; at most four run at a time.

**Goal:** One proof of concept per promising family of melody-generation algorithm, each writing 400 tunes
for the same 8 pieces, so the project's judge can rank them.

**Architecture:** A shared harness (`spikes/melody_algos/common/`, already built) fixes the task, the tune
format, the training data, the scoring and the audio rendering. Each task adds one folder
`spikes/melody_algos/<algo>/` that trains on the exported data and writes `tunes.jsonl`. The controller runs
the ranking (`evaluate.py table`) once every task has finished.

**Tech Stack:** Python 3, numpy, PyTorch (CPU or MPS) where a task says neural; nothing new is installed.

**Spec:** `docs/superpowers/specs/2026-12-27-melody-algorithm-research-design.md`

## Global Constraints

- The contract is `spikes/melody_algos/README.md`: read it first and follow it exactly (tune format, data,
  fairness rules, limits, where files go).
- These are spikes: no unit tests, no type checking, no commits. The check is that
  `contract.problems(spec, tune)` is empty for all 400 tunes and that `evaluate.py score <algo>` runs.
- Never use the judge to generate, pick, filter or tune: no `phrase_model*.npz`, no `tune_stats*.json`, no
  `common/evaluate.py` and no `music_decoder.compose.tune` / `.melody` / `.api` before `tunes.jsonl` is
  final. Score once at the end and report the numbers as they come; do not regenerate after seeing them.
- Limits: one process, at most 4 CPU threads, under 3 GB of memory, at most 20 minutes of training in total,
  at most 5 minutes to write the 400 tunes. Tune k of a piece uses seed `spec.seed * 1000 + k`.
- Train only on `data.windows("train")` / `data.songs("train")`; choose hyperparameters on
  `data.windows("valid")` with the algorithm's own measures (its validation loss, its own statistics).
- Research notes with the papers' details are in
  `/Users/shubhojeet/Projects/music-decoder/research_notes/Melody generation algorithms survey/` (called
  NOTES below). Read the sections a task names before designing; do not search the web.
- Every task writes these files and nothing else:
  - `spikes/melody_algos/<algo>/generate.py` (run with no arguments it writes
    `~/.music-decoder/research/melody-algos/out/<algo>/tunes.jsonl`; a `train.py` beside it if training is a
    separate step; models go to `~/.music-decoder/research/melody-algos/models/<algo>/`);
  - `spikes/melody_algos/<algo>/NOTES.md` with exactly these headings: `## The idea in the literature`
    (3-6 sentences, papers named), `## What this proof of concept does` (precise enough to rebuild),
    `## Choices and settings`, `## Own measurements` (the algorithm's own validation numbers; no judge
    numbers), `## Costs` (training time, time to write 400 tunes, model size on disk, peak memory if
    known), `## Feature samples` (see next point), `## Judge numbers` (the summary printed by
    `evaluate.py score <algo>`, pasted), `## Limits and next steps`;
  - three feature samples: `~/.music-decoder/research/melody-algos/out/<algo>/samples/feature-1.mp3` to
    `feature-3.mp3`, rendered with `common/render.py`'s `render_mp3`, each showing something this
    algorithm can do that the task names (chosen by the algorithm's own logic, not by the judge), with one
    line each in NOTES.md saying what to listen for.
- Report back in under 200 words: status (DONE / DONE_WITH_CONCERNS / BLOCKED), the pasted judge summary,
  the costs, and anything that makes the numbers untrustworthy. Do not paste code.

## Review Focus

- A proof of concept that reads the judge (directly or through the shipped composer) while generating: the
  ranking would be meaningless. Checked by a search of each folder's imports and file reads.
- Tunes that pass the contract but are degenerate: the same tune 50 times, or one bar repeated. The rating's
  repeat rule catches the first; the controller listens to the feature samples for the second.
- Copying: a method that pastes training passages rates like a real tune. The rating's copy rule gives such
  tunes 0; recombination and nearest-neighbour methods must cap what they take from one source.
- Seeds: rerunning `generate.py` must write the same file.
- Budget: a task that trains for an hour is not comparable with the others; report over-runs.

---

### Task 1: viewpoint_markov

**Files:** Create `spikes/melody_algos/viewpoint_markov/{generate.py,NOTES.md}`.

**Read first:** NOTES `statistical_and_grammar_models.md` (the sections on variable-order Markov models and
on multiple viewpoint systems / IDyOM).

**Build:** A multiple-viewpoint, variable-order Markov model of melody, sampled by a random walk.
- Events are notes: (gap to the previous onset in eighths, pitch relative to the anchor). Derive viewpoints
  per event: scale degree (pitch mod 12), melodic interval, gap, position in the bar, whether the pitch is
  a chord tone of the current chord, and the linked viewpoint (interval, gap).
- For each chosen viewpoint (or linked pair) keep counts for contexts of order 0 to at least 4, and predict
  with PPM-style back-off (escape method C or better; say which). Condition every context on the current
  chord (root relative to the tonic, quality) or on chord-tone membership, and on the bar position, so the
  model follows the harmony and the metre.
- Combine the viewpoints' distributions over the next (gap, pitch) with a weighted geometric mean whose
  weights fall with each distribution's entropy (Pearce's scheme); pick the bias on validation
  cross-entropy.
- Generate bars 1 to 7 left to right over the piece's chords, then add the cadence note.

**Feature samples:** the same seed with (1) the full model, (2) order 0-1 contexts only, (3) pitch
viewpoints without the chord conditioning.

**Acceptance:** 400 valid tunes; validation cross-entropy per note reported for the full model and for the
two ablations.

### Task 2: constrained_markov

**Files:** Create `spikes/melody_algos/constrained_markov/{generate.py,NOTES.md}`.

**Read first:** NOTES `statistical_and_grammar_models.md` (Markov constraints, MaxOrder), and
`search_optimisation_and_rl.md` (the constraint-programming section, for Pachet and Roy's lead sheets).

**Build:** A Markov model over the 56 eighth slots of bars 1 to 7, sampled exactly under constraints.
- State per slot: no onset, or an onset at a relative pitch. Transition probabilities depend on the
  previous sounding pitch, the slots since it, the position in the bar and the current chord (use a state
  that makes the chain first-order, e.g. (last pitch, slots since onset); smooth with back-off).
- Unary constraints, enforced exactly by backward messages over the chain (Pachet & Roy 2011), not by
  rejection: an onset on the first slot of every bar, a chord tone on the first slot of every bar where the
  chord changes, and a last note within a third of the cadence pitch.
- Against copying (Papadopoulos, Roy & Pachet 2014): no run of 8 or more notes may equal a run in the
  training data. An exact MaxOrder automaton is the paper's way; resampling the offending stretch is
  acceptable if the automaton does not fit the time: say which was done.

**Feature samples:** one piece (1) unconstrained, (2) with the constraints, (3) with an extra constraint of
the builder's choice (for example a fixed rhythm in bars 1-2 repeated in bars 5-6).

**Acceptance:** 400 valid tunes that all satisfy the three constraints (assert it); the share of
unconstrained samples that would have satisfied them by chance, reported.

### Task 3: unit_recombination

**Files:** Create `spikes/melody_algos/unit_recombination/{generate.py,NOTES.md}`.

**Read first:** NOTES `structure_hierarchy_and_recombination.md` section 4 (EMI, unit selection, how joins
are scored and how copying is limited).

**Build:** Tunes assembled from one-bar units of real melodies.
- Units: every bar of the training passages, stored with its chord (root relative to the tonic, quality),
  mode, position in its phrase, and its first and last pitch.
- For each of bars 1 to 7 the candidates are units whose chord matches the piece's bar (same quality and
  root relative to the tonic; back off to same quality transposed to the root, then to chord-tone overlap).
- Choose the sequence by sampling from a chain (forward filtering, backward sampling, so that 50 tunes
  differ) whose cost is: the join's interval and rhythm likelihood under corpus statistics of real bar
  joins, register continuity, and the match of phrase position.
- Copying cap: two neighbouring bars never come from the same source passage, and no tune takes more than
  two bars from one song.

**Feature samples:** one piece (1) by the chain, (2) units chosen at random among chord matches (no join
cost), (3) the chain with the copying cap removed (expect it to stitch long real stretches).

**Acceptance:** 400 valid tunes; the share of tunes with an 11-note run found in a training song, computed
by the builder's own exact check, with and without the cap.

### Task 4: rhythm_pitch_transformer

**Files:** Create `spikes/melody_algos/rhythm_pitch_transformer/{train.py,generate.py,NOTES.md}`.

**Read first:** NOTES `autoregressive_neural_models.md` sections 3, 5 and 7.

**Build:** A chord-conditioned melody transformer in two stages (the CMT design).
- Rhythm model: a causal transformer over the 64 slots predicting onset or no onset, given the chord
  stream (root, quality, next chord), slot in bar, bar index, mode and tempo bucket.
- Pitch model: a causal transformer predicting the pitch at each onset given the whole rhythm (known in
  advance, as in CMT), the chords and the earlier pitches.
- Small: about d = 128, 4 layers, 4 heads each. Train both on the training passages (transposition is
  already removed by the relative pitch; no augmentation needed).
- Sampling: compare plain temperature 1.0, temperature 0.9 and typical sampling on validation by how close
  the samples' mean negative log-likelihood under the model itself is to that of real validation passages
  (Bjare et al. 2023's argument), and use the closest.

**Feature samples:** (1) a tune from the chosen sampler, (2) the same rhythm with a second pitch draw,
(3) a rhythm fixed by hand (a bar pattern repeated) with sampled pitches.

**Acceptance:** 400 valid tunes; validation loss (bits per slot for rhythm, bits per note for pitch).

### Task 5: structure_imitation

**Files:** Create `spikes/melody_algos/structure_imitation/{generate.py,NOTES.md}`.

**Read first:** NOTES `structure_hierarchy_and_recombination.md` sections 1 (Dai's imitation paper) and 4
(Racchmaninof templates, MorpheuS).

**Build:** New pitches on a real passage's structure.
- For each tune pick a seed: a training passage of the piece's mode whose chords change at the same bars
  (or the nearest such).
- Take from the seed only its structure: each bar's onset pattern, which bars repeat an earlier bar's
  rhythm or its contour (found by comparing the seed's bars), and the direction (up, down, same) of each
  move.
- Write pitches for that rhythm over the piece's chords by sampling from corpus statistics: the scale
  degree given chord and metric strength, the interval size given the seed's direction at that note, and
  chord tones on strong beats. A bar that repeats an earlier bar in the seed repeats the new tune's earlier
  bar, moved by scale steps to fit its chord.
- No pitch of the seed is reused, and a seed is used for at most one tune per piece.

**Feature samples:** one seed's structure realised (1) on a major piece, (2) on a minor piece, and (3) a
second realisation of the same seed on the first piece.

**Acceptance:** 400 valid tunes; the share of tunes whose bars repeat as the seed's did (assert it); the
builder's own exact check that no tune has an 11-note run from its seed.

### Task 6: skeleton_embellish

**Files:** Create `spikes/melody_algos/skeleton_embellish/{generate.py,NOTES.md}`.

**Read first:** NOTES `structure_hierarchy_and_recombination.md` sections 2 (WuYun, Compose & Embellish)
and 1 (MusicFrameworks' basic melody).

**Build:** A two-level generator: frame first, decoration second.
- Reduce every training passage to a skeleton: the note sounding on beats 1 and 3 of each bar (slots 0 and
  4), preferring the note that starts there; record what lies between consecutive skeleton notes as a
  fill: its onset pattern and its pitches relative to the two skeleton notes.
- Skeleton model: the next skeleton pitch given the two before it, the chord, the bar's position in the
  phrase and the mode (counts with back-off, or a small network: say which).
- Fill model: a fill given the interval between its two skeleton notes, the chord and the half-bar's
  position (sampled from the fills seen in that context, backing off to fewer conditions).
- Generate the skeleton for bars 1 to 7 ending at the cadence pitch, then the fills.

**Feature samples:** (1) a skeleton alone (two notes per bar), (2) that skeleton with fills, (3) the same
skeleton with a second draw of fills.

**Acceptance:** 400 valid tunes; how many distinct fills the model holds and how often back-off was needed.

### Task 7: lookback_rnn

**Files:** Create `spikes/melody_algos/lookback_rnn/{train.py,generate.py,NOTES.md}`.

**Read first:** NOTES `autoregressive_neural_models.md` sections 1, 5 and 7.

**Build:** Magenta's Lookback RNN idea with chords (Improv RNN), on the eighth grid.
- One token per slot: no onset or an onset at a relative pitch. A 2-layer LSTM of about 256 units.
- Inputs per step: the previous token; the tokens one bar (8 slots) and two bars (16 slots) back; flags
  for whether the previous token repeated the one a bar or two bars before; the slot in the bar as binary
  counters; the current and next chord; mode and tempo bucket.
- Outputs: the tokens plus two labels, repeat-one-bar-back and repeat-two-bars-back; a training target is
  the repeat label when it applies (as in the Lookback RNN).
- Train a second model without the look-back inputs and labels, same size, for the comparison.
- Sampling temperature chosen as in Task 4 (closest to real validation passages by the model's own
  negative log-likelihood).

**Feature samples:** (1) the look-back model, (2) the model without look-back, same seed, (3) the look-back
model primed with a two-bar opening it has to continue.

**Acceptance:** 400 valid tunes; validation loss of both models; the share of bars in the samples that
repeat the rhythm of the bar one or two back, for both models and for real validation passages.

### Task 8: masked_diffusion

**Files:** Create `spikes/melody_algos/masked_diffusion/{train.py,generate.py,NOTES.md}`.

**Read first:** NOTES `latent_diffusion_and_infilling_models.md` sections 3, 4 and 5.

**Build:** An absorbing-state discrete diffusion model, equivalently a masked model with iterative
unmasking (Coconet's orderless training; SCHmUBERT; D3PIA).
- A bidirectional transformer (about d = 128, 4 layers) over the 64 slots; each slot is no onset, an onset
  at a relative pitch, or MASK; chord stream, slot in bar, mode and tempo bucket added to every slot.
- Train to predict masked slots at mask rates drawn uniformly from (0, 1].
- Generate from all MASK with the last bar clamped to the cadence shape (the cadence pitch is chosen after
  bar 7 is known, or left to the model with only the rhythm clamped: say which), unmasking over a number
  of steps chosen on validation. Compare two samplers: random-order unmasking (the diffusion's ancestral
  sampler) and confidence-ordered unmasking (MaskGIT), and optionally Coconet's re-masking refinement.

**Feature samples:** (1) a tune from the chosen sampler, (2) infilling: bars 1-2 and 5-6 of that tune kept,
the rest regenerated, (3) a tune with a hand-fixed rhythm clamped and only pitches generated.

**Acceptance:** 400 valid tunes; validation loss by mask rate; the two samplers compared by the model's
own measures.

### Task 9: chord_vae

**Files:** Create `spikes/melody_algos/chord_vae/{train.py,generate.py,NOTES.md}`.

**Read first:** NOTES `latent_diffusion_and_infilling_models.md` section 1.

**Build:** A chord-conditioned variational autoencoder of melodies with separate rhythm and pitch latents
(EC2-VAE), sampled from the prior.
- Work on 2-bar segments (16 slots) as EC2-VAE does, or on the whole 8 bars with a hierarchical decoder as
  MusicVAE does: choose one and say why. Encoder: a bidirectional GRU over the slots. Latent: a rhythm
  part and a pitch part; the decoder first decodes the rhythm from the rhythm latent, then the pitches
  from the pitch latent, the rhythm and the chords.
- Guard against posterior collapse (KL weight annealed to a small beta, free bits) and report the KL per
  latent and the reconstruction accuracy.
- Generate by drawing latents from the prior and decoding over the piece's chords; for 2-bar segments,
  give neighbouring segments related latents (for example the same rhythm latent in bars 1-2 and 5-6) so
  the tune is not four unrelated pieces, and say what was done.

**Feature samples:** (1) a prior sample, (2) the same pitch latents with a second rhythm latent, (3) the
midpoint of the latents of samples 1 and another tune.

**Acceptance:** 400 valid tunes; reconstruction accuracy and KL on validation; whether the latents are
used (accuracy with the latent zeroed).

### Task 10: critic_guided_search

**Files:** Create `spikes/melody_algos/critic_guided_search/{train.py,generate.py,NOTES.md}`.

**Read first:** NOTES `search_optimisation_and_rl.md` (tree search and guided decoding; the evolutionary
section's findings on fitness functions).

**Build:** Search over a simple base model, steered by a learned critic of realness (Ferreira et al. 2022).
- Base model: a chord- and metre-conditioned bigram or trigram over slot tokens (deliberately simple).
- Critic: a small network (a GRU or a 1-D CNN over the 64 slots with the chord stream) trained to tell
  real training passages from the base model's own samples over the same chords; train it on prefixes of
  several lengths so it can value partial tunes.
- Search: Monte Carlo tree search with the base model as the policy and the critic as the value, or a
  stochastic beam search rescored by the critic at every bar: choose what fits 5 minutes for 400 tunes and
  say which. The critic is this task's own model; the project's judge stays out of it.
- Keep the 50 tunes of a piece different (different seeds; do not return the single best 50 times).

**Feature samples:** (1) a base-model sample, (2) the search result from the same seed, (3) the search with
a wider beam or more simulations.

**Acceptance:** 400 valid tunes; the critic's validation accuracy; the critic's mean score of base samples,
of search results and of real validation passages.

---

## After the tasks (controller)

1. For every folder: search for judge use (`phrase_model`, `tune_stats`, `evaluate`, `compose.tune`,
   `compose.melody`, `compose.api`) outside the final scoring; rerun `generate.py` for two tasks picked at
   random and compare the file's hash; run `evaluate.py score` myself.
2. `evaluate.py table`; write the comparison report; render the five best songs of the five best
   algorithms; send the audio as individual files.
3. One independent review of the comparison (a fresh agent reads the folders, the table and the report).
4. Clean-up per spec section 8.
