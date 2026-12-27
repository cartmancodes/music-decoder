# Melody algorithms: ten proofs of concept compared

Design: `docs/superpowers/specs/2026-12-27-melody-algorithm-research-design.md`. Plan:
`docs/superpowers/plans/2026-12-27-melody-algorithm-pocs.md`. Literature survey behind the choice of
candidates: `reports/Melody generation algorithms survey.md` (not in git). Code: `spikes/melody_algos/`.
Run of 2026-12-27/28.

## Result

Ten algorithms from the research literature were each built as a small proof of concept. Each wrote 400
tunes (50 for each of 8 test pieces, 8 bars, with no picking) and the project's two phrase models rated
them.

| Rank | Algorithm | Family | Score (0-10) | 95% interval | Tunes rated 8+ | Flagged as copies |
|---|---|---|---|---|---|---|
| 1 | `structure_imitation` | structure first | 5.77 | 5.58-5.99 | 16% | 0.0% (own guard) |
| 2 | `masked_diffusion` | masked / discrete diffusion | 5.69 | 5.50-5.90 | 14% | 1.0% |
| 3 | `rhythm_pitch_transformer` | neural, rhythm then pitch | 5.52 | 5.28-5.75 | 17% | 4.8% |
| 4 | `unit_recombination` | recombination of real bars | 4.89 | 4.66-5.12 | 11% | 6.0% |
| 5 | `critic_guided_search` | tree search with a learned critic | 4.89 | 4.68-5.11 | 12% | 0.0% (own guard) |
| 6 | `skeleton_embellish` | skeleton then decoration | 4.16 | 3.94-4.39 | 8% | 0.0% (own guard) |
| 7 | `chord_vae` | latent (VAE) | 4.04 | 3.82-4.26 | 6% | 3.0% |
| 8 | `lookback_rnn` | neural, note by note (LSTM) | 3.67 | 3.45-3.88 | 6% | 1.5% |
| 9 | `viewpoint_markov` | Markov, several viewpoints | 3.61 | 3.42-3.79 | 2% | 0.0% (own guard) |
| 10 | `constrained_markov` | Markov with constraints | 3.59 | 3.42-3.77 | 3% | 0.0% (own guard) |

Anchors under the same rating:

| | Score | Note |
|---|---|---|
| Real tunes, held-out songs (8,334 passages) | 5.41 | 5.20 when major and minor count equally, as in the test pieces; 10.7% are flagged as copies, 18% rate 8+ |
| Today's engine (v8), raw candidates before its pick | 2.63 | 1.25% could not be read by the older model |
| Random notes of the scale | 0.29 | |

What this says:

- Every one of the ten beats the raw output of today's engine (2.63). The top three rate like real tunes.
- Places 1 to 3 are not separated: their intervals overlap. Places 4 and 5 are a tie (4.892 against
  4.891). The break between 3rd and 4th and the break between 5th and 6th are real (they hold when test
  pieces as well as tunes are resampled).
- The score measures how typical a tune is of real tunes as the two models see them. It is not a measure
  of how much listeners like a tune; the project's own blind rounds have shown the two differ. Nothing
  here has been listened to by a person.
- Two things flatter some scores and are set out under "What limits these numbers": the rating favours
  sparse tunes, and five builders filtered out copied runs while writing, without which the first place
  would not hold.

## The five best songs of the five best algorithms

A song here is one 8-bar tune. For each algorithm the best tune of each test piece was taken and the five
highest of those are listed, so the five are over five different chord progressions. Files are MP3s with
the melody on piano over a soft chord pad; the tunes themselves are in
`docs/reports/2026-12-melody-algorithm-top-songs.json`.

**1. `structure_imitation` (5.77)**

| File | Rating | Key | Tempo |
|---|---|---|---|
| `1-structure_imitation-song1.mp3` | 9.72 | A minor | 120 |
| `1-structure_imitation-song2.mp3` | 9.69 | D# major | 90 |
| `1-structure_imitation-song3.mp3` | 9.69 | G minor | 92 |
| `1-structure_imitation-song4.mp3` | 9.50 | G major | 76 |
| `1-structure_imitation-song5.mp3` | 9.30 | E minor | 78 |

**2. `masked_diffusion` (5.69)**

| File | Rating | Key | Tempo |
|---|---|---|---|
| `2-masked_diffusion-song1.mp3` | 9.45 | G# minor | 106 |
| `2-masked_diffusion-song2.mp3` | 9.26 | A minor | 120 |
| `2-masked_diffusion-song3.mp3` | 9.13 | G minor | 92 |
| `2-masked_diffusion-song4.mp3` | 9.04 | F# major | 104 |
| `2-masked_diffusion-song5.mp3` | 8.93 | C major | 118 |

**3. `rhythm_pitch_transformer` (5.52)**

| File | Rating | Key | Tempo |
|---|---|---|---|
| `3-rhythm_pitch_transformer-song1.mp3` | 9.90 | G major | 76 |
| `3-rhythm_pitch_transformer-song2.mp3` | 9.78 | F# major | 104 |
| `3-rhythm_pitch_transformer-song3.mp3` | 9.46 | D# major | 90 |
| `3-rhythm_pitch_transformer-song4.mp3` | 9.39 | C major | 118 |
| `3-rhythm_pitch_transformer-song5.mp3` | 9.36 | G# minor | 106 |

**4. `unit_recombination` (4.89)**

| File | Rating | Key | Tempo |
|---|---|---|---|
| `4-unit_recombination-song1.mp3` | 9.66 | F# major | 104 |
| `4-unit_recombination-song2.mp3` | 9.66 | G minor | 92 |
| `4-unit_recombination-song3.mp3` | 9.44 | E minor | 78 |
| `4-unit_recombination-song4.mp3` | 9.40 | G# minor | 106 |
| `4-unit_recombination-song5.mp3` | 9.31 | C major | 118 |

**5. `critic_guided_search` (4.89)**

| File | Rating | Key | Tempo |
|---|---|---|---|
| `5-critic_guided_search-song1.mp3` | 9.79 | F# major | 104 |
| `5-critic_guided_search-song2.mp3` | 9.47 | G minor | 92 |
| `5-critic_guided_search-song3.mp3` | 9.45 | D# major | 90 |
| `5-critic_guided_search-song4.mp3` | 9.24 | G# minor | 106 |
| `5-critic_guided_search-song5.mp3` | 9.23 | A minor | 120 |

A rating near 10 means both models found the tune exactly as surprising as a typical real tune. These 25
are sparser than real tunes: a median of 19 notes in 8 bars (14 to 29) against 27 for all generated tunes
and 30 for real passages, because the rating favours sparse tunes (see the limits below). Three of the 25
share a third or more of their 7-note figures with training songs (rhythm transformer songs 1 and 3,
recombination song 2); none has an 11-note run from one.

## How the comparison was run

- **Task.** Eight test pieces from `scripts/data/blind_round_pieces.json` (four major, four minor, 76 to
  120 bpm, 8 bars of chords). A tune is a list of notes on the eighth-note grid whose last bar is one held
  note. 50 tunes per piece, seeded, and no algorithm picks among its own output.
- **Training data.** The same for all: 88,728 training and 7,188 validation passages of 8 bars from
  9,952 and 867 songs of the project's corpus (POP909 and the Lakh MIDI melodies). The held-out songs were
  not given to anyone.
- **Judges.** `new` is the phrase model trained on the larger corpus (`phrase_model_picked.npz`); `v8` is
  the one shipped today. For each, a tune's distance `d` is how far its surprise per bar lies from the
  median of real tunes, in units of the real tunes' spread.
- **Rating.** `10 * exp(-(d_new + d_v8) / 2)`, and 0 for a tune that breaks the format, that a judge
  cannot read, that contains an 11-note run (pitch steps and timing) of a training song, or that shares
  half its 7-note figures with an earlier tune of the same algorithm and piece. An algorithm's score is
  the mean over its 400 tunes. The formula was fixed and committed before any proof of concept ran.
- **Fairness.** No builder was allowed to use the judges while building or tuning. Each scored once, at
  the end, except the two Markov builds, which were scored a second time after the contract correction
  described below. Limits per builder: 4 CPU threads, 3 GB, 20 minutes of training, 5 minutes to write
  the 400 tunes.
- **Who built what.** One Claude subagent (model Fable) per algorithm, four at a time, each given the same
  written contract and a task brief; a literature survey by six researcher subagents came first.

Checks run by the controller after the builds: every builder's code searched for judge use (none); two
builders picked at random (`constrained_markov`, `critic_guided_search`) rerun, giving byte-identical
tune files; all ten re-scored, giving byte-identical score files. An independent reviewer (a fresh
subagent that took no part) then recomputed every figure in this report from the score files, read each
builder's code for judge or held-out use (none found), and its findings are worked into the limits below.

## Full measures

| Algorithm | Score | Median d (new) | Median d (v8) | Feature match | Copies | Score without copy rule |
|---|---|---|---|---|---|---|
| real held-out tunes | 5.41 | 0.52 | 0.42 | 0.95 | 10.7% | 6.00 |
| real held-out tunes, major and minor weighted equally | 5.20 | | | | | 5.76 |
| `structure_imitation` | 5.77 | 0.61 | 0.46 | 0.78 | 0.0% | 5.77 |
| `masked_diffusion` | 5.69 | 0.68 | 0.36 | 0.78 | 1.0% | 5.74 |
| `rhythm_pitch_transformer` | 5.52 | 0.67 | 0.41 | 0.79 | 4.8% | 5.74 |
| `unit_recombination` | 4.89 | 0.86 | 0.55 | 0.71 | 6.0% | 5.18 |
| `critic_guided_search` | 4.89 | 0.92 | 0.59 | 0.73 | 0.0% | 4.89 |
| `skeleton_embellish` | 4.16 | 1.24 | 0.68 | 0.73 | 0.0% | 4.16 |
| `chord_vae` | 4.04 | 1.27 | 0.68 | 0.75 | 3.0% | 4.13 |
| `lookback_rnn` | 3.67 | 1.49 | 0.81 | 0.74 | 1.5% | 3.72 |
| `viewpoint_markov` | 3.61 | 1.37 | 0.78 | 0.67 | 0.0% | 3.61 |
| `constrained_markov` | 3.59 | 1.38 | 0.87 | 0.61 | 0.0% | 3.59 |
| today's engine, raw | 2.63 | 1.91 | 0.93 | 0.61 | 0.0% | 2.63 |
| random | 0.29 | 4.73 | 2.47 | 0.38 | 0.0% | 0.29 |

Feature match is the mean overlap (0 to 1) between the algorithm's tunes and real held-out tunes over the
project's tune features and the surprise itself; two halves of the real tunes match each other at 0.95.
No tune of any algorithm was a near-duplicate of an earlier one.

Score by test piece (pieces 0 to 3 major, 4 to 7 minor):

| Algorithm | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `structure_imitation` | 5.4 | 5.1 | 5.5 | 5.8 | 5.7 | 6.3 | 6.0 | 6.4 |
| `masked_diffusion` | 5.7 | 5.5 | 5.9 | 5.6 | 5.8 | 5.8 | 5.4 | 5.8 |
| `rhythm_pitch_transformer` | 6.1 | 5.8 | 5.2 | 5.9 | 4.8 | 5.2 | 5.5 | 5.7 |
| `unit_recombination` | 5.3 | 4.6 | 4.7 | 5.6 | 4.6 | 4.9 | 4.8 | 4.7 |
| `critic_guided_search` | 5.5 | 4.7 | 5.5 | 4.6 | 4.5 | 4.6 | 4.2 | 5.4 |
| `skeleton_embellish` | 4.5 | 4.0 | 5.0 | 4.1 | 4.2 | 4.5 | 3.4 | 3.8 |
| `chord_vae` | 4.4 | 4.1 | 4.1 | 3.8 | 3.2 | 4.1 | 5.1 | 3.7 |
| `lookback_rnn` | 4.1 | 3.6 | 3.6 | 4.1 | 2.8 | 3.0 | 4.2 | 4.0 |
| `viewpoint_markov` | 3.6 | 3.4 | 4.0 | 3.8 | 3.3 | 3.6 | 3.8 | 3.4 |
| `constrained_markov` | 3.7 | 3.3 | 4.4 | 3.8 | 3.4 | 3.4 | 3.7 | 3.0 |
| today's engine, raw | 2.2 | 2.3 | 3.1 | 3.0 | 1.6 | 2.4 | 3.1 | 3.4 |

## The ten proofs of concept

Each builder's own account, checks and numbers are in its `NOTES.md`. Costs are as the builders reported
them, on a machine shared with three other builds.

1. **`structure_imitation`** (Dai et al. 2021; Collins's templates). Takes a real training passage as a
   seed and keeps only its structure: each bar's rhythm, which bars repeat an earlier bar, and the
   direction of each step. New pitches are sampled from corpus statistics over the piece's chords. No
   training; 400 tunes in 1.3 s. Caveats: 186 of its 589 draws (32%) contained a copied 11-note run, 153
   of them from the seed itself, and were redrawn by its own guard; every tune carries a real passage's
   rhythm bar for bar and 53%
   of its intervals equal the seed's, so with the recombination (rank 4) it leans on real tunes more than
   the others, even though it has no copied 11-note run (its own guard removes them); the minor pieces
   draw seeds from only 86 songs.
2. **`masked_diffusion`** (Coconet; absorbing-state discrete diffusion). A small transformer (808,000
   weights) learns to fill masked slots given the chords; a tune is written by unmasking one slot at a
   time in random order. Training 17 minutes plus about 9 minutes comparing samplers, 400 tunes in 45 s.
   Caveats: still improving when training stopped; the usual confidence-ordered unmasking collapsed to near-empty tunes and was dropped; tunes are
   sparser than real ones (median 23 notes) and repeat bars less (rhythm 13% against 20%). It can keep
   chosen bars and rewrite the rest, which no note-by-note model can.
3. **`rhythm_pitch_transformer`** (CMT, Choi et al. 2021). One small transformer writes the rhythm, a
   second writes the pitches knowing the whole rhythm. Training 17.5 minutes, 400 tunes in 8 s, 8 MB.
   Caveats: memory during training reached 4.5 GB with the GPU's share, over the 3 GB limit; the pitch
   model overfits after four passes; 4.8% of tunes contain a copied 11-note run because it has no guard.
4. **`unit_recombination`** (Cope's EMI; unit selection). Chains whole bars of real tunes that fit the
   chord, scoring each join. Training under 30 s. Caveats: every bar is real by construction, so what is
   new is only the order; the cap on consecutive bars from one source changed almost nothing; 6.0% of
   tunes are flagged as copies, mostly from common figures such as repeated eighths.
5. **`critic_guided_search`** (Ferreira et al. 2022). A tree search over a simple note trigram, steered by
   a small network trained to tell real passages from the trigram's own output. Training 18 minutes, 400
   tunes in about 50 s. Caveats: the critic rates the search's results above real passages (it is being
   exploited); bars repeat a rhythm far less than in real tunes (0.135 against 0.337); its search settings
   were chosen on the chords of four of the test pieces with its own second critic, not on validation
   passages, which took about 8 minutes on top of 17.8 minutes of training.
6. **`skeleton_embellish`** (WuYun; MusicFrameworks). Writes two frame notes per bar on the strong beats,
   then fills between them, rhythm first and pitch second, from count tables. No gradient training.
   Caveats: its sampling temperatures were tuned for 22 minutes on the loaded machine, over the 20-minute
   line; no pitch material is restated between bars; 92% of fill draws are rejected by its own range
   rule.
7. **`chord_vae`** (EC2-VAE, Yang et al. 2019). A variational autoencoder with separate rhythm and pitch
   codes per two-bar segment. Caveats: the codes carry little (the decoders do most of the writing); each
   segment is also told the previous ending pitch, which the original design does not do; some tunes
   begin with bars of silence.
8. **`lookback_rnn`** (Magenta's MelodyRNN). An LSTM that also sees what happened one and two bars
   earlier. The look-back helps (validation loss 1.657 against 1.715 bits per slot; repeated bar rhythms
   0.19 against 0.08, real 0.23). Caveats: overfits quickly; empty bars tend to repeat.
9. **`viewpoint_markov`** (Conklin and Witten; IDyOM). A variable-order Markov model over several views
   of the melody with back-off. Chord conditioning and long contexts both help (3.86 bits per note in
   full, 4.01 without chords, 4.13 with short contexts only). 166 MB of tables.
10. **`constrained_markov`** (Pachet and Roy 2011). A Markov model sampled exactly under constraints
    (chord tones on strong beats and a cadence; a repeated rhythm only in its third feature sample).
    Caveats: the automaton that bounds copying was not built; tunes with a copied 8-note run or an
    unreadable range are rejected whole instead (56% of draws accepted).

## What limits these numbers

- **The judge is a typicality meter.** It rewards tunes whose bar-by-bar surprise matches real tunes. In
  the project's blind round of 2026-11 the pick of 200 by this measure beat the engine before it (6.5
  against 5.4), but the measure has never been shown to order tunes by liking. A listening round is the
  only way to confirm the ranking.
- **The rating favours sparse tunes.** In every algorithm most tunes are more surprising than the target
  (61% to 99% of them, depending on the algorithm and the judge), so a tune with fewer notes, which
  carries less surprise per bar, lands closer to it. Across the ten, rating and note count correlate at -0.64: tunes of 15 to 19 notes average 7.3, tunes
  of 30 to 36 notes 3.2 (in real tunes the correlation is only -0.12). `masked_diffusion` writes the
  sparsest tunes (54% under 24 notes; the others 13% to 37%). Counting only tunes of 24 notes or more, the
  top three read 5.15 (`structure_imitation`), 4.85 (`rhythm_pitch_transformer`) and 4.66
  (`masked_diffusion`), with `unit_recombination` at 3.80: the same three lead, in a different order.
- **The first place depends on a copy filter.** The copy rule was public and five builders filter copied
  runs while writing, with tables built from the training songs by their own code: `structure_imitation`,
  `critic_guided_search`, `skeleton_embellish`, `viewpoint_markov` and `constrained_markov`. The other
  five do not. For `structure_imitation` the filter redrew 32% of draws; without it, under the rule as
  fixed, it would score about 3.9 and stand near 7th. With the rule switched off for everyone the order is
  unchanged (5.77, 5.74, 5.74, 5.18, 4.89, then as in the table), but 4th and 5th are then 0.29 apart
  instead of tied. A copy filter is a sensible part of any of these methods; the point is that the place
  of each algorithm reflects whether its builder added one.
- **The top three keep the most from real tunes or from the judge's own design.** `structure_imitation`
  borrows whole rhythms; the neural models (ranks 2 and 3) are the same kind of model as the judge and
  were trained on the same passages. Both effects favour them under this judge.
- **Real tunes are not beaten.** The real-tune anchor (5.41) is 79% major passages, which rate higher
  (5.55) than minor ones (4.86); weighted like the test pieces it is 5.20. Real tunes also lose to the copy
  rule, because held-out songs share 11-note runs with training songs in 10.7% of passages (other versions
  of the same song, and common figures). Without the rule and weighted equally they rate 5.76, level with
  the top three (5.77, 5.74, 5.74). "Rates like real tunes" is the right reading, not "beats real tunes".
- **The older judge's target is off-centre for this data.** Its target surprise (14.9 major, 14.2 minor)
  was set on POP909 songs, while the real tunes used here sit at 16.8 and 16.9 under it. Re-centring both
  judges on the real tunes used here swaps 2nd and 3rd (5.56 against 5.65) and 4th and 5th (5.12 against
  5.16) and reorders the last three (3.94 to 4.03), all inside the ties already stated; first place and
  the two real breaks stay.
- **Small budgets.** Twenty minutes of training on a shared laptop. The neural models were under-trained
  and would likely move with more; the count-based ones would not.
- **Eight chord progressions, 8 bars, eighth notes only.** Nothing here tests longer form, sixteenths,
  swing or a second section.
- **One correction during the run.** The contract first told builders that pitches up to 19 semitones
  above the anchor were readable; the older judge reads only up to 17, measured from the tonic at or below
  the tune's own median. This zeroed 30 tunes of `viewpoint_markov` and 10 of `constrained_markov`. The
  contract was corrected, both regenerated only those tunes (3.33 to 3.61 and 3.49 to 3.59, which
  swapped 9th and 10th), and the builders still running were told before they scored. The judge and the
  rating were not changed.
- **Limits exceeded.** `rhythm_pitch_transformer` went over the memory limit; `skeleton_embellish`,
  `critic_guided_search` and `masked_diffusion` spent 8 to 22 minutes choosing settings on top of their
  training, which the 20-minute line did not clearly cover. `critic_guided_search` chose its search
  settings on the chords of test pieces 0, 3, 4 and 7 (with its own critic, never the judge) instead of on
  validation passages. None of this plausibly moves a place across the two real breaks, but the ten did
  not run under exactly the same ceiling.

## Feature samples

Each builder rendered three short clips showing its method's own feature
(`<algorithm>-feature-1.mp3` to `-3.mp3`):

| Algorithm | 1 | 2 | 3 |
|---|---|---|---|
| `viewpoint_markov` | full model | short contexts only, same seed | no chord conditioning, same seed |
| `constrained_markov` | unconstrained | with the constraints | with an extra constraint |
| `unit_recombination` | the chain | bars picked at random among chord matches | the chain without the copying cap |
| `rhythm_pitch_transformer` | a tune | the same rhythm, new pitches | a hand-fixed rhythm, sampled pitches |
| `structure_imitation` | a seed's structure on a major piece | the same on a minor piece | a second realisation on the first piece |
| `skeleton_embellish` | the skeleton alone | with fills | a second draw of fills |
| `lookback_rnn` | with look-back | without, same seed | continuing a given two-bar opening |
| `masked_diffusion` | a tune | bars 1-2 and 5-6 kept, the rest rewritten | a hand-fixed rhythm, pitches generated |
| `chord_vae` | a sample | the same pitch code, a second rhythm code | the midpoint of two tunes' codes |
| `critic_guided_search` | the base model alone | the search from the same seed | a wider search |

## What I would do next

1. Put the top three and today's engine into a blind listening round, each with the engine's existing
   pick of 200 applied, since that is how a tune would actually ship. The score above is for unpicked
   output and says nothing about which algorithm gains most from the pick. Match the note density of the
   clips across arms, or the round will mostly measure sparse against busy.
2. Before another comparison by this rating, correct its lean towards sparse tunes (for example compare
   each tune with real tunes of the same note count) and re-centre the older judge's target.
3. If one direction has to be chosen before listening, the evidence points weakly to settling the rhythm
   before the pitches: two of the three leaders do (a borrowed rhythm, a rhythm model) and the two Markov
   models that write note after note are last. It is weak because `masked_diffusion` writes rhythm and
   pitch together and `skeleton_embellish`, which also writes rhythm first, is 6th.
4. `structure_imitation` is the cheapest to adopt (no training, a second and a half for 400 tunes), but it
   reuses a real song's rhythm bar for bar and a third of its raw draws repeat a run of its seed, so it
   needs its copy filter and a decision on originality before anything built on it is sold. A rhythm model
   in its place (as in rank 3) avoids the question.
5. `masked_diffusion` rewrites part of a tune while keeping the rest as its normal way of working, a
   feature the composer does not have today (`constrained_markov` can also hold notes fixed and sample the
   rest).

## Reproducing and what was kept

The code for all ten, the contract, the judge harness and the ranking script are in
`spikes/melody_algos/` on branch `research/melody-algorithms`. To rerun: `common/data.py` exports the
training passages, each folder's `train.py` and `generate.py` rebuild its tunes (seeded), and
`common/evaluate.py score <algorithm>` then `table` rebuild the ranking; `common/deliver.py` renders the
top songs.

After the run, to free disk space as asked, these were deleted from
`~/.music-decoder/research/melody-algos/`: the exported training data (122 MB), the 4,800 generated tunes,
the builders' clips other than the delivered ones, the large count tables (159 MB for `viewpoint_markov`)
and the copy-filter tables, all of which the code rebuilds. Kept there: the small trained models (about
30 MB), because training was time-boxed on a shared machine and would not reproduce the same weights; the
score files and the real-tune measures (10 MB), from which every figure here can be recomputed; and the
delivered clips (23 MB). Kept in git: the 25 delivered tunes
(`docs/reports/2026-12-melody-algorithm-top-songs.json`) and the ranking
(`docs/reports/2026-12-melody-algorithm-table.json`). The Lakh corpus and both judges are untouched.
