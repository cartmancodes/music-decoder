# Melody algorithms from the research literature: comparison design

Date: 2026-12-27. Status: written without a review round; the user's standing instruction for this task is
to proceed without questions, so every choice below is mine and is listed as such.

## 1. Why

The shipped composer (v8) writes 200 candidate tunes from statistics of real tunes and keeps the one the
phrase model finds as surprising as a real tune. Two blind rounds showed that this pick helps, and the
larger corpus (10,829 tunes) made the phrase model a better judge, but the generator itself has not changed
since v6. The user asked for a survey of the academic work on music composition algorithms, a proof of
concept of each promising one with samples, and a ranking by "our model evaluation": the top five
algorithms and each one's five best-rated songs.

## 2. Goals, non-goals, anti-goals

Goals
- A cited survey of the families of symbolic melody-generation algorithms, and of how generated melodies
  are evaluated.
- One proof of concept per promising family, all solving the same task on the same data, so that their
  outputs are comparable.
- One table that ranks the algorithms by the project's own judge, with the numbers that qualify the rank
  (copying, sameness, how far the output's statistics are from real tunes).
- The five best-rated tunes of each of the five best algorithms, as audio.

Non-goals
- Shipping any of them into the composer. That is a later decision, and it needs a blind round: the judge
  measures how typical a tune is, not whether a listener likes it.
- Polyphony, lyrics, audio models, song form beyond 8 bars.
- Faithful re-implementations at paper scale. Each proof of concept is the paper's idea at laptop scale.

Anti-goals
- A ranking that the proofs of concept could game. They do not see the judge while generating, and the
  rating formula below was fixed before any of them was written.
- Leaving large files behind. The user asked (2026-12-27) that songs be deleted after training and
  assessment and that memory use stay low: section 8.

## 3. What is fixed for every algorithm

The contract is `spikes/melody_algos/README.md`. In short: 8 test pieces (the blind round's: four major, four
minor, 76 to 120 bpm), 8 bars each; a tune is onsets on the eighth grid with MIDI pitches, the last bar one
held note; 50 tunes per piece, unpicked; training data is the judge's own training part (88,728 real 8-bar
passages from 9,952 songs, POP909 and Lakh) and nothing else; at most 20 minutes of training, 4 threads and
3 GB of memory.

The eighth grid and the held last note are the shipped composer's own conventions, and the judge's target
is set from eighth-grid passages, so tunes outside them could not be rated fairly.

## 4. The judge and the rating (fixed before the proofs of concept ran)

Judges. `new`: the phrase model trained on the larger corpus (`phrase_model_picked.npz`). `v8`: the shipped
phrase model. Each gives a tune's bits per bar `S` and the shipped picker's distance
`d = |S - median| / IQR` from held-out real tunes of the same mode.

A tune's rating is `10 * exp(-(d_new + d_v8) / 2)`, and 0 when the tune
- breaks the contract, or either judge cannot read it (a note outside its pitch range);
- copies: some run of 11 notes (intervals and rhythm) occurs in a training tune;
- repeats: it shares at least half of its 7-note runs with an earlier tune the same algorithm wrote for the
  same piece.

An algorithm's score is the mean rating of its 400 unpicked tunes. Ties go to the higher feature match: the
mean overlapped area, over the judge's melody features and `S_new`, between the algorithm's tunes and
held-out real passages.

An algorithm's five best songs are the best-rated tune of each piece, the top five of those, so that the
five are five different pieces.

Why this shape
- The distance to the real-tune median is the shipped pick criterion, so it is "our model evaluation" and
  not a new invention. The evaluation literature supports it as a filter (liking follows an inverted U in
  information content; Gold et al. 2019) and warns against plain likelihood, which rewards bland and
  repeated output; a distance from the median penalises both too little and too much surprise.
- Two judges instead of one, because a generator trained on the same data as a judge resembles it. The
  shipped judge was trained on POP909 only.
- Copying and repetition are gates because a judge of typicality rates a memorised real passage and a
  hundred copies of one good tune highly (Yin et al. 2022 on copying; Zhang et al. on the likelihood trap).
- The mean over unpicked output measures the generator, not a picker. Any of these generators can be put
  behind the shipped pick-of-200 later.

Anchors, scored the same way: held-out real passages 5.41 (10.7% of them count as copies because the
training part holds other versions of some songs), the shipped engine's raw candidates 2.63, random scale
notes 0.29.

Known limits. The rating says how typical of real tunes a tune is under two small language models. It is
not a measure of liking: in the project's own data the good-song label does not separate melodies, and in
the blind round of 2026-11-25 tunes written by a phrase model were not rated above the picked ones. Only a
listening round settles which algorithm a listener prefers.

## 5. Approaches considered for the comparison itself

A. One contract, one judge, unpicked output (chosen). Comparable numbers, cheap, and the judge exists.
B. Each algorithm in its paper's own setting, compared by its own metrics. Rejected: the numbers would not
   be comparable, and most papers' settings do not fit 8-bar chord-conditioned tunes.
C. Rank by a blind listening round. The right measure of liking, but ten algorithms need at least 80 clips
   scored, and the user is away until 2027-01-04. Kept as the follow-up for the top algorithms.

## 6. Candidates

From the survey (`reports/Melody generation algorithms survey.md`, notes in `research_notes/`). Each is one
folder under `spikes/melody_algos/`.

| # | Folder | Family | Source idea | Why it is promising |
|---|---|---|---|---|
| 1 | `viewpoint_markov` | statistical | variable-order Markov over several viewpoints (Conklin & Witten 1995; Pearce's IDyOM; PPM back-off) | the standard small-data model; a Markov method matched a Music Transformer in Yin et al. 2023 |
| 2 | `constrained_markov` | statistical with constraints | Markov constraints with exact sampling (Pachet & Roy 2011), MaxOrder against copying (Papadopoulos et al. 2014) | steers a Markov model to chord tones and a cadence without breaking its statistics; limits copying by design |
| 3 | `unit_recombination` | recombination | Cope's EMI; unit selection (Bretan et al. 2016) | the only family not rated below its human model in a listening test (with documented copying, hence a cap) |
| 4 | `rhythm_pitch_transformer` | neural, note by note | chord-conditioned melody transformer, rhythm first then pitch (CMT, Choi et al. 2021; MINGUS) | the purpose-built neural design for melody over chords; small |
| 5 | `structure_imitation` | structure first | Dai et al. 2021 statistical imitation of a seed song's structure; Racchmaninof templates (Collins et al.) | smallest reported gap to human songs, with a few hundred songs |
| 6 | `skeleton_embellish` | hierarchical | skeleton notes then embellishment (WuYun, Zhang et al. 2023; MusicFrameworks' basic melody, Dai et al. 2021) | separates the tune's frame on strong beats from its decoration |
| 7 | `lookback_rnn` | neural, note by note | LSTM with look-back inputs and repeat labels (Magenta MelodyRNN, Improv RNN) | the only neural family built at the 10,000-tune scale |
| 8 | `masked_diffusion` | masked / discrete diffusion | Coconet (Huang et al. 2017); absorbing-state discrete diffusion (SCHmUBERT, D3PIA) | the family the indirect evidence favours on small data; constraints by clamping |
| 9 | `chord_vae` | latent | chord-conditioned VAE with rhythm and pitch latents (EC2-VAE, Yang et al. 2019; MusicVAE) | the latent-space family's best fit to the task |
| 10 | `critic_guided_search` | search | tree search over a base model with a real-against-generated critic (Ferreira et al. 2022); the evolutionary and local-search line as background | the one search method with a listening result in its favour |

Left out, with the reason
- GANs (MidiNet, SeqGAN): unstable to train and no evidence of an advantage on melody.
- Reinforcement-learning tuning (RL Tuner): beat only base models with gross faults; needs a reward, and the
  only good reward here is the judge.
- Evolutionary search on hand-written or likelihood fitness: no automatic-fitness system has a listening
  result; the literature reports shapeless or bland output. Its strongest relative is candidate 10.
- Large pretrained models (MuPT, NotaGen, Anticipatory Music Transformer): not trainable in 20 minutes on a
  laptop, and using their weights would test their training data, not an algorithm on ours.
- Grammars and GTTM-based generation: need tree annotations the corpus does not have.

## 7. Left to the builders

Model sizes, tokenisations, smoothing, sampling temperatures and every other hyperparameter, within the
contract. Each builder records its choices and what it would do with more time in its `NOTES.md`.

## 8. Clean-up

When the table and the audio samples exist: delete the exported training data, the trial models, every
`tunes.jsonl` and every rendered clip except the 25 delivered ones (their tunes are kept as a small JSON
file beside the report, so they can be rendered again). The Lakh corpus and the judges stay. Proofs of
concept run at most four at a time.
