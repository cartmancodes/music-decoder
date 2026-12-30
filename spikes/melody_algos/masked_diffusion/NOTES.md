# masked_diffusion

> These notes describe the research run of 2026-12-28. The generator they mention (`generate.py`) is now
> the engine module `src/music_decoder/compose/engines/diffusion.py`; the research version is in git at
> commit `21238f8`. `train.py` here is still the trainer, but
> the network it trains (`Net`) is now defined in the engine module.

## The idea in the literature

Coconet (Huang et al., ISMIR 2017) trains one network to restore any hidden subset of a score, with the
number of hidden cells drawn uniformly, and samples by repeated re-masking and resampling. SCHmUBERT
(Plasser, Peter & Widmer, IJCAI 2023) states the same thing as absorbing-state discrete diffusion: the
forward process replaces tokens by MASK, a bidirectional transformer predicts the originals, and sampling
starts fully masked and reveals tokens over the steps. D3PIA (Choi et al., ICASSP 2026) shows a 2.2M
parameter model of this kind is enough for POP909. MaskGIT-style sampling reveals the tokens the model is
surest of first; the survey found it published for melody harmonisation but not for lead melodies.
Because the model reads both directions, any cell can be clamped (fixed notes, fixed rhythm, fixed ending)
and the rest written around it with no retraining.

## What this proof of concept does

- **Tokens.** 64 eighth slots; each is one of 33 classes: 32 relative pitches (-12..19 from the anchor) or
  "no onset". The network also reads a 34th input token, MASK.
- **Network** (`train.py`, `Net`). Bidirectional pre-norm transformer, d = 128, 4 layers, 4 heads,
  feed-forward 512, GELU, no dropout, 808,353 parameters. The input of a slot is the sum of embeddings of
  its token, chord root (12), chord quality (10), slot in bar (8), bar number (8), mode (2) and tempo
  bucket (8 buckets, edges 85/95/105/115/125/135/150 bpm), then a LayerNorm. Output: 33 logits per slot.
- **Training.** For each passage a number k is drawn uniformly from 1..64 and a random set of k slots is
  replaced by MASK; the loss is the mean cross-entropy over the hidden slots (Coconet's orderless
  objective; times 64 it is the expected cost of writing the passage in a random order, which is the
  absorbing-diffusion bound). AdamW (lr 1e-3, betas 0.9/0.98, weight decay 0.01), batch 128, gradient
  clip 1.0, 3% warm-up then cosine to zero on the wall clock, 16 minutes on MPS with the data kept on the
  CPU. Every 45 s the validation loss is measured with fixed masks and the best checkpoint is kept.
- **Generation** (`generate.py`). Start: slots 0..56 MASK, slots 57..63 "no onset" (visible from the first
  step), slot 56 forbidden to be "no onset". So only the rhythm of the cadence is clamped and **the model
  chooses the cadence pitch itself**, in the same pass as every other slot (`spec.cadence_pitch` is not
  used). Pitches +18 and +19 are switched off everywhere (the judges cannot read them).
- **Sampler used for the 400 tunes.** Random-order unmasking, one slot per step (57 network calls per
  tune), temperature 0.95. Each tune draws its order and its uniform numbers from
  `numpy.random.default_rng(spec.seed * 1000 + k)`; the network runs on the CPU, the 50 tunes of a piece
  in one batch. Two runs give the same file (md5 9b20411c… both times).
- **Contract check.** A tune that fails `contract.problems` (unreadable range, or fewer than 8 notes) is
  drawn again from the same random stream; after 8 failed tries the pitch range would narrow to the
  always-readable -5..+14 (never needed: no tune took more than 4 tries). 35 redraws were needed for the
  400 tunes (1 to 8 per piece).
- No picking: every tune that passes the contract is written.

## Choices and settings

- Bar number is added beside slot-in-bar (the brief lists only slot in bar; attention needs to know which
  bar a slot is in). Phrase-position fields (`since`, `until`, `restate`) are not used: the test pieces
  have none.
- Cadence: rhythm clamped, pitch left to the model. The clamp is in the training distribution: 17.0% of
  training passages end with a bar holding one note on its first slot.
- Dropout 0: the run sees each passage under 10 times and validation loss was still falling at the end.
- Batch 128 rather than 256: the GPU was shared with other builders and gave about 650 passages a second
  whatever the batch, so the smaller batch bought twice the updates.
- Sampler, steps and temperature were chosen by `generate.py --compare` (next section) with a rule fixed
  before the numbers were read: among settings no further from the real passages than the best one plus
  the gap two real sets show, take the one whose passages the model finds as likely as real ones, then
  the fewest steps. A first run of the grid had temperatures 1.0 and 0.9 only; they sat either side of the
  real passages' likelihood, so 0.95 (and MaskGIT's own noise level 4.5) were added and the grid rerun.
- Confidence sampler: candidates are sampled at every masked slot, the ones with the highest model
  probability are kept; "noise" adds Gumbel noise to the ranking, scaled by 1 - progress (MaskGIT).
- Coconet refinement, as tested: after the first pass, N rounds of hiding each generated slot with
  probability falling from 0.5 to 0.05 over the first 75% of rounds, resampling the hidden slots together.

## Own measurements

Validation loss (nats per hidden slot, 7,188 validation passages, 4 mask draws each), by mask rate:

| hidden slots | 1-8 | 9-16 | 17-24 | 25-32 | 33-40 | 41-48 | 49-56 | 57-64 | mean |
|---|---|---|---|---|---|---|---|---|---|
| loss | 0.754 | 0.832 | 0.914 | 0.999 | 1.099 | 1.207 | 1.342 | 1.552 | 1.087 |

Mean 1.087 nats per slot is about 70 nats for an 8-bar passage. Best checkpoint: the last evaluation
(step 6,716 of 6,754, 9.7 passes over the data); validation loss fell at every evaluation, so the model is
under-trained for its size, not over-fitted.

Samplers, each writing one free 8-bar passage (no cadence clamp) over the chords, mode and tempo of 512
validation passages, compared with those 512 real passages. "dist" is the mean of nine gaps (notes per bar
histogram, onset share per slot in bar, interval histogram, pitch-class histogram, chord-tone share,
in-scale share, rhythm-repeat share, exact bar-repeat share, share of 2-bar stretches found in training);
two disjoint real sets differ by 0.0148. "nll" is the model's own cost of the passages in nats per slot
(mean over 8 random hidden sets). "rhythm rep." / "bar rep." are the shares of bar pairs 1, 2 and 4 bars
apart with the same rhythm / the same notes.

| sampler | steps | dist | nll | notes | chord tones | in scale | rhythm rep. | bar rep. | distinct of 512 |
|---|---|---|---|---|---|---|---|---|---|
| real passages | - | 0 | 1.112 | 29.6 | 0.686 | 0.930 | 0.196 | 0.076 | 497 |
| random order | 4 | 0.0702 | 1.605 | 30.4 | 0.670 | 0.936 | 0.032 | 0.001 | 512 |
| random order | 8 | 0.0538 | 1.419 | 30.1 | 0.665 | 0.929 | 0.055 | 0.005 | 512 |
| random order | 16 | 0.0432 | 1.320 | 30.2 | 0.675 | 0.935 | 0.080 | 0.011 | 512 |
| random order | 32 | 0.0386 | 1.253 | 29.9 | 0.670 | 0.934 | 0.103 | 0.014 | 511 |
| random order | 64 | 0.0369 | 1.252 | 30.2 | 0.667 | 0.938 | 0.110 | 0.017 | 512 |
| **random order, temp 0.95** | **64** | **0.0378** | **1.104** | 27.1 | 0.685 | 0.937 | 0.130 | 0.026 | 510 |
| random order, temp 0.95 | 32 | 0.0383 | 1.131 | 27.3 | 0.689 | 0.933 | 0.124 | 0.019 | 511 |
| random order, temp 0.9 | 64 | 0.0470 | 0.987 | 24.8 | 0.699 | 0.942 | 0.147 | 0.032 | 510 |
| random order, temp 0.9 | 32 | 0.0475 | 1.003 | 24.6 | 0.694 | 0.936 | 0.145 | 0.033 | 511 |
| confidence | 8 | 0.2666 | 0.209 | 1.8 | 0.812 | 0.920 | 0 | 0 | 317 |
| confidence | 16 | 0.2810 | 0.147 | 1.1 | 0.840 | 0.926 | 0 | 0 | 133 |
| confidence | 32 | 0.3104 | 0.127 | 0.9 | 0.857 | 0.945 | 0 | 0 | 68 |
| confidence | 64 | 0.2784 | 0.117 | 0.7 | 0.875 | 0.942 | 0 | 0 | 39 |
| confidence, cosine schedule | 16 | 0.2701 | 0.167 | 1.4 | 0.817 | 0.927 | 0 | 0 | 211 |
| confidence, temp 0.9 | 64 | 0.2904 | 0.114 | 0.7 | 0.901 | 0.961 | 0 | 0 | 32 |
| confidence + noise 2 | 16 | 0.1538 | 0.440 | 9.5 | 0.787 | 0.953 | 0.363 | 0.143 | 450 |
| confidence + noise 2 | 64 | 0.1907 | 0.349 | 8.3 | 0.800 | 0.952 | 0.463 | 0.224 | 399 |
| confidence + noise 4.5 | 16 | 0.0807 | 0.750 | 17.8 | 0.741 | 0.950 | 0.211 | 0.058 | 501 |
| confidence + noise 4.5 | 64 | 0.1043 | 0.618 | 15.8 | 0.749 | 0.942 | 0.303 | 0.115 | 489 |
| random order + refinement (48 rounds) | 16 | 0.0485 | 1.300 | 31.8 | 0.660 | 0.937 | 0.089 | 0.014 | 512 |
| random order + refinement (64 rounds) | 64 | 0.0429 | 1.320 | 31.6 | 0.663 | 0.936 | 0.096 | 0.019 | 512 |

What the table says:

- **Confidence-ordered unmasking collapses.** "No onset" is the class the model is surest of, so it is
  locked in first and the passage ends with one note or none (0.7 to 1.8 notes in 8 bars; 39 distinct
  passages of 512 at 64 steps). The model rates these passages very likely (0.12 nats per slot): the
  sampler finds the mode, and the mode of a melody model is silence. Ranking noise repairs it only
  partly (16 notes at MaskGIT's level 4.5) and more steps make it worse, not better.
- **Random order improves with steps** up to one slot per step: the cost of the passages falls from 1.61
  to 1.25 nats and the repeat shares rise, as Coconet's argument about slots sampled independently
  predicts. 32 and 64 steps are within noise of each other.
- At temperature 1 the model's passages cost it more than real ones (1.25 against 1.11): it spreads
  probability too widely. Temperature 0.95 brings the cost level with real passages (1.104) at the same
  distance; that is the setting picked. It writes fewer notes than real passages (27.1 against 29.6).
- **Refinement did not help** on any measure: with up to half the slots resampled together the passages
  cost the model more (1.30 to 1.32), not less. Coconet's gain was over a one-pass sampler that fills many
  cells at once; here the first pass already writes one slot at a time.
- **The remaining gap is repetition.** Real passages repeat a bar's rhythm in 19.6% of bar pairs and a
  whole bar in 7.6%; the picked sampler in 13.0% and 2.6%. Chord-tone and in-scale shares match.

The 400 final tunes (with the cadence clamp), by piece: all 50 distinct in every piece; mean notes 22.1 to
25.8 (minimum 8); chord tones 0.70 to 0.76; in scale 0.97 to 1.00; share of 2-bar stretches found in
training 0 to 0.03, of 4-bar stretches 0; model cost 1.03 to 1.12 nats per free slot. The model's cadence
note is a tone of the last chord in 80% to 98% of tunes and is the shipped composer's cadence pitch class
in 14% to 68% (piece 7, ending on the tonic chord, the highest).

## Costs

- Training: 970 s for the run (16 min of steps plus the validation passes), 6,754 steps of batch 128.
  Before it: a 49 s smoke run and about 10 s of speed tests. About 17.2 minutes in total.
- Writing the 400 tunes: 45 s on 4 CPU threads (60 s with the own-statistics report).
- Model on disk: 3.2 MB (808,353 float32 parameters).
- Peak memory: training about 1.5 GB (1,270 MB allocated by MPS at the end of the run, about 270 MB of
  process memory); generation 415 MB.
- The sampler comparison (not training): about 4.5 minutes on the CPU per run of the grid, run twice.

## Feature samples

All three are on piece 1 (D# major, one chord a bar, 90 bpm); the tunes are in `samples/features.json`.

- `feature-1.mp3`: tune 40 of the 400, the one the model itself finds most likely (0.81 nats per slot
  against 1.07 for the piece) among the tunes at least as busy as the piece's median. Listen for the
  two-note rocking figure of bar 1 coming back in bar 5, bar 6 answering bar 2, and the single held
  notes that fill bars 3 and 4.
- `feature-2.mp3`: infilling. Bars 1-2 and 5-6 of feature 1 are kept note for note; bars 3, 4, 7 and the
  cadence note were written again around them. Listen for the new bars 3 and 7 picking up the kept bars'
  eighth-note motion (feature 1 had held notes there), bar 7 using the rhythm of the new bar 3, and the
  different final note.
- `feature-3.mp3`: rhythm fixed by hand (bars alternate onsets on eighths 1, 4, 5, 7, 8 and 1, 3, 5), only
  the pitches written by the model. Listen for bar 6 repeating bar 2 note for note, bar 5 being bar 1
  from a lower start, and the drop of more than an octave into bar 3, which is the weak spot.

## Judge numbers

Scored once, on the final `tunes.jsonl`; nothing was regenerated afterwards.

```
masked_diffusion: 400 rows, 400 valid
  S_new     n=  400 quartiles  11.36  13.93  16.70
  d_new     n=  400 quartiles   0.36   0.68   1.18
  band_new  n=  400 quartiles   1.75   3.11   5.09
  S_v8      n=  400 quartiles  12.31  15.66  18.24
  d_v8      n=  400 quartiles   0.19   0.36   0.64
  band_v8   n=  400 quartiles   1.81   2.89   4.85
  n_notes   n=  400 quartiles  17.00  23.00  29.00
  known7    n=  400 quartiles   0.00   0.00   0.11
  copied 1.0%; unreadable (new) 0.0%
```

## Limits and next steps

- **Under-trained.** 9.7 passes over the data on a GPU shared with other builders (5 to 9 steps a second);
  validation loss was still falling. The same model with the GPU to itself would see several times more
  data in 16 minutes; that is the first thing to try before judging the method.
- **Too little repetition.** Bar and rhythm repeats are at a third to two thirds of the real rate. Things
  to try: relative-position attention (so "the same slot one, two or four bars back" is a direct lookup),
  the `restate` phrase field as a condition, or writing bars 1-2 first and clamping copies of them as a
  starting point for the bars that restate them.
- **Sparse tunes.** A quarter of the tunes have 17 notes or fewer and some sit at the 8-note floor; real
  passages have the same spread (5% have 12 notes or fewer), and nothing here conditions on density. A
  note-count condition, or classifier-free guidance on one, would give a density dial.
- **Confidence ordering needs a different design to be usable for melody**: for instance decide the
  rhythm first (onset or not, in random order) and use confidence order only for the pitches, where
  "surest first" means chord tones on strong beats rather than silence. Not tried.
- **Cadence.** The model's final note is a chord tone in about 9 tunes of 10 but often not the composer's
  choice; clamping the cadence pitch as well as its rhythm is a one-line change (set slot 56 before
  sampling) and the earlier bars would then be written toward it.
- The copy rule of the rating marked 1.0% of the tunes (4) as copied, although no 4-bar stretch of any
  tune is in the training passages by my own bar-aligned check; I did not look into which tunes or why
  (sparse tunes with few distinct runs are the likely ones).
- Hard pitch rules (chord tones on strong beats) can be imposed by switching logits off, the same
  mechanism used here for the cadence onset and the readable range; not tried.
