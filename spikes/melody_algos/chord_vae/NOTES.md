# chord_vae

## The idea in the literature

EC2-VAE (Yang et al., ISMIR 2019, "Deep music analogy") is a conditional VAE over 2-bar melodies: a
bidirectional GRU encodes melody and chords into a latent that is split into a rhythm part and a pitch
part; a small decoder must rebuild the onset pattern from the rhythm part alone, and the main decoder
gets that rhythm, the pitch part and the chords. The paper uses it for analogy (swap one latent, or the
chords) and interpolation, not for sampling new tunes from the prior. MusicVAE (Roberts et al., ICML 2018)
is the reference for long sequences (a conductor over bar embeddings) and for posterior collapse: free
bits plus a KL weight of at most 0.2, and a warning that those two settings trade reconstruction against
sample quality. InpaintNet's MeasureVAE (Pati et al., ISMIR 2019) trains with a KL weight of 0.001 for
99% reconstruction; Mittal et al. (2021) name the cost of that choice, "latent holes" that make prior
samples worse. None of these papers shows that sampling a small VAE's prior gives good standalone tunes.

## What this proof of concept does

**Segments, not whole tunes.** The model works on 2-bar segments (16 eighth slots) as EC2-VAE does. Why:
the latent split and the analogy the brief asks for are defined on that unit; four segments per passage
give 354,912 training rows instead of 88,728; and a flat decoder over 64 slots is the case MusicVAE
reports as collapsing, while a conductor hierarchy is a second design to get right inside 20 minutes.
The price is that a tune is four segments that have to be related by hand (below).

**Data.** Every training passage is cut into its four segments. Per slot the token is one of 32 relative
pitches (-12..19) or "no onset". Conditions per slot: chord root (12, one-hot), quality (10), the chord's
pitch classes (12), mode (1), the segment's number in the passage (4), and the pitch sounding when the
segment begins (33: the passage's last onset before it, "none" for segment 0).

**Model** (766,073 parameters). Encoder: token embedding (48) + conditions into a one-layer bidirectional
GRU (192 each way); the two final states go through one linear layer to mean and log-variance of 48
dimensions, 16 rhythm (z_r) and 32 pitch (z_p). Rhythm decoder: a GRU (128) that sees z_r, the slot
number and its own previous onset bit, and nothing else; one logit per slot. Pitch decoder: a GRU (192)
whose state starts from z_p and that sees per slot z_p, the previous pitch, this slot's onset bit, a
64-d summary of the whole onset pattern, the conditions and the slot number; a 2-layer head gives 32
pitch logits, read at onset slots only.

**Loss.** Onset cross-entropy + pitch cross-entropy at onsets + beta * (max(KL_r - 2, 0) + max(KL_p - 4, 0))
per segment, in nats: free bits per latent, beta raised linearly from 0 over the first 30% of the time.
20% of the teacher's previous pitches are hidden from the pitch decoder. Adam, batch 1,024, cosine
learning rate, gradient clipping at 1.

**Writing a tune.** For tune k every random number comes from `default_rng(spec.seed * 1000 + k)`.
One draw holds, for each of the four segments, z_r, z_p and the uniform numbers the two decoders sample
with (inverse CDF, so the same numbers give the same notes). The segments are related in three ways:

1. *Correlated latents.* Each segment's latent is N(0, I) on its own (the prior), but dimension d of two
   segments of one tune has correlation rho_d: z[k] = sqrt(rho) * shared + sqrt(1 - rho) * own[k]. rho_d is
   what the encoder shows on the training passages (covariance of two segments' posterior means over the
   aggregate variance). Only a few dimensions carry it: 0.12, 0.16, 0.32 for rhythm, 0.06 to 0.23 for
   four pitch dimensions.
2. *Restatement.* A form is drawn from the forms of the 88,728 training passages: which segments repeat
   an earlier segment's rhythm, and which repeat its notes (54% of passages have no repeat; rhythm of
   bars 1-2 returns in bars 5-6 in 17%, notes and all in 9%). A segment that restates a rhythm takes the
   earlier segment's z_r and rhythm numbers, so its rhythm is identical. A segment that restates notes
   also takes z_p, the pitch numbers, the segment number and the pitch-before of its source, so the only
   thing that changes is the chords under it: EC2-VAE's analogy.
3. *The pitch before.* Segments are decoded in order and each is told the pitch the previous one ended
   on. This is one step outside EC2-VAE (see Choices).

The rhythm decoder samples 16 onset bits; the pitch decoder samples the pitches, with relative pitches
18 and 19 masked (no judge reads them). Bars 1-7 are kept, bar 8 is `spec.cadence_pitch(last pitch)`.
A tune that breaks the contract is replaced by the next draw of the same generator; nothing else is
picked or filtered. 382 of 400 tunes are first draws, 18 are second draws.

## Choices and settings

- **beta = 1.0 with 2 + 4 free nats, from three 2-minute pilots** (beta 0.1, 0.3, 1.0; all else equal).
  The measure was the model's own: decode prior draws over the chords of validation passages and compare
  with those passages (Jensen-Shannon divergence of three histograms: onsets per bar, melodic interval,
  pitch class).

  | beta | KL_r / KL_p (nats) | onset / pitch accuracy, teacher-forced | largest aggregate variance of a latent dimension | sum of the three divergences | mean interval (real 1.97) | chord-tone share (real 0.67) |
  |---|---|---|---|---|---|---|
  | 0.1 | 14.0 / 17.8 | 0.985 / 0.795 | 1.84 | 0.053 | 3.25 | 0.54 |
  | 0.3 | 9.4 / 9.6 | 0.978 / 0.762 | 1.24 | 0.019 | 2.79 | 0.58 |
  | 1.0 | 2.4 / 4.1 | 0.854 / 0.647 | 1.00 | 0.005 | 2.35 | 0.62 |

  The small-beta models reconstruct far better and sample far worse: the latent holes of the literature.
  Since the task is prior sampling, beta = 1.0 was taken; the free bits keep both latents in use.
- **The pitch before the segment as a condition.** In all three pilots the leap between the last note of
  one segment and the first of the next averaged 4.8 to 5.1 semitones against 2.2 in real passages, and
  correlated latents moved it by only 0.4 to 0.9. So the final model gives encoder and pitch decoder the pitch
  sounding when the segment begins. That makes the tune a chain (each segment depends on one note of the
  previous one), which EC2-VAE does not have; the ablation is below. The pilots were run before this
  change, so beta was not re-piloted on the final architecture.
- **Segment number as a condition**: cheap, lets the model treat a passage's opening differently.
- **Decoder temperatures 1.0 / 1.0**, by the same divergence sum over a 3 x 3 grid (0.6, 0.8, 1.0):
  1.0/1.0 gives 0.0013, 1.0/0.8 gives 0.0017, 0.8/0.8 gives 0.0028, 0.6/0.6 gives 0.0082.
- **Restating segments are decoded as their source** (item 2 above): added after the first check showed
  that only 1.5% of tunes repeated bars 1-2 note for note in bars 5-6 (real 7.8%); with it 3.5%.
- **Checkpoint**: the lowest training objective on the validation segments, z drawn from the posterior
  with fixed noise. The first leg of the final run used the objective at the posterior mean, which
  favours whatever state has the larger KL; see Costs.
- Not tuned: latent sizes (16 + 32), hidden sizes, free bits (2, 4), teacher-pitch dropout (0.2).

## Own measurements

Validation, 28,752 segments (7,188 passages), final model.

| | nats per segment |
|---|---|
| rhythm reconstruction | 6.33 |
| pitch reconstruction | 8.16 |
| KL, rhythm latent | 2.36 (3 of 16 dimensions above 0.05 nats: 1.19, 0.61, 0.53) |
| KL, pitch latent | 4.11 (7 of 32 dimensions: 1.31, 1.14, 0.54, 0.45, 0.30, 0.14, 0.14) |
| negative ELBO | 20.96 |

Reconstruction accuracy with the latents at the posterior mean, and with a latent set to zero:

| | latents used | z_r zeroed | z_p zeroed | both zeroed |
|---|---|---|---|---|
| onset per slot, teacher-forced | 0.863 | 0.579 | | |
| pitch per note, teacher-forced | 0.671 | | 0.302 | |
| onset per slot, free-running greedy | 0.797 | 0.568 | 0.797 | 0.568 |
| slot token (pitch or no onset), free-running greedy | 0.639 | 0.441 | 0.533 | 0.366 |
| pitch per note on the true rhythm, free-running greedy | 0.564 | | 0.229 | |
| whole segment exact, free-running greedy | 0.071 | 0.000 | 0.049 | 0.000 |

Both latents are used: zeroing z_r costs 28 points of onset accuracy, zeroing z_p halves pitch accuracy.
But they are weak: 6.5 nats together against 14.5 nats left to the decoders. The aggregate posterior
matches the prior (variance per dimension 0.87 to 1.00).

What decides a generated segment (segment 1 of 2,000 prior tunes, pairs of decodings):

| | same onsets per slot | same pitch where both have a note |
|---|---|---|
| same latents, new decoder numbers | 0.694 | 0.336 |
| new latents, same decoder numbers | 0.653 | 0.127 |
| everything new | 0.535 | 0.116 |
| same z_p and pitch numbers, new rhythm | 0.535 | 0.407 |

The pitch latent carries likeness that the decoder's numbers alone do not; for rhythm the latent and the
decoder's numbers matter about equally.

Prior tunes over the chords of 3,000 validation passages against those passages (7 bars each):

| | real | final | independent latents, no restatement | correlated, no restatement | not told the pitch before |
|---|---|---|---|---|---|
| leap across a segment join (semitones) | 2.30 | 2.73 | 2.81 | 2.57 | 5.52 |
| pitch span of the tune | 10.2 | 12.4 | 13.6 | 12.6 | 14.7 |
| mean interval | 1.96 | 2.06 | 2.11 | 2.04 | 2.42 |
| repeated-note share | 0.331 | 0.323 | 0.317 | 0.324 | 0.297 |
| chord-tone share | 0.663 | 0.633 | 0.635 | 0.633 | 0.642 |
| bars 5-6 repeat the rhythm of bars 1-2 | 0.150 | 0.166 | 0.004 | 0.007 | 0.166 |
| bars 5-6 repeat bars 1-2 note for note | 0.078 | 0.035 | 0.002 | 0.004 | 0.035 |

The pitch before the segment is what joins the segments (5.5 to 2.7 semitones); correlated latents narrow
the span a little; restatement appears only through the form draw. Tunes still range wider than real ones.

The 400 tunes: all pass `contract.problems`, all different, 8 to 50 notes (median 28); 32% do not begin
on slot 0, the latest first note is at slot 31 (the data has empty segments and the prior reproduces
them). Rerunning `generate.py` gives a byte-identical file.

## Costs

- Training: 19.9 minutes of wall time in total, on MPS, laptop shared with heavy other jobs (load 14 to
  32). Three pilots 373 s; two smoke runs 42 s; final leg one 451 s; final leg two 325 s.
  The final run was not one clean run: I stopped leg one at 451 s after misreading its log, kept its
  saved checkpoint (from its 316th second, step 1,799) and carried on from it for 325 s with a fresh
  optimiser, learning rate 1.5e-3 to 2e-4, beta fixed at 1. So the model in use has 641 s (10.7 minutes)
  of training in it, 4,154 steps, about 12 passes over the segments; 135 s of the budget were wasted.
- Validation numbers, link statistics, temperature grid: 51 s + 47 s + 39 s on the CPU (no training).
- Writing the 400 tunes: 0.8 s on the CPU (3.7 s for the whole process).
- Model on disk: 3.1 MB (`final.pt`) plus 6 kB (`final.link.json`).
- Peak memory: training 2.26 GB peak footprint as macOS counts it (0.7 to 0.9 GB resident plus about
  1.5 GB of MPS allocations); generation 0.33 GB.

## Feature samples

All on piece 0 (G major, G Em C D, 76 bpm), fixed choices; `generate.py --samples` writes them.

- `feature-1.mp3`: a prior sample, tune 0 of piece 0 exactly as in `tunes.jsonl` (its form draw has no
  restatement). Listen for whether the four 2-bar segments make one line: the joins at bars 3, 5 and 7.
- `feature-2.mp3`: the same pitch latents and pitch numbers with a second rhythm latent. Listen for the
  opening of sample 1 (B B B E D, then D C B) coming back on a new rhythm (B A B D D, then D C B D B);
  from bar 3 on the two drift apart, because a different number of notes shifts everything after it.
- `feature-3.mp3`: the spherical midpoint of the latents of tune 0 and tune 1, decoded with tune 0's
  numbers. Listen for tune 0's opening (three Bs, then Ds) leading into a falling C B A G in bar 3 that
  neither parent has; tune 1's leap to a high B in bars 1-2 is gone.

## Judge numbers

Scored once, on the final `tunes.jsonl`; nothing was regenerated afterwards.

```
chord_vae: 400 rows, 400 valid
  S_new     n=  400 quartiles  14.85  17.53  20.03
  d_new     n=  400 quartiles   0.72   1.27   1.77
  band_new  n=  400 quartiles   1.65   2.78   3.98
  S_v8      n=  400 quartiles  17.07  20.12  23.51
  d_v8      n=  400 quartiles   0.39   0.68   1.15
  band_v8   n=  400 quartiles   1.55   2.36   3.40
  n_notes   n=  400 quartiles  22.00  28.00  33.00
  known7    n=  400 quartiles   0.00   0.07   0.17
  copied 3.0%; unreadable (new) 0.0%
```

## Limits and next steps

- What was tested is a weak-latent VAE: at beta = 1 the latents hold 6.5 nats per segment and the
  autoregressive decoders do most of the writing. The strong-latent models of the papers (beta 0.1 and
  0.3 here) sampled badly from the prior in the pilots, so this result says little about them. The
  standard cure is a second model over the latents (Mittal et al.'s diffusion, or a small prior network
  over the four segments' latents), which would also replace the hand-made linking.
- The pitch-before condition makes this partly an autoregressive model across segments. Without it the
  tunes leap 5.5 semitones at every join.
- Restatement comes from a form table, not from the latents; and a restated segment is copied exactly
  only when the chords allow (3.5% against 7.8% in real passages).
- The tune's pitch span is wider than real (12.4 against 10.2 semitones), and nothing shapes the 8 bars
  as a whole: no arch, no approach to the cadence note, which is simply appended. Some tunes begin with
  bars of silence.
- beta was piloted for 2 minutes per value on the architecture before the pitch-before condition; free
  bits, latent sizes and the teacher dropout were never varied. The final training was two legs.
- Next: (1) a prior over the four segments' latents learned from the encoder's output, in place of the
  correlation and the form table; (2) free bits between the piloted points (for example 4 + 8 nats at
  beta 1) to find where prior samples start to degrade; (3) the 8-bar hierarchical variant with one
  tune latent and a conductor, which could carry restatement and register inside the latent; (4) tell
  the last segment the cadence note so bar 7 leads into it.
