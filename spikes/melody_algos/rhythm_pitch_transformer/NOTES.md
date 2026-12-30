# rhythm_pitch_transformer

> These notes describe the research run of 2026-12-28. The generator they mention (`generate.py`) is now
> the engine module `src/music_decoder/compose/engines/rhythm_pitch.py`; the research version is in git at
> commit `21238f8`. `train.py` here is still the trainer, but
> the networks it trains are now defined in the engine module, and the sampler comparison it ran was
> removed with the generator (the engine samples at temperature 1.0).

## The idea in the literature

CMT, the Chord Conditioned Melody Transformer (Choi, Park, Heo, Jeon, Park; IEEE Access 2021), writes a
melody over given chords in two stages: a rhythm decoder decides where notes start, then a pitch decoder
fills in the pitches with the whole rhythm already known. MINGUS (Madaghiele, Lisena, Troncy; ISMIR 2021)
and De Boom et al. 2020 separate the two streams in the same way; MINGUS uses 4-layer, 4-head
transformers and feeds the current and the next chord so the melody can anticipate a change. The shared
reasoning is that rhythm is the lower-entropy stream and that a fixed rhythm lets the pitch model
concentrate on chord fit. For decoding, Bjare, Lattner & Widmer (ISMIR 2023) argue that a sampler should
be judged by how close its samples' statistics stay to real data: truncation (nucleus, typical sampling
after Meister et al. 2022) helps an under-trained model and hurts a well-calibrated one.

## What this proof of concept does

Both models work on the contract's grid: 64 eighth-note slots, pitches relative to the anchor (32 values,
-12..19). Every slot has a known context, embedded as a sum of embeddings (d = 128): chord root (12),
chord quality (10), the next different chord's root and quality (with a "none ahead" value), slots until
that change (capped at 16, 0 = none), slot in bar (8), bar index (8), mode (2), tempo bucket (6: edges
80, 95, 110, 125, 140 bpm).

- Rhythm model (805k parameters): a causal transformer, 4 layers, 4 heads, pre-norm, GELU. Input per
  slot: the context plus the previous slot's onset bit (or a start token). Output: the onset logit.
- Pitch model (1.21M parameters): a 2-layer bidirectional encoder reads the context plus the onset bit of
  all 64 slots (the whole rhythm, known in advance as in CMT); a 4-layer causal decoder adds to the
  encoder's output at each slot the previous slot's pitch token (a pitch, "no onset" or start) and the last
  sounded pitch before the slot, and predicts the slot's pitch. The loss counts onset slots only.
- Training: `data.windows("train")` (88,728 passages), all 64 slots, no augmentation. AdamW (lr 1e-3,
  2% warm-up then cosine to 5%, weight decay 0.05, betas 0.9/0.98), batch 256, gradient clip 1.0, dropout
  0.05, on MPS. Each loop is time-boxed (5 and 12.5 minutes, validation passes included); validation every
  200 steps on all 7,188 validation passages; the checkpoint with the lowest validation loss is kept.
- Sampler choice (`train.py`, after training): on 512 validation passages, each stage is sampled with
  temperature 1.0, temperature 0.9 and typical sampling (mass 0.9); the rhythm on the passages' chords, the
  pitches on the passages' real rhythms. The samples' mean negative log-likelihood under the model itself
  is compared with that of the real passages, and the closest sampler is taken per stage.
- Generation (`generate.py`, CPU): per piece, the 50 tunes run as one batch. Tune k draws all its uniform
  numbers from `numpy.random.default_rng(spec.seed * 1000 + k)` and every choice is an inverse-CDF draw
  with them. Seven bars of rhythm are sampled slot by slot; a rhythm with fewer than 7 onsets is drawn
  again from the same stream (14 of 400 tunes). An onset is put on slot 56, the pitches of the seven bars
  are sampled with the encoder seeing that full rhythm, and the cadence note is the contract's cadence
  pitch class in the octave nearest the previous note that leaves the tune readable.
- Range (the corrected contract): no pitch is masked. A tune that `contract.readable` rejects whichever
  octave the cadence takes has its pitches drawn again on the same rhythm from the same stream (4 of 400
  tunes; 98.9% of real validation passages are readable by the same rule). A fixed window such as
  anchor -5..+14 exists in the code (`WINDOW`) and is off.

Not built: CMT's reuse of the rhythm decoder's states inside the pitch decoder, its training of the pitch
decoder on pitch-varied rhythms, and its 12-key augmentation (the relative pitch removes the key).

## Choices and settings

- d = 128, 4 heads, 4 causal layers in each model, plus 2 bidirectional layers in the pitch model.
- Budget split 5 min rhythm / 12.5 min pitch, because the pitch stream carries about three times the bits.
- Chosen samplers: temperature 1.0 for the rhythm and temperature 1.0 for the pitch (table below).
  Typical sampling on a two-way choice is all or nothing (it takes the likelier outcome whenever that
  outcome has 0.9 of the mass), which is why it thins the rhythm.
- Feature sample 1 is picked by the model itself: the tune of piece 1 whose pitch bits per note is the
  median of the piece's 50.
- No hyperparameter search was run: one training run per model. Before it, two 15-18 second smoke runs
  per model and a speed benchmark were run and discarded.

## Own measurements

Validation loss (7,188 passages, all 64 slots):

| model | best | at | at the end of the time box | train loss at the end |
|---|---|---|---|---|
| rhythm, bits per slot | 0.634 | step 1,800 of 2,228 (5.2 epochs) | 0.635 | 0.60 |
| pitch, bits per note | 1.879 | step 1,400 of 3,421 (4.0 epochs) | 1.967 | 1.40 |

The pitch model over-fits from epoch 4 on; the kept checkpoint is the one at step 1,400. For scale: a
coin at the corpus onset rate costs 1.0 bit per slot.

Sampler comparison (512 validation passages; negative log-likelihood under the model itself):

| | rhythm, bits per slot | onsets per passage | pitch, bits per note |
|---|---|---|---|
| real passages | 0.639 | 29.9 | 1.829 |
| temperature 1.0 | 0.599 | 29.9 | 1.738 |
| temperature 0.9 | 0.528 | 29.3 | 1.530 |
| typical 0.9 | 0.467 | 27.6 | 1.308 |

Temperature 1.0 is closest for both stages and still sits below the real passages. Sampled rhythm then
sampled pitch, both at 1.0: 1.761 bits per note.

The 400 tunes against the real validation passages (first seven bars of each):

| own statistic | tunes | validation |
|---|---|---|
| notes in 7 bars | 27.4 | 26.3 |
| onsets on the beat (share) | 0.565 | 0.572 |
| chord tones (share) | 0.681 | 0.685 |
| scale tones (share) | 0.990 | 0.945 |
| mean interval (semitones) | 2.01 | 1.95 |
| repeated notes (share) | 0.290 | 0.333 |
| steps of 1-2 semitones (share) | 0.446 | 0.403 |
| leaps of 5 or more (share) | 0.111 | 0.104 |
| span (semitones) | 11.4 | 10.2 |
| bars equal to an earlier bar, rhythm and pitch (share) | 0.067 | 0.158 |
| bar rhythms equal to an earlier bar's (share) | 0.374 | 0.342 |

400 distinct tunes, 396 distinct rhythms. Longest unbroken stretch identical to a training passage at the
same position and pitch level, in notes: median 5, 95th percentile 8, maximum 11 (validation passages:
6, 11, 35); 1.5% of the tunes share half their notes or more with one training passage in that way
(validation passages: 9.0%). Rerunning `generate.py` writes the same file (same SHA-1).

## Costs

- Training: 17.5 minutes in total (rhythm 301 s for 2,228 steps, pitch 752 s for 3,421 steps), on MPS
  with the laptop shared with other jobs. Sampler choice: 25 s more. `train.py` wall time: 18.0 minutes.
- Writing the 400 tunes: 8.4 s on the CPU (10.1 s for the whole process).
- Model size on disk: 8.1 MB (rhythm.pt 3.2 MB, pitch.pt 4.9 MB).
- Peak memory: training 1.69 GB resident, but 4.55 GB peak footprint as macOS counts it with the MPS
  allocations: over the 3 GB limit. Generation: 0.62 GB.

## Feature samples

- `feature-1.mp3`: piece 1 (D# major, a chord per bar), tune 33, the model's own median tune. Listen for
  whether the line follows the chord at each bar line, and for the gap in the second half of bar 2.
- `feature-2.mp3`: the same rhythm with a second pitch draw (4 of 33 pitches equal). Listen for the same
  rhythm carrying a different contour: this one starts by falling where the first circles upward.
- `feature-3.mp3`: piece 5 (G minor), a rhythm fixed by hand, long-short-long-short-long in every bar
  (onsets on slots 0, 2, 3, 5, 6), with sampled pitches. Listen for whether the pitches form repeating
  shapes on the repeated rhythm (bars 4 and 7 are the same; bar 1 starts with their descent) or only wander.

## Judge numbers

Scored once, after the tunes were final under the corrected range rule (no earlier scoring was run).

```
rhythm_pitch_transformer: 400 rows, 400 valid
  S_new     n=  400 quartiles  11.89  13.99  16.41
  d_new     n=  400 quartiles   0.30   0.67   1.09
  band_new  n=  400 quartiles   1.46   2.61   4.04
  S_v8      n=  400 quartiles  14.88  17.26  20.42
  d_v8      n=  400 quartiles   0.21   0.41   0.75
  band_v8   n=  400 quartiles   1.51   2.55   3.99
  n_notes   n=  400 quartiles  22.00  27.50  34.25
  known7    n=  400 quartiles   0.00   0.09   0.22
  copied 4.8%; unreadable (new) 0.0%
```

## Limits and next steps

- Memory: the training footprint broke the 3 GB limit because of the MPS allocator (validation batches of
  1,024 and no cap on its cache). A cap (`PYTORCH_MPS_HIGH_WATERMARK_RATIO`) or validation batches of 256
  would fix it; it was seen only after the one allowed training run.
- The pitch model over-fits after four epochs at dropout 0.05; more dropout or fewer passages per song
  would probably lower the 1.88 bits per note. Not tried: a second run would have broken the budget.
- Whole bars come back less often than in real passages (0.07 against 0.16): the model keeps rhythm
  patterns but rarely restates a bar's pitches, the weakness CMT's and MINGUS's authors report. The
  phrase fields of the data (`since`, `until`, `restate`) were not used; feeding them, or a copy
  mechanism, is the obvious next step.
- The cadence note is the contract's rule, not the model's: the model never learned to end.
- The test pieces' chords change on bar lines every one or two bars, while the training passages change
  about nine times per passage and 40% of the changes fall inside a bar; the models were not checked
  separately on slow harmonic rhythm.
- The sampler comparison uses 512 passages and one draw each; the order of the three samplers is clear,
  the distance of temperature 1.0 from the real passages (0.04 and 0.09 bits) is not tested for noise.
