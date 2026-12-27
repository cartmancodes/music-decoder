# viewpoint_markov

A multiple-viewpoint, variable-order Markov model of melody, sampled by a random walk.

## The idea in the literature

Conklin & Witten (1995, "Multiple viewpoints for music prediction") model a melody with several
"viewpoints": derived features of each note (interval, scale degree, duration, position in the bar)
and linked pairs of them, each predicted by its own variable-order Markov model, the predictions
then merged. Pearce (2005 thesis; Pearce & Wiggins 2004) tuned the parts: PPM back-off with escape
method C and interpolated smoothing predicted best, and a weighted geometric mean whose weights
fall with each distribution's relative entropy beat the arithmetic mean (this is IDyOM). Conklin
(2003, "Music generation from statistical models") notes that a random walk through such a model
gives atypical output, and Pearce & Wiggins (2007) found Metropolis-sampled chorale melodies rated
about 3 of 7 against 6 for real ones; their systems had no chord information. Papadopoulos, Pachet
& Roy (2016, MaxOrder) add an explicit cap on the length of runs copied from the corpus, because a
low order alone does not prevent copying.

## What this proof of concept does

**Events.** A note is (gap to the previous onset in eighths 1..16, pitch relative to the anchor
-12..19). The training events are the notes of `data.windows("train")`. A window is used if it has
at least 8 onsets; it is re-anchored on the tonic at or below its own median pitch (the way a
finished tune is read) and dropped if a pitch then leaves -12..19 (0.4% of windows). That leaves
85,984 windows and 2,616,170 events. The first note of a window has a start symbol as its history,
a virtual previous onset at slot -1 and a virtual previous pitch 0. Gaps over 16 count as 16.

**Viewpoints.** Seven, each with its own alphabet, its history (its own symbols of the previous
notes) and a conditioning that is part of every context:

| viewpoint | symbol | predicts | full conditioning | base conditioning |
|---|---|---|---|---|
| gap | gap, 16 | gap | bar position of the previous note (9, start included) x is the previous note a tone of its chord (3) | bar position of the previous note |
| pos | bar position of the note, 8 | gap | is the previous note a chord tone | none |
| link | (interval, gap), 1008 | gap and pitch | as gap | as gap |
| degree | pitch mod 12 | pitch | mode x chord root x chord quality x bar position of the note | mode x bar position |
| interval | pitch minus previous pitch, 63 | pitch | is the previous pitch a tone of the note's chord (3) x bar position of the note | bar position |
| chordtone | is the pitch a tone of its chord (no, yes, chord unknown) | pitch | chord quality x bar position | bar position |
| pitch | relative pitch, 32 | pitch | mode x chord root x chord quality | mode |

Chord tones come from the root and quality (maj, min, maj7, min7, 7, dim, sus4, aug; "other" and
"none" are unknown).

**Counts.** Per viewpoint, eight levels: order 0 with the base conditioning, then orders 0 to 6
with the full conditioning (a context of order k is the conditioning plus the last k symbols). A
context is a 64-bit hash; a level is a sorted table of contexts with their (symbol, count) lists.
A count is the number of training songs in which the (context, symbol) pair occurs, not the number
of occurrences.

**Prediction.** PPM with escape method C and interpolated smoothing, no exclusion: start from the
uniform distribution and, level after level, where the context was seen (N counts over t distinct
symbols) set `p <- count / (N + t) + t / (N + t) * p`. The order bound K stops the chain at order K.

**Combination.** The next event is P(gap) x P(pitch | gap), as in IDyOM. P(gap) merges gap, pos
(each bar position's mass shared by the two gaps that reach it) and the gap marginal of link.
P(pitch | gap) merges degree (mass shared by the octaves), interval, chordtone (mass shared by the
pitches of the class), pitch, and link's slice at the drawn gap; the gap fixes the note's slot, so
the pitch viewpoints see the chord and bar position of the note itself. Each merge is Pearce's
weighted geometric mean, `p ~ prod p_m ^ (w_m / sum w)`, `w_m = (H(p_m) / H_max) ^ -b`, the entropy
taken over the 16 gaps or 32 pitches.

**Generation.** A random walk at temperature 1 over bars 1 to 7 with the piece's chords: draw the
gap, then the pitch (two random numbers per note, generator seeded `spec.seed * 1000 + k`). A gap
that reaches slot 56 ends the walk with `spec.cadence_pitch(previous pitch)`. Three constraints on
the draw, none from the judge:

- span: a pitch that would stretch the tune beyond 19 semitones gets probability 0;
- copy cap (MaxOrder): a pitch that would complete a run of 11 notes (10 intervals and 10 onset
  gaps) found in a training song gets probability 0. The table of such runs is built by this
  script from `songs_train.jsonl`, read one song at a time (794,763 runs that fit the eighth grid);
- validity: a walk with fewer than 8 notes, or that `contract.readable` rejects (a pitch outside
  -12..+17 of the tonic at or below the tune's own median), is walked again from the same
  generator. The first run used -12..+19 here; see "Range correction" below.

The 50 tunes of a piece are walked together as one batch; each uses only its own generator.

## Choices and settings

- Order bound and biases, chosen on `data.windows("valid")` (209,449 events) by cross-entropy per
  note: **order 5, bias 0 for the gap, bias 0 for the pitch** (grid: order 0..6, bias 0, 0.5, 1, 2,
  3, 4, 6, 8). At order 5 the plain geometric mean is best; the entropy weighting only helps at
  orders 0 to 3 (bias 8 and 4 at order 1).
- Song counts instead of occurrence counts: with occurrence counts the best was order 3 at
  3.947 bits per note; with song counts order 5 at 3.859. Passages of a song overlap and songs
  repeat themselves, so a high-order context seen five times in one song is not five observations.
  Counting songs only from order 1 or only from order 2 was no better (3.865, 3.877).
- Tried on a 50,000-event part of the validation set and not adopted, because none lowered the
  cross-entropy at order 5: a sharpening exponent on the merged distribution, dropping any one
  viewpoint (each removal cost 0.008 to 0.09 bits on its side), and giving each viewpoint its own
  best order.
- Copy cap of 11 notes: the length the comparison's copy rule names. On average the cap removes
  0.17% of the pitch distribution's mass per draw; the ending was never vetoed.
- Span 19 semitones, gaps up to 16 eighths, temperature 1, no picking among tunes.

## Own measurements

Validation cross-entropy, bits per note (gap bits + pitch bits):

| model | order | bias gap / pitch | gap | pitch | per note |
|---|---|---|---|---|---|
| full | 5 | 0 / 0 | 1.555 | 2.305 | **3.859** |
| ablation: order 0-1 contexts only | 1 | 8 / 4 | 1.636 | 2.497 | **4.133** |
| ablation: pitch viewpoints without chord conditioning (link, degree, interval, pitch on their base conditioning; chordtone removed) | 4 | 0.5 / 0 | 1.561 | 2.450 | **4.011** |

Full model by order bound (best biases): 4.686, 4.133, 3.993, 3.915, 3.873, 3.859, 3.875 for
orders 0 to 6.

Each viewpoint alone, at its best order: gap 1.617 (order 3), pos 2.502 (5), link 1.610 for the gap
(2) and 2.858 for the pitch (1); pitch 2.532 (2), interval 2.699 (2), degree 3.811 (1), chordtone
4.473 (5). The merged model beats the best single viewpoint by 0.06 bits on the gap and 0.23 on the
pitch.

The 400 tunes against the validation passages (bars 1 to 7):

| | generated | validation |
|---|---|---|
| notes in 7 bars | 26.6 | 27.0 |
| share of chord tones | 0.70 | 0.68 |
| repeated notes / steps (1-2 semitones) / leaps | 0.39 / 0.36 / 0.25 | 0.33 / 0.40 / 0.27 |

41 walks of 441 were walked again (range or note count; 8 of 408 under the first run's rule). By this script's own count no tune holds
an 11-note run of a training song, and no tune shares half of its 7-note runs with an earlier tune
of its piece. Rerunning `generate.py` writes a byte-identical `tunes.jsonl`.

## Costs

- Training: 108 s in total on a laptop busy with other jobs (counting 53 s, the table of training
  runs 9 s, validation over all orders and biases 46 s). No GPU, numpy only.
- Writing the 400 tunes: 3 to 6 s.
- Model on disk: 160 MB (`model.npz`, uncompressed) plus 6 MB (`runs_11.npy`).
- Peak memory: 1.4 GB while training, 0.35 GB while generating, 1.1 GB for the ablations.
- The no-chord ablation counts a second model (58 s) and keeps it in memory only.

## Feature samples

All three are piece 1 (D# major, a new chord every bar), tune 0, seed 1222002000; the piece was
picked because it has the most chord changes. Sample 1 is the tune in `tunes.jsonl`.

- `feature-1.mp3`: the full model. Listen for notes that move with the chord in each bar (69% of
  its notes are chord tones) and for a rhythm that sits on the beat.
- `feature-2.mp3`: order 0-1 contexts only. Same opening, then shorter memory: listen for the line
  losing direction and for chromatic notes late in the tune (52% chord tones).
- `feature-3.mp3`: pitch viewpoints without chord conditioning. The rhythm is still plausible but
  the line ignores the changes: listen for notes held against the chord (35% chord tones).

## Judge numbers

```
viewpoint_markov: 400 rows, 400 valid
  S_new     n=  400 quartiles  15.97  17.73  20.12
  d_new     n=  400 quartiles   1.00   1.37   1.85
  band_new  n=  400 quartiles   1.94   2.71   3.68
  S_v8      n=  400 quartiles  18.56  20.94  24.32
  d_v8      n=  400 quartiles   0.47   0.78   1.23
  band_v8   n=  400 quartiles   1.63   2.43   3.23
  n_notes   n=  400 quartiles  24.00  28.00  31.00
  known7    n=  400 quartiles   0.04   0.13   0.25
  copied 0.0%; unreadable (new) 0.0%
```

These are the numbers of the second run (see "Range correction"). From the same scores, the
ranking's summary: score 3.61, valid 100%, copied 0%, duplicate 0%, median d_new 1.37, median
d_v8 0.78, feature match 0.67.

## Range correction

The contract's README first gave the readable range as -12..+19; both judges in fact read only
-12..+17 from the tonic at or below the tune's own median. The controller corrected the contract
(`contract.readable`, and `contract.problems` now reports an unreadable tune) and asked for a
range-only fix here.

- Change: the validity check that decides whether a walk is walked again now calls
  `contract.readable` instead of this script's -12..+19 test. Nothing else changed: same model,
  same order and biases, same seeds, same sampler; the training windows are still re-anchored
  and filtered on -12..+19.
- Tunes: 30 of 400 differ from the first run, exactly the 30 the v8 judge could not read; each
  is the next walk of its own generator that passes. The other 370 are identical.
- Feature samples: unchanged (all three tunes were already readable), so not rendered again.

| | first run | second run |
|---|---|---|
| score | 3.33 | 3.61 |
| tunes both judges read | 370 (92.5%) | 400 (100%) |
| median d_new / d_v8 | 1.37 / 0.78 | 1.37 / 0.78 |
| feature match | 0.67 | 0.67 |
| copied / duplicate | 0% / 0% | 0% / 0% |

The first run's summary, for the record: S_new quartiles 16.12 18.09 20.24; S_v8 n=370,
quartiles 18.54 20.99 24.34; known7 0.04 0.13 0.26. The second score is about the first
run's mean over the 370 tunes both judges read (3.605 then, 3.613 now).

## Limits and next steps

- No short-term model: nothing learns from the tune so far, so a motif returns only by chance, and
  nothing knows where the phrase is. A within-tune model (IDyOM's STM) or Conklin's pattern-based
  sampling is the next step for repetition.
- A random walk at temperature 1 keeps every low-probability event; the tunes are more surprising
  to the new judge than real ones (median S_new 17.7). Whorley & Conklin's iterative random walk
  with probability thresholds, or Metropolis sampling, would be the literature's answer; the
  threshold would have to be set on this model's own measures.
- The range rule is met by walking again (41 of 441 walks), not by the model: re-anchoring the
  training windows on -12..+17 would teach it the range and was left out as a model change.
- PPM-C over-trusts rare contexts: every viewpoint alone is best at order 1 to 3, and the entropy
  weighting stops helping above order 3. A better escape estimate (method D or AX, or
  Kneser-Ney-style discounts) should let the weights do their work.
- The copy cap looks only at the last 11 notes at the moment of the draw; it is exact for the
  rating's rule, not a general measure of borrowing (median share of known 7-note runs is 0.13).
- The first note's interval viewpoints know neither mode nor chord, so the first pitch has a wider
  spread than in real tunes.
- Chords of quality "other" or "none" fall back to the base conditioning; none of the eight test
  pieces has one.
