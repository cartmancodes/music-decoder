# unit_recombination

Tunes assembled from one-bar units of real melodies, the sequence sampled from a chain of join
scores. Built 2026-12-27 against `spikes/melody_algos/README.md`.

## The idea in the literature

Recombination writes new music by cutting real pieces into units and joining units that fit: Cope's
EMI ("recombinancy"), described through Collins et al. 2016, whose listening test could not tell EMI's
mazurkas from Chopin's but also documented bars copied note for note. Bretan, Weinberg & Heck 2016
("unit selection") found units of one or two bars best and scored a join by a sequence model's
probability across the seam; their combined model picks the true next one-bar unit among 50 in 20.6%
of cases (16.1% with the seam model alone). ROC (Lv et al. 2022) indexes one- and two-bar fragments by
chord, key and structure and joins them under interval and range rules at the seam; AccoMontage (Zhao &
Xia 2021) chooses the whole sequence by dynamic programming over fitness plus transition scores.
Copying is limited by a cap on consecutive states from one source (Collins et al. 2016, 3 to 4 states),
by a hard maximum copied length (MaxOrder, Papadopoulos, Roy & Pachet 2014) and by reporting
originality against the corpus's own self-borrowing (Yin et al. 2022).

## What this proof of concept does

`train.py` builds the library and the statistics; `generate.py` writes the tunes.

**Units.** Every bar of `data.windows("train")`, one unit per distinct (song, bar), bars without an
onset left out: 336,022 units from 6,446 songs. Stored per unit: its 8 slots of pitch relative to the
song's anchor; mode; chord (the root and quality that cover most of the bar, and a flag when one chord
holds the whole bar: 195,458 units); phrase position (`since`, `until` at the bar's first slot); first
and last pitch; slot of the first onset (`head`); eighths from the last onset to the bar line (`tail`);
number of onsets; rhythm as an 8-bit pattern; mean pitch; lowest and highest pitch; the unit that
follows it in its song, if any.

**Candidates** for each of bars 1 to 7, same mode as the piece throughout:
1. units whose chord holds the whole bar and equals the piece's bar (root relative to the tonic and
   quality);
2. if fewer than 500: also whole-bar units of the same quality on another root, moved by the root
   difference (-6..+5 semitones), cost 1 nat;
3. if still fewer than 500: also any unit of which at least 75% of the notes are tones of the piece's
   chord, cost 2 nats.

Per tune a register centre is drawn from the centres of real passages of the mode, and only units
that lie wholly inside a 15-semitone window around it are kept (15 is the 90th percentile of the range
of real passages). Each bar's chain then works on 800 candidates: first the real next bars of the
previous bar's candidates that fit this bar (at most 400), the rest drawn at random from the pool.
The first part keeps what a chain over the whole library would have: a candidate's real continuation
is always available, so the copying cap is what stops it, not the subsampling.

**Join score.** For a bar A followed by a bar B, four log likelihood ratios, each a table counted on
the 311,450 real bar joins of the training passages against the same joins with B shuffled among
units of the same mode and chord (5 shuffles, 50 pseudo-counts, clipped to +/-6):
- seam: (B's first pitch minus A's last pitch clipped to +/-16, A's `tail`, B's `head`): interval and
  rhythm at the join in one table;
- densities: (onsets in A, onsets in B);
- same rhythm: whether the two bars have the same onset pattern;
- register step: difference of the two bars' mean pitch, rounded, clipped to +/-12.

The four are weighted by a conditional logit fitted on 30,000 training joins: the true next bar
against 49 other bars of its chord.

**Chain.** Score of a sequence = sum over bars of (-0.5 nat per bar of mismatch between the unit's
`since`/`until` and the tune's phrase template, each capped at 2, unknown counted as 1; minus the tier
cost) + sum over joins of the weighted join score + the seam score of bar 7 to the cadence note. The
phrase template of a tune is drawn from the 40 most common (`since`, `until`) sequences of training
passages whose eighth bar ends a phrase (the most common, two 4-bar phrases, is 66% of them). One
sequence is drawn by forward filtering and backward sampling from exp(beta x score). Bar 8 is
`spec.cadence_pitch(last pitch)`.

**Copying cap.** A join of two units of the same song has probability 0 (stricter than "the same
passage": passages overlap, so the song is the source). In backward sampling, units of a song that
already gave two bars to the tune are masked. The second rule is not Markov, so it is applied while
sampling rather than in the forward pass: the distribution is the chain's, slightly distorted.

**Variants for the measurements** (`generate.py --report`): `nocap` (both cap rules off, everything
else equal) and `random` (uniform among chord matches: no join score, no phrase position, no register
window).

## Choices and settings

| setting | value | how chosen |
|---|---|---|
| candidates per bar | 800 | time budget |
| back-off threshold | 500 units | fixed |
| chord-tone share of tier 3 | 0.75 | fixed; tier 3 was never needed for the eight pieces |
| tier costs | 0, 1, 2 nats | fixed |
| register window | 15 semitones | 90th percentile of real passage range |
| phrase-position weight | 0.5 nat per bar of mismatch | fixed, not tuned (no own measure for it) |
| join weights (seam, densities, same rhythm, register) | 0.96, 0.36, 1.03, 0.50 | conditional logit on training joins |
| sharpness beta | 1.0 | lowest of 1, 1.5, 2, 3, 4, 6, 8 at which the chain's joins score on average at least as real validation joins do (48 tunes on seeds the 400 do not use) |
| cap | no join inside one song; at most 2 bars of a song per tune | the brief |

The join score is a likelihood ratio, not a raw likelihood: a raw likelihood ranks a bar by how
common its opening is, the ratio by how much better it follows this bar than a chord-matched bar
would by chance. With only seven joins per tune and 800 candidates the chain at beta 1 already scores
above real joins (1.31 against 0.90 nats), so nothing sharper was needed.

Only bar 7 of piece 6 (Bmaj7 in G# minor: 131 exact matches) backs off, to 889 transposed maj7 units;
1.25% of all bars written come from a back-off tier.

## Own measurements

Join model, on the 23,216 real joins of the validation passages (true next bar among 50 bars of its
chord; chance: top-1 2%, loss 3.91 nats):

| join terms | top-1 | top-5 | mean rank | loss (nats) |
|---|---|---|---|---|
| seam only | 8.8% | 39.4% | 11.2 | 3.24 |
| seam + densities + same rhythm | 15.7% | 44.3% | 10.4 | 3.16 |
| all four, fitted (used) | 16.6% | 45.6% | 10.1 | 3.12 |
| all four, weights 1 | 16.6% | 45.7% | 10.2 | 3.17 |

Mean score of a real validation join 0.90 nats, of a chord-matched chance join -1.08.

The 400 tunes and the two variants (400 tunes each, same seeds):

| | chain (written) | chain, no cap | random among chord matches |
|---|---|---|---|
| contract problems | 0 | 0 | 0 |
| distinct tunes | 400 | 400 | 400 |
| **tunes with an 11-note run found in a training song** | **6.0%** (24) | **5.75%** (23) | 0.25% (1) |
| joins that are a real consecutive pair of bars | 0% | 0.04% (1 of 2,400) | 0.04% |
| tunes with 3 bars in a row from one song | 0 | 0 | 0 |
| most bars of one song in a tune | 2 | 3 | 2 |
| mean join score (nats) | 1.21 | 1.23 | -1.27 |
| notes per tune (mean) | 26.0 | 26.4 | 28.7 |
| pitch range, median / max (semitones) | 9 / 17 | 9 / 17 | 17 / 31 |

The copying check is exact: every 11-note run of every training song (10 intervals and 10 onset gaps
in sixteenths; 1,936,306 distinct runs) compared byte for byte with each tune's runs.

The same check on 2,000 real passages of the validation songs: 14.5% hold such a run (13.1% within
their first seven bars). So 6% is below what real tunes of other songs show. What is matched is common
figures, not stitched sources: 59 of the 73 matched runs move 4 semitones or less in total, and the
most frequent is eleven repeated notes in straight eighths.

Two findings against the brief's expectations:
- **The cap changes almost nothing** (6.0% with, 5.75% without), and the chain without the cap does
  not stitch real stretches: 1 real join in 2,400. Seam statistics do not single out a bar's true
  continuation (16.6% top-1 among 50, far less among 800), so the chain has no pull towards its
  source. A cap matters for join models that recognise continuations (a sequence model across the
  seam, as in Bretan et al.); here it is a safeguard that never fires.
- **A sharper chain collapses**: at beta 4 on piece 1, 30 of 30 tunes (with or without the cap) hold a
  copied 11-note run and the mean join score is 3.8: the best-scoring joins are equal-rhythm bars of
  repeated eighths joined at the unison. The join score rewards smoothness and has nothing to reward
  a tune for going somewhere.

Reproducibility: `train.py` then `generate.py` run twice from scratch gave the same `tunes.jsonl`
(md5 157dcf27c0cb0a3a0db2f47893edca21).

## Costs

- Training (`train.py`): 13 s alone, 30 s while other spikes ran: 5 to 11 s for the library, the
  tables, the weights and the sharpness; 8 to 20 s for the table of training runs of the copying
  check. No gradient training beyond a 4-weight logit.
- Writing the 400 tunes (`generate.py`): 18 to 20 s alone; 60 s and 132 s in two runs while other
  spikes loaded the machine. 4 threads.
- Model on disk: `units.npz` 2.4 MB (library, tables, weights). The copying check's `runs11.npz` is
  12.6 MB more and is not needed to generate.
- Peak memory: 0.65 to 0.86 GB in `train.py` (sorting the training runs), 0.26 to 0.31 GB in `generate.py`.

## Feature samples

All three are piece 1 (D# major, a chord per bar, so every join crosses a chord change), in
`~/.music-decoder/research/melody-algos/out/unit_recombination/samples/`.

- `feature-1.mp3`: the chain, tune 0. Listen for bars that answer each other in rhythm and joins
  without a jump: seven bars of seven different songs that pass as one line.
- `feature-2.mp3`: units at random among chord matches, tune 0. Listen for the seams: each bar fits its
  chord but the register jumps from bar to bar (median range 17 semitones against 9) and the rhythm
  starts afresh every bar.
- `feature-3.mp3`: the chain with the cap removed, same seed; the tune of the piece with the longest
  real stretch was to be taken, but no tune of the piece has one, so it is tune 0. Listen for how
  little differs from feature-1 (bars 2, 6 and 7 come from the same songs): the expected stitching of long
  real stretches does not happen.

## Judge numbers

Scored once, after `tunes.jsonl` was final; nothing was regenerated afterwards.

```
unit_recombination: 400 rows, 400 valid
  S_new     n=  400 quartiles  13.03  15.23  17.26
  d_new     n=  400 quartiles   0.48   0.86   1.28
  band_new  n=  400 quartiles   1.20   1.95   2.86
  S_v8      n=  400 quartiles  15.82  18.72  21.66
  d_v8      n=  400 quartiles   0.23   0.55   0.87
  band_v8   n=  400 quartiles   1.43   2.13   3.18
  n_notes   n=  400 quartiles  21.00  26.00  31.00
  known7    n=  400 quartiles   0.05   0.14   0.27
  copied 6.0%; unreadable (new) 0.0%
```

The judge's copied share equals the own check's (6.0%).

## Limits and next steps

- Every bar is real, so bar-level features are those of real tunes by construction; what the method
  adds is only the order. A judge that reads within-bar statistics will rate it near real tunes
  whatever the joins are like; compare it with the random variant before crediting the chain.
- No repetition inside a tune: seven bars from seven songs share no motif. Real tunes restate bars.
  Next: Collins' pattern inheritance (take the positions of repeats from a real passage, fill the
  first occurrence, copy it to the others); the two-bars-per-song cap already allows a unit twice.
- The join model sees only the seam and three bar-level summaries. A small sequence model across the
  seam (Bretan) would rank continuations far better, and would then need the cap for real.
- The 6% of tunes the copy rule zeroes are common figures, not sources. A MaxOrder constraint
  (resample a tune that holds a known 11-note run) would remove them; it was left out because the
  brief fixes the cap and because real tunes fail the same check more often.
- Units are trusted as labelled: a unit from a song whose key or chord label is wrong brings
  out-of-scale notes (tune 0 of piece 1 opens with a raised fourth). A scale-fit filter on units
  would be cheap.
- Tempo is ignored: a piece at 76 bpm and one at 120 bpm draw from the same units.
- The phrase-position weight and the tier costs were set by hand; nothing in the method measures them.
- The two-bars-per-song rule is enforced during backward sampling, not in the chain itself.
- Duplicate versions of one song under different names in the corpus are different sources to the cap.
