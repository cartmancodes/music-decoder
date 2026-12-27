# constrained_markov

## The idea in the literature

A Markov model learned from a corpus gives the style; hard requirements (a fixed note here, a chord tone
there, a given ending) are added as constraints. Pachet & Roy, "Markov constraints: steerable generation of
Markov sequences" (Constraints, 2011) state this as a constraint problem solved by search. Pachet, Roy &
Barbieri, "Finite-length Markov processes with constraints" (IJCAI 2011) show that for unary constraints
one backward pass over the chain gives a matrix per position, and that a plain random walk on those
matrices draws only valid sequences, each with its probability under the original model renormalised over
the valid ones: exact, with no rejection and no drift at the end. Papadopoulos, Roy & Pachet, "Avoiding
plagiarism in Markov sequence generation" (AAAI 2014) add MaxOrder: no run of L items may occur in the
corpus, compiled into an automaton (a trie of the forbidden runs with Aho-Corasick links) and sampled
exactly by belief propagation (Papadopoulos, Pachet, Roy & Sakellariou, CP 2015). FlowComposer
(Papadopoulos, Roy & Pachet, CP 2016) is the lead-sheet tool built on these.

## What this proof of concept does

- **Sequence.** The 56 eighth slots of bars 1 to 7. Each slot is "no onset" or an onset at one of 32
  pitches relative to the anchor (-12..19). The held cadence note of bar 8 is added afterwards with
  `spec.cadence_pitch(last pitch)`.
- **State** (makes the chain first-order): `(mask8, p2, p1)`: the onsets of the last eight slots as a bit
  mask (256 values; it holds the slots since the last onset and the rhythm one bar back), and the last two
  sounding pitches (33 values each, one meaning "none yet"). 278,784 states, at most 33 moves from each.
- **Transition.** P(onset at slot t | position in bar, mask8, bar number) times, for an onset,
  P(pitch | mode, p1, p2, chord root, chord quality, position in bar, gap bucket). The gap bucket is the
  slots since the last onset: 1, 2, 3-4, 5 or more. Both are interpolated back-off chains from the most
  general context to the most specific: `P_k = (n_k + e*T_k*P_(k-1)) / (N_k + e*T_k)`, n the count of the
  symbol in the context, N the count of the context, T its number of distinct symbols (Witten-Bell), e an
  escape weight, P_0 uniform.
  Rhythm contexts: (pos), (pos, last 2 slots), (pos, last 4 slots), (pos, mask8), (pos, mask8, bar).
  Pitch contexts: (mode), (mode, p1), (mode, p1, root, third of the chord), (mode, p1, root, quality),
  (.., p2), (.., position in bar), (.., gap bucket).
- **Training** is counting over the 88,728 training passages (all 64 slots of each).
- **Unary constraints, exact.** (1) an onset on the first slot of each of bars 1 to 7; (2) in every bar
  whose chord differs from the bar before, that first note is a tone of the new chord
  (`spec.bar_chord_pcs()`); (3) the last note of bar 7 lies within 4 semitones of the cadence pitch it leads
  to. One backward pass computes `beta_t(state)`, the probability that slots t.. meet every constraint from
  that state: `beta_56 = [p1 allowed as last note]`,
  `beta_t(m, p2, p1) = P(no onset) * [onset not required] * beta_(t+1)(m<<1, p2, p1)
  + P(onset) * sum_q P(q) * [q allowed at t] * beta_(t+1)(m<<1|1, p1, q)`.
  The forward walk draws each move with probability proportional to its model probability times the beta
  of the state it leads to. `beta_0(start)` is the exact probability that the plain model meets the
  constraints by chance.
- **Against copying.** A run is 8 consecutive notes taken as 7 intervals and 7 onset gaps, so a transposed
  or shifted copy counts. Every 8-note run of the training songs (`songs_train.jsonl`, read a song at a
  time) is hashed into a sorted table of 1.75 million entries. **The MaxOrder automaton was not built.** A
  drawn tune with any run in the table (the cadence note included) is thrown away whole and the next draw
  of the same seeded stream is taken. Rejecting the whole tune, and not resampling the offending stretch,
  keeps the result exact: accepted tunes have the model's probabilities renormalised over tunes that meet
  the unary constraints and copy nothing, which is what the automaton with belief propagation would sample.
- **Readability**, in the same rejection step: the tune spans at most 19 semitones, and every pitch is
  within -12..+17 of the tonic at or below the tune's own median pitch (`contract.readable`; the first run
  used -12..+19, see "Range correction").
- **Seeds.** Tune k of a piece uses `numpy.random.default_rng(spec.seed * 1000 + k)`; draws are taken from
  that stream 24 at a time until one is accepted. Rerunning writes the same file (checked by checksum).
- Nothing of the judge or of the shipped composer's melody code is read while generating; `generate.py`
  imports only `common.contract`, `common.data` and, for the samples, `common.render`.

## Choices and settings

- Chosen on the validation passages by bits per bar (`generate.py --validate`, table below): rhythm memory
  of eight slots plus the bar number; pitch of order 2 with chord, position in bar and gap bucket; escape
  weight 64.
- The escape weight is far above Witten-Bell's 1 because songs repeat their own phrases: counts overstate
  how sure a context is (training passages cost 13.5 bits per bar, validation passages 15.1). Counting each
  context and symbol once per song was tried instead and was no better (best 8.97 against 9.02 pitch bits),
  so raw counts with a heavy escape were kept. Dirichlet and absolute-discount smoothing were worse than
  Witten-Bell at every setting tried.
- Not adopted, because the gain was under 0.005 bits per bar: tempo in the rhythm context, bar number in
  the pitch context.
- No sampling temperature: the walk samples the model as it is, which is the method's claim.
- The chord-tone constraint applies to bars 2 to 7 where the chord differs from the previous bar, not to
  bar 1.
- RUN = 8 notes, THIRD = 4 semitones, SPAN_MAX = 19 semitones (98.7% of training passages are within it).

## Own measurements

Bits per bar on the 7,188 validation passages (lower is better):

| variant | rhythm | pitch | total |
|---|---|---|---|
| chosen | 6.095 | 8.978 | 15.073 |
| rhythm: position only | 7.588 | 8.978 | 16.566 |
| rhythm: position, last 2 slots | 6.593 | 8.978 | 15.571 |
| rhythm: position, last 4 slots | 6.418 | 8.978 | 15.396 |
| rhythm: position, last 8 slots, no bar number | 6.208 | 8.978 | 15.186 |
| rhythm: + tempo | 6.094 | 8.978 | 15.071 |
| rhythm: + mode | 6.102 | 8.978 | 15.080 |
| pitch: order 0 (mode, chord) | 6.095 | 12.611 | 18.706 |
| pitch: order 1, no chord | 6.095 | 10.066 | 16.161 |
| pitch: order 1, chord | 6.095 | 9.348 | 15.443 |
| pitch: order 2, no chord | 6.095 | 9.686 | 15.781 |
| pitch: order 2, chord | 6.095 | 9.178 | 15.273 |
| pitch: order 2, chord, position | 6.095 | 9.052 | 15.146 |
| pitch: + bar number | 6.095 | 8.975 | 15.069 |
| pitch: four metric classes for position | 6.095 | 9.020 | 15.115 |
| escape 1 (plain Witten-Bell) | 6.119 | 12.040 | 18.159 |
| escape 8 | 6.106 | 9.716 | 15.823 |
| escape 32 | 6.098 | 9.061 | 15.158 |
| escape 128 | 6.095 | 9.019 | 15.114 |
| escape 256 | 6.100 | 9.157 | 15.257 |
| chosen, on the training passages | 5.983 | 7.487 | 13.470 |

Share of plain-model samples that meet the three constraints by chance (exact, from `beta_0`; in brackets
the share among 4,000 plain draws):

| piece | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | mean |
|---|---|---|---|---|---|---|---|---|---|
| exact | 3.99% | 1.37% | 4.23% | 5.94% | 3.25% | 3.25% | 4.90% | 3.77% | 3.84% |
| drawn | 3.98% | 1.18% | 4.28% | 5.88% | 2.98% | 3.30% | 5.35% | 4.00% | |

So rejection on the three constraints alone would keep about 1 draw in 26 (1 in 73 for piece 1, whose
chord changes every bar); the constrained walk keeps every draw.

Check that the walk is exact (piece 4): of 3,000,000 plain draws 3.226% +- 0.010% met the constraints
against 3.237% computed; the 96,774 that did and 94,000 constrained draws agreed on six statistics (note
count, onset rates at two slots, three pitch frequencies) within 1.6 standard errors.

Rejection step: 715 constrained draws gave the 400 tunes (55.9% accepted). 35.2% of draws held a run of 8
notes found in a training song; 14.3% were too wide or out of register.

The 400 tunes beside real passages (`generate.py --measure`; real = validation passages, bars 1 to 7):

| measure | tunes | real |
|---|---|---|
| notes per bar | 4.05 | 3.87 |
| share of notes that are chord tones | 0.730 | 0.686 |
| share of moves by step (1-2 semitones) | 0.397 | 0.405 |
| share of repeated pitches | 0.333 | 0.327 |
| share of leaps of a fourth or more | 0.105 | 0.106 |
| span in semitones | 13.1 | 10.3 |
| share of bars with the rhythm of the bar before | 0.055 | 0.106 |

Notes per tune: 17 to 44, median 29. All 400 tunes are distinct, none holds a copied run of 8 notes, and no
tune shares an 8-note run with an earlier tune of its piece. All 400 pass `contract.problems` and the three
constraints (asserted in `generate()`).

## Costs

- Training: counting the model 2.3 to 7.3 s and hashing the training runs 1.7 to 6.2 s, depending on the
  load of the shared machine. Choosing the variant: the validation table takes 77 to 84 s, and two earlier
  smoothing sweeps took about 1.5 and 5.5 minutes. About 10 minutes in all, a first table with a since-fixed bug included.
- Writing the 400 tunes: 16.6 to 47.5 s over six runs (eight backward passes, 715 draws, and the 32,000
  plain draws for the by-chance share).
- Model on disk: `model.npz` 1.8 MB (counts) and `runs8.npy` 14.0 MB (hashes of the training runs).
- Peak memory (`/usr/bin/time -l`): 0.78 GB when counting and writing in one run, 0.46 GB with the model
  already on disk, 1.25 GB for the validation table. One process, numpy only, thread variables set to 4.

## Feature samples

All three are piece 1 (D#:major, a new chord every bar: D# Cm G# A# D# Cm Fm A#), the piece where the
constraints are met by chance least often (1.37%), and all use the stream of seed 1222002000.

- `feature-1.mp3`: the plain model, first draw, no constraint and no rejection. Listen for the missing
  downbeat of bar 1, bars that begin off the new chord, long holds in bars 4, 6 and 7, and an ending that
  jumps a fourth up to the cadence note; it also holds one 8-note run of a training song.
- `feature-2.mp3`: the constrained walk (tune k = 0 of piece 1 in `tunes.jsonl`). Listen for every bar
  starting on a note of its chord (A#, G, D#, A#, A#, G, F) and the last note already on the cadence pitch.
- `feature-3.mp3`: the same constraints plus one more unary set: the rhythm of bars 1-2 of sample 2
  (onsets on eighths 1, 2, 3, 7 and 1, 4, 7) is required in bars 1-2 and again in bars 5-6. Listen for the
  rhythm returning in bar 5 with other pitches, while bars 3-4 and 7 stay free.

## Judge numbers

Second run, after the range correction (see the next paragraphs); scored once.

```
constrained_markov: 400 rows, 400 valid
  S_new     n=  400 quartiles  16.00  17.90  20.02
  d_new     n=  400 quartiles   0.96   1.38   1.80
  band_new  n=  400 quartiles   1.26   1.77   2.42
  S_v8      n=  400 quartiles  18.80  21.88  23.96
  d_v8      n=  400 quartiles   0.52   0.87   1.21
  band_v8   n=  400 quartiles   1.34   1.91   2.73
  n_notes   n=  400 quartiles  26.00  29.00  33.00
  known7    n=  400 quartiles   0.00   0.04   0.09
  copied 0.0%; unreadable (new) 0.0%
```

### Range correction (2026-12-27)

The first run followed the README's first text (pitches within -12..+19 of the anchor) and the v8 judge
could not read 10 of its 400 tunes. The contract was then corrected: both judges read -12..+17 from the
tonic at or below the tune's own median pitch (`contract.readable`). The only change made here is in the
whole-tune rejection step, whose register test is now `contract.readable` in place of this folder's own
-12..+19 rule (the 19-semitone span limit stays). Model, variant, settings, seeds and constraints are as
they were; nothing was retuned.

| | first run | second run |
|---|---|---|
| tunes the v8 judge could not read | 10 | 0 |
| tunes failing `contract.problems` (corrected contract) | 10 | 0 |
| score (mean rating, unreadable tunes count 0) | 3.49 | 3.59 |
| d_new quartiles | 0.98 1.40 1.82 | 0.96 1.38 1.80 |
| d_v8 quartiles | 0.51 0.87 1.21 (n = 390) | 0.52 0.87 1.21 (n = 400) |
| constrained draws for the 400 tunes | 701 (57.1% accepted) | 715 (55.9% accepted) |
| draws rejected as too wide or out of register | 12.3% | 14.3% |

10 of the 400 tunes differ from the first run, exactly the 10 that could not be read: piece 2 (k 10, 22,
25), piece 4 (k 4, 12, 37, 41), piece 6 (k 16) and piece 7 (k 7, 43). Each is the next acceptable draw of
its own seeded stream; the other 390 are identical. The three feature samples are unchanged, so they were
not rendered again. The first run's summary, for the record:

```
  S_new     n=  400 quartiles  16.13  17.97  20.11
  d_new     n=  400 quartiles   0.98   1.40   1.82
  band_new  n=  400 quartiles   1.27   1.77   2.42
  S_v8      n=  390 quartiles  18.81  21.88  23.92
  d_v8      n=  390 quartiles   0.51   0.87   1.21
  band_v8   n=  400 quartiles   1.36   1.91   2.77
  n_notes   n=  400 quartiles  26.00  29.50  33.00
  known7    n=  400 quartiles   0.00   0.04   0.09
```

## Limits and next steps

- The MaxOrder automaton was replaced by whole-tune rejection. That is exact but its cost grows as fewer
  draws are accepted: fine here (56%), not for longer tunes or a shorter forbidden run. The automaton, or
  Pachet's 2026 variable-order propagation, is the next step if this line is kept.
- Span and register are global conditions, also handled by rejection (14% of draws). A unary pitch domain
  per tune would settle both inside the messages.
- The model has no memory beyond one bar and two notes: tunes are wider than real ones (13.1 against 10.3
  semitones) and repeat a bar's rhythm half as often (0.055 against 0.106). There is no phrase, no motif
  that returns, no shape over the eight bars.
- Structure can be imposed in the same framework, as sample 3 shows: draw bars 1-2, then require their
  rhythm (or a variation of their pitches, Pachet, Papadopoulos & Roy 2017) in later bars as further unary
  constraints. Which plan to impose would have to come from outside the model.
- Pitch is order 2 only; order 3 does not fit a dense state table and needs the variable-order method.
- A copied run here means equal intervals and onset gaps over 8 notes, stricter than the judge's 11.
- The exactness is about the distribution, not about quality: the constraints make every tune meet the
  bar-start, chord and ending requirements, and nothing here shows that this makes a tune better liked.
