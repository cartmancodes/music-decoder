# structure_imitation

> These notes describe the research run of 2026-12-28. The generator they mention (`generate.py`) is now
> the engine module `src/music_decoder/compose/engines/imitation.py`; the research version is in git at
> commit `21238f8`. `train.py` here holds the counting that the generator did on its first run.

New pitches written onto the rhythm and repetition structure of a real passage.

## The idea in the literature

Dai, Ma, Wang and Dannenberg ("Personalised popular music generation using imitation and structure", 2021)
copy a seed song's structure and write new notes by weighting each candidate with a product of statistical
rating functions (pitch given chord, intervals, rhythm, long-term contour); listeners showed no significant
preference between unfamiliar seed songs and their imitations. Its ancestor, Elowsson and Friberg (2012),
did the same with a structure of phrases and repetitions and ten probability functions. Collins' Racchmaninof
(2016) keeps "the location but not the content" of a template piece's repeated patterns: material is written
once and copied to the pattern's other places. MorpheuS (Herremans and Chew, 2017) takes rhythm and the
repeat pattern from a template, leaves only the first occurrence's pitches free and moves the others by
translation; its authors note a tendency to drift back to the template's own notes. Papadopoulos, Roy and
Pachet's MaxOrder (2014) is the standard cure for that: a hard limit on the length of any run taken from
the corpus.

## What this proof of concept does

One file, `generate.py`. No neural network; the "model" is a set of count tables.

**The seed.** For tune `k` of a piece, with `rng = default_rng(spec.seed * 1000 + k)`, a training passage of
the piece's mode is drawn whose chords change at the same places as the piece's over the seven sung bars
(compared slot by slot; no change inside a bar). A song is drawn uniformly from the songs that have such a
passage and have not yet served this piece, then one of its passages. So a seed, and a seed's song, is used
for at most one tune per piece (asserted). Where fewer than 60 songs have an exact match, passages one chord
change away are added (needed for the four minor pieces only).

**What is taken from the seed** (`structure()`), from its first seven bars and nothing else:
- the onset slots of every bar;
- the direction of every move: up, down or same;
- for each bar with three or more notes, the earlier bar it repeats, meaning the same onset pattern and the
  same directions inside the bar (the earliest such bar; a run of bars that repeats a run of bars is kept as
  one unit).
The seed's pitches are read only to compute these directions and comparisons, and afterwards by the copy
check. Its chords, register and interval sizes are not used.

**Corpus statistics** (`learn()`, from `data.windows("train")` only):
- scale degree given mode, chord (root and quality), metric strength of the slot (bar start 3, half bar 2,
  other beats 1, off-beats 0) and whether the note lasts three eighths or more; backed off to the chord's
  root, then to the mode (weight 20);
- interval size (1 to 12 semitones) given direction and the time since the previous onset (1, 2, 3-4, 5+
  eighths);
- chord tone or not, given metric strength;
- register: a note's distance from its passage's median pitch, and where passage medians lie;
- the share of repeating bars that repeat literally: 0.875 when the two bars have the same chord, 0.382
  when they do not;
- the share of passages whose every note is in the scale or its chord: 0.757 major, 0.717 minor.

**Writing the pitches** (`realise()`). A centre is drawn from the corpus's passage medians; every pitch stays
within 9 semitones of it. With the corpus's probability the tune is held to scale and chord notes. Each note
gets a weight per pitch: `degree^0.7 * register^0.3 * chord_tone^0.5`. Each move gets a weight: the interval's
size given the seed's direction there (a "same" move must repeat the pitch; a move against the seed's
direction has weight 0). The free notes are one exact draw from the product of all these weights over the
whole run of notes, made with backward messages (forward filtering, backward sampling over 32 pitches), so
a note is chosen knowing what the later notes need. The last sung note is also weighted by the interval to
the contract's cadence note, `spec.cadence_pitch(previous)`, which is written on slot 56.

A run of bars that repeats earlier bars is the tune's earlier bars moved by `k` scale steps, `k` in -4..4,
one `k` for the run (a note off the scale keeps its sharpening). `k` is drawn with weight: the corpus's
literal share for `k = 0` (the rest spread evenly), times the product of the moved notes' pitch weights under
their new chords, times the interval weight of the move into the run (0.01 times the undirected weight if it
goes against the seed's direction), times the weight of what follows. A `k` that leaves the window, changes
a direction inside the run, or uses a note the tune may not use is dropped.

Besides `tunes.jsonl` the run writes `seeds.jsonl` (each tune's seed, centre and shifts) and
`own_checks.json` into `out/structure_imitation/`.

**Redraws** (same `rng`, so deterministic; up to 8 per seed, then the next seed):
- the tune is not readable by the contract's corrected range rule (`contract.readable`);
- some 11-note run of the tune (intervals and onset gaps) is a run of its seed's passage or of the seed's
  whole song: an exact comparison of the rows, no hashing;
- some 11-note run of the tune is in a table of every 11-note run of the training songs, built by this
  file from `songs_train.jsonl` (a MaxOrder guard; 64-bit keys).

## Choices and settings

Choices the brief left open:
- **Whole-run draw instead of note by note.** The first version normalised each move on its own. On a
  40-tune test its bar-start notes were chord tones 59% of the time against the corpus's 76%: nothing pulled
  a note towards what came next. The product over the whole run fixed that and is better on validation
  (0.961 against 1.080 bits per note, below).
- **A bar "repeats" only when rhythm and contour both match and it has three notes or more.** A bar that
  repeats only the rhythm gets the seed's rhythm anyway and free pitches in the seed's directions.
- **Literal or moved** is decided by the two corpus shares and the fit to the chord, not by what the seed
  did (that would be reading the seed's pitches for more than structure).
- **Usable seeds**: 14 notes or more in the seven bars, at most one empty bar, 1 to 4 repeating bars (a seed
  with none has no repetition to imitate; one with 5 or 6 is one bar over and over), and directions that fit
  within 9 moves of width. This keeps about half of the exact-match passages.
- **One song per piece**, not just one passage, so two tunes of a piece never share a song's rhythm.
- **Scale-or-chord tunes at the corpus rate.** Off-scale notes cluster in a quarter of real passages (3.4
  per passage that has any); drawing them independently scatters wrong notes over every tune.
- **Copy guard against the whole training set**, not only the seed. It is built from training data by this
  file's own code and never reads the judge's files, but it does enforce the same definition of a copied
  run as the rating, so the judge's `copied` figure is 0 by construction. Of 589 realisations the seed
  check redrew 153 (26%) and this guard a further 33 (5.6%).

Settings: exponents 0.7 / 0.3 / 0.5 (degree, register, chord tone), chosen on validation; window ±9
semitones; shifts -4..4; mismatch weight 0.01; back-off weight 20; leaps up to an octave; 60 songs minimum
in a seed pool; 8 redraws per seed.

## Own measurements

Validation (`generate.py --tune`): bits per note of the real pitches of 6,950 validation passages (205,870
notes; 238 passages with a leap over an octave left out), given their rhythm, directions and chords.

| model | note by note | whole passage |
|---|---|---|
| interval size given direction | 1.711 | 1.667 |
| + time since the previous onset | 1.685 | 1.641 |
| all experts, exponents 1 | 1.138 | 1.161 |
| best exponents for note by note (0.8, 0.5, 0.5) | 1.080 | 0.990 |
| chosen (0.7, 0.3, 0.5) | 1.100 | **0.961** |

Grid: degree 0.5 to 1.0, register 0.1 to 0.75, chord tone 0 to 1.0 (150 settings on a quarter of the
passages); the optimum is flat (the five best are within 0.004 bits). A wider look at register 0 and degree
0.3 was worse. Conditioning the interval on the previous move as well gained 0.02 bits and was left out.

The 400 final tunes (`out/structure_imitation/own_checks.json`; the first four are asserted):

| check | value |
|---|---|
| `contract.problems` empty | 400 of 400 |
| tunes whose bars repeat as the seed's did (onsets, every bar's contour, every repeating bar a scale-step move of the tune's earlier bar) | 400 of 400 (1.0) |
| tunes with an 11-note run of their seed (exact) | 0 |
| seeds and seed songs used twice in a piece | 0 |
| moves in the seed's direction | 98.6% (the rest are first notes of repeating bars: 137 of 510 units) |
| notes equal to the seed's pitch at that note | 13.0% |
| intervals equal to the seed's interval | 53.0% (direction is given and most moves are steps) |
| pairs of tunes of one piece sharing half their 7-note runs | 0 (largest share 0.05) |
| same file on a second run | yes (sha1 911af7c0…) |

Against the corpus numbers the tables were learnt from:

| measure | tunes | corpus |
|---|---|---|
| chord-tone share by metric strength 0, 1, 2, 3 | 0.641, 0.656, 0.693, 0.775 | 0.636, 0.669, 0.700, 0.763 |
| literal repeats, chords differ / same | 0.396 / 0.796 | 0.382 / 0.875 |
| steps among moves that change pitch | 0.595 | 0.599 |
| tunes all in scale or chord | 0.950 | 0.757 major, 0.717 minor |
| range in semitones, median (95%) | 11 (15) | 10 (17) |

Weighing a repeated run by the mean of its notes' weights instead of the product gave chord tones 0.610,
0.622, 0.661, 0.740 and literal shares 0.364 / 0.728: further from the corpus, so the product was kept.

Seeds: 179 songs (460 passages) for the three major pieces with a chord every two bars, 612 songs (1,916
passages) for the piece with a chord every bar, 86 songs for the minor pieces (125 exact passages, widened
by one chord change). Repeating bars per tune: 1.67 on average. Redraws: 589 realisations for 400 tunes
(3 unreadable, 153 seed copies, 33 training copies, 0 infeasible); 15 seeds dropped after 8 tries.

## Costs

- Training: 6 s on one core to build the tables and the run table (first run of `generate.py`). The
  validation grid takes about 2 minutes; all validation runs together about 5 minutes. No GPU.
- Writing 400 tunes: 1.3 s (2.3 s for the whole command once the tables exist, 8.5 s on the first run).
- Model on disk: 16 MB (`stats.npz` 0.14 MB, `runs11.npy` 15.8 MB, the copy guard's table).
- Peak memory: 785 MB on the first run, 435 MB afterwards.

## Feature samples

One seed for all three (training passage 4974): a long note, a two-note pickup, then a two-bar unit (a
six-note bar, then a long note with the pickup) that the seed plays twice, and whose first bar it plays a
third time. It was chosen by structure
alone: among the first major piece's exact-match seeds with a multi-bar repeat, the one whose note count is
nearest the corpus median. `samples/feature_tunes.json` holds the three tunes and the structure.

- `feature-1.mp3` (piece 0, G major): the two-bar unit comes back one scale step higher over C, and its
  first bar two steps higher over D: a rising sequence that follows the chords.
- `feature-2.mp3` (piece 4, E minor): the same rhythm and the same repeat plan in a minor key; the unit
  comes back a step lower over Em, and its first bar a step higher over B.
- `feature-3.mp3` (piece 0 again): a second draw on the same seed; different pitches, and here the unit
  repeats literally over all three chords. Compare with feature-1: same rhythm, different tune.

## Judge numbers

Scored once, on the final file, after everything above was fixed. The contract's range correction
(`contract.readable`) arrived before any scoring and is part of generation, so there is one set of numbers.

```
structure_imitation: 400 rows, 400 valid
  S_new     n=  400 quartiles  11.89  14.00  16.39
  d_new     n=  400 quartiles   0.31   0.61   1.08
  band_new  n=  400 quartiles   1.29   2.46   4.03
  S_v8      n=  400 quartiles  15.32  18.23  20.63
  d_v8      n=  400 quartiles   0.21   0.46   0.74
  band_v8   n=  400 quartiles   1.76   2.74   4.11
  n_notes   n=  400 quartiles  23.00  27.00  32.00
  known7    n=  400 quartiles   0.00   0.09   0.24
  copied 0.0%; unreadable (new) 0.0%
```

## Limits and next steps

- The rhythm of every tune is a training passage's rhythm, bar for bar. The copy rule looks at intervals
  and onset gaps together, so this passes, but a listener who knows the seed song may recognise its rhythm.
  Dai's paper reports exactly that effect. Next: draw the two halves from different seeds, or vary a bar.
- Half of all intervals equal the seed's, because direction is given and most moves are steps. A quarter of
  first draws held an 11-note run of the seed and were redrawn. Seeds full of repeated notes are the usual
  cause; such seeds leave little to write.
- `copied` is 0% because the guard forbids it, not because the method cannot copy.
- The tunes are cleaner than real ones: 95% stay in scale or chord against about 75%. The quarter that may
  leave the scale mostly does not, because off-scale notes are drawn one at a time. A tune-level choice of
  an altered scale would be closer.
- Repeats are found bar by bar. Half-bar motifs, repeats that start mid-bar and varied repeats (same
  rhythm, one note changed) are missed; a rhythm-only repeat gets no pitch relation at all.
- The first note of a repeated bar goes against the seed's direction in 27% of units; the shift is chosen
  for the chord first.
- Nothing shapes the phrase beyond the seed's contour: no planned high point, no cadence approach other
  than the last interval. The seed's eighth bar is thrown away for the contract's held note.
- Minor pieces draw from 86 songs only; with 50 tunes a piece that is most of the pool.
- Next: pick seeds by phrase position (the passages carry `since`/`until`), condition the interval table on
  the previous move (0.02 bits), and take contour-only repeats as "same directions, new sizes" where the
  seed itself did not transpose.
