# Larger Lakh corpus: run report

Design: `docs/superpowers/specs/2026-12-26-lakh-full-corpus-design.md`. The first Lakh run is in
`docs/reports/2026-12-lakh-midi-corpus.md`; this report covers the run of 2026-12-26 that replaces it.

## Result

| | First run (2026-12-24) | This run |
|---|---|---|
| Catalogue songs | 24,431 | 151,419 |
| Melody records | 3,523 | 7,864 |
| Distinct tunes among them | 3,350 | 7,864 |
| Records labelled good | 106 | 103 |
| Eighth-only 8-bar windows | 34,382 | 76,298 |

The corpus is 2.3 times the distinct tunes of the first run. A second pass with a melody-track picker adds
3,138 tunes for training only (11,002 in all); see "Picked melodies" below.

## Inputs

The first run's files plus `lmd_full.tar.gz` from the same page (1,768,163,879 bytes, sha256
6fcfe2ac49ca…, downloaded 2026-12-26): 178,561 MIDI files, CC BY 4.0. Data root:
`~/.music-decoder/datasets/lakh/`. The first run's records, outcomes and catalogue are kept in
`superseded-run-2/` there.

## Catalogue

151,419 songs: 10,233 with a clean-subset file, 14,198 from LMD-matched, 126,988 full-set files that are in
neither subset. A full-set song has no artist; its title is the file's original name.

## Conversion

`convert --jobs 8`, 37 minutes, on commit 522f2e5.

| Outcome | Songs |
|---|---|
| kept | 7,864 |
| no melody track | 70,644 |
| meter not 4/4 throughout | 34,053 |
| shorter than 60 s | 22,231 |
| gates (any mix) | 5,168 |
| unquantised | 5,087 |
| unreadable | 3,826 |
| duplicate (identical notes) | 1,529 |
| same tune | 1,017 |

Records by source: 1,552 clean, 1,798 matched, 4,514 full-set. By identity: 2,308 `name` (labelled), 1,042
`score`, 4,514 `none`. The full set yielded 3.6% of its files as new tunes (4.9% converted in the sample of
4,000 taken before the run; the rest were copies).

### The same-tune rule

A song is the same tune as a kept record when it shares at least half of the smaller set of 7-note figures
with it. Of the 1,017 songs dropped, 834 are full-set files and 183 come from the named subsets; all 173
first-run records that the measurement had flagged are among the dropped, and the other 3,350 first-run
records are kept unchanged.

Audit of what the rule claimed: the dropped songs point at 611 kept records, 389 of which claimed one song.
The record that claimed the most (11 songs) is "It Might Be You" with 216 figures; the next are "Save The
Last Dance For Me" (10), "Physical", "Black or White" and "Satisfaction" (7 each): well-known tunes with many
sequencings. Kept records with fewer than 20 figures claimed 2 songs in all, so no short, repetitive melody
swallowed others.

## Labels

No new lookups. Every `name` record carried a label from the first run: 103 good, 2,095 not good, 110
unknown. Three good songs of the first run were copies of another record and are gone. Good songs hold 997
eighth-only windows (601 major, 396 minor) in 75 songs.

## Listening sample

Ten random full-set records (`listen --source lakh-full --n 10 --seed 26`), sent to the user as MP3 files on
2026-12-26. By file name they include "Jet City Woman", Avril Lavigne's "Contagious", "Lemon Tree", "Hail to
the Chief" and Shakira's "Gypsy". Verdict: pending.

## Training

Tune tables (`tune_stats_full.json`): POP909 plus the 7,864 records, 8,773 songs; windows major 17,068, minor
4,496 (first run: 7,257 and 2,230).

Picker (`phrase_model_full.npz`, sha256 4ad8b8f98a17…; same network as v8: d 128, 6 layers, 4 heads), trained
with `--good` on POP909 plus the 7,864 records:

| Run | Best validation (bits per bar) | at step | Held-out |
|---|---|---|---|
| First corpus, 12,000 steps | 11.69 | 6,250 | 11.93 |
| This corpus, 12,000 steps | 10.675 | 11,500 | 10.50 |
| This corpus, 24,000 steps | 10.658 | 11,500 | 10.49 |

The 24,000-step run did not improve after step 11,500 (10.73 at the end), so the length is settled at about
12,000 steps and more of the same data is what moved the number, not more steps. The trainer keeps its best
state; the 24,000-step run's (10.658) is the picker used below. The two runs' best states differ by 0.02 bits,
which is noise.

Surprise target from the held-out good songs: major 11.09 bits per bar (IQR 4.88) from 328 windows in 31
songs; minor 11.86 (IQR 4.69) from 211 windows in 8 songs. The shipped v8 picker's target is 14.88 and 14.16;
the first run's was 11.28 and 13.20. The minor target still rests on 8 songs.

Good against not-good songs under this picker, held-out windows: major medians 11.09 and 11.12 (p = 0.67; per
song p = 0.57, 31 against 115 songs), minor 11.86 and 11.85 (p = 0.64; per song p = 0.71, 8 against 27
songs). As in the first run the label does not separate melodies, so "aim at good" sets about the same target
as "aim at all" would. POP909's held-out windows are more surprising to this picker (median 14.20 major, 12.51
minor) than Lakh's: the two collections differ in style more than good and not-good songs do.

## Blind round

`scripts/blind_round.py --out blind-round-full --phrase-model phrase_model_full.npz --tune-stats
tune_stats_full.json`: 8 pieces, each as v8, arm A (new picker, shipped tune tables) and arm B (new picker,
new tune tables), 24 clips in shuffled order, sent to the user as MP3 files on 2026-12-26. In 2 of the 8
pieces v8 and arm A are the same clip (both pickers chose the same candidate). Key:
`~/.music-decoder/datasets/lakh/blind-round-full/key.json`. Scores: pending. Rule: an arm replaces v8 only if
its mean is at least 1.0 point above v8's.

This round replaces the one of 2026-12-24, of which the user scored six clips (clips 1 to 6: 4, 6, 7, 7, 7,
4); those scores are not carried over, since the clips differ.

## Picked melodies (second pass, 2026-12-26)

Design: `docs/superpowers/specs/2026-12-26-lakh-picked-melodies-design.md`. 70,644 songs passed the length
and meter checks and failed only for lack of a named or lyric-timed melody track. A trained picker now
chooses a track in those songs when it is very sure. Its records are kept apart (`songs-picked/`,
`outcomes-picked.jsonl`) and are used for training only.

### The picker

`scripts/train_melody_picker.py --jobs 6` on all 20,665 files with a known melody track (13,240 by name,
7,425 by lyric timing; 75,288 candidate tracks): gradient boosting, 100 trees, stored as JSON
(`models/melody_picker.json`, sha256 85c01e792c04…), evaluated with numpy at conversion time.

| Rule: probability ≥ 0.8, margin ≥ 0.7, not a bass program, mean pitch ≥ 55, no accompaniment name | |
|---|---|
| Name truth, 5-fold by file | answers 29.9% of files, 98.9% right (3,914 of 3,959) |
| Lyric truth, fitted on the name files only | answers 36.6% of files, 98.4% right (2,674 of 2,718) |
| Most probable track is the melody, no thresholds | 83.3% |

Both pass the floor of 98%. Two cautions. The truth files include duplicates and same-tune copies of one
another, so files of one tune can sit on both sides of a fold and the two figures are somewhat optimistic.
And every truth file has a melody track; the songs the picker is used on may have none, and for those no
accuracy can be measured.

### Conversion

`convert-picked --jobs 6`, 14 minutes.

| Outcome | Songs |
|---|---|
| kept | 3,138 |
| the picker declined | 60,487 |
| unquantised | 3,603 |
| gates (any mix) | 1,875 |
| duplicate (identical notes) | 821 |
| same tune | 720 (534 of a certain record, 186 of an earlier picked one) |

The picker answered for 14.4% of the songs. Records by source: 494 clean, 549 matched, 2,095 full-set.
`songs/` and `outcomes.jsonl` are unchanged (7,864 files, the same names and bytes; same sha256). The
training set is 7,864 certain tunes plus 3,138 picked ones: 11,002.

Audit of the picked tracks (the pick run again on each record's file): program families reed 662, pipe
653, piano 445 (300 of them program 0, the default of files that set no instrument), synth lead 324,
chromatic percussion 223, guitar 215, brass 178, organ 112, ensemble 106, strings 90, others 130. Mean
pitch: median 69, 5th to 95th percentile 59 to 77. Track names: 38% empty, then "untitled", "flute",
"track", "staff", "canto", "mélodie", "trombone", "trumpet", "violin", "sax". The 534 picked songs dropped as
the same tune as a certain record are picks that a certain melody confirms.

Listening sample: ten random picked records (`listen --picked --n 10 --seed 26`), sent to the user as MP3
files on 2026-12-26; among them Cascada's "Evacuate the Dancefloor", Clout's "Substitute", Joe Dassin's
"Dans les yeux d'Émilie", Céline Dion's "C'est pour toi", Dido's "Thank You" and a Bach air. Verdict:
pending.

### Relatives of validation songs

The final review asked whether picked songs that are another transcription of a validation or held-out
song could flatter the comparison below. They could: counting 7-note figures shared with any validation or
held-out song (POP909 included), 19 picked songs share at least half of the smaller figure set, 69 at least
a quarter (29 with a validation song) and 173 at least a tenth (unrelated songs share about 2%). The
same-tune rule missed them because it counts a figure for its first owner only and POP909 is not among the
Lakh records. The training below therefore uses `songs-picked-train/`: the picked records minus those 173
(2,965 songs; the list is `songs-picked-train.excluded.json`). A first training run on all 3,138 was
stopped ten minutes in.

### Training with the picked songs

`train_phrase_model.py … --songs songs --good labels.jsonl --train-only songs-picked-train --steps 12000`.
The split, the pitch range and so the validation and held-out passages are those of the 7,864-song run;
only the training part grows. Adoption rule: the larger picker becomes the candidate only if its best
validation is at least 0.05 bits per bar below 10.658.

Result: pending.

## Not done

- Nothing is shipped into `src/music_decoder/compose/data/`: that waits for the scores and the listening
  verdict.
- The certain corpus is 7,864 tunes. With the picked melodies the training set is 11,002, but how many of
  the 3,138 picked tracks are not the song's tune is unknown.
