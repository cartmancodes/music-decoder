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

The corpus is 2.3 times the distinct tunes of the first run. It is not 10,000: reaching that needs melody
tracks picked without a name, which was declined for the last round.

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

Picker: pending.

## Blind round

Pending. It replaces the round of 2026-12-24, of which the user scored six clips (clips 1 to 6: 4, 6, 7, 7,
7, 4).
