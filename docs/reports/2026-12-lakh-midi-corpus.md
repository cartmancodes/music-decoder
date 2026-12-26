# Lakh MIDI corpus: run report

Numbers only; no song data. Spec: `docs/superpowers/specs/2026-12-24-lakh-midi-corpus-design.md`.
Plan: `docs/superpowers/plans/2026-12-24-lakh-midi-corpus.md`. Data root: `~/.music-decoder/datasets/lakh/`.

## Inputs

| | |
|---|---|
| Lakh clean subset | 17,256 files, 10,296 songs by folder and file name |
| LMD-matched | 116,189 files; `match_scores.json` 31,034 tracks, 45,129 distinct files |
| `md5_to_paths.json` (original file names) | sha256 `9002b7723f3edeca…` |
| Licence | CC BY 4.0 (dataset page; attribution to the page and Colin Raffel's thesis) |

## One song per MIDI file (2026-12-24)

The first catalogue listed a matched file under every track it matched. Measured before the fix:

| | |
|---|---|
| Catalogue rows | 32,767 |
| Distinct files listed | 42,105 |
| Files listed in more than one row | 11,775 (19,344 rows touched) |
| First 2,958 records: distinct note lists | 2,188 (770 repeats) |
| Matched files (score ≥ 0.6) with two or more tracks | 21,339 of 41,802 |
| … whose tracks have different titles | 14,037 |
| Matched files with a title confirmed by the file's original names | 16,604 |

After the fix (spec 4.1: clean row first, then the track whose title the original file names confirm, then
the best score), commit 969a374:

| | |
|---|---|
| Catalogue rows | 24,431 (10,233 clean, 14,198 matched only) |
| Rows with a named file | 15,839 |
| Files listed | 42,786, none in two rows |

## M1 Convert (2026-12-24)

| Outcome | Songs |
|---|---|
| Kept (records) | 3,523 |
| No melody track | 12,962 |
| Not 4/4 throughout | 4,190 |
| Unquantised | 1,244 |
| Gates (windows, coverage, range, tempo drift; any mix) | 1,492 |
| Shorter than 60 s | 580 |
| Unreadable | 246 |
| Duplicate note list | 194 |
| Total | 24,431 |

Records by identity: 2,389 `name` (title known from a file or folder name; these are labelled), 1,134 `score`
(title from the audio match only; trained on, never labelled).

The spec's line for this step was 5,000 records; the run gave 3,523. The estimate behind that line (32% of
songs usable) came from a survey of track names alone; meter, quantisation, the gates and the removal of
repeated files take the rest. The user accepted 3,523 for this round (2026-12-24).

8-bar windows at phrase starts (what the trainer's surprise target is measured on):

| | |
|---|---|
| Windows inside a song | 84,371 |
| With no onset on an odd sixteenth | 34,382 (40.8%): major 27,343, minor 7,039 |
| Songs with at least one such window | 2,394 |

For comparison, the YouTube-audio route had none in 43 passages.

## Melody track without a name (measured, not used)

About half of the files fail because no track is named as the melody. A classifier on track features (pitch
height, coverage, note share, intervals; gradient boosting, 5-fold by file) was tested on a 3,860-file sample:

| | |
|---|---|
| Files with a monophonic candidate track | 3,531 |
| … with a named melody track (the test set) | 717 |
| Picks the named track | 84.8% |
| At probability ≥ 0.7 and margin ≥ 0.3 | answers for 58% of files, 94.7% right |
| Baseline: highest mean pitch | 59.7% |
| Files with no named track where it would answer | 49% of 2,814 |
| … of those picks, tracks named as a bass | about 8% |

The named files all have a melody track; files without one are a population this test cannot reach, and the
bass picks show the rule answering there. It is not used. It would add roughly 3,000 records.

## M2 Listening sample (2026-12-24)

Ten random records, 16 bars from the first melodic phrase, solo piano; sent to the user. Verdict: not listened yet (asked 2026-12-24); nothing ships into the composer before it.

## M3 Labels

Started 2026-12-24 on the 2,389 `name` records. A live check on six songs first: 18 lookups, 36 s, 1 good.
Result (2026-12-24, one run of 3 h 46 min, 6,622 vote lookups, no search failed, exit 0):

| Label | Songs |
|---|---|
| good | 106 |
| not-good | 2,170 |
| unknown (no upload matched the title) | 113 |

106 good songs is 4.4% of the 2,389 labelled. The bar is strict for these songs: the first matching upload has a
median of 30 likes per dislike against the 100 the bar asks, and 310 first uploads have under 50,000 views.
A song is good when any of its first three matching uploads passes. Only 29 of the 106 pass on the first
upload; 40 pass on the second and 37 on the third, which is often a live take, a remaster or a lyric video
with few votes. So the label says "some upload of this song is well liked", not "the main release is".

Good songs hold 1,021 eighth-only windows (625 major, 396 minor) in 76 of the 106 songs. Half of the good
songs are held out to set the picker's target, so each mode has several times the 30 windows the trainer needs.

## M4 Training

Arm B (tune tables), built 2026-12-24 from POP909 and the 3,523 records: 4,432 songs, 7,257 major and 2,230
minor windows (shipped v8 tables: 909 songs, 774 and 648). The shipped tables also merge the pitch statistics
of the project's 400-song YouTube pilot; those files are not kept, so arm B's tables are POP909 plus Lakh
without the pilot.

Arm A (phrase model aimed at the good songs), trained 2026-12-24 on POP909 plus the 3,523 records: 4,432
songs split 3,513 train, 432 validation, 487 held out; 53 good songs train and 53 are held out. Steps were
doubled until validation stopped improving:

| Steps | Best validation (bits per bar) | Held-out (bits per bar) |
|---|---|---|
| 1,500 | 14.76 | 15.17 |
| 3,000 | 13.10 | 13.42 |
| 6,000 | 11.88 | 12.15 |
| 12,000 | 11.69, at step 6,250; worse after step 7,000 | 11.93 |

The 12,000-step run's best state is arm A (`phrase_model_v9.npz`, sha256 e5d74cc24c29). The shipped v8 model
reports 14.92 held-out bits, but on its own held-out POP909 songs, so the two numbers do not compare.

Surprise target (median and interquartile range, bits per bar), from 334 major and 183 minor eighth-only
windows in 38 of the 53 held-out good songs: major 11.28 (5.57), minor 13.20 (4.15). Shipped v8: major 14.88
(9.09), minor 14.16 (7.39).

**The good label barely moves the target.** Under arm A, held-out windows by group:

| Group | Major: windows, songs, median | Minor: windows, songs, median |
|---|---|---|
| good | 334, 29, 11.28 | 183, 9, 13.21 |
| not-good | 1,440, 105, 11.65 | 453, 26, 11.52 |
| Lakh, not labelled or unknown | 954, 69, 12.49 | 318, 21, 11.02 |
| POP909 | 151, 23, 14.90 | 135, 21, 13.71 |

Good against not-good, compared by each song's median (windows of one song are not independent): major 11.50
against 11.62, Mann-Whitney p = 0.65; minor 12.93 against 11.60, p = 0.38 on 9 good songs. In major the
picker's target would be the same aimed at every labelled song. In minor it sits 1.7 bits higher, on nine
songs. What arm A changes against v8 is the model itself and a lower target, not a taste for the good songs.

## M5 Blind round

Rendered 2026-12-24 with `scripts/blind_round.py` (shuffle seed 20261222): 8 pieces, each composed by v8, arm A
and arm B, 24 clips. Files: arm A is `phrase_model_v9.npz` (sha256 e5d74cc24c29) with the shipped tune tables;
arm B is the same model with `tune_stats_v9.json` (sha256 516beedd83ac). In 2 of the 8 pieces v8 and arm A
picked the same tune, so those two pairs of clips are identical; no arm B clip matches another.

The clips and `ratings.md` were sent to the user; `key.json` stays in
`~/.music-decoder/datasets/lakh/blind-round-v9/`. Ratings: pending. Rule: an arm replaces v8 only when its
mean score is at least 1.0 point above v8's.
