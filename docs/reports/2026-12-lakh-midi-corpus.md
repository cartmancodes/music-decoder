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
repeated files take the rest.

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

Ten random records, 16 bars from the first melodic phrase, solo piano; sent to the user. Verdict: pending.

## M3 Labels

Started 2026-12-24 on the 2,389 `name` records. A live check on six songs first: 18 lookups, 36 s, 1 good.
Result: pending.

## M4 Training

Arm B (tune tables), built 2026-12-24 from POP909 and the 3,523 records: 4,432 songs, 7,257 major and 2,230
minor windows (shipped v8 tables: 909 songs, 774 and 648). The shipped tables also merge the pitch statistics
of the project's 400-song YouTube pilot; those files are not kept, so arm B's tables are POP909 plus Lakh
without the pilot.

Arm A (phrase model aimed at the good songs): pending the labels.

## M5 Blind round

Pending.
