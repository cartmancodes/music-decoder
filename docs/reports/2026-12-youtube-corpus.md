# YouTube good-songs corpus: run report

Numbers only; no song data. Plan: `docs/superpowers/plans/2026-12-22-youtube-good-songs-picker.md`.

## O1 Reference check (2026-12-22/23): gate not met

`eval-reference --n 200` on Hooktheory TEST sections (measurement only, CC BY-NC-SA). Branch head f2f6cbb.

| | |
|---|---|
| Sections sampled / videos | 200 / 183 |
| Videos analysed | 102 |
| Refused with HTTP 403 | 40 |
| Unavailable, private or removed | 32 |
| Outside 120–420 s, other | 9 |
| Sections scored | 109 |
| Wall time | 3 h 44 min, about 131 s per analysed song including download and pacing |

Mean note F (onset within a sixteenth, pitch within 50 cents, offsets ignored):

| Method | F | Precision | Recall | Notes found per reference note (median) |
|---|---|---|---|---|
| basic-pitch | 0.382 | 0.428 | 0.384 | 0.88 |
| contour | 0.206 | 0.344 | 0.175 | 0.23 |

Gate: best mean F ≥ 0.5. Result 0.382, so `method.json` was not written and the pilot (O2) has not started.

### Why (re-scored from the cached analyses, basic-pitch)

| Condition relaxed, one at a time | Mean F |
|---|---|
| None (the gate's measure) | 0.382 |
| Onsets only, pitch ignored | 0.553 |
| Pitch class only (any octave) | 0.407 |
| Onset within an eighth | 0.438 |
| Best time shift per section (71 of 109 are best at no shift) | 0.430 |
| Best transposition per section (99 of 109 are best at none) | 0.419 |
| Raw basic-pitch notes before the grid and clean-up, pitch class | 0.379 |

| Split | Sections | Mean F |
|---|---|---|
| Voiced share of the vocal stem under 0.2 | 63 | 0.292 |
| Voiced share 0.2–0.5 | 35 | 0.511 |
| Voiced share 0.5–0.8 | 11 | 0.485 |
| Grid at the reference tempo | 88 | 0.412 |
| Grid at half the reference tempo | 14 | 0.191 |
| Song kept by the default gates (59 of 102 songs) | 63 | 0.457 |
| Song dropped by the default gates | 46 | 0.279 |
| Kept by the gates and grid at the reference tempo | 55 | 0.478 |
| Reference tempo and voiced share ≥ 0.2 | 39 | 0.526 |

Readings:
- Alignment and key are not the cause.
- The grid and clean-up step does not lose accuracy against the raw transcription.
- More than half the sampled sections have little or no singing in the vocal stem (instrumental leads, game
  music, a choir, rap); the pipeline extracts sung melody only.
- The default gates keep some of those songs: accuracy on kept songs is 0.457, still under 0.5.
- The contour method finds about a quarter of the notes and passes the gates on 9 of 102 songs.

### Two candidate fixes tested and rejected (2026-12-23)

| Candidate | Evidence | Verdict |
|---|---|---|
| A "has singing" gate on the song's voiced share | Kept-section F by threshold: 0.05 → 0.426, 0.10 → 0.448, 0.15 → 0.457, 0.20 → 0.452, 0.25 → 0.491 (24 sections), 0.30 → 0.454. Correlation of voiced share with F: 0.34 | Does not reach 0.5 at any threshold; only removes near-silent stems (under 0.05: F 0.174, 19 sections) |
| The half-speed grid | 13 of the 15 half- or double-speed cases have a reference tempo of 143–248 bpm; they score low with onsets alone (0.06–0.65) and with an eighth of tolerance | Not a cause; the fold to 60–160 bpm stays |

The extraction method (Demucs vocals, then basic-pitch) scores about 0.46–0.50 on sung songs. Nine paired
renderings (pipeline against hand transcription) were made for a listening check: `eval/listen-o1/` in the
data folder.

### Does the extraction noise reach the picker? (2026-12-23)

The shipped v8 phrase model scored the same passages twice: once with the pipeline's notes, once with the hand
transcription placed on the pipeline's grid (same chords, key and phrase labels; passages of 4–8 bars from
songs the default gates keep; 43 passages).

| | Pipeline's notes | Hand transcription |
|---|---|---|
| Surprise S, bits per bar: mean | 36.6 | 28.2 |
| S quartiles | 32.4 / 37.7 / 42.3 | 19.2 / 26.0 / 36.6 |
| Passages with no onset on an odd sixteenth | 0 of 43 | 14 of 43 |
| Notes per bar | 5.3 | 5.4 |

- The pipeline's notes score higher in 35 of 43 passages; mean difference +8.4 bits per bar (the model's
  typical spread, its IQR, is 7.4–9.1).
- Correlation between the two S values across passages: 0.17.
- The trainer measures its surprise target only on 8-bar windows with no onset on an odd sixteenth
  (`phrase_train._windows`). None of the 43 extracted passages qualifies.

Reading: with this extraction, S measured on the corpus would mostly reflect extraction noise, and few or no
corpus windows would count toward the picker's target (the trainer then falls back to all held-out songs).
Caveats: 43 passages, a model trained on POP909 only, cold-start scoring of short passages.

### Spike: can the extraction be rescued? (2026-12-23, no product code changed)

Snapping both note sets to an eighth-note grid (41 passages, v8 model):

| Grid | S pipeline | S hand | Difference | Correlation | Slot and pitch-class F |
|---|---|---|---|---|---|
| Sixteenth | 36.0 | 27.6 | +8.4 | 0.10 | 0.38 |
| Eighth | 25.4 | 21.9 | +3.6 | 0.22 | 0.44 |

A coarser grid halves the excess surprise but the pipeline's S still does not follow the hand transcription's.

Survey of other transcription tools (web research, nothing installed or run): the published models that clearly
beat this pipeline have non-commercial weights or training data (SheetSage2 CC BY-NC 4.0, Sheet Sage v1
CC BY-NC-SA 3.0, SOME/GAME CC BY-NC-SA 4.0; YourMT3+ weights unlicensed). Their published scores use a
different metric and do not convert to the figures above. Notes and sources: `eval/o1-diagnosis/` in the data
folder.
