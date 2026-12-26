# Picked melodies: reaching 10,000 Lakh tunes

Follows `2026-12-26-lakh-full-corpus-design.md` (the larger corpus, 7,864 tunes) and its report
`docs/reports/2026-12-lakh-full-corpus.md`.

## 1. Why

The user asked for about 10,000 songs to train on. The larger corpus stops at 7,864 because a MIDI file
becomes a record only when its melody track is certain: named as one, or matching the lyric timing. 70,644
songs of the catalogue pass the length and meter checks and fail only there (`no-melody-track`).

The earlier design left a melody picker that needs no name unused: on the first corpus it was wrong about
one time in twenty and chose bass lines in unnamed files. Two things changed. The pool of unnamed files is
now five times larger, so the picker can answer only when it is very sure and still give enough songs. And
the picker's score can be set so that the uncertain records are never used to judge anything, only to train.

## 2. Goals, non-goals, anti-goals

Goals
- About 3,000 more distinct tunes, so the training set passes 10,000.
- The 7,864 records, their outcomes and every number in the report stay exactly as they are.
- A measured answer to "do the picked melodies help the picker?", on melodies that are certain.

Non-goals
- Labelling the picked songs. They train the picker; they never set its target.
- Changing the name rule (for example accepting "Mélodie" or "Canto").
- New tune tables. `tune_stats_full.json` stays built from certain melodies.

Anti-goals
- A picked record that displaces or duplicates a certain one.
- Validation, held-out or target numbers that include a picked melody.
- A conversion whose result depends on the number of processes.

## 3. Measurements (2026-12-26)

Sample: 6,000 files with a known melody track (3,801 by name, 2,199 by lyric timing) and 6,000
`no-melody-track` files, 4,894 of which have a candidate track. Classifier: gradient boosting
(scikit-learn defaults, `random_state=0`) on the 25 features of section 5.1, one row per candidate track,
target "is the known melody track".

| Rule: probability ≥ 0.8, margin ≥ 0.7 over the second candidate, exclusions applied | |
|---|---|
| Name truth, 5-fold by file: answers | 29% of files, 99.2% right (9 wrong of 1,086) |
| Lyric truth, trained on name files only: answers | 35% of files, 98.6% right (11 wrong of 776) |
| `no-melody-track` files answered | 14.0% (842 of 6,000) |
| … of those, converted (on the grid, gates passed) | 42% (356) |

Without the exclusions the classifier's sure picks in `no-melody-track` files are a bass program or a
track with mean pitch under 55 in about a third of the cases (those files may have no melody at all, a
population the truth sets cannot reach). The exclusions remove those. What remains is mostly unnamed
tracks and tracks named after a lead instrument (flute, sax, oboe, trumpet, "mélodie", "canto", "solo");
some are counter-melodies or instrumental lines, not the sung tune. That share is unknown, which is why
section 5.4 keeps picked records out of every measurement.

Expected yield: 70,644 × 5.9% ≈ 4,200 converted, about 3,100 after duplicates and same tunes (a quarter
were lost there in the main run). Total about 11,000.

At probability ≥ 0.9 the rule is no more accurate on the truth sets (99.3% and 99.0%) and gives about
1,700 tunes, short of 10,000.

## 4. Approaches

**A. Picked records as a train-only addition (chosen).** A second conversion pass over the
`no-melody-track` songs writes picked records to their own folder. The trainer takes them with a new
option that adds songs to the training part only. Validation and held-out sets are then the same songs as
in the 7,864-song run, so the two pickers' validation numbers compare directly, and the larger one is
adopted only if it is better there.

**B. Picked records mixed into `songs/`.** One folder, one conversion. But the split changes, so no fair
comparison; picked songs enter validation and the target; and the corpus of certain melodies is gone.

**C. Stay at 7,864.** No uncertain melodies. Misses the size the user asked for without having tested
whether the extra songs help.

## 5. Design

### 5.1 `corpus/melody_pick.py` (new)

Candidates are those of `midi_song.pick_melody`: pitched tracks with at least `MIN_NOTES` notes and
monophony at least `MIN_MONOPHONY`. `midi_song.candidates(pm)` becomes a public function returning them in
track order, used by both.

`track_features(pm, candidates) -> F64` of shape `(len(candidates), 25)`. With a track's notes in
`(start, end)` order, `p` their pitches, `end_s = pm.get_end_time()`, "pitched" the non-drum tracks with at
least one note:

| # | Feature |
|---|---|
| 0 | mean pitch |
| 1 | pitch standard deviation |
| 2 | pitch range (max − min) |
| 3 | mean pitch minus the mean pitch of all notes of all pitched tracks |
| 4 | the track's notes as a share of all pitched tracks' notes |
| 5 | share of the 4-second bins `0 .. int(end_s // 4)` that hold an onset of the track |
| 6 | sum of note durations / `end_s` |
| 7 | median note duration |
| 8 | median gap between successive onsets |
| 9 | mean absolute interval between successive notes |
| 10 | share of intervals equal to 0 |
| 11 | share of intervals of at most 2 semitones |
| 12 | share of intervals above 7 semitones |
| 13 | `midi_song.monophony` of the track |
| 14 | number of distinct pitches |
| 15 | mean velocity |
| 16 | `program // 8` |
| 17 | number of pitched tracks |
| 18 | number of pitched tracks whose mean pitch is above this track's |
| 19 | notes per second (`len(p) / end_s`) |
| 20 | rank of feature 0 among the candidates, scaled to 0..1 (`argsort().argsort() / max(n − 1, 1)`) |
| 21 | the same rank of feature 4 |
| 22 | the same rank of feature 5 |
| 23 | the candidates' largest feature 0 minus this track's |
| 24 | the candidates' largest feature 5 minus this track's |

The model is a gradient-boosted tree ensemble stored as JSON and evaluated with numpy alone (no
scikit-learn at conversion time): `probability = sigmoid(init + rate × Σ tree(x))`, a tree walked from
node 0, left when `x[feature] <= threshold`. The file also carries `features_version` (1) and the card the
training script writes (files, accuracies, thresholds, scikit-learn version, date). A file with another
`features_version` is refused.

`MelodyPicker(model)` called with `(pm, candidates)` returns the candidate with the highest probability, or
`None` unless all of these hold:

- probability ≥ `MIN_PROBABILITY` = 0.8;
- probability minus the second-highest ≥ `MIN_MARGIN` = 0.7 (with one candidate the margin is the
  probability itself);
- its program is not in 32..39 (basses);
- its mean pitch is at least `MIN_MEAN_PITCH` = 55;
- its name does not match `NOT_MELODY_NAME` =
  `bass|drum|perc|kick|snare|hat|pad|string|chord|rhythm|comp|piano|guitar|gtr|organ|brass|horn|harm|back|choir|arp`
  (case-insensitive).

### 5.2 `scripts/train_melody_picker.py` (new)

`python scripts/train_melody_picker.py [--root ROOT] [--n N] [--seed S] [--jobs N] [--out FILE]`.
Truth files are the files of `outcomes.jsonl` rows whose latest outcome is `kept`, `duplicate`,
`same-tune`, `unquantised` or starts with `gates:` (a melody track was found there by name or lyrics);
`--n` takes a seeded sample of them (default: all). Each file is read once (`--jobs` processes), giving its
candidates' features, the index of the track `pick_melody` returns and the signal. Files that no longer
pass `short`/`meter`/`no-melody-track` are skipped.

It prints and stores in the card, for `MelodyPicker`'s rule: 5-fold accuracy by file on the name-truth
files; accuracy on the lyric-truth files of a model fitted on the name-truth files only; the share
answered in each. It then fits on all truth files, exports the trees, checks that the numpy evaluation
equals scikit-learn's probabilities on every training row (largest difference under 1e-9, else exit 1 and
no file), and writes `ROOT/models/melody_picker.json` (default `--out`). scikit-learn is imported only by
this script and is added to the project's dependencies (it is already installed through librosa).

### 5.3 Conversion: second pass

`midi_song.pick_melody(pm, picker=None)`: after the name and lyric rules fail, a given picker is asked; a
track it returns is the melody with signal `"picked"` (`MelodySignal` gains that value). `midi_to_song` and
`first_song` pass a `picker` through. Without a picker nothing changes.

`python scripts/lakh_corpus.py convert-picked --picker FILE [--limit N] [--jobs N]`:

- todo: catalogue songs whose latest outcome in `outcomes.jsonl` is `no-melody-track` and that have no row
  in `outcomes-picked.jsonl`, in catalogue order;
- each song's files are tried as `convert` tries them, with the picker;
- records go to `ROOT/songs-picked/<song_id>.json` with `melody_signal: "picked"` and the usual `extra`
  (identity as `convert` gives it); outcomes go to `ROOT/outcomes-picked.jsonl` with the same row shape
  (`kept`, `duplicate`, `same-tune` with `same_as`, or the reason; a song the picker declines is
  `no-melody-track` again);
- before the run, "written" notes and the tune index hold every record of `songs/` in its written order,
  then every record of `songs-picked/` in the order of the `kept` rows of `outcomes-picked.jsonl`. So a
  picked song that is the same tune as a certain record is dropped, never the reverse;
- `songs/` and `outcomes.jsonl` are not written;
- it holds the root's lock, resumes like `convert`, and with `--jobs N` gives the same records and rows for
  every N (workers load the picker file themselves; the main process alone compares and writes).

`status` adds a line with the number of picked records and the counts of `outcomes-picked.jsonl`.
`listen --picked` samples from `songs-picked/` instead of `songs/`.

### 5.4 Training: `--train-only`

`scripts/train_phrase_model.py … --train-only DIR`: the records of `DIR` are added to the training part
only. The split is made over the other songs exactly as today, so validation, held-out songs and the
surprise target do not change when `--train-only` is added. A name present in both sets stops the run
before training. `--train-only` needs `--songs`.

The pitch range is measured on the training part without the train-only songs, so the vocabulary, and with
it the validation and held-out passages that are scored (a passage touching an out-of-range bar is left
out), are exactly those of a run without the option. A train-only passage outside that range is left out
like any other. The copy-check figures include the train-only songs: a composed tune must not copy them
either.

### 5.5 Operations

1. `train_melody_picker.py` on all truth files; the card's numbers go in the report. Floor: if the rule is
   right in under 98% of its answers on the name truth or on the lyric truth, the conversion does not run
   and the report says so.
2. `convert-picked --picker … --jobs 8`. Audit: counts by outcome; picked records by program family and
   by track name; no record of `songs/` changed (same file list and sizes as before).
3. `listen --picked --n 10`, sent to the user as MP3 files. The verdict does not gate training (the user
   reviews later); like every listening verdict it gates what ships into the composer.
4. Before training, leave out the picked songs that share a tenth or more of the smaller set of 7-note
   figures with any validation or held-out song (other transcriptions of those songs would flatter the
   comparison; added after the final review, 2026-12-26). The rest are linked into `songs-picked-train/`.
   Train 12,000 steps with `--train-only songs-picked-train` and otherwise the command of the 7,864-song run.
5. Adoption rule: the larger picker replaces `phrase_model_full.npz` as the candidate only if its best
   validation is at least 0.05 bits per bar below 10.658 (two runs on the same data differed by 0.017).
   If it is adopted, a new blind round is rendered with it and replaces the round sent earlier on
   2026-12-26; if not, that round stands and the picked records stay unused. (Amended 2026-12-26 after the
   render: the adopted picker chose the same clip as the earlier picker in 13 of 16 arm clips, so the round
   sent stands and is extended by the three clips that differ, clips 25 to 27.)
6. Yield: whatever the rule gives is accepted and reported; the thresholds are not loosened to reach a
   count.
7. Report: a new section in `docs/reports/2026-12-lakh-full-corpus.md`.

## 6. Known limits

- The share of picked records that are not the song's tune is unknown (section 3). The listening sample
  and the adoption rule are the checks.
- The picker is trained on files that have a melody track; it is asked about files that may not.
- Validation contains only certain melodies, so it cannot reward what picked records may teach about
  styles the certain ones lack.
