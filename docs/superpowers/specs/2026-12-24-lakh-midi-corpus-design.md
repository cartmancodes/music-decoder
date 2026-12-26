# Lakh MIDI corpus for the v9 picker: design

Date: 2026-12-24. Builds on `2026-12-22-youtube-good-songs-picker-design.md` (branch `feat/v9-youtube-picker`,
pull request #4) and replaces its song source.

## 1. Why

The user asked to train the composer's melody models on about 10,000 songs that satisfy the project's good-song
bar (likes ≥ 100 × max(dislikes, 1) and views ≥ 50,000 on a YouTube upload), and wants to sell the music the
composer writes.

The first design transcribed melodies from YouTube audio. Its accuracy check failed on 2026-12-23
(`docs/reports/2026-12-youtube-corpus.md`): note F 0.38 against hand transcriptions, and the picker's surprise
on those notes does not follow the real tune's (correlation 0.17). Every published model that clearly does
better has non-commercial weights.

Decisions by the user on 2026-12-24:

- Use existing MIDI files of songs (the Lakh MIDI Dataset, CC BY 4.0) instead of transcribing audio.
- Learn from all the MIDI songs with a usable melody and aim the picker at the ones that pass the bar. The
  measured yield made "only passing songs" too small: about 6.7% of sampled songs have a passing upload.

## 2. Goals, non-goals, anti-goals

Goals:

- G1. A corpus of `Song` records from Lakh MIDI: the clean subset joined with LMD-matched, 34,155 unique songs,
  of which about a third should yield a record (measured on 600 songs: 40% have an identifiable melody track,
  32% are also in 4/4 throughout). Target: about 10,000 records.
- G2. A good/not-good label for every record, from the bar applied to the song's YouTube uploads.
- G3. Arm A: the picker trained on POP909 plus every record, with its surprise target (median and IQR of S per
  mode) measured on held-out songs labelled good.
- G4. Arm B: arm A plus the writer's tables rebuilt from POP909 plus every record.
- G5. The user's ear decides, in the blind round already built (`scripts/blind_round.py`): an arm ships only if
  its mean is at least 1.0 point above v8's.
- G6. Free tools, runs on the user's Mac, every long step can be stopped and resumed.

Non-goals:

- Audio transcription of any kind.
- Hindi songs. Lakh has almost none; the earlier Hindi and world mix cannot be kept on this route. (Known gap,
  reported to the user.)
- Guessing a melody track when neither signal of 4.2 is present.
- Shipping new weights or tables. A winning arm is copied into `compose/data/` in a follow-up change.

Anti-goals:

- Any change to compose's defaults or to what a seed produces on this branch.
- MIDI files, song records or labels committed to the repository.
- A song with no label counting as good.

## 3. Approaches considered

1. **MIDI files filtered and labelled by the bar (chosen by the user).** Exact notes, a licence that allows
   commercial use with attribution, no audio. Costs: about 40% of files have an identifiable melody track; few
   songs pass the bar; no Hindi.
2. **A stronger transcription model on YouTube audio.** Rejected: the candidates (SheetSage2, Sheet Sage v1,
   SOME/GAME) have non-commercial weights; the user sells the output.
3. **Stop at v8.** Kept as the fallback if neither arm wins the blind round.

## 4. Design

Data root: `~/.music-decoder/datasets/lakh/` (override with `--root`). Layout: `raw/` (downloads: `clean_midi/`,
`lmd_matched/`, `match_scores.json`, `unique_tracks.txt`), `catalogue.jsonl`, `songs/`, `labels.jsonl`,
`models/`.

### 4.1 Catalogue

One row per song: `{song_id, artist, title, files, named, source}`.

- Clean subset: artist is the folder name, title is the file name without `.mid` and without a trailing
  `.<digits>` version suffix. All versions of a song are its files.
- LMD-matched: artist and title come from the Million Song Dataset's `unique_tracks.txt`
  (`track<SEP>song<SEP>artist<SEP>title`); the files are the track's MIDI files in `match_scores.json` with a
  score of at least 0.6, best score first. A matched file lives at
  `lmd_matched/<T[2]>/<T[3]>/<T[4]>/<track id>/<md5>.mid`.
- Songs are joined on the normalised pair (artist, title): lower case, text in round or square brackets
  removed, every run of characters outside `a-z0-9` replaced by one space, trimmed. A song in both sources
  lists the clean subset's files first.
- `song_id` is `lmd-` followed by the first 12 hex digits of the SHA-1 of `"<norm artist>|<norm title>"`.
- A row with an empty normalised title is dropped.
- **Each MIDI file belongs to one song** (added 2026-12-24 after the whole-branch review: 11,775 files sat in
  more than one row, and 770 of the first 2,958 records repeated another record's melody). A file is known by
  the md5 of its content (a matched file is named by it; a clean file is hashed).
  - Content that occurs in several clean files stays with the row of the smallest `song_id`, once.
  - A matched file whose md5 is a clean file's content is left to the clean row.
  - Any other matched file goes to one of its tracks with a score of at least 0.6: first the tracks whose
    title is confirmed by the file's original names in `raw/md5_to_paths.json` (the dataset's own table of the
    names each file had when it was collected), then the highest score, then the smaller track id. A title is
    confirmed when every word of the normalised title longer than 2 characters is among the words of those
    names, or when the normalised title without spaces occurs in the names with everything outside `a-z0-9`
    removed. A title with no word longer than 2 characters is never confirmed.
  - A row lists its clean files first, then its matched files with a confirmed title (best score first), then
    its other matched files (best score first), at most 4 in all. `named` is the number of leading files that
    are clean or confirmed: for those files the song's title is known from a name, for the others only from
    the audio match.
  - A row left with no file is dropped. `md5_to_paths.json` is required when `lmd_matched/` is present.

### 4.2 From a MIDI file to a song record

For each catalogue song, its files are tried in order (at most 4) and the first one that passes every check
below becomes the record `songs/<song_id>.json`. The outcome of every song (kept, or the reason the last file
tried failed) is recorded so the run can resume and report.

Checks and steps for one file:

1. It parses with `pretty_midi`, lasts at least 60 s, and every time signature in it is 4/4 (no time signature
   event counts as 4/4).
2. **Melody track.** Candidates are pitched (non-drum) tracks with at least 30 notes whose monophony is at least
   0.9. Monophony is the share of consecutive note pairs, in onset order, where the next note starts no earlier
   than 30 ms before the previous one ends.
   - Signal A: the track name matches `melod|vocal|voice|vox|lead|sing|chant` (any case). With several, the one
     with the most notes.
   - Signal B, when A finds none: the file has at least 30 lyric events and at least 80% of them fall within
     50 ms of an onset of the track. With several, the highest share.
   - Neither: the file fails with reason `no-melody-track`.
3. **Melody notes.** Sorted by onset; each note's end is cut to the next note's onset; each note is then given
   an end at least one sixteenth of the file's own beat after its onset (and still no later than the next
   onset). Notes left with no length are dropped.
4. **Quantisation.** At least 80% of the melody onsets lie within a quarter of a sixteenth of the file's own
   sixteenth grid (beats from `pretty_midi`, four sixteenths per beat). Else reason `unquantised`.
5. **Key.** A duration-weighted pitch-class profile of every pitched note, given alone to the package's
   `estimate_key` (profile matching; the audio route's neural estimate has no audio to read). The margin is
   whatever that estimate reports; the gate on it is 0.0 today, so its scale does not matter.
6. **Chords.** For every half bar, the duration-weighted pitch-class profile of the pitched notes outside the
   melody track that sound in it, matched to the package's chord templates (`music_decoder.chords.templates.all_templates`) by cosine
   similarity, best template wins, no threshold; a half bar with fewer than two sounding pitch classes is
   "no chord". Equal neighbours merge.
7. **Extraction.** The file's beats, downbeats, melody notes (as note events with amplitude 1), chords and key
   are put into the `Analysis` structure the audio route produces, and the existing
   `extract(analysis, "basic-pitch")`, `label_phrases` and `check` (default gates) make and judge the song.
   This keeps one extraction path: the tempo fold into 60–160 bpm, the sixteenth grid, bar splitting, phrase
   labels and the gates are the ones already tested. `extract` does not read the contour fields for this
   method, so they are empty; the meter is 4. `extract` names its song after a video; the record's name is set
   to the `song_id` afterwards, and labels and the aim use that name. A file the gates reject fails with the
   gates' reasons.
8. The record's extra fields: `source` (`lakh-clean` or `lakh-matched`), `artist`, `title`, `midi` (the file's
   path under `raw/`), `melody_signal` (`name` or `lyrics`), `melody_track` (its name), `method: "midi"`.
   `identity` is `name` when the file is one of the song's named files (4.1), else `score`.
9. A song whose notes (onset, pitch, duration of every note) equal those of a record already written is not
   written again; its outcome is `duplicate`. Songs with a named file are converted before the others, so the
   copy that stays is the one whose title is known from a name.

### 4.3 Labels

For every song with a record made from a named file (4.1; the record's `identity` is `name`) and no label
yet. A record made from a file whose title rests on the audio match alone (`identity: score`) is trained on
but never looked up, so it never counts as good: about a third of matched files are tied to songs with
different titles, and a label read from the wrong song would aim the picker at the wrong melodies.

1. Search YouTube for `"<artist> <title>"` (yt-dlp flat search, 5 results; nothing is downloaded).
2. Keep at most 3 results whose title contains every word of the song's title longer than 2 characters (after
   the normalisation of 4.1). When none matches, the label is `unknown`.
3. Look each kept upload's votes up at Return YouTube Dislike.
4. The song is `good` when any kept upload passes the bar, `not-good` when at least one was rated and none
   passes, `unknown` when none could be rated.

`labels.jsonl` gets one appended row per song: `{song_id, label, videos: [{id, title, views, likes, dislikes,
passes}], date}`. Limits: at most 10,000 vote lookups per UTC day, counted one by one in `lookups.json`
(`{date: count}`, written after every lookup, so a stopped run loses none); about one second between requests.
A refusal by YouTube stops the run with exit code 3, as in the YouTube pipeline; a search that fails for
another reason leaves the song unlabelled for the next run. The votes service answering 429 or 5xx, or not
answering, is retried after 30 s, 60 s and 120 s; after that the run stops with exit code 4 and the song stays
unlabelled. Two stops keep an unattended run from failing quietly: 10 vote lookups in a row answered
"unavailable" stop the run with exit code 4 (the service is refusing the client; a video it does not know is
rare), and 10 searches in a row failing for another reason stop it with exit code 3 and a message to check
the network first. The run's summary counts the songs it skipped. Reused from the YouTube pipeline: `ytdlp_flat_search`, `fetch_votes`, `passes`; its `rate` function
and `listen` command are tied to its state store and are not reused. Labelling the expected 10,000 records
takes about three days at the cap.

### 4.4 Training

- `scripts/train_phrase_model.py` and `scripts/build_tune_stats.py` gain `--songs SONGS_DIR` (the same meaning
  as today's `--youtube`, which stays as an alias) and `--source-line TEXT` for the metadata. The trainer also
  gains `--licence TEXT` and `--good LABELS_JSONL`; the tables have no licence field, so their source line
  carries it.
- With `--good`, the aim is the set of song names labelled `good`, and the trainer refuses to write weights
  when any mode falls back to all held-out songs (fewer than 30 aimed windows): an arm that is not aimed at
  good songs is not the arm the user chose. Without `--good`, behaviour is today's.
- Split when an aim is given: aimed songs go half to train and half to held-out, in a seeded order; every other
  song is split 80/10/10 as today. The surprise target is measured on the aimed held-out songs, with today's
  fall-back to all held-out songs for a mode with fewer than 30 aimed windows. With no aim, the split and every
  number are unchanged.
- Metadata for these runs: source line `Lakh MIDI Dataset v0.1 (Colin Raffel, 2016), <n> songs`, licence
  `POP909: MIT; Lakh MIDI Dataset: CC BY 4.0`.
- Outputs go to `<root>/models/phrase_model_v9.npz` and `<root>/models/tune_stats_v9.json`; the guards that
  refuse the shipped paths stay.

### 4.5 Command line

`scripts/lakh_corpus.py` with `catalogue`, `convert`, `label`, `status` and `listen`:

- `catalogue` writes `catalogue.jsonl` from `raw/`.
- `convert` makes the records (resumable; `--limit N` for a trial).
- `label` runs 4.3 (resumable; `--limit N`).
- `status` prints counts: catalogue songs, records, failures by reason, labels by value, lookups used today.
- `listen --n N --out DIR` renders the melody of N random records on piano, 16 bars from the first melodic
  phrase, with an index of artist and title.

One run at a time per data root (the file lock of the YouTube script).

## 5. Order of work and checks

1. Build and review the code (catalogue, MIDI to record, labels, training options, CLI).
2. **M1 Convert.** Download LMD-matched (1.4 GB), build the catalogue, convert everything. Report: records,
   failures by reason, share of 8-bar windows with no onset on an odd sixteenth (the trainer's surprise target
   uses only those). Stop and report if fewer than 5,000 records.
3. **M2 Listening sample.** `listen --n 10`, sent to the user as a check that the chosen tracks are the tunes.
   The run continues meanwhile; a bad verdict stops it.
4. **M3 Label.** Run `label` daily until every record has a label. Report the counts.
5. **M4 Train.** Arm A and arm B. Report held-out bits, the surprise targets and the number of aimed windows
   per mode. If the trainer refuses for lack of aimed windows, stop and report to the user.
6. **M5 Blind round (the user).** 24 clips; the 1.0-point rule decides. `blind_round.py` defaults to the
   YouTube data folder, so the Lakh model paths are passed explicitly.

Numbers go to `docs/reports/2026-12-lakh-midi-corpus.md` (numbers only).

## 6. Constraints

- Free tools: pretty_midi, yt-dlp (search only), the Return YouTube Dislike API, the package's own modules.
- Vote lookups ≤ 10,000 a day. No audio is downloaded.
- The Lakh MIDI Dataset's licence (CC BY 4.0) asks for attribution to its page and Colin Raffel's thesis; the
  metadata of anything trained on it carries the source line of 4.4.
- MIDI files are untrusted input: they are only parsed, never executed, and a file that fails to parse is one
  failed file.
- Same seed gives the same music; compose defaults do not change on this branch.

## 7. Known limits

- The label is noisy: the search may find a cover or the wrong song, and LMD-matched titles come from an audio
  match that is sometimes wrong. A wrong label moves a song between "aimed" and "not aimed"; its melody is
  still a real melody.
- Two different MIDI files of one tune (another arrangement, or a cover filed under another artist) are two
  songs; only identical note lists are dropped (`convert` records the later one as `duplicate`).
- Track names and lyric events identify the melody in about 40% of songs; the rest are skipped.
- Key and chords are estimated from the notes; they condition the model and are not checked against a
  reference.
- Western catalogue pop dominates; no Hindi.
- Held-out bits of these runs are not comparable with v8's: adding songs reshuffles the split.
- Lyric events (signal B) may add few songs; in a 46-file check none had 30 lyric events.

## 8. Calls made without asking (the user opted out of further questions; each can be changed)

- LMD-matched is added to the clean subset, with a match score of at least 0.6.
- Aimed songs are split half and half between train and held-out.
- A song is good when any of up to three title-matched uploads passes the bar.
- The existing extraction path is reused through the `Analysis` structure.
- The listening sample (M2) does not block the labelling run.
- With `--good`, a mode with too few aimed windows stops the training instead of falling back silently.
- Each MIDI file is given to one song, by the file's original name first and the match score second; songs
  known only by the audio match are trained on but not labelled.
