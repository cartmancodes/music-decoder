# Composer v9: a melody picker trained on 10,000 YouTube songs that pass the good-song bar

Date: 2026-12-22. Status: the user set the goal "use superpower skills for completing this task" (2026-12-22) and
asked not to be stopped for questions; the calls marked **(call)** are mine and can be overruled. Follows `2026-11-25-phrase-model-melody-design.md`.

## 1. Intent

The user wants better melodies from the composer ("we need to improve the composer logic, I think more training will
help", 2026-12-19). They will **sell** the songs they make with it (2026-12-22), and they want the training data to be
**free** and to **satisfy our good-song criteria**: a YouTube video with a like:dislike ratio of at least 100:1 and at
least 50,000 views (decided 2026-11-15; dislikes come from the Return YouTube Dislike API).

Today (composer v8) the melody comes from two parts:

- A **writer**: the `tune` engine draws bar rhythms and note moves from tables counted over POP909 (909 Chinese pop
  songs, about 70,500 melody bars), and writes 200 candidate melodies.
- A **picker**: a small causal transformer (at most 5M parameters, `compose/phrase_model.py`), trained on POP909,
  scores each candidate's surprise S (mean bits per bar over eight-bar windows). The pick is the candidate whose S is
  most *typical*: `phrase_distance = |S − median| / IQR`, against held-out real songs. This pick beat the v7
  composer 6.5 to 5.4 in the blind rounds of 2026-11-25/26.

The picker learned from about 730 songs and is the part most likely to gain from far more data. The writer's tables
are simple counts that 909 songs already pin down, so they gain little from volume, but they gain *style*: the user
now writes Hindi lyrics to these tunes, and POP909 contains no Hindi melodies.

So this design builds a corpus of sung melodies from 10,000 YouTube songs that pass the bar, about half of them Hindi,
retrains the picker on it and aims the pick at those songs, and tests whether the result sounds better.

## 2. Goals, non-goals, anti-goals

**Goals**

- G1. A corpus of **10,000 songs** that pass the bar (likes ≥ 100 × max(dislikes, 1) and views ≥ 50,000), all with a
  sung lead, in 4/4. **Mix: about half Hindi** (Bollywood film songs, Hindi pop and indie) **and half worldwide pop of
  all kinds** (pop, rock, r&b, rap, indie, acoustic, country, latin, k-pop and similar). The Hindi share may land
  anywhere in 40–60%.
- G2. For each song, the data the existing trainers read: the sung melody as notes on the sixteenth grid (onset,
  duration, MIDI pitch), the key(s), chords back to back, tempo, and phrase labels, in the shape of
  `compose/tune_corpus.Song`.
- G3. A picker retrained on **POP909 plus the new corpus**, whose typicality target (median and IQR of S) comes from
  **held-out songs of the new corpus**, so the pick aims at how songs that pass the bar typically behave.
- G4. A second arm: the writer's tables (`data/tune_stats.json`) rebuilt from POP909 plus the new corpus.
- G5. **The user's ear decides.** A blind round on the same chords and tempos: v8 against the new picker against the
  new picker with new tables. An arm ships only if its mean is at least 1.0 point above v8's in the same round (the
  rule of the earlier rounds).
- G6. The whole run is free, runs on the user's Mac (Apple M4, about 150 GB free), and can be stopped and resumed at
  any point without redoing finished work.

**Non-goals**

- Hooktheory, Lakh MIDI, CoCoPops or any other dataset. Hooktheory is CC BY-NC-SA (non-commercial); the user chose
  the YouTube route over Lakh MIDI.
- Instrumental songs, including fingerstyle covers. Only sung melodies teach the picker.
- Changes to accompaniment, guitar shapes, performance, tab, `productionize` or the lyrics skill.
- A taste judge trained on the good/not-good label (at chance at the note level, 2026-11-23), or manual rating loops.
- Publishing the corpus.

**Anti-goals**

- **Keeping copies of the songs.** Audio and separated stems are deleted as soon as a song's analysis is done.
  **(call)** Derived, non-audio analysis is kept per song so extraction can be redone without downloading again:
  the vocal pitch contour (f0 and voicing per frame), beat and downbeat times, and key and chord estimates. None of
  it can be turned back into the recording. Budget: a few hundred KB a song, about 3 GB for 10,000.
- **A worse picker from noisy data.** Transcribed melodies are noisier than POP909's hand-checked ones; section 5.4's
  check must pass before the full run.
- **Changing `compose`'s default before the user's verdict.**
- **Committing extracted melodies.** They are transcriptions of copyrighted songs; they stay in the user's data
  folder. Only trained model files may be committed, as today.
- **Exceeding the Return YouTube Dislike limit** of 10,000 lookups a day.

## 3. Approaches considered

1. **Hooktheory transcriptions.** About 12,300 songs with hand-written melody and chords, each linked to YouTube.
   Clean and fast, but CC BY-NC-SA 3.0; the user sells songs, so it was dropped (2026-12-22). Only about 13% pass the
   bar (26 of a random 200), so it could not supply 10,000 passing songs anyway.
2. **Lakh MIDI** (CC BY 4.0, 45,129 matched files). Allows commercial use, but has no marked melody and no YouTube
   links. Not chosen.
3. **YouTube audio (chosen by the user, 2026-12-22, "since that is free").** Find songs that pass the bar, download
   them, and extract the sung line. Hits 10,000 exactly and follows the criteria literally; it costs about two weeks of
   running time and gives noisier melodies.

Within approach 3, the user chose (2026-12-19, as "option 1" for Hooktheory, carried over) to let the picker **learn
from all the data and aim its pick at the passing songs**. Here every new song passes, so the corpus is all passing
songs plus POP909; the aim comes from held-out passing songs.

## 4. The pipeline

Six stages, each writing its results to a state store so that any stage can resume. The data root is
`~/.music-decoder/datasets/youtube-good/` (my call; beside today's `pop909-hsa`).

### 4.1 Candidates

Search YouTube without downloading (yt-dlp flat search) from two query lists, one per mix bucket:

- **Hindi:** Bollywood film songs by year (2000–2026), Hindi pop, Hindi indie, the big Indian label channels'
  playlists.
- **World:** the genres in G1, by year and region.

Record video ID, title, channel, duration and bucket. Keep 2–7 minute videos. Drop titles that mark live
performances, remixes, slowed or sped-up versions, karaoke, instrumentals, jukeboxes and mashups. Drop duplicates of
the same song (normalised title plus artist); when several uploads of one song pass, keep the one with the most views.
The builder writes the query lists and the title filters; both are data files, not code.

**(call) If 10,000 is far off.** The bar and the quality gates never give. The Hindi share gives first: it may fall
to 30% rather than stall the run, after the Hindi queries are broadened (the 1990s, more labels and playlists). The
run continues until 10,000 songs are in or every query list is exhausted, with a progress report to the user each
week; whatever count it reaches is trained on.

### 4.2 Rating

One Return YouTube Dislike lookup per candidate, at most 10,000 a day, results cached forever. A candidate passes when
likes ≥ 100 × max(dislikes, 1) and views ≥ 50,000. At a pass rate near 10–13%, 10,000 passing songs need about
80,000–100,000 lookups, so about 8–10 days. Candidate search runs ahead of rating so the rater never waits.

### 4.3 Download

Passing songs only, audio only, through `ingest/youtube.py` with a new no-cache path (its default caches WAVs under
`~/.music-decoder/yt_cache`, which would keep copies). **(call)** Downloads run **without cookies first**, paced at
no more than 1,000 a day with random gaps. Cookies from a browser are used only through an explicit option naming
the browser and profile, and **only after the user says which browser and account to use** (their main Google
account could be flagged). If YouTube blocks cookie-less downloads, the run stops and asks. Failures are recorded
with a reason and not retried more than twice.

### 4.4 Extract

Per song, reusing the package's modules where they exist:

1. Separate the vocal stem (Demucs; the 4-stem `htdemucs` is enough here).
2. Beats and downbeats (madmom, `dsp/beats`), meter (`dsp/time_signature`), tempo.
3. Key (`key/`), and chords on the accompaniment (`chords/`), one chord per beat, merged back to back.
4. The sung line: a pitch track of the vocal stem turned into notes, one pitch per note, snapped to the sixteenth grid
   of the tracked beats. Ornaments (Bollywood meend and gamak, pop runs) collapse into their main note. The builder
   picks the pitch tracker and note-making method, and must justify the pick with section 5.4's check.
5. Phrase labels. YouTube songs have no human labels, so they are inferred: phrases start after a rest of at least a
   beat or at four-bar boundaries; a phrase is a *restatement* when its figure (`phrase_tokens.figure_hashes`)
   matches an earlier phrase's. The builder may choose a better rule if 5.4's check shows one.
6. Write a compact record per song (`<videoId>.json`, the `Song` fields plus bucket, source stats and gate results),
   and its analysis (contour, beats, key and chord estimates) beside it. Steps 4–5 read only the analysis, so they
   can be re-run over every song without audio.
7. **Delete the audio and stems.**

Estimated at 1–1.5 minutes a song on the M4, so about 10 days for 10,000, running beside the rater.

### 4.5 Quality gates

A song is dropped, with its reason recorded, when any of these holds: not 4/4; tempo drifts more than a set amount;
the sung line covers too few bars; the key is uncertain; it yields fewer than two eight-bar windows of at least 12
notes (`MIN_WINDOW_NOTES`). The builder sets the thresholds from the pilot (5.2) and writes them down. **Dropped songs
do not count toward the 10,000**; the run keeps going until 10,000 songs pass the bar *and* the gates.

### 4.6 Training

- **Picker (arm A):** retrain the phrase model on POP909 plus the new corpus, split 80/10/10 by song, seeded. Same
  architecture first; the builder may grow it within 5M parameters only if validation loss improves. The typicality
  target (median and IQR of S) comes from the **held-out new-corpus songs only**.
- **Writer tables (arm B):** rebuild `tune_stats.json` from POP909 plus the new corpus, by the existing rules of
  `tune_corpus.py`. Arm B uses arm A's picker.
- Both new files sit beside today's and are selected by flags; v8's files stay the default until the verdict.

## 5. Checks and the order of work

### 5.1 Build order

Pipeline first (4.1–4.5), then section 5.4's check, then the pilot (5.2) and 5.3's listening check, then the full
run, then training and the blind round. The user sees results at each of 5.2, 5.3 and 5.5. Because analysis is kept
(4.4.6), a later change to note-making or phrase labels re-runs over every song without downloading again.

### 5.2 Pilot: 500 songs end to end

About half Hindi. Report to the user: the pass rate per bucket, songs processed per day, the gate drop rate and its
reasons, the disk used, and the projected finish date.

### 5.3 The user hears what was extracted

**(call)** Twenty pilot songs (ten Hindi, ten world): the extracted melody rendered on piano, next to the timestamps of the real
song. The user says whether the melodies sound like the songs. If they don't, the full run waits.

### 5.4 Extraction accuracy

Before the full run, measure the note-making method of 4.4 on songs with a known melody: each extracted note compared
to a reference within a sixteenth and a semitone. **(call)** The reference set is 200 sections sampled from the
Hooktheory test split that are linked to YouTube, used **only to measure**: nothing is trained on them, nothing built
from them ships, and their audio is deleted like the rest. The pick is the method with the best note F-measure.
**(call) The bar:** the full run starts only if the picked method reaches note F ≥ 0.5 on that set *and* the user
says at 5.3 that the melodies sound like the songs. Below 0.5, the run stops and the result goes to the user.
Hooktheory is Western pop, so it cannot measure Hindi ornamentation; the ten Hindi songs at 5.3 cover that by ear.

### 5.5 The blind round

The same chords and tempos for every arm. Eight pieces per arm (v8, A, B), fingerstyle, shuffled and unlabelled, rated
out of 10 by the user. The rule of G5 decides. If neither arm wins, nothing changes in `compose` and the corpus stays
on disk for later work.

## 6. Constraints

- Free tools only: yt-dlp, the Return YouTube Dislike API, Demucs, madmom, the package's own modules.
- The user accepted YouTube's terms-of-service risk on 2026-11-15.
- Lookups ≤ 10,000 a day. Downloads are paced to avoid the bot block.
- Disk: no audio kept; the corpus should stay under a few GB.
- Same seed gives the same music, and every guitar guarantee of today's composer holds; only the pick and the tables
  change.
- Licence: POP909 is MIT; the new corpus has no licence terms of its own, but the songs are copyrighted. Training on
  transcriptions of copyrighted songs is legally unsettled; the user knows this and chose this route.

## 7. Decided after the builder check (2026-12-22)

1. **Reference set for 5.4 (call):** 200 Hooktheory test sections, measurement only (5.4). The user may overrule
   this, in which case a small hand-checked set replaces it.
2. **Commit the new picker's weights (call):** yes, as with today's POP909-trained weights; the extracted melodies
   and analysis never leave the Mac.
3. **Which browser and account supply cookies: the user's.** Asked before any cookie is read (4.3).
4. **Known limitation:** the key finder and the picker's typicality target know only major and minor, so modal and
   raga-based Hindi songs are filed under the nearer of the two.

## 8. Left to the builder

Query lists and title filters; the pitch tracker and note-making method (justified by 5.4); gate thresholds (set from
the pilot and written down); the phrase-label rule within 4.4.5; the record format; how stages schedule and resume;
whether the picker grows within 5M parameters; flag names for selecting the new files.
