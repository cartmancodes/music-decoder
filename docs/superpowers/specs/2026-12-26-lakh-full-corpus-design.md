# A larger Lakh corpus: the full file set, each tune once

Date: 2026-12-26. Extends `docs/superpowers/specs/2026-12-24-lakh-midi-corpus-design.md` (the "base spec");
everything there stands unless this document changes it.

## 1. Why

The user asked on 2026-12-26 to train on a larger dataset and to review the result later. The first Lakh
run gave 3,523 melody records from the two named subsets (clean and LMD-matched), against a hope of about
10,000. The dataset's full set (`lmd_full`, 178,561 files, same CC BY 4.0 licence, same download page) holds
124,164 files that are in neither subset. They carry no artist or title, so they cannot be labelled good or
not, but the training choice is "learn from all, aim at good": they can be learned from.

Measured on 2026-12-26 before writing this:

- 4,000 random full-only files through today's converter: 194 kept (4.9%). Failures: no melody track 1,824,
  meter 906, shorter than 60 s 727, unreadable 135, gates 109, unquantised 105. Eight processes handle 88
  files a second.
- Today's corpus repeats tunes. The converter drops a song only when its notes equal a written record's
  exactly. Comparing melodies by their runs of 7 notes (intervals and onset gaps, so key and position do not
  matter), 173 of the 3,523 records share at least half of their runs with another record: covers and other
  sequencings of one tune ("Fun, Fun, Fun" under Busted and under The Beach Boys). Such copies sit on both
  sides of the train and held-out split and count one tune several times.
- The same comparison on two different files of one named song (89 pairs): 81% share at least half of their
  runs, the median shares all of them. Unrelated records share a median of 2%.
- With copies dropped, today's corpus is 3,350 tunes and the sample adds 160 per 4,000 files, less as the
  corpus grows. Expected total: about 7,500 tunes.

## 2. Goals, non-goals, anti-goals

Goals:

- Every full-set file that is in neither subset becomes a catalogue song and goes through the same converter.
- Each tune is in the corpus once: a song whose melody is the same tune as a record already written is not
  written.
- The conversion of about 150,000 files finishes in under an hour on this machine.

Non-goals:

- Reaching 10,000. That needs melody tracks picked without a name, which the user declined on 2026-12-24.
- Titles or labels for full-set songs. They are never looked up.
- Any change to the melody-track rule, the gates, the label rules or the trainer.

Anti-goals:

- A corpus that looks larger only because tunes repeat.
- A result that depends on how many processes ran the conversion.

## 3. Approaches

**A. Full set with the named-track rule, tunes de-duplicated (chosen).** Same certainty about the melody as
today, about 2.2 times the tunes. Cost: the new songs have no label, so the picker's target still rests on
the songs labelled from the named subsets.

**B. Name-free melody picker on the named subsets.** About 3,000 more records with labels, but roughly one
pick in twenty is wrong where it could be checked, and bass lines show up among the picks on unnamed files.
The user declined it for the last round.

**C. Both.** The largest corpus and the least certain one. Not before A has been heard.

## 4. Design

### 4.1 Catalogue: full-set songs

`build_catalogue` adds one row per file `raw/lmd_full/<h>/<md5>.mid` (`<h>` is the md5's first character)
whose md5 is neither the content of a clean file nor a matched file that the base spec's rules give to a
song (a matched file scoring at least 0.6 for a track with a title; this includes files a row leaves out
because it already lists four). `lmd_full/` being absent adds nothing. A file name that is not 32 lower-case
hex characters plus `.mid` is skipped.

The row: `song_id` is `lmf-` plus the first 16 characters of the md5; `artist` is empty; `title` is the base
name, without extension, of the first (in sorted order) of the file's original names in `md5_to_paths.json`,
or empty when it has none; `files` is the one path; `named` is 0; `source` is `lakh-full`.
`md5_to_paths.json` is required when `lmd_full/` is present, as it is for `lmd_matched/`.

The `catalogue` subcommand's summary already counts songs by source; it now shows `lakh-full` too.

### 4.2 Convert: order, identity, same tune, processes

- **Order.** Songs with a named file, then the other clean and matched songs, then full-set songs; each
  group in catalogue order. A tune found both under a name and in the full set stays under its name.
- **Identity.** A record from a full-set song has `identity: none` and `source: lakh-full`. It is trained on
  and never labelled (the label step reads `identity: name` only, unchanged).
- **Same tune.** A melody's figures are the set of its runs of 7 consecutive notes, each run reduced to its
  six pitch intervals and six onset gaps in sixteenths (the package's `figure_hashes` with length 7). The
  converter keeps an index from figure to the first kept record holding it. For a new song it finds the kept
  record that owns the most of the song's figures; when that count is at least half of the smaller of the
  two figure sets, the song is the same tune: no record is written and its outcome is `same-tune`, with
  `same_as` naming the kept record. A song with no figure is never the same tune as anything. The exact
  `duplicate` check of the base spec runs first and stays. At the start of a run the index is rebuilt from
  the records on disk in the order they were written (the `kept` rows of `outcomes.jsonl`), then any record
  without such a row in name order, so a resumed run decides as an uninterrupted one does.
- **Processes.** `convert --jobs N` (default 1) reads and converts files in N worker processes. The main
  process alone compares, writes records and writes outcomes, in the order above, so the records and
  outcomes are the same for every N.

`status` needs no change: it already counts outcomes and identities by value.

### 4.3 Operations

1. `catalogue`, then set the current `songs/`, `outcomes.jsonl`, `catalogue.jsonl` and `convert.log` aside in
   `superseded-run-2/` and run `convert --jobs 8` from nothing, so the same-tune rule applies to every song.
   Song ids of the named subsets do not change, so `labels.jsonl` stays valid.
2. `label`, for any named record without a label.
3. `listen --source lakh-full`: ten random full-set records, sent to the user as individual MP3 files.
4. Train the picker (`--good`, steps doubled until validation stops improving) and build the tune tables on
   POP909 plus the new records. Report the counts, validation and held-out bits, the surprise target and its
   windows.
5. A new blind round (v8, arm A, arm B; 24 clips), sent as individual MP3 files. It replaces the round of
   2026-12-24, of which six clips were scored.

### 4.4 What is left to the builder

Where the figure index lives (a small module under `corpus/` is expected), how workers hand a converted song
back, and the test fixtures.

## 5. Known limits

- The share of one half is a measured compromise: it misses about one in five second files of a named song,
  and two different, very repetitive melodies can cross it. Dropped songs are listed with `same_as`, so the
  rule can be audited.
- Full-set files are more often not songs (studies, classical pieces, fragments); the named-track rule and
  the 60 s minimum filter most of them, and the listening sample checks the rest.
- The good label rests on the 2,389 named records as before; adding unlabelled songs does not add good songs.
