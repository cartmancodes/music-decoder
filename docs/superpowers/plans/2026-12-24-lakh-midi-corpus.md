# Lakh MIDI Corpus Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn Lakh MIDI files into `Song` records, label each song good or not by the YouTube bar, and let the picker train on all of them while aiming at the good ones.

**Architecture:** A catalogue joins the two Lakh subsets by artist and title. Each MIDI file is put into the `Analysis` structure of the YouTube route and goes through the existing `extract`, `label_phrases` and `check`, so there is one extraction path. Labels come from a YouTube search plus Return YouTube Dislike votes. The trainer gets a set of good song names as its aim and a split that holds out half of them.

**Tech Stack:** Python 3.11, pretty_midi, numpy, yt-dlp (search only), requests, the package's `corpus` and `compose` modules, pytest, ruff, mypy (strict).

**Spec:** `docs/superpowers/specs/2026-12-24-lakh-midi-corpus-design.md`

## Global Constraints

- Good-song bar: likes ≥ 100 × max(dislikes, 1) and views ≥ 50,000 (`corpus.rating.passes`). Do not redefine it.
- Vote lookups ≤ 10,000 per UTC day. No audio is downloaded anywhere in this plan.
- Compose defaults do not change; the same seed gives the same music. Nothing is written under `src/music_decoder/compose/data/`.
- No MIDI file, song record or label is committed. Tests build their own tiny MIDI files in `tmp_path` and never touch the network or `~/.music-decoder`.
- MIDI files are untrusted input: parse only; a file that fails is one failed file.
- Data root default: `~/.music-decoder/datasets/lakh`. Exit codes of the script: 0 done, 1 locked or bad usage, 3 YouTube refused the client (`BotBlocked`), 4 the votes service is down.
- Tests: `PYTHONPATH=src ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests/unit -n 8` (the venv is the main checkout's, `../../.venv` from this worktree). `ruff check`, `ruff format --check` and strict `mypy` stay clean on `src`, `tests`, `scripts`.
- Commit messages follow the repo's conventional style.

## Review Focus

1. A corrupt, huge or odd MIDI file (bad header, 40 MB, zero notes) fails as one file with reason `unreadable`; `convert` goes on. Test in Task 2 and Task 4.
2. Legato overlaps and very short notes in the melody track must not lose notes on the way through `extract`. Test in Task 2.
3. A `label` run stopped at any point loses no lookup from the daily count and labels no song twice. Test in Task 3.
4. `--good` naming zero songs of the training set, or leaving a mode under 30 aimed windows, is an error with a clear message, never a silent fall-back. Test in Task 5.
5. One song present in both Lakh subsets, or spelled with a bracketed suffix (`Title (Live)`), is one catalogue row. Test in Task 1.

---

### Task 1: Catalogue

**Files:**
- Create: `src/music_decoder/corpus/lakh.py`
- Test: `tests/unit/test_corpus_lakh.py`

**Interfaces:**
- Produces:
  - `DEFAULT_ROOT: Path` (`~/.music-decoder/datasets/lakh`), `MIN_MATCH_SCORE = 0.6`, `MAX_FILES = 4`.
  - `@dataclass(frozen=True) class Layout` with `root, raw, catalogue, songs, labels, lookups, outcomes, models, lock: Path`; `def layout(root: Path) -> Layout` (`raw/`, `catalogue.jsonl`, `songs/`, `labels.jsonl`, `lookups.json`, `outcomes.jsonl`, `models/`, `.lock`).
  - `def norm(text: str) -> str`: lower case; text in `(...)` or `[...]` removed; every run outside `a-z0-9` becomes one space; trimmed.
  - `def song_id(artist: str, title: str) -> str`: `"lmd-" + sha1(f"{norm(artist)}|{norm(title)}".encode()).hexdigest()[:12]`.
  - `@dataclass(frozen=True) class Entry`: `song_id: str`, `artist: str`, `title: str`, `files: tuple[str, ...]` (paths relative to `raw`, at most `MAX_FILES`), `source: str` (`"lakh-clean"` when it has a clean-subset file, else `"lakh-matched"`).
  - `def build_catalogue(raw: Path) -> list[Entry]` (sorted by `song_id`); `def write_catalogue(entries: Sequence[Entry], path: Path) -> None`; `def read_catalogue(path: Path) -> list[Entry]` (JSON lines).
- Sources under `raw` (either may be absent; absent means no rows from it):
  - `clean_midi/<Artist>/<Title>[.<digits>].mid`.
  - `match_scores.json` (`{track_id: {md5: score}}`), `unique_tracks.txt` (`track<SEP>song<SEP>artist<SEP>title`, read as UTF-8 with errors replaced), files at `lmd_matched/<T[2]>/<T[3]>/<T[4]>/<track_id>/<md5>.mid`; keep scores ≥ `MIN_MATCH_SCORE`, best first; skip files that are not on disk.

- [ ] **Step 1: Write the failing tests**
  - `norm("The Beatles – Hey Jude (Live) [2009]") == "the beatles hey jude"`.
  - `song_id` equals the SHA-1 formula above and ignores case and brackets.
  - Clean subset: `A/Song.mid`, `A/Song.1.mid`, `A/Other.mid` give two entries; `Song` has both files, plain name first.
  - Matched: a track with scores 0.9, 0.7, 0.5 gives its files in the order 0.9, 0.7 and drops 0.5; a file missing from disk is skipped; a track with no file left gives no entry.
  - Join: the same normalised artist and title in both sources gives one entry, clean files first, source `lakh-clean`, at most 4 files.
  - A title that normalises to empty gives no entry. `write_catalogue` then `read_catalogue` round-trips.
- [ ] **Step 2: Run them; they fail on the missing module.**
- [ ] **Step 3: Implement `lakh.py`.**
- [ ] **Step 4: Tests pass; ruff and mypy clean.**
- [ ] **Step 5: Commit** — `feat(corpus): catalogue of Lakh MIDI songs`

### Task 2: From a MIDI file to a song

**Files:**
- Create: `src/music_decoder/corpus/midi_song.py`
- Test: `tests/unit/test_corpus_midi_song.py`

**Interfaces:**
- Consumes: `corpus.analysis.Analysis`, `corpus.extract.extract`, `corpus.phrases.label_phrases`, `corpus.gates.check / DEFAULT_GATES / GateConfig`, `music_decoder.key.estimate_key`, `chords.templates.all_templates` and its label helpers, `types.ChordSegment` as the audio route uses them (`corpus/analysis.py` shows how chord segments become `Analysis.chords` rows).
- Produces:
  - `class MidiRejected(MusicDecoderError)` with `.reason: str`. Reasons: `unreadable`, `short`, `meter`, `no-melody-track`, `unquantised`, `gates:<gate reasons joined by "+">`.
  - Constants: `MELODY_NAME = re.compile(r"melod|vocal|voice|vox|lead|sing|chant", re.I)`, `MIN_NOTES = 30`, `MIN_MONOPHONY = 0.9`, `OVERLAP_S = 0.03`, `MIN_SECONDS = 60.0`, `MIN_LYRICS = 30`, `LYRIC_HIT = 0.8`, `LYRIC_WINDOW_S = 0.05`, `MIN_ON_GRID = 0.8`, `MAX_BYTES = 5_000_000`.
  - `def monophony(notes: Sequence[pretty_midi.Note]) -> float` (spec 4.2 step 2; 1.0 for fewer than two notes).
  - `def pick_melody(pm: pretty_midi.PrettyMIDI) -> tuple[pretty_midi.Instrument, Literal["name", "lyrics"]]`, raising `MidiRejected("no-melody-track")`.
  - `def analysis_from_midi(pm: pretty_midi.PrettyMIDI, melody: pretty_midi.Instrument, song_id: str) -> Analysis`: beats `pm.get_beats()`, downbeats `pm.get_downbeats()`, `meter=4`, `tempo_bpm` from the median beat gap, `bp_notes` rows `(start, end, pitch, 1.0)` of the cleaned melody (spec 4.2 step 3), empty contour fields, key and chords per spec 4.2 steps 5 and 6, `video_id=song_id`, `duration_s=pm.get_end_time()`.
  - `def midi_to_song(path: Path, song_id: str, gates: GateConfig = DEFAULT_GATES) -> tuple[Song, dict[str, Any]]`: the song (named `song_id`, phrases labelled) and `{"melody_signal", "melody_track"}`; raises `MidiRejected`. A file over `MAX_BYTES`, or any exception from `pretty_midi`, is `unreadable`.

- [ ] **Step 1: Write the failing tests.** A helper builds a MIDI in `tmp_path` with `pretty_midi`: 120 bpm, 4/4, 40 bars; a track named `Melody` playing eighth notes of a C major line in the range 60–72; a piano track playing C, G, Am, F triads, one chord per half bar, below the melody.
  - The helper file converts: name is the `song_id`; tempo 120; every melody onset is an even sixteenth and their count equals the notes written; key C major; the chord at bar 0 has pitch classes `{0, 4, 7}`; `melody_signal == "name"`.
  - Legato: each melody note written 40% longer than its slot still gives every note (no note lost to overlap).
  - Staccato: each melody note 20 ms long still gives every note, each one sixteenth long.
  - A time-signature change to 3/4 → `meter`. A 30-second file → `short`.
  - No track name and no lyrics → `no-melody-track`; a `Melody` track playing triads (monophony under 0.9) → `no-melody-track`.
  - Unnamed tracks plus 40 lyric events on the melody's onsets → converts with `melody_signal == "lyrics"`.
  - Melody onsets jittered by ±40% of a sixteenth → `unquantised`.
  - A file of random bytes and a file padded past `MAX_BYTES` → `unreadable`.
  - A melody two octaves too low (outside the gates' 45–84) → reason starts with `gates:`.
- [ ] **Step 2: Run them; they fail on the missing module.**
- [ ] **Step 3: Implement `midi_song.py`.** Quantisation is checked against the file's own grid (four sixteenths per beat from `pm.get_beats()`), before `extract`.
- [ ] **Step 4: Tests pass; ruff and mypy clean.** If `extract` loses or moves exact notes in a way the tests show and the clean-up of spec 4.2 step 3 cannot prevent, stop and report it instead of changing `extract`.
- [ ] **Step 5: Commit** — `feat(corpus): song records from MIDI files`

### Task 3: Labels

**Files:**
- Create: `src/music_decoder/corpus/labels.py`
- Test: `tests/unit/test_corpus_labels.py`

**Interfaces:**
- Consumes: `lakh.Entry`, `lakh.Layout`, `lakh.norm`; `corpus.candidates.ytdlp_flat_search(query, n) -> list[dict]` (keys `id`, `title`, `channel`, `duration`); `corpus.rating.fetch_votes(video_id, *, session) -> Votes | None`, `rating.passes`, `rating.RateLimited`, `rating.new_session`; `ingest.youtube.BotBlocked`.
- Produces:
  - `DAILY_CAP = 10_000`, `RESULTS = 5`, `MAX_UPLOADS = 3`, `GAP_S = 1.0`, `RETRY_S = (30.0, 60.0, 120.0)`.
  - `class VotesDown(MusicDecoderError)`.
  - `Label = Literal["good", "not-good", "unknown"]`.
  - `def title_matches(song_title: str, upload_title: str) -> bool`: every word of `norm(song_title)` longer than 2 characters is a word of `norm(upload_title)`; a song title with no such word never matches.
  - `def label_song(entry: Entry, *, search: Search, votes: VotesFn, today: str) -> dict[str, Any]`: the row of spec 4.3 (`song_id`, `label`, `videos`, `date`); calls `votes` once per kept upload.
  - `def read_labels(path: Path) -> dict[str, Label]` (later rows win; a missing file is empty).
  - `def lookups_used(path: Path, today: str) -> int`; the count in `lookups.json` grows by one, on disk, after every `votes` call.
  - `@dataclass(frozen=True) class LabelReport`: `labelled: int`, `good: int`, `stopped_for: Literal["cap", "limit"] | None`.
  - `def run_labels(entries: Sequence[Entry], lay: Layout, *, limit: int | None = None, search: Search = ytdlp_flat_search, votes: VotesFn | None = None, sleep: Callable[[float], None] = time.sleep, today: Callable[[], str] = utc_today) -> LabelReport`: skips labelled songs; before a song, stops with `"cap"` when fewer than `MAX_UPLOADS` lookups remain today; appends each row at once; sleeps `GAP_S` between requests; `BotBlocked` from the search propagates; a search failing otherwise skips the song unlabelled; `RateLimited` or `requests.RequestException` from `votes` is retried after each of `RETRY_S`, then raises `VotesDown` with the song unlabelled.

- [ ] **Step 1: Write the failing tests** (fake `search`, `votes`, `sleep`, `today`):
  - `title_matches("Hey Jude", "The Beatles - Hey Jude (Remastered 2015)")` is true; `("Hey Jude", "Hey Joe")` false; `("Go", "Go")` false.
  - Five results of which four match: only three get a votes call.
  - Labels: one upload passing → `good`; rated and none passing → `not-good`; no title match → `unknown` with no votes call; all votes `None` → `unknown`.
  - `run_labels` appends one row per song and skips them on a second run (no search calls the second time).
  - Cap: with 9,998 lookups already counted today, the run stops with `"cap"` before searching; a new day starts from zero.
  - A run interrupted by an exception raised from the third `votes` call leaves two more lookups counted on disk and no row for that song; the next run labels it.
  - `BotBlocked` from the search propagates and leaves the song unlabelled; a `YouTubeError` skips to the next song.
  - `votes` raising `RateLimited` three times then answering: the label is written and `sleep` saw 30, 60, 120; raising four times: `VotesDown`, no row.
- [ ] **Step 2: Run them; they fail on the missing module.**
- [ ] **Step 3: Implement `labels.py`.**
- [ ] **Step 4: Tests pass; ruff and mypy clean.**
- [ ] **Step 5: Commit** — `feat(corpus): good-song labels for catalogue songs`

### Task 4: Command line

**Files:**
- Create: `scripts/lakh_corpus.py`
- Test: `tests/unit/test_lakh_corpus_script.py`

**Interfaces:**
- Consumes: Task 1 (`layout`, `build_catalogue`, `write_catalogue`, `read_catalogue`, `Entry`), Task 2 (`midi_to_song`, `MidiRejected`), Task 3 (`run_labels`, `read_labels`, `lookups_used`, `VotesDown`), `corpus.record.write_record / song_from_dict`, the lock pattern of `scripts/youtube_corpus.py` (`_lock`).
- Produces: `def main(argv: Sequence[str] | None = None) -> int` with subcommands (all take `--root`, default `lakh.DEFAULT_ROOT`):
  - `catalogue`: writes `catalogue.jsonl`, prints songs by source.
  - `convert [--limit N]`: for each catalogue song without a row in `outcomes.jsonl`, tries its files in order; the first that converts is written with `write_record(lay.songs / f"{song_id}.json", song, extra)`, where `extra` adds `source`, `artist`, `title`, `midi` (the relative path) and `method: "midi"` to Task 2's fields; appends `{song_id, outcome, file}` with outcome `kept` or the last file's reason (`missing` when no file exists). Prints kept and failures by reason.
  - `label [--limit N]`: `run_labels` over catalogue songs that have a record. `BotBlocked` → message and exit 3; `VotesDown` → message and exit 4.
  - `status`: catalogue songs, records, outcomes by reason, labels by value, lookups used today.
  - `listen --n N --out DIR [--seed S]`: for `N` random records, 16 bars from the first capital-letter phrase as solo piano WAV (as `youtube_corpus.listen` renders), plus `index.md` listing file, artist and title.
  - `convert` and `label` hold the lock (`.lock`); a second run exits 1 with a message.

- [ ] **Step 1: Write the failing tests** (a tiny `raw/` in `tmp_path`, built with Task 2's kind of MIDI helper; `run_labels` and the WAV renderer patched):
  - `catalogue` then `convert` writes one record per good file, and `outcomes.jsonl` holds `kept` rows and a `no-melody-track` row; a random-bytes file gives `unreadable` and the run continues.
  - A song whose first file fails and second converts is `kept` with the second file.
  - A second `convert` converts nothing; `--limit 1` handles one song.
  - `label` passes only songs with records to `run_labels`; `BotBlocked` → 3; `VotesDown` → 4.
  - `status` prints the counts for that folder.
  - `listen --n 1` writes one WAV name and an `index.md` with the artist and title (renderer patched).
  - With the lock held, `convert` exits 1.
- [ ] **Step 2: Run them; they fail on the missing script.**
- [ ] **Step 3: Implement the script.**
- [ ] **Step 4: Tests pass; ruff and mypy clean.**
- [ ] **Step 5: Commit** — `feat(scripts): Lakh corpus command line`

### Task 5: Training options

**Files:**
- Modify: `src/music_decoder/compose/phrase_train.py`, `scripts/train_phrase_model.py`, `scripts/build_tune_stats.py`
- Test: `tests/unit/test_compose_phrase_train.py`

**Interfaces:**
- Consumes: `corpus.labels.read_labels`, `corpus.record.read_records`.
- Produces:
  - `def split_aimed(names: Sequence[str], aim: Callable[[str], bool], seed: int) -> dict[str, list[str]]`: aimed names, in a seeded order, first half (rounded down) to `train`, the rest to `heldout`; the other names through today's `split`; the parts joined.
  - `build_songs(..., aim=..., require_aim: bool = False)`: with an aim it uses `split_aimed`; with `require_aim` it raises `PhraseModelError` naming the modes that fell back (fewer than `MIN_AIMED_WINDOWS` aimed windows) and writes nothing. With `aim=None` every number is as today.
  - `scripts/train_phrase_model.py`: `--songs SONGS_DIR` (alias `--youtube`), `--good LABELS_JSONL`, `--source-line TEXT`, `--licence TEXT`. With `--good`: the aim is membership in the names labelled `good`, `require_aim=True`, and an error when no song of `--songs` is labelled good. Without `--good`: today's aim (the `yt-` prefix). `--source-line` and `--licence` replace the YouTube defaults.
  - `scripts/build_tune_stats.py`: `--songs SONGS_DIR` (alias `--youtube`), `--source-line TEXT`.
  - The guards that refuse the shipped output paths stay.

- [ ] **Step 1: Write the failing tests**
  - `split_aimed` on 100 names with 10 aimed: 5 aimed in `train`, 5 in `heldout`, none in `valid`; the 90 others split 72/9/9; the same seed gives the same parts; no name is in two parts.
  - `build_songs` with `aim=None` gives the same split and surprise numbers as before this task (the existing tests still pass unchanged).
  - `require_aim=True` on a set whose aimed songs give under 30 windows in a mode raises `PhraseModelError` naming the mode, and no file is written.
  - The trainer script: `--good` with a labels file naming none of the songs errors with a clear message (the training call is stubbed to raise, as the existing guard test does); `--good` passes an aim that accepts exactly the good names and `require_aim=True`; `--youtube` still parses as `--songs`; `--source-line` and `--licence` reach `build_songs`.
  - The tables script: `--source-line` reaches `meta.sources`.
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: `tests/unit/test_compose_phrase_train.py`, `test_compose_phrase_model.py` and `test_compose_tune_stats.py` pass; the full unit suite passes; ruff and mypy clean.**
- [ ] **Step 5: Commit** — `feat(compose): aim the picker at labelled songs`

---

## Operations (run by the controller after Task 5; not subagent tasks)

Each step records its numbers in `docs/reports/2026-12-lakh-midi-corpus.md` (committed; numbers only).

- **M1 Convert.** `raw/` holds `clean_midi/`, `lmd_matched/`, `match_scores.json`, `unique_tracks.txt`, `md5_to_paths.json`. Run `catalogue`, then `convert`. Report records, failures by reason, and the share of 8-bar windows with no onset on an odd sixteenth. Stop and report if fewer than 5,000 records.
- **M2 Listening sample.** `listen --n 10`; send the clips and the index to the user. Does not block M3.
- **M3 Label.** `label` once a day until every record with `identity: name` is labelled. Report labels by value.
- **M4 Train.** Arm A: `train_phrase_model.py POP909 --songs <root>/songs --good <root>/labels.jsonl --source-line "Lakh MIDI Dataset v0.1 (Colin Raffel, 2016), <n> songs" --licence "POP909: MIT; Lakh MIDI Dataset: CC BY 4.0" --out <root>/models/phrase_model_v9.npz`, steps raised until validation bits stop improving. Arm B: `build_tune_stats.py --pop909 … --songs <root>/songs --source-line "Lakh MIDI Dataset v0.1 (Colin Raffel, 2016), CC BY 4.0, <n> songs" --out <root>/models/tune_stats_v9.json`. If the trainer refuses for lack of aimed windows, stop and report.
- **M5 Blind round (the user).** `blind_round.py` with the two Lakh model paths given explicitly; send the 24 clips and `ratings.md` (not `key.json`); apply the 1.0-point rule. A winning arm's files are copied into `compose/data/` in a follow-up change.
