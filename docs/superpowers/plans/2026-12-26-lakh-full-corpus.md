# Larger Lakh Corpus Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the Lakh full set's unnamed files to the catalogue, keep each tune once, and let the conversion run in several processes.

**Architecture:** `corpus/lakh.py` gains full-set rows. A new `corpus/same_tune.py` holds the figure index that decides "same tune". `corpus/midi_song.py` gains a picklable "first file that converts" function so `scripts/lakh_corpus.py convert` can hand files to worker processes while the main process alone compares and writes.

**Tech Stack:** Python 3.11, numpy, pretty_midi, pytest, `concurrent.futures.ProcessPoolExecutor`.

**Spec:** `docs/superpowers/specs/2026-12-26-lakh-full-corpus-design.md` (extends `docs/superpowers/specs/2026-12-24-lakh-midi-corpus-design.md`).

## Global Constraints

- Run from the worktree root. Tests: `PYTHONPATH=src ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests/unit -n 8`. Lint: `../../.venv/bin/python -m ruff check src tests scripts` and `../../.venv/bin/python -m ruff format --check src tests scripts`. Types: `../../.venv/bin/python -m mypy --strict src` and `MYPYPATH=src ../../.venv/bin/python -m mypy --strict scripts/lakh_corpus.py`. All clean before each commit.
- No test touches the network or the real dataset under `~/.music-decoder`.
- Full-set row: `song_id` = `lmf-` + first 16 characters of the md5; `artist` = `""`; `named` = 0; `source` = `lakh-full`; `files` = (`lmd_full/<first md5 character>/<md5>.mid`,).
- Same tune: figure length 7, share 0.5 of the smaller figure set, outcome `same-tune` with `same_as`.
- Record identity values: `name`, `score`, `none` (full-set).
- Records and outcomes are identical for every `--jobs` value.
- Existing behaviour and tests of the named subsets stay as they are unless a step says otherwise.
- Commit messages follow the repo's style (`feat(corpus): …`) and end with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.

## Review Focus

1. A full-set file that is also a clean file's content or a matched file given to a song must not get a row; a matched file scoring under 0.6 must get one. Tests in Task 1.
2. A song with fewer than 7 notes has no figure: it is kept, never `same-tune`, and never makes another song `same-tune`. Tests in Task 2.
3. A rerun of `convert` after records exist: the index is rebuilt from disk, so a copy of an earlier record is still `same-tune`. Test in Task 2.
4. `--jobs 2` gives the same records and outcome rows, in the same order, as `--jobs 1`, including a song whose first file fails and second converts. Test in Task 3.
5. An unexpected exception inside a worker is recorded as `error:<ExceptionName>` for that song and the run goes on. Test in Task 3.

---

### Task 1: Full-set rows in the catalogue

**Files:**
- Modify: `src/music_decoder/corpus/lakh.py`
- Modify: `scripts/lakh_corpus.py` (module docstring and the `catalogue` help text only)
- Test: `tests/unit/test_corpus_lakh.py`

**Interfaces:**
- Consumes: `_clean_rows`, `_matched_rows`, `_original_names`, `Entry`, `build_catalogue` as they are.
- Produces: `FULL_PREFIX = "lmf-"`; `full_song_id(md5: str) -> str`; `build_catalogue(raw)` also returns full-set entries (`source == "lakh-full"`); entries stay sorted by `song_id`.

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_corpus_lakh.py`, with the file's existing helpers (`_touch`, `_md5`, `_matched`):

  - `test_full_song_id`: `full_song_id("0123456789abcdef0123456789abcdef") == "lmf-0123456789abcdef"`.
  - `test_a_full_file_in_no_subset_gets_a_row`: `raw/lmd_full/a/<md5>.mid` with `md5_to_paths.json` `{md5: ["z/Song B.mid", "A/song a.MID"]}` gives one entry: `song_id == full_song_id(md5)`, `artist == ""`, `title == "song a"` (base name without extension of the first name in sorted order), `files == (f"lmd_full/{md5[0]}/{md5}.mid",)`, `named == 0`, `source == "lakh-full"`.
  - `test_a_full_file_without_original_names_has_an_empty_title`.
  - `test_a_full_copy_of_a_clean_file_gets_no_row`: the full file's name is the md5 of a clean file's bytes.
  - `test_a_full_copy_of_a_matched_file_given_to_a_song_gets_no_row`, including a song with five matched files where the fifth is not listed in its row: still no full row for it.
  - `test_a_full_copy_of_a_matched_file_scoring_under_the_minimum_gets_a_row`.
  - `test_odd_full_file_names_are_skipped`: `lmd_full/a/notes.txt`, `lmd_full/a/ABC.mid`, an upper-case md5 name.
  - `test_lmd_full_without_md5_to_paths_is_an_error`: `CatalogueError` naming the missing file.
  - `test_catalogue_round_trip` extended (or a new test) so a full-set entry survives `write_catalogue` / `read_catalogue`.

- [ ] **Step 2: Run them; expect failures** (`full_song_id` missing, no full rows).

  Run: `PYTHONPATH=src ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests/unit/test_corpus_lakh.py`

- [ ] **Step 3: Implement.** `full_song_id`; a `_full_entries(raw, taken: set[str]) -> list[Entry]` that walks `raw/lmd_full/*/*.mid`, skips names failing `_MD5` plus `.mid`, skips md5s in `taken`; `build_catalogue` passes `taken` = clean content md5s plus every md5 `_matched_rows` assigned (expose that set from `_matched_rows` or compute it beside it, without changing which files rows list). `_original_names` is read once for both `lmd_matched/` and `lmd_full/` and stays an error when either folder is present without the file. Update the module docstring: three sources, and what a full-set row holds.

- [ ] **Step 4: Run the file's tests, then the whole suite, lint and types** (Global Constraints). Expected: all pass.

- [ ] **Step 5: Update `scripts/lakh_corpus.py`'s docstring and `catalogue` help** to name the full set, then commit: `feat(corpus): full-set songs in the Lakh catalogue`.

---

### Task 2: One record per tune

**Files:**
- Create: `src/music_decoder/corpus/same_tune.py`
- Modify: `scripts/lakh_corpus.py` (`_convert_song`, `convert`, docstring, help)
- Test: `tests/unit/test_corpus_same_tune.py` (new), `tests/unit/test_lakh_corpus_script.py`

**Interfaces:**
- Consumes: `music_decoder.compose.phrase_tokens.figure_hashes(onsets, pitches, length)`; `Song.notes` (`onset`, `pitch`); Task 1's `source == "lakh-full"` entries.
- Produces, in `same_tune.py`:

  ```python
  FIGURE_LENGTH = 7
  MIN_SHARE = 0.5

  def figures(song: Song) -> frozenset[int]: ...

  class TuneIndex:
      def match(self, song: Song) -> str | None:
          """Name of the kept song this one is the same tune as, else None."""
      def add(self, name: str, song: Song) -> None:
          """Record a kept song; a figure already owned keeps its first owner."""
  ```

  `match`: among kept songs, the one owning the most of the song's figures (ties: the smaller name); the same tune when that count ≥ `MIN_SHARE` × min(size of the song's figure set, size of that kept song's figure set). No figures: `None`.

- Produces, in the script: outcome rows `{"song_id", "outcome": "same-tune", "file", "same_as": <kept song_id>}`; records of `lakh-full` entries with `identity: "none"`; convert order named, then other non-full, then full.

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_corpus_same_tune.py`. Build `Song` objects with the helper the existing corpus tests use for hand-made songs (see `tests/unit/test_corpus_listen.py`); melodies as (onset, pitch) lists:

  - `test_constants`: `FIGURE_LENGTH == 7`, `MIN_SHARE == 0.5`.
  - `test_figures_ignore_key_and_position`: a 20-note melody, the same transposed by 5 semitones and shifted by 32 sixteenths: equal figure sets, each of size ≤ 14.
  - `test_a_song_under_seven_notes_has_no_figures_and_matches_nothing`: `figures` is empty; `match` is `None` both for it against an index holding songs, and for any song against an index holding only it.
  - `test_a_transposed_copy_matches`: `add("a", song)`; `match(transposed)` == `"a"`.
  - `test_half_of_the_smaller_set_is_enough_and_less_is_not`: construct a song sharing exactly half of its figures with a kept one (match) and one sharing one figure fewer (no match). Make the two songs different sizes so "smaller set" is exercised from both sides.
  - `test_the_kept_song_owning_most_figures_wins`: two kept songs; the candidate shares more with the second.
  - `test_unrelated_melodies_do_not_match`.

- [ ] **Step 2: Run; expect import failure.**

- [ ] **Step 3: Implement `same_tune.py`.** `figures` is `frozenset(figure_hashes(onsets, pitches, FIGURE_LENGTH).tolist())`. `TuneIndex` holds `dict[int, str]` (figure → first owner) and `dict[str, int]` (name → figure count).

- [ ] **Step 4: Write the failing script tests** in `tests/unit/test_lakh_corpus_script.py`, reusing `_write_midi`, `_raw`, `_outcomes`, `_run`. Add a keyword to `_write_midi` (for example `transpose: int = 0`, and a second melody shape) so tests can write the same tune in another key and a different tune:

  - `test_a_transposed_copy_is_the_same_tune`: two clean songs, the second file the first tune 3 semitones up: one record; the second song's outcome row is `same-tune` with `same_as` the first song's id and `file` its path.
  - `test_same_tune_survives_a_rerun`: convert one song; add a second catalogue row with the transposed copy; convert again: `same-tune` (index rebuilt from the records on disk).
  - `test_full_songs_convert_last_with_identity_none`: a catalogue (written with `write_catalogue`) holding a `lakh-full` entry that sorts before a `lakh-matched` entry with `named == 0` and a clean entry; the outcome rows come in the order clean, matched, full; the full record's extra has `identity == "none"` and `source == "lakh-full"`.
  - `test_a_named_song_keeps_the_tune_over_a_full_copy`: the full-set copy is `same-tune`, the named record is written.
  - `test_label_skips_records_with_identity_none`: extend `test_label_passes_only_songs_whose_record_is_named` or add a case with `_set_identity(..., "none")`.
  - `test_status_counts_same_tune_and_identity_none`.

- [ ] **Step 5: Run; expect failures.**

- [ ] **Step 6: Implement in the script.** `convert` builds a `TuneIndex` beside `written`, from the records on disk in name order. `_convert_song` (or its caller): after the exact `duplicate` check, `index.match(song)`; on a match return outcome `same-tune` and the kept name, which the outcome row carries as `same_as`; else write the record and `index.add`. `identity` is `"none"` when `entry.source == "lakh-full"`, else as today. Order: `named > 0`, then `named == 0 and source != "lakh-full"`, then `lakh-full`. Update the docstring and the `convert` help.

- [ ] **Step 7: Run the two test files, then the whole suite, lint and types.** Expected: all pass.

- [ ] **Step 8: Commit:** `feat(corpus): one record per tune in the Lakh conversion`.

---

### Task 3: Conversion in several processes

**Files:**
- Modify: `src/music_decoder/corpus/midi_song.py`
- Modify: `scripts/lakh_corpus.py` (`convert`, `_parser`, `_command`, docstring)
- Test: `tests/unit/test_corpus_midi_song.py`, `tests/unit/test_lakh_corpus_script.py`

**Interfaces:**
- Consumes: Task 2's `convert` flow (duplicate check, `TuneIndex`, order).
- Produces, in `midi_song.py`:

  ```python
  @dataclass(frozen=True)
  class FirstSong:
      outcome: str          # "converted", or the last file's reason: "missing",
                            # a MidiRejected reason, or "error:<ExceptionName>"
      file: str | None      # the file the outcome is about (None when files is empty)
      index: int            # position of that file in files; -1 when files is empty
      song: Song | None     # set when converted
      facts: dict[str, Any] # midi_to_song's facts when converted, else {}

  def first_song(raw: Path, song_id: str, files: Sequence[str]) -> FirstSong:
      """Try the files in order; the first that converts, else the last one's reason."""
  ```

  `first_song` never raises for a bad file: it holds the try/except that `_convert_song` has today, and calls `midi_to_song` through the module's global name so tests can replace it.
- Produces, in the script: `convert --jobs N` (default 1, `N < 1` is an argparse error). With `N == 1` no pool is created and `first_song` runs in the main process. With `N > 1` a `ProcessPoolExecutor(N)` maps `first_song` over the songs in order (`executor.map`, a chunk size that keeps memory flat, for example 16); the main process consumes results in order and does the duplicate check, the same-tune check, the record write and the outcome row exactly as with one job.

- [ ] **Step 1: Write the failing tests.**

  In `tests/unit/test_corpus_midi_song.py`:
  - `test_first_song_returns_the_first_file_that_converts`: files `[missing, bad, good, good2]` gives `outcome == "converted"`, `index == 2`, `file` the third path, a `Song` named after `song_id`, non-empty `facts`.
  - `test_first_song_reports_the_last_reason`: `[missing, no-melody file]` gives the second file's `MidiRejected` reason, `song is None`, `facts == {}`, `index == 1`.
  - `test_first_song_with_no_files`: `outcome == "missing"`, `file is None`, `index == -1`.
  - `test_first_song_records_an_unexpected_error`: `midi_to_song` replaced by one raising `ValueError`: `outcome == "error:ValueError"`.
  - `test_first_song_result_pickles`: `pickle.loads(pickle.dumps(result))` equals the result for a converted song.

  In `tests/unit/test_lakh_corpus_script.py`:
  - `test_two_jobs_give_the_same_records_and_outcomes_as_one`: build one raw tree with at least six songs covering: converts on the first file, first file fails and second converts, no file converts, an exact duplicate, a transposed copy, a full-set song. Convert it into two roots, with `--jobs 1` and `--jobs 2`; the `outcomes.jsonl` files are byte-equal and the `songs/` folders hold the same file names with equal contents.
  - `test_jobs_below_one_is_refused`: `--jobs 0` exits with argparse's error (`SystemExit` code 2).
  - Keep `test_an_unexpected_error_is_recorded_and_the_run_goes_on` passing unchanged (it runs with one job).

- [ ] **Step 2: Run; expect failures.**

- [ ] **Step 3: Implement `FirstSong` and `first_song`** in `midi_song.py`; move the per-file loop out of the script's `_convert_song`, which now takes a `FirstSong` and does only the comparing and writing.

- [ ] **Step 4: Implement `--jobs`** in the script; update the docstring (usage line, one sentence on `--jobs`) and help. Progress lines stay as they are.

- [ ] **Step 5: Run the two test files, then the whole suite, lint and types.** Expected: all pass.

- [ ] **Step 6: Commit:** `feat(corpus): Lakh conversion in several processes`.

---

## Operations (after the code is reviewed; run by the controller, not a task)

1. `catalogue`; move `songs/`, `outcomes.jsonl`, `catalogue.jsonl` (the old one) and `convert.log` to `superseded-run-2/`; `convert --jobs 8`.
2. `label` for named records without a label.
3. `listen --n 10` on full-set records; send the MP3s one by one.
4. Tune tables and picker (`--good`), steps doubled until validation stops improving.
5. Blind round, 24 clips, sent as individual MP3 files; report in `docs/reports/2026-12-lakh-full-corpus.md`.
