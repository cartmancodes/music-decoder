# Older-Code Pass Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Delete code nothing calls, make each repeated piece of logic exist once, describe the pop-rap beat by one table and correct stale comments, with no change in behaviour.

**Architecture:** Seven tasks by area, so no two touch the same files: two deletion tasks, three merge tasks, the beat table, and comments. Every change is pinned by recorded outputs (`scripts/refactor_digests.py`) and the unit suite; every merge by a test written first.

**Tech Stack:** Python 3.11, numpy, torch, click; ruff, mypy, pytest. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-30-older-code-pass-design.md`

## Global Constraints

- Work in `.worktrees/older-code-pass` on branch `refactor/older-code-pass`. Commands run from the worktree root with `export PYTHONPATH=src`; Python is `../../.venv/bin/python`, also `../../.venv/bin/ruff` and `../../.venv/bin/mypy`.
- **No behaviour change.** The same seed gives the same music, the same take the same audio, every command the same text. Every error message, number and order of operations is kept exactly.
- **Gates at the end of every task**, all four green before the task's last commit:
  1. `../../.venv/bin/ruff check src tests spikes/melody_algos`
  2. `../../.venv/bin/mypy --strict src`
  3. `../../.venv/bin/python -m pytest tests/unit -q -n 4 -p no:cacheprovider`
  4. `../../.venv/bin/python scripts/refactor_digests.py check` → `OK <n> digests` (about four minutes; the baseline `scripts/refactor_digests.baseline.json` is already recorded and is git-ignored; never run `record`).
- **The deletion rule (spec 4.1).** Before deleting a name, run `grep -rnw "<name>" src tests scripts spikes --include='*.py'`. Delete only if every hit is the definition, a re-export nothing else imports, or the name's own tests. Its tests go with it. Leave the name, and say so in the report, if: it is in the `__all__` of `src/music_decoder/__init__.py`; `tests/unit/test_public_contract.py` names it; it is stored in or read from a file (a shipped `.npz`, a manifest); or removing it changes a digest.
- **Configuration keys stay.** A key of `config/hyperparameters.yaml`, its dataclass field in `src/music_decoder/config/hyperparameters.py` and its test fixtures are not removed even when their only reader is deleted. List every key left without a reader in the report.
- **Documents follow the code.** A line of `docs/usage.md`, `docs/architecture-overview.md` or `docs/architecture-technical.md` that describes a deleted or moved name is corrected in the same commit. Nothing under `docs/superpowers/` or `docs/reports/` is changed.
- A listed item may be dropped when the search finds a use, or when making a merge exact needs more code than it removes. The report says which and why.
- Not in scope, do not touch: `src/music_decoder/compose/engines/`, `spikes/`, the YouTube corpus route's behaviour, `productionize/qc.py` comparison rows, the keyword pass-through in `productionize/api.py`.
- Commit messages end with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`. Stage files by name. A deletion commit's message lists the names removed and "no caller outside its tests (grep of src, tests, scripts, spikes)".
- At most four heavy jobs at once (`-n 4`). Write no files outside the worktree except under the scratchpad `/private/tmp/claude-501/s/500378824478/scratchpad/`.

## Review Focus

1. A deleted name is used through a string, a registry or a re-export that a whole-word grep of the name does not show (a click command name, an `importlib` call, an `__init__` re-export that something imports). Each deletion task checks `__init__.py` re-exports and the CLI.
2. A merged helper changes a message, a float or an order: two sites that looked identical differed in a quote, a tolerance, a suffix or the order of two operations. Each merge has a test written first on both old sites.
3. The window rule of the scorer and the trainer differ for some length, so merging them changes scores: Task 3 compares them for 1 to 40 bars before merging, and stops if they differ.
4. The beat table binds drum functions at import, so the spikes that replace `poprap_mix._render_drums` at run time stop working: Task 6 tests that a replaced function is the one called.
5. A digest differs only on this machine's audio stack and is waved through: any differing key is a failure until explained by a code change that is then reverted or fixed.

---

### Task 1: Delete first-version analysis code, unused app code and the stale script

**Files (leads from the audit; confirm each by the deletion rule):**
- `src/music_decoder/transcription/basic_pitch_wrapper.py`: `transcribe_basic_pitch`, `TranscriptionResult` (and the WAV writer only it uses).
- `src/music_decoder/separation/demucs.py`: `isolate_guitar`, `SeparationResult`.
- `src/music_decoder/transcription/post_processing.py`: `median_filter_pitch_contour`, `snap_to_beats`, `apply_post_processing`.
- `src/music_decoder/key/windowed.py` (whole module); `KeyDetectionResult.windowed_segments` (`types.py`; stays if a digest or a saved analysis holds it).
- `src/music_decoder/chords/templates.py`: `label_to_root_quality`.
- `find_ffmpeg(explicit)`: the parameter no caller passes.
- `AudioSource.requested_tuning`; `AudioSource.declared_kind` (the field, if its only reader was `isolate_guitar`; the `declared_kind` parameter of `api.analyze` is public and stays); `LoadedAudio.sha256` and the hashing that fills it (only if no output file or printed line contains it).
- `src/music_decoder/ui/components/{chromagram,waveform,confidence}.py`; the unused functions of `ui/components/chord_progression.py` (`render_chord_timeline` is used and stays); `render_svg_fretboard` (`tabs/render.py`); `configure_logging` and `_JsonFormatter`.
- `scripts/refactor_compare_master.py` (whole file).
- Tests of the above; `docs/architecture-overview.md` (the fretboard-view claim) and any other living-document line.

- [ ] **Step 1:** For each name run the deletion-rule grep and record the result (kept or deleted, and why) in the report.
- [ ] **Step 2:** Delete the confirmed names, their tests, and now-unused imports and helpers they alone used. Do not remove configuration keys.
- [ ] **Step 3:** Correct the living documents.
- [ ] **Step 4:** Run the four gates. Expected: clean; no issues; all passed (fewer tests than 2565, by the number deleted); `OK <n> digests`.
- [ ] **Step 5:** Commit, in two or three commits by area (analysis code; app, tabs and logging; the script).

### Task 2: Delete renderer shims, renderer and composer leftovers

**Files (leads; confirm each):**
- Shims: `fold_bass` (`productionize/boombap_beat.py`), `pitch_name` (`productionize/verse.py`), `write_strings_midi` and `fluidsynth_command` (`productionize/instruments/strings.py`), `manifest_kwargs` and `composition_kwargs` (`productionize/song.py`). Their tests are **rewritten** to call the real functions (`fold_up`, `note_name`, `fluid.*`, `read_take().as_kwargs()`), not deleted.
- `src/music_decoder/dsp/time_signature.py`, `piano.plan_voices`, `GuideLine.names` (`verse.py`), `mix.STEM_NAMES`. `song_from_composition` stays (public).
- `synth.render_wav(backend=...)`: remove the parameter and its branch (`src/music_decoder/synth/__init__.py`).
- Composer: `final_whole_note` on the `phrase_*` functions of `compose/scoring.py` (only if no caller anywhere passes it, `compose/engines/` included; if an engine passes it, leave it); `render_fingerstyle_tab(bars_per_chord=)`; the defaults of `_rank_by_audio` (`compose/api.py`); `tune_corpus._window_starts`; the uniform note grid of `generate_melody` (`notes_per_bar`, `_grid_bars`, `pitch_low`, `pitch_high` in `compose/melody.py`).

- [ ] **Step 1:** Deletion-rule grep for each name; record the result.
- [ ] **Step 2:** Rewrite the shim tests onto the real functions; run them green; then delete the shims.
- [ ] **Step 3:** Delete the other confirmed names with their tests.
- [ ] **Step 4:** Four gates. Expected as in Task 1.
- [ ] **Step 5:** Commit, by area (renderer; synth; composer).

### Task 3: Composer merges

**Files:** `src/music_decoder/compose/{tune_metrics,scoring,phrase_train,tune_corpus,api,phrase_tokens,phrase_model,arrangement}.py`, `src/music_decoder/compose/engines/data.py` (one added argument only), `src/music_decoder/cli/main.py`; tests under `tests/unit/`.

**Interfaces produced:**
- `tune_metrics.WINDOW_BARS: int = 8` (the only definition) and `tune_metrics.window_starts(n_bars: int, tail: bool) -> list[int]`.
- One pick-validation function in `compose/scoring.py`, taking the quote character, called by `api.py` once per request.
- `Encoded.slots(start: int, end: int) -> Encoded` in `phrase_tokens.py`.
- `engines.data.float32_state(...)` gains a `dtype` argument whose default keeps today's behaviour.
- Two helpers for `Note` to and from `pretty_midi.Note`.

- [ ] **Step 1: Window rule, test first.** Write a test that, for every `n_bars` in 1..40, the starts given by `scoring._phrase_windows` equal those of the `tail_window=True` path of `tune_metrics` (lines near `scoring.py:221` and `tune_metrics.py:135`). Run it on the unchanged code. If it fails for any length the two rules differ: stop this item, leave both, and report the lengths.
- [ ] **Step 2:** Introduce `window_starts` and the single `WINDOW_BARS`; the four modules import them. Rerun the test and the phrase-pick, tune-metrics and phrase-train tests.
- [ ] **Step 3: Pick validation.** The copies are near `api.py:113` and `scoring.py:102`; their messages differ in the quotes and tests pin both (`test_compose_engines_selectable.py`, `test_compose_scoring.py`). One function with the quote as a parameter; both messages unchanged; it no longer runs once per candidate.
- [ ] **Step 4:** `Encoded.slots` replaces the three cuts (`scoring.py:264`, `phrase_train.py:136` and `:149`). Test first: the method equals each old expression on a real encoded tune.
- [ ] **Step 5:** `phrase_model.py:297-306` uses `float32_state` with its dtype; the error classes and messages of `phrase_model` stay. `weights_hash` of the shipped model is unchanged (assert it in a test before and after).
- [ ] **Step 6:** `Note` ↔ `pretty_midi` helpers replace `api.py:190-201`, `api.py:510-519`, `arrangement.py:179-197`. Test first on a note list with unequal velocities and times.
- [ ] **Step 7:** Bar shapes once on the transcription path (`api.py:223` and `:252`): extend `tests/unit/test_compose_engines_wiring.py` to assert one `choose_bar_shapes` call with a proposer, see it fail, then fix.
- [ ] **Step 8:** The `--melody-pick` and candidates help text in `cli/main.py:241-251` is built from the constants of `api.py:81-85`; the rendered help is byte-identical (the `cli` digests check it).
- [ ] **Step 9:** Four gates. Commit by item.

### Task 4: Corpus and scripts merges

**Files:** create `src/music_decoder/corpus/files.py`; modify `src/music_decoder/corpus/{lakh,labels,record,analysis,reference,pipeline}.py`, `scripts/{lakh_corpus,youtube_corpus,train_melody_picker}.py`, `src/music_decoder/evaluation/metrics.py`; tests under `tests/unit/`.

- [ ] **Step 1: Test first** for each helper of `corpus/files.py`, written against the behaviour of the existing copies (including where they differ):
  - whole-file write: `lakh.py:366-369`, `labels.py:168-170`, `record.py:52-54`, `analysis.py:288-295`, `train_melody_picker.py:216-221` (this one uses a `.tmp` suffix: the helper takes the suffix);
  - tolerant JSON-lines read: `lakh_corpus.py:227`, `train_melody_picker.py:81`, `labels.py:136-147` (missing-file handling differs: an argument);
  - `_ends_mid_line` (`labels.py:186`, `lakh_corpus.py:347`), `_lock` (`lakh_corpus.py:89`, `youtube_corpus.py:68`), `_at_least_one` (`lakh_corpus.py:166`, `train_melody_picker.py:239`).
- [ ] **Step 2:** Write `corpus/files.py`; every old site calls it; delete the copies.
- [ ] **Step 3:** In `corpus/reference.py`: the `wait()` at `:240-245` uses `pipeline._Pacer`; `:195-208` uses the download-analyse-save step of `:268-273`; `score` and `_hz` (`:131`, `:170-179`) use `evaluation.metrics.note_onset_prf` and its Hz helper. `metrics.note_f_measure` (`metrics.py:38-61`) calls `note_onset_prf`, keeping its own answer for the both-empty case. Each only if exact; tests first where none pin the site.
- [ ] **Step 4:** Four gates (also `tests/unit/test_corpus_*`, `test_lakh_corpus_script`, `test_train_melody_picker_script`). Commit by item.

### Task 5: Chords, labels and tool-check merges

**Files:** `src/music_decoder/chords/{templates,__init__}.py`, `src/music_decoder/types.py`, `src/music_decoder/evaluation/compose_musicality.py`, `src/music_decoder/corpus/{analysis,midi_song}.py` (only the lines named), `config/hyperparameters.yaml` (one comment), `src/music_decoder/productionize/{verse,dsp}.py`, `productionize/instruments/{bass,trap,synths,strings,boombap_kit,fluid}.py`, `src/music_decoder/synth/plucked.py`, `src/music_decoder/cli/main.py` (the `fetch-models` command only).

- [ ] **Step 1: Chord labels.** `templates.chord_label` (`:77-87`) and `_LABEL_SUFFIX` in `compose_musicality.py:128,146` use `ChordSymbol.to_label` (`types.py:59-68,117-124`); the fallback of `chord_label` for an unknown quality stays. `tests/unit/test_chord_detection_templates.py` pins all 96 labels.
- [ ] **Step 2:** One helper in `types.py` for a tonic's index, replacing `VALID_TONICS.index(FLAT_TO_SHARP.get(x, x))` at `corpus/analysis.py:186` and `corpus/midi_song.py:227`. Test first, all 17 spellings.
- [ ] **Step 3: Chord-detection set-up.** `chords/__init__.py:79-121` and `corpus/analysis.py:143-165` share one helper (quality override, temporary WAV for madmom, hop 512, HPSS margin 8.0); each passes its own minimum segment length (0.25 and the YAML's 0.4). Add a comment to that YAML key saying only the corpus reads it. The `analyze` digests pin it.
- [ ] **Step 4:** `fluid.require_fluidsynth(subject)` replaces the checks at `strings.py:65-69` and `synths.py:147-151`; both messages word for word (tests first if none assert the text).
- [ ] **Step 5:** `_closest(options, h, prev, centre)` in `verse.py` replaces `:163-170` and `:184-189`; `min` order unchanged.
- [ ] **Step 6:** `midi_to_hz` moves from `instruments/bass.py:29` to `productionize/dsp.py`; `trap.py` and `synths.py` import it from there; `boombap_kit.py:101` and `synth/plucked.py:149` call it only if the result is bit-equal for every MIDI number 0..127 (test first; `synth/` must not import from `productionize/` if that creates a cycle: then leave `plucked.py`).
- [ ] **Step 7:** `fetch-models` (`cli/main.py:678-709`): the three near-identical blocks go through the existing table; the two `except` clauses at `:557-560` with one body become one. Output text identical (`test_cli_fetch_models`, the `cli` digests).
- [ ] **Step 8:** Four gates. Commit by item.

### Task 6: The pop-rap beat table

**Files:** `src/music_decoder/productionize/config.py` (near `:953,967,976`), `src/music_decoder/productionize/poprap_mix.py` (near `:131,357`); tests `tests/unit/test_productionize_{config,boombap_mix,poprap_mix}.py`.

**Interface produced:** a frozen `_BeatSpec` and `_BEATS: dict[PopRapBeat, _BeatSpec]`, of the same kind as the existing `_LEADS` table. `beat_config`, `beat_master` and `beat_section_joins` keep their signatures and read the table.

- [ ] **Step 1: Tests first.** (a) For each beat, `beat_config`, `beat_master` and `beat_section_joins` return what they return today (pin the current values). (b) With `poprap_mix._render_drums` replaced by a stub (`monkeypatch.setattr`), a trap render calls the stub; the same for `drum_hits` if `spikes/desi-beat-poprap/render_v2.py` or `render_v3.py` replace it. Run them on the unchanged code: (a) and (b) pass.
- [ ] **Step 2:** Introduce the table; the five `cfg.beat` conditionals read it. The drum renderers are looked up by name at call time (a method name or a small function that reads the module attribute), not stored as function objects at import. The two drum renderers are not merged.
- [ ] **Step 3:** Rerun Step 1's tests: still passing. `grep -n "cfg.beat ==\|cfg.beat !=\|beat ==" src/music_decoder/productionize/{config,poprap_mix}.py` shows no conditional left on the beat's name outside the table.
- [ ] **Step 4:** Four gates (the `render` digests cover every lead and beat pair). Commit.

### Task 7: Comments and documents

Comments and docstrings only; no code token changes. **Files and what is wrong:**
- Path headers: `tabs/{astar,heuristic,cost,assigner,candidates}.py:1` say `tab_assignment/`; `ingest/ffmpeg.py:1` says `audio_io/`; `chords/recognize.py:1` says `chord_detection/`.
- Counts: "49 templates" (`chords/backends/base.py:6`, `config/hyperparameters.py:58`; there are 97); "48" (`chords/api.py:38`, `voicings.py:1`; there are 96); `corpus/labels.py:12` lists four qualities (there are eight). Count from the code before writing a number.
- `config/hyperparameters.py:38-41` (`KeyDetectionParams`) omits `fusion`; the `ChordDetectionParams.backend` comment and the fallback disagree; `ingest/audio_file.py:72-77` mentions call sites that are only tests (after Task 1, describe what is left).
- `productionize/__init__.py:9-10` ("no samples to fetch"; the piano lead fetches them), `productionize/config.py:3-7` ("no module hard-codes levels"; `instruments/trap.py` and `boombap_kit.py` do), `synth/__init__.py:3-6` ("thin alias").
- `compose/api.py:1` module line; the `arrange` docstring (`api.py:451-452`: an unknown engine raises in any style, and `melody_pick` is missing); `compose/scoring.py:34-39` (the band terms serve the experimental engines too); `compose/rules.py:1-7` ("both composer engines").

- [ ] **Step 1:** Read each site, check the claim against the code as it is after Tasks 1-6, and correct the text.
- [ ] **Step 2:** `git diff --stat` shows only comment and docstring lines changed: verify with `python -m compileall -q src` and by comparing `ast.dump` of each touched module before and after with docstrings stripped (a ten-line script in the scratchpad).
- [ ] **Step 3:** Four gates (the `cli` digests would show a docstring that click prints as help). Commit.

Not changed, reported for the owner: the app's About tab reads `config/hyperparameters.yaml` relative to the working directory (`ui/streamlit_app.py:155`).
