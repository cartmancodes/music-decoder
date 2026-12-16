# Code-quality refactor: one home per rule, smaller functions, typed value objects

Full design. Status: the user set this as a session goal on 2026-12-02 ("use superpower skills to refactor our code as
per best practices like DRY, YAGNI, SOLID and use oops to improve the quality of our code") and asked not to be paused
for questions. Every scope call below is therefore the author's, marked **Call**, and is listed again in section 9 for
the user to overrule.

## 1. Intent

The code is lint-clean and passes `mypy --strict`, and 1,777 unit tests pass on master at `7d55f2a`. Its problems are
structural. Three read-only audits (composer, production renderer, CLI and analysis) found 36 evidenced defects:

- **The same rule written in several places.** Note-name and flat-to-sharp tables, chord intervals, tuning names,
  "load the settings or fall back", peak-normalise-and-write-WAV, pitch folding, the guitar position-to-pitch sum.
  A fix in one copy leaves the others wrong.
- **Functions that do many jobs.** `compose_with_options` (216 lines, 8 jobs), `song_from_midi` (170 lines),
  `run_qc` (236 lines, about ten check groups), `_master_and_report` (13 parameters, 5 jobs), `cli_productionize`.
- **Groups of values passed loose or as dicts.** `(scale, progression, bars_per_chord, tempo_bpm)` through about 25
  functions; take information as `dict[str, Any]` splatted with `**kw`; per-style delivery switches as five loose
  arguments.
- **Choices decided in many places.** Style, lead and beat strings are spelled out again in the CLI and tested in a
  dozen places each.
- **Code and config that nothing uses.** Zero-reference modules and classes; config fields that are loaded but never
  read, sitting next to hard-coded values that differ from them.
- **Modules that depend on each other in a circle**, held together by function-level imports and `TYPE_CHECKING`.
- **One real bug**: the audio loader raises its own copies of three error classes, so `music-decoder analyze` on a
  missing or corrupt file crashes with a traceback instead of printing `Error: ...`.

This change fixes the high-value, low-risk part of that list.

## 2. Goals

- **One home for each rule.** Each duplicated table or helper named in section 6 exists once and every former copy
  imports it.
- **Smaller functions with one job.** The five functions above are split along the seams the audits named.
- **Typed value objects in place of loose groups and dicts**: `Piece`, `TakeInfo`, a per-style delivery profile, a
  per-lead spec, resolved compose options.
- **Choices declared once.** The CLI builds its choice lists from the library's `Literal` types.
- **No import cycles** in the composer: shared types and rules move to neutral modules.
- **Dead code gone**: everything with zero references in `src/`, `tests/`, `scripts/` and `spikes/`, and every config
  field no code reads.
- **The ingest bug fixed**, with a test.

## 3. Non-goals

- **No new features, no new options, no behaviour change** other than the ingest bug fix.
- **No class hierarchies or plugin registries.** There are two production styles, two melody engines and three leads.
  A function per variant and a small table do the job; a strategy-class tree would add indirection for no second
  user. "Use OOP" is met with frozen dataclasses that own their derived values, not with inheritance.
- **No rewrite of `generate_melody`** (221 lines, the rules engine). It is the function the frozen digests pin, it is
  the legacy engine, and splitting it risks the order of random draws.
- **No split of `productionize/config.py` into a package.** It moves 49 import sites' worth of names and removes no
  logic. Only the Hisaab song data leaves it.
- **No merge of the madmom plumbing** (three lazy-loader copies). Import order matters there and the tests patch the
  module globals.
- **Code used only by its own tests stays** (list in section 8). Deleting it deletes working features and their
  tests, which is the user's decision.
- **No wiring of the unread config values into the code.** That would change chord segmentation (0.25 s to 0.4 s) and
  chroma (margin 8.0 to 1.0).

## 4. Anti-goals

The refactor has failed, even if every test passes, if any of these happen:

- A seed gives different music, or a render gives different samples.
- The public contract moves: `music_decoder.__all__`, the `analyze` / `compose` signatures, the error hierarchy
  (`tests/unit/test_public_contract.py`), CLI option names, help order, messages and exit codes.
- A take folder name or `composition.json` changes (the folder hash includes the phrase-model weights hash).
- A name that tests, `scripts/` or `spikes/` import or monkeypatch stops resolving.

## 5. Constraints

- **The tests do not pin most outputs.** Only strum and arpeggio are byte-pinned in the composer; the default path
  (fingerstyle, tune engine, phrase pick) has statistical gates only. In the renderer only the pop-rap trap beat with
  the synth lead has golden digests. So step one is a characterization harness (section 6.0) that records digests of
  every path on master, and every later task must reproduce them exactly.
- **Float expressions are not interchangeable.** `mid * 240.0 / tempo_bpm` differs from `mid * bar_s` for 26% of
  tempos, and `len(bars) * 4 * 60.0 / tempo_bpm` from `n_bars * bar_s` for 17%. A value object may replace an
  expression only where the audit computed the two to be bit-equal (`4.0 * beat_s`, `beat_s / 2`); the rest stay
  verbatim.
- **Random-draw order is behaviour.** Known traps: the throwaway `RoundRobin` in `instruments/drums.py:194` draws on
  every hit; humanize draws in a different order in drums and percussion; short-circuit conditions in `tune.py:156`
  and `:429` decide whether a draw happens; the float sum order in `scoring.py` decides the pick.
- **Sample-value traps.** `boombap_kit.py` calls `scipy.signal.butter` directly, not the rounding `dsp.butter`; the
  pop-rap trap and boom-bap branches multiply gains in a different order. These are left as they are.
- **Monkeypatch targets stay module globals where they are**: in `compose.api` (`render_wav`, `MAX_FOLDER_CLAIMS`,
  `time`), `productionize.api` (`master`, `run_qc`, `mp3_true_peak_dbtp`, `SampleStore`, `render_poprap_mix`,
  `_check_name`), `tune.py` (`MAX_LEAP`, `HARMONY_EXPONENT`), `poprap_mix` (`_render_drums`, `drum_hits`), the
  `_resolve_backend` functions, and `synth._resolve_soundfont_path` (kept as an alias of the new public name).
- **`PhraseMeta` fields and `compose/data/phrase_model.npz` are not touched.**
- **Tooling stays green after every task**: `ruff check src tests`, `mypy --strict src`, `pytest tests/unit`.

## 6. Design

Work is on branch `refactor/dry-solid-2026-12` in the main checkout. **Call:** no separate worktree, because the
virtualenv's editable install points at this checkout's `src/`, so tests run from a worktree would silently test the
wrong code. One commit per task. Nothing is merged or pushed.

### 6.0 Characterization harness (first, before any code moves)

`scripts/refactor_digests.py` with `record` and `check`. It hashes, for fixed inputs:

- **Composer**: melody, accompaniment, voicings, tab text, chosen candidate and score, and the MIDI bytes, for the
  default path (several keys, tunings, seeds, lengths), `--melody-pick bands`, the rules engine, strum and arpeggio;
  one WAV with the soundfont and one with the plucked sound.
- **Renderer**, on the synthetic sample store of `tests/productionize_helpers.py`: mix and every stem, the QC rows
  (name, pass, detail text) and the report metadata, for boom-bap (each verse style, with and without percussion),
  pop-rap for each lead and each beat, a `--tempo` override, and the Hisaab song.
- **Analysis**: the result of `analyze()` on one synthetic fixture.
- **CLI**: `--help` of every command and the output and exit code of the main error cases.

The baseline is recorded on `7d55f2a` and committed beside the script. It is a refactoring tool, not a test: audio
digests can differ between machines. **Call:** the script stays after the refactor; the baseline file is deleted in
the last task.

### 6.1 Shared music primitives (`types.py`, `tabs/tuning.py`)

- `types.py` is the one home for note names and chord arithmetic: public `FLAT_TO_SHARP` and `CHORD_INTERVALS`, and
  `ChordSymbol.root_pc` (a property). `chords/templates.ROOTS`, `key/profiles.KEYS`, `compose/harmony.CHORD_INTERVALS`
  and `chords/templates._QUALITY_INTERVALS` become aliases of them. The private copies in `productionize/song.py`,
  `productionize/verse.py`, `productionize/samples.py`, `evaluation/guitarset.py` and `ui/streamlit_app.py` go.
  `phrase_tokens.QUALITIES` keeps its own order: it is baked into the model weights.
- `tabs/tuning.py` gains `TUNING_CHOICES` (the six display names, in today's order). The CLI adds its `Drop-D` alias
  to it; the UI uses it as is.
- `ingest/audio_file.py` raises the classes in `errors.py`. Its own four classes are deleted. New test: the CLI
  prints `Error: ...` and exits 1 for a missing file.

### 6.2 Configuration

- `config/hyperparameters.py` gains `try_load_hyperparameters() -> HyperparameterSet | None` (logs once). The six
  copies of the try/except become one call each; each adapter keeps its own `_resolve_backend()` and fallback value.
  No caching: tests switch the file per test.
- Fields, classes and YAML keys that no code reads are deleted (`CrepeParams`, `UIParams`, `EvaluationParams`, the
  unread fields of the key, beat, post-processing and chord sections, the unread `RuntimeConfig` fields). The
  hard-coded values that shadowed them stay as they are. `docs/usage.md` is corrected where it describes them.

### 6.3 IO helpers and dead code

- `dsp/tempwav.py` gains `write_wav_pcm16(path, audio, sr, *, peak=None)`; the three peak-normalise-and-write copies
  use it, with the same operation order and casts.
- `synth.resolve_soundfont_path` is the public name (`_resolve_soundfont_path` stays as an alias for the patches).
  Its "configured path" step calls `assets.soundfont_target()`. `doctor` uses the synth helper for its fluidsynth
  check.
- `recognize_chords(..., chroma=None)`: `analyze()` passes the chroma it already computed. With `None` it computes
  as today.
- Deleted: `key/api.py`, `types.StageEvent`, `evaluation/fixtures/base.FixtureLoader`.

### 6.4 CLI

- `click.Choice(get_args(...))` for style, sound, engine, pick, production style, lead and beat. The composer style
  keeps the CLI's order (arpeggio, strum, fingerstyle) through a named alias.
- Shared `_tuning_option` and `_format_option` decorators; `_parse_progression`.
- `cli_productionize` splits into `_check_style_flags`, `_production_config` and `_echo_production`; `cli_analyze`
  and `cli_compose` get `_echo_analysis` and `_echo_composition`.
- The percussion and tempo checks stay in both the CLI and the library: their messages and exit codes differ and
  tests pin the CLI wording.

### 6.5 Composer

- **`compose/model.py`** (new): `Arrangement`, `Style`, `Sound`, `MelodyEngine`, `MelodyPick`, and a frozen
  **`Piece`** (`scale`, `progression`, `bars_per_chord`, `tempo_bpm`) with `n_bars`, `beat_s`, `bar_s` and
  `chord_of_bar(b)`. `api`, `scoring`, `ml/aesthetics` and `evaluation` import from it; `api` and `scoring` keep
  re-exporting the names. The `TYPE_CHECKING` imports and the ten spellings of the style literal go.
- **`Piece` is used inside `api.py` and `scoring.py`** where the group is threaded today. Public signatures
  (`compose`, `compose_with_options`, `arrange_candidates`, the metrics, the engines) do not change.
- **Guitar primitives in `voicings.py`**: `position_pitch`, `voiced`, `hashable_tuning`, `voiced_pitches`, and
  `moment_playable` (moved from `metrics.py`, which re-exports it), sharing one span-and-finger helper with
  `_is_playable`. `fingerstyle` then no longer imports `metrics`, and the function-level import in `metrics` goes.
- **Timing primitives, public in `fingerstyle.py`**: `EPS_S`, `sounding_at`, `bar_index`, `thumb_notes`. Only the
  identical copies are merged; the `1e-6` tolerance in `metrics.py` and `tabtext.py` is a different rule and stays.
- **`compose/rules.py`** (new): the rules both engines share (`cadence_pc`, `final_target`, `smooth`,
  `feasible_sets`, `prior_target`, `prior_bonus`, `check_allowed`, `bar_candidates`, the forbidden-interval set, the
  fifth). `melody.py` and `tune.py` import it; `melody` re-exports what tests import. The prior expression is kept
  verbatim (one engine adds it, the other multiplies by its exponential).
- **`compose_with_options`** becomes orchestration over `_resolve_options() -> _Options` (frozen; validation,
  defaults and the fingerstyle-only normalisation, once), `_take_folder`, `_render_wav`, `_ascii_tab` and
  `_metadata`, all in `api.py`. The order "phrase-model load, seed draw, AMT load" is kept. Pick validation exists
  once (`scoring.validate_pick`), with today's messages.
- **`scoring.py`**: the four terms both branches compute come from one `_part_terms`; each branch keeps its own
  summation order.
- **Dead parameters removed**: `phrase_tokens.NO_ONSET`, `humanize(max_offset_s=)`,
  `generate_melody(velocity_strong=, velocity_weak=)`, `@runtime_checkable` on `MelodyProposer`, the duplicate seed
  argument of `_rank_by_audio`.
- **Evaluation duplicates**: `edge_inputs` calls `_progression_inputs`; one `triad_identity`; one leap counter with
  a threshold; `TuneCase` holds a `TuneInputs`.

### 6.6 Production renderer

- **Helpers, once each**: `verse.fold_up` (four copies; `boombap_beat.fold_bass` stays as an alias), one `note_name`
  on `VALID_TONICS`, `dsp.onset_start` and `dsp.as_stereo` (three copies each).
- **`render_strings`** calls `fluid.render_notes`; `write_strings_midi` and `strings.fluidsynth_command` stay as
  thin wrappers because tests call them.
- **One `_piano(..., pedal: bool)`** in `poprap_mix.py` replaces `_piano_lead` and `_piano_double`, with
  `piano_lead_refs(song, cfg)` for the sample pre-fetch in `api.py`.
- **Pop-rap drums**: `_kick_envelope` and `_place_riser` in `poprap_mix.py`, `_riser_hit` in `poprap.py`, shared by
  the trap and boom-bap renderers. The per-kind branch bodies stay separate, and `_render_drums` / `drum_hits` keep
  their names and signatures (the spikes patch them).
- **`mix.mono_low_end(mix, cutoff_hz, order, sr)` and `mix.fade_out(mix, seconds, curve, sr)`** take the numbers
  they use, so pop-rap stops building a throwaway `MixConfig`.
- **`_LEADS: dict[PopRapLead, _LeadSpec]`** in `poprap_mix.py` (double, level, peak ratio, what it needs) replaces
  `_DOUBLE`, the level table and the scattered `== "piano"` checks. The beat's master loudness and section-join mode
  move beside `beat_config`, so `api.py` no longer asks `beat == "boom-bap"`.
- **`TakeInfo`** (frozen: `tempo_bpm`, `progression`, `scale`, `title`, `key`, with `with_overrides`) replaces the
  `dict[str, Any]` from `manifest_kwargs`. The two title builders are not merged (one keeps flats, one maps them to
  sharps). `poprap_form` constructs `PopRapSection` directly and loses its `type: ignore`.
- **`productionize/api.py`**: one `_metadata(...)` for both styles (same keys, same order), a
  `_productionize_boombap` to mirror the pop-rap function, a frozen `_Delivery` (tail, drum grid, jitter check,
  section joins, MP3 guard) built per style, and `_guard_mp3_peak` pulled out of `_master_and_report`.
- **`song.py` split**: `hisaab.py` takes the Hisaab reference song and its constants (from `song.py` and
  `config.py`); `take.py` takes the manifest and key-tag helpers. `song.py` re-exports every moved name.
  `song_from_midi` becomes `_verse_material` plus `_section_piano` plus the layout loop, appending notes in today's
  order. The body of `_hisaab_notes` is moved untouched.
- **`run_qc`** becomes a list of private check-group functions returning `list[Check]`, concatenated in today's
  order with today's names and texts. The two grid/join `Literal`s get one alias each in `qc.py`.
- **Dead parameters removed**: `PianoConfig.source_rate`, the unused `ffmpeg` parameter of `run_qc`, `decode_mp3`
  and `encode_mp3`.

### 6.7 Order of work

1. Harness and baseline.
2. Shared primitives and the ingest bug (6.1).
3. Configuration (6.2).
4. IO helpers and dead code (6.3).
5. CLI (6.4).
6. Composer: model module, guitar and timing primitives.
7. Composer: shared rules, dead parameters, evaluation duplicates.
8. Composer: `compose_with_options`, `Piece` in `api` and `scoring`, pick validation, `_part_terms`.
9. Renderer: helpers, strings, piano, drums, mix signatures, dead parameters.
10. Renderer: `TakeInfo`, lead and beat specs, `api.py`.
11. Renderer: `song.py` split, `song_from_midi`, `run_qc`.
12. Docs (`docs/architecture-technical.md`, `docs/usage.md`), baseline removed, whole-branch review.

Every task ends with the same gate: `ruff`, `mypy --strict`, the unit tests of the touched area, and
`refactor_digests.py check` with zero differences. The full unit suite runs after tasks 5, 8 and 11 and at the end.

## 7. Approaches

1. **Evidence-led refactor on the existing structure (chosen).** Fix the audited duplicates and seams, add value
   objects where a group is already threaded, behind a digest harness. Lowest risk to the music, and every change
   answers a named defect.
2. **Re-architect around classes**: a `Composer` with engine strategies, a `Renderer` hierarchy per style, an
   instrument base class. It reads as "more OOP", but there are two or three variants of each, the draw-order and
   float traps make a rewrite of the generators dangerous, and it adds abstraction with no second user. Rejected on
   YAGNI and on risk.
3. **Dead-code purge and lint only.** Cheap and safe, but it leaves the duplication and the long functions, which are
   the actual quality problem. Rejected as too shallow; its content is folded into approach 1.

## 8. Left for the user

- **Code used only by its own tests** (not removed): `key/windowed.py`, `dsp/time_signature.py`,
  `separation.isolate_guitar`, `transcribe_basic_pitch`, three post-processing functions, `label_to_root_quality`,
  `render_svg_fretboard`, the `confidence` / `chromagram` / `waveform` UI components, the chord-diagram renderers,
  `voicing_for`, three evaluation metrics, `configure_logging`; in the composer the legacy uniform grid, the
  phrase-sampler leftovers, `rank_by_audio` and `phrase_surprise`; in the renderer `plan_voices`,
  `song_from_composition`, `GuideLine.names`, `STEM_NAMES`. Removing them would also drop `matplotlib` as a
  dependency.
- **`generate_melody`**, the `config.py` package split, the madmom plumbing, and a chord-backend value object.
- **Errors outside the hierarchy**: `MLUnavailableError` and `PhraseModelError` are `RuntimeError`s the CLI lists by
  hand and the UI does not catch. Re-basing them changes what `except RuntimeError` catches, so it is not done here.

## 9. Calls made without the user

1. Branch in the main checkout, no worktree; commits per task; nothing merged or pushed.
2. The ingest error fix is included although it changes behaviour (a traceback becomes `Error: ...`).
3. Unread config fields and YAML keys are deleted, not wired in.
4. Test-only code stays (section 8).
5. The harness script is kept; its baseline is deleted at the end.
6. `generate_melody`, the `config.py` split and the madmom plumbing are out of scope.
