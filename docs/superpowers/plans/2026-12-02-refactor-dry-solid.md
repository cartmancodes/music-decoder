# Code-Quality Refactor (DRY, YAGNI, SOLID) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every duplicated rule one home, split the five over-long functions, replace loose parameter groups
and dicts with typed value objects, and delete unused code and config, without changing any output.

**Architecture:** A behaviour-preserving refactor on the existing package layout. A characterization harness records
digests of every compose, render, analyze and CLI path on master first; every later task must reproduce them. New
shared homes are `types.py`, `tabs/tuning.py`, `compose/model.py`, `compose/rules.py`, `productionize/take.py` and
`productionize/hisaab.py`; old names stay importable as aliases or re-exports.

**Tech Stack:** Python 3.11, numpy, pretty_midi, click, pytest, ruff, mypy --strict. Run tools from the repo root
with `.venv/bin/<tool>`.

**Spec:** `docs/superpowers/specs/2026-12-02-refactor-dry-solid-design.md`. Read sections 4 (anti-goals) and 5
(constraints) before any task.

## Global Constraints

- Branch `refactor/dry-solid-2026-12` in the main checkout. One commit per task, message `refactor(<area>): ...`
  (`fix(ingest): ...` for the bug in Task 2). Never merge, push, or switch branch.
- No output may change: same seed gives the same music, same input gives the same samples. The only permitted
  behaviour change is the ingest error fix in Task 2.
- Public contract is frozen: `music_decoder.__all__`, `analyze` / `compose` signatures, the `errors.py` hierarchy,
  CLI option names, `--help` order, messages, exit codes, take-folder names, `composition.json` keys and order.
- Float expressions stay verbatim unless this plan names them as bit-equal: only `4.0 * beat_s` for
  `4.0 * 60.0 / tempo_bpm` and `beat_s / 2` for `30.0 / tempo_bpm`. Never replace `x * 240.0 / tempo_bpm` or
  `n * 4 * 60.0 / tempo_bpm`.
- Do not reorder random draws, float sums, or the order notes and hits are appended in. Do not "fix"
  `instruments/drums.py:194` (`setdefault` with a throwaway `RoundRobin`), the humanize draw orders, the direct
  `scipy.signal.butter` in `boombap_kit.py`, or the gain order of the pop-rap drum branches.
- These stay module globals looked up where they are today: `compose.api.{render_wav, MAX_FOLDER_CLAIMS, time}`;
  `productionize.api.{master, run_qc, mp3_true_peak_dbtp, SampleStore, render_poprap_mix, _check_name}`;
  `tune.{MAX_LEAP, HARMONY_EXPONENT}`; `poprap_mix.{_render_drums, drum_hits}` (names and signatures);
  every `_resolve_backend`; `tabs._yaml_tab_params`; `api._hp_id`; `synth._resolve_soundfont_path`;
  `cli.main.{analyze, compose_with_options, productionize, SampleStore, _doctor_checks}`.
- Every name that `tests/`, `scripts/` or `spikes/` imports must still resolve from the same module. When a
  function moves, the old module re-exports it. Before deleting or renaming anything, grep all four trees.
- Do not touch `PhraseMeta` fields, `compose/data/phrase_model.npz`, or `phrase_tokens.QUALITIES`.
- No new dependencies. No new abstractions beyond those named here. Comments explain why, not what was changed.
- **Gate at the end of every task** (all must pass before the commit):
  1. `.venv/bin/ruff check src tests scripts`
  2. `.venv/bin/mypy --strict src`
  3. `.venv/bin/pytest -q -n 6 -p no:cacheprovider <the task's test files>`
  4. `.venv/bin/python scripts/refactor_digests.py check` prints `OK` (zero differences). A difference means the
     change is wrong: revert it and find out why. Never re-record the baseline.
- Tasks 5, 8, 11, 12 and 13 also run the whole unit suite: `.venv/bin/pytest -q -n 6 -p no:cacheprovider tests/unit`
  (baseline: 1777 passed, 1 skipped).

## Review Focus

1. **A seed gives different music on the default path** (fingerstyle, tune engine, phrase pick), which no unit
   test pins. Expected: identical notes, tab and score. Pinned by the harness (Task 1) and its gate on Tasks 6-8.
2. **A boom-bap render or a piano-lead render changes by a few samples**, which no unit test pins. Expected:
   bit-identical mix and stems. Pinned by the harness and its gate on Tasks 9-11.
3. **`music-decoder analyze` on a missing or corrupt file.** Expected: `Error: ...` on stderr, exit 1, no
   traceback. Test in Task 2.
4. **A user's own `hyperparameters.yaml` or `runtime.yaml` that still carries the deleted keys.** Expected: it
   loads, the extra keys are ignored. Test in Task 3.
5. **`--help` choice order or a CLI error message changes** when choices come from `get_args`. Expected:
   identical text. Pinned by the harness's CLI section and its gate on Task 5.

---

### Task 1: Characterization harness and baseline

**Files:**
- Create: `scripts/refactor_digests.py`, `scripts/refactor_digests.baseline.json`
- Test: none (the script is the test for every later task)

**Interfaces:**
- Produces: `python scripts/refactor_digests.py record` (writes the baseline, refuses if it exists unless
  `--force`), `python scripts/refactor_digests.py check` (recomputes, prints each differing key with both digests,
  exits 1; prints `OK <n> digests` and exits 0 when equal), `--only compose|render|analyze|cli` on both.

- [ ] **Step 1: Write `scripts/refactor_digests.py`.** One function per section returning `dict[str, str]`
  (key → 16-hex sha256 prefix); arrays are hashed as `np.ascontiguousarray(x).tobytes()` plus shape and dtype,
  dataclasses via a stable `repr` of their fields. Sections:
  - `compose`: for each case call `compose_with_options(..., out_dir=<tmp>)` with `render_wav` left real only for
    the two WAV cases (patch `music_decoder.compose.api.render_wav` to a no-op writer for the rest) and hash
    `melody`, `accompaniment`, `voicings`, `tab`, the ASCII tab text, `metadata["score"]`,
    `metadata["chosen_candidate"]`, the take folder name, and the bytes of `composition.mid`. Cases: the default
    path for 6 inputs (C:major `C G Am F` seed 1; A:minor `Am F C G` seed 7 tempo 92; E:minor `Em C G D` bars 2
    seed 604 tuning DADGAD; D:major `D G A D` Drop D seed 1; B:minor `Bm Em F#7 Bm` bars 2 tempo 120 seed 27084;
    Eb:major `Ebmaj7 Cm7 Fm7 Bb7` seed 3), the first two again with `melody_pick="bands"`, with
    `melody_engine="rules"`, with `style="strum"` and with `style="arpeggio"`, and the first with `candidates=1`.
    WAV cases: the first input with `sound="soundfont"` and with `sound="plucked"` (hash the WAV samples).
  - `render`: build inputs the way `tests/unit/test_productionize_api.py`, `test_productionize_poprap_mix.py`
    and `test_productionize_boombap_mix.py` do (import `tests.productionize_helpers`; add the repo root to
    `sys.path`). Call `productionize(...)` on a composed take with the fake store for: boom-bap with each
    `--verse` style, boom-bap with `percussion=["shaker", "congas@1,6"]`, pop-rap for each lead × each beat,
    pop-rap with `tempo_bpm=110`, a `key`/`progression` override, and a `Composition` object source; plus
    `hisaab_song()` rendered through `render_mix`. Hash the mix, every stem, the master WAV samples, each QC row
    as `(name, passed, detail)`, and the report JSON with its keys in file order. Cases that need fluidsynth are
    skipped with a printed note when `tests.productionize_helpers.HAS_GUITAR` is false, and the baseline records
    that they were skipped.
  - `analyze`: `analyze(tests/fixtures/synthetic/g_major_chord.wav, declared_kind="solo_guitar")` and
    `c_major_scale.wav`; hash key, tempo, each chord segment, each tabbed note.
  - `cli`: with `click.testing.CliRunner`, the `--help` output of the group and of every subcommand, and
    `(exit_code, output)` for: `compose` with a bad scale, a bad chord, `--bars 0`, `--melody-pick phrase
    --melody-engine rules`; `productionize` with `--tempo 100` on boom-bap, an unknown `--percussion`, a name
    ending in `_raw`.
- [ ] **Step 2: Record and prove it is stable.** Run `record`, then `check` twice. Expected: `OK` both times. If a
  digest differs between runs, find the nondeterminism and remove that field from the hash (say so in the commit
  message) rather than loosening the comparison.
- [ ] **Step 3: Prove it catches a change.** Temporarily change one constant in `compose/fingerstyle.py` and one in
  `productionize/poprap_mix.py`; `check` must fail naming compose and render keys. Revert both
  (`git diff --stat src` must be empty).
- [ ] **Step 4: Gate (items 1 and 4 only) and commit** `test(refactor): characterization digests of every output path`.

### Task 2: Shared music primitives and the ingest errors

**Files:**
- Modify: `src/music_decoder/types.py`, `tabs/tuning.py`, `chords/templates.py`, `key/profiles.py`,
  `compose/harmony.py`, `compose/voicings.py`, `compose/melody.py`, `compose/metrics.py`, `compose/fingerstyle.py`,
  `compose/tune_corpus.py` (natural-scale tables only if identical), `productionize/song.py`,
  `productionize/verse.py`, `productionize/samples.py`, `evaluation/guitarset.py`, `ui/streamlit_app.py`,
  `cli/main.py` (tuning table only), `ingest/audio_file.py`
- Test: `tests/unit/test_types.py`, `test_tuning.py`, `test_audio_io.py`, `test_cli_main.py`,
  `test_compose_harmony.py`, `test_chord_detection_templates.py`

**Interfaces:**
- Produces: `types.FLAT_TO_SHARP: dict[str, str]`; `types.CHORD_INTERVALS: dict[str, tuple[int, ...]]`;
  `ChordSymbol.root_pc -> int` (property, `VALID_TONICS.index(self.root)`);
  `tabs.tuning.TUNING_CHOICES: dict[str, Tuning]` with keys in this order: `EADGBE`, `Drop D`, `Eb`,
  `D standard`, `Drop C`, `DADGAD`.

- [ ] **Step 1: Failing tests.** `test_types.py`: `ChordSymbol.parse("F#m7").root_pc == 6`,
  `ChordSymbol.parse("Bb").root_pc == 10`, `FLAT_TO_SHARP["Bb"] == "A#"`,
  `CHORD_INTERVALS["min7"] == (0, 3, 7, 10)` and its key set equals `chords.templates.QUALITIES`.
  `test_tuning.py`: `list(TUNING_CHOICES)` equals the six names above and `TUNING_CHOICES["Drop D"] is DROP_D`.
  `test_compose_harmony.py`: `harmony.CHORD_INTERVALS is types.CHORD_INTERVALS`.
  `test_chord_detection_templates.py`: `templates.ROOTS is types.VALID_TONICS`.
  `test_cli_main.py`: `CliRunner().invoke(main, ["analyze", str(tmp_path / "missing.wav")])` has
  `exit_code == 1`, `"Error:" in result.output`, and `result.exception` is a `SystemExit`.
  `test_audio_io.py`: `ingest.audio_file.CorruptAudioError is errors.CorruptAudioError`.
- [ ] **Step 2: Run them; all fail.**
- [ ] **Step 3: Implement.** In `types.py` rename `_FLAT_TO_SHARP` to `FLAT_TO_SHARP`, add `CHORD_INTERVALS` (the
  eight qualities, values as in `compose/harmony.py:14-23`) and `root_pc`. Replace every other copy named in spec
  6.1 with an import or alias (`ROOTS = VALID_TONICS`, `KEYS = VALID_TONICS`, `_QUALITY_INTERVALS =
  CHORD_INTERVALS`, `harmony.CHORD_INTERVALS` re-exported). Replace `VALID_TONICS.index(chord.root)`,
  `harmony._root_pc(chord)` and `chord_pcs(chord)[0]` (where it means the root) with `chord.root_pc`; keep
  `harmony._root_pc` as a one-line wrapper if tests import it. Add `TUNING_CHOICES`; CLI
  `_TUNINGS = {**TUNING_CHOICES, "Drop-D": DROP_D}` must keep today's key order (`Drop-D` right after `Drop D`),
  so build it in that order explicitly; the UI uses `TUNING_CHOICES`. In `ingest/audio_file.py` delete the four
  local classes and import the three from `music_decoder.errors`.
- [ ] **Step 4: Run the task's tests, then the gate.** The harness's `cli` section must still be `OK` (the missing
  file case is not in it).
- [ ] **Step 5: Commit** `refactor(types): one home for note names, chord intervals and tunings` and, as a
  separate commit, `fix(ingest): raise the errors.py classes so the CLI reports them`.

### Task 3: Configuration

**Files:**
- Modify: `src/music_decoder/config/hyperparameters.py`, `config/runtime.py`, `chords/__init__.py`,
  `key/__init__.py`, `dsp/__init__.py`, `transcription/__init__.py`, `tabs/__init__.py`, `api.py`,
  `config/hyperparameters.yaml`, `config/runtime.yaml`, `docs/usage.md`
- Test: `tests/unit/test_config_hyperparameters.py`, `test_config_hyperparameters_chord.py`,
  `test_config_hyperparameters_v3.py`, `test_config_runtime.py`, and the tests listed in the audit for the adapters
  (`test_beat_tracking_madmom.py`, `test_key_cnn.py`, `test_key_fusion.py`, `test_tabs_adapter_v3.py`,
  `test_transcription_decode.py`, `test_chord_detection_*.py`)

**Interfaces:**
- Produces: `config.hyperparameters.try_load_hyperparameters() -> HyperparameterSet | None` (returns `None` and logs
  `hyperparameters_load_failed` on any exception; no cache).

- [ ] **Step 1: Failing tests.** `try_load_hyperparameters()` returns a `HyperparameterSet` normally and `None`
  when `MUSIC_DECODER_HYPERPARAMETERS` points at a file with invalid YAML. A hyperparameters YAML that still has
  `crepe:`, `ui:`, `evaluation:` sections and `key_detection.hpss_margin` loads without error and the result has no
  such attributes. A runtime YAML that still has `log_level`, `ffmpeg_path`, `model_cache_dir`, `fixture_dir` and
  `sample_rate_hz` loads; one without `log_level` loads too.
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement.** Add `try_load_hyperparameters`. Each of the six call sites becomes
  `hp = try_load_hyperparameters()` then its own fallback (`"madmom_deep_chroma"`, `"profile"`, `"librosa"`,
  `None`, code defaults, `"unknown"`); function names unchanged. Delete the unread classes and fields listed in
  spec 6.2 (the audit's exact list: `CrepeParams`, `UIParams`, `EvaluationParams` and their defaults;
  `key_detection.{hpss_margin, windowed_segment_length_s, windowed_hop_s, modulation_penalty}`;
  `beat_tracking.{start_bpm, tightness, ts_min_confidence}`;
  `post_processing.{median_filter_window, rhythmic_snap_confidence_threshold}`; `RuntimeConfig.{log_level,
  ffmpeg_path, model_cache_dir, fixture_dir, sample_rate_hz}`). **Grep each field in `src/`, `tests/`, `scripts/`
  first; keep any field that has a reader** (`ChordDetectionParams` is constructed by hand in
  `chords/__init__.py` and by tests, so its fields stay). Remove the same keys from the two YAML files and correct
  `docs/usage.md` where it documents them. Do not change any hard-coded value.
- [ ] **Step 4: Update the tests that assert on deleted fields, run the task's tests, then the gate.**
- [ ] **Step 5: Commit** `refactor(config): one loader fallback, unread settings removed`.

### Task 4: IO helpers and zero-reference code

**Files:**
- Modify: `src/music_decoder/dsp/tempwav.py`, `synth/fluidsynth_wrapper.py`, `synth/plucked.py`,
  `evaluation/fixtures/synthetic.py`, `synth/__init__.py`, `assets.py`, `cli/main.py` (doctor only),
  `productionize/instruments/fluid.py`, `chords/__init__.py`, `api.py`, `types.py`,
  `evaluation/fixtures/base.py`
- Delete: `src/music_decoder/key/api.py`
- Test: `tests/unit/test_dsp_tempwav.py`, `test_midi_synth.py`, `test_synth_plucked.py`, `test_assets.py`,
  `test_api_analyze.py`, `test_chord_detection_api.py`, `test_evaluation_fixture_synthetic.py`

**Interfaces:**
- Produces: `dsp.tempwav.write_wav_pcm16(path: Path, audio: npt.NDArray[Any], sr: int, *, peak: float | None =
  None) -> None` (with `peak`, scales so the absolute maximum is `peak`, a silent signal divides by 1.0; then writes
  `(audio * 32767).astype(np.int16)`); `synth.resolve_soundfont_path() -> Path | None` with
  `_resolve_soundfont_path = resolve_soundfont_path` kept; `recognize_chords(samples, sr, *, beat_grid,
  chroma=None)`.

- [ ] **Step 1: Failing tests.** `write_wav_pcm16(p, x, 22050, peak=0.9)` writes int16 with
  `abs(max) == int(0.9 * 32767)` for a nonzero `x` and all zeros for a silent `x`.
  `synth.resolve_soundfont_path is synth._resolve_soundfont_path`. In `test_api_analyze.py`: the mocked
  `recognize_chords` receives `chroma` identical (`is`) to what the mocked `compute_chroma` returned. In
  `test_chord_detection_api.py`: with `chroma=` given, `compute_chroma_with_hpss` is not called.
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement** per spec 6.3, keeping in the three WAV writers the exact statement order and casts they
  have today (read all three first; if one differs in a cast, keep its cast at the call site). The lazy import of
  the soundfont resolver inside `fluid.py` and `cli/main.py` stays lazy (tests patch the `synth` attribute).
  `evaluation/fixtures/synthetic.py` uses `project_root()` from `music_decoder.paths`. Delete `key/api.py`,
  `types.StageEvent`, `FixtureLoader` after grepping.
- [ ] **Step 4: Task tests, then the gate** (the two WAV digests and the analyze digests must be `OK`).
- [ ] **Step 5: Commit** `refactor(io): one WAV writer, one soundfont lookup, chroma computed once`.

### Task 5: CLI

**Files:**
- Modify: `src/music_decoder/cli/main.py`, `compose/arrangement.py` (only to name the aliases if Task 6 has not)
- Test: `tests/unit/test_cli_main.py`, `test_cli_productionize.py`, `test_cli_fetch_models.py`,
  `test_compose_samples.py`

**Interfaces:**
- Consumes: `productionize.config.{ProductionStyle, PopRapLead, PopRapBeat}`, `compose.scoring.{MelodyEngine,
  MelodyPick}`.
- Produces (all private to `cli/main.py`): `_COMPOSE_STYLES = ("arpeggio", "strum", "fingerstyle")`,
  `_tuning_option`, `_format_option`, `_parse_progression(text: str) -> list[ChordSymbol]`,
  `_echo_analysis(result, fmt)`, `_echo_composition(result, fmt)`, `_echo_production(result, fmt)`,
  `_check_style_flags(...)`, `_production_config(style, verse, lead, beat, percussion) -> ProductionConfig`.

- [ ] **Step 1: Failing test.** In `test_cli_main.py`: for each of the seven choice options, the option's
  `click.Choice.choices` equals `get_args` of its library type (for compose style, the same set and the CLI order
  above).
- [ ] **Step 2: Implement** per spec 6.4. The percussion and tempo checks stay in the CLI with their wording.
- [ ] **Step 3: Task tests, the gate, and the whole unit suite.** The harness `cli` section (all `--help` texts
  and error outputs) must be `OK`.
- [ ] **Step 4: Commit** `refactor(cli): choices from the library types, one job per helper`.

### Task 6: Composer model module, guitar and timing primitives

**Files:**
- Create: `src/music_decoder/compose/model.py`, `tests/unit/test_compose_model.py`
- Modify: `compose/api.py`, `compose/scoring.py`, `compose/ml/aesthetics.py`, `compose/arrangement.py`,
  `compose/voicings.py`, `compose/shapes.py`, `compose/fingerstyle.py`, `compose/performance.py`,
  `compose/metrics.py`, `evaluation/compose_musicality.py`, `synth/plucked.py`, `ui/streamlit_app.py`,
  `cli/main.py` (casts only)
- Test: `tests/unit/test_compose_model.py`, `test_compose_voicings.py`, `test_compose_fingerstyle.py`,
  `test_compose_shapes.py`, `test_compose_performance.py`, `test_compose_metrics.py`, `test_compose_api.py`,
  `test_compose_scoring.py`, `test_compose_ml_aesthetics.py`, `test_compose_frozen.py`,
  `test_compose_tune_wiring.py`

**Interfaces:**
- Produces, in `compose/model.py`: `Style = Literal["strum", "arpeggio", "fingerstyle"]` (today's order in
  `arrangement.py:29`), `Sound = Literal["soundfont", "plucked"]`, `MelodyEngine`, `MelodyPick` (moved from
  `scoring.py`, same values and order), `Arrangement` (moved from `api.py` unchanged), and

  ```python
  @dataclass(frozen=True)
  class Piece:
      scale: Scale
      progression: tuple[ChordSymbol, ...]
      bars_per_chord: int
      tempo_bpm: float

      @property
      def n_bars(self) -> int: ...          # len(progression) * bars_per_chord
      @property
      def beat_s(self) -> float: ...        # 60.0 / tempo_bpm
      @property
      def bar_s(self) -> float: ...         # 4.0 * self.beat_s
      def chord_of_bar(self, bar: int) -> ChordSymbol: ...   # progression[bar // bars_per_chord]
  ```
- Produces, in `compose/voicings.py`: `position_pitch(tuning: Tuning, position: TabPosition) -> int`,
  `voiced(chord, frets) -> VoicedChord`, `hashable_tuning(tuning: Tuning) -> Tuning`,
  `voiced_pitches(voicing: VoicedChord, tuning: Tuning) -> list[int]` (sorted), and `moment_playable` (moved from
  `metrics.py`, same signature; `metrics` re-exports it).
- Produces, in `compose/fingerstyle.py`: `EPS_S = 1e-4`, `sounding_at(notes, t)`, `bar_index(t, bar_s) -> int`
  (`int((t + EPS_S) // bar_s)`), `thumb_notes(hand, bar_start_s, beat_s)`.

- [ ] **Step 1: Failing tests** in `test_compose_model.py`: `Piece` for `C:major`, `C G Am F`, 2 bars per chord,
  120 bpm has `n_bars == 8`, `beat_s == 0.5`, `bar_s == 2.0`, `chord_of_bar(3)` is G and `chord_of_bar(7)` is F;
  `compose.api.Arrangement is compose.model.Arrangement`; `compose.scoring.MelodyPick is compose.model.MelodyPick`.
  In `test_compose_voicings.py`: `position_pitch(STANDARD_EADGBE, TabPosition(string=..., fret=3))` for the low E
  string is 43; `voiced_pitches` is sorted; `metrics.moment_playable is voicings.moment_playable`.
  In `test_compose_fingerstyle.py`: `bar_index(1.99995, 2.0) == 1` and `bar_index(1.9, 2.0) == 0`.
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement** per spec 6.5 (first four bullets). Merge only the copies the audit lists as identical
  (compose finding 2); leave `math.floor(t / bar_s + 1e-6)` in `metrics.py:58`, `tabtext.py` and
  `metrics.py:253` alone. `moment_playable` and `voicings._is_playable` share one private span-and-finger helper
  but keep their differing guards (`_is_playable` rejects an empty set and frets above `_MAX_FRET`;
  `moment_playable` rejects two notes on one string and accepts an empty moment). Remove the `TYPE_CHECKING`
  imports of `Arrangement` and the function-level `hand_shape` import in `metrics.py`. Keep private names tests
  import (`_thumb_context`, `_voiced_pitches`, `_sounding_at`, ...) as aliases or thin wrappers. `Piece` is only
  defined here; Task 8 uses it.
- [ ] **Step 4: Task tests, then the gate** (every compose digest `OK`).
- [ ] **Step 5: Commit** `refactor(compose): a model module and one home for guitar and timing helpers`.

### Task 7: Composer shared rules, dead parameters, evaluation duplicates

**Files:**
- Create: `src/music_decoder/compose/rules.py`
- Modify: `compose/melody.py`, `compose/tune.py`, `compose/metrics.py`, `compose/harmony.py`,
  `compose/phrase_tokens.py`, `compose/performance.py`, `compose/ml/__init__.py`, `compose/api.py`,
  `evaluation/compose_musicality.py`, `evaluation/compose_tune.py`
- Test: `tests/unit/test_compose_melody.py`, `test_compose_tune.py`, `test_compose_ml_prior.py`,
  `test_compose_metrics.py`, `test_compose_evaluation.py`, `test_compose_frozen.py`, `test_compose_tune_gates.py`,
  `test_compose_tune_wiring.py`, `test_compose_performance.py`

**Interfaces:**
- Produces, in `compose/rules.py`: `FORBIDDEN_INTERVALS` (`{6, 10, 11}`), `FIFTH = 7`, `cadence_pc`,
  `final_target`, `smooth`, `feasible_sets`, `prior_target`, `prior_bonus(candidate: int, target: int) -> float`
  (exactly `PRIOR_WEIGHT * math.exp(-min(r, 12 - r) / PRIOR_WIDTH)` with `r = (candidate - target) % 12`),
  `check_allowed(...)` (the `allowed_pitches` argument checks, same messages), `bar_candidates(...)`, `arch`,
  `sign`. Signatures are those of the functions being moved; read `melody.py` and `tune.py:28-35` for them.
  `melody.py` re-exports every moved name under its old name (including the underscore names tests import).

- [ ] **Step 1: Failing tests.** `test_compose_melody.py`: `melody._prior_target is rules.prior_target`;
  `rules.prior_bonus(60, 60) == PRIOR_WEIGHT` and `prior_bonus(66, 60)` equals the formula for `r = 6`.
  `test_compose_evaluation.py`: `edge_inputs() == _progression_inputs(EDGE_PROGRESSIONS, EDGE_SEEDS)`.
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement** per spec 6.5 (`rules.py`, dead parameters, evaluation duplicates). In `melody.py` the
  bonus is added (`score += prior_bonus(...)`); in `tune.py` it is `f *= math.exp(prior_bonus(...))`; keep both.
  `MAX_LEAP` and `HARMONY_EXPONENT` stay in `tune.py`. Leave `metrics.final_resolution` computing its rule
  inline (it is the independent check on the generators). For the dead parameters, grep each one in `tests/`
  first: remove the parameter only if no test passes it; otherwise leave it and say so in the commit message.
  The leap counters in `metrics.py:124-155` become one helper only if `abs(i) >= 5` and `abs(i) > _FIFTH` stay
  expressed as two thresholds of the same comparison (they are not the same threshold).
- [ ] **Step 4: Task tests, then the gate.**
- [ ] **Step 5: Commit** `refactor(compose): the engines share one rules module; unused parameters removed`.

### Task 8: `compose_with_options`, `Piece` in `api.py` and `scoring.py`

**Files:**
- Modify: `src/music_decoder/compose/api.py`, `compose/scoring.py`, `compose/manifest.py`,
  `productionize/api.py` and `productionize/song.py` (the take file names only)
- Test: `tests/unit/test_compose_api.py`, `test_compose_scoring.py`, `test_compose_tune_wiring.py`,
  `test_compose_phrase_pick.py`, `test_compose_ml_prior.py`, `test_compose_arrangement.py`, `test_cli_main.py`,
  `test_productionize_api.py`

**Interfaces:**
- Consumes: `compose.model.Piece`.
- Produces: `compose.manifest.MIDI_NAME = "composition.mid"` (used by `compose/api.py` and `productionize/api.py`;
  `productionize/song.py` uses `MANIFEST_NAME`); `scoring.validate_pick(melody_pick: str, melody_engine: str) ->
  None` raising today's `scoring.py:125-128` messages; in `api.py` a frozen `_Options` dataclass (every resolved
  option of `compose_with_options`: style, sound, candidates, rank_audio, melody_model, melody_engine,
  melody_pick, tuning, out_dir, seed as given) built by `_resolve_options(...)`, and `_take_folder`,
  `_render_wav`, `_ascii_tab`, `_metadata`; in `scoring.py` `_part_terms(...)` returning the identity, above,
  shape-move and fallback terms.

- [ ] **Step 1: Failing tests.** `test_compose_scoring.py`: `validate_pick("phrase", "rules")` raises
  `ValueError` with today's message; `validate_pick("bands", "rules")` and `("phrase", "tune")` return `None`.
  `test_compose_api.py`: `_resolve_options` for `style="strum"` with `candidates=None` gives the same resolved
  values `compose_with_options` records in `metadata` today (read the test file's existing metadata assertions
  and mirror them); `manifest.MIDI_NAME == "composition.mid"`.
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement** per spec 6.5 (the `compose_with_options` and `scoring.py` bullets).
  - `compose_with_options` keeps its signature and this order of effects: resolve options, load the phrase model,
    draw the seed, load AMT, arrange or re-rank, claim the folder, write MIDI, WAV, tab, manifest.
  - The writers stay in `api.py` and call `render_wav`, `time` and `MAX_FOLDER_CLAIMS` as module globals.
  - The `api.py:140-144` check and the `scoring.py` check become calls to `validate_pick`, each at its current
    place and under its current condition (the `api.py` one only for fingerstyle); if the two messages differ,
    the one the user sees first today must still be the one raised. Check `tests/` for the pinned wording.
  - Inside `api.py` and `scoring.py`, functions that take `(scale, progression, bars_per_chord, tempo_bpm)` and
    are private, or public but called only within these two modules, take a `Piece` instead. Public functions
    that tests, the CLI, `evaluation/` or `scripts/` call keep their signatures and build the `Piece` at the top.
  - `Piece.bar_s` / `beat_s` may replace only `4.0 * 60.0 / tempo_bpm`-shaped and `60.0 / tempo_bpm` expressions.
    `api.py:256` and `api.py:756` (`... * 4 * 60.0 / tempo_bpm`) stay verbatim.
  - In `scoring.py` each branch keeps its summation order: rules branch identity, above, the melody terms,
    shape moves, fallback; tune branch identity, above, shape moves, fallback, melody.
  - Leave the strum/arpeggio accompaniment being rebuilt in `build_midi` as it is.
- [ ] **Step 4: Task tests, the gate, and the whole unit suite.**
- [ ] **Step 5: Commit** `refactor(compose): compose_with_options is orchestration over small steps`.

### Task 9: Renderer helpers, strings, piano, drums, mix signatures

**Files:**
- Modify: `src/music_decoder/productionize/verse.py`, `song.py`, `poprap.py`, `boombap_beat.py`, `samples.py`,
  `dsp.py`, `mix.py`, `poprap_mix.py`, `master.py`, `qc.py`, `config.py` (`PianoConfig.source_rate` only),
  `api.py` (the piano pre-fetch only), `instruments/strings.py`, `instruments/fluid.py`, `instruments/drums.py`,
  `instruments/percussion.py`, `instruments/piano.py`
- Test: `tests/unit/test_productionize_verse.py`, `_boombap_beat.py`, `_samples.py`, `_drums.py`, `_percussion.py`,
  `_piano.py`, `_strings.py`, `_synths.py`, `_mix.py`, `_poprap.py`, `_poprap_mix.py`, `_boombap_mix.py`,
  `_dsp.py`, `_master.py`, `_qc.py`, `_api.py` (all prefixed `tests/unit/test_productionize`)

**Interfaces:**
- Produces: `verse.fold_up(pc: int, low: int) -> int` (`low + (pc - low) % 12`), with `boombap_beat.fold_bass`,
  `verse._fold_up`, `song._fold` and `poprap._fold` as aliases where tests or spikes import them, deleted
  otherwise; `samples.note_name` as the one note-name function (`verse.pitch_name = note_name`);
  `dsp.onset_start(level: npt.NDArray[np.float64], threshold: float, pre_roll: int) -> int`;
  `dsp.as_stereo(audio: Audio) -> Audio`; `mix.mono_low_end(mix: Audio, cutoff_hz: float, order: int, sr: int)`;
  `mix.fade_out(mix: Audio, seconds: float, curve: float, sr: int)`; in `poprap_mix.py`
  `_piano(notes, n, song, cfg, store, *, pedal: bool) -> npt.NDArray[np.float64]` (mono),
  `piano_lead_refs(song: PopRapSong, cfg: PopRapConfig) -> list[SampleRef]`, `_kick_envelope(kick_times,
  release_s, n, sr)`, `_place_riser(...)`; in `poprap.py` `_riser_hit(...)`.

- [ ] **Step 1: Failing tests.** `fold_up(0, 28) == 36`, `fold_up(4, 28) == 28`, `fold_up(3, 28) == 39`, and
  `boombap_beat.fold_bass is verse.fold_up`. `dsp.onset_start(np.array([0, 0, .5, 1.0]), 0.25, 1) == 1` and `== 0`
  for an all-zero level. `dsp.as_stereo` on an `(n, 1)` array returns `(n, 2)` with equal columns and returns an
  `(n, 2)` array unchanged. `mix.fade_out(x, 0.5, 2.0, sr)` equals today's `fade_out(x, replace(MixConfig(),
  fade_out_s=0.5, fade_out_curve=2.0), sr)` (compute the expected array with the old expression inline in the
  test). `_piano(..., pedal=False)` for an empty note list returns zeros of length `n`.
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement** per spec 6.6 (first five bullets and the dead parameters).
  - The three onset-trim sites pass their own config field names to `dsp.onset_start`; keep each site's
    comparison exactly (`level > thr * level.max()`).
  - `render_strings` calls `fluid.render_notes(song.strings, cfg.program, song.grid.tempo_bpm, soundfont,
    cfg.fluidsynth_gain, work_dir, "strings", sr, n_samples)` then filters and fades as today; the `fluidsynth`
    not-found check and its message stay. `write_strings_midi` and `strings.fluidsynth_command` remain for the
    tests.
  - `_piano`: `tail_start_s = song.body_s if pedal else 0.0`; returns mono for both. `_render_lead` keeps its
    current operation order.
  - In `_render_drums` and `_render_boombap_drums` extract only the kick envelope and the riser; the per-kind
    branches and the hit list order are untouched, and both functions keep their names and signatures.
  - `mix.finish` still takes `MixConfig` and passes the numbers down.
  - Remove `PianoConfig.source_rate` and the unused `ffmpeg` parameters after grepping `tests/`.
- [ ] **Step 4: Task tests, then the gate** (every render digest `OK`, including `TRAP_DIGESTS` in
  `test_productionize_poprap_mix.py`).
- [ ] **Step 5: Commit** `refactor(productionize): shared helpers, one piano voice, strings through the fluid renderer`.

### Task 10: `TakeInfo`, lead and beat specs, `productionize/api.py`

**Files:**
- Create: `src/music_decoder/productionize/take.py`
- Modify: `productionize/song.py`, `poprap.py`, `poprap_mix.py`, `config.py`, `api.py`, `qc.py` (the two Literal
  aliases)
- Test: `tests/unit/test_productionize_song.py`, `_api.py`, `_poprap.py`, `_poprap_mix.py`, `_config.py`, `_qc.py`,
  `tests/unit/test_cli_productionize.py`

**Interfaces:**
- Produces, in `take.py`:

  ```python
  @dataclass(frozen=True)
  class TakeInfo:
      tempo_bpm: float | None
      progression: tuple[ChordSymbol, ...] | None
      scale: Scale | None
      title: str | None
      key: str | None
      def with_overrides(self, *, progression: str | None, key: str | None) -> TakeInfo: ...
      def as_kwargs(self) -> dict[str, Any]: ...   # the five fields, today's dict key order
  ```
  plus `read_take(midi_path: Path) -> TakeInfo` (today's `manifest_kwargs` logic), and the key-tag helpers moved
  from `song.py` (`parse_key_tag` and friends). `song.manifest_kwargs(path)` stays and returns
  `read_take(path).as_kwargs()`; `song.py` re-exports the moved names. Field types must match what
  `manifest_kwargs` returns today: read it first and correct the annotations above if they differ.
- Produces, in `qc.py`: `DrumGrid = Literal["8th", "16th"]`, `SectionJoins = Literal["bar", "first_beat"]`.
- Produces, in `config.py` beside `beat_config`: the beat's master-loudness override and section-join mode,
  returned with the beat's config so `api.py` has no `beat == "boom-bap"` test.
- Produces, in `poprap_mix.py`: frozen `_LeadSpec` and `_LEADS: dict[PopRapLead, _LeadSpec]`.
- Produces, in `api.py`: frozen `_Delivery(tail_s, drum_grid, check_beat_jitter, section_joins, mp3_guard)`,
  `_metadata(...) -> dict[str, Any]`, `_productionize_boombap(...)`, `_guard_mp3_peak(...)`.

- [ ] **Step 1: Failing tests.** `test_productionize_song.py`: `read_take(path)` on the fixture the existing
  `manifest_kwargs` tests use equals a `TakeInfo` whose `as_kwargs()` equals `manifest_kwargs(path)`;
  `TakeInfo(...).with_overrides(progression="Dm G", key="Dm")` gives the same five values `_override_kwargs`
  gives today for the same input (mirror an existing `_override_kwargs` test). `test_productionize_poprap_mix.py`:
  `set(_LEADS) == set(get_args(PopRapLead))`. `test_productionize_api.py`: the report JSON's metadata keys for a
  boom-bap and a pop-rap run are, in order, exactly today's (copy the two key lists from `api.py:231-244` and
  `297-311` into the test).
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement** per spec 6.6 (the `_LEADS`, `TakeInfo`, `poprap_form` and `api.py` bullets).
  - `_override_kwargs` becomes `TakeInfo.with_overrides`; the two title builders are not merged
    (`manifest_kwargs` builds from the raw string and keeps flats).
  - `song_from_midi` and `poprap_song` keep their keyword signatures; `api.py` calls them with
    `**info.as_kwargs()` or explicit keywords.
  - `poprap_form` builds `PopRapSection(...)` directly with a running `start`; its `type: ignore` goes.
  - `run_qc` keeps its positional and keyword call shape (a test spy reads `args[5]` and
    `kwargs["section_joins"]`). `master`, `run_qc`, `mp3_true_peak_dbtp`, `SampleStore`, `render_poprap_mix` and
    `_check_name` are still looked up as `api` module globals at call time.
  - The MP3-guard loop moves to `_guard_mp3_peak` unchanged.
- [ ] **Step 4: Task tests, then the gate.**
- [ ] **Step 5: Commit** `refactor(productionize): typed take info, one delivery profile per style`.

### Task 11: `song.py` split, `song_from_midi`, `run_qc`

**Files:**
- Create: `src/music_decoder/productionize/hisaab.py`
- Modify: `productionize/song.py`, `config.py` (the Hisaab constants move out, re-exported), `qc.py`,
  `productionize/__init__.py`
- Test: `tests/unit/test_productionize_song.py`, `_verse.py`, `_qc.py`, `_api.py`, `_config.py`, `_mix.py`

**Interfaces:**
- Produces: `hisaab.hisaab_song(...)` and `hisaab._hisaab_notes` with the `HISAAB_*` constants; `song.hisaab_song`
  and `config.HISAAB_*` still importable. In `song.py`: `_verse_material(parts, cfg) -> _VerseMaterial` (frozen
  dataclass holding what `song.py:393-423` prepares) and `_section_piano(section, t0, material, cfg) ->
  list[NoteEvent]`. In `qc.py`: one private function per check group, each `-> list[Check]`.

- [ ] **Step 1: Failing tests.** `song.hisaab_song is hisaab.hisaab_song`; `config.HISAAB_BARS` (or whichever
  constant the tests import today) is the object in `hisaab.py`. `test_productionize_qc.py`: the list of check
  names from `run_qc` on the existing fixture equals today's list in order (record it from the current code into
  the test before refactoring).
- [ ] **Step 2: Run them; the identity tests fail, the order test passes** (it is a pin).
- [ ] **Step 3: Implement** per spec 6.6 (last two bullets). Avoid an import cycle: `hisaab.py` imports the types
  from `song.py`, and `song.py` re-exports `hisaab_song` with a lazy module `__getattr__` or by importing at the
  bottom; pick whichever passes `mypy --strict` and say which in the commit message. `_hisaab_notes` is moved
  with its body untouched. In `song_from_midi` notes are appended in today's order (the final sort is stable, so
  ties keep insertion order). The 4/4 literals (`4.0 * beat`, `bar_s / 16.0`) stay.
- [ ] **Step 4: Task tests, the gate, and the whole unit suite.**
- [ ] **Step 5: Commit** `refactor(productionize): song.py split by job; QC as a list of check groups`.

### Task 12: Docs, baseline removal, final verification

**Files:**
- Modify: `docs/architecture-technical.md`, `docs/usage.md` (only where a moved module or removed setting is
  named), `scripts/refactor_digests.py` (docstring: how to use it for the next refactor)
- Delete: `scripts/refactor_digests.baseline.json`

- [ ] **Step 1: Final check against the baseline.** `scripts/refactor_digests.py check` prints `OK`.
- [ ] **Step 2: Update the docs** for the new modules (`compose/model.py`, `compose/rules.py`,
  `productionize/take.py`, `productionize/hisaab.py`) and removed settings. Grep the docs for every deleted or
  moved name.
- [ ] **Step 3: Delete the baseline file**; make `check` print a clear message when no baseline exists.
- [ ] **Step 4: Full verification.** `ruff check src tests scripts`, `mypy --strict src`,
  `pytest -q -n 6 -p no:cacheprovider tests/unit tests/integration` (integration tests that need downloads may
  skip; report the counts).
- [ ] **Step 5: Commit** `docs: architecture after the refactor; digest baseline removed`.

### Task 13: Thorough end-to-end verification against master (added 2026-12-03 at the user's request)

The user asked that everything be tested thoroughly once all changes are in. This task adds no code to `src/`; it
proves, with real assets and against the unchanged master code, that the branch behaves exactly as master does.

**Files:**
- Create: `scripts/refactor_compare_master.py` (kept, like the digest script; documented as a refactoring tool)
- Report only: results go in the task report and the final summary

**Interfaces:**
- Consumes: master at `7d55f2a`, run from a temporary `git worktree` with `PYTHONPATH=<worktree>/src` so the
  editable install's `src/` is not used; the branch run as installed.

- [ ] **Step 1: Every automated suite.** On the branch head, one at a time (never two heavy jobs together):
  `ruff check src tests scripts`; `mypy --strict src`; `pytest -q -n 6 -p no:cacheprovider tests/unit`;
  `pytest -q -p no:cacheprovider tests/integration` (analyze and compose e2e, regression);
  `MUSIC_DECODER_PRODUCTION_E2E=1 pytest -q -p no:cacheprovider tests/integration/test_productionize_e2e.py`
  (real samples, every lead and beat; about 3 GB per render, run serially);
  `MUSIC_DECODER_ML_E2E=1 pytest -q -p no:cacheprovider tests/integration/test_compose_ml_e2e.py` (real
  Audiobox and AMT models). Record each summary line; a skip must name its reason.
- [ ] **Step 2: Composer, 100 real takes.** For every row of
  `compose-samples/2026-12-02-100-rap-hooks/plan.csv` (composed on master `7d55f2a` on 2026-12-02), re-run the same
  `music-decoder compose` command on the branch into a temporary directory and compare with the stored take:
  `composition.mid` bytes, `composition.json` (all keys except none — it must be byte-identical; if a field holds a
  timestamp or path, name it and compare the rest), and the WAV samples. Expected: 100 of 100 identical.
- [ ] **Step 3: Composer option matrix, master vs branch.** In `refactor_compare_master.py`, run
  `compose_with_options` on master (worktree) and on the branch for: every style × both sounds × both engines ×
  both picks where valid × `--rank-audio` × `--melody-model amt` × three tunings × 3 seeds (skip invalid
  combinations as the library rejects them; record the error text on both sides and compare it too). Compare
  MIDI bytes, manifest text, tab text and WAV samples. Expected: all identical.
- [ ] **Step 4: Renderer with real samples, master vs branch.** Take three stored takes from Step 2 (one major, one
  minor, one 8-chord loop) and run `music-decoder productionize` on master and on the branch for: boom-bap with
  each `--verse`; boom-bap with `--percussion shaker --percussion congas@1,6`; pop-rap with each `--lead` × each
  `--beat`; pop-rap `--tempo 96`; a `--key`/`--progression` override; and `--hisaab`. Compare the master WAV
  samples, MP3 bytes, every stem, the raw mix and the JSON report (QC rows included). Expected: all identical.
- [ ] **Step 5: Analysis on real audio, master vs branch.** Run `music-decoder analyze --format json` on every WAV
  in `~/.music-decoder/yt_cache/` and on the synthetic fixtures, with `--full-mix` and with
  `--solo-guitar --no-separation`, on master and on the branch. Compare the JSON with the key's correlation and
  margin excluded (known run-to-run noise in madmom's CNN); every other field must be identical. Also confirm the
  missing-file case now prints `Error: ...` with exit 1 on the branch (and record master's traceback).
- [ ] **Step 6: CLI smoke.** `music-decoder doctor`, every subcommand's `--help`, `fetch-samples --help`,
  `fetch-models --help`, and the Streamlit UI module import (`python -c "import music_decoder.ui.streamlit_app"`).
- [ ] **Step 7: Report.** A table of every check with its result and counts; any difference is investigated to its
  cause and either fixed (new commit, then re-run the affected steps) or, if it is master's own nondeterminism,
  demonstrated by running master twice. Remove the worktree (`git worktree remove`) when done. Commit the script:
  `test(refactor): master-vs-branch comparison over real takes, samples and audio`.
