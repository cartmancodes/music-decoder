# Pop-rap boom-bap beat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `music-decoder productionize TAKE --style pop-rap --beat boom-bap [--lead piano] [--tempo 88]` renders the spike's boom-bap beat (`spikes/boombap-beat/`) as a real feature, with the trap beat and the boom-bap style unchanged.

**Architecture:** The beat is a second drum layer for the pop-rap pipeline. A frozen `BoomBapBeatConfig` hangs off `PopRapConfig`, and `beat_config(cfg)` turns a `beat="boom-bap"` config into the effective one (4-bar intro, the beat's mix levels, the sidechain depth). Pure data lives in `productionize/boombap_beat.py` (hits, bass plan, walk-down). The sounds live in `instruments/boombap_kit.py`. `poprap_mix` branches on `cfg.beat`. QC gets one switch for the section joins. `--tempo` re-times the `ComposerParts` in memory.

**Tech Stack:** Python 3.11, numpy, scipy.signal, click, pytest; ruff and `mypy --strict`.

**Spec:** `docs/superpowers/specs/2026-11-26-poprap-boombap-beat-design.md`

## Global Constraints

- The trap beat and the boom-bap style must not change. Their renders, stems and QC results stay bit-identical, and existing tests pass unchanged.
- Never alter the melody (pitches, onsets relative to the beat) or the chords. `--tempo` scales time only.
- None of the reference's audio, and no new samples or downloads. Every sound of the beat is synthesised.
- The committed `spikes/boombap-beat/sounds.py` and `render.py` are the source of truth for every constant. Copy them exactly (the kick's pitch is `42 + 50 * exp(...)`, as committed).
- Mix levels (dBFS) with the boom-bap beat:
  - buses: drums -14.0, bass ("808" bus) -15.0, pad -26.0, pluck -27.0, fx -31.0
  - leads: piano -17.5, guitar -17.5, synth -16.0 (see the ruling below)
  - processing: `peak_ratio` 5.0, drums plate send 0.03, sidechain depth 0.4
  - master: -12.0 LUFS
- **Ruling (planner):** the spec gives synth -16.5, but its stated rule is "keep the trap's relation to the drums". Trap synth is -16.5 against drums -14.5, which is +2.0 dB, so the rule gives -16.0 against drums -14.0. Guitar -17.5 follows the same rule. I use -16.0. If that is wrong, the synth lead sits 0.5 dB loud; it is one config value.
- If an acceptance render fails a judged QC check, stop and report it. Never widen a range.
- Never stage `out/` or `compose-samples/`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Gates: `make test-fast`, `make lint`, and `mypy --strict src` pass at the end of every task.

## Review Focus

1. **`--tempo` with a bad value** (0, negative, or the take's own tempo). 0 or negative must raise `ProductionError` ("tempo must be positive"), never divide by zero. The take's own tempo must give exactly the same notes. Test in Task 6.
2. **A take whose pass is not 4 bars** (the Hisaab take is a 16-bar pass, and 2-bar passes exist). The bass plan's `b % 4` counts bars within the section, not within the pass. The walk scale still comes from `pass_bar(next bar)`. Test in Task 3.
3. **A section boundary right after a walk or pickup bar.** The next bar is the verse's break bar or the outro: no pickup or walk may sound into a bar without drums. Test in Task 3.
4. **A `PopRapConfig(beat="boom-bap")` with a custom `form`** (e.g. the tests' short form). `beat_config` must keep `section_target_bars` and `outro_bars` and set only the intro. Applying it twice must give the same config. Test in Task 4.
5. **`--beat boom-bap` with `--style boom-bap`** is ignored, as `--lead` is. **`--tempo` with `--style boom-bap`** is a usage error. The library's `productionize(..., tempo_bpm=...)` with the boom-bap style raises `ProductionError`. Tests in Tasks 6 and 7.

---

### Task 1: Pin the trap render, add the beat config

**Files:**
- Modify: `src/music_decoder/productionize/config.py` (pop-rap section, after `PopRapMixConfig`)
- Modify: `src/music_decoder/productionize/__init__.py` (export `PopRapBeat`, `BoomBapBeatConfig`)
- Test: `tests/unit/test_productionize_poprap_mix.py`, `tests/unit/test_productionize_config.py`

**Interfaces:**
- Produces: `PopRapBeat = Literal["trap", "boom-bap"]`, `PopRapConfig.beat: PopRapBeat = "trap"`, `PopRapConfig.boombap: BoomBapBeatConfig = BoomBapBeatConfig()`. Fields of `BoomBapBeatConfig`:
  - pattern: `kick_steps=(0, 7, 8)`, `snare_steps=(4, 12)`, `snare_gain=0.8`, `hat_steps=(2, 6, 10, 14)`, `hat_gain=0.07`, `crash_gain=0.35`
  - intro: `intro_bars=4`, `intro_hats_from_bar=2`, `intro_hat_gain=0.3`
  - bass: `bass_low=31`, `bass_steps=4`, `intro_bass_gain=0.8`, `pickup_step=14`, `walk_step=12`, `note_steps=2`
  - bass sound: `bass_harmonics_db=(0.0, -5.0, -17.0, -24.0, -23.0, -32.0)`, `bass_attack_s=0.02`, `bass_release_s=0.012`, `bass_glide_s=0.03`
  - mixing: `sidechain_depth=0.4`, `mix: PopRapMixConfig` (drums -14.0, sub -15.0, pad -26.0, pluck -27.0, fx -31.0, lead_guitar -17.5, lead_synth -16.0, lead_piano -17.5, peak_ratio 5.0, drums_plate_send 0.03; every other field at the `PopRapMixConfig` default)
  - master: `target_lufs=-12.0`

- [ ] **Step 1: Record the trap fingerprint on the untouched code.** Write `test_trap_render_is_unchanged(rendered)`. It hashes `result.mix.mix` and every stem with sha256 over `np.ascontiguousarray(x, dtype=np.float64).tobytes()`, and asserts the digests equal a dict of constants. Run it once with the constants empty, paste the printed digests in, and run again. This is a characterization test, so it passes on master by design; it guards every later task.
- [ ] **Step 2: Write `test_boombap_beat_config_defaults`.** It asserts every value listed above. It also asserts `PopRapConfig().beat == "trap"`, and that `BoomBapBeatConfig().mix.lead_piano_peak_ratio == PopRapMixConfig().lead_piano_peak_ratio`.
- [ ] **Step 3: Run it.** Expected: FAIL, ImportError on `BoomBapBeatConfig`.
- [ ] **Step 4: Add the dataclass, the literal and the two fields.** Give each group a one-line comment naming the spike measurement it comes from.
- [ ] **Step 5: Run both tests, then `make test-fast lint`.** Expected: PASS.
- [ ] **Step 6: Commit.** Message: `feat(productionize): boom-bap beat config for pop-rap`.

### Task 2: The kit's sounds

**Files:**
- Create: `src/music_decoder/productionize/instruments/boombap_kit.py`
- Test: `tests/unit/test_productionize_boombap_kit.py`

**Interfaces:**
- Produces, each returning a mono `Audio` peak-normalised to 1:
  - `kick(sr: int) -> Audio`: 0.5 s
  - `snare(sr: int, rng: np.random.Generator) -> Audio`: 0.3 s
  - `hat(sr: int, rng: np.random.Generator) -> Audio`: 0.06 s
  - `bass(pitch: float, length_s: float, sr: int, cfg: BoomBapBeatConfig, start_pitch: float | None = None) -> Audio`: `length_s + 0.08` s, normalised before the envelope, as in the spike

Bodies are `spikes/boombap-beat/sounds.py`, copied exactly; the bass reads its harmonics and times from `cfg`. Keep the spike's `scipy.signal.butter`/`sosfilt` calls, not `dsp.butter`, so the numbers match.

- [ ] **Step 1: Write the tests.**
  - `test_kick_pitch_falls_from_92_to_about_40_hz`: instantaneous frequency (from the phase of the analytic signal, or zero crossings over 10 ms windows) is 92 ±3 Hz at 0 ms, 45-60 Hz at 60 ms, and 40-45 Hz at 130 ms.
  - `test_kick_level_is_flat_then_gone`: RMS over a 10 ms window, relative to 50 ms, is within 1.5 dB at 130 ms, -19 ±3 dB at 200 ms, and -30 ±4 dB at 300 ms.
  - `test_snare_is_20_db_down_by_about_110_ms`: a 10 ms RMS at 110-130 ms is at least 18 dB under the 0-10 ms window, and 0.3 s long.
  - `test_snare_and_hat_are_reproducible_per_seed`: same seed gives the same array, a different seed gives a different one.
  - `test_bass_second_harmonic_is_5_db_down`: 1 s at MIDI 35 (B1, 61.7 Hz); the FFT peak at 2f is -5 ±0.5 dB of the one at f.
  - `test_bass_stops_after_its_length`: after `length_s + 0.06` the level is at least 40 dB under the held part.
  - `test_bass_glides_from_start_pitch`: with `start_pitch=pitch+5`, the first 10 ms sits above `pitch` and from 150 ms on it sits at `pitch`.
  - `test_kit_matches_the_spike`: if `spikes/boombap-beat/sounds.py` exists (skip otherwise), it is loaded via `importlib.util.spec_from_file_location`. `kick`, `snare` (rng seed 5), `hat` (seed 5) and `bass(35, 0.5, …)` equal the spike's with `np.testing.assert_array_equal`.
- [ ] **Step 2: Run them.** Expected: FAIL, ModuleNotFoundError.
- [ ] **Step 3: Implement the four functions.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** Message: `feat(productionize): boom-bap kit sounds (kick, snare, hat, bass)`.

### Task 3: The beat as data: hits, bass plan, walk-down

**Files:**
- Create: `src/music_decoder/productionize/boombap_beat.py`
- Modify: `src/music_decoder/productionize/poprap.py` (rename `_is_drum_bar` to the public `is_drum_bar`; trap code keeps calling it)
- Test: `tests/unit/test_productionize_boombap_beat.py`

**Interfaces:**
- Consumes: `PopRapSong`, `DrumHit`, `is_drum_bar(section, b) -> bool` from `poprap.py`; `BoomBapBeatConfig`, `TrapDrumsConfig` (for `hat_pan`, `crash_pan`, `riser_gain`).
- Produces:
  - `boombap_hits(song: PopRapSong, beat: BoomBapBeatConfig, drums: TrapDrumsConfig, *, riser_bars: int) -> list[DrumHit]`, sorted by time. The snare is kind `"clap"` with velocity `beat.snare_gain`. Hats have velocity `beat.hat_gain` or `beat.intro_hat_gain`. The crash keeps velocity 1.0; its gain is applied when the sound is rendered.
  - `@dataclass(frozen=True) class BassNote: start_s: float; length_s: float; pitch: int; gain: float = 1.0; from_pitch: int | None = None`
  - `bass_notes(song: PopRapSong, beat: BoomBapBeatConfig) -> list[BassNote]`
  - `walk_into(root: int, scale: frozenset[int]) -> tuple[int, int]`: (far, near). far is `root + 5`, or `root + 7` if `(root + 5) % 12` is not in `scale`. near is `root + 1`, or `root + 2` if `(root + 1) % 12` is not in `scale`.
  - `fold_bass(pitch: int, low: int) -> int`: `low + (pitch - low) % 12`

`boombap_hits` and `bass_notes` follow `boombap_hits` and `render_drums` in `spikes/boombap-beat/render.py` line for line. Two differences:
- the walk's scale is `song.parts.harmonies[song.pass_bar(next_b)].scale`, not the spike's key scale;
- the gains come from `beat`.

The intro bass note uses `intro_bass_gain`. Pickups and walks in the intro use 1.0, as in the spike.

- [ ] **Step 1: Write the tests.** Build songs with a `_song(tmp_path, n_chords, bars_per_chord, tempo)` helper like `test_productionize_poprap_mix._song`. Form: `PopRapFormConfig(intro_bars=4, intro_hats_from_bar=2, section_target_bars=8, outro_bars=1)`.
  - `test_drum_bar_plays_kick_0_7_8_snare_4_12_hats_2_6_10_14`: the 16th steps of hook bar 0, per kind.
  - `test_no_ghosts_rolls_or_open_hats`: no `open_hat`; verse bars carry exactly 4 hats; every clap's velocity is 0.8.
  - `test_intro_has_8th_hats_from_bar_2_and_no_kick_or_snare`.
  - `test_verse_break_bar_and_outro_are_silent`: no hits and no bass notes in the verse's last bar or the outro, apart from the crash and the riser.
  - `test_crash_on_first_bar_of_crash_sections_and_one_riser`.
  - `test_bass_root_on_steps_0_to_3_in_every_drum_and_intro_bar`: start at the bar, `length_s == 4 * step_s`, pitch `fold_bass(bar_roots[pass_bar(b)], 31)` in 31-42; intro gain 0.8, otherwise 1.0.
  - `test_pickup_on_14_when_b_mod_4_is_1_or_3`: pitch is the next bar's folded root, length 2 steps.
  - `test_walk_on_12_and_14_when_b_mod_4_is_2`: (far, near) from `walk_into(next_root, harmonies[pass_bar(b + 1)].scale)`; the near note has `from_pitch == far`.
  - `test_no_pickup_or_walk_into_a_bar_without_drums`: the verse's second-to-last bar, if `b % 4` would allow one, and hook 2's last bar (Review Focus 3).
  - `test_walk_into_uses_the_given_scale`: `walk_into(35, B Phrygian {11, 0, 2, 4, 6, 7, 9})` gives `(40, 36)` (E, C), as the reference plays it. With `{11, 1, 3, 4, 6, 8, 10}` (B major) it gives `(40, 37)`. With a scale missing E it gives `(42, 36)`.
  - `test_bass_plan_counts_bars_in_the_section_with_a_2_bar_pass`: a 2-chord, 1-bar-per-chord take. Walks fall on section bars 2, 6, …, and each walk's scale is that of `pass_bar(b + 1)` (Review Focus 2).
  - Agreement with the spike is tested on the rendered stems in Task 4.
- [ ] **Step 2: Run them.** Expected: FAIL, ModuleNotFoundError.
- [ ] **Step 3: Implement the module and the rename.**
- [ ] **Step 4: Run them, then `make test-fast`.** Expected: PASS, and the trap fingerprint is unchanged.
- [ ] **Step 5: Commit.** Message: `feat(productionize): boom-bap beat pattern and bass plan`.

### Task 4: Render the beat in the pop-rap mix

**Files:**
- Modify: `src/music_decoder/productionize/config.py` (add `beat_config`)
- Modify: `src/music_decoder/productionize/poprap.py` (`poprap_song` lays out the form of `beat_config(cfg)`)
- Modify: `src/music_decoder/productionize/poprap_mix.py`
- Test: `tests/unit/test_productionize_poprap_mix.py`, `tests/unit/test_productionize_config.py`

**Interfaces:**
- Consumes: Task 2's kit and Task 3's `boombap_hits`, `bass_notes`.
- Produces:
  - `beat_config(cfg: PopRapConfig) -> PopRapConfig`. For `beat == "trap"` it returns `cfg` itself (`is`). For `"boom-bap"` it returns `cfg` with:
    - `form` with only `intro_bars` and `intro_hats_from_bar` replaced from `cfg.boombap`
    - `mix = cfg.boombap.mix`
    - `drums` with only `sidechain_depth` replaced
  - It is idempotent.
  - `render_poprap_mix` applies `beat_config` on entry, so a direct caller gets the same render as `productionize`. With the boom-bap beat, `MixResult.drum_onsets_s` are the beat's kicks and snares.

Approach:
- Keep `_render_drums` byte-for-byte for trap.
- Add `_render_boombap_drums(song, cfg, buses, progress) -> Audio`, which returns the kick envelope:
  - kick: `kit.kick` at the hit's velocity
  - snare: `kit.snare` with rng stream `_CLAP`
  - hat: `kit.hat(sr, rng) * velocity` with stream `_HAT`
  - crash: `trap.crash(...) * beat.crash_gain` with stream `_CRASH`
  - riser: as trap
  - bass: every `BassNote`, via `kit.bass`, on the `"808"` bus at its gain
  - No `sub_808`. Per-stream indices count as in `_render_drums`, so the snare and hat draws match the spike's.
- Pick the hit function in one helper used for both rendering and onsets: `_hits(song, cfg) -> list[DrumHit]`.
- Extract the kick-envelope marking into a helper only if trap stays bit-identical.

- [ ] **Step 1: Write the tests.**
  - `test_beat_config_trap_is_identity`
  - `test_beat_config_boombap_sets_intro_mix_and_sidechain_only`: a custom form keeps `section_target_bars` and `outro_bars`.
  - `test_beat_config_is_idempotent`
  - `test_boombap_song_has_a_4_bar_intro` (via `poprap_song`)
  - Module fixture `rendered_boombap`: `CFG` with `beat="boom-bap"` and `lead="piano"`, using `fake_lead_store`, so no guitar is needed. Tests on it:
    - `test_boombap_stems_level_at_the_beat_targets`: audible RMS of each stem within 0.1 dB of -14 / -15 / -26 / -27 / -31 / -17.5.
    - `test_boombap_drum_onsets_are_kicks_and_snares`: count and times equal those of the hits' kicks and claps.
    - `test_boombap_808_bus_is_bass_only`: no energy on the 808 stem in the verse's break bar.
    - `test_boombap_render_is_deterministic`
  - `test_trap_render_is_unchanged` (from Task 1) still passes.
  - `test_boombap_mix_matches_the_spike_drums`: skip if `spikes/boombap-beat` or the piano samples are missing. Render take 13030 at 88 bpm through `render_poprap_mix`. Re-time it the way the spike's `retimed()` does, writing a scaled MIDI to `tmp_path` with pretty_midi; `retime_parts` only arrives in Task 6. Use `PopRapConfig(beat="boom-bap", lead="piano")` and the progression and key of Task 8. The drums and 808 stems equal those in `compose-samples/2026-11-26-top-melody-poprap-piano/boombap-clip04-88bpm` within 1e-6 peak difference. If they don't, record the measured difference and fall back to the Task 8 dB comparison as a ruling.
- [ ] **Step 2: Run them.** Expected: FAIL (no `beat_config`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them, then `make test-fast lint` and `mypy --strict src`.** Expected: PASS.
- [ ] **Step 5: Commit.** Message: `feat(productionize): render the boom-bap beat in the pop-rap mix`.

### Task 5: QC: the section-join switch

**Files:**
- Modify: `src/music_decoder/productionize/qc.py` (`run_qc`, the join loop at about lines 370-409)
- Test: `tests/unit/test_productionize_qc.py`

**Interfaces:**
- Produces: `run_qc(..., section_joins: Literal["bar", "first_beat"] = "bar")`. With `"first_beat"`:
  - the last-beat row is added with `passed=None`, the same values, and expected `"not checked: the boom-bap beat's last bar is lighter by design"`;
  - the first-beat row's ratio is `rms(x[end : end + beat]) / rms(x[end - bar : end - bar + beat])`, beat 1 of the section's last bar. It is judged on the same joins, with `cfg.first_beat_ratio`. Its expected text ends `"vs beat 1 of the last bar, where the groove continues"`.

With `"bar"` the output is unchanged, text included.

- [ ] **Step 1: Write the tests.** Use a synthetic `Timeline` stub and WAV, as the existing join tests in this file do.
  - `test_first_beat_joins_report_last_beat_unjudged`: last-beat row `passed is None`.
  - `test_first_beat_join_passes_when_beat_1s_match`: two sections whose bars repeat a loud-beat-1, quiet-beat-4 pattern. Passes with `"first_beat"`; the same audio fails the last-beat check with `"bar"`.
  - `test_first_beat_join_fails_when_the_next_downbeat_is_silenced`: zero the next section's first beat; the first-beat row has `passed is False` (the spec's silenced-beat test).
  - `test_bar_joins_are_unchanged`: the default output equals the output before the change, the row texts included.
- [ ] **Step 2: Run them.** Expected: FAIL (unexpected keyword `section_joins`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** Message: `feat(qc): judge boom-bap section joins against beat 1`.

### Task 6: Re-timing and the API

**Files:**
- Modify: `src/music_decoder/productionize/song.py` (add `retime_parts`)
- Modify: `src/music_decoder/productionize/poprap.py` (`poprap_song(..., retime_bpm: float | None = None)`)
- Modify: `src/music_decoder/productionize/api.py`
- Test: `tests/unit/test_productionize_song.py`, `tests/unit/test_productionize_api.py`

**Interfaces:**
- Produces:
  - `retime_parts(parts: ComposerParts, tempo_bpm: float) -> ComposerParts`. Every melody and accompaniment `start_s`/`end_s` is scaled by `k = (60 / tempo_bpm) / parts.beat_s`, and `beat_s = 60 / tempo_bpm`. Pitches, velocities and every per-bar field are untouched. `tempo_bpm <= 0` raises `ProductionError("tempo must be positive, got …")`.
  - `resolve_poprap_song(..., tempo_bpm: float | None = None)`
  - `productionize(..., tempo_bpm: float | None = None)`. With the boom-bap style it raises `ProductionError("tempo_bpm is for the pop-rap style")`.
- `_productionize_poprap` with `cfg.poprap.beat == "boom-bap"`:
  - masters and checks with `replace(cfg.master, target_lufs=cfg.poprap.boombap.target_lufs)`
  - passes `section_joins="first_beat"` to `run_qc` (through `_master_and_report`)
  - The trap path passes the defaults, so nothing changes.
- Metadata `"beat"`: `cfg.poprap.beat` for pop-rap, `None` for boom-bap. `tempo_bpm` already reports the grid's tempo, which is now the re-timed one.

- [ ] **Step 1: Write the tests.**
  - `test_retime_scales_note_times_and_keeps_pitches`: 120 → 88 bpm. Times are ×120/88, pitches and velocities are equal, and `beat_s == 60/88`.
  - `test_retime_to_own_tempo_is_identity`
  - `test_retime_rejects_zero_and_negative_tempo` (Review Focus 1)
  - `test_poprap_song_retime_keeps_bars_and_roots`: `n_bars`, `bar_roots` and harmonies are equal.
  - `test_api_boombap_beat_masters_at_minus_12_and_uses_first_beat_joins`: patch `master` and `run_qc` in `api` with `mock.patch(..., wraps=...)`, or capture their arguments with the render mocked as the existing API tests do. Assert `target_lufs == -12.0` and `section_joins == "first_beat"`.
  - `test_api_trap_keeps_master_and_joins`
  - `test_api_tempo_with_boombap_style_raises`
  - `test_api_metadata_has_beat`
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them, then `make test-fast`.** Expected: PASS.
- [ ] **Step 5: Commit.** Message: `feat(productionize): --tempo re-timing and boom-bap beat mastering`.

### Task 7: CLI and docs

**Files:**
- Modify: `src/music_decoder/cli/main.py` (`cli_productionize`)
- Modify: `docs/usage.md` (the synopsis near line 460, the options list near 498, and the Pop-rap style section near 952)
- Test: `tests/unit/test_cli_productionize.py`

**Interfaces:**
- `--beat [trap|boom-bap]` (default `trap`, show default, help "pop-rap beat") goes into `PopRapConfig.beat`.
- `--tempo FLOAT` (help "re-time the take to this BPM (pop-rap)") is passed as `productionize(tempo_bpm=...)`.
- `--tempo` with `--style boom-bap` raises `click.UsageError("--tempo is for the pop-rap style, not boom-bap")`.
- `--beat` with `--style boom-bap` is ignored.

- [ ] **Step 1: Write the tests.**
  - `test_beat_and_tempo_reach_the_api`: `config.poprap.beat == "boom-bap"` and `kwargs["tempo_bpm"] == 88.0`.
  - `test_beat_defaults_to_trap`: `tempo_bpm is None`.
  - `test_tempo_is_refused_with_the_boom_bap_style`: exit code 2 and the message.
  - `test_beat_is_ignored_by_the_boom_bap_style`
- [ ] **Step 2: Run them.** Expected: FAIL (no such option).
- [ ] **Step 3: Implement the options.**
- [ ] **Step 4: Update the docs.** Write a short "Boom-bap beat" subsection of Pop-rap style, covering:
  - what it plays: kick 0/7/8, snare on 2 and 4, quiet hats, bass on beat 1 with pickups and walks
  - the 4-bar intro and the -12 LUFS master
  - the last-beat check reported but not judged
  - the example `music-decoder productionize ./out/<take> --style pop-rap --beat boom-bap --lead piano --tempo 88 --out ./release --name my_track`
  - a library line: `PopRapConfig(beat="boom-bap", lead="piano")` and `productionize(..., tempo_bpm=88)`
- [ ] **Step 5: Run the tests and `make lint`.** Expected: PASS.
- [ ] **Step 6: Commit.** Message: `feat(cli): --beat boom-bap and --tempo for pop-rap`.

### Task 8: Acceptance renders against the spike

**Files:**
- Create: `spikes/boombap-beat/compare.py`
- Modify: `tests/integration/test_productionize_e2e.py`

**Interfaces:**
- `compare.py NEW_DIR NEW_NAME SPIKE_DIR SPIKE_NAME TAKE_DIR TEMPO` prints and checks the measures. It exits 1 if any measure differs by more than 1.5 dB. It builds the section spans with `poprap_song(take, cfg=beat_config(PopRapConfig(beat="boom-bap")), retime_bpm=TEMPO)`; nothing is hard-coded. Its measures are the scratchpad `cmp4b.py` "OURS" measures, each on hook 1, hook 2 and the verse (the verse without its break bar):
  - bass, lead and music (pad + pluck + fx) RMS vs the drums
  - median kick peak (step 8) vs the drums' RMS
  - snare (step 12) vs kick: peak and RMS, over 100 ms windows
  - hat (step 2) vs snare in 1.5-9 kHz, over 60 ms windows
  - master: integrated LUFS and crest of the whole WAV
- The opt-in e2e test is `test_poprap_boombap_render_passes_every_check(tmp_path)`. It uses the existing synthetic arrangement (Am F C G, 120 bpm, re-timed to 88), `beat="boom-bap"` and `lead="piano"`. It asserts `qc.passed`, that the last-beat row has `passed is None`, and `limiter_max_reduction_db <= 2.0`.

- [ ] **Step 1: Write `compare.py`.** Check it by comparing each spike render with itself (all differences 0.0).
- [ ] **Step 2: Render the four acceptance takes** with the real CLI into the scratchpad (not `out/` or `compose-samples/`):
  - `compose-samples/2026-11-23-theory-melody-spike/takes/13030`: `--progression "D#m B F# C#" --key D#m --tempo 88`. Spike render: `compose-samples/2026-11-26-top-melody-poprap-piano/boombap-clip04-88bpm`, name `top9-clip04-boombap-88bpm`.
  - `…/takes/13050`: `--progression "A#m D#m F7 A#m" --key A#m --tempo 88`. Spike render: `…/boombap-clip10-88bpm`, name `top9-clip10-boombap-88bpm`.
  - `compose-samples/2026-11-26-hisaab-boombap/take`: no `--tempo` (80.1), then `--tempo 88`. Spike renders: `compose-samples/2026-11-26-hisaab-boombap/boombap-80bpm` and `boombap-88bpm`.

  All four use `--style pop-rap --beat boom-bap --lead piano`.
  Expected: exit 0 for each (every judged check passes). If one fails, stop: record the failing check and its value in the ledger and report it to the user. Do not change any range.
- [ ] **Step 3: Run `compare.py` on each render against its spike render.** Expected: every measure within 1.5 dB.
- [ ] **Step 4: Add the e2e test and run it** with `make test-production` (opt-in, slow). Expected: PASS.
- [ ] **Step 5: Run the full gates** (`make test lint` and `mypy --strict src`). Then check that the boom-bap style is untouched: `git diff --stat master -- src/music_decoder/productionize/mix.py src/music_decoder/productionize/instruments/{drums,bass,piano,strings,percussion}.py` is empty. Expected: all green.
- [ ] **Step 6: Commit** `compare.py` and the e2e test. Message: `test(productionize): boom-bap beat acceptance against the spike renders`.
- [ ] **Step 7: Send the user the two top-melody MP3s and the Hisaab 80-bpm MP3** (SendUserFile), so they can hear that the feature sounds like the spike.
