# Review Fixes for 21a92af Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Takes and productions never overwrite each other, all three composer inputs obey one override rule, and the boom-bap bass walk stays in the bar's pitch pool.

**Architecture:** Four independent fixes. `compose/api.py` claims its folder with an atomic `mkdir`. `productionize/api.py` prefixes every file with the run name, and resolves every composer source through one helper. `walk_into` picks from the pool or returns `None`, and `bass_notes` then plays the pickup.

**Tech Stack:** Python 3.11, pretty_midi, pytest, mypy --strict, ruff.

**Spec:** `docs/superpowers/specs/2026-12-01-review-fixes-21a92af-design.md`

## Global Constraints

- **No change to melodies, chords or audible output**, except bars where the old walk left the pool and `Composition` inputs given overrides. `COMPOSER_VERSION` stays 8.
- **The first take in a second keeps the folder name** `<ts>-<hash>`; the hash formula is untouched.
- **`Song` inputs are unchanged**: `resolve_song(song) is song`; `resolve_poprap_song(song)` raises the existing error.
- **Master, MP3 and JSON file names are unchanged:** `<name>.wav`, `<name>.mp3`, `<name>.json`.
- **Existing tests stay unedited**, except the asserts on `pro_raw.wav` / `stem_*.wav` names (Task 2).
- **Every task ends green** (with `$PY` the venv's `bin`): `$PY/pytest -q tests/unit`, `$PY/mypy --strict src`, `$PY/ruff check src tests`, `$PY/ruff format --check src tests`. Failures present in the recorded baseline are reported by name, not fixed here.
- Stage files by name. Commits end with the session's attribution lines.

## Review Focus

1. **Names that collide under the prefix scheme** (`a` then `a_raw`, or `a_stem_drums`): neither run may silently replace the other's files. Task 2, per the user's ruling in spec section 8.
2. **A race between two processes claiming one folder:** they get different folders, with no exists-then-create gap. Task 1.
3. **A `Composition` given a key that doesn't parse (`"C major"`):** tag only; scale, home chord and title stay the take's. Task 3.
4. **A `Composition` given only a key, or only a progression:** the other value still comes from the take. Task 3.
5. **A bar whose pool was inferred without a scale and has no approach tone:** one pickup on the next root, no crash. Task 4.

---

### Task 1: Compose claims its own folder

**Files:**
- Modify: `src/music_decoder/compose/api.py` (where `work` is created), `docs/usage.md` ("Composition output")
- Test: `tests/unit/test_compose_api.py`

**Interfaces:**
- Produces: `_claim_folder(out_dir: Path, name: str) -> Path` and `MAX_FOLDER_CLAIMS = 1000` in `compose/api.py`. Past the bound it raises `MusicDecoderError` naming `out_dir / name`.

- [ ] **Step 1: Write the failing tests**, with `time.strftime` patched to `"20261201T120000"` and `render_wav` mocked as elsewhere in the file:
  - `test_two_takes_in_one_second_keep_their_own_folders`, parametrized over `seed in (None, 7)`: two `compose()` calls into one `out_dir`. `first.midi_path.parent != second.midi_path.parent`; the second's name is the first's plus `"-2"`; for each, the reopened MIDI's `melody` track pitches equal `[n.pitch for n in take.melody_notes]` in onset order, and `composition.json`'s `seed_used` equals `take.metadata["seed_used"]`.
  - `test_claim_folder_counts_up_and_never_reuses`: three claims of `"t"` give names `t`, `t-2`, `t-3`.
  - `test_claim_folder_is_atomic_across_threads`: 16 claims of one name from a `ThreadPoolExecutor(8)` give 16 different existing folders.
  - `test_claim_folder_gives_up_with_a_clear_error`: with `MAX_FOLDER_CLAIMS` patched to 2 and both names taken, `pytest.raises(MusicDecoderError, match="t")`.
- [ ] **Step 2:** Run `$PY/pytest -q tests/unit/test_compose_api.py -k "claim or one_second"`. Expected: FAIL (same folder; `_claim_folder` missing).
- [ ] **Step 3: Implement** with `mkdir(parents=True)` (no `exist_ok`) catching `FileExistsError`.
- [ ] **Step 4: Docs.** "Composition output": a second take with the same second and hash gets `-2`, `-3`, ….
- [ ] **Step 5:** Global checks, then commit `fix(compose): every take claims its own folder`.

### Task 2: Production files carry the run name

**Files:**
- Modify: `src/music_decoder/productionize/api.py` (`RAW_MIX` removed, `_master_and_report`, `productionize`), `docs/usage.md` (lines 554, 996, 1073-1074), `spikes/boombap-beat/compare.py` (`measure`)
- Modify tests: `tests/unit/test_productionize_api.py` (lines 111, 226), `tests/unit/test_cli_productionize.py` (lines 20-21)
- Test: `tests/unit/test_productionize_api.py`

**Interfaces:**
- Produces: files `<name>_raw.wav` and `<name>_stem_<stem>.wav`.

- [ ] **Step 1: Write the failing test** `test_two_productions_share_a_folder` (`@needs_ffmpeg`): productionize `tiny_song()` as `a`, then a different song (bass roots `(38, 38)`) as `b`, into one `out_dir`, `check=False`. Read `a`'s raw mix and stems as arrays before rendering `b`. Afterwards, `a`'s files still equal those arrays, `a`'s bass stem differs from `b`'s, and all `raw_mix_path` / `stem_paths` names are `<name>_raw.wav` / `<name>_stem_<stem>.wav`. No `pro_raw.wav` or `stem_*.wav` exists. Rendering `a` again leaves the folder's file list unchanged. Update the three old-name asserts.
- [ ] **Step 2: Name collisions** (the user's ruling: refuse). `test_names_that_would_collide_are_refused` over `x_raw`, `x_stem_drums`, `x_stem_808` for both styles, expecting `ProductionError` matching the name with `out_dir` not created, and `test_ordinary_names_are_allowed` over `raw`, `my_raw_take`, `a_stem`, `stem_drums`, calling the validator directly. The rule: a name ending in `_raw`, or containing `_stem_`, is refused before anything renders.
- [ ] **Step 3:** Run the new tests. Expected: FAIL (`pro_raw.wav`).
- [ ] **Step 4: Implement.** `compare.py`'s `measure` takes the stem prefix: `f"{new_name}_"` for the production, `""` for the spike.
- [ ] **Step 5: Docs**, then global checks, then commit `fix(productionize): raw mix and stems carry the run name`.

### Task 3: One override rule

**Files:**
- Modify: `src/music_decoder/productionize/api.py` (`_path_kwargs`, `resolve_song`, `resolve_poprap_song`, the `productionize` docstring), `docs/usage.md` (library section: overrides apply to a `Composition` too)
- Test: `tests/unit/test_productionize_api.py`

**Interfaces:**
- Produces: `_composer_source(source: Composition | Path | str, progression: Sequence[ChordSymbol] | None, key: str | None) -> tuple[Path, dict[str, Any]]`, the only caller of the override logic. `_path_kwargs` now takes the metadata (`Mapping[str, Any] | None`) in place of the path.
- `song_from_composition` stays public and unchanged.

- [ ] **Step 1: Write the failing tests.** A fixture `am_take`: `compose()` of `Am F C G` in A minor, 92 BPM, seed 7, `render_wav` mocked. A helper `_resolve_all(take, style, **kw)` resolves the `Composition`, its folder and its MIDI file, for `style` in `boom-bap`, `trap`, `boom-bap-beat` (the last two are `resolve_poprap_song` with the matching `PopRapConfig(beat=...)`).
  - `test_every_input_kind_obeys_the_same_overrides`, parametrized over the three styles and these overrides: none; `key="Dm"` with `Dm Bb F C`; `key="Dm"` alone; `Dm Bb F C` alone; `key="C major"`; `key="Bb"`; `title="X"` with `key="Dm"`. The three results are equal.
  - `test_a_composition_is_reharmonized`: `key="Dm"` with `Dm Bb F C`. Bar root pitch classes `(2, 10, 5, 0)`, key `"Dm"`, title `"Composition in D minor"`, home root pitch class 2, for each style.
  - `test_a_tag_only_key_leaves_a_composition_alone`: `key="C major"`. Title `"Composition in A minor"`, home root 9, key `"C major"`.
- [ ] **Step 2:** Run them. Expected: FAIL for the `Composition` in the overridden cases; the no-override case passes already.
- [ ] **Step 3: Implement.** The missing-file check (`no composer MIDI file at`) applies to folder and file sources as today.
- [ ] **Step 4: Docs**, then global checks, then commit `fix(productionize): overrides re-harmonize a Composition as they do its file`.

### Task 4: In-pool bass walk

**Files:**
- Modify: `src/music_decoder/productionize/boombap_beat.py` (`walk_into`, `bass_notes`), `docs/usage.md` ("Boom-bap beat", Bass)
- Test: `tests/unit/test_productionize_boombap_beat.py`

**Interfaces:**
- Produces: `walk_into(root: int, scale: frozenset[int]) -> tuple[int, int] | None`. `None` when either note has no candidate.

- [ ] **Step 1: Write the failing tests:**
  - `test_walk_stays_in_the_pool_for_every_key_and_chord`: all 24 keys × 12 roots × 8 qualities (assert the count is 2304), root `fold_bass(pc, 31)`. `walk_into` is not `None` and both pitch classes are in `chord_scale_pcs(scale, chord)`. Collect misses in a list and assert it is empty.
  - `test_walk_is_unchanged_wherever_it_already_fitted`: the old rule, written out in the test; for each of the 2304 where both old notes are in the pool, the new equals the old. Assert 1848 such cases (2304 - 456).
  - `test_walk_into_g_sharp_aug_in_a_minor`: `walk_into(32, chord_scale_pcs(A minor, G#aug)) == (36, 35)`.
  - `test_walk_into_tries_each_interval_in_order`, parametrized: root 36 with pools `{0,5,1}`→`(41,37)`, `{0,7,2}`→`(43,38)`, `{0,4,3}`→`(40,39)`, `{0,6,1}`→`(42,37)`, `{0,3,1}`→`(39,37)`.
  - `test_walk_into_without_an_approach_note_is_none`: root 36 with `{0,5}`, `{0,1}`, `{0}`.
  - `test_bass_plays_the_pickup_when_no_walk_fits`: the module's `song` with every harmony's scale replaced by `{root}`. In every bar that walks today, the late notes are exactly one: step 14, the next root, 2 steps long, gain 1.0, `from_pitch is None`.
- [ ] **Step 2:** Run them. Expected: FAIL (456 misses, and no `None`).
- [ ] **Step 3: Implement.** One pickup statement in `bass_notes` serves bars 1 and 3 and the fallback.
- [ ] **Step 4: Docs**, then global checks, then commit `fix(productionize): the boom-bap bass walk stays in the bar's pool`.

### Final verification

- [ ] `$PY/pytest -q tests/unit tests/integration` against the recorded baseline, plus the global checks.
- [ ] A real `compose` twice in one second, then both productions into one folder, through the CLI.
