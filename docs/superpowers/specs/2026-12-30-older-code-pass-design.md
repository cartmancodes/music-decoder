# Older-code pass: delete what nothing calls, merge what is written twice

Date: 2026-12-30. Branch `refactor/older-code-pass`, cut from master at aa58700.

This is design 3 of the three agreed on 2026-12-29: (1) the melody engines, merged; (2) the research
code tidy, merged; (3) this one, a second DRY / YAGNI / SOLID pass over the older code.

## 1. Why

The owner asked for the older code to be held to DRY, YAGNI and SOLID, with design patterns where they
apply. Three read-only audits of `src/music_decoder/` and `scripts/` (2026-12-30) found that the first
pass of December (`docs/superpowers/plans/2026-12-02-refactor-dry-solid.md`) held: there is no tangled
logic left and no large duplication. What remains is:

- code that nothing calls, or that only its own tests call (about 700 lines, and one 743-line script);
- the same small piece of logic written two to five times (about 300 lines touched);
- one place where five separate conditionals choose the pop-rap beat;
- comments and docstrings that no longer match the code.

One of the repeats matters beyond tidiness: the scorer and the trainer of the phrase model must cut a
tune into the same 8-bar windows, and today each has its own copy of the rule and of the constant.

The owner chose, of three options, the small pass (2026-12-30).

## 2. Goals, non-goals, anti-goals

**Goals**

- No function, class, parameter, field or module in `src/` that nothing outside its own tests uses,
  unless it is public API (section 4.1).
- Each piece of logic in the lists of section 5 exists once.
- The pop-rap beat is described by one table.
- Comments and docstrings in the lists of section 7 say what the code does.

**Non-goals**

- Any change in behaviour: music, audio, tabs, analysis results, files written, CLI text.
- The YouTube corpus route (about 2,100 lines). It failed its accuracy check and Lakh MIDI replaced
  it, but removing it removes a working command. The owner did not choose that option.
- New patterns where the audits judged they add more than they remove: a style strategy for the
  composer, a backend table for key detection, a shared base for the two song types, splitting
  `productionize/config.py` into a package, an options object for the candidate pipeline.
- `compose/engines/` and `spikes/melody_algos/`, written and reviewed on 2026-12-30.
- Two audit items left out on the auditors' advice: one helper for the quality-check comparison rows
  (`productionize/qc.py`; its format strings are easy to break) and a request object for the ten
  keywords passed through `productionize/api.py`.

**Anti-goals** (the work has failed if any of these happens, even with every test green)

- A seed gives different music, a take gives different audio, or a command prints different text.
- A name is deleted that something outside `src/`, `tests/`, `scripts/` and `spikes/` relies on and
  that the public-contract test protects.
- A test is deleted while the code it tested stays.

## 3. Approaches

1. **Small pass (chosen).** Deletions, merges of the repeats the audits rated low risk, the beat table,
   and comment fixes. About 1,500 lines go.
2. Deletions and comments only. Least risk, but the window rule stays in two places.
3. The small pass plus removing the YouTube corpus route. About 2,100 lines more, a command removed,
   and the Lakh route would first have to be separated from the parts it reuses.

## 4. Deletions

### 4.1 The rule

A name is deleted when a whole-word search of `src/`, `tests/`, `scripts/` and `spikes/` finds no use
of it outside its own definition and its own tests. Its tests go with it. A name stays when:

- it is listed in an `__all__` that `tests/unit/test_public_contract.py` checks, or
- it is read from or written to a stored file (a shipped `.npz`, a take's manifest), or
- it is a field of a result that is written out (an analysis saved as JSON, a manifest): the recorded
  outputs of section 8 decide, and a field whose removal changes one of them stays, or
- it is a configuration key (below), or
- the search finds a use the audits missed. The builder then leaves it and says so in the hand-over.

The audits ran this search once. The builder runs it again for every name before deleting it.

**Configuration keys stay.** When the only reader of a key of `config/hyperparameters.yaml` is deleted
(`rhythmic_snap_confidence_threshold`, and possibly `median_filter_window`,
`windowed_segment_length_s` and `windowed_hop_s`), the function goes but the key, its dataclass field
and its test fixtures stay. Removing a key changes what the app's About tab shows, and a
configuration file that still holds the key might no longer load. The hand-over lists every key left
without a reader, for the owner to decide.

**Documents follow the code.** A line of `docs/usage.md`, `docs/architecture-overview.md` or
`docs/architecture-technical.md` that describes a deleted or moved name is corrected in the same
commit. Plans, specs and reports under `docs/superpowers/` and `docs/reports/` are records and are not
changed.

### 4.2 What the audits found (to be confirmed name by name)

- **First-version stage code.** `transcribe_basic_pitch` and `TranscriptionResult`
  (`transcription/basic_pitch_wrapper.py`); `isolate_guitar` and `SeparationResult`
  (`separation/demucs.py`); `median_filter_pitch_contour`, `snap_to_beats` and `apply_post_processing`
  (`transcription/post_processing.py`; this second pipeline also contradicts the live one, which merges
  before it drops); `key/windowed.py` and `KeyDetectionResult.windowed_segments`;
  `label_to_root_quality` (`chords/templates.py`); the `explicit` parameter of `find_ffmpeg`;
  the reading of `rhythmic_snap_confidence_threshold` (its only reader is `apply_post_processing`; the key itself stays, see 4.1).
- **Fields nothing reads.** `AudioSource.requested_tuning`; `AudioSource.declared_kind` if its only
  reader is `isolate_guitar`; `LoadedAudio.sha256`, together with the hashing of the whole input file
  that fills it. The hash goes only if no output file or printed line contains it.
- **App code never called.** `ui/components/{chromagram,waveform,confidence}.py`, the unused part of
  `ui/components/chord_progression.py`, `render_svg_fretboard` (`tabs/render.py`), `configure_logging`
  and `_JsonFormatter`. `docs/architecture-overview.md` claims a fretboard view in the app; that line is
  corrected, and so is any other by the rule above.
- **Renderer shims kept for tests.** `fold_bass` (`productionize/boombap_beat.py`), `pitch_name`
  (`verse.py`), `write_strings_midi` and `fluidsynth_command` (`instruments/strings.py`),
  `manifest_kwargs` and `composition_kwargs` (`song.py`). Their tests are pointed at the real functions
  (`fold_up`, `note_name`, `fluid.*`, `read_take().as_kwargs()`) instead of being deleted.
- **Renderer code the first pass left for the owner.** `dsp/time_signature.py`, `piano.plan_voices`,
  `GuideLine.names`, `mix.STEM_NAMES`. `song_from_composition` stays: it is public.
- **A parameter with a wrong branch.** `synth.render_wav(backend=...)`: no caller passes it, and passing
  `FLUIDSYNTH` quietly renders a sine.
- **Composer.** `final_whole_note` on the four `phrase_*` functions of `scoring.py` if no caller passes
  it; `render_fingerstyle_tab(bars_per_chord=)`; the unused defaults of `_rank_by_audio`;
  `tune_corpus._window_starts`; the uniform note grid of `generate_melody` (`notes_per_bar`,
  `_grid_bars`, `pitch_low`, `pitch_high`), which only tests reach.
- **A stale script.** `scripts/refactor_compare_master.py` (743 lines), written for the December pass;
  its engine list and its `quirks` job predate the melody engines. `scripts/refactor_digests.py` stays.

## 5. Merges

Each is one function or constant in the place named, with both old sites calling it. Each keeps every
message, number and order of operations exactly.

**Composer**

- The 8-bar window rule: one `window_starts(n_bars, tail)` and one `WINDOW_BARS` in `tune_metrics.py`,
  used by `scoring.py`, `phrase_train.py` and `tune_corpus.py`. Before the change a test compares the
  two existing rules for every length from 1 to 40 bars.
- Pick validation: `api.py` and `scoring.py` share one function. The two wordings differ in their
  quotes and tests pin both, so the function takes the quote; it runs once per request, not once per
  candidate.
- Cutting an `Encoded` to a span of slots (three sites): one method in `phrase_tokens.py`.
- Reading a prefixed state out of an `.npz`: `phrase_model.py` uses `engines/data.float32_state` with
  a dtype argument.
- `Note` to and from `pretty_midi` (four sites): two helpers.
- Bar shapes are chosen once on the transcription path, not twice (`api.py`).
- The CLI help builds "top 4" and "200 ... else 12" from the constants in `api.py`; the text is
  unchanged.

**Corpus and scripts**

- One `corpus/files.py` for the whole-file write, the tolerant JSON-lines read, `_ends_mid_line`,
  `_lock` and `_at_least_one`. Where the copies differ (temporary suffix, a missing file) the helper
  takes that as an argument.
- The pacing wait, the download-analyse-save step and the note scoring in `corpus/reference.py` use
  the versions in `corpus/pipeline.py` and `evaluation/metrics.py`.

**Chords, labels, tools**

- Chord labels: `templates.chord_label` and the table in `evaluation/compose_musicality.py` use
  `ChordSymbol.to_label`; the fallback for an unknown quality stays. One helper in `types.py` for a
  tonic's index.
- Chord-detection set-up: `chords/__init__.py` and `corpus/analysis.py` share one helper; each passes
  its own minimum segment length (0.25 s and 0.4 s), and the YAML key gets a comment saying which
  caller reads it.
- `fluid.require_fluidsynth(subject)` replaces the two presence checks, messages word for word.
- The voicing choice in `productionize/verse.py` (two sites): one `_closest` helper.
- `midi_to_hz` moves from `instruments/bass.py` to `productionize/dsp.py`; the two inline copies call it.
- `fetch-models` in the CLI: the three near-identical blocks go through the existing table; two
  `except` clauses with one body become one.

## 6. The beat table

`productionize/config.py` and `poprap_mix.py` choose the pop-rap beat with five `cfg.beat`
conditionals. They become one frozen table, `_BEATS: dict[PopRapBeat, _BeatSpec]`, of the same kind as
the existing table of leads. `beat_config`, `beat_master` and `beat_section_joins` stay as readers of
it, because tests call them. `spikes/desi-beat-poprap/render_v2.py` and `render_v3.py` replace
`poprap_mix._render_drums` and `drum_hits` while running, so the table holds names that are looked up
at call time, not function objects bound at import.

This is the only new structure in the pass. It is a table, not a class hierarchy: the two beats
differ in data and in which drum renderer runs, and the two drum renderers are not merged (their
random streams are counted differently).

## 7. Comments and documents

- Wrong path headers: `tabs/{astar,heuristic,cost,assigner,candidates}.py`, `ingest/ffmpeg.py`,
  `chords/recognize.py`.
- Wrong counts: "49 templates" (there are 97), "48" (there are 96), four chord qualities listed where
  there are eight.
- `KeyDetectionParams` omits `fusion`, the shipped backend; the `ChordDetectionParams.backend` comment
  and its fallback disagree; `ingest/audio_file.py` mentions call sites that are only tests.
- `productionize/__init__.py` ("no samples to fetch"), `productionize/config.py` ("no module
  hard-codes levels"), `synth/__init__.py` ("thin alias").
- `compose/api.py` module line and the `arrange` docstring; `compose/scoring.py` on the band terms;
  `compose/rules.py` ("both composer engines").

Not changed, for the owner: the app's About tab reads `config/hyperparameters.yaml` relative to the
working directory; fixing it changes what the app shows.

## 8. How it is checked

- **Recorded outputs.** Before the first change, `scripts/refactor_digests.py record` on the branch's
  first commit; after every task (not every commit: a check takes about four minutes), `check`. It covers composes of every style and engine, renders of
  every lead and beat, analyses, and the text of every command. Expected difference at the end: none.
  The baseline file is deleted in the last commit, as in the earlier passes.
- **Every merge has a test written first** that pins the old behaviour of both sites, where no
  existing test does.
- **Every deletion** is preceded by the search of section 4.1, and the search result is kept in the
  commit message.
- `ruff check src tests spikes/melody_algos`, `mypy --strict src`, the unit suite.
- One whole-branch review by a fresh reviewer at the end.

## 9. Left to the builder

- The order of work, and how the lists are cut into tasks and commits.
- Names of the new helpers where this document gives none.
- Whether a listed name stays because the search finds a use (section 4.1).
- Dropping a listed merge if making it exact needs more code than it removes; the hand-over says which.

## 10. Calls made here without asking

- Code that only its tests use is deleted with those tests, including the four items the first pass
  left for the owner and the composer's uniform note grid. The owner's choice of the small pass was
  described in these words.
- `configure_logging` is deleted, not wired in: wiring it in would change what the commands print.
- The two audit items in the non-goals are left out.
- The audits' findings are taken as leads, not as facts: each is confirmed before it is acted on.
- Configuration keys left without a reader stay and are reported (section 4.1).
- The three living documents are corrected where they describe deleted code; records are not.
