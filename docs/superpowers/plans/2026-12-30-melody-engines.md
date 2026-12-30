# Selectable Melody Engines Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put the composer's melody generators behind one interface with a registry, and add the three top research algorithms as selectable engines that write only pitches the guitar hand can reach.

**Architecture:** A new package `compose/engines/` holds the `Engine` protocol (Strategy), a registry of lazy factories with each engine's traits, two adapters for `tune` and `rules`, a shared 8-bar grid frame (Template Method) that the three new engines subclass, and a copy guard (Decorator). `compose/api.py` builds one `MelodyRequest` per compose and asks the engine for every candidate's melody at once; no other file tests an engine's name.

**Tech Stack:** Python 3.11, numpy, torch (CPU, already a dependency), click, pytest, ruff, mypy --strict.

**Spec:** `docs/superpowers/specs/2026-12-29-melody-engines-design.md` (approved 2026-12-30). Read it before any task; where this plan and the spec disagree, the spec wins.

## Global Constraints

- Work in `/Users/shubhojeet/Projects/music-decoder/.worktrees/research-melody-algos` on branch `feat/melody-engines`. Never merge, push, or switch branch.
- Commands run from the worktree root after `export PYTHONPATH=src`, with `../../.venv/bin/python`, `../../.venv/bin/ruff`, `../../.venv/bin/mypy`.
- Green after every task: `../../.venv/bin/ruff check src tests`, `../../.venv/bin/mypy --strict src`, `../../.venv/bin/python -m pytest tests/unit -q`.
- `../../.venv/bin/python scripts/refactor_digests.py check` prints `OK <n> digests` after every task. The baseline `scripts/refactor_digests.baseline.json` was recorded on e174da9 (same code as b5943a9) before this plan started: never re-record it, never commit it. The check takes about 4 minutes (769 digests). Only Task 7 may make keys differ, and only these two: `cli/help/compose` and `cli/error/compose --melody-pick phrase --melody-engine rules`.
- Anti-goals (spec section 2): a seed gives different music or a different take folder name with `tune` or `rules`; the public contract moves beyond three new `MelodyEngine` names, three CLI choices, and help or error texts that list engines; `import music_decoder` or a compose with `tune` or `rules` loads a new engine's module, model or table; a compose with `tune` or `rules` gets slower; a new engine returns a note outside its bar's reachable pitches.
- The order of random draws is behaviour. Float expressions are not interchangeable. `generate_tune` and `generate_melody` keep their signatures. These stay module globals where they are: `compose.api.render_wav`, `compose.api.MAX_FOLDER_CLAIMS`, `compose.api.time`, `compose.tune.MAX_LEAP`, `compose.tune.HARMONY_EXPONENT`.
- `compose/model.py` imports no composer module. No import cycle in `compose/`.
- Engine names, in this order everywhere: `tune`, `rules`, `imitation`, `diffusion`, `rhythm-pitch`.
- Data files are `.npz` read with `allow_pickle=False`, under `src/music_decoder/compose/data/engines/`. Only `scripts/build_engine_data.py` reads `~/.music-decoder/research/`.
- Networks run on the CPU in float32 as trained, in `eval()` mode, with torch limited to 4 threads while an engine draws (restored afterwards).
- Constructing an engine reads no file: data loads on the first `write`.
- TDD: write the failing test, see it fail, implement, see it pass, commit. Commit messages follow the repository's style (`feat(compose): ...`, `refactor(compose): ...`, `test: ...`, `docs: ...`) and end with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.
- Do not delete anything under `~/.music-decoder/`.

## Review Focus

1. **Strum or arpeggio with a new engine name and a 4-bar piece**: composes as today (those styles ignore the engine), loads no engine data, no 8-bar refusal. Test in Task 7.
2. **Bar counts**: 8 bars reached as 4 chords x 2, 8 x 1, 2 x 4 and 1 x 8 are all accepted; 4 and 16 bars are refused with the message of Task 3. Test in Task 3.
3. **`--melody-model amt` (or a `melody_proposer`) with a new engine**: refused before any model loads, naming `tune` and `rules`. Test in Task 2 (with a stand-in registry entry) and Task 7 (real names).
4. **A tuning other than standard** (`PRESETS` has several): every bar gets a non-empty mask or a clear error naming the bar; never an index error. Test in Task 3 (frame) and Task 7 (one compose per new engine in drop D).
5. **Tempo outside the models' tempo buckets (40 and 240 bpm) and a chord whose quality is "other"** (for example `Cadd9`): no index error, a melody is written. Test in Tasks 4, 5 and 6.

---

## File Structure

| File | Responsibility |
|---|---|
| `src/music_decoder/compose/engines/__init__.py` | re-exports `Engine`, `EngineTraits`, `MelodyRequest`, `engine`, `engine_names`, `names_with`, `quoted`, `traits`; imports only `base` and `registry` |
| `.../engines/base.py` | `MelodyRequest`, `Engine`, `EngineTraits` |
| `.../engines/registry.py` | the table name -> (traits, factory) and its readers |
| `.../engines/classic.py` | `TuneEngine`, `RulesEngine` (adapters) |
| `.../engines/grid.py` | `Grid`, `GridEngine` (the shared frame), `limited_threads` |
| `.../engines/copyguard.py` | run keys, `CopyTable`, `load_copy_table`, `CopyGuard` |
| `.../engines/diffusion.py` | the network, its sampler, `DiffusionEngine` |
| `.../engines/rhythm_pitch.py` | the two networks, their samplers, `RhythmPitchEngine` |
| `.../engines/imitation.py` | structures, seed pool, the exact draw, `ImitationEngine` |
| `src/music_decoder/compose/data/engines/{grid,copy_runs,diffusion,rhythm_pitch,imitation}.npz` | shipped data |
| `scripts/build_engine_data.py` | builds the five data files from the research models and export |
| `spikes/melody_algos/engine_port_check.py` | the port-faithfulness gate and the guitar-limit run |
| `tests/unit/test_compose_engines_*.py` | one test file per engines module |
| `docs/reports/2026-12-melody-engines.md` | the numbers of Task 8 |

Existing files changed: `compose/api.py`, `compose/scoring.py`, `compose/model.py`, `compose/tune.py` (one rename), `cli/main.py`, `docs/usage.md`, `docs/architecture-overview.md`, `docs/architecture-technical.md`, and the tests that pin engine names.

---

### Task 1: The interface, the registry, and `tune` and `rules` behind it

**Files:**
- Create: `src/music_decoder/compose/engines/__init__.py`, `base.py`, `registry.py`, `classic.py`
- Test: `tests/unit/test_compose_engines_registry.py`, `tests/unit/test_compose_engines_classic.py`

**Interfaces:**
- Consumes: `compose.model.{Piece, MelodyEngine, MelodyPick}`, `compose.tune.generate_tune`, `compose.melody.generate_melody`, `types.Note`.
- Produces:

```python
# base.py
ScoreTerms = Literal["bands", "rules"]

@dataclass(frozen=True)
class MelodyRequest:
    piece: Piece
    allowed: tuple[frozenset[int], ...]      # reachable MIDI pitches of each bar; the last bar's are final_bar_pitches(...)
    center: int                              # tessitura centre
    pitch_prior: tuple[Note, ...] | None = None

class Engine(Protocol):
    def check(self, request: MelodyRequest) -> None: ...                                  # raises if it cannot write this request
    def write(self, request: MelodyRequest, seeds: Sequence[int]) -> list[tuple[Note, ...]]: ...   # one melody per seed, in order

@dataclass(frozen=True)
class EngineTraits:
    score_terms: ScoreTerms
    phrase_pick: bool          # may be ranked by the phrase model
    default_pick: MelodyPick
    takes_prior: bool          # accepts a melody model's pitch prior
    experimental: bool
    summary: str               # the engine's clause in --melody-engine's help

# registry.py
def engine_names() -> tuple[str, ...]
def traits(name: str) -> EngineTraits        # unknown name: ValueError(f"melody_engine must be {quoted(engine_names())}, got {name!r}")
def engine(name: str) -> Engine              # created on first use, then the same object for the process
def names_with(predicate: Callable[[EngineTraits], bool]) -> tuple[str, ...]   # registry order
def quoted(names: Sequence[str], quote: str = "'") -> str   # "'a'", "'a' or 'b'", "'a', 'b' or 'c'"

# classic.py
class TuneEngine:   # check does nothing; write calls generate_tune once per seed
class RulesEngine:  # check does nothing; write calls generate_melody once per seed
```

Traits in this task: `tune` = (`"bands"`, True, `"phrase"`, True, False, `"tune builds it from the statistics of real tunes"`); `rules` = (`"rules"`, False, `"bands"`, True, False, `"rules is composer v5's"`).

- [ ] **Step 1: Write the failing registry tests** in `tests/unit/test_compose_engines_registry.py`:

```python
def test_registry_names_are_the_melody_engine_literal():
    assert engines.engine_names() == get_args(MelodyEngine) == ("tune", "rules")

def test_traits_of_tune_and_rules():
    t, r = engines.traits("tune"), engines.traits("rules")
    assert (t.score_terms, t.phrase_pick, t.default_pick, t.takes_prior, t.experimental) == ("bands", True, "phrase", True, False)
    assert (r.score_terms, r.phrase_pick, r.default_pick, r.takes_prior, r.experimental) == ("rules", False, "bands", True, False)

def test_unknown_engine_message_lists_the_names():
    with pytest.raises(ValueError) as e:
        engines.traits("jazz")
    assert str(e.value) == "melody_engine must be 'tune' or 'rules', got 'jazz'"

def test_quoted():
    assert engines.quoted(["a"]) == "'a'"
    assert engines.quoted(["a", "b"]) == "'a' or 'b'"
    assert engines.quoted(["a", "b", "c"]) == "'a', 'b' or 'c'"
    assert engines.quoted(["a"], quote='"') == '"a"'

def test_engine_is_created_once():
    assert engines.engine("tune") is engines.engine("tune")

def test_names_with():
    assert engines.names_with(lambda t: t.phrase_pick) == ("tune",)

def test_reading_the_registry_imports_no_engine_module_and_no_torch():
    code = (
        "import sys; from music_decoder.compose import engines; "
        "engines.engine_names(); engines.traits('tune'); "
        "bad = [m for m in ('torch', 'music_decoder.compose.tune', 'music_decoder.compose.melody', "
        "'music_decoder.compose.engines.classic') if m in sys.modules]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)   # env: the test's own, so PYTHONPATH carries over
```

- [ ] **Step 2: Run them; expect** `ModuleNotFoundError: music_decoder.compose.engines`.
- [ ] **Step 3: Write `base.py` and `registry.py`.** The table is a module-level `dict[str, tuple[EngineTraits, Callable[[], Engine]]]`; each factory imports its engine's module inside its body. At import, `registry.py` raises `RuntimeError` if the table's keys differ from `get_args(MelodyEngine)`.
- [ ] **Step 4: Write the failing adapter tests** in `tests/unit/test_compose_engines_classic.py`, over a request built by hand for `C:major`, `C G Am F`, 2 bars per chord, 100 bpm (allowed: `frozenset(range(55, 73))` for every bar, centre 64):

```python
def test_tune_engine_is_generate_tune_per_seed():
    got = engines.engine("tune").write(REQUEST, [3, 11])
    want = [tuple(generate_tune(scale=P.scale, progression=P.progression, bars_per_chord=2, tempo_bpm=100.0,
                                seed=s, tessitura_center=64, allowed_pitches=list(REQUEST.allowed),
                                final_whole_note=True, pitch_prior=None)) for s in (3, 11)]
    assert got == want

def test_rules_engine_is_generate_melody_per_seed():   # same shape, generate_melody(..., phrase_shaping=True, ...)

def test_engines_pass_the_pitch_prior_on():            # with pitch_prior=(Note(...),): equal to the direct call given the same prior

def test_check_accepts_any_piece():                    # engine("tune").check(REQUEST) and engine("rules").check(REQUEST) return None
```

- [ ] **Step 5: Run them; expect failure** (`classic` missing). **Then write `classic.py`** with exactly today's arguments (see `compose/api.py` `_arrange_fingerstyle`: `generate_tune` gets no `phrase_shaping`; `generate_melody` gets `phrase_shaping=True`).
- [ ] **Step 6: Run** the two test files, then the three gates and the digest check. Expected: all pass, `OK <n> digests`.
- [ ] **Step 7: Commit** `feat(compose): melody engine interface, registry and the tune and rules adapters`.

---

### Task 2: The composer asks the registry

**Files:**
- Modify: `src/music_decoder/compose/api.py` (`_validate_engine`, `_validate_pick`, `_arrange_fingerstyle`, `arrange_candidates`, `_ranked_candidates`, `_rank_by_audio`, `_resolve_options`), `src/music_decoder/compose/scoring.py` (`validate_pick`, `score_arrangement`)
- Test: `tests/unit/test_compose_engines_wiring.py` (new)

**Interfaces:**
- Consumes: Task 1's `engines.*`.
- Produces, private to `api.py`:

```python
@dataclasses.dataclass(frozen=True)
class _Hands:                     # what every candidate of a piece shares
    bars: tuple[VoicedChord, ...]
    hands: tuple[HandShape, ...]

def _melody_request(piece: Piece, tuning: Tuning, pitch_prior: Sequence[Note] | None) -> tuple[MelodyRequest, _Hands]
def _arrange_around(piece: Piece, tuning: Tuning, shared: _Hands, melody: tuple[Note, ...]) -> Arrangement
def _validate_prior(wants_prior: bool, melody_engine: str, style: str) -> None
```

`_arrange_fingerstyle` and `_validate_engine` are removed. Task 8 imports `_melody_request`.

Decisions:
- `_ranked_candidates` (fingerstyle): `eng = engines.engine(melody_engine)`; build the request once; `eng.check(request)`; `melodies = eng.write(request, candidate_seeds(base, candidates))`; `_arrange_around` per melody. Nothing else in the function changes.
- No name test remains in `api.py` or `scoring.py`. Replace each with a trait: phrase pick allowed = `traits(name).phrase_pick`; default pick = `traits(name).default_pick`; the audio re-rank's scale = `SYMBOLIC_SCALE_RULES` when `score_terms == "rules"`, else `SYMBOLIC_SCALE`; `score_arrangement` takes the tune path when `score_terms == "bands"`.
- Messages stay byte-identical while the registry has two engines, built from the registry: `api`: `f"melody_pick='phrase' needs melody_engine={quoted(names_with(lambda t: t.phrase_pick))}"`; `scoring`: the same with `quote='"'`; unknown engine: `traits(name)`'s message. `score_arrangement(melody_engine="tune")`'s "needs the scale" message is unchanged.
- `_validate_prior`: for fingerstyle, when a prior is wanted and `not traits(name).takes_prior`: `ValueError(f"a melody model needs melody_engine {quoted(names_with(lambda t: t.takes_prior))}, got {melody_engine!r}")`. Called in `_resolve_options` (wanted = `melody_model is not None`) and in `arrange_candidates` (wanted = `melody_proposer is not None`), in both places right after `_validate_pick`.
- `engine.check` runs inside `_ranked_candidates`, not earlier: the order in which today's errors appear must not move.
- Before sharing `bars` and `hands` between candidates, confirm nothing mutates them (`arrange_fingerstyle`, `repair_identity`); if something does, copy per candidate. The digest check is the proof.

- [ ] **Step 1: Write the failing wiring tests** (`tests/unit/test_compose_engines_wiring.py`):

```python
def test_no_engine_name_is_tested_outside_the_registry():
    for mod in (api, scoring):
        src = inspect.getsource(mod)
        assert not re.search(r"""melody_engine\s*(==|!=)\s*["']""", src), mod.__name__

def test_the_request_is_built_once_per_compose(monkeypatch):
    calls = []
    real = api.choose_bar_shapes
    monkeypatch.setattr(api, "choose_bar_shapes", lambda *a, **k: calls.append(1) or real(*a, **k))
    api.arrange(SCALE, PROG, bars_per_chord=2, seed=5, candidates=6, melody_engine="tune")
    assert len(calls) == 1

def test_an_engine_that_takes_no_prior_refuses_a_melody_model(monkeypatch):
    # register a stand-in "tune" whose traits have takes_prior=False (monkeypatch the registry table)
    with pytest.raises(ValueError) as e:
        api.arrange_candidates(SCALE, PROG, melody_engine="tune", melody_proposer=FAKE_PROPOSER)
    assert str(e.value) == "a melody model needs melody_engine 'rules', got 'tune'"

def test_check_runs_before_write(monkeypatch):
    # a stand-in engine whose check raises CompositionError("no"): arrange raises it and write is never called
```

- [ ] **Step 2: Run them; expect** the first two to fail (name tests exist; six calls).
- [ ] **Step 3: Make the changes above.**
- [ ] **Step 4: Run** the new tests, the three gates, and the digest check. Expected: all pass, `OK <n> digests` (every section, including `cli`).
- [ ] **Step 5: Time it before and after.** Time `api.arrange(Scale.parse("G:major"), chords of "G Em C D", bars_per_chord=2, tempo_bpm=76, seed=1, candidates=200, melody_engine="tune", melody_pick="phrase")` three times on this commit and three times on its parent (check the parent out with `git worktree add --detach <scratchpad>/parent HEAD~1`, run with `PYTHONPATH=<scratchpad>/parent/src`, then `git worktree remove` it; never `git stash`). Report both medians. Expected: this commit is not slower.
- [ ] **Step 6: Commit** `refactor(compose): the composer asks the engine registry; one melody request per compose`.

---

### Task 3: The shared frame, the copy table and the copy guard

**Files:**
- Create: `src/music_decoder/compose/engines/grid.py`, `copyguard.py`, `scripts/build_engine_data.py`, `src/music_decoder/compose/data/engines/grid.npz`, `copy_runs.npz`
- Modify: `src/music_decoder/compose/tune.py` (rename `_notes` to `bar_notes`, its one caller updated; nothing else)
- Test: `tests/unit/test_compose_engines_grid.py`, `tests/unit/test_compose_engines_copyguard.py`

**Interfaces:**
- Consumes: `MelodyRequest`, `Engine`; `compose.tune.bar_notes(bar, pattern, pitches, eighth_s) -> list[Note]`; `compose.phrase_tokens.{chord_code, QUALITIES}`; `compose.harmony.{tonic_pc, chord_pcs}`; `compose.rules.cadence_pc`; `errors.{CompositionError, InvalidProgressionError}`.
- Produces:

```python
# grid.py
BARS, SLOTS_PER_BAR, N_SLOTS, LAST = 8, 8, 64, 56
REL_LO, REL_HI, N_PITCH, NO = -12, 19, 32, 32      # NO: the row value of a slot with no onset
MIN_NOTES, MAX_DRAWS = 8, 12

@dataclass(frozen=True)
class Grid:
    anchor: int                      # MIDI pitch of relative pitch 0: a tonic
    tonic_pc: int
    mode: int                        # 0 major, 1 minor
    tempo_bpm: float
    root: npt.NDArray[np.int64]      # [64] chord root relative to the tonic, 0..11
    quality: npt.NDArray[np.int64]   # [64] index into phrase_tokens.QUALITIES
    mask: npt.NDArray[np.bool_]      # [64, 32]: pitch anchor + REL_LO + j may sound in the slot; row 56 holds cadence-class pitches only

def make_grid(request: MelodyRequest, name: str) -> Grid   # name: the engine's, for error messages
def limited_threads(n: int = 4) -> ContextManager[None]     # torch.set_num_threads(n), restored on exit; imports torch inside

class GridEngine(ABC):
    name: ClassVar[str]
    def check(self, request: MelodyRequest) -> None
    def write(self, request: MelodyRequest, seeds: Sequence[int]) -> list[tuple[Note, ...]]
    @abstractmethod
    def _draw(self, grid: Grid, rngs: Sequence[np.random.Generator]) -> npt.NDArray[np.int64]
        # [len(rngs), 64]; each cell a pitch index 0..31 or NO; row i draws only from rngs[i]

# copyguard.py
RUN = 11
class CopyTable:
    def has_run(self, onsets16: Sequence[int], pitches: Sequence[int]) -> bool     # some RUN-note run is a training run
    def copies(self, melody: Sequence[Note], tempo_bpm: float) -> bool             # onsets16 = round(start_s * tempo_bpm / 15)
def load_copy_table() -> CopyTable                                                  # the shipped file, read once per process
class CopyGuard:                                                                    # an Engine around an Engine
    def __init__(self, inner: Engine, name: str, table: Callable[[], CopyTable] = load_copy_table, max_redraws: int = 16)
    redraws: int                                                                    # melodies drawn again so far
```

Decisions:
- **`check`**: `request.piece.n_bars != 8` raises `InvalidProgressionError(f"melody_engine {self.name!r} writes 8-bar pieces; this one has {n} bars")`.
- **Anchor** (`make_grid`): candidates are the MIDI pitches `a` in 24..96 with `a % 12 == tonic_pc`. `share(a)` = the mean over the 8 bars of the sum of `rel_hist[mode, j]` over the `j` with `a + REL_LO + j` in that bar's `allowed`. Take the largest share; ties go to the lower `a`. `rel_hist` is `grid.npz`'s `rel_hist`, float64 `[2, 32]`: per mode, the share of the training passages' onsets at each relative pitch (rows sum to 1).
- **Mask**: row `s` is bar `s // 8`'s `allowed` inside `anchor + REL_LO .. anchor + REL_HI`. Row 56 keeps only pitches whose class is `cadence_pc(piece.scale, piece.progression[-1])`. A bar whose rows are all False, or an empty row 56, raises `CompositionError(f"melody_engine {name!r}: bar {b + 1} has no reachable pitch in its range")`.
- **`write`** (the template): `make_grid`; one `np.random.default_rng(seed)` per seed; call `_draw` for the rows still missing, up to `MAX_DRAWS` times, each row from its own generator; a row is kept when it has at least `MIN_NOTES` onsets, an onset on slot 56 and none on 57..63. Rows still missing after `MAX_DRAWS` raise `CompositionError(f"melody_engine {name!r}: no melody after {MAX_DRAWS} draws")`. Every onset of a kept row must be True in the mask, else `CompositionError(f"melody_engine {name!r} wrote an unreachable pitch in bar {b + 1}")`: the frame checks, it does not trust `_draw`.
- **Notes**: per bar, `bar_notes(bar, onset slots within the bar, their MIDI pitches, 30 / tempo_bpm)`; bars without onsets give no notes.
- **Run keys**: for each run of 11 notes, the row of its 10 intervals then its 10 onset gaps (sixteenths) as int64, cast to uint64, times `mult` (20 odd uint64), summed with wrap-around, shifted right 32 bits: a uint32. `copy_runs.npz` holds `mult` (uint64 `[20]`) and `keys` (sorted distinct uint32). The multipliers live in the file, so the keys never depend on a numpy random stream.
- **`CopyGuard.write`**: write all seeds with the inner engine; while some melodies copy and fewer than `max_redraws` rounds have run, write those again in one inner call with the seeds `int(np.random.SeedSequence([seed, attempt, RUN]).generate_state(1)[0])`, `attempt` = 1, 2, ... (the third number keeps them apart from `candidate_seeds`). Copies left after `max_redraws` rounds raise `CompositionError(f"melody_engine {name!r}: a candidate still copied a training tune after {max_redraws} redraws")`. `check` is the inner engine's.
- **`scripts/build_engine_data.py`**: `python scripts/build_engine_data.py {grid,copy,diffusion,rhythm-pitch,imitation,all}`. This task writes `grid` (from `windows_train.npz`'s `pitch` and `mode`; `NO_ONSET` is -128) and `copy` (from `songs_train.jsonl`: each line's `notes` are `[onset16, duration16, pitch]`; `mult` drawn once from `np.random.default_rng(11)` as odd numbers below 2**63 and stored). Paths: `~/.music-decoder/research/melody-algos/{data,models}`. It prints each file's size and, for `copy`, the number of keys (expected about 1,980,000). Later tasks add their targets.

- [ ] **Step 1: Write the failing frame tests** (`test_compose_engines_grid.py`) with a stand-in subclass `Fixed(GridEngine)` whose `_draw` returns rows given to it:

```python
def test_bar_counts(request_for):
    for chords, bars in (("C G Am F", 2), ("C G Am F C G Am F", 1), ("C G", 4), ("C", 8)):
        Fixed().check(request_for(chords, bars))                       # accepted
    for chords, bars, n in (("C G Am F", 1, 4), ("C G Am F", 4, 16)):
        with pytest.raises(InvalidProgressionError) as e:
            Fixed().check(request_for(chords, bars))
        assert str(e.value) == f"melody_engine 'fixed' writes 8-bar pieces; this one has {n} bars"

def test_anchor_is_the_tonic_that_covers_most_training_notes():
    # allowed = range(A - 12, A + 18) in every bar for A = 60 (C major): make_grid(...).anchor == 60

def test_mask_follows_each_bars_reachable_pitches_and_the_cadence():
    # bar 2 allowed {60, 64}: rows 16..23 are True only at those two pitches;
    # row 56 is True only at pitches of class cadence_pc(scale, last chord)

def test_a_bar_with_no_pitch_in_range_names_the_bar():
    # bar 3 allowed {20}: CompositionError "melody_engine 'fixed': bar 3 has no reachable pitch in its range"

def test_rows_become_notes_by_tunes_rule():
    # a row with onsets at slots 0, 3, 8 and 56: starts (slot * eighth), ends start + 0.95 * gap-to-next-onset-or-bar-line,
    # velocities 80 on slot 0 of a bar, 75 on slot 4, else 70; the last note lasts 0.95 * 8 eighths

def test_a_short_row_is_drawn_again_from_the_same_stream():
    # _draw returns 5 onsets on the first call, 9 on the second: write returns the second; the generator passed is the same object

def test_no_melody_after_max_draws_raises():
def test_an_unreachable_pitch_from_draw_raises():
def test_a_tuning_other_than_standard_gives_every_bar_a_mask():
    # the request api._melody_request builds for G:major "G Em C D" x2 in each of tabs.tuning.PRESETS:
    # make_grid returns, and every bar has at least one True per row
def test_limited_threads_restores_the_count():
```

- [ ] **Step 2: Run; expect** import failure. **Step 3:** rename `tune._notes` to `bar_notes`, write `grid.py`, and the `grid` target of the build script; run it to make `grid.npz`. **Step 4:** run the frame tests; expect pass.
- [ ] **Step 5: Write the failing copy tests** (`test_compose_engines_copyguard.py`) with a hand-made `CopyTable` (built from two short "songs" through the same key function):

```python
def test_a_run_of_a_training_song_is_found_whatever_its_key_and_start():
    # the song's notes transposed by +5 and shifted by 32 sixteenths: has_run is True
def test_a_melody_with_ten_notes_has_no_run():             # False
def test_one_changed_interval_in_every_run_is_not_a_copy():
def test_the_guard_redraws_a_copy_with_a_derived_seed():
    # inner stand-in returns the copying melody for seed 7 and a clean one for any other seed:
    # guard.write(req, [7, 8]) returns two clean melodies, guard.redraws == 1,
    # and the inner engine was asked for int(np.random.SeedSequence([7, 1, 11]).generate_state(1)[0])
def test_a_guard_that_cannot_escape_raises():
    # inner always copies: CompositionError "melody_engine 'x': a candidate still copied a training tune after 16 redraws"
def test_the_shipped_table_loads_once_and_is_sorted():
    # load_copy_table() is load_copy_table(); keys dtype uint32, strictly increasing, 1_900_000 < len < 2_000_000; mult all odd
```

- [ ] **Step 6: Run; expect** failure. **Step 7:** write `copyguard.py` and the `copy` target; run it to make `copy_runs.npz` (about 7.9 MB). **Step 8:** run all new tests, the three gates and the digest check (`tune.py`'s rename must leave every digest equal; if it does not, undo the rename and have `grid.py` carry its own copy of the rule, and say so in the report).
- [ ] **Step 9: Commit** `feat(compose): the 8-bar grid frame, the copy table and the copy guard for new melody engines`.

---

### Task 4: The `diffusion` engine

**Files:**
- Create: `src/music_decoder/compose/engines/diffusion.py`, `src/music_decoder/compose/data/engines/diffusion.npz`
- Modify: `scripts/build_engine_data.py` (target `diffusion`)
- Test: `tests/unit/test_compose_engines_diffusion.py`

**Interfaces:**
- Consumes: `grid.{Grid, GridEngine, NO, N_PITCH, LAST, N_SLOTS, limited_threads}`.
- Produces: `class DiffusionEngine(GridEngine)` with `name = "diffusion"` and a no-argument constructor; `diffusion.Net` (the network class, importable by the research trainer later).

Port from `spikes/melody_algos/masked_diffusion/train.py` (`Block`, `Net`, `tempo_bucket`, `TEMPO_EDGES`, `SIZE`) and `generate.py` (`probabilities`, `draw`, `sample`, `cadence_start`), reading that folder's `NOTES.md` first. Decisions:
- Keep only the chosen sampler: random order, one slot per step, temperature 0.95. The confidence order, the cosine schedule, the noise and the refinement rounds are not ported.
- Start: slots 0..56 MASK, 57..63 "no onset". Allowed classes per slot: the grid's mask row plus "no onset", except slot 56 where "no onset" is off. This replaces the research `base_allowed` and its last-resort range.
- Random numbers as in research: per row its permutation of the free slots from its generator, then per step `rng.random(64)` from each row's generator.
- `Net` keeps its constructor arguments (`d, layers, heads, ff, drop`) so a trainer can build it with dropout.
- `diffusion.npz`: the state dict's tensors as float32 under `w.<name>`, and `meta`, a one-element string array holding JSON: `{"d": 128, "layers": 4, "heads": 4, "ff": 512, "tempo_edges": [85, 95, 105, 115, 125, 135, 150], "temperature": 0.95}`. The build target reads `models/masked_diffusion/model.pt` with `torch.load(..., map_location="cpu", weights_only=True)`, writes the file, loads it back into a fresh `Net` and asserts every tensor equal.
- The weights load once per engine object, on the first `_draw`; `_draw` runs inside `limited_threads()`.

- [ ] **Step 1: Write the failing tests** (real shipped weights, 3 seeds, so they stay fast):

```python
REQ = request_for("G:major", "G Em C D", bars_per_chord=2, tempo=76)     # api._melody_request(...)[0] in standard tuning

def test_every_note_is_reachable_in_its_bar():
    for melody in DiffusionEngine().write(REQ, [1, 2, 3]):
        for n in melody:
            assert n.pitch in REQ.allowed[int(n.start_s // REQ.piece.bar_s + 1e-9)]

def test_the_last_bar_holds_one_note_on_its_first_beat_with_the_cadence_class():
def test_at_least_eight_notes():
def test_the_same_call_gives_the_same_melodies():          # two engines, same request and seeds: equal lists
def test_different_seeds_give_different_melodies():
def test_a_four_bar_piece_is_refused():                    # message of Task 3 with 'diffusion'
def test_extreme_tempos_and_an_unusual_chord_write_a_melody():
    # tempo 40 and 240; progression "Cadd9 G Am F" x2 (or another chord whose quality code is "other": check with phrase_tokens.chord_code)
def test_constructing_reads_no_file(monkeypatch):          # np.load patched to fail: DiffusionEngine() and .check(REQ) still work
```

- [ ] **Step 2: Run; expect** import failure. **Step 3:** write the build target and run it; write `diffusion.py`. **Step 4:** run the tests, the three gates, the digest check.
- [ ] **Step 5: Measure** the seconds for `DiffusionEngine().write(REQ, list(range(200)))` and report it (expected near 20 s; no gate).
- [ ] **Step 6: Commit** `feat(compose): the diffusion melody engine (masked diffusion over the 8-bar grid)`.

---

### Task 5: The `rhythm-pitch` engine

**Files:**
- Create: `src/music_decoder/compose/engines/rhythm_pitch.py`, `src/music_decoder/compose/data/engines/rhythm_pitch.npz`
- Modify: `scripts/build_engine_data.py` (target `rhythm-pitch`)
- Test: `tests/unit/test_compose_engines_rhythm_pitch.py`

**Interfaces:**
- Consumes: as Task 4.
- Produces: `class RhythmPitchEngine(GridEngine)` with `name = "rhythm-pitch"`; `rhythm_pitch.{RhythmModel, PitchModel}`.

Port from `spikes/melody_algos/rhythm_pitch_transformer/train.py` (`conditioning`, `Block`, `CondEmbed`, `causal_mask`, `RhythmModel`, `PitchModel`, `draw`, `sample_rhythm`, `sample_pitch`) and `generate.py` (`piece_cond`, `draw_rhythms`, `draw_tunes`, `to_tune`), reading `NOTES.md` first. Decisions:
- Samplers: temperature 1.0 for both stages (plain softmax). Typical sampling is not ported.
- Rhythm: slots 0..55 drawn from `rng.random(56)` per row; a rhythm with fewer than 7 onsets is drawn again from the same generator, up to 50 times, then `CompositionError`; then an onset on slot 56.
- Pitch: `sample_pitch`'s `window` becomes the grid's mask: at each slot, logits of pitches that are False in that slot's row are set to minus infinity before the softmax. Slots 0..55 from `rng.random(56)` per row.
- The last note: the pitch of mask row 56 nearest the previous note, ties to the lower.
- The module constants `D, HEADS, DROPOUT` and the layer counts stay as in research so a trainer can import the classes; the engine uses `eval()` and draws inside `limited_threads()`.
- `rhythm_pitch.npz`: `rhythm.<name>` and `pitch.<name>` float32, and `meta` JSON `{"d": 128, "heads": 4, "rhythm_layers": 4, "pitch_enc_layers": 2, "pitch_dec_layers": 4, "tempo_edges": [80, 95, 110, 125, 140], "max_dist": 16}`. The build target reads `models/rhythm_pitch_transformer/{rhythm,pitch}.pt` (weights only), writes, loads back and asserts equality.

- [ ] **Step 1: Write the failing tests**: the same eight as Task 4 with `RhythmPitchEngine` and the name `'rhythm-pitch'`, plus:

```python
def test_the_last_note_is_the_cadence_pitch_nearest_the_note_before_it():
```

- [ ] **Step 2: Run; expect** import failure. **Step 3:** build target, run it, write `rhythm_pitch.py`. **Step 4:** tests, gates, digest check.
- [ ] **Step 5: Measure** 200 seeds (expected near 5 s). **Step 6: Commit** `feat(compose): the rhythm-pitch melody engine (rhythm model, then pitch model)`.

---

### Task 6: The `imitation` engine

**Files:**
- Create: `src/music_decoder/compose/engines/imitation.py`, `src/music_decoder/compose/data/engines/imitation.npz`
- Modify: `scripts/build_engine_data.py` (target `imitation`)
- Test: `tests/unit/test_compose_engines_imitation.py`

**Interfaces:**
- Consumes: `grid.*`, `copyguard.{CopyTable, load_copy_table}`.
- Produces: `class ImitationEngine(GridEngine)` with `name = "imitation"` and `__init__(self, table: Callable[[], CopyTable] = load_copy_table)`; `imitation.structure_of(onset: npt.NDArray[np.bool_], dirs: npt.NDArray[np.int8]) -> Structure` and `imitation.usable(st: Structure) -> bool` (the build script uses both); `ImitationEngine.last_seed_songs: list[int]`, the seed song of each row of the latest `_draw`.

Port from `spikes/melody_algos/structure_imitation/generate.py` (`kernels`, `interval_table`, `Structure`, `structure`, `usable`, `seed_pool`, `scale_shift`, `realise`, `Generator.write`, `Generator.piece`, and the constants they use, `BETA, GAMMA, DELTA = 0.7, 0.3, 0.5`, `FIT = "product"`), reading `NOTES.md` first. Not ported: `learn` and its helpers (the build script calls the research code for the tables), the own-checks, the samples, the validation tuning. Decisions:
- **`imitation.npz`**: the research `stats.npz` arrays under their names (`deg, ivl_cnt, unsigned, reg, centre, ct, literal, diatonic`), and the structure library, one row per **usable** training passage in the order of `windows_train.npz`: `lib_window` int32 (the passage's row there), `lib_mode` int8, `lib_song` int32, `lib_onset` bool `[M, 56]` (the seven sung bars), `lib_dir` int8 `[M, 56]` (the direction of the move into each onset: -1, 0, 1; 0 at slots without an onset), `lib_change` bool `[M, 56]` (the chord differs from the slot before). No pitch and no chord of any passage is stored.
- `structure_of` rebuilds bars, `src`, `group` and `span` from a row's onsets and directions, exactly as the research `structure` does from pitches.
- **Seed pool** per grid: rows of the grid's mode, by distance between `lib_change` and the piece's own change pattern (a change on a bar's first slot when the bar's chord code differs from the bar before, bars 1..6), widened one distance at a time until at least 60 songs have a row; fewer than 60 at every distance raises `CompositionError`.
- **Candidates in one `_draw` call share the pool**: for each row in order, with its generator: draw a song from the songs not yet used (`sorted`, `rng.integers`, pop), one of its passages (`rng.choice`), then up to 8 realisations. When every song has served, the list starts again from all songs. A candidate that has dropped 50 seeds raises `CompositionError(f"melody_engine 'imitation': no seed passage fits this piece's reachable pitches")`.
- **The mask**: a note's allowed pitches are the research's (the window around the drawn centre, the scale-or-chord rule when drawn) and the grid's mask row of its slot. Moved bars already drop a move with a zero-weight note.
- **The ending**: for a last sung pitch `p`, the cadence note is the pitch of mask row 56 nearest `p`, ties to the lower; `ending` weighs `p` by the interval to it, and is 0 where that note lies more than 9 semitones from the centre, as in research.
- **A realisation is rejected** when it is infeasible or when `table().has_run(2 * slot, pitch)` finds a training run. The research checks for readability and against the seed's own rows are not ported (spec 6.5 and 7).
- `Structure` rows are cached per library row.

- [ ] **Step 1: Write the failing tests**: the eight of Task 4 with `ImitationEngine` and `'imitation'`, plus:

```python
def test_two_hundred_candidates_from_a_small_pool():
    melodies = ImitationEngine().write(REQ_MINOR, list(range(200)))      # E:minor "Em Am Em B" x2: research pool 86..179 songs
    assert len(melodies) == 200 and all(len(m) >= 8 for m in melodies)

def test_candidates_use_different_songs_until_the_pool_has_served():
    # engine.last_seed_songs after write: its first min(number of pool songs, n) entries are distinct

def test_a_realisation_that_copies_a_training_run_is_drawn_again():
    # a CopyTable stand-in whose has_run is True on the first call only: write still returns, and has_run was called twice

def test_the_library_holds_no_pitches():
    # np.load(imitation.npz).files == the eight tables + the six lib_ arrays, nothing else; lib_dir values in {-1, 0, 1}
```

- [ ] **Step 2: Run; expect** import failure. **Step 3:** write `structure_of` and `usable` first, then the build target (it imports them, and the research `learn()` through `sys.path` as the spikes do, or copies `models/structure_imitation/stats.npz`), run it, and write the rest. **Step 4:** tests, gates, digest check.
- [ ] **Step 5: Measure** 200 seeds (expected under 2 s) and report the library's row count and the file size. **Step 6: Commit** `feat(compose): the imitation melody engine (a real passage's structure, new pitches)`.

---

### Task 7: Register the three engines; the CLI and the documents

**Files:**
- Modify: `src/music_decoder/compose/model.py` (`MelodyEngine`), `compose/engines/registry.py`, `cli/main.py` (help of `--melody-engine`, `--melody-pick`, `--melody-model`), `compose/api.py` (docstrings that list engines), `docs/usage.md`, `docs/architecture-overview.md`, `docs/architecture-technical.md`
- Modify tests that pin two names: `tests/unit/test_compose_engines_registry.py`, `tests/unit/test_compose_scoring.py` (the two message assertions), any other the suite shows
- Test: `tests/unit/test_compose_engines_selectable.py` (new)

**Interfaces:**
- Consumes: `DiffusionEngine`, `RhythmPitchEngine`, `ImitationEngine`, `CopyGuard`.
- Produces: `MelodyEngine = Literal["tune", "rules", "imitation", "diffusion", "rhythm-pitch"]`; `engines.engine(name)` for the three new names returns `CopyGuard(<engine>, name)`.

Decisions:
- Traits of the three: `score_terms="bands"`, `phrase_pick=True`, `default_pick="phrase"`, `takes_prior=False`, `experimental=True`. Summaries: `imitation`: `"imitation keeps a real passage's rhythm and writes new pitches"`; `diffusion`: `"diffusion fills the eight bars with a small network"`; `rhythm-pitch`: `"rhythm-pitch writes the rhythm, then the pitches, with two networks"`.
- `--melody-engine` help, built from the traits: `"fingerstyle: the melody generator; " + ", ".join(summaries of the engines that are not experimental) + "; experimental, 8-bar pieces only: " + ", ".join(summaries of the experimental ones)`.
- `--melody-pick` help: `"fingerstyle, engines other than " + quoted(names without phrase_pick) + ": how the best candidate is chosen; phrase by a phrase model trained on real melodies, bands by real tunes' statistics (composer version 7) [default: phrase, or bands with --melody-engine " + names whose default pick is bands + "]"`.
- `--melody-model` help gains, before the parenthesis: `"; engines " + quoted(names with takes_prior, joined by 'or') + " only "`.
- `docs/usage.md`: the synopsis line, the `--melody-engine` bullet (one line per engine, the three marked experimental and 8-bar only, `--melody-model` refused), the `melody_engine=` API paragraph and the metadata note. The two architecture documents: one paragraph each on the interface, the registry, the frame and the guard, and the data files' sizes. Plain statements; no history of how it was built.
- `COMPOSER_VERSION` stays 8: no seed of an existing engine changes.

- [ ] **Step 1: Write the failing tests** (`test_compose_engines_selectable.py`):

```python
NEW = ("imitation", "diffusion", "rhythm-pitch")

def test_names():
    assert engines.engine_names() == get_args(MelodyEngine) == ("tune", "rules", *NEW)

@pytest.mark.parametrize("name", NEW)
def test_traits(name):
    t = engines.traits(name)
    assert (t.score_terms, t.phrase_pick, t.default_pick, t.takes_prior, t.experimental) == ("bands", True, "phrase", False, True)

@pytest.mark.parametrize("name", NEW)
def test_arrange_with_a_new_engine(name):
    a = api.arrange(Scale.parse("G:major"), CHORDS, bars_per_chord=2, tempo_bpm=76, seed=4, candidates=3, melody_engine=name)
    assert a.candidates == 3 and len(a.melody) >= 8
    assert a == api.arrange(... the same call ...)                                   # same call, same music

@pytest.mark.parametrize("name", NEW)
def test_the_phrase_pick_and_one_candidate_work(name):
    api.arrange(..., candidates=1, melody_engine=name, melody_pick="phrase")
    api.arrange(..., candidates=2, melody_engine=name, melody_pick="bands")

@pytest.mark.parametrize("name", NEW)
def test_a_new_engine_in_drop_d(name):                                              # tuning=PRESETS["Drop_D"]: a melody, every note reachable

@pytest.mark.parametrize("name", NEW)
def test_a_four_bar_piece_is_refused(name):                                         # InvalidProgressionError, Task 3's message

@pytest.mark.parametrize("name", NEW)
def test_a_melody_model_is_refused_before_anything_loads(name, tmp_path):
    with pytest.raises(ValueError) as e:
        api.compose_with_options(SCALE, CHORDS, out_dir=tmp_path, melody_engine=name, melody_model="amt")
    assert str(e.value) == f"a melody model needs melody_engine 'tune' or 'rules', got {name!r}"

@pytest.mark.parametrize("name", NEW)
def test_strum_ignores_a_new_engine(name):
    # 4 bars, style="strum": equal to the same call with melody_engine="rules"; a subprocess shows no engines.<module> in sys.modules

def test_phrase_pick_message_lists_the_engines():
    with pytest.raises(ValueError) as e:
        api.arrange_candidates(SCALE, CHORDS, melody_engine="rules", melody_pick="phrase")
    assert str(e.value) == "melody_pick='phrase' needs melody_engine='tune', 'imitation', 'diffusion' or 'rhythm-pitch'"

def test_a_tune_compose_loads_no_new_engine_module():
    # subprocess: arrange(..., melody_engine="tune", candidates=2); none of engines.{grid,copyguard,diffusion,rhythm_pitch,imitation} in sys.modules

def test_cli_help_marks_the_new_engines_experimental():
    out = CliRunner().invoke(main, ["compose", "--help"]).output
    assert "experimental" in out and "[tune|rules|imitation|diffusion|rhythm-pitch]" in out
```

- [ ] **Step 2: Run; expect** failures. **Step 3:** make the changes; update the tests that pinned two names (the registry tests of Task 1, the two message assertions in `test_compose_scoring.py`, which become `'melody_pick="phrase" needs melody_engine="tune", "imitation", "diffusion" or "rhythm-pitch"'`).
- [ ] **Step 4: Run** the full unit suite and the three gates.
- [ ] **Step 5: Run the digest check.** Expected: it exits 1 and lists exactly two keys, `cli/help/compose` and `cli/error/compose --melody-pick phrase --melody-engine rules`. Any other key is a defect. Paste its output into the report.
- [ ] **Step 6: Run one real compose per new engine** and confirm each writes a take: `../../.venv/bin/python -c "from music_decoder.cli.main import main; main()" compose --scale G:major --progression "G Em C D" --bars 2 --tempo 76 --seed 1 --melody-engine <name> --out <scratchpad>/takes` (with `PYTHONPATH=src`, so the worktree's code runs, not the installed checkout's). Report the seconds each took and delete the takes.
- [ ] **Step 7: Commit** `feat(compose): imitation, diffusion and rhythm-pitch are selectable melody engines`.

---

### Task 8: The port check and the report

**Files:**
- Create: `spikes/melody_algos/engine_port_check.py`, `docs/reports/2026-12-melody-engines.md`

**Interfaces:**
- Consumes: `DiffusionEngine`, `RhythmPitchEngine`, `ImitationEngine` (bare, no guard), `engines.engine(name)` (guarded), `api._melody_request`, `MelodyRequest`; the research harness `common/contract.py` (`pieces`, `from_notes`, `Spec`) and `common/evaluate.py` (`score_tunes`, `mark_duplicates`, `rating`).

`python spikes/melody_algos/engine_port_check.py research|guitar` writes `~/.music-decoder/research/melody-algos/out/engine_check_<mode>.json` and prints a table. Decisions:
- **`research`** (spec 7.3): for each of the three bare engines and each of the eight pieces, a request with `allowed = frozenset(range(A - 12, A + 18))` in every bar, `A = spec.anchor`, and seeds `spec.seed * 1000 + k` for `k` in 0..49. Melodies become tunes with `contract.from_notes`, are scored with `evaluate.score_tunes`, rows get `piece` and `k`, then `mark_duplicates`. A tune is **unreadable** when its only problem is the readability one or a judge returns no distance. Per engine: the unreadable share; the mean of `rating` (0 for a duplicate) over the readable tunes; the copied share; the research mean (5.77 `imitation`, 5.69 `diffusion`, 5.52 `rhythm-pitch`); PASS when the two means differ by at most 0.30.
- **`guitar`** (spec 7.4): the same pieces and seeds through `engines.engine(name)` with the request `api._melody_request(spec.piece, STANDARD_EADGBE, None)[0]`; the same numbers, plus the guard's `redraws` over the 400 melodies.
- A failing gate is not tuned away: report the numbers and stop with status DONE_WITH_CONCERNS.
- The report: what was run, the two tables, the seconds per 200 candidates measured in Tasks 4 to 6, the data files' sizes, and what the numbers do not show (the rating measures typicality, nobody has listened). Lead with the result.

- [ ] **Step 1: Write the script.** **Step 2: Run `research`**; expected three PASS lines. **Step 3: Run `guitar`.** **Step 4: Write the report** from the two JSON files. **Step 5:** `ruff check src tests`, the unit suite and the digest check (the same two keys as Task 7, nothing else). **Step 6: Commit** `docs(report): melody engines, the port check and the guitar limit's cost`.

---

### Task 9 (the controller, not a subagent): listen, clean up

- [ ] Compose `--melody-engine <name>` for each of the three on two test pieces (pieces 1 and 5 of `scripts/data/blind_round_pieces.json`: G major at 76 bpm, E minor at 78 bpm) with the default pick of 200; convert the six WAVs to MP3; send them to the user as six files; delete the takes.
- [ ] Final whole-branch review, then delete `scripts/refactor_digests.baseline.json`, `~/.music-decoder/research/melody-algos/out/engine_check_*.json` and the training export `~/.music-decoder/research/melody-algos/data/` (this work's own, 122 MB).
- [ ] The finishing menu: merge, pull request, or keep.
