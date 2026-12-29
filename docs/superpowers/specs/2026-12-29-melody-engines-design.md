# Selectable melody engines: one interface, five engines

Date: 2026-12-29. Status: for the user's approval. Branch `feat/melody-engines`, cut from
`research/melody-algorithms` (b5943a9) because the three research algorithms live there; nothing is merged or
pushed.

This is the first of three designs the user asked for on 2026-12-29 ("I want to switch algorithms as well as
tidy the entire code ... apply dry, Yagni, solid principles and use design patterns wherever applicable"):

1. **this one**: the engine interface in the shipped composer, and the top three research algorithms as engines;
2. the research code (`spikes/melody_algos/`) tidied onto shared parts;
3. a second DRY / YAGNI / SOLID pass over the older code.

## 1. Why

The composer writes a fingerstyle piece by drawing many candidate melodies and keeping the best. Which
generator draws them is the `--melody-engine` option, and today there are two: `tune` (statistics of real
tunes, the default) and `rules` (composer v5). The research round of 2026-12-28 built ten more generators
as throwaway scripts and ranked them; three tied for first place. The user wants to choose any of those
three when composing, and wants the code that selects an engine to be built the way a textbook would build
it.

Today the choice is an `if` on the engine's name, and the name is tested again in five more places:

| What depends on the engine | Where the name is tested today |
|---|---|
| which function writes the melody | `compose/api.py` `_arrange_fingerstyle` |
| which melody terms the score uses | `compose/scoring.py` `score_arrangement` |
| whether the phrase pick is allowed | `compose/api.py` `_validate_pick`, `compose/scoring.py` |
| which pick is the default | `compose/api.py` `_resolved_options` |
| which scale the audio re-rank uses | `compose/api.py` (the `aesthetics.SYMBOLIC_SCALE_RULES` line) |
| the valid names | `compose/model.py` (`MelodyEngine`), `_validate_engine`'s message |

A third engine would add a branch in each of those places. The clean-up of 2026-12-02 left this alone on
purpose ("two melody engines ... a strategy-class tree would add indirection for no second user"). With five
engines that reason is gone.

## 2. Goals, non-goals, anti-goals

**Goals**

- One interface for a melody engine, and a registry of engines by name. Adding an engine means adding one
  module and one registry line; no other file tests an engine's name.
- `tune` and `rules` behind that interface, giving the same music as today for every seed.
- Three new engines, selectable with `--melody-engine` and through `compose_with_options(melody_engine=)`,
  `arrange()` and `arrange_candidates()`:

  | Name | Research name | What it does |
  |---|---|---|
  | `imitation` | structure_imitation | keeps a real passage's rhythm and repeat pattern, writes new pitches |
  | `diffusion` | masked_diffusion | a small network fills the 64 slots in random order |
  | `rhythm-pitch` | rhythm_pitch_transformer | one network writes the rhythm, a second the pitches |

- Each new engine writes only pitches the guitar hand can reach in each bar, and it applies that limit while
  it writes, not afterwards (approach A, section 5).
- The pick of 200 by the phrase model works with the three new engines exactly as it does with `tune`.

**Non-goals**

- Changing the default engine. `tune` stays the default until a listening round says otherwise.
- Retraining or improving any model. The three models are the ones the research round trained.
- Pieces that are not 8 bars long, for the three new engines (section 6.5).
- The other seven research algorithms, and tidying `spikes/melody_algos/` (design 2).
- Any clean-up of older code that this change does not need (design 3).
- The strum and arpeggio styles and the production renderer: they have no melody engine choice.

**Anti-goals** (the work has failed if any of these happens, even with every test green)

- A seed gives different music with `tune` or `rules`, or a take folder of theirs gets a different name.
- The public contract moves in any way other than: `MelodyEngine` gains three names, `--melody-engine` gains
  three choices, and help texts and error messages that list the engines change.
- `import music_decoder` or a compose with `tune` or `rules` loads anything it does not load today: no new
  engine's module, model or table. (The default compose already loads torch for the phrase pick.)
- A compose with `tune` or `rules` gets slower.
- A new engine returns a note outside the bar's reachable pitches.

## 3. What exists today

- `compose/api.py` `_ranked_candidates` calls `_arrange_fingerstyle(piece, tuning, seed, prior, engine)` once
  per candidate seed (12 candidates, or 200 with the phrase pick). Each call recomputes the bar shapes, the
  hand per bar and the reachable pitches, which do not depend on the seed, then calls `generate_tune` or
  `generate_melody`, then arranges the guitar part around the melody.
- Both melody functions take the same arguments: scale, progression, bars per chord, tempo, seed, the
  tessitura centre, the reachable pitches per bar, `final_whole_note=True` and an optional pitch prior.
- The reachable pitches are 12 to 16 pitches per bar, inside a window of about 17 semitones (MIDI 55 to 72
  for the eight test pieces in standard tuning). So the guitar limit is mainly a register limit.
- The research engines work on a fixed frame: 8 bars of 64 eighth-note slots, pitches as 32 values relative
  to an anchor (the tonic in some octave; -12 to +19 semitones), the chord of each slot as root and quality
  (`phrase_tokens.chord_code`), the mode and a tempo bucket. Their last bar is one held note on its first
  slot, which is also what the composer asks for.
- Their code is `spikes/melody_algos/{structure_imitation,masked_diffusion,rhythm_pitch_transformer}/`, each
  with a `NOTES.md` that describes the method exactly. Their trained files are in
  `~/.music-decoder/research/melody-algos/models/` (`masked_diffusion/model.pt` 3.1 MB,
  `rhythm_pitch_transformer/{rhythm,pitch}.pt` 7.7 MB, `structure_imitation/stats.npz` 0.1 MB).
- `structure_imitation` also reads the training passages while it writes: it draws a real passage as its
  seed and takes that passage's onset slots, the direction of every move and which bars repeat which.
- `torch` is already a hard dependency; `compose/phrase_model.py` imports it lazily.
- `scripts/refactor_digests.py` records and checks a digest of every output path of the composer, the
  renderer, the analysis and the CLI. It is how the last clean-up proved that nothing changed.

## 4. Constraints

- `ruff check src tests`, `mypy --strict src` and `pytest tests/unit` stay green after every task.
- `scripts/refactor_digests.py check` reports every digest equal after every task, against a baseline
  recorded on b5943a9 before any code moves. Two keys of its `cli` section must change, and only in the
  task that adds the three names: the help of `compose`, and the error for the phrase pick with an engine
  that does not allow it. Until that task both stay equal.
- The traps the 2026-12-02 design lists still hold: the order of random draws is behaviour, float
  expressions are not interchangeable, and the names tests patch stay module globals where they are
  (`compose.api`: `render_wav`, `MAX_FOLDER_CLAIMS`, `time`; `compose.tune`: `MAX_LEAP`,
  `HARMONY_EXPONENT`).
- `generate_tune` and `generate_melody` keep their signatures: tests, the evaluation and scripts call them.
- No import cycle in the composer. `compose/model.py` imports no composer module today and keeps it so.
- The user's instruction of 2026-12-27: delete what a run made once it is assessed, and keep memory use
  low. The training export this work needs (122 MB, re-made on 2026-12-29) is deleted at the end.
- Merging, pushing, and anything about licences or selling is the user's decision.

## 5. Approaches considered

The user chose **A** on 2026-12-29.

- **A. Engine classes, guitar limits applied while writing.** One interface, a registry, each new engine
  restricts its own choices to the reachable pitches at every note. More work per engine; the model knows
  the limit, so later notes are written to fit. **Chosen.**
- **B. Engine classes, write freely and move notes afterwards.** One shared step moves each note to the
  nearest reachable pitch. Fastest to build, but it changes intervals the model chose, so leaps and repeated
  notes appear that no model wrote.
- **C. A table from name to function, no classes.** Enough for `tune` and `rules`, but the neural engines
  hold a loaded model and write all 200 candidates in one pass, which a function can only do with hidden
  module state.
- Dropped earlier: letting the melody decide the guitar shapes. It would rewrite the fingerstyle arranger.

## 6. Design

### 6.1 The interface (Strategy)

A new package `src/music_decoder/compose/engines/`.

- **`MelodyRequest`**, a frozen value object: the `Piece`, the reachable pitches per bar, the tessitura
  centre and the optional pitch prior. It is everything an engine is given, built once per compose.
- **`Engine`**, a protocol with two methods:
  - `check(request)` raises if the engine cannot write this request (section 6.5);
  - `write(request, seeds)` returns one melody per seed, in the order of `seeds`, each a tuple of `Note`.
- Every melody ends as the composer needs: the last bar holds one note that starts on its first beat. The
  composer's fingerstyle path always asks for that, so the request has no switch for it.
- **Same call, same music.** A fixed request and list of seeds always gives the same melodies. Engines draw
  each candidate's random numbers from that candidate's own seed. The promise is per call: nothing promises
  that seed 7 gives the same melody in a batch of 12 as in a batch of 200 (for `tune` and `rules` it does,
  as today).

### 6.2 Facts about an engine live with the engine

- **`EngineTraits`**, a frozen value object, replaces the name tests of section 1:

  | Trait | `tune` | `rules` | the three new |
  |---|---|---|---|
  | melody terms of the score | bands | rules | bands |
  | phrase pick allowed | yes | no | yes |
  | default pick | phrase | bands | phrase |
  | uses a pitch prior (`--melody-model amt`) | yes | yes | no |

- The audio re-rank's scale follows the first row (the rules scale for `rules`, the other for the rest).
- `score_arrangement(melody_engine=...)` keeps its parameter and asks the registry for the trait. The three
  new engines are scored exactly as `tune` is.
- Asking a new engine for a pitch prior is an error that names the two engines that take one.

### 6.3 The registry (Registry and Factory)

- One table, name to (traits, factory). A factory imports its engine's module only when called, so reading
  the registry, the traits or the names loads neither torch nor any data file.
- `engine(name)` returns the engine, created once per process and kept, so a model is loaded once.
- `MelodyEngine` in `compose/model.py` stays a `Literal` and gains the three names: callers keep static
  checking, and the CLI keeps building its choices from it. The registry's names must equal
  `get_args(MelodyEngine)`; a unit test holds that, and so does a check when the registry is first read.
- Error messages that list engines are built from the names, not typed out.

### 6.4 `tune` and `rules` (Adapter)

- Two small classes call `generate_tune` and `generate_melody` once per seed with exactly today's arguments.
  Neither function changes.
- `_arrange_fingerstyle` is split along its two jobs: building the request (bar shapes, hands, reachable
  pitches, centre), which now happens once per compose, and arranging the guitar part around one melody,
  which happens once per candidate. `_ranked_candidates` calls `engine.check`, `engine.write` with all
  candidate seeds, then the second job for each melody.
- Building the request once is valid because nothing in it takes the seed (`choose_bar_shapes`,
  `hand_shape`, `final_bar_pitches`, the median centre). The digest check confirms it.

### 6.5 The three new engines

**Shared frame (Template Method).** The three engines share everything except how they draw. A common base
does these steps and each engine supplies only the draw:

1. Check the request: the piece is exactly 8 bars, otherwise an `InvalidProgressionError` that says the
   engine writes 8-bar pieces and how many bars this one has.
2. Choose the anchor: the tonic in the octave for which the reachable pitches cover the largest share of
   the training passages' notes (the passages' histogram of relative pitch ships with the engine data).
3. Build the grid inputs: per slot the chord root and quality, the mode, the tempo, and a mask of the
   pitches allowed in that slot, which is the bar's reachable pitches that fall inside the engine's 32
   values. A bar with no allowed pitch is an error that names the bar.
4. Draw one grid per seed (the engine's own step), each seed with its own random stream.
5. Check each grid: at least 8 notes, one held note in the last bar. A grid that fails is drawn again from
   the same stream, as the research code does.
6. Turn slots into notes: a note lasts until the next onset or the bar line, whichever comes first, with the
   length factor and the velocities of `tune.py`'s `_notes`. That rule moves to one shared function that
   `tune.py` also uses, if the digests stay equal; if they do not, `tune.py` keeps its own.

**The ending.** The last note's pitch class is the composer's cadence (`cadence_pc`), as `tune` does it.
The final bar's reachable set still holds every other pitch class, so the shared frame narrows the mask of
the last note to the cadence-class pitches of that set, and each engine chooses the octave. For `imitation`
and `rhythm-pitch` that is what research did. For `diffusion` it is a change: in research the model chose
its last pitch freely and matched the composer's pitch class in 14% to 68% of tunes, depending on the
piece. **My call**: one ending rule for every engine. The judges leave the last bar out of their score, so
this does not move the numbers of section 7.

**Each engine**, ported from its research script and `NOTES.md` with one change, the mask:

- `diffusion`: the sampler already takes an "allowed" table per slot; it becomes the mask of step 3. Sampler
  settings are the ones the research round chose (random order, 64 steps, temperature 0.95).
- `rhythm-pitch`: the pitch sampler already takes a pitch window; it becomes the per-slot mask. Samplers as
  chosen in research (temperature 1.0 for both stages).
- `imitation`: pitches outside the mask get zero weight in its exact draw. It needs the training passages'
  structures at run time, so those ship with it as a compact library: per passage its mode, onset slots,
  move directions, repeat pattern, chord-change pattern and song number, and nothing else of the passage
  (no pitches, no chords).
  - **Seed pool**, as in research: passages of the piece's mode whose chords change in the same places,
    widened one chord change at a time until at least 60 songs have one.
  - **200 candidates from a small pool. My call**: research let a song seed one tune per piece, and its
    pools held 86 to 179 songs, so 200 candidates would run dry. Here a song seeds one candidate until
    every song of the pool has served, then the pool starts again. Only one candidate is kept, so reuse
    among candidates costs nothing.
  - **Copies of the seed**: research compared a tune with its seed passage's own pitches. Every 11-note run
    of a passage is a run of its song, and the copy table below holds every such run, so the same check
    runs against the table inside `imitation`'s redraw loop (same random stream, 8 tries, as in research)
    and the library needs no pitches.

**The copy guard (Decorator).** A wrapper around an engine, itself an engine. It checks every melody for an
11-note run (intervals and onset gaps) that occurs in a training song and draws a copying melody again with
the next seed derived from its own; after 16 redraws it raises. The registry wraps the three new engines in
it. `imitation` keeps its own stricter checks from research inside it as well.

- The table is the 1,980,349 distinct runs of the 9,952 training songs, shipped as sorted 32-bit hashes
  (7.9 MB). A false match (about 1 tune in 100) only costs a redraw.
- `tune` and `rules` are not wrapped: their music must not change.

**Run time.** Everything runs on the CPU, with torch limited to 4 threads while an engine draws. The research
runs wrote 400 tunes in 45 s (`diffusion`), 8 s (`rhythm-pitch`) and 1 s (`imitation`), so 200 candidates
cost about half of that on top of today's arranging time.

### 6.6 Data files

- They ship inside the package under `compose/data/engines/`, as `.npz` (no pickle), each with the facts
  needed to rebuild its network in a small JSON entry: the two networks' weights, `imitation`'s count
  tables and structure library, the relative-pitch histogram, and the copy table.
- One script, `scripts/build_engine_data.py`, makes all of them from the research models and the training
  export, so the files can be rebuilt. It is the only code that reads `~/.music-decoder/research/`.
- Expected size: about 22 MB in total (3.1 + 7.7 + 7.9, plus the structure library, estimated at 3 MB).
  **This is twice the 11 MB I told the user**: I had not counted the copy table.
- The network definitions live once, in the engine modules. Design 2 makes the research trainers import
  them from there.

### 6.7 CLI and documents

- `--melody-engine` lists five choices and its help marks the three new ones as experimental. The help of
  `--melody-pick` and `--melody-model` says which engines they apply to, from the traits.
- `docs/usage.md` and the two architecture documents describe the engines and the interface.
- `composition.json` and the take folder already record the engine's name; that is unchanged.

## 7. How it is shown to work

1. **Nothing old changed.** `refactor_digests.py check` equal on every section after every task.
2. **Unit tests** (new), for each new engine with small stand-in weights where the real ones are slow:
   every note in its bar's reachable set; one held note in the last bar; at least 8 notes; the same call
   twice gives the same melodies; a 4-bar piece is refused with the message of 6.5; a planted copy is
   redrawn by the guard and a guard that cannot escape raises; registry names equal `MelodyEngine` equal
   the CLI choices; reading the registry does not import torch.
3. **The port is faithful.** Each new engine is run through the research harness on the eight test pieces,
   50 tunes each, under the research run's conditions:
   - reachable pitches in every bar: -12 to +17 semitones from the tonic at or below MIDI 67, the range the
     judges read;
   - the copy guard off for `diffusion` and `rhythm-pitch`, which had none in research (a copied tune rates
     0 on both sides); `imitation` with its own checks, as in research;
   - research drew a tune again when the judges could not read it; the engines do not, because the phrase
     pick already discards such a candidate. So the comparison is over the tunes the judges can read, and
     the unreadable share is reported beside it.

   The port passes if its mean rating is within 0.30 of the research run's mean over the kept
   `scores.jsonl` (5.77 `imitation`, 5.69 `diffusion`, 5.52 `rhythm-pitch`). Each mean has a standard error
   of about 0.10, so 0.30 is about the 95% bound of the difference of two faithful runs. Outside it, the
   port has a defect to find.
4. **The guitar limit's cost is measured, not gated.** The same run with the real reachable pitches of
   standard tuning and the copy guard on, with the guard's redraw rate. Reported in
   `docs/reports/2026-12-melody-engines.md` next to the numbers of step 3.
5. **End to end.** `music-decoder compose --melody-engine <name>` for each of the three on two test pieces,
   with the default pick of 200. The six takes go to the user as MP3 files for listening and are deleted
   from disk afterwards.

## 8. Decisions that stay the user's

- **`imitation` and selling.** It reuses a real song's rhythm bar for bar and ships a library of those
  rhythms. It is marked experimental; whether music made with it is sold is the user's call.
- **The models' training data.** The three models and the copy table come from POP909 and the Lakh MIDI
  songs, the same data as the new picker that waits for the blind round. Shipping them in the package
  happens only when the user merges this branch.
- **The default engine**, after a listening round.

## 9. Left to the builder

- Module and class names inside `compose/engines/`, beyond `MelodyRequest`, `Engine`, `EngineTraits` and
  `engine(name)`.
- How weights and tables are laid out inside the `.npz` files.
- Whether the shared grid code is a base class or a helper object, as long as each engine supplies only its
  draw.
- The order of tasks, provided the interface with `tune` and `rules` lands and passes the digest check
  before any new engine is added.
