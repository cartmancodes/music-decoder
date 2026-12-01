# Review fixes for 21a92af: take isolation, one override rule, an in-scale bass walk

Short design. Status: approved by the user on 2026-12-01 ("use superpower skills to implement the above").
Section 8 holds the builder's findings on this spec, and the user's rulings on them.

## 1. Intent

An external review of master at `21a92af` found three defects. This change fixes all three before any other review
work, because two of them can silently cost or corrupt the user's takes:

1. **Takes overwrite each other.**
   - Two seedless `compose()` calls in the same second write into the same folder.
   - Two productions with different names written to one folder share `pro_raw.wav` and `stem_<name>.wav`.
2. **The same key override gives different music.** The source functions are `resolve_song` and `resolve_poprap_song`
   in `productionize/api.py`.
   - Given a composer MIDI file or a composition folder, an explicit `key` and `progression` re-harmonize the take.
   - Given a `Composition` object, the progression is ignored and the key only changes the label. The result plays
     A-F-C-G roots and an A home chord while saying `Dm`.
3. **The boom-bap bass walk leaves the scale.** `walk_into` in `productionize/boombap_beat.py` falls back to the fifth
   and to a whole step without checking the pool. Over some chords, e.g. G♯aug in A minor, it plays notes outside the
   destination bar's pitch pool: 456 of the 2,304 supported key/chord combinations (24 keys × 12 roots × 8 qualities).

## 2. Goals

- **Every take keeps its own folder.** Every `compose()` call writes to a folder no other call has used, even when two
  calls share a second, a seed, or both.
- **Productions can share a folder.** Productions with different `name`s written to one `out_dir` keep their own raw
  mix and stems. Re-rendering under the same name replaces that name's files in place, as it already does for the
  master.
- **One override rule.** `Composition` objects, composition folders and composer MIDI files all resolve to the same
  tempo, scale, progression, title and key, for both styles, with or without `key`/`progression` overrides. The user
  chose re-harmonize: an explicit progression replaces the take's chords. A key that parses (`"Dm"`, `"Bb"`) replaces
  the scale, so it drives the bass roots and the home chord, and sets the title. A key that doesn't parse stays a tag
  only. This is what the file path does today.
- **The bass walk stays in the pool.** Both walk notes are always in the destination bar's pitch pool, for every
  supported key/chord combination. Wherever today's walk already fits, it is unchanged.

## 3. Non-goals

- **No deliberate chromatic approaches.** An opt-in for chromatic approach notes is a possible later option.
- **No other review items.** The hook endings, edits, benchmarking, scoring, rhythm and UI recommendations are separate
  projects. Hook endings conflict with the user's 2026-11-23 blind test, which found no difference.
- **No change to melodies, chords or any audible output**, except bars where the old walk left the scale, and
  `Composition` inputs that were given overrides.

## 4. Approaches (chosen by the user)

- **Compose folders.** Chosen: claim a fresh folder atomically, adding `-2`, `-3`, … when `<timestamp>-<hash>` already
  exists. The first take's name is unchanged, and this also covers parallel processes and repeated seeds. Rejected: the
  actual seed in the hash, which leaves same-seed, same-second collisions.
- **Production files.** Chosen: prefix the raw mix and stems with the run name: `<name>_raw.wav` and
  `<name>_stem_<stem>.wav`. Rejected: a per-run subfolder, which moves the masters and every documented path.
- **Overrides.** A single shared resolution step for all three input kinds.
- **Bass walk.** Pick each approach note from the destination bar's own pool, in a preference order that starts with
  today's choices.

## 5. Design

1. **Compose folders** (`compose/api.py`, where `work` is created). Replace `work.mkdir(parents=True, exist_ok=True)`
   with a loop that tries `<ts>-<hash>`, then `<ts>-<hash>-2`, `-3`, …, each with `mkdir(exist_ok=False)`, and takes the
   first that succeeds. Everything after it is unchanged.
2. **Production files** (`productionize/api.py`, `_master_and_report`). The raw mix goes to
   `out_dir / f"{name}_raw.wav"`, each stem to `out_dir / f"{name}_stem_{stem}.wav"`. The `RAW_MIX` constant goes.
   `Production.raw_mix_path` and `stem_paths` keep their meaning. `docs/usage.md` and the tests that assert the old
   names are updated.
3. **One override rule** (`productionize/api.py`). A single helper turns any non-`Song` source into
   `(midi_path, kwargs)`: its metadata comes from `Composition.metadata`, or from `read_manifest` for a folder or file;
   then the existing `_path_kwargs` override logic is applied. `resolve_song` and `resolve_poprap_song` both use it.
   `resolve_song` passes the result to `song_from_midi(..., arrange=arrange)` in every case. A `Song` input is
   unchanged: accepted by `resolve_song`, refused by `resolve_poprap_song`.
4. **In-pool bass walk** (`walk_into`). For root `r` and pool `P`: far is the first of `r+5, r+7, r+4, r+6, r+3` whose
   pitch class is in `P`; near is the first of `r+1, r+2, r+3` in `P`. If either has no candidate, the bar plays the
   plain pickup instead: the destination root at `pickup_step`, as in bars 1 and 3. No out-of-pool note is ever played.
   When `r+5` and `r+1` (or `r+2`) are in `P`, the result is identical to today's.

## 6. Acceptance

- **Compose:** with `time.strftime` held to one second, two seedless `compose()` calls (and two with the same seed)
  return different folders. Both folders' MIDI files reopen and match what each call returned.
- **Production:** two `productionize` runs with names `a` and `b` into one `out_dir` leave both
  `a_raw.wav`/`a_stem_*.wav` and `b_raw.wav`/`b_stem_*.wav`, each matching its own run.
- **Overrides:** for an A-minor take with `key="Dm"` and a D-minor progression, the `Composition` object, its folder
  and its MIDI file resolve to equal songs (same bar roots, home chord, key and title), on both the trap and the
  boom-bap paths. With no overrides, the three inputs also resolve equally.
- **Bass walk:** for every supported key × chord root × chord quality (2,304), both walk notes are in
  `chord_scale_pcs(scale, chord)`, or the bar falls back to the pickup. Every combination where today's walk was already
  in the pool gives the same notes as before. The G♯aug-in-A-minor case is a named test.
- Full suite passes.

## 7. Left to the builder

Helper names, test file placement, and whether the folder-claiming loop has an upper bound (a large one, e.g. 1,000,
with a clear error past it, is fine).

## 8. Builder's findings on this spec (2026-12-01)

- **Numbers verified** at `21a92af`: 2,304 combinations, 456 out of pool today. Under section 5.4 none is out of pool,
  none needs the pickup fallback, and no fitting walk changes. The fallback is reachable only from pools inferred
  without a scale. G♯aug in A minor (root G#1 = MIDI 32) goes from
  (39, 34), both outside the pool {C, D, E, F, G, G#, B}, to (36, 35).
- **The production prefix alone does not meet the goal.** Names `a` and `a_raw` share `a_raw.wav` (one's raw mix is the
  other's master), and `a` and `a_stem_drums` share `a_stem_drums.wav`. Ruling by the user
  (2026-12-01): refuse such names. A name ending in `_raw` or containing `_stem_` is a clear error before anything
  renders.
- **`spikes/boombap-beat/compare.py`** reads a production's `stem_<k>.wav`. It must read `<name>_stem_<k>.wav` for the
  production and keep `stem_<k>.wav` for the spike's own render.
