# Pop-rap boom-bap beat — design

Agreed with the user on 2026-11-26: keep the existing boom-bap style as it is, and add the new
beat as a beat option of the pop-rap style ("proceed with your pick").

## Intent

The user sent a reference rap track (youtube `tTA4d3__n28`) with "i want beats similar to this".
A throwaway script, `spikes/boombap-beat/render.py` with `sounds.py`, rebuilt its beat from
measurements and rendered the user's two top melodies over it with the piano lead. The user had
those scripts committed and asked for the beat as a real feature: "add boom-bap as a feature for
style compositions". So `music-decoder productionize` gains:

```
music-decoder productionize TAKE --style pop-rap --beat boom-bap [--lead piano] [--tempo 88]
```

It should sound like the samples the user heard: the spike's renders of takes 13030 and 13050 at
88 bpm, with the piano lead (in `compose-samples/2026-11-26-top-melody-poprap-piano/boombap-*`).

## Goals

- `--beat trap | boom-bap` on `productionize` (default `trap`, today's pop-rap), and
  `PopRapConfig(beat="boom-bap")` in the library. Boom-bap style ignores it, as it ignores `--lead`.
- The boom-bap beat reproduces the spike's numbers (below) on the pop-rap form, with all three
  leads (`guitar`, `synth`, `piano`).
- `--tempo BPM` re-times the composition before production (decided by the user). Without
  it, the take's own tempo is used, as today.
- A boom-bap-beat render passes every judged acceptance check, so the command succeeds (today
  the spike fails two, see QC).

## Non-goals and anti-goals

- **No change to the existing boom-bap style** or to the trap beat. Their renders, stems and QC
  results stay bit-identical. Existing tests must pass unchanged.
- Never alter the melody (pitches, onsets relative to the beat) or the chords; the user writes the
  songs. `--tempo` scales time only.
- None of the reference's audio, and no new samples or downloads. Every sound of the beat is
  synthesised, as in the spike.
- No tabla or other percussion: the reference has none.
- No stripped-down verse (the reference's verses are nearly bare drums and bass). The user heard
  the verse with pad and pluck and liked it; a bare verse can be a later option.

## Approaches

1. **A beat option on pop-rap (picked).** `--style pop-rap --beat boom-bap`. The spike already runs
   on the pop-rap pipeline (form, pad, pluck, leads, master), so the feature ships what the user
   heard, for the least new code: the drum pattern, the sounds, the bass part, the levels and the
   QC change. Cost: "pop-rap with a boom-bap beat" reads a little oddly.
2. A third style (`--style boom-bap-808`) reusing pop-rap's form and lead code. Cleaner name, room
   to diverge, but more code and duplicated settings to keep in step.
3. An 808 option on the old boom-bap style. It keeps boom-bap's longer form and strings, so it
   would not sound like the samples, and would need its own tuning. Rejected.

## The boom-bap beat: what it plays

All step numbers are 16ths of a 4/4 bar (0-15). Values are the spike's, copied exactly.

**Drum bars** are the same as the trap beat's: every bar of a `full` section, and every bar but the
last of a `drop` section (the verse's last bar stays a break).

**Drums, in every drum bar:**
- kick on steps 0, 7, 8, velocity 1.0
- snare on steps 4, 12, gain 0.8
- closed hat on steps 2, 6, 10, 14, gain 0.07, pan as the trap hat (0.25)
- no ghost snares, hat rolls or open hats (the verse's `rolls` flag does nothing for this beat)
- crash on the first bar of each section that has one, as today, at 0.35 of the trap crash's level
- the intro riser as today

**Intro:** 4 bars (the trap beat keeps 8). Hats on every 8th (steps 0, 2, ... 14) at gain 0.3 from
intro bar 2. The bass plays from the first intro bar at 0.8 of its level; no kick or snare.

**Bass**, replacing the 808 (no note is triggered by the kick):
- in every drum bar and every intro bar: the bar's root (the `bar_roots` the 808 uses today),
  folded into MIDI 31-42 (G1-F#2), held for steps 0-3 (4 16ths), so it stops where the snare hits
- a pickup when the next bar is a drum bar and `b % 4` is 1 or 3: the next bar's root on steps
  14-15
- a walk down when the next bar is a drum bar and `b % 4 == 2`: on steps 12-13 the next root's
  fourth above (its fifth if the fourth is out of the scale), then on steps 14-15 the scale step
  above the next root (a semitone if that is in the scale, else a whole tone). The second note
  glides in from the first.
  `b` counts bars within the section, as the trap beat's patterns do. "The scale" is the scale of
  the bar the walk lands in, `parts.harmonies[pass_bar(next bar)].scale` (my call: the walk leads
  into that bar's chord), not a key string.

## The sounds (spike `sounds.py`, copied exactly)

- **kick:** 0.5 s. Pitch `40 + 52 * exp(-(t/0.042)^1.3)` Hz, nominally 92 Hz falling to 40 Hz. The
  spike's later edit made it 42 + 50: use the file as committed. Amplitude
  `max(exp(-(t/0.150)^8), 0.28 * exp(-max(t-0.14, 0)/0.085))`, with a 3 ms fade-in. Harmonics 2, 3
  and 4 at 0.14 (phase 0.6), 0.035 and 0.02. Peak-normalised; no click.
- **snare:** 0.3 s. Pitched body `200 + 60 exp(-t/0.012)` Hz plus 331 Hz at 0.45. Three band-passed
  noise layers (230-850, 850-3000 and 3000-5500 Hz), each with the fast-plus-slow envelopes of the
  file. Fade-in 0.8 ms, end shaped by `exp(-(t/0.17)^4)`, then `tanh(1.3x)`, a 9.5 kHz low-pass and
  peak normalisation.
- **hat:** 60 ms of 3-9 kHz band-passed noise, `exp(-t/0.012)`.
- **bass:** additive harmonics at 0, -5, -17, -24, -23 and -32 dB. 20 ms attack, 12 ms release after
  the note's length, glide time constant 30 ms. Its random streams follow the repo's per-stream
  seeding.

The committed `spikes/boombap-beat/sounds.py` is the source of truth for every constant. Its
checked measurements against the reference are in the memory note / spike docstring. Kick and snare
band shares are within ~2 dB of the reference's.

## Mix and master

- Bus levels in dBFS: drums -14.0, bass -15.0, pad -26.0, pluck -27.0, fx -31.0. Piano lead -17.5;
  guitar lead -17.5 and synth lead -16.5 (my call: neither was heard on this beat, so keep the
  trap's relation to the drums).
- Drum and bass soft limit at 5.0x RMS (`peak_ratio`), not 2.6: 2.6 flattened the kick.
- Drum plate send 0.03. Pad and pluck duck 0.4 at each kick (the trap's sidechain depth is 0.55).
- Master target -12.0 LUFS (the trap beat keeps -10.5). At -10.5 the limiter took 4 dB off the
  kicks; at -12 it takes under 1 dB. Ceiling unchanged.

## QC

Today the spike fails two checks, both on the only join they judge (hook 1 into the verse):

- "last beat of a section vs its last bar" reads 0.69-0.74 (wants 0.85-1.05)
- "next section's first beat vs that bar" reads 1.16-1.17 (wants 0.9-1.1)

Both checks compare one beat with the bar's average. That assumes every beat is about equally loud,
and this groove breaks the assumption: beat 4 is a lone snare, while beat 1 is kick plus bass.

For the boom-bap beat only (the trap beat and the boom-bap style keep today's checks unchanged):

- **"last beat of a section vs its last bar": reported, not judged.** Decided by the user on
  2026-11-26 ("Report, don't fail"). The reviewer measured it against beat 4 of the bar before too,
  and it still reads 0.69-0.75. That is because a section's second-to-last bar carries the bass
  walk-down and its last bar only the pickup. The sound stays as heard; the value is still shown.
  This follows the precedent of `check_beat_jitter=False` for pop-rap: a per-beat switch passed to
  `run_qc`, with `passed=None` and an "expected" text saying why (e.g. "not checked: the boom-bap
  beat's last bar is lighter by design").
- **"next section's first beat vs that bar": still judged, but against the same beat one bar
  earlier.** The next section's first beat is compared with beat 1 of the section's last bar, in
  0.75-1.1 (first written as 0.9-1.1; lowered by the user, see "Decided by the user"). On the spike's renders this reads 0.90 and 0.93 (the reviewer's
  measurement). A test where that beat is silenced must fail the check.

A failed check makes `productionize` exit with an error, so every acceptance render must pass. If
one still fails the first-beat check (0.90 is on the edge), stop and report it. Do not widen the
range.

## Library and CLI surface

- `PopRapBeat = Literal["trap", "boom-bap"]`
- `PopRapConfig.beat: PopRapBeat = "trap"`
- one frozen config dataclass holding every boom-bap-beat number above (pattern, gains, intro, bass,
  sounds, mix levels, master target), hung off `PopRapConfig`
- CLI: `--beat [trap|boom-bap]` (default `trap`) and `--tempo FLOAT`
- metadata `"beat": "trap" | "boom-bap"`, plus the tempo actually used (already `tempo_bpm`)
- `docs/usage.md`: the pop-rap section gains the beat, with an example using `--lead piano --tempo 88`

`--tempo` scales every note's start and end by old/new tempo and sets the grid to the new tempo.
Pitches are untouched. It applies to pop-rap; with `--style boom-bap` it is refused with a clear
message (my call: keep the scope to where it was heard).

## Acceptance

Render three takes with `--style pop-rap --beat boom-bap --lead piano`:

- take 13030 (`"D#m B F# C#"`, D#m) with `--tempo 88`: the folder
  `compose-samples/2026-11-23-theory-melody-spike/takes/13030` (the spike rendered this copy; the
  `v7-graded-100` copy of the same number holds different notes)
- take 13050 (`"A#m D#m F7 A#m"`, A#m) with `--tempo 88`:
  `compose-samples/2026-11-23-theory-melody-spike/takes/13050`
- the user's test melody: the kept Hisaab melody, a 16-bar take of F#m D Bm C# x4 at 80.1 bpm, F#m.
  It lives in `compose-samples/2026-11-26-hisaab-boombap/take/` (`kept_melody.json` beside it holds
  the melody as eighth slot, pitch, eighths). Render it at its own tempo and with `--tempo 88`. The
  user asked for it to be used for testing ("use this for testing"). The spike's renders of it are
  in the same folder.

The renders must:

1. pass every QC check
2. measure within 1.5 dB of the spike's renders on the comparison the spike used:
   - bass, lead and music against the drums
   - kick peak against the drums' RMS
   - snare against the kick (peak and RMS)
   - hat against the snare
   - master LUFS and crest

The scratchpad script `cmp4.py` holds those measures. Reproduce them in a test helper or a script
under `spikes/`, measuring each render on its real section spans (the scratchpad copy hard-codes an
8-bar intro).

Unit tests, written first, cover:
- the hit pattern
- the bass plan: roots, pickups, walk-downs, intro bars, no bass in the verse's break bar
- the scale rule of the walk-down
- the sound shapes: kick pitch at 0/60/130 ms and level at 200/300 ms; snare decay
- the QC switch, including the silenced-beat case
- the CLI options and `--tempo` re-timing (note times scale, pitches don't)
- trap and boom-bap-style renders unchanged

## Left to the builder

- module and function names (e.g. `instruments/boombap_beat.py`)
- how the beat plugs into `drum_hits` and `_render_drums` (a branch on `cfg.beat`, or a beat
  object)
- where the re-time step lives

## Decided by the user (2026-11-26)

- Keep the existing boom-bap style; add the beat as `--style pop-rap --beat boom-bap`.
- `--tempo` is added ("Add --tempo"): the samples the user liked were re-timed to 88 bpm (from 110
  and 126).
- The last-beat check is reported, not judged, for this beat ("Report, don't fail").
- The kept Hisaab melody is a test song ("use this for testing").
- The first-beat join check passes from 0.75 for this beat ("Lower floor to 0.75"). The built
  feature read 0.85-0.93 at the hook 1 -> verse join on the test songs: the drums and bass carry
  on (+0.3, 0.0 dB), but the piano melody stops at the verse (-14 to -39 dB) and the pluck dips
  (-7 to -9 dB). The range is `QcConfig.downbeat_join_ratio = (0.75, 1.1)`; the trap beat and the
  boom-bap style keep 0.9-1.1.

## Calls to check (mine)

- The default lead stays `guitar` for both beats. The samples used `--lead piano`.
- Guitar and synth lead levels on this beat are unheard guesses.
- The walk-down uses the scale of the bar it lands in.
- `--tempo` is refused with `--style boom-bap`.
