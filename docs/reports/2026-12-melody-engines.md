# Melody engines: the port check and the guitar limit's cost

Design: `docs/superpowers/specs/2026-12-29-melody-engines-design.md` (sections 7.3 and 7.4). Script:
`spikes/melody_algos/engine_port_check.py`. Branch `feat/melody-engines`, run of 2026-12-30.

## Result

The port check passed: under the research conditions the three new melody engines, `imitation`,
`diffusion` and `rhythm-pitch`, each rate within 0.08 of their research proofs of concept, and the pass
line was 0.30. Limited to the pitches a guitar hand can reach in standard tuning, their rating did not
fall but rose, by about 0.2 to 0.4 once the copied tunes are allowed for, which the copy guard replaces
(the copy guard is the composer's wrapper that checks each melody for an 11-note run copied from a
training song and draws a copying melody again); this run does not show why. A higher rating here is
not evidence that the guitar-limited melodies are better, only that the limit did not push their
surprise away from that of typical real tunes. The copy guard made 13 redraws for `diffusion` and 27 for
`rhythm-pitch` over 400 melodies each, and none for `imitation`.

About half of `imitation`'s candidates (48% of 400) repeat six or more consecutive notes of their seed
song's melody (the seed song is the real training song whose passage an `imitation` melody takes its
structure from), transposed, while passing the 11-note copy check (see "What the numbers do not show").

"Rating", "redraw" and the other terms are explained in the terms below.

## Terms

Terms used in this report:

- **Rating**: the research round's score of one tune, 0 to 10, from two judges (the project's two phrase
  models). For each judge, `d` is how far the tune's surprise per bar lies from that of a typical real
  tune; the rating is `10 * exp(-(d_new + d_v8) / 2)`. A tune that is copied, unreadable, or a duplicate
  rates 0. For scale: real tunes from held-out songs rate 5.41 on average, and the raw candidates of
  today's `tune` engine 2.63.
- **Unreadable**: a tune the judges cannot measure, because a pitch lies outside -12 to +17 semitones
  from the tonic at or below the tune's own median pitch, or a judge returns no distance for it.
- **Copied**: the tune contains a run of 11 notes whose pitch steps and onset gaps equal a run of a
  training song.
- **Duplicate**: a tune that shares at least half of its 7-note figures with an earlier tune of the same
  engine and piece. There were none in either run.
- **Copy guard**: the wrapper the composer puts around each of the three engines. It checks every melody
  an engine writes for a copied run and, if it finds one, draws that melody again.
- **Redraw**: one such new draw, with a new seed derived from the old one, repeated until the melody no
  longer copies. A melody drawn again twice counts as two redraws.
- **Phrase pick**: the composer's way of choosing one melody among its candidates (200 by default) with
  the project's phrase model.
- **Seed passage** and **seed song**: the real training passage whose structure (rhythm, step
  directions, repeated bars) an `imitation` melody takes, and the song it comes from.
- **Realisation**: one drawing of new pitches over a seed passage's structure by `imitation`; a seed
  passage none of whose tries fits is dropped for another.

## Research conditions: did the engines survive the port?

| Engine | Mean rating | Research score | Difference | Unreadable | Copied | Notes per tune (here / research) | Within 0.30 |
|---|---|---|---|---|---|---|---|
| `imitation` | 5.76 | 5.77 | -0.01 | 0.2% | 0.0% | 28.2 / 28.1 | PASS |
| `diffusion` | 5.61 | 5.69 | -0.08 | 0.5% | 0.8% | 23.2 / 23.2 | PASS |
| `rhythm-pitch` | 5.49 | 5.52 | -0.03 | 1.0% | 4.3% | 28.5 / 28.4 | PASS |

The mean rating is over the readable tunes (399, 398 and 396 of 400). The research score is the mean over
its 400 tunes; research drew an unreadable tune again, the engines do not, because in the composer the
phrase pick already discards such a candidate. Each mean has a standard error of about 0.10, so 0.30 is
about the 95% bound of the difference between two faithful runs. The copied share is of the readable
tunes. The note counts match research closely as well.

## Guitar conditions: what the guitar limit costs

| Engine | Mean rating | Same engine, research conditions | Same, copied tunes left out | Research score | Unreadable | Copied | Redraws (over 400 melodies) |
|---|---|---|---|---|---|---|---|
| `imitation` | 6.00 | 5.76 | 5.76 | 5.77 | 0.2% | 0.0% | 0 |
| `diffusion` | 6.04 | 5.61 | 5.65 | 5.69 | 0.2% | 0.0% | 13 |
| `rhythm-pitch` | 5.96 | 5.49 | 5.74 | 5.52 | 0.0% | 0.0% | 27 |

The composer plays each bar's chord as one shape on the fretboard, and the melody may use only the pitches
the fretting hand can reach while it holds that shape. Here each bar was limited in the same way for
standard tuning; the last note must also be a cadence pitch, that is, a pitch of the tonic, or of the last
chord's root when that chord lacks the tonic, within the last bar's reach. The engines ran inside the copy
guard, as the composer runs them.

In `diffusion` the limit restricts which pitch a slot may get, not whether the slot gets a note: each slot
keeps the network's chance of "no note", and only the pitch share is spread over the reachable pitches.
Spreading the whole chance over the reachable pitches and "no note" would have made guitar tunes sparser,
and the rating favours sparse tunes, so the check would have flattered the limit.

The guard leaves no copied tune, while under research conditions 0.8% of `diffusion`'s and 4.3% of
`rhythm-pitch`'s tunes were copied and rated 0. Leaving those out of the research-conditions means
accounts for 0.04 of `diffusion`'s rise of 0.43 and for 0.25 of `rhythm-pitch`'s 0.47 (differences of the
unrounded means). What remains is 0.24 for `imitation`, which had no copies on either side, 0.38 for
`diffusion` and 0.22 for `rhythm-pitch`. For `diffusion` that is more than the 0.30 bound the port check
uses for two faithful runs, so it is unlikely to be chance. The run does not show why any of the three
rises. `imitation` needed no redraw because its own checks, which run while it draws, already keep
copies out.

What differs between the two conditions, as means over the readable tunes (span: highest pitch minus
lowest, in semitones; step: mean distance between consecutive notes, in semitones):

| Engine | Notes per tune (research / guitar) | Span (research / guitar) | Step (research / guitar) |
|---|---|---|---|
| `imitation` | 28.2 / 27.9 | 10.8 / 8.9 | 1.96 / 1.82 |
| `diffusion` | 23.2 / 23.0 | 11.0 / 8.9 | 2.21 / 1.91 |
| `rhythm-pitch` | 28.5 / 27.7 | 11.9 / 9.8 | 2.07 / 1.88 |

Under the guitar limit the tunes cover about two semitones less range, move in smaller steps and are
slightly sparser. Smaller steps and fewer notes could each make a tune less surprising, and since most
generated tunes are more surprising than the target (see the limits below), that would bring them closer
to it; this run does not test whether these differences cause the rise. The higher rating is not
evidence that the guitar-limited melodies are better: it says only that the limit did not push them away
from the surprise of typical real tunes.

## What was run

- **Pieces and seeds.** The eight test pieces of the research round
  (`scripts/data/blind_round_pieces.json`: four major, four minor, 76 to 120 bpm, 8 bars). Per engine and
  piece, one `write` call with 50 seeds, `seed * 1000 + k` for `k` = 0 to 49, the same seeds as research.
  400 melodies per engine per mode.
- **Research conditions** (`engine_port_check.py research`). The engines without the copy guard, as in
  research, where `diffusion` and `rhythm-pitch` had none and `imitation` had its own checks, which it
  keeps. Every bar may sound -12 to +17 semitones from the piece's tonic at or below MIDI 67, the range
  the research tunes were written in. The judges read the same width but measure it from the tonic at or
  below each tune's own median pitch, so a tune inside this range can still be unreadable.
- **Guitar conditions** (`engine_port_check.py guitar`). The engines as the composer gets them, inside the
  copy guard, over the composer's own request for standard tuning.
- **Scoring.** Each melody becomes a research tune (eighth-note slots and pitches) and is scored by the
  research harness (`spikes/melody_algos/common/evaluate.py`) with the same judges, duplicate rule and
  rating as the research round. The numbers are in
  `~/.music-decoder/research/melody-algos/out/engine_check_research.json`, `engine_check_guitar.json`
  and `engine_check_overlap.json`; these files are not kept with the repository.
- **Overlap with the seed song** (`engine_port_check.py overlap`). The conditions and the figures are in
  the `imitation` item under "What the numbers do not show".
- **Exactness checks made while porting.** With nothing masked, `diffusion`'s sampler and both of
  `rhythm-pitch`'s samplers gave the same tokens as the research samplers on the same inputs, and
  `imitation`'s realisations were identical to research in 800 cases.

## Time and size

Measured on this machine.

Seconds to write 200 candidates, the engine alone with its weights loaded:

| Engine | Seconds per 200 candidates |
|---|---|
| `imitation` | 0.48 |
| `diffusion` | 4.8 (G major, 76 bpm; 27 rows drawn again for having fewer than 8 notes) |
| `rhythm-pitch` | 2.6 (G major), 3.3 (E minor) |

One whole compose from the command line with 200 candidates: `imitation` 2.83 s, `diffusion` 5.81 s,
`rhythm-pitch` 4.90 s.

Per 200 candidates `imitation` dropped 5 to 9 seed passages and its copy check rejected 68 to 89
realisations. Its library holds 37,497 passages, each as rhythm, step directions and chord-change places
only: no pitch and no chord.

Data files shipped under `src/music_decoder/compose/data/engines/`:

| File | Bytes |
|---|---|
| `grid.npz` | 782 |
| `copy_runs.npz` | 6,587,429 |
| `diffusion.npz` | 3,006,687 |
| `rhythm_pitch.npz` | 7,507,080 |
| `imitation.npz` | 601,512 |
| together | 17,703,490 (17.7 MB) |

## What the numbers do not show

- **The rating measures how typical a tune is of the training tunes, not whether anyone likes it.** A
  tune rates high when the two judges find it as surprising, bar by bar, as a typical real tune. That has
  never been shown to order tunes by liking.
- **Nobody has listened to these melodies.** Every number here comes from the judges.
- **The rating favours sparse tunes.** Most generated tunes are more surprising than the target, so a tune
  with fewer notes lands closer to it. `diffusion` writes the sparsest tunes (23 notes per tune against
  about 28 for the other two), which flatters it against them.
- **`imitation` reuses a real song's rhythm bar for bar, and often a stretch of its melody.** It keeps
  no 11-note run of any training song, but every melody it writes carries the rhythm, the step
  directions and the repeated bars of one real passage, and its new pitches often retrace the seed
  song's own steps. Measured on 400 candidates over the guitar conditions' request (the eight pieces,
  one `write` of the 50 seeds per piece, the bare engine, which gives the same melodies here as the
  guarded one because the guard made no redraw for `imitation`; candidates before the phrase pick).
  Each was compared with its own seed song and, as a baseline, with the next candidate's seed song of
  the same piece. A run counts when its pitch steps and onset gaps (in sixteenths) equal those of a run
  of the song, so a transposed run counts:

  | Longest run of consecutive notes matching the song | Own seed song | Another candidate's seed song |
  |---|---|---|
  | Median | 5 notes | 3 notes |
  | Maximum | 10 notes | 9 notes |
  | 6 notes or more | 193 (48%) | 9 (2.2%) |
  | 8 notes or more | 93 (23%) | 1 (0.2%) |
  | 10 notes (the most the 11-note copy check lets through) | 30 (7.5%) | 0 |
  | Onset gaps alone: median (minimum) | 27 notes (15) | 7 notes (2) |

- **These are unpicked melodies.** The composer draws 200 candidates and keeps one; these numbers are for
  all candidates, not for the one kept.

## Decisions that stay the owner's

- **`imitation` and selling.** It reuses a real song's rhythm bar for bar and ships a library of those
  rhythms. About half of its candidates (48%) repeat six or more consecutive notes of their seed song's
  melody, transposed, though none repeats 11. It is marked experimental; whether music made with it is
  sold is the owner's call.
- **The models' training data.** The three models and the copy table come from POP909 and the Lakh MIDI
  songs, the same data as the new picker that waits for the blind round. They ship in the package only if
  this branch is merged.
- **The default engine**, after a listening round.
