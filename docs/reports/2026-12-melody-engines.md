# Melody engines: the port check and the guitar limit's cost

Design: `docs/superpowers/specs/2026-12-29-melody-engines-design.md` (sections 7.3 and 7.4). Script:
`spikes/melody_algos/engine_port_check.py`. Branch `feat/melody-engines`, run of 2026-12-30.

## Result

The three new melody engines, `imitation`, `diffusion` and `rhythm-pitch`, write melodies that rate as
their research proofs of concept did: under the research conditions each is within 0.08 of the research
score, and the pass line was 0.30. Limiting them to the pitches a guitar hand can reach in standard tuning
did not cost rating: all three rate higher under that limit (5.96 to 6.04) than under the research
conditions (5.49 to 5.76). The copy guard drew 13 of 400 `diffusion` melodies and 27 of 400 `rhythm-pitch`
melodies again, and none of `imitation`'s.

Terms used below:

- **Rating**: the research round's score of one tune, 0 to 10, from two judges (the project's two phrase
  models). For each judge, `d` is how far the tune's surprise per bar lies from that of a typical real
  tune; the rating is `10 * exp(-(d_new + d_v8) / 2)`. A tune that is copied, unreadable, or a duplicate
  rates 0. For scale: real tunes from held-out songs rate 5.41 on average, and the raw candidates of
  today's `tune` engine 2.63.
- **Unreadable**: a tune the judges cannot measure, because a pitch lies outside -12 to +17 semitones
  from the tonic at or below the tune's median pitch, or a judge returns no distance for it.
- **Copied**: the tune contains a run of 11 notes whose pitch steps and onset gaps equal a run of a
  training song.
- **Duplicate**: a tune that shares at least half of its 7-note figures with an earlier tune of the same
  engine and piece. There were none in either run.
- **Redraw**: when the copy guard finds a copied melody, it draws that melody again with a new seed
  derived from the old one, until it no longer copies.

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

| Engine | Mean rating | Same engine, research conditions | Research score | Unreadable | Copied | Notes per tune | Redraws (of 400) |
|---|---|---|---|---|---|---|---|
| `imitation` | 6.00 | 5.76 | 5.77 | 0.2% | 0.0% | 27.9 | 0 |
| `diffusion` | 6.04 | 5.61 | 5.69 | 0.2% | 0.0% | 23.0 | 13 |
| `rhythm-pitch` | 5.96 | 5.49 | 5.52 | 0.0% | 0.0% | 27.7 | 27 |

Each bar may sound only the pitches its chord shape's hand can reach in standard tuning (the last note is
one of the cadence pitches of the last bar's shape), and the engines run inside the copy guard, as the
composer runs them. In `diffusion` the limit restricts which pitch a slot may get, not whether the slot
gets a note: each slot keeps the network's chance of "no note", and only the pitch share is spread over
the reachable pitches. Spreading the whole chance over the reachable pitches and "no note" would have made
guitar tunes sparser, and the rating favours sparse tunes, so the check would have flattered the limit.

The guard leaves no copied tune, so the tunes research conditions lost to the copy rule (0.8% of
`diffusion`'s, 4.3% of `rhythm-pitch`'s) rate as new draws instead; that is part of those two engines'
rise. `imitation` rose too (5.76 to 6.00) with no copies on either side; this run does not show why.
`imitation` needed no redraw because its own checks, which run while it draws, already keep copies out.

## What was run

- **Pieces and seeds.** The eight test pieces of the research round (`scripts/data/blind_round_pieces.json`:
  four major, four minor, 76 to 120 bpm, 8 bars). Per engine and piece, one `write` call with 50 seeds,
  `seed * 1000 + k` for `k` = 0 to 49, the same seeds as research. 400 melodies per engine per mode.
- **Research conditions** (`engine_port_check.py research`). The engines without the copy guard, as in
  research, where `diffusion` and `rhythm-pitch` had none and `imitation` had its own checks, which it
  keeps. Every bar may sound -12 to +17 semitones from the piece's tonic at or below MIDI 67, the range the
  judges read.
- **Guitar conditions** (`engine_port_check.py guitar`). The engines as the composer gets them, inside the
  copy guard, over the composer's own request for standard tuning.
- **Scoring.** Each melody becomes a research tune (eighth-note slots and pitches) and is scored by the
  research harness (`spikes/melody_algos/common/evaluate.py`) with the same judges, duplicate rule and
  rating as the research round. The numbers are in
  `~/.music-decoder/research/melody-algos/out/engine_check_research.json` and `engine_check_guitar.json`.
- **Exactness checks made while porting.** With nothing masked, `diffusion`'s sampler and both of
  `rhythm-pitch`'s samplers gave the same tokens as the research samplers on the same inputs, and
  `imitation`'s realisations were identical to research in 800 cases.

## Time and size

Measured on this machine.

Seconds to write 200 candidates, the engine alone with its weights loaded:

| Engine | Seconds per 200 candidates |
|---|---|
| `imitation` | 0.48 |
| `diffusion` | 4.8 (G major, 76 bpm, 27 copy redraws) |
| `rhythm-pitch` | 2.6 (G major), 3.3 (E minor) |

One whole compose from the command line with 200 candidates: `imitation` 2.83 s, `diffusion` 5.81 s,
`rhythm-pitch` 4.90 s.

Per 200 candidates, `imitation` dropped 5 to 9 seed passages and its copy check rejected 68 to 89
realisations. Its library holds 37,497 passages, each as rhythm, step directions and chord-change places
only: no pitch and no chord.

Data files shipped under `src/music_decoder/compose/data/engines/`:

| File | Bytes |
|---|---|
| `grid.npz` | 782 |
| `copy_runs.npz` | 6,587,429 |
| `diffusion.npz` | 3,006,687 |
| `rhythm_pitch.npz` | 7,507,080 |
| `imitation.npz` | 654,069 |
| together | 17,756,047 (17.8 MB) |

## What the numbers do not show

- **The rating measures how typical a tune is of the training tunes, not whether anyone likes it.** A
  tune rates high when the two judges find it as surprising, bar by bar, as a typical real tune. That has
  never been shown to order tunes by liking.
- **Nobody has listened to these melodies.** Every number here comes from the judges.
- **The rating favours sparse tunes.** Most generated tunes are more surprising than the target, so a tune
  with fewer notes lands closer to it. `diffusion` writes the sparsest tunes (23 notes per tune against
  about 28 for the other two), which flatters it against them.
- **`imitation` reuses a real song's rhythm bar for bar.** It keeps no 11-note run of any training song,
  but every melody it writes carries the rhythm, the step directions and the repeated bars of one real
  passage.
- **These are unpicked melodies.** The composer draws 200 candidates and keeps one; these numbers are for
  all candidates, not for the one kept.

## Decisions that stay the owner's

- **`imitation` and selling.** It reuses a real song's rhythm bar for bar and ships a library of those
  rhythms. It is marked experimental; whether music made with it is sold is the owner's call.
- **The models' training data.** The three models and the copy table come from POP909 and the Lakh MIDI
  songs, the same data as the new picker that waits for the blind round. They ship in the package only if
  this branch is merged.
- **The default engine**, after a listening round.
