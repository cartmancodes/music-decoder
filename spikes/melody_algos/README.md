# Melody algorithm spikes

Proofs of concept of melody-generation algorithms from the research literature, all built against one
contract so that the project's own judge can compare them. These are spikes: throwaway code, no test
suite, not part of the shipped composer.

Run everything from the repository root with `PYTHONPATH=src ../../.venv/bin/python` (the worktree shares
the main checkout's virtual environment).

## The task every algorithm solves

Write a melody over a given piece: a key, a chord progression, a tempo, 8 bars of 4/4. The eight test
pieces are `scripts/data/blind_round_pieces.json` (four major, four minor, 76 to 120 bpm; chords change
every bar or every two bars). For each piece an algorithm writes 50 tunes without picking among them.

```python
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # spikes/melody_algos
from common import contract, data

for spec in contract.pieces():       # spec.index, spec.mode ("major"/"minor"), spec.tempo, spec.n_bars (8)
    spec.anchor                      # MIDI pitch of the tonic at or below 67: relative pitch 0
    spec.bar_chord_codes()           # per bar: (root relative to the tonic 0..11, index into contract.QUALITIES)
    spec.bar_chord_pcs()             # per bar: the chord's absolute pitch classes
    spec.cadence_pitch(reference)    # the shipped composer's final note nearest `reference`
    spec.seed                        # base seed; tune k of a piece should use spec.seed * 1000 + k
```

## The tune format

A tune is a list of `[slot, pitch]`: `slot` is an eighth-note slot from the start of the piece (bar `b`
holds slots `8*b .. 8*b+7`, so 64 slots), `pitch` is a MIDI number. Rules, checked by
`contract.problems(spec, tune)`:

- slots rise strictly (one voice); only the eighth grid exists, there are no sixteenths or triplets;
- the last bar holds exactly one note, on its first slot (slot 56): the held cadence note. Use
  `spec.cadence_pitch(previous_pitch)` unless your method has its own view of the ending;
- at least 8 notes; pitches within MIDI 36..96;
- both judges must be able to read the tune (corrected 2026-12-27, the earlier text gave a looser range):
  they measure a tune from the tonic at or below the tune's own median pitch
  (`contract.reading_anchor(spec, pitches)`) and read only -12 .. +17 semitones from it.
  `contract.readable(spec, pitches)` tells you; `contract.problems` reports it. Staying near
  `spec.anchor - 5 .. spec.anchor + 14` is always safe;
- a note sounds until the next onset: there are no rests and no durations in this format.

Write the 400 tunes with `contract.write_tunes(contract.ROOT / "out/<algo>/tunes.jsonl", rows)`, rows
being `{"piece": spec.index, "k": 0..49, "tune": [[slot, pitch], ...]}`.

## Training data

`data.windows("train")` and `data.windows("valid")`: 88,728 and 7,188 real 8-bar passages on the eighth
grid, each starting at a phrase start, from 9,952 and 867 songs (POP909 and Lakh MIDI). Arrays, one row
per passage (see the docstring of `common/data.py` for every field):

- `pitch` [N, 64]: per eighth slot, the onset's pitch relative to the song's anchor (-12..19), or
  `data.NO_ONSET` (-128) where no note starts;
- `root`, `quality` [N, 64]: the chord at that slot (root relative to the tonic; index into
  `contract.QUALITIES`: maj, min, maj7, min7, 7, dim, sus4, aug, other, none);
- `mode` [N] (0 major, 1 minor), `tempo` [N], `since` / `until` / `restate` [N, 64] (phrase position),
  `song` [N], `bar` [N].

`data.songs("train")` gives the whole songs (notes on a sixteenth grid with durations, chords, phrase
labels) for methods that need more than 8-bar passages. Real passages do not end on a held note; the
final-bar rule above is the contract's, so generate seven bars and add the cadence note.

## Rules for a fair comparison

- Do not load or call the judge while generating: not `phrase_model*.npz`, not `tune_stats*.json`, not
  `common/evaluate.py`, and not the shipped composer (`music_decoder.compose.tune`, `.melody`, `.api`).
  You may score your finished tunes to report on them, but do not pick, filter or tune with the judge's
  numbers. Tune hyperparameters on the validation passages with your own measures.
- Learn only from `data.windows("train")` / `data.songs("train")`. No pretrained weights, no downloads.
- Small and light: one process, at most 4 CPU threads (`torch.set_num_threads(4)`; MPS is allowed), under
  3 GB of memory, at most 20 minutes of training in total and at most 5 minutes to write the 400 tunes.
- Write only inside `spikes/melody_algos/<algo>/` (code and `NOTES.md`) and
  `~/.music-decoder/research/melody-algos/{models,out}/<algo>/` (models, tunes). Do not commit; do not edit
  `common/` or anything else in the repository.
- Deterministic for a seed.

## Scoring and listening

```
python spikes/melody_algos/common/evaluate.py score <algo>          # writes out/<algo>/scores.jsonl
python spikes/melody_algos/common/render.py <algo> PIECE K out.mp3  # melody over its chords
```

Two baselines are in place: `baseline_v8` (the shipped tune engine's raw candidates) and
`baseline_random` (random scale notes). `evaluate.py reference` scores held-out real passages.
