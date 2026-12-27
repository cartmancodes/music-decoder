# skeleton_embellish

A tune written in two levels: first a frame of two notes per bar, then the notes between them.
Both levels are tables of counts with back-off; nothing is trained by gradient. Built 2026-12-27
against `spikes/melody_algos/README.md`.

## The idea in the literature

WuYun (Zhang et al. 2023) reduces each melody to a skeleton of its accented notes, has one
Transformer write a new skeleton and a second one fill in the melody around it, the skeleton notes
kept; with 2,921 lead sheets it reached 3.00 against 3.57 for human melodies, and its ablation warns
that a downbeat-only skeleton (2.52) did worse than keeping a random half of the notes (2.73).
MusicFrameworks (Dai, Jin, Gomes & Dannenberg 2021) uses a "basic melody" of one pitch per half bar
(the most common pitch of each two beats), then writes the rhythm as two-beat patterns from a
vocabulary of 256, then the pitches given rhythm, chord and basic melody; about half of its sections
were rated as good as the human ones. Compose & Embellish (Wu & Yang 2023) applies the same order
one level up: lead sheet first, performance second. All three use neural networks for both levels;
this proof of concept keeps the two-level order, the half-bar skeleton and the rhythm-then-pitch
fill, and replaces the networks by counts.

## What this proof of concept does

Everything is in `generate.py`; `--report`, `--fit`, `--tune` and `--samples` print or render what
this file quotes.

**Reading the training passages.** Each of the 88,728 passages of `data.windows("train")` is first
measured the way the judges measure a tune: from the tonic at or below its own median pitch (the data
measures from the tonic at or below the song's median, so a passage is moved by octaves until its
median lies 0..11 above the anchor). Passages that then leave -12..19, or hold no note, are dropped:
88,251 remain.

**Skeleton.** One token per half bar (slots 0 and 4 of each bar), 16 per passage: `REST` while
nothing has sounded yet, otherwise the pitch sounding on that slot (relative to the anchor) with a
flag: 1 = a note starts there, 0 = the note started earlier (held over, or an anticipation that the
fill holds). 65 tokens.

**Fill.** What lies on the three slots between two skeleton tokens: an onset pattern (8 patterns) and
the pitches, each counted from the left skeleton note, except the last one, which is counted from the
right skeleton note (all from the right one when nothing sounds on the left). 15 fills per passage,
1,314,752 in all, 4,164 distinct ones (4,163 with notes). 21 of them make up half of all fills; 1,697
occur in one song only.

**Three tables**, each a chain of nested contexts from least to fullest, interpolated the
Witten-Bell way: at a level with n events of t distinct kinds, p = (count + k * t * p_lower) /
(n + k * t), with one escape weight k per level; an unseen context passes the lower level on. A
count is the number of distinct songs that hold the (context, outcome) pair, not the number of
occurrences.

| table | outcome | contexts, least to fullest (each level adds to the one before) | weights k |
|---|---|---|---|
| skeleton | next token | mode, register; + token before; + chord root; + chord quality, beat 1 or 3; + bars since the phrase began and until it ends; + second token before | 128, 2, 8, 8, 16, 8 |
| fill rhythm | onset pattern | flag of the right token, size class of the skeleton interval; + flag of the left token, beat 1 or 3; + onsets of the half bar before; + of the half bar one bar back; + of the half bar two bars back; + phrase position | 0.25, 1024, 16, 16, 8, 8 |
| fill pitch | the fill | its onset pattern, skeleton interval in semitones, flag of the right token; + mode, scale degree of the left skeleton note; + flag of the left token; + beat 1 or 3; + chord root; + chord quality | 1, 8, 256, 8, 8, 16 |

Register is the passage's median pitch in three bins (0-3, 4-7, 8-11 above the anchor). The chord
is the one at the half bar's first slot. Phrase position is clipped to 0..3 and "longer or unknown".

**Writing a tune** (seed `spec.seed * 1000 + k`; phrase layout fixed at two four-bar phrases):

1. Compass: the register bin, lowest and highest pitch of one real training passage of the mode,
   drawn at random among those with at least 8 notes in bars 1-7; cut at +17 and widened to the
   nearest pitch of the cadence class if it holds none.
2. Skeleton for slots 0, 4, ..., 56: the chain is sampled exactly under three conditions (backward
   messages over pairs of tokens, then forward draws): every pitch inside the compass, no silence
   after the first note, and the last token a note that starts on slot 56 with the pitch class of
   `spec.cadence_pitch` (the octave is the chain's own choice). A skeleton is kept only if it comes
   within 5 semitones of both ends of the compass (97% of real skeletons do).
3. Fills, left to right: the onset pattern from the rhythm table, then the fill from the pitch
   table. Before each draw the fills that leave the compass, or that do not arrive on a right
   skeleton note that is held over, are removed from the distribution. If the skeleton interval
   was never seen with the drawn pattern, the nearest interval that was is used.
4. The tune is kept if its lowest and highest notes are the compass's, it passes
   `contract.problems`, its median lies in the octave above the piece's anchor (so that the judges
   read it from the anchor it was written from) and it holds no run of 11 notes (intervals and
   onset gaps) of a training song. Otherwise the fills are drawn again (4 tries per skeleton), then
   a new skeleton (400 per compass), then a new compass.

**Temperatures.** Each conditional distribution is raised to 1/T before the draw: T = 0.8 for the
skeleton's pitch, 0.6 for rhythm (the fill's onset pattern and the skeleton's choice among silent,
held over and struck), 1.0 for the fill's pitches.

## Choices and settings

Left open by the brief, decided here:

- **Counts, not a network**, for all three tables.
- **Skeleton note = the note sounding on beats 1 and 3, with a flag for "started here".** Without the
  flag a syncopation (a note that starts on the "and" before the beat and is held over it) cannot be
  written; 40% of skeleton positions in the data hold no onset.
- **A silent token.** 41% of the passages do not start on slot 0.
- **Fill = rhythm table then pitch table**, not one table of whole fills. On the validation passages
  one table costs 4.53 bits per fill, the two tables 1.96 + 2.36 = 4.32.
- **Conditions added to the brief's** (interval, chord, position): the scale degree of the left
  skeleton note for the pitches (2.36 bits against 2.56 without; without it a passing note is drawn
  blind to the key), and the onsets of the earlier half bars for the rhythm (1.96 against 2.17
  without). The brief's conditions alone, as one table: 4.78 bits per fill.
- **Counting songs, not occurrences.** Passages overlap and songs repeat their sections, so
  occurrences overstate the evidence: with one weight for all levels, the skeleton costs 3.99 bits
  per token counting occurrences and 3.45 counting songs at k = 1; fitted per level 3.070 against
  3.040.
- **Escape weights per level**, fitted on the validation passages (bottom up, then three rounds of
  one level at a time, grid 0.25 to 1024). The same 7,145 passages are used to fit 18 weights and to
  report the bits below; no third split was held back.
- **Register and compass as a plan above the skeleton.** Without them the chain wanders: the range
  of a tune was 14.5 semitones (13.2 with the register alone) against 10.2 for real passages. The register bin lowers the skeleton's cost
  from 3.097 to 3.079 bits per token with the register summed out. The compass (a hard window that
  the tune must fill) is not in any of the three papers; it is the cheapest way found to give a
  count model a tessitura.
- **Passages re-measured from their own median**, because the contract says the judges place a tune
  that way; 477 passages dropped.
- **Phrase layout** fixed at 4 + 4 bars: 44% of the training passages, no other layout passes 4%.
- **Ending:** the cadence pitch class is forced, the octave is not `spec.cadence_pitch(previous)`
  but whatever the chain gives inside the compass.
- **Temperatures** chosen by the distance between plain statistics of 400 tunes (other seeds than
  the final ones) and of the validation passages: the mean over twelve statistics of
  |ln(tunes / real)|, one temperature at a time over 1.0, 0.9, 0.8, 0.7, 0.6.

  | skeleton | rhythm | pitch | distance |
  |---|---|---|---|
  | 1.0 | 1.0 | 1.0 | 0.136 |
  | 0.9 / **0.8** / 0.7 / 0.6 | 1.0 | 1.0 | 0.121 / **0.117** / 0.134 / 0.147 |
  | 0.8 | 0.9 / 0.8 / 0.7 / **0.6** | 1.0 | 0.105 / 0.085 / 0.082 / **0.068** |
  | 0.8 | 0.6 | 0.9 / 0.8 / 0.7 / 0.6 | 0.085 / 0.111 / 0.121 / 0.131 |

  The rhythm temperature ended on the edge of the grid; at 0.6 the share of bars that repeat the
  rhythm of the bar before equals the real one (0.120 on those seeds), so the grid was not extended.
  The skeleton's 0.8 against 0.9 is within the noise of 400 tunes.
- **Copy cap of 11 notes**, the length the comparison's copy rule names, checked against every
  11-note run of `data.songs("train")` (1,980,349 distinct runs, own code, own file).

Chain order was also compared (`--fit`): for the skeleton, the chord before the phrase position and
the second token back last (3.040 bits) beat the position first (3.050) and the second token first
(3.079).

## Own measurements

Bits on the validation passages (7,145 after re-measuring), training passages in brackets:

| | bits | fullest context known | outcome seen in the fullest context |
|---|---|---|---|
| skeleton, per token, register given | 3.040 (2.307) | 75.6% | 52.6% |
| skeleton, per token, register summed out | 3.079 (2.395) | | |
| fill rhythm, per fill | 1.960 (1.600) | 83.9% | 69.5% |
| fill pitch, per fill | 2.362 (1.588) | 84.9% | 66.9% |
| all, per half bar | 7.10 (5.36) | | |

0.87% of the validation fills are not among the 4,164; 1.97% were seen in no context of the pitch
table.

What each condition is worth (validation bits with it removed, weights refitted):

| table | chosen | no chord | no phrase position | other |
|---|---|---|---|---|
| skeleton (register given) | 3.040 | 3.145 | 3.082 | one token back only 3.065; no register 3.097 |
| fill rhythm | 1.960 | 1.958 with the chord added | 1.988 | no half bar two bars back 2.021; no earlier half bars 2.171 |
| fill pitch | 2.362 | 2.393 | 2.358 with it added | no scale degree 2.560 |

The chord matters for the skeleton (0.10 bits) and hardly for the fills (0.03): once both skeleton
notes are known, the notes between them depend on the key more than on the chord.

**How often back-off was needed**, in the 400 tunes:

- Fill rhythm, 5,571 draws: the fullest context was known to training for 83.7%; the drawn pattern
  had been seen in the fullest context in 74.5%, first one level down in 17.4%, two down 6.9%,
  lower 1.2%.
- Fill pitch, 3,628 draws (fills with notes): fullest context known 84.4%; the drawn fill seen in
  the fullest context 50.8%; by level below that 13.9%, 17.9%, 4.5%, 3.4%, and 9.6% only at the
  least level (onset pattern, interval, right flag). Nearest-interval fallback: 1 draw. No half bar
  was left without a fitting fill.
- Skeleton, 6,000 tokens: the drawn token seen in the fullest context 65.3%; by level below 21.5%,
  8.5%, 3.9%, 0.7%, 0.1%. 2.66 bits per drawn token (real ones 3.04: the temperature).

**Draws and rejections** for the 400 tunes: 405 compasses, 5,016 skeletons, 7,691 fill draws.
Rejected: 2,875 skeletons far from an end of their compass; 7,114 tunes that did not reach both
ends; 67 with the median outside the octave above the anchor; 47 with fewer than 8 notes; 43 outside
what the judges read; 20 that copied an 11-note run.

400 distinct skeletons, 400 distinct tunes; no tune shares half of its 7-note runs with an earlier
tune of its piece. Notes per tune: 8 to 55, median 27.

**The 400 tunes against the validation passages** (bars 1-7):

| statistic | tunes | real |
|---|---|---|
| notes in 7 bars | 27.1 | 26.5 |
| share of notes on beats 1 and 3 | 0.334 | 0.318 |
| share of beats 1 and 3 with an onset | 0.648 | 0.603 |
| share of notes in the scale | 0.943 | 0.945 |
| share of notes that are chord tones | 0.619 | 0.685 |
| chord tones on beats 1 and 3 | 0.758 | 0.746 |
| repeated pitch | 0.364 | 0.333 |
| step of 1-2 semitones | 0.393 | 0.403 |
| leap over 7 semitones | 0.020 | 0.027 |
| mean interval size | 1.77 | 1.95 |
| range | 10.5 | 10.2 |
| bars with the rhythm of the bar before | 0.138 | 0.120 |

Distance 0.082 (0.068 on the seeds the temperatures were chosen on). The largest gap left is chord
tones off the beat: the fills follow the key, not the chord.

Determinism: two runs of `generate.py` wrote the same file (md5 `d25acfb032ae8435816eaa7da2f0aca4`).
All 400 tunes pass `contract.problems`.

## Costs

- Training: none by gradient. Counting the three tables takes 2 to 4 s and is done at every run.
  The list of training runs for the copy cap is built once in a few seconds.
- Choosing the settings: `--fit` 35 s; `--tune` 13 runs of 400 tunes, 22 minutes of wall time while
  the machine's load average was between 150 and 350 from other jobs (46 to 211 s per run; a run
  alone takes about 30 s, so about 7 minutes on a free machine). As measured this is over the
  20-minute line.
- Writing the 400 tunes: 24 to 32 s (34 s for the whole command), one process, numpy only.
- Peak memory: 1.2 GB for `generate.py`, 1.6 GB for `--report`.
- On disk: `models/skeleton_embellish/runs_11.npy`, 15.8 MB. The count tables are not stored.

## Feature samples

In `~/.music-decoder/research/melody-algos/out/skeleton_embellish/samples/`, all three from piece 1
(D# major, a chord per bar, 90 bpm), tune k = 19: of the piece's 50 tunes the one whose skeleton
strikes a note on the most half bars (14 of 15), chosen so that the skeleton alone is close to two
notes per bar. The lines below were written from the note lists; I cannot listen to the files.

- `feature-1.mp3`: the skeleton alone, 14 notes. Listen for a slow line that sits on the chords and
  comes down to the cadence note in bar 8.
- `feature-2.mp3`: the same skeleton with fills, 41 notes; this is tune 19 of piece 1 in
  `tunes.jsonl`. Listen for the notes of sample 1 still falling on beats 1 and 3.
- `feature-3.mp3`: the same skeleton with a second draw of fills, 46 notes. Listen for the same
  frame under a different surface: bar 2 runs up where sample 2 held, bar 5 repeats one note.

## Judge numbers

Scored once, on the final `tunes.jsonl`; nothing was regenerated afterwards.

```
skeleton_embellish: 400 rows, 400 valid
  S_new     n=  400 quartiles  14.42  17.36  20.11
  d_new     n=  400 quartiles   0.68   1.24   1.82
  band_new  n=  400 quartiles   1.26   2.11   3.49
  S_v8      n=  400 quartiles  16.86  20.12  24.58
  d_v8      n=  400 quartiles   0.36   0.68   1.24
  band_v8   n=  400 quartiles   1.48   2.45   3.49
  n_notes   n=  400 quartiles  22.00  27.00  34.00
  known7    n=  400 quartiles   0.03   0.12   0.25
  copied 0.0%; unreadable (new) 0.0%
```

`evaluate.algo_summary` on the same scores (read only; `evaluate.py table` was not run, it writes a
shared file): rating 4.16, valid 100%, copied 0%, duplicates 0%, median d_new 1.24, median d_v8 0.68,
feature match 0.73. For scale, from the same function: real held-out passages 5.41, `baseline_v8`
2.63, `baseline_random` 0.29.

## Limits and next steps

- **No repetition above the half bar.** The rhythm table sees the half bars one and two bars back,
  which brings the share of repeated bar rhythms to the real level, but no pitch material is ever
  restated: bar 5 does not know bar 1. The notes report from three papers that repeats must be
  copied, not redrawn. Next: a phrase plan above the skeleton (which bars restate which), with the
  skeleton and the fills of a restated bar copied.
- **Fills follow the key, not the chord** (chord tones 0.62 against 0.69). The chord sits at the top
  of the pitch chain where it gets little weight. Next: count the fill's pitches from the chord root
  as a second view and mix the two.
- **The compass is a hard window with a rejection step**: 7,114 of 7,691 fill draws were thrown
  away for not reaching both ends, and wide compasses cost the most draws. Conditioning the
  skeleton chain on touching both ends (two more bits of state in the backward pass) would remove
  most of that.
- **Temperatures were fitted to twelve statistics of my own choosing**, on 400 tunes; the skeleton
  value is within noise of its neighbour. The bits table above describes the model at temperature
  1, not the sampler that wrote the tunes.
- **One phrase layout**, one skeleton spacing. WuYun's ablation found an accent-based skeleton
  better than a fixed-beat one; a skeleton of the longest or highest note per half bar could be
  compared with the same tables.
- **Sparse tunes are possible** (8 notes is the floor; a note can be held for two bars), because the
  format has no rests and a real passage with a long gap reads as a long note.
- Tempo is not a condition anywhere; the pieces run from 76 to 120 bpm.
