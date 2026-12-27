# lookback_rnn

## The idea in the literature

Magenta's MelodyRNN (Waite 2016) is a small LSTM over a time grid, one symbol per step. Its Lookback
variant adds three things so that repetition need not be stored in the cell state: the events one and
two bars back as inputs, flags for whether the last event repeated them, a binary counter of the
position in the bar, and two extra output labels, "repeat one bar back" and "repeat two bars back",
which are the training target whenever they apply (two bars back first). Improv RNN is the same model
with the current chord given at every step; its `chord_pitches` setting feeds the root and the chord's
pitch classes. Magenta published no number for what look-back adds, which is why this spike trains
the same network with and without it. The sampling rule follows Bjare, Lattner & Widmer (2023): choose
the setting whose samples the model finds as surprising as it finds real tunes.

## What this proof of concept does

- **Tokens.** One per eighth slot: 0 = no note starts, 1..32 = a note starts at relative pitch
  -12..19 (33 tokens). Relative pitch 0 is the song's anchor in training and `spec.anchor` in a test
  piece.
- **Model.** A 2-layer LSTM, 256 units, dropout 0.4 between the layers and before the output layer.
  `lookback`: 187 inputs, 35 outputs, 991,011 weights. `basic` (no look-back): 117 inputs, 33 outputs,
  918,817 weights.
- **Inputs at slot t** (everything depends on slots before t only):
  the previous token (one-hot of 34: the 33 tokens and "before the passage");
  the slot in a two-bar cycle as 4 binary counters (-1/+1);
  the chord at t: root (one-hot, relative to the tonic), quality (one-hot of `contract.QUALITIES`) and
  its 12 pitch classes relative to the tonic;
  the next chord, coded the same way: the first later chord that differs, or "unknown" when the
  passage ends first;
  mode (1 number); tempo bucket (one-hot of 6: edges 90, 105, 120, 135, 150 bpm).
  Look-back only: the tokens at t-8 and t-16 (one-hot of 34 each), and two flags: the token at t-1
  equalled the one at t-9, and the one at t-17.
- **Targets.** `basic`: the token. `lookback`: "repeat two bars back" if the token equals the one at
  t-16, else "repeat one bar back" if it equals the one at t-8, else the token. A repeat label that
  points before the passage is masked out (in the loss and in sampling).
- **Training.** `data.windows("train")`, all 64 slots of each passage, cross-entropy, AdamW (step size
  3e-3, 4% warm-up then cosine to 3%, weight decay 1e-4), batch 256, gradient clip 1.0, 10 epochs, on
  MPS. After each epoch the validation loss is measured; the epoch with the lowest is kept.
- **Validation loss.** Bits per slot of the *token*: for the look-back model a repeat label's
  probability is added to the token it would copy, so both models are measured on the same event.
- **Sampling.** Slot by slot for 56 slots on the CPU at temperature 1.0, from
  `numpy.random.default_rng(spec.seed * 1000 + k)`; a sampled repeat label is replaced by the token it
  points at. Slot 56 gets `spec.cadence_pitch(last pitch)`. A draw that fails `contract.problems` is
  thrown away and the same generator draws again (no other filter).
- **Commands.** `train.py train`, `train.py sampling`, `generate.py`, `generate.py --model basic`,
  `generate.py --stats`, `generate.py --samples`.

## Choices and settings

- **Counter of two bars, not one.** Magenta's counter runs over two bars; the brief says "slot in the
  bar". Four bits give the slot in the bar (three bits) and whether the bar is odd or even.
- **Chord coding.** Root and quality as the data has them, plus the pitch classes (Improv RNN's
  `chord_pitches`). "Next chord" is the next different chord, not the chord one bar on, because a third
  of the training bars change chord inside the bar.
- **No bar number, no phrase position.** The inputs are the brief's list. The model is not told that a
  passage is eight bars long or where it ends.
- **Temperature grid** 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, fixed before looking. Each model's temperature is
  chosen separately; both came out at 1.0.
- **Dropout 0.4 and 10 epochs** were chosen on validation loss after a first run (dropout 0.3, a
  22-epoch schedule) began to overfit; see below. Both models use the same settings.
- **Cadence.** The contract's cadence note nearest the last sampled pitch; the model has no view of
  the ending because real passages do not end on a held note.
- **Feature samples** are of piece 1 (chords change every bar). The tune number is the look-back tune
  whose rhythm repetition is nearest the mean of that piece's 50 tunes: a typical tune, not a best one.

## Own measurements

Validation loss on the 7,188 validation passages (bits; lower is better):

| model | kept epoch | token, per slot | onset or not, per slot | pitch, per note | training labels, per slot |
|---|---|---|---|---|---|
| lookback | 10 of 10 | 1.657 | 0.668 | 2.154 | 1.684 |
| basic | 7 of 10 | 1.715 | 0.700 | 2.212 | 1.715 |

Look-back lowers the loss by 0.058 bits per slot (3.4%), in rhythm and in pitch alike. The basic model
overfits sooner (validation rose from epoch 7; training loss 1.66 against 1.72 on validation).

First run, stopped: dropout 0.3 and a 22-epoch schedule, look-back model only. Validation was lowest
at epoch 7 (1.661) and rose to 1.677 by epoch 11 while the step size was still high, so I stopped it
and reran both models with dropout 0.4 and 10 epochs (1.657).

Temperature, on 2,000 validation passages (the model's own bits per slot; real passages: 1.633 for
lookback, 1.694 for basic):

| temperature | lookback samples | gap to real | basic samples | gap to real |
|---|---|---|---|---|
| 0.7 | 0.734 | -0.899 | 0.827 | -0.867 |
| 0.8 | 1.041 | -0.592 | 1.139 | -0.554 |
| 0.9 | 1.387 | -0.247 | 1.505 | -0.188 |
| **1.0** | 1.716 | **+0.083** | 1.845 | **+0.151** |
| 1.1 | 2.081 | +0.448 | 2.162 | +0.469 |
| 1.2 | 2.393 | +0.760 | 2.485 | +0.791 |

The gap crosses zero between 0.9 and 1.0 (about 0.97 for lookback, 0.95 for basic by a straight line);
the grid's nearest point is 1.0 for both. Notes per 64 slots at 1.0: lookback 31.0, basic 31.1, real
29.2.

Share of bars that repeat the onset pattern of the bar one or two back. Counted over bars 2 to 7 that
hold at least one onset (bar 8 is the cadence note, so it is left out everywhere):

| | bars | one back | two back | one or two back | whole bar (pitches too) one or two back |
|---|---|---|---|---|---|
| real validation passages (7,188) | 39,886 | 0.095 | 0.167 | 0.232 | 0.076 |
| lookback, the 400 tunes | 2,321 | 0.071 | 0.143 | 0.188 | 0.052 |
| basic, 400 tunes, same seeds | 2,328 | 0.043 | 0.045 | 0.082 | 0.003 |
| lookback, sampled on 2,000 validation chord tracks | | | | 0.184 | 0.071 |
| basic, sampled on the same | | | | 0.078 | 0.006 |
| real, those 2,000 passages | 11,010 | 0.102 | 0.172 | 0.238 | 0.080 |

Look-back takes the model from a third of the real amount of rhythm repetition to four fifths of it,
and from almost no literal bar repeats to two thirds of the real amount. It still repeats less than
real tunes. Per test piece the look-back share runs 0.14 to 0.24; the basic model's 0.05 to 0.11.

In the 400 tunes, 47.6% of slots and 29.2% of notes were written by a repeat label (in real validation
passages 51.5% of slots and 26.6% of notes carry one).

Contract: 400 of 400 tunes valid, all different. 20 tunes needed a second draw (22 draws thrown away:
16 for a range the judges cannot read, 6 for fewer than 8 notes); the basic model: 21 draws.
Rerunning `generate.py` gave the same file (same SHA-1).

## Costs

- Training: about 17.6 minutes of wall time in all, on MPS: 0.7 (a one-epoch test of both models) +
  about 4.6 (the stopped first run) + 12.3 (the kept run: lookback 5.5, basic 6.8; other jobs were
  using the machine, an epoch took 23 s alone and up to 40 s shared).
- Choosing the temperature: 3.0 minutes on the CPU, peak memory 1.28 GB (2,000 passages at once, six
  temperatures, two models). Not training, but it is the heaviest step.
- Writing the 400 tunes: 9.4 s (13 s with start-up), CPU, peak memory 0.24 GB.
- Model on disk: 4.0 MB (lookback), 3.7 MB (basic).
- Training memory: 0.23 GB resident when checked mid-run (the MPS share is not in that figure).

## Feature samples

In `~/.music-decoder/research/melody-algos/out/lookback_rnn/samples/`, all piece 1 (D# major, 90 bpm),
tune number 9; the tunes are also in `samples.json`.

- `feature-1.mp3`: the look-back model. Listen for bar 6 answering bar 5 with the same rhythm, and bar
  2's four-quaver pickup returning from bar 1.
- `feature-2.mp3`: the model without look-back, same seed. It starts the same way (same first notes)
  and then no bar's rhythm returns; each bar is a new pattern.
- `feature-3.mp3`: the look-back model made to start from a written two-bar opening (mi so la so mi,
  re mi do). Listen for the opening's rhythm coming back in bars 3-4 and 5-6 with new pitches that
  follow the chords: 25 of the 40 sampled slots were written by a repeat label.

## Judge numbers

Scored once, after `tunes.jsonl` was final; nothing was regenerated afterwards.

```
lookback_rnn: 400 rows, 400 valid
  S_new     n=  400 quartiles  15.50  18.30  20.77
  d_new     n=  400 quartiles   0.88   1.49   1.98
  band_new  n=  400 quartiles   1.49   2.42   3.64
  S_v8      n=  400 quartiles  17.79  21.10  23.91
  d_v8      n=  400 quartiles   0.43   0.81   1.19
  band_v8   n=  400 quartiles   1.43   2.21   3.49
  n_notes   n=  400 quartiles  24.00  31.00  36.00
  known7    n=  400 quartiles   0.00   0.04   0.13
  copied 1.5%; unreadable (new) 0.0%
```

The model without look-back was not scored.

## Limits and next steps

- **Only literal repetition at two fixed distances.** The labels cannot say "same rhythm, new pitches"
  or "the same a step higher"; the rhythm-only repeats above come from the look-back inputs, not the
  labels. A rhythm-only repeat label (copy the onset, sample the pitch) is the obvious next thing to
  try, and would fit the two-stage rhythm-then-pitch designs in the comparison.
- **Silence repeats too.** "No onset" equal to "no onset" a bar back counts as a repeat, so an empty
  bar makes the next one likely to be empty. One of the tunes printed while checking had three empty
  bars in a row. Magenta's design has the same property; giving the label only to onsets, or telling
  the model the bar number, should remove it.
- **No sense of the eight-bar form.** No bar number or phrase position is given, and the eighth bar is
  the contract's note, not the model's. Adding `since` / `until` from the data is cheap.
- **Capacity, not time, is the limit.** Validation loss stops improving after about seven passes and
  the model then overfits; a longer run would not help. More dropout, a narrower input (embeddings in
  place of three one-hot copies of the token), or whole songs in place of overlapping passages are the
  things to try.
- **Temperature grid of 0.1.** The best match lies near 0.95 to 0.97; 1.0 is slightly too surprising
  by the model's own measure (+0.08 bits per slot). Typical sampling was not tried.
- **No copy guard.** Nothing stops the model reproducing a training run of notes; the judge's own copy
  rule flagged 1.5% of the tunes.
- **Range.** 4% of draws were unreadable by the contract's range rule and were redrawn, which slightly
  favours tunes that stay in one octave and a half.
