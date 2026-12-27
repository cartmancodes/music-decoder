# critic_guided_search

A tree search over a count-based base model, steered by a learned critic of "is this a real passage".

## The idea in the literature

Ferreira, Mou, Whitehead & Lelis (AIIDE 2022) decode a music language model with Monte Carlo tree
search: at each token a PUCT search (the AlphaZero selection rule) uses the language model as the
prior and values a node with an emotion classifier and a discriminator trained to tell real pieces
from the model's own samples; the next token is drawn from the visit counts, 50 simulations per
token. In their listening test it beat stochastic beam search (Ferreira, Lelis & Whitehead 2020) and
plain sampling on overall quality at the same budget. The evolutionary literature gives the warning
that belongs with any such method: an optimiser satisfies its fitness, and a fitness is not taste
(Papadopoulos & Wiggins 1998; Spector & Alpern 1994; Loughran & O'Neill 2020). Manaris et al. (2007)
trained critics on "real against artificial" with bootstrapping, the nearest precedent for the
second half of the critic's training here.

## What this proof of concept does

**Tokens.** One token per eighth slot: 0 = no onset, 1..30 = an onset at pitch -12..17 above the
tune's reading anchor (the tonic at or below the passage's own median pitch, the way the judges
read a tune). Training passages with fewer than 8 onsets or a pitch outside that range are left
out: 84,648 of 88,728 training and 6,886 of 7,188 validation passages remain.

**Base model** (`train.py`, class `Base`). P(token of a slot | context), context = mode, bar
position (8), chord root and quality at the slot, pitch of the last onset, pitch of the onset
before it, slots since the last onset (capped at 8). Counts over all 64 slots of the training
passages, with interpolated back-off `p_k = (count_k + alpha_k * p_{k-1}) / (total_k + alpha_k)`
from uniform through four levels: (mode, position) -> + last pitch and its age -> + chord ->
+ second-last pitch. The four alphas are set by coordinate descent on validation bits per slot.

**Critic** (`train.py`, `critic_class`). A causal GRU (2 layers, 128 units, 197,997 parameters)
over the slots. Input per slot: embeddings of the token, of its pitch class above the chord root, of
chord root, chord quality, bar position and mode. Output at slot t: the logit that the tune up to
slot t is real, so one pass gives a loss on all 64 prefix lengths. Positives: training passages.
Negatives: fresh samples of the base model over the same passages' chords (redrawn every 16,384
passages). First 390 s like that; then 390 s in which a quarter of the negatives are "critic-tilted"
samples: the base model sampled slot by slot with weights `p_base * exp(beta * logit)` over its 8
likeliest tokens, `beta` uniform in 0.2..2, with the critic as it stands at that moment. These are
what a search makes of the critic, so the critic learns not to be fooled by its own exaggerations.
AdamW, lr 2e-3 with cosine decay, batch 256 + 256, on MPS (data on the CPU, batches moved over).
The last checkpoint is used.

**Second critic** (`critic_b.pt`). The same network, another seed, 270 s on base samples only. The
search never sees it; it is the measuring stick for the search settings.

**Search** (`generate.py`, `search_piece`). For each of the 56 slots of bars 1-7, a PUCT search:

- the prior is the base model, its pitches cut to the 0.95 nucleus ("no onset" keeps its exact
  probability, see below);
- a simulation walks down by `argmax(Q / range + c * sqrt(visits + 1) * prior / (1 + n))` to a prefix
  not yet opened and opens it: one critic step gives the logit of every allowed child; the opened
  prefix's value is the prior-weighted mean of its children's logits. `Q` of a child is its own
  logit until it is visited, then the mean of the values backed up through it; `range` is the
  spread of values seen in this tree (the min-max normalisation of MuZero);
- after 64 simulations the slot's token is drawn with probability proportional to the root's visit
  counts; the chosen child becomes the next root (its children's logits are kept, its counts reset).

There are no sampled rollouts: the critic is trained on every prefix length and values a partial
tune directly, so the "rollout" is an exact one-slot expectation. This is the tree-search option of
the brief, not the beam search. The 50 tunes of a piece are 50 independent searches (seed
`spec.seed * 1000 + k`) run side by side so that the critic is called in batches; the critic step
runs on the CPU in one thread, and rerunning `generate.py` gives the same file (checked: same
SHA-256 twice).

**Ending and guards.** Bar 8 is `spec.cadence_pitch(last pitch)` on slot 56. Pitches are
`spec.anchor + (-12..17)`. A token that would complete a run of 11 notes found in a training song
(own table of hashed runs from `data.songs("train")`, the MaxOrder idea of Papadopoulos, Pachet &
Roy 2016) is not written; a finished tune that fails `contract.problems` (in practice: unreadable
range, because the tune's median fell below the tonic, or fewer than 8 notes) or still holds such a
run is searched again with seed `[spec.seed * 1000 + k, attempt]`. 19 of the 400 tunes needed that.

## Choices and settings

- **"Bigram or trigram over slot tokens"**: taken as a trigram over notes laid on the slot grid (last
  two onset pitches plus the age of the last one). A literal trigram over slot tokens forgets the
  pitch after two held slots.
- **Readable by construction**: the model is trained on passages re-anchored on their own median, so
  it writes in the band the judges read; the rest is the retry above.
- **Nucleus on pitches only**: a plain top-p over all tokens thinned the tunes (24 notes against 27),
  because an onset's probability is spread over many pitches while "no onset" is one token.
- **Critic hardening** (second half of training) was planned from the start: a search guided by a
  discriminator finds what the discriminator over-rates. A 2-minute trial critic (1 minute of
  hardening) still showed it: the search wrote rows of one repeated chord tone (same-pitch share
  0.60 against 0.41 for the base model) that it and a trial second critic called real. With the
  full training the same-pitch share of the search results is 0.34 (real passages 0.33).
- **Search settings by a stated rule, on own numbers only**: a real-versus-sample critic estimates a
  density ratio, so the aim is tunes the critic rates like real passages, not as high as possible.
  Rule: of the grid, take the setting whose results the unseen second critic scores nearest to its
  mean for real validation passages (5.26). That is 64 simulations, c = 1.5, tau = 1 (5.20). Grid in
  the next section. tau < 1 and few simulations with a large c both collapse to the base model's
  likeliest token ("no onset") and give near-empty tunes.
- **Checkpoint**: the last one of each critic; validation numbers below.
- **Copy guard**: uses only the exported training songs; it is my own table
  (`models/critic_guided_search/train_runs_11.npy`), not the judge's.
- Everything is one process; training uses 4 torch threads and MPS, generation one thread.

## Own measurements

Base model, validation bits per slot: uniform 4.95; metre only 2.64; + last pitch and age 2.09;
+ chord 2.04; + second-last pitch 2.00 (alphas 4096, 128, 1024, 256). The chord and the second
pitch add little out of sample (in sample the entropy falls to 1.34 bits): songs repeat themselves.

Critic validation accuracy (2,000 real validation passages against base samples over the same
chords), by prefix length in bars 1..8:

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| critic (search) | 0.668 | 0.773 | 0.831 | 0.860 | 0.877 | 0.885 | 0.892 | 0.901 |
| critic B (unseen) | 0.665 | 0.782 | 0.844 | 0.877 | 0.898 | 0.906 | 0.922 | 0.928 |

The search's critic was at 0.951 (8 bars) after its first half; the hardening half costs 5 points on
base samples. Critic B over-fits its real passages (training loss 0.20, validation 0.43; its best
validation loss, 0.34, was at 100 s).

Critic scores at the end of bar 7, mean logit (mean probability of "real"; share called real):

| | critic (search) | critic B (unseen) |
|---|---|---|
| real validation passages | 2.02 (0.752; 79%) | 5.26 (0.848; 86%) |
| base samples, validation chords | -9.33 (0.017; 1%) | -11.26 (0.019; 2%) |
| base samples, 8 test pieces (50 each, the delivered seeds) | -8.94 (0.013; 1%) | -10.60 (0.029; 3%) |
| **search results: the 400 delivered tunes** | **4.45 (0.969; 100%)** | **5.39 (0.897; 91%)** |

Plain statistics of the first seven bars (none of them the judge's):

| | notes | chord tones | steps | same pitch | leaps > 4 | bars with an earlier bar's rhythm | bars equal to an earlier bar | range |
|---|---|---|---|---|---|---|---|---|
| real validation passages | 26.8 | 0.683 | 0.404 | 0.332 | 0.105 | 0.337 | 0.136 | 10.3 |
| base samples, test pieces | 27.6 | 0.612 | 0.401 | 0.353 | 0.097 | 0.047 | 0.006 | 12.6 |
| search results (delivered) | 25.1 | 0.700 | 0.398 | 0.340 | 0.106 | 0.135 | 0.016 | 11.6 |

The search moves chord-tone share, range and rhythm repetition towards real passages; repetition
gets a third of the way. Mean share of slots on which two tunes of a piece agree: 0.31 base, 0.37
search; all 400 tunes are distinct. Known 11-note runs (own table): 13.6% of real validation
passages hold one, 0.4% of base samples, 0 of the delivered tunes (guarded).

Settings grid (`generate.py tune`; test pieces 0, 3, 4, 7, 24 tunes each, seeds the delivered tunes
do not use; A = the search's critic, B = the unseen one, mean logits; real passages: A 2.02, B 5.26):

| sims | c | tau | A | B | faulty of 96 | notes | chord tones | rhythm repeats | bar repeats |
|---|---|---|---|---|---|---|---|---|---|
| 0 (base) | | | -9.63 | -11.67 | 0 | 26.4 | 0.607 | 0.050 | 0.006 |
| 16 | 0.75 | 1 | 5.85 | 9.26 | 0 | 24.6 | 0.772 | 0.249 | 0.029 |
| 64 | 0.75 | 1 | 6.58 | 9.65 | 3 | 22.3 | 0.749 | 0.342 | 0.074 |
| 256 | 0.75 | 1 | 6.96 | 9.84 | 4 | 18.6 | 0.750 | 0.458 | 0.160 |
| 16 | 1.5 | 1 | 3.23 | 4.61 | 8 | 22.2 | 0.752 | 0.145 | 0.028 |
| 32 | 1.5 | 1 | 3.77 | 4.04 | 8 | 22.2 | 0.742 | 0.143 | 0.027 |
| **64** | **1.5** | **1** | **4.20** | **5.20** | 3 | 24.9 | 0.688 | 0.152 | 0.020 |
| 128 | 1.5 | 1 | 4.97 | 5.44 | 9 | 24.6 | 0.667 | 0.153 | 0.020 |
| 256 | 1.5 | 1 | 5.81 | 6.87 | 9 | 24.6 | 0.693 | 0.172 | 0.027 |
| 16 | 3.0 | 1 | -0.21 | -0.61 | 11 | 18.0 | 0.717 | 0.100 | 0.049 |
| 64 | 3.0 | 1 | -0.23 | -2.03 | 4 | 25.8 | 0.661 | 0.057 | 0.004 |
| 256 | 3.0 | 1 | 2.16 | 0.63 | 3 | 26.8 | 0.675 | 0.080 | 0.020 |
| 64 | 1.5 | 0.5 | 5.82 | 8.24 | 28 | 10.3 | 0.849 | 0.525 | 0.245 |

The settings were chosen on earlier runs over overlapping grids (16 to 256 simulations, c 0.75 to
25, before the tunes were written); the rows they share with this table came out the same. The
table is the rerun with the final code, made after the tunes were written. c of 4 and more gave
critic scores below real passages at every budget tried.

## Costs

- Training: 1,068 s wall in one run (base model 9 s, critic 780 s, critic B 270 s), within the
  20 minutes. Peak memory footprint 2.57 GB including MPS (resident 1.03 GB). The copy-guard table
  is built on the first `generate.py` run: 13 s more.
- Writing the 400 tunes: 56 s and 49 s in two runs (the machine was shared), peak 0.61 GB, one
  thread. About 2 million critic evaluations per piece.
- On disk: `base.npz` 2.3 MB, `critic.pt` 0.8 MB, `critic_b.pt` 0.8 MB, `train_runs_11.npy` 15.8 MB.
- Not counted: a 2-minute trial training (pipeline check) and the settings grids (about 8 minutes
  of search in all).

## Feature samples

All three are piece 0 (G major, G Em C D, 76 bpm), seed 1222001023 (k = 23: the delivered tune of
piece 0 that the search's own critic values most). In `out/critic_guided_search/samples/`.

- `feature-1.mp3`: the base model alone (critic logit -5.96). Listen for a line that is locally
  sensible but wanders: no bar answers another.
- `feature-2.mp3`: the search from the same seed, as delivered (logit 7.20). Listen for bars 3-4:
  the same repeated-note rhythm twice, then a run up to the top in bar 6 and down to the cadence.
- `feature-3.mp3`: the same seed with 256 simulations per slot (logit 6.36). Listen for bars 3-4,
  one rhythm stated twice a step apart, then one long descent through bars 5-7. Its logit is below
  feature 2's because feature 2 was picked as the best of 50, feature 3 is a single run.

## Judge numbers

Scored once, after `tunes.jsonl` was final; nothing was regenerated afterwards.

```
critic_guided_search: 400 rows, 400 valid
  S_new     n=  400 quartiles  13.11  15.67  18.13
  d_new     n=  400 quartiles   0.47   0.92   1.41
  band_new  n=  400 quartiles   1.88   2.71   3.81
  S_v8      n=  400 quartiles  16.45  19.48  22.46
  d_v8      n=  400 quartiles   0.31   0.59   0.96
  band_v8   n=  400 quartiles   1.89   2.74   3.80
  n_notes   n=  400 quartiles  21.00  26.00  31.00
  known7    n=  400 quartiles   0.00   0.07   0.19
  copied 0.0%; unreadable (new) 0.0%
```

## Limits and next steps

- The critic is 90% sure of itself against the base model, but that says how weak the base model
  is, not how good the critic's ear is. Both critics rate near-empty tunes as real (grid row
  tau 0.5: 10 notes, B 8.2), and the search's critic rates its own results above real passages
  (4.45 against 2.02) although it was hardened against that: it can still be exploited.
- The base model has no memory beyond two notes, so repetition can only come from the critic. It
  comes a third of the way (rhythm repeats 0.135 against 0.337 real). A lower c reaches the real
  level (0.342 at c 0.75) but at critic scores far above real passages and with thinner tunes; the
  rule above rejected it. Whether those tunes sound better is a listening question this spike did
  not answer.
- The 5% of tunes searched again show the search has no notion of the reading range; the median
  could be tracked in the tree instead.
- Next: (1) a base model that can copy a bar (a look-back feature, or sampling a rhythm plan first),
  so that the search does not have to find repetition token by token; (2) iterate the hardening with
  negatives from the real tree search, not its one-slot stand-in, and keep the best-validation
  checkpoint (critic B shows over-fitting after 100 s); (3) weight decay or dropout in the critic;
  (4) search over bars instead of slots (the brief's beam search) with the same critic, at the same
  number of critic calls, to see which unit of search the critic can use; (5) pick the final tune of
  several searches with the unseen critic: this spike does not pick at all.
- A logging wrinkle: critic B's last log row says `"hard": true`; no hardened step was taken (its
  budget was 0 s), the flag only marks that the time was up.
