# Music Decoder — Technical Architecture

Other docs: **Technical (this file)** · [Overview](architecture-overview.md) · [Usage](usage.md)

A senior-engineer-grade reference for the v2 codebase. Audience: a Python
engineer joining the project who needs to make changes. This doc is meant to
let you jump straight to the source — every non-trivial section links to a
file under `src/`.

If you only want to know what the tool does, read [Overview](architecture-overview.md).
If you want to install and run it, read [Usage](usage.md).

---

## 1. Process model

A single in-process synchronous Python library. Two thin frontends call it:

- A Click-based CLI ([cli/main.py](../src/music_decoder/cli/main.py)).
- A single-page Streamlit UI ([ui/streamlit_app.py](../src/music_decoder/ui/streamlit_app.py)).

There is no daemon, no job queue, no database, no IPC. Models load lazily
the first time a stage runs in the current Python process; the CLI re-loads
on each invocation, the Streamlit UI caches them via `@st.cache_resource`,
and tests load lazily through pytest fixtures.

```text
   ┌──────────────┐
   │  CLI (Click) │──┐
   └──────────────┘  │
                     ▼
              ┌──────────────────────┐         disk artifacts
              │   music_decoder      │ ──────► (yt cache, MIDI, WAV, JSON)
              │   sync library API   │
              └──────────────────────┘
                     ▲
   ┌──────────────┐  │
   │  Streamlit   │──┘
   └──────────────┘
```

The library is fully synchronous. Long-running stages emit progress through
an optional callback so the UI can render a progress bar without coupling
the library to Streamlit. See [progress.py](../src/music_decoder/progress.py).

Determinism: given the pinned hyperparameter file
([`config/hyperparameters.yaml`](../config/hyperparameters.yaml)) and a fixed
input, `analyze()` is deterministic. `compose()` is deterministic given a
seed.

---

## 2. Module layout

Source layout under [src/music_decoder/](../src/music_decoder/):

- [api.py](../src/music_decoder/api.py) — public synchronous entry points: `analyze()`, `compose()`.
- [types.py](../src/music_decoder/types.py) — frozen dataclasses shared across modules, and the one home for note names and chord arithmetic: `VALID_TONICS`, `FLAT_TO_SHARP`, `CHORD_INTERVALS` (quality → semitones above the root) and `ChordSymbol.root_pc`.
- [errors.py](../src/music_decoder/errors.py) — typed exception hierarchy.
- [progress.py](../src/music_decoder/progress.py) — `ProgressCallback` protocol + null implementation.
- [logging_setup.py](../src/music_decoder/logging_setup.py) — structured JSON logger.
- [ingest/](../src/music_decoder/ingest/) — local-file and YouTube ingestion.
  - [audio_file.py](../src/music_decoder/ingest/audio_file.py) — ffmpeg-backed loader; SHA-256 hash; mono float32 at configured SR. Raises the `errors.py` classes (`CorruptAudioError`, `SilentAudioError`, `ClipTooShortError`), so the CLI reports them as `Error: ...`.
  - [ffmpeg.py](../src/music_decoder/ingest/ffmpeg.py) — `find_ffmpeg`, `decode_to_wav`.
  - [youtube.py](../src/music_decoder/ingest/youtube.py) — yt-dlp wrapper; URL detection; per-video-id WAV cache.
- [separation/](../src/music_decoder/separation/) — Demucs `htdemucs_6s` wrapper. The single guitar stem is what later stages consume.
- [dsp/](../src/music_decoder/dsp/) — primitives.
  - [tempwav.py](../src/music_decoder/dsp/tempwav.py) — `write_wav_pcm16` (the one 16-bit WAV writer, optionally peak-normalising) and `temp_wav` (the temp file madmom reads).
  - [chroma.py](../src/music_decoder/dsp/chroma.py) — CQT chroma after harmonic-percussive separation.
  - [beats.py](../src/music_decoder/dsp/beats.py) — librosa beat tracking.
  - [time_signature.py](../src/music_decoder/dsp/time_signature.py) — meter inference (kept; not wired into the public pipeline yet).
- [key/](../src/music_decoder/key/) — Krumhansl-Kessler / Temperley key estimation.
- [chords/](../src/music_decoder/chords/) — chord recognition (templates + 97-state Viterbi, optional madmom backend).
- [transcription/](../src/music_decoder/transcription/) — basic-pitch wrapper + post-processing.
- [tabs/](../src/music_decoder/tabs/) — A* fret search + ASCII/SVG renderers. [tuning.py](../src/music_decoder/tabs/tuning.py) holds the presets, `TUNING_CHOICES` (the six display names the CLI and the UI list, in order), `position_pitch` (a tab position's MIDI pitch) and `hashable_tuning`.
- [compose/](../src/music_decoder/compose/) — voicings, melody generator, arrangement, public `compose()`. [model.py](../src/music_decoder/compose/model.py) holds the composer's shared types (`Style`, `Sound`, `MelodyEngine`, `MelodyPick`, `Arrangement`, and the frozen `Piece` value object: scale, progression, bars per chord, tempo, with `n_bars`, `beat_s`, `bar_s` and `chord_of_bar`); it imports no other composer module, and `api` and `scoring` re-export the names. [rules.py](../src/music_decoder/compose/rules.py) holds the melody rules the tune and rules engines share (cadence pitch, final target, smooth moves, feasibility sets, the pitch prior, the forbidden intervals). Composer v5 adds, for fingerstyle: [shapes.py](../src/music_decoder/compose/shapes.py) (per-bar shapes and the identity repair), [performance.py](../src/music_decoder/compose/performance.py) (dynamics, let-ring, micro-timing), [scoring.py](../src/music_decoder/compose/scoring.py) (the symbolic score for best-of-N) and [ml/](../src/music_decoder/compose/ml/) (the opt-in models: [aesthetics.py](../src/music_decoder/compose/ml/aesthetics.py), [amt.py](../src/music_decoder/compose/ml/amt.py)). Composer v6 adds the tune engine, the default fingerstyle melody generator (§5.3.3): [tune.py](../src/music_decoder/compose/tune.py) (the engine), [tune_stats.py](../src/music_decoder/compose/tune_stats.py) (the typed loader of the shipped statistics), [tune_metrics.py](../src/music_decoder/compose/tune_metrics.py) (features and band distance), [tune_corpus.py](../src/music_decoder/compose/tune_corpus.py) (reads POP909 and builds the statistics) and [data/tune_stats.json](../src/music_decoder/compose/data/tune_stats.json) (the statistics, shipped as package data). [engines/](../src/music_decoder/compose/engines/) holds the melody engines behind one interface (§5.3.4): `base.py` (the interface and the traits), `registry.py` (the named engines), `classic.py` (the tune and rules adapters), `grid.py` (the experimental engines' shared 8-bar frame), `copyguard.py` (the copy table and guard), and `imitation.py`, `diffusion.py` and `rhythm_pitch.py`; their data ship in [data/engines/](../src/music_decoder/compose/data/engines/), built by [scripts/build_engine_data.py](../scripts/build_engine_data.py).
- [synth/](../src/music_decoder/synth/) — MIDI to WAV via fluidsynth or sine fallback (`resolve_soundfont_path` finds the soundfont for `render_wav`, `doctor` and `productionize`); [plucked.py](../src/music_decoder/synth/plucked.py), the numpy plucked-string renderer (v5).
- [assets.py](../src/music_decoder/assets.py) — model/asset provisioning: bundled soundfont, soundfont download + validation, Demucs weight cache check/fetch (used by `fetch-models`, `doctor`, `setup.sh`).
- [config/](../src/music_decoder/config/) — runtime + hyperparameter loaders. `try_load_hyperparameters()` is the loader for adapters that have their own fallback: on any error it logs a `hyperparameters_load_failed` warning (unless called with `quiet=True`, as the tab weights and `analyze`'s `hyperparameter_set` id are, which have always failed silently) and returns `None`; it does not cache.
- [evaluation/](../src/music_decoder/evaluation/) — mir_eval wrappers + synthetic fixture loader; the composer's evaluation matrices ([compose_musicality.py](../src/music_decoder/evaluation/compose_musicality.py), and for the v6 tune engine [compose_tune.py](../src/music_decoder/evaluation/compose_tune.py), §5.3.3).
- [cli/](../src/music_decoder/cli/) — Click entry point.
- [ui/](../src/music_decoder/ui/) — Streamlit single-page app + display components.

The IO/ML/DSP/rule-based boundaries:

- **IO**: [ingest/](../src/music_decoder/ingest/), [synth/](../src/music_decoder/synth/), parts of [config/](../src/music_decoder/config/) (YAML loading), the YouTube cache, file writing in [compose/api.py](../src/music_decoder/compose/api.py).
- **ML (pre-trained, optional, composer v5)**: [compose/ml/](../src/music_decoder/compose/ml/): Audiobox Aesthetics (`--rank-audio`) and the Anticipatory Music Transformer (`--melody-model amt`). Everything here needs the `ml` extra, imports its libraries lazily and is never touched by default code or tests.
- **ML (pre-trained, no training in v2)**: [separation/demucs.py](../src/music_decoder/separation/demucs.py) (Demucs htdemucs_6s), [transcription/basic_pitch_wrapper.py](../src/music_decoder/transcription/basic_pitch_wrapper.py) (Spotify basic-pitch), [chords/backends/madmom_deep_chroma.py](../src/music_decoder/chords/backends/madmom_deep_chroma.py) (madmom DeepChromaChordRecognitionProcessor).
- **DSP**: [dsp/](../src/music_decoder/dsp/), [key/](../src/music_decoder/key/), [chords/recognize.py](../src/music_decoder/chords/recognize.py).
- **Statistics (composer v6)**: [compose/tune.py](../src/music_decoder/compose/tune.py) samples a melody from tables of counts built offline from real tunes ([scripts/build_tune_stats.py](../scripts/build_tune_stats.py), §5.3.3). No model is trained or loaded at run time; only the shipped JSON is read.
- **Rule-based**: [tabs/](../src/music_decoder/tabs/), [compose/](../src/music_decoder/compose/), [chords/templates.py](../src/music_decoder/chords/templates.py), [chords/voicings.py](../src/music_decoder/chords/voicings.py).

---

## 3. Public API

The single source of truth is [api.py](../src/music_decoder/api.py); the
shapes it returns are defined in [types.py](../src/music_decoder/types.py).

### 3.1 Functions

```python
def analyze(
    source: str | Path,
    *,
    declared_kind: Literal["solo_guitar", "full_mix"] = "full_mix",
    tuning: Tuning = STANDARD_EADGBE,
    use_separation: bool = True,
    progress: ProgressCallback | None = None,
) -> AnalysisResult: ...


def compose(
    scale: Scale,
    progression: Sequence[ChordSymbol],
    *,
    bars_per_chord: int = 1,
    tempo_bpm: float = 100.0,
    style: Literal["arpeggio", "strum", "fingerstyle"] = "fingerstyle",
    tuning: Tuning = STANDARD_EADGBE,
    seed: int | None = None,
    out_dir: Path,
) -> Composition: ...
```

Notes:

- `analyze()` does not write any artifacts to disk other than the YouTube
  cache that [ingest/youtube.py](../src/music_decoder/ingest/youtube.py)
  maintains.
- `compose.out_dir` is required (the implementation in
  [compose/api.py](../src/music_decoder/compose/api.py) treats it as a
  required keyword argument; the README and [Usage](usage.md) reflect this).

### 3.2 Result types

All in [types.py](../src/music_decoder/types.py). Frozen dataclasses; safe
to share across threads; printable in JSON via the CLI's `_serialize`
helper.

- `Scale(tonic: str, mode: "major"|"minor")` — also has `Scale.parse("C:major")`.
- `ChordSymbol(root: str, quality: ChordQuality)` where `ChordQuality` is one
  of `"maj" | "min" | "maj7" | "min7" | "7" | "dim" | "sus4" | "aug"`. Has
  `ChordSymbol.parse("Cmaj7")` and `to_label() -> "Cmaj7"`.
- `ChordSegment(start_s, end_s, root, quality, confidence)`. The string
  fields `root` / `quality` are the canonical recognizer output (no-chord
  uses `root="N"`, `quality=""`); `.chord` lazily wraps to `ChordSymbol`.
- `KeyEstimate(tonic, mode, profile, correlation, margin)`. `profile` is
  one of `"krumhansl_kessler" | "temperley"`.
- `Note = TranscribedNote(start_s, end_s, pitch, velocity, confidence)`.
- `TabPosition(string, fret)` — `string` is 0-indexed low-to-high; `fret`
  is 0 for open, `-1` to indicate muted (used in `VoicedChord`).
- `TabbedNote(note, position, cost_breakdown)`.
- `Tuning(name, open_pitches: tuple[int, ...])` — open-string MIDI pitches
  low-to-high. Presets in [tabs/tuning.py](../src/music_decoder/tabs/tuning.py).
- `VoicedChord(chord, positions: tuple[TabPosition, ...])` — one position
  per string; `fret = -1` means muted.
- `AnalysisResult(source, audio_path, duration_s, sample_rate_hz, key,
  chord_progression, tab, tempo_bpm, beat_times_s, metadata)`.
- `Composition(midi_path, wav_path, ascii_tab, melody_notes,
  chord_voicings, metadata)`.

`metadata` on both result types includes the loaded hyperparameter-set ID
(`AnalysisResult.metadata["hyperparameter_set"]`). `Composition.metadata`
also pins `scale`, `progression`, `bars_per_chord`, `tempo_bpm`, `style`,
`seed`, `tuning`.

### 3.3 Errors

Hierarchy lives in [errors.py](../src/music_decoder/errors.py):

- `MusicDecoderError` — base.
  - `IngestError` → `YouTubeError`, `CorruptAudioError`, `SilentAudioError`, `ClipTooShortError`.
  - `SeparationError`, `TranscriptionError`, `ChordRecognitionError`,
    `TabAssignmentError`, `KeyDetectionError`, `BeatTrackingError`,
    `SynthesisError`.
  - `CompositionError` → `InvalidScaleError`, `InvalidProgressionError`.

The CLI converts every `MusicDecoderError` to `click.ClickException` (see
[cli/main.py](../src/music_decoder/cli/main.py)). The Streamlit UI catches
at the top of each tab handler and renders `st.error(...)`.

---

## 4. Data flow: `analyze()`

End-to-end pipeline (orchestrated in [api.py](../src/music_decoder/api.py)):

```text
source: str | Path
  │
  ▼
ingest.load                    [ingest/__init__.py]
  │   YouTube URL → yt_dlp + ffmpeg → cache file
  │   Local path  → ffmpeg → mono float32 @ 22050 Hz
  ▼
LoadedAudio (samples, sr, duration_s, sha256, source)
  │
  ▼  (skipped if declared_kind="solo_guitar" or use_separation=False)
separation.run_separation      [separation/demucs.py]
  │   Demucs htdemucs_6s, returns the "guitar" stem
  │   On any error, logs + falls through to original samples
  ▼
samples, sr (possibly Demucs-isolated)
  │
  ├─► dsp.track_beats          [dsp/__init__.py] → BeatGrid (madmom RNN+DBN; librosa fallback)
  │
  ├─► dsp.compute_chroma       [dsp/chroma.py]  →  (12, T) chroma matrix
  │
  ├─► chords.recognize_chords  [chords/__init__.py]
  │       madmom deep-chroma (default) or template_hmm backend
  │       → tuple[ChordSegment, ...]
  │
  ├─► key.estimate_key         [key/__init__.py]
  │       fusion of KK + Temperley profiles (chroma), madmom CNN (audio)
  │       and the chord progression → KeyEstimate
  │
  └─► transcription.transcribe [transcription/__init__.py]
          basic-pitch CoreML/ONNX/TF model on the same samples
          → tuple[Note, ...]
              │
              ▼
          tabs.assign_tabs     [tabs/__init__.py]
              A* fret search with weighted transition cost
              → tuple[TabbedNote, ...]
  │
  ▼
AnalysisResult
```

Between stages, samples and sr are passed by reference (no copies). The
orchestrator function is intentionally short — fewer than 100 lines — so
you can read it top to bottom in one sitting.

### 4.1 Ingest

[ingest/__init__.py](../src/music_decoder/ingest/__init__.py) `.load(source)`
detects YouTube URLs via the regex
`^https?://(?:www\.)?(?:youtube\.com/watch\?v=|youtu\.be/)([\w-]{11})` and
dispatches:

- **YouTube path**: [youtube.py](../src/music_decoder/ingest/youtube.py)
  reads `<data_dir>/yt_cache/<video_id>.wav` if present; otherwise calls
  yt-dlp's Python API with `format="bestaudio/best"` and an
  `FFmpegExtractAudio` post-processor (`preferredcodec="wav"`,
  `preferredquality="0"`). On a yt-dlp `DownloadError` it raises
  [`YouTubeError`](../src/music_decoder/errors.py).
- **Local path**: [audio_file.py](../src/music_decoder/ingest/audio_file.py)
  invokes ffmpeg via [ffmpeg.py](../src/music_decoder/ingest/ffmpeg.py)
  (`-ac 1 -ar <SR> -acodec pcm_s16le`) into a temp WAV, reads it, and
  validates: `np.isfinite` (NaN/Inf check), `duration ≥ 1.0 s`,
  `RMS ≥ 1e-4`. The file is hashed (SHA-256, 1 MiB chunks) for caching
  invariants.

The default sample rate is `SR_STANDARD = 22050`. The high-resolution path
(`SR_HIGH = 44100`) exists in `audio_file.py` but the public API does not
expose it in v2.

### 4.2 Separation

[separation/run_separation()](../src/music_decoder/separation/__init__.py)
runs Demucs `htdemucs_6s` (a 6-stem model: drums, bass, other, vocals,
piano, guitar). Internally it:

1. Loads `demucs.pretrained.get_model("htdemucs_6s")` and moves it to CUDA
   if available.
2. Resamples to the model's native rate, fakes stereo by repeating the
   mono input, and calls `demucs.apply.apply_model` with `split=True,
   overlap=0.25`.
3. Picks the index of `"guitar"` in `model.sources` and returns the mean
   of its two channels, resampled back to the input sample rate and
   trimmed to the original sample count.

Any backend exception is wrapped as `SeparationError`; the `analyze()`
orchestrator catches it and falls back to the original samples
(annotated in [api.py](../src/music_decoder/api.py)).

Separation is skipped entirely when `declared_kind="solo_guitar"` or
`use_separation=False`.

### 4.3 Beat tracking

The adapter [dsp/track_beats()](../src/music_decoder/dsp/__init__.py)
picks a backend from `beat_tracking.backend` in
[`config/hyperparameters.yaml`](../config/hyperparameters.yaml):

- **`madmom`** — [dsp/beats_madmom.py](../src/music_decoder/dsp/beats_madmom.py)
  runs madmom's `RNNDownBeatProcessor` + `DBNDownBeatTrackingProcessor`
  (Böck, Krebs & Widmer, ISMIR 2016) with `beats_per_bar=[3, 4]`, so it
  returns real downbeats and a 3/4-vs-4/4 decision (`ts_assumed=False`).
  Tempo is `60 / median(inter-beat interval)`. madmom 0.16.1's DBN calls
  `np.asarray` on ragged data, which NumPy ≥ 1.24 rejects;
  [chords/madmom_compat.py](../src/music_decoder/chords/madmom_compat.py)
  `patch_downbeats_numpy()` scopes a ragged-tolerant `asarray` to that one
  madmom module. If madmom raises or finds fewer than 4 beats the adapter
  falls back to librosa.
- **`librosa`** — [dsp/beats.py](../src/music_decoder/dsp/beats.py) wraps
  `librosa.beat.beat_track` with `start_bpm=120, tightness=100`. Downbeats
  are a crude `beats[::4]`, 4/4 with `ts_assumed=True`.

If the input is essentially silent (`RMS < 1e-5`) the librosa path returns
an empty BeatGrid rather than letting librosa raise.

The richer time-signature inference in
[dsp/time_signature.py](../src/music_decoder/dsp/time_signature.py) (a
beat-strength autocorrelation peak picker over the candidate set
`(3, 4, 6, 5, 7)`) is not currently wired into the public pipeline.

### 4.4 Chroma

[dsp/chroma.py](../src/music_decoder/dsp/chroma.py)
`compute_chroma_with_hpss(samples, sr, hpss_margin)`:

1. `librosa.effects.hpss(samples, margin=hpss_margin)` to keep the
   harmonic component only (drums removed).
2. `librosa.feature.chroma_cqt` on the harmonic signal — CQT-based chroma
   is more robust to inharmonicity than STFT chroma.
3. Per-frame max normalization to bring each column into `[0, 1]`.

Returns shape `(12, T)`. The public adapter in
[dsp/__init__.py](../src/music_decoder/dsp/__init__.py) hard-codes
`hpss_margin=8.0`.

### 4.5 Key detection

[key/](../src/music_decoder/key/) implements Krumhansl-Schmuckler-style key
finding.

`compute_chroma_with_hpss` produces a `(12, T)` matrix; the public adapter
reduces it to a 12-dim pitch-class distribution via `chroma.mean(axis=1)`.

[key/ks.py](../src/music_decoder/key/ks.py) `correlate_against_profiles`
takes the 12-dim PCD and a profile (`krumhansl_kessler` or `temperley`,
each with major + minor variants from
[key/profiles.py](../src/music_decoder/key/profiles.py)). For every tonic
`i ∈ [0..11]` and every mode it computes Pearson correlation against the
PCD and returns the 24 candidates ranked by correlation. Each candidate
includes a `margin = best_corr - second_corr`.

[key/global_estimator.py](../src/music_decoder/key/global_estimator.py)
runs `top_k=3` for both profiles and produces a consensus:

- If both profiles' top picks agree on `(tonic, mode)`, that pair is the
  consensus. Confidence = `clip((kk_margin + temp_margin) / 2 + 0.5, 0, 1)`.
- Otherwise consensus is `None` and confidence is half that.

The public adapter [key/estimate_key()](../src/music_decoder/key/__init__.py)
`estimate_key(chroma, *, samples=None, sr=None, chords=None)` first checks
`key_detection.backend` (v3 default: `fusion`).

With **`fusion`** ([key/fusion.py](../src/music_decoder/key/fusion.py)) it
scores all 24 keys with up to four independent cues, z-normalizes each and
sums them: Krumhansl-Kessler and Temperley correlations with the mean
chroma, madmom's CNN key probabilities (when audio is given), and a
duration-weighted diatonic fit of the recognized chord progression (when
chords are given — which is why `analyze()` now runs chord recognition
before key detection). The cues fail differently (profiles confuse relative
keys, the CNN fifths, chord fits modes), so the sum beats every single cue:
GuitarSet dev 0.685 MIREX-weighted vs 0.560 for v2's profile consensus.
Unavailable or flat cues are skipped; if none is usable the profile path
below runs. The result has `profile="fusion"`, `correlation` = the
winner's mean z-score, `margin` = its lead over the runner-up per cue.

With `cnn` (and raw samples supplied, as
`analyze()` does) it runs madmom's `CNNKeyRecognitionProcessor`
(Korzeniowski & Widmer, ISMIR 2018) via
[key/cnn.py](../src/music_decoder/key/cnn.py) and returns a
`KeyEstimate(profile="cnn", correlation=top probability,
margin=top1 − top2)`; any madmom failure falls back to the profile path.
With `profile` it returns the consensus when present; otherwise it falls
back to the `krumhansl_kessler` top-1 estimate. If no estimates were produced at all
(empty chroma), it raises `KeyDetectionError`.

The windowed estimator [key/windowed.py](../src/music_decoder/key/windowed.py)
slides a `segment_length_s` window with `hop_s` step across the chroma
matrix and returns per-segment top-1 KK estimates. The public `analyze()`
only uses the global consensus; nothing in the pipeline calls the windowed
estimator.

### 4.6 Chord recognition

[chords/](../src/music_decoder/chords/) is the most complex DSP module.

`recognize_chords(samples, sr, beat_grid, chroma=None)` (in
[chords/__init__.py](../src/music_decoder/chords/__init__.py)) is the
`analyze()` adapter. It:

1. Uses the `chroma` the caller passes (`analyze()` hands over the matrix
   it already computed); with `chroma=None` it computes chroma at the
   default hop length (`hop_length=512`) using
   `compute_chroma_with_hpss(hpss_margin=8.0)`.
2. Builds a [`ChordDetectionParams`](../src/music_decoder/config/hyperparameters.py)
   with `qualities=QUALITIES` (8 qualities), `hmm_self_transition_prob=0.9`,
   `no_chord_threshold=0.3`, `min_segment_duration_s=0.25`, and a
   `backend` value read at call time from
   [`config/hyperparameters.yaml`](../config/hyperparameters.yaml)
   (defaults to `madmom_deep_chroma`; the dispatcher in
   [chords/api.py](../src/music_decoder/chords/api.py) falls back to
   `template_hmm` when madmom is unimportable).
3. If the supplied `BeatGrid` has fewer than 4 beats (silence, very short
   clips, sustained chords), it swaps in a synthetic uniform 4-beat grid
   spanning the audio so the recognizer can still emit at least one
   segment.
4. Calls `detect_chords(...)` (the dispatcher in
   [chords/api.py](../src/music_decoder/chords/api.py)).
5. As a final safety net, if the backend returns `skipped_reason` and an
   empty segment list, emits a single `("N", "no-chord")` segment over
   the full duration so downstream code never sees zero segments.

#### 4.6.1 Templates

[chords/templates.py](../src/music_decoder/chords/templates.py) defines:

- 12 roots (`ROOTS`, an alias of `types.VALID_TONICS`) × 8 qualities = 96 binary chord templates (length-12 vectors
  with 1.0 at active pitch classes).
- 1 no-chord template (`[1/12] * 12`, uniform).
- `QUALITIES = ("maj", "min", "7", "maj7", "min7", "dim", "sus4", "aug")`.
- `types.CHORD_INTERVALS` (the one table; `templates.py` imports it, and the
  composer's `harmony.CHORD_INTERVALS` is an alias): `maj=(0,4,7)`, `min=(0,3,7)`, `7=(0,4,7,10)`,
  `maj7=(0,4,7,11)`, `min7=(0,3,7,10)`, `dim=(0,3,6)`, `sus4=(0,5,7)`,
  `aug=(0,4,8)`.
- Total state space: **97 states** (96 chord + 1 no-chord) after the
  Phase B-3 vocabulary expansion (4 → 8 qualities).
- Stable `label_index(root, quality) -> int` and round-trip
  `chord_label` / `label_to_root_quality` helpers used by the recognizer
  and by the JAMS-label parser.

#### 4.6.2 template_hmm backend

[chords/backends/template_hmm.py](../src/music_decoder/chords/backends/template_hmm.py)
implements the always-available DSP-only backend.
[chords/recognize.py](../src/music_decoder/chords/recognize.py) provides the
primitives:

1. **Beat-sync chroma** (`beat_sync_chroma`): for each beat-to-beat
   interval, average the chroma columns whose frame index falls inside.
   Returns shape `(12, num_beats - 1)`.
2. **Score** (`score_beats`): cosine similarity between every beat
   column and every of the 97 templates → `(num_beats, 97)`. Beats whose
   chroma is all-zero get a zero row (they can never match).
3. **No-chord override**: in the backend, if `max_per_beat <
   no_chord_threshold` for a beat, that beat's row is wiped and only the
   no-chord state gets `1.0`. This forces silent / weak beats to emit `N`.
4. **Viterbi smoothing** (`viterbi_smooth`): standard log-space Viterbi
   over 97 states with a uniform stay/switch transition. Self-transition
   probability is `params.hmm_self_transition_prob` (the adapter pins
   0.9; the YAML doesn't currently set it). Switch probability is
   `(1 - p_self) / 96`. The implementation tracks a single
   "best-of-others" candidate for efficiency, with a fallback for the
   pathological case where the best-of-others happens to be `j` itself.
5. **Segment merge** (`merge_segments`): collapses runs of the same
   state into `ChordSegment` records, drops segments shorter than
   `min_segment_duration_s` by absorbing them into the predecessor, and
   re-coalesces newly-adjacent same-state runs. Confidence is the mean
   of per-beat scores for the chosen state across the segment.

#### 4.6.3 madmom backend

[chords/backends/madmom_deep_chroma.py](../src/music_decoder/chords/backends/madmom_deep_chroma.py)
wraps madmom's `DeepChromaProcessor` + `DeepChromaChordRecognitionProcessor`.
This pre-trained CNN-based pipeline operates directly on the audio file
(not on our pre-computed chroma) and emits `(start_s, end_s, jams_label)`
triples.

- The backend lazily imports madmom on first use. It first calls into
  [chords/madmom_compat.py](../src/music_decoder/chords/madmom_compat.py),
  which patches `collections.MutableSequence` (and friends) plus the
  removed numpy aliases `np.float`, `np.int`, `np.bool`. madmom 0.16.1
  predates Python 3.10 / NumPy 1.20 and these shims are required.
- JAMS labels go through
  [chords/labels.py](../src/music_decoder/chords/labels.py)
  `parse_jams_chord_label`. The `_QUALITY_MAP` does conservative
  downgrades (`min9 → min7`, `13 → 7`, `dim7 → dim`, `+ → aug`,
  `sus2 → sus4`). Unsupported qualities (e.g. `5`, `alt`) return `None`
  and are silently dropped.
- `MadmomCNNBackend` (same file) swaps the feature extractor for madmom's
  fully-convolutional `CNNChordFeatureProcessor` + `CRFChordRecognitionProcessor`
  (Korzeniowski & Widmer, MLSP 2016); selected with `"madmom_cnn"`.
- The dispatcher [chords/api.py](../src/music_decoder/chords/api.py)
  selects backends based on `params.backend`. Choosing
  `"madmom_deep_chroma"` or `"madmom_cnn"` falls back to `template_hmm` if
  madmom can't be imported **or** if the madmom backend returns no segments
  at runtime (init/inference failure) — previously such a failure turned
  the whole song into a single `N`. Choosing anything else uses
  `template_hmm`. The public
  `analyze()` adapter materializes a temporary WAV from its in-memory
  samples (via [dsp/tempwav.py](../src/music_decoder/dsp/tempwav.py)
  `temp_wav`, shared with the key and beat madmom paths) when a madmom
  backend is requested so the file-based madmom pipeline has something to
  read.

### 4.7 Transcription

[transcription/transcribe()](../src/music_decoder/transcription/__init__.py)
wraps Spotify's basic-pitch model in two steps:

1. **Inference** —
   [basic_pitch_wrapper.run_model()](../src/music_decoder/transcription/basic_pitch_wrapper.py)
   writes the samples to a temp WAV and runs the network once, preferring
   a CoreML or ONNX variant of `ICASSP_2022_MODEL_PATH` (avoids TF version
   issues on macOS). It returns basic-pitch's raw `note` / `onset` /
   `contour` posteriorgrams.
2. **Decoding** — `decode_model_output()` turns the posteriorgrams into
   notes with `basic_pitch.note_creation.model_output_to_notes`, using
   every parameter from the `basic_pitch` section of
   [`config/hyperparameters.yaml`](../config/hyperparameters.yaml):
   `onset_threshold`, `frame_threshold`, `minimum_note_length_ms`,
   `minimum_frequency_hz`, `maximum_frequency_hz`, `melodia_trick`
   (`resolve_params()`; warns when the bounds look non-guitar but still
   respects them; falls back to basic-pitch's defaults with 65–2093 Hz
   bounds if the YAML can't be loaded). Notes come back sorted by
   `(onset, pitch)`.

Splitting the two lets the benchmark cache network outputs and re-decode
them during threshold sweeps (§11.5). When `post_processing.enabled` is
true, decoding then applies
[post_processing.py](../src/music_decoder/transcription/post_processing.py)
`merge_same_pitch(gap_s=same_pitch_merge_gap_s)` and
`drop_short_notes(min_duration_s=min_note_duration_s)`. The legacy
`transcribe_basic_pitch()` (writes raw MIDI to an output directory) is kept
for callers that want MIDI files.

### 4.8 Tab assignment

[tabs/assign_tabs()](../src/music_decoder/tabs/__init__.py) is the public
adapter. It calls
[tabs/assigner.py](../src/music_decoder/tabs/assigner.py) `assign_tab`
with the weights and `max_fret` from `tab_assignment` in
[`config/hyperparameters.yaml`](../config/hyperparameters.yaml) (explicit
`weights=` / `max_fret=` arguments override them). The code fallback, used
only when the YAML can't be loaded, is:

```python
{"w_move": 0.5, "w_string": 0.15, "w_span": 0.5,
 "w_high": 1.6, "w_open": 0.05, "w_chord_intra": 0.3}
```

and `max_fret=22`.

#### 4.8.1 Grouping into chord states

Notes no string can play in the current tuning are dropped first, one by
one, with reason `out_of_range_for_tuning` — so a single sub-range artifact
can't make an otherwise playable chord unsatisfiable.

`_group_simultaneous` then groups notes **by onset proximity**: a note
joins the current group when its onset is within 50 ms
(`_CHORD_ONSET_WINDOW_S`) of the group's first onset, which covers strums.
A note struck while an earlier one is still ringing starts a new group. (v2
grouped by interval overlap, which fused re-attacks of the same pitch into
one unsatisfiable "chord"; GuitarSet dev string accuracy 0.584 → 0.614 on
ground-truth notes, 0.550 → 0.587 end-to-end.)

Chords with > 6 notes are clamped to the 6 highest-confidence notes; the
overflow is dropped with reason `chord_too_dense_capped_to_6`.

#### 4.8.2 Candidate generation

[tabs/candidates.py](../src/music_decoder/tabs/candidates.py):

- `note_candidates(pitch, tuning, max_fret)`: every `(string, fret)` pair
  for which `tuning.open_pitches[string] + fret == pitch` and
  `0 ≤ fret ≤ max_fret`.
- `chord_combinations(pitches, tuning, max_fret)`: cartesian product of
  per-pitch candidates, filtered to (a) no two notes on the same string
  and (b) `max(fretted) - min(fretted) ≤ 5` (the constant
  `_MAX_CHORD_SPAN`). Returns the surviving combinations.

A note with no candidates is dropped with reason
`out_of_range_for_tuning`. A chord with no satisfiable combination is
dropped with reason `unsatisfiable_chord`.

#### 4.8.3 A* search

[tabs/astar.py](../src/music_decoder/tabs/astar.py) treats the sequence
of groups as a layered graph: nodes are `(group_index, candidate_index,
recent_anchor_frets)`. The hand-anchor history holds the last
`hand_anchor_window` (default 2) representative frets so that each
candidate's "stretch" cost is computed against a rolling median of the
hand position.

The cost between successive states (in
[tabs/cost.py](../src/music_decoder/tabs/cost.py)
`transition_cost(prev, curr, weights, hand_anchor)`):

```text
move        = w_move   * |curr.fret - prev.fret|
string_jump = w_string * |curr.string - prev.string|
span        = w_span   * max(0, curr.fret - hand_anchor) ** 1.5
high_fret   = w_high   * max(0, curr.fret - 12) ** 1.2
open_bonus  = w_open   * (-1.0 if curr.fret == 0 else 0.0)
total       = move + string_jump + span + high_fret + open_bonus
```

Hand movement is symmetric (v2 charged only upward moves, so sliding down
the neck was free). The "representative" fret of a chord state is the
lowest *fretted* (non-zero) fret among its members — open strings don't
pin the fretting hand — or 0 if every member is open. Both changes were
chosen by measurement on GuitarSet (§11.5); a variant that made open
strings movement-free was measured and rejected. Per-state extras:

- `chord_collides`: two notes on the same string → cost `inf` (filtered).
- `chord_span_penalty`: `(span - 4) ** 1.5` once the fretted span exceeds
  4. Multiplied by `w_chord_intra` (0.6) and added to the state cost.

The heuristic in [tabs/heuristic.py](../src/music_decoder/tabs/heuristic.py)
`remaining_high_fret_penalty` is admissible: for each remaining group it
takes the minimum fret across all candidates and applies only the
`high_fret` term. Since every term in the actual transition cost is
non-negative and the high-fret term is only raised by going higher (not
lower), the lower bound is safe.

The search uses `heapq` priority queue, expanding the `(group, candidate)`
state with the lowest `g + h`. It terminates when popping a state with
`group_index = n - 1`. If the heap empties without reaching the last
layer, every note in every group is dropped with reason `no_valid_path`.

#### 4.8.4 Tunings

[tabs/tuning.py](../src/music_decoder/tabs/tuning.py) re-exports
`Tuning` from [types.py](../src/music_decoder/types.py) and defines the
preset table:

- `STANDARD_EADGBE`: `(40, 45, 50, 55, 59, 64)` (E2 A2 D3 G3 B3 E4).
- `DROP_D`: `(38, 45, 50, 55, 59, 64)` (low E → D).
- `EB_HALF_STEP_DOWN`: `(39, 44, 49, 54, 58, 63)`.
- `D_STANDARD`: `(38, 43, 48, 53, 57, 62)`.
- `DROP_C`: `(36, 43, 48, 53, 57, 62)`.
- `DADGAD`: `(38, 45, 50, 55, 57, 62)`.

`get_preset(name)` returns by string key (used by the CLI and Streamlit).

#### 4.8.5 Tab rendering

[tabs/render.py](../src/music_decoder/tabs/render.py):

- `render_ascii_tab(notes, num_strings=6, columns=64)`: produces a
  6-line ASCII tab with E/A/D/G/B/e labels. Notes are placed at column
  `int((start_s / end_time) * (columns - 4))`. Multi-digit fret numbers
  occupy multiple columns.
- `render_svg_fretboard(notes, num_strings=6, max_fret=12)`: emits raw
  SVG with horizontal strings and vertical fret bars; markers are
  colored by confidence (green ≥ 0.8, gold ≥ 0.5, red < 0.5). Used by
  the Streamlit UI.

Both accept `num_strings` (v2) and `n_strings` (legacy) for backward
compatibility.

---

## 5. Data flow: `compose()`

Implemented in [compose/api.py](../src/music_decoder/compose/api.py). All the
musical work happens in the pure `arrange()`, which reads no files or
configuration. `compose()` adds only file I/O:

```text
(scale, progression, style, tempo, bars_per_chord, seed, tuning)
  │
  ▼
arrange(...)                                   # pure: no files, no YAML
  │ _validated_piece(scale, progression, bars_per_chord, tempo_bpm) → Piece
  │   mode ∈ {major, minor}; progression non-empty; bars_per_chord ≥ 1.
  │   Otherwise raises InvalidScaleError / InvalidProgressionError.
  │   A Piece (compose/model.py) exists only after these checks pass.
  │ compose.voicings.voicings_for(chord, tuning)[0] for each chord
  │
  │ strum / arpeggio:
  │   _melody_floor(voicing) for each chord   # keep the tune above the third/seventh
  │   compose.melody.generate_melody(..., chord_floors=...)
  │   accompany(voicings, melody, ...)         # melody-aware accompaniment
  │   _melody_tab(melody, tuning)              # A* with pinned weights + fallback
  │
  │ fingerstyle (one playable part, §5.3.1; v5 §5.3.2; the engines §5.3.4):
  │   engine = engines.engine(melody_engine)   # the registry; created on first use
  │   _melody_request(piece, tuning, prior)    # once per compose:
  │     choose_bar_shapes(...)                 #   one shape per bar (Viterbi)
  │     hand_shape(shape, tuning) per bar      #   what the held shape can reach
  │     → (MelodyRequest(piece, allowed, center, pitch_prior), hands)
  │                                            #   hands: _Hands, each bar's shape and hand
  │   engine.check(request)                    # e.g. the 8-bar engines refuse other lengths
  │   engine.write(request, candidate_seeds(seed, N))   # one melody per candidate:
  │     "tune" (default):  generate_tune(...)            # §5.3.3, statistics of real tunes
  │     "rules" (v5):      generate_melody(..., phrase_shaping=True)
  │     "imitation" | "diffusion" | "rhythm-pitch"       # §5.3.4, 8 bars, in the copy guard
  │   for each melody, _arrange_around(piece, tuning, hands, melody):
  │     arrange_fingerstyle(...)               # melody tab + accompaniment tab, bar by bar
  │     repair_identity(...)                   # re-voice bars that still miss a tone
  │     shape_dynamics(...); let_ring(...)     # velocities and lengths (still on the grid)
  │   score_arrangement(..., melody_engine=)   # the symbolic score of each candidate
  │ keep the best candidate (ties: the lowest k)
  ▼
Arrangement(melody, voicings, accompaniment, melody_tab,
            accompaniment_tab, identity_misses, final_fallback,
            bar_voicings, candidates, chosen_candidate, score)
  │
  ▼
work = out_dir / f"{ts}-{payload_hash}"        # per-call directory
  │   payload_hash = sha1(scale|progression|tempo|style|seed)[:8]
  ▼
compose.arrangement.build_midi(..., accompaniment=)  → composition.mid  (manifest.MIDI_NAME; the manifest is manifest.MANIFEST_NAME, composition.json)
  │
  ▼
synth.render_wav(...)                          → composition.wav
  │
  ▼
compose.tabtext.render_composition_tab(...)    → ASCII string  (strum, arpeggio)
compose.tabtext.render_fingerstyle_tab(...)    → ASCII string  (fingerstyle)
  │
  ▼
Composition(midi_path, wav_path, ascii_tab, melody_notes, chord_voicings, metadata)
```

The `Arrangement` fields below are filled for fingerstyle only (they keep
their defaults for strum and arpeggio, so those results are unchanged).
Composer v4: `accompaniment_tab` is the accompaniment as `TabbedNote`s (the
`accompaniment` field is exactly its notes), `identity_misses` lists the bars
whose accompaniment alone lacks an essential tone, and `final_fallback` says
the final chord could not be re-voiced under the held final note. Composer v5
adds `bar_voicings` (one `VoicedChord` per bar; `voicings` stays one per
chord, its first bar's shape, so `Composition.chord_voicings` keeps its
type), `candidates` (how many fingerstyle pieces were arranged), `chosen_candidate`
(the index k of the one kept) and `score` (its symbolic score, `None` for
strum and arpeggio, which arrange a single candidate). `accompany()`
raises `ValueError` for `style="fingerstyle"`, because that accompaniment
depends on its own melody; call `arrange()`. `build_midi(accompaniment=...)`
writes the accompaniment notes it is given instead of generating the pattern
for `style`, and `compose()` passes `arrangement.accompaniment` for
fingerstyle (fingerstyle without it raises).

Composer v6 adds a `melody_engine` parameter to `compose_with_options()`
(default `"tune"`, which is what `compose()` uses), `arrange()` and
`arrange_candidates()` (default `"rules"`, so direct callers and the tests
written for v5 are unchanged), and `metadata["melody_engine"]` records the
engine that made the melody. Its values are the `MelodyEngine` literal of
`compose/model.py`: `"tune"`, `"rules"` and the experimental `"imitation"`,
`"diffusion"` and `"rhythm-pitch"` (§5.3.4). Strum and arpeggio always use
`generate_melody` (the `compose_with_options` call resets the engine to
`"rules"` for them). Any other value raises `ValueError`.

`compose_with_options()` is orchestration over small steps in `compose/api.py`:
`_resolve_options()` (validates the arguments and applies the defaults and the
fingerstyle-only normalisation once, into a frozen `_Options`),
`_ranked_candidates()` (or `_rank_by_audio()` with `--rank-audio`),
`_take_folder()`, `_render_wav()`, `_ascii_tab()` and `_metadata()`. The
`api.py` melody-engine and melody-pick checks run once per call, in
`_resolve_options()`; `scoring.validate_pick` also runs inside
`score_arrangement`, so once per scored candidate. `compose/api.py`
(`_validate_pick`) and `compose/scoring.py` (`validate_pick`, the scoring
side's own check) each keep their own error wording, because the CLI prints
the `api.py` message. The tests pin `scoring.py`'s wording exactly and
`api.py`'s only loosely (they match on the parameter name).

`compose()` is fully synchronous. Determinism: the randomness is
`numpy.random.default_rng(seed)` inside the melody generator (every
engine), which drives both the rhythm plan and the pitch choices (v5 fingerstyle draws the seed of
candidate k from `candidate_seeds(seed, N)`, which does not depend on
`PYTHONHASHSEED`; the optional models add their own seeded CPU RNG, §5.3.2),
so the same seed and options give the same music.
`metadata["composer_version"]` (currently `8`) is bumped whenever the
composer changes what a given seed produces. Versions 4, 5, 6, 7 and 8 change only
`style="fingerstyle"` (§5.3.1, §5.3.2, §5.3.3); strum and arpeggio output is
unchanged from version 3 for the same inputs
(`tests/unit/test_compose_frozen.py`). In version 5 the seed names the best of
N pieces, so the same seed gives a different fingerstyle piece than in
version 4. In version 6 the default tune engine writes the melody, so a seed
gives a different fingerstyle melody than in version 5;
`melody_engine="rules"` reproduces the version 5 melody note for note,
except with `--rank-audio`: version 7 puts the audio re-rank on fixed scales
(`aesthetics.AUDIO_SCALE`, and `SYMBOLIC_SCALE_RULES` for the rules engine),
so the candidate it keeps can differ from version 5's per-shortlist min-max.
Version 7 also scores the last bars of a tune pass that is not a whole number
of 8-bar windows, which changes only the tune engine. Version 8 makes the
phrase pick the tune engine's default (`melody_pick="phrase"`, 200
candidates, ranked by the phrase model in `compose/phrase_model.py`; see
`docs/usage.md`, "The phrase model"); `melody_pick="bands"` reproduces
version 7's choice. Seeds from before version 2
(the uniform quarter-note generator) give different melodies now, and so do
version-2 seeds: version 3 changed the chord shapes in every tuning and the
melody's leap rules. The melody
tab's A\* weights are pinned in `compose/api.py` (`COMPOSE_TAB_WEIGHTS`), so
editing `config/hyperparameters.yaml` or setting
`MUSIC_DECODER_HYPERPARAMETERS` changes `analyze()` but never compose
output. The output directory layout is content-addressed (`{timestamp}-{first
8 hex of payload SHA-1}`), so callers can keep several takes side by side.

### 5.1 Voicings

[compose/voicings.py](../src/music_decoder/compose/voicings.py):

1. Look up the canonical EADGBE voicing in
   [chords/voicings.py](../src/music_decoder/chords/voicings.py) — a
   hand-curated table of 96 entries (12 roots × 8 qualities) plus `N`.
   Each entry is a 6-tuple `(E, A, D, G, B, e)` with `-1` = muted, `0` = open,
   positive ints = fret numbers.
   Every entry is **faithful** (at least three sounding strings, no tone
   outside the chord, the root as the lowest sounding note, every chord
   tone present except that a four-note chord may omit its fifth) and
   **playable** (rules in step 3). `test_every_library_shape_is_faithful_and_playable`
   audits the table. Chord tones come from `harmony.chord_pcs`, the single
   source shared with the melody.
2. **Retune** to the requested tuning by `_retune` (EADGBE returns the
   library shape unchanged):
   - Each fretted string moves so it sounds the same pitch:
     `new_fret = canonical_fret + (eadgbe_open_pitch - target_open_pitch)`.
     If a fret would go below 0 (a custom tuning above standard), the
     retune fails and the shape search takes over.
   - **Un-mute rule**, in two passes. First every muted string whose open
     note is the root is un-muted. Then every remaining muted string whose
     open note is a chord tone is un-muted if it sounds above the lowest
     pitch after the first pass. An added open string therefore never puts
     a non-root tone in the bass (Bm in Drop D keeps the low D2 muted),
     and in Drop D a D chord gains its low D2 and then the A2 above it,
     `0-0-0-2-3-2`, keeping the open D–A–D drone.
3. **Playability gate** `_is_playable`: at least one sounding string,
   every fret ≤ 22, a **fretted span** (frets > 0; open strings need no
   finger) of at most `MAX_FRETTED_SPAN = 3`, and **at most
   `MAX_FINGERS = 4` fretting fingers** by `fingers_needed`. That uses a
   straight-barre model: at each fret, every maximal run of adjacent
   strings fretted at that fret or higher costs one finger if it holds a
   note at exactly that fret, and a barre never crosses an open or muted
   string. So `x32310` needs 4 fingers and `0-7-6-7-5-4` needs 5.
4. **Faithfulness gate** `shape_faults(frets, tuning, chord)` returns the
   defects of step 1 (`"too few strings"`, `"foreign tone"`,
   `"root not in bass"`, `"missing tone"`); empty means faithful. The
   retuned shape is used only if it is playable **and** faithful.
5. **Shape search** `search_voicing(chord, tuning)` (cached per chord and
   tuning) when the retuned shape fails a gate. For each base fret 0–9 the
   hand covers the open strings plus frets `base … base+3`. The root is the
   bass on one of the three lowest strings, strings below it are muted, and
   every string from the bass up to the highest sounding one plays a chord
   tone (at least 4 sounding strings, no muted string in between). A shape
   must pass both gates. The smallest key wins: (omitted chord tones,
   lowest fretted fret, minus the number of sounding strings, the fret
   tuple), so the choice is deterministic. In the six preset tunings, 29
   of the 576 chord × tuning voicings come from the search (19 of them in
   DADGAD); the rest are the retuned library shape.
6. **Last-resort fallback.** If the search finds nothing (only possible
   with an exotic custom `Tuning`, such as six strings all tuned to C2),
   play v2's root fallback: the root pitch class on every string that
   reaches it at frets 0–12. It never raises where version 2 did not. A
   chord missing from the library still raises `InvalidProgressionError`.

`voicings_for` returns one element, the shape the composer plays.

### 5.2 Melody generator

[compose/melody.py](../src/music_decoder/compose/melody.py)
`generate_melody` builds the list of `Note` for the whole progression in two
layers. The pitch-class helpers it uses (scale, chord tones, essential tones,
chord scale) live in [compose/harmony.py](../src/music_decoder/compose/harmony.py).

**Rhythm and phrases**, from [compose/rhythm.py](../src/music_decoder/compose/rhythm.py):

1. `phrase_layout(n_bars)` fixes the phrase structure from the bar count
   alone. The piece is cut into 4-bar phrases. A remainder of 2 or 3 bars
   becomes a shorter last phrase, and a remainder of 1 turns the last 4 into
   3 + 2. The layout also gives each phrase's cadence bar and the motif
   *echo pairs*: bar 3 echoes bar 1 in a 4-bar antecedent, and a consequent
   phrase echoes the antecedent bar for bar. The metrics read the same
   layout.
2. `plan_bars(n_bars, rng)` gives every bar a rhythm (eighth-note values that
   sum to 8) from `BODY_RHYTHMS` (11 one-bar templates: quarters, eighth
   pairs, dotted figures, half notes). An echoing bar reuses its source bar's
   rhythm. Every phrase ends on a `CADENCE_RHYTHMS` bar (last note ≥ a half
   note).

**Pitches**, chosen one note at a time:

1. **Chord-scale pool.** `chord_scale_pcs(scale, chord)` spells the chord
   as a stack of thirds over the scale (root, third, fifth, seventh; a sus4
   has a fourth in place of the third). Each out-of-scale chord tone then
   replaces the scale degree it occupies. An out-of-scale root takes the
   spelling that alters the fewest semitones, with ties going to the
   flat-side spelling. Examples:
   - E7 in A minor gives A harmonic minor (G→G#).
   - D7 in C major replaces F with F# and keeps G.
   - B7 in C major replaces D and F with D# and F# and keeps G, the third of
     the Em it resolves to.
   - A major in C replaces C with C#.

   Every other degree is kept. Over diatonic chords the pool is just the
   scale. The spelling is a heuristic for chromatic chords without a clear
   function, not a claim of a uniquely correct scale.
2. **Register.** Candidates are the pool's pitches in
   `[pitch_low=62, pitch_high=79]` (D4–G5). Over each chord they are also
   kept at or above `chord_floors[i]`, a minor third above the voicing's
   highest identity tone (for an open D chord, F#4 + 3 = A4). The floor
   yields to musical necessity: it is dropped for a bar if it would leave
   fewer than 5 candidates, no pitch within an octave of the previous note,
   or, in the last bar, no reachable cadence note.

   **Repair order.** Each bar is planned once, deterministically, before
   its notes are sampled (`_plan_bar`). The options are the floored
   candidates, then the unfloored ones if they differ. The first option
   that can be **entered** smoothly from the previous note wins. A *smooth*
   move is at most a fifth (`rules.FIFTH = 7`) and not a tritone. If no
   option works, the bar keeps the floored candidates without constraints
   and the ladder (step 5) covers each note.
3. **Final target.** In the last bar the final note is fixed in advance: the
   tonic if the final chord contains it, otherwise the chord root, nearest
   the previous pitch. That is always within an octave, because the window
   spans more than an octave and the floor yields when needed. Every note of
   the bar must also stay within an octave of the target, so no move,
   including the forced final one, exceeds 12 semitones.

   **Feasibility sets.** The last bar and, when the last bar has only one
   note, the bar before it (the *approach bar*) are **constrained**.
   `feasible_sets(candidates, n_free, goal)` (in
   [compose/rules.py](../src/music_decoder/compose/rules.py), shared with the
   tune engine) works backward over the bar's
   free slots and gives, per slot, the pitches from which the goal can
   still be reached by smooth moves. In the last bar the goal is the
   target. In the approach bar it is the final chord's cadence pitches,
   kept at or above the final chord's floor unless none remain. The repair
   order tries the cadence pitches nearest the previous note first (so
   version 2's target wins whenever the bar can be entered from it), then
   farther ones, then the unfloored option.
4. **Score** each candidate with `score_pitch` (weights are module constants):
   - interval size (steps preferred; repeats, wide leaps and the tritone
     penalised; more than an octave excluded)
   - a **step bonus** (`CHORD_CHANGE_STEP_BONUS = 1.0`) for a move of 1–2
     semitones into a new chord, so chord changes favour stepwise motion
   - chord fit by metric weight (chord tones strongly preferred on beats 1
     and 3 and on long notes; quarter-or-longer notes a semitone off a chord
     tone discouraged)
   - leap recovery (an opposite-direction step after a leap of a fourth or
     more)
   - **leading-tone resolution** (the leading tone steps up to the tonic
     when the harmony moves to a tonic-containing chord)
   - motif echo (same direction and size as the echoed bar's interval)
   - register gravity toward `tessitura_center=70`
   - a pull toward the final target in the last bar
   - a penalty on non-chord tones that end a phrase
5. **Admissibility, then sample.** `admissible(candidate, ctx)` applies
   four hard rules:
   - **R1** no tritone, minor or major seventh (`FORBIDDEN_INTERVALS =
     {6, 10, 11}`) and no move over an octave
   - **R2** after a leap larger than a fifth, the next note steps 1–2
     semitones the opposite way
   - **R3** a leap larger than a fifth is allowed only as an arpeggiation
     inside one chord: not at a chord change, not in the last bar or the
     approach bar, both notes chord tones, approached by a step or a repeat, and with a
     recovery pitch among the next note's candidates in the same bar. So
     every chord change moves by at most a fifth.
   - **R4** in a constrained bar, the candidate is in its slot's
     feasibility set

   `ranked_scores` then applies a **ladder**: level 0 keeps the admissible
   candidates; if none is left, level 1 keeps only R1 and R2; level 2 is
   the plain score. The lowest level with any finite score is used. Only
   level 2 can emit a forbidden interval, and only with a custom pitch
   window too narrow to avoid one; no evaluation matrix, sweep or sample
   command has needed level 1 or 2. The note is sampled from the softmax
   of those scores with the seeded generator, one draw per note as in
   version 2, so the rhythm plan, and with it the rhythm metrics, is
   identical to version 2 for a given seed.

Velocity: 80 on beat 1, 75 on beat 3, 70 elsewhere, and 80 on the final note.
Each note sounds for 95% of its slot.

`notes_per_bar=N` (an integer) keeps the legacy uniform grid of N equal
notes per bar, still with the scorer and the final-note target. `compose()`
always uses the phrase planner.

### 5.3 Arrangement

[compose/arrangement.py](../src/music_decoder/compose/arrangement.py)
`build_midi` writes a two-track `pretty_midi.PrettyMIDI`:

- **Melody track:** program `25` (Acoustic Steel Guitar), one
  `pretty_midi.Note` per generated `Note`.
- **Accompaniment track:** same program. It is built by
  `_accompaniment_notes(..., melody=melody)` on a straight 4/4 grid:
  - `arpeggio`: 8 eighths per bar. The bass goes on the downbeat, then seven
    notes cycle up and back down the treble strings.
  - `strum`: strokes on eighths 0, 2, 3, 5, 6, 7 ("D · D U · U D U"). Down
    strokes play the voicing low→high with 8 ms between strings. Up strokes
    play the top 3 strings high→low. Each stroke rings until the next one.
  - `fingerstyle`: not generated here. `build_midi` writes the
    `accompaniment=` notes it is given, which `arrange()` builds together
    with the melody (§5.3.1). Without them, `style="fingerstyle"` raises
    `ValueError`.
  - **Final bar (strum and arpeggio):** one down stroke (10 ms per string) that
    rings to the end of the bar.
- **Melody-aware thinning** (`_thin_below`): at each attack, voicing pitches
  that come within a minor third of the lowest melody note sounding over
  that attack are dropped. Two rules override this:
  - The bass is always kept.
  - Each **essential** tone (third, seventh, altered fifth or suspended
    fourth, from `harmony.essential_pcs`) is put back at its lowest voicing
    pitch unless a kept note has it, or the melody note still sounding at
    the end of the attack's window does. A passing melody note earlier in
    the window does not count, because the accompaniment rings on under the
    notes that follow. For the final ringing chord that window is the whole
    bar, so the harmony under the held cadence note is always complete.

  So the accompaniment never drops an identity tone that the chord's shape
  provides. Combined with the melody floors in §5.2, the tune stays on top
  of almost every attack. Where a floor has to yield, a restored identity
  tone can briefly meet a passing melody note; identity takes priority over
  clearance. (Composer version 3 repaired the canonical shapes that were
  imperfect, such as C#dim, which had no G and added A#. Every shape the
  composer plays is now faithful in every tuning, and the musicality tests
  assert S1 and S2 are 0.)

Accompaniment pitches come from `voiced_pitches(voicing, tuning) =
sorted(open_pitches[s] + fret for fretted strings)`, which sits in
[compose/voicings.py](../src/music_decoder/compose/voicings.py) with `voiced`
and `moment_playable`; the pitch of one tab position is
`tabs.tuning.position_pitch`.

### 5.3.1 Fingerstyle: one playable guitar part

For `style="fingerstyle"` the composer builds the whole part as tab, so every
note has one string and fret and the part passes the playability check
(`voicings.moment_playable`, re-exported by `metrics`: one note per string, a fretted span of at most 3
frets, and at most 4 fingers, a barre counting as one) at every moment. The pieces
live in [compose/fingerstyle.py](../src/music_decoder/compose/fingerstyle.py),
whose timing helpers (`EPS_S`, `sounding_at`, `bar_index`, `thumb_notes`) the
other composer modules import rather than copy:

- **`hand_shape(voicing, tuning)` → `HandShape`.** The shape is the first
  `voicings_for` shape, held for the whole chord. Its lowest sounding string
  is the thumb's root string and the next one up is the alternate-bass string;
  every string above those is a melody string. `HandShape.allowed` is the set
  of melody pitches the held hand can reach: an open string, or a fret inside
  the shape's fret window (at or above the barre fret for a barre), at least a
  minor third above the higher thumb pitch (`THIN_MARGIN_SEMITONES = 3`) and at
  or above G3 (MIDI 55). This is about one octave, so the v3 per-chord melody
  floors do not apply to fingerstyle.
- **Melody.** `generate_melody` gets `allowed_pitches=` (one set per bar),
  `tessitura_center=` (the median of the piece's allowed pitches) and
  `final_whole_note=True` (the last bar is one held note). Strum and arpeggio
  never pass them, so their melody is unchanged. Each note is then placed on
  its highest reachable string.
- **Body bar** (`body_bar`). The thumb plays a quarter note on every beat
  (eighths 0, 2, 4, 6): the root on beats 1 and 3 and the alternate bass on
  beats 2 and 4. Fills go on the "and" of beats 2 and 4 (eighths 3 and 7) when
  no melody note starts there and a free string stays playable. A chord's
  essential tones (third, seventh, altered fifth or suspended fourth) are
  placed in four steps, in order:
  1. a thumb note already supplies the tone;
  2. a fill on a free string, preferring the "and" of 2 or 4;
  3. one melody note is moved to another reachable position to free the
     tone's string;
  4. the alternate bass on beats 2 and 4 plays the missing tone on a string at
     or below the alternate-bass string, strictly above the root and at least
     `THIN_MARGIN_SEMITONES` under every melody note sounding at the time. The
     root on beats 1 and 3 never changes, so the root stays the bar's lowest
     note (productionize reads the bass root from the lowest accompaniment
     note).

  The melody's pitches are never forced for identity. If all four steps fail,
  the bar is a counted miss.
- **Final bar** (`final_bar`). One held melody note starts together with one
  rolled chord (`FINAL_STAGGER_S` = 10 ms per string, at most 50 ms), both
  ring to the end. The chord is the first voicing that has the root in the
  bass, sounds every essential tone below the final note (the final note's own
  pitch class included), shares no string with the final note and is
  playable at every moment of the roll: the held note with each set of
  strings plucked so far, lowest string first, and then the whole chord (a
  partly plucked roll can break a barre). The bar's own shape is tried first,
  then every other `ranked_shapes` shape. `final_bar_pitches` steers the final
  note to a cadence pitch that can be voiced like that, in tiers: a cadence
  pitch inside the hand's reach; else one on a melody string at frets 0 to 12
  (out of the hand position); else the counted fallback, where
  `Arrangement.final_fallback` is `True`. The fallback roll is the bar's own
  shape under the final note, thinned, with every note at or above the final
  note dropped and then fretted notes, highest first (never the bass), until
  every moment of the roll is playable; if even its bass is out of reach of
  the final note, the first other position and shape that can be made
  playable that way, root in the bass, is used.
- **`arrange_fingerstyle(...)` → `FingerstylePart`.** Joins the bars:
  `melody_tab`, `accompaniment_tab`, `identity_misses` and `final_fallback`.

Identity (spec §5.4) is measured on the accompaniment track alone, because
productionize builds each bar's chord from it. On the five evaluation
matrices, every bar of a triad-family chord (major, minor, diminished,
augmented, suspended) meets it, and the misses are all on seventh-chord bars
(`maj7`, `min7`, `7`), which can lack the third or seventh when the shape is
fixed and the melody is never forced. Off the matrices a triad bar can miss
for the same reason, when the melody holds the only string the tone can go on
(a random sweep found such bars, mostly augmented). Every miss is listed in
`identity_misses`, and the melody sounds the missing tone in almost all of
them. Closing the rest would need identity-aware re-voicing of body bars with
moving shapes. No matrix case falls back on the final voicing, but fallbacks
are a class, not one case: diminished endings, and rarely augmented ones, can
have no final voicing among the allowed candidates (`C → D#dim` with seed 7 in
EADGBE is the one the tests list); each is counted in `final_fallback`, and
the fallback roll stays playable.

`compose/tabtext.py: render_fingerstyle_tab(part, voicings, *, bars_per_chord,
tempo_bpm, tuning)` draws the combined tab (§5.4).

### 5.3.2 Composer v5: fingerstyle performance, shapes, hooks and candidates

Everything here is fingerstyle only. The hook, arch, peak and form rules
(`generate_melody`, below) belong to the `"rules"` melody engine; the default
tune engine (§5.3.3) has none of them. Spec:
[the v5 design](superpowers/specs/2026-11-16-composer-v5-design.md).

**Per-bar shapes** ([compose/shapes.py](../src/music_decoder/compose/shapes.py)).
`shape_candidates(chord, tuning)` lists the chord's v4 shape and its
`ranked_shapes` (at most `MAX_CANDIDATES = 8`; barres capped at base fret 9).
`choose_bar_shapes` runs Viterbi over the bars. `bar_cost` charges an
essential tone only the top (melody) string can supply (`W_IDENTITY = 3`,
`IDENTITY_TOP = 1.0`, `IDENTITY_FILL = 0.3`), subtracts reach
(`W_REACH = 0.15` per pitch), adds `W_RANK = 0.4` per rank and
`W_REGISTER = 0.05` per semitone from G4; `move_cost` charges `W_MOVE = 0.25`
per fret the hand window's lowest fret moves (0 for the same shape).
`repair_identity` then re-voices any `identity_misses` body bar with the first
candidate shape (in cost order, every ranked shape) that reaches the bar's
melody pitches and keeps P1, P2 and identity; the melody never changes.

**Hooks, arch, peaks and form.** `generate_melody(phrase_shaping=True)`:
the first bar's first two to four notes are the hook cell; each antecedent
phrase restates it (interval reward `HOOK_EXACT`/`HOOK_NEAR` = 4.0), and the
answering A' restates it with exactly one interval changed (`HOOK_VARIATION`;
the varied slot is the first later slot that can play the +-1 variation in
scale). A contour term pulls each phrase toward an arch (`ARCH_SPAN` 23
semitones); `PEAK_BONUS` (2.5), `PEAK_TIE` (-2.25) and `PEAK_AFTER` (-7.0)
make one unique highest note fall in 55-75% of the phrase. Phrases are four
bars (`phrase_layout`), so an 8-bar piece is A A', 9 to 12 bars are three
phrases, A A' A' (they end at home, v5 ruling F3h), and the form A A' B A'
(B: contrasting rhythm, its arch `B_REGISTER_LIFT` = 2 semitones up) needs
four phrases, 13 bars or more. The metrics are
`hook_restatements`, `peak_uniqueness` and `contour_arch`
([compose/metrics.py](../src/music_decoder/compose/metrics.py)). The v3 hard
rules and the reach sets still apply.

**Performance** ([compose/performance.py](../src/music_decoder/compose/performance.py)).
`shape_dynamics` writes velocities: melody 78 (+6 on beats 1 and 3, a
swell of up to +10 at the phrase peak, the final note 84), thumb 66 on beats
1 and 3 and 58 on 2 and 4, fills 50, the final roll 70; every melody note
is at least 8 above the loudest accompaniment note sounding at its onset; all
velocities are clamped to 30-118. `let_ring` makes each accompaniment note
last to the next onset on its string or its bar's end, cut at the first onset
where ringing on would break `moment_playable`, put the note at or above a
starting melody note, or put a note that is not an essential tone of the
chord less than `THIN_MARGIN_SEMITONES` (3) under it. The final roll
rings to the end and melody lengths are untouched. Onsets and pitches never
change, so the tab (which draws onsets) and the MIDI grid are unchanged.
`humanize(notes, seed=)` is used only for rendering the WAV: each stroke
(onsets within 60 ms) moves by a seeded uniform offset in +-6 ms, a note
ends at least 1 ms before the next onset of its pitch, and nothing moves
below 0. `compose_with_options` renders a temporary performance MIDI, removed
afterwards.

**Plucked sound** ([synth/plucked.py](../src/music_decoder/synth/plucked.py)).
An extended Karplus-Strong voice per tabbed note: a velocity-dependent noise
burst shaped by a pluck-position comb (0.18 of the period), a string loop
whose loss depends on the string and the fret, a stiffness all-pass and a
fractional-delay tuning all-pass in the loop, a 40 ms finger mute, then a
three-biquad body resonance and peak normalisation to 0.9. Output is 44.1 kHz
mono 16-bit, deterministic in the notes, tuning and seed. With
`--sound plucked`, fingerstyle renders from the humanized tab; strum and
arpeggio render from the notes of `composition.mid` on their lowest-fret
strings (`tab_for_midi_notes`).

**Best of N** ([compose/scoring.py](../src/music_decoder/compose/scoring.py)).
`arrange_candidates(..., candidates=N)` arranges N pieces, candidate k from the
k-th of `candidate_seeds`, scores each with `score_arrangement` and returns them best first, ties to the
lower k. For the `"rules"` engine the score is a weighted sum
of P3 (+3), A2 (+1), M1 (+2), M2 (+1), rhythm entropy (+1), M3 (-1.5), M5 (+1),
M11b (+1), hook (+1), peak (+1), arch (+1), ambitus (+1), shape moves (-0.5)
and a final-voicing fallback (-3), with a neutral value for a term with nothing
to count. For the `"tune"` engine (v6, §5.3.3) the melody terms (M1, M2,
rhythm entropy, M3, M5, M11b, hook, peak, arch, ambitus) are replaced by
`-W_CORPUS x band_distance`, with P3, A2, shape moves and the fallback kept. `arrange()`
defaults to `candidates=1`; `compose()` and `compose_with_options()` use 12.
Strum and arpeggio ignore `candidates`.

**Audio re-rank** ([compose/ml/aesthetics.py](../src/music_decoder/compose/ml/aesthetics.py)).
With `rank_audio=True` the top `RANK_AUDIO_TOP_K = 4` candidates are rendered
(with the chosen `sound`) to temporary WAVs and scored by Audiobox Aesthetics
(`facebook/audiobox-aesthetics`, CC-BY-4.0, 415 MB, a CPU re-implementation of
the predictor's forward pass from the pinned safetensors revision, no token).
Both signals are scaled by fixed constants, not across the four candidates:
`total = x / AUDIO_SCALE + 0.5 * s / SYMBOLIC_SCALE`, with
`x = (CE + PQ) / 2` (`CE` content enjoyment, `PQ` production quality) and `s`
the symbolic score. The scales were measured on 30 reference fingerstyle
prompts (the median span of `x`, floored at 0.3, and the median span of `s`):
`AUDIO_SCALE = 0.3` (never below `AUDIO_SPAN_FLOOR = 0.3`, on the model's 1-10
scale) and `SYMBOLIC_SCALE = 0.995`. Scaling matters: the audio model's raw
spread between candidates is about 0.05-0.3, so the raw sum would never
override the symbolic order. Fixed scales also mean a candidate's total does
not depend on the others, so adding a candidate that is worse on both signals
cannot reorder the rest (a per-shortlist min-max could). A gap of a few
hundredths, about the model's noise, counts only in proportion and does not
overturn the symbolic order by itself (v5 ruling F4e).
`metadata["audio_scores"]` holds the chosen candidate's `CE` and `PQ`.

**Melody model** ([compose/ml/amt.py](../src/music_decoder/compose/ml/amt.py)).
With `melody_model="amt"` the Anticipatory Music Transformer
(`stanford-crfm/music-small-800k`, Apache-2.0, 512 MB, via the `anticipation`
package pinned to a git commit; the weights are a pickled `pytorch_model.bin`,
loaded with torch's weights-only loader, revision pinned, no token) proposes one
melody per piece, shared as a soft prior by all candidates. It is conditioned
on the thumb pattern of the chosen per-bar shapes (steel-string guitar,
instrument 25), not on the full accompaniment, which depends on the melody.
Sampling runs on the CPU under `torch.random.fork_rng()` seeded with the
piece's seed, so a seed repeats. The model mostly answers silence or drums
when given a lone bass line, so generation is constrained at the logits: rests
and drums are masked, a duplicate note at one onset is masked, and after
4 events per second of the piece the next onset is forced past the end
(this bounds the event count). The model proposes for at most the first
`AMT_MAX_SECONDS = 40` s of the piece, and the context is clipped there before
it is encoded (AMT's onset tokens end at 100 s; a later control would land in
the duration range), so a proposal's cost stops growing past 40 s of music.
The bars after it get no prior; `metadata["melody_model_seconds"]` records the
seconds covered and the CLI notes a shorter cover on stderr. The model's
monophonic top line (not quantised) is `pitch_prior`, a `Sequence[Note]`; at
each melody slot the target is the highest prior note sounding at the slot's
onset, else the highest at the nearest prior onset within an eighth after it,
else none. `generate_melody` adds `PRIOR_WEIGHT * exp(-d / PRIOR_WIDTH)` to
`score_pitch` (`PRIOR_WEIGHT = 2.0`, `PRIOR_WIDTH = 2` semitones, `d` the
semitones to the nearest octave of the target). With `pitch_prior=None` the generator's output is
byte-identical to before. The hard rules, reach sets and cadence still decide.

**Optional install.** Everything under `compose/ml/` imports its libraries
lazily; the `ml` extra is `transformers`, `huggingface_hub`,
`audiobox_aesthetics`, `anticipation` (git-pinned) and `tqdm`
(`allow-direct-references` is set for the git dependency).
`music-decoder fetch-models --composer-models` downloads both weights
(about 930 MB in all) to the Hugging Face cache. Missing extra or weights
raise `MLUnavailableError`, which the CLI turns into a one-line error naming
both fixes, before any work is done. The opt-in tests
(`MUSIC_DECODER_ML_E2E=1`, `tests/integration/test_compose_ml_e2e.py`) run with
the real weights; unit tests use fakes.

### 5.3.3 Composer v6: the tune engine

Everything here is fingerstyle only, and is the default. Spec:
[the v6 design](superpowers/specs/2026-11-16-composer-v6-melody-design.md).
v5 wrote the melody from hand-made rules that had never been measured against
real melodies; v6 measured them (repeated notes, steps, rhythm variety, how
often a bar's rhythm recurs, off-beat onsets, chord-tone rate on strong
beats, the position of the highest note) and found the rules far outside what
real tunes do. The tune engine samples the melody from tables of counts taken
from real tunes instead. `generate_melody` is untouched and still serves the
`"rules"` engine, strum and arpeggio.

**Where it sits.** `_melody_request` (in `compose/api.py`) picks the bar
shapes and the `allowed_pitches` of each bar exactly as in v5, once per
compose; the tune engine's adapter (`engines/classic.py`, §5.3.4) then calls
`generate_tune` once per candidate seed, as the rules engine's adapter calls
`generate_melody`, with the same arguments (scale, progression,
`bars_per_chord`, tempo, seed, `tessitura_center`, `allowed_pitches`,
`final_whole_note=True`, `pitch_prior`). Everything after the melody
(`_arrange_around`: the one-guitar part, identity repair, dynamics, let-ring;
then the tab) is the same code, so the v4 guarantees (P1 playable moments, P2
melody on top, P3 chord identity, P4 tab equals MIDI, P5 final fallback) are
inherited. `score_arrangement` takes the engine too (below), and
`--melody-model amt` feeds `pitch_prior` to either of the two (the only
engines that take one).

**The statistics** ([compose/data/tune_stats.json](../src/music_decoder/compose/data/tune_stats.json)).
One JSON file in the package, loaded once per process by
`tune_stats.load_tune_stats()` into frozen dataclasses (`TuneStats`; a pattern
is its eighth slots joined by commas in the JSON, a move is a decimal string,
`START = 99` is the "previous move" of a chain's first move). It holds only
counts and percentiles:

- `rhythm`, `rhythm_pairs`: per bar role (`open` = first bar of a phrase,
  `cadence` = last, `body`) the counts of one-bar onset patterns on the eighth
  grid (a tuple of the slots 0 to 7 with an onset) and of (previous pattern,
  this pattern) pairs. Patterns seen fewer than 5 times are dropped.
- `steps`, `steps_base`: counts of the next move in scale steps (-7 to +7, 0 a
  repeat), by metric class of the target slot (`strong` slots 0 and 4, `beat`
  2 and 6, `off` odd) and the previous move, with the counts without the
  previous move for backoff.
- `chord_tone`: share of chord tones per metric class (0.76, 0.65 and 0.60
  for strong, beat and off).
- `degrees`, `final_degrees`: per mode, the share of each of the 12 semitones
  above the tonic over all notes, and over phrase-final notes.
- `notes_per_second`: the 25th, 50th and 75th percentile.
- `bands`: per mode and per feature of `tune_metrics.FEATURES`, the 25th, 50th
  and 75th percentile over eight-bar windows.
- `meta` (sources and licences, song and window counts, the date built) and
  `pilot` (the pilot's pitch statistics as merged; the shipped file includes
  400 vocal lines, see below).

No melody is stored; the longest context is a pair of consecutive moves.
Statistics are counted on the eighth-grid view: a bar counts only if every
onset is on an eighth, and windows with any other bar are skipped whole.

**The builder** ([scripts/build_tune_stats.py](../scripts/build_tune_stats.py),
[compose/tune_corpus.py](../src/music_decoder/compose/tune_corpus.py)).
`--pop909` takes the `POP909` folder of the hierarchical-structure release of
POP909 as cleaned by Dai, Zhang and Dannenberg (MIT licence; fetched with
`git clone --depth 1 https://github.com/Dsqvival/hierarchical-structure-analysis ~/.music-decoder/datasets/pop909-hsa`,
never copied into the repository). `read_song` reads one song folder
(`melody.txt` on a sixteenth grid with rests, `finalized_chord.txt`,
`analyzed_key.txt`, `tempo.txt`, `human_label1.txt`; a song with several keys
gives each labelled segment the listed key that covers most of its notes);
`build_stats` counts rhythm, moves, chord tones and degrees and takes the
bands over eight-bar windows that start at a labelled phrase and have at
least 12 notes. The window's features are computed by the same
`tune_metrics.grid_features` that measures generated melodies, so real and
generated melodies are measured by one function. With `--out` the script
writes the JSON and prints counts and bands; `--pilot FILE...` takes
JSON-lines vocal lines of the project's own YouTube pilot
(`{"tonic_pc", "mode", "notes": [[eighth_slot, pitch], ...]}`), stores their
pitch statistics (`pilot_stats`: interval shares, pentatonic share, degree
shares and range) under `pilot`, and from 100 songs on (`MIN_PILOT_SONGS`)
widens the pitch bands to cover both sources and averages the degree shares.
The shipped file was built with the pilot's 400 extracted vocal lines (88 of
the 488 songs were skipped), so its repeat band reaches 0.34, its step band
starts at 0.333, its minor pentatonic band at 0.772 and its range band is 8.875
to 15 (the pilot's 75th-percentile range, 14.0, was within 4 semitones of
POP909's, so it was let widen the range band). The vocal-line files come from a
throwaway extractor under `spikes/` and are not in the repository; rebuilding
with the same `--pilot` files reproduces the shipped file, and without
`--pilot` gives a POP909-only file. The rhythm and move tables are always
POP909's, because the pilot's timing is too noisy. Rebuilding from the same
inputs gives the same file apart from `meta.built`. Only statistics leave a
dataset.

**The engine** ([compose/tune.py](../src/music_decoder/compose/tune.py)).
`generate_tune(...) -> list[Note]` keeps `generate_melody`'s contract: notes on
the eighth grid, each note of bar `b` in `allowed_pitches[b]`, none crossing a
bar line, the last bar one held cadence note, deterministic for a seed
(`numpy.random.default_rng(seed)` only; `stats=` can pass other statistics for
tests). Two halves:

1. *Rhythm plan* (`plan_rhythm`). The phrase layout and form labels are
   v5's (`split_phrases`, `form_labels`: A A' for 8 bars, A A' A' for 9 to 12,
   A A' B A' from 13), and each bar has a role (`open`, `body`, `cadence`).
   The target onsets per bar are the median notes per second times the bar's
   length, clamped to 3 to 6.5. A non-cadence bar of an A' phrase copies the
   pattern of the matching bar of phrase A with probability
   `P_RESTATE_RHYTHM` (0.5); every other bar draws a pattern with the weight
   `P(pattern | role, previous pattern) x exp(-(onsets - target)^2 / (2 x
   DENSITY_SIGMA^2))`, where the conditional probability is half the pair
   table's share (when the previous pattern has at least `PAIR_MIN_COUNT` = 20
   followers) and half the role's share. The last bar is one whole note and
   the first bar of the piece must attack slot 0.
2. *Pitch plan* (`generate_tune`). Notes are chosen left to right on those
   onsets. The pool of a note is the bar's allowed pitches on the bar's chord
   scale (`chord_scale_pcs`; all allowed pitches if that leaves none),
   filtered by the hard rules. The weight of each candidate is the product of:
   the **move** (`steps[class][previous move]`, backed off to `steps_base`
   below `CONTEXT_MIN_COUNT` = 20 observations; moves are counted in scale
   steps of the bar's chord scale, `scale_steps`); the **harmony** (the
   chord-tone share of the slot's metric class, split over the candidates of
   each kind, to `HARMONY_EXPONENT` 0.7, ruling R15); the **degree** (share of
   the degree in the mode over the mean share, to `DEGREE_EXPONENT` 0.8;
   phrase-final shares at a phrase end); the **register** (a normal curve
   around `tessitura_center`, `REGISTER_SIGMA` 6 semitones); and the **prior**
   from `--melody-model amt` when present. Hard rules, applied before
   weighting and relaxed in tiers when they leave nothing (the chord-scale
   restriction first, the approach to the final note last; the interval limits
   go only in the last resort, the allowed pitch nearest the previous note,
   because `allowed_pitches`, what the hand can reach, outranks them, ruling
   R12): no move of more than a fifth (`MAX_LEAP` = 7, ruling R10, so L2 and L3
   of §5.4.1 hold by construction), no tritone, no seventh, the move into a new
   chord at most a fifth, and the approach to the final note stays inside
   `feasible_sets` so the cadence pitch is reachable (`final_target`, as in v5).
   A **repeated note** takes the move table's own repeat odds against the
   other candidates, and the harmony, degree and register factors may only
   lower it (`_hold_repeat_share`, rulings R11 and R11b): a repeat that fits
   poorly is less likely, and never more than the real share. The **cell
   memory** replays the moves of an earlier bar that had the same rhythm
   pattern (always for a copied bar in the first two bars of a phrase, else
   with probability `P_RESTATE_CELL` 0.75) from the start pitch that gives the
   most chord tones on the strong slots; a replayed note that breaks a rule or
   leaves `allowed_pitches` is replaced by a sampled one, and the replay stops
   after two replacements (`MAX_REPLAY_REPLACEMENTS`). The last note of a
   phrase is a chord tone, not the tonic when another chord tone is there.
   A note lasts to the next onset or the bar's end times `LENGTH_FACTOR`
   0.95. There is no hook, arch or peak rule; figures return through the cell
   memory.

The tuned constants (`DENSITY_SIGMA` 2.5, `P_RESTATE_CELL` 0.75,
`DEGREE_EXPONENT` 0.8, `HARMONY_EXPONENT` 0.7, `REGISTER_SIGMA` 6;
`P_RESTATE_RHYTHM` 0.5 and `MAX_LEAP` 7 are fixed) are pinned in `tune.py`;
they were tuned only to bring the features into the bands of the statistics,
never the other way round. `HARMONY_EXPONENT` is an exponent on the learned
chord-tone factor (1.0 is the learned share as is), added when the pilot
merge pushed the minor third share just over its band; the repeat rule
(`_hold_repeat_share`) sees it through the same non-move product. The spec's
section 10 lists every ruling and the measured results.

**Features and the tune score** ([compose/tune_metrics.py](../src/music_decoder/compose/tune_metrics.py)).
`tune_features(melody, scale, progression, bars_per_chord, tempo_bpm)` returns
14 features on the eighth grid, per eight-bar window averaged over the
piece's windows (a shorter piece is one window). A piece of more than 8 bars
that is not a whole number of windows also gets a tail window, its last 8
bars (overlapping the one before), so its ending is scored; `tune_features`
turns it on (`tail_window=True`), the corpus bands do not use it (their
statistics keep to whole windows): the interval-class shares
`repeat`, `step`, `third`, `leap`; `notes_per_second`; `rhythm_variety`;
`rhythm_lag2` and `rhythm_lag4`; `figure_recurrence` (share of three-move
figures that occur more than once); `offbeat`; `late_entry` (bars with no onset
on slot 0); `chord_tone_strong`; `pentatonic`; `range`.
`band_distance(features, bands)` sums, over the features, how far each lies
outside its 25 to 75% band in units of the band's width (0 inside, with a
floor on the width). `scoring._tune_score` is the best-of-12 score for the
`"tune"` engine: the identity (+3), melody-above (+1), shape-move (-0.5) and
fallback (-3) terms of v5 minus `W_CORPUS` (2.0) x `band_distance` against the
statistics of the scale's mode. So the best candidate is the one closest to
the ranges of real tunes, with the guitar guarantees kept. Scores of the tune
and rules engines are on different scales (a tune score is a few points; a rules score
is about a dozen).

**Gates and harness** ([evaluation/compose_tune.py](../src/music_decoder/evaluation/compose_tune.py),
[tests/unit/test_compose_tune_gates.py](../tests/unit/test_compose_tune_gates.py)).
Two fixed matrices build fingerstyle pieces with the tune engine through
`arrange_candidates`: `dev` (six major and six minor keys, three progressions
per mode, tempos 72, 96 and 120, two seeds, 8 bars, plus 16-bar pieces in four
keys per mode) and `holdout` (160 pieces, other keys and seeds; its test,
`test_holdout_meets_t1_and_t3`, asserts T1 and T3 only and was run once, on the
final constants; it stays in the default suite as a regression check of that
result, and no later tuning may be steered by it: an engine change that fails it
is reported, not tuned against).
Each configuration has its own seed (`base + 2 k`). A `TuneCase` keeps the
best-of-12 arrangement and the features of candidate 0. The gates:

- **T1** the median of every feature, per mode, lies inside the statistics'
  25 to 75% band; **T2** the matrix's own spread of `repeat`,
  `notes_per_second`, `rhythm_variety` and `figure_recurrence` is at least
  half the band's width (pieces are not all alike). Both are measured on
  *single candidates* (candidate 0, before any selection): the best-of-12
  score picks by the same bands, so gating its output would pass by
  construction.
- **T3** the guitar guarantees, on the pieces as `compose()` writes them
  (best of 12): P1 and P2 equal 1, P4 holds, P3 of triad bars is at least
  0.99, no forbidden interval, no move over a fifth, the chord-change and
  final-approach moves at most a fifth, a final note of at least 1.5 beats on
  the cadence pitch.
- **T4** the same seed gives the same music; **T5** every key and mode
  composes, as do the edge and tunings inputs of the v3 harness.
- A band that cannot be met together with a guitar guarantee is a recorded
  ruling, listed by name in `KNOWN_MISSES` (currently empty; only the
  controller adds to it); the guarantee wins.

The existing musicality harness ([compose_musicality.py](../src/music_decoder/evaluation/compose_musicality.py))
builds its fingerstyle cases with `melody_engine="rules"`, so every v3 to v5
gate keeps guarding the rules engine unchanged.

### 5.3.4 Melody engines: the interface, the registry and the experimental three

Everything here is fingerstyle only. Spec:
[the melody engines design](superpowers/specs/2026-12-29-melody-engines-design.md).

**The interface** ([engines/base.py](../src/music_decoder/compose/engines/base.py)).
An engine is any object with two methods: `check(request)` raises if it
cannot write the request, and `write(request, seeds)` returns one melody (a
tuple of `Note`) per seed, in the order of the seeds. A `MelodyRequest` is
frozen and built once per compose by `api._melody_request`: the `Piece`, the
pitches each bar's hand can reach (the last bar's are the final bar's,
§5.3.1), the tessitura centre, and the melody model's pitch prior when there
is one. Nothing in it takes the seed. The same request and the same list of
seeds always give the same melodies. That does not make a seed alone rebuild
its candidate. `tune` and `rules` write each seed on its own; the
experimental engines draw each row from its own seed's generator, but
`diffusion` and `rhythm-pitch` pass the rows of a call through their
networks as one batch, and with `imitation` the rows of one `write` share a
pool of seed songs (each row takes its song from what the earlier rows
left), so a seed's melody also depends on the other seeds of the call. The
frame draws an incomplete row again with a further `_draw` over only those
rows' generators; the copy guard draws a copying melody again with a further
`write` over seeds derived from the copying ones. A candidate is rebuilt by
repeating the whole call, never by writing its seed alone.
`_ranked_candidates` calls `check` once, `write` once with every candidate
seed, then `_arrange_around` per melody. The tune and rules engines
([engines/classic.py](../src/music_decoder/compose/engines/classic.py)) call
`generate_tune` and `generate_melody` once per seed with the arguments the
composer has always passed, so their seeds give the same music.

**The registry** ([engines/registry.py](../src/music_decoder/compose/engines/registry.py)).
One table maps each name to its `EngineTraits` and a factory; its names equal
`get_args(MelodyEngine)`, checked when the module loads. The traits are what
the rest of the composer asks instead of testing names:

| Trait | `tune` | `rules` | `imitation`, `diffusion`, `rhythm-pitch` |
|---|---|---|---|
| `score_terms` (melody terms of the score) | bands | rules | bands |
| `phrase_pick` (may be ranked by the phrase model) | yes | no | yes |
| `default_pick` | phrase | bands | phrase |
| `takes_prior` (accepts `--melody-model amt`) | yes | yes | no |
| `experimental` | no | no | yes |

`score_arrangement`, the audio re-rank's scale, the option checks of
`compose/api.py` and `scoring.validate_pick`, their error messages and the
CLI help of `--melody-engine`, `--melody-pick` and `--melody-model` are all
built from the traits (`names_with`, `quoted`). A factory imports its
engine's module only when `engine(name)` first calls it, and the engine is
kept for the process, so reading names or traits loads no engine module,
torch or data file, and a compose with `tune` or `rules` loads nothing of the
other three. Constructing an engine reads no file either: its data load on
its first `write`.

**The frame** ([engines/grid.py](../src/music_decoder/compose/engines/grid.py)).
`GridEngine` is the base of the three experimental engines and does every
step but the draw. `check`, which `write` also runs first, refuses a piece
that is not exactly 8 bars with an `InvalidProgressionError` naming the
engine and the bar count. `write` builds a `Grid`: 64 eighth slots, 32
pitches from 12 below to 19 above an anchor (the tonic in the octave whose
reachable pitches cover the largest share of the training passages' notes),
each slot's chord root and quality, the mode, the tempo, and a mask of the
pitches each slot may sound (the bar's reachable pitches inside the 32; in
slot 56, the held last note, only those of the cadence pitch class). A bar
with no allowed pitch, or a last bar with no allowed cadence pitch, is a
`CompositionError` that names it. The subclass's `_draw` fills one row per
seed, each from its own `numpy` generator; a row with fewer than 8 onsets or
without the held last note is drawn again from the same generator, up to 12
draws in all. Every onset is checked against the mask, and the rows become
notes by `tune.py`'s rule (a note lasts until the next onset or the bar
line). Torch runs in float32, in `eval()` mode, on at most 4 threads while
an engine draws (`limited_threads`, restored afterwards). Each data file is
read by `engines/data.py`'s `read_npz`, which names the path when the file
is missing or unreadable.

- `imitation` ([engines/imitation.py](../src/music_decoder/compose/engines/imitation.py))
  takes a training passage of the piece's mode whose chords change in the
  same or nearly the same places (the pool widens to the nearest misses
  until at least 60 songs have a passage) and keeps only its structure
  (onset slots of the seven sung bars, the direction of every move, which
  bars repeat an earlier bar's rhythm and contour), then draws the pitches
  exactly from a product of count tables limited to the mask; about half of
  its melodies still retrace six or more consecutive notes of the passage's
  song, transposed (see [the engines report](reports/2026-12-melody-engines.md)).
  It checks each realisation against the copy table itself: a passage gets
  up to 8 realisations, and after 8 failures the row moves on to another
  passage, up to 50 passages per row before the engine raises a
  `CompositionError`.
- `diffusion` ([engines/diffusion.py](../src/music_decoder/compose/engines/diffusion.py))
  is masked (absorbing-state) diffusion: a bidirectional transformer writes
  one slot per step in a random order at temperature 0.95; the mask limits
  pitch, not rhythm.
- `rhythm-pitch` ([engines/rhythm_pitch.py](../src/music_decoder/compose/engines/rhythm_pitch.py))
  draws the onsets with a causal rhythm model, then the pitches with a pitch
  model whose encoder reads the whole rhythm, both at temperature 1.0.

**The copy guard** ([engines/copyguard.py](../src/music_decoder/compose/engines/copyguard.py)).
A melody copies a training song when some run of 11 notes has the intervals
and onset gaps (in sixteenths) of a run of that song. `CopyGuard(inner, name)`
is itself an engine: it passes `check` through, and after `write` draws each
copying melody again with a seed derived from its own and the attempt, up to
16 rounds, then raises a `CompositionError`. The registry wraps each of the
three experimental engines in it; `tune` and `rules` are not wrapped. The
table holds a 32-bit key of every 11-note run of the training songs, so a
false match (rare) only costs a redraw.

**Data files** (under [compose/data/engines/](../src/music_decoder/compose/data/engines/),
`.npz` read with `allow_pickle=False`, 17.7 MB in all; rebuilt by
`scripts/build_engine_data.py`, the only code that reads
`~/.music-decoder/research/`):

| File | Bytes | Holds |
|---|---|---|
| `grid.npz` | 782 | per mode, the share of the training passages' onsets at each pitch relative to the anchor |
| `copy_runs.npz` | 6,587,429 | the multipliers and the sorted distinct 32-bit keys of every 11-note run of the training songs |
| `diffusion.npz` | 3,006,687 | the diffusion network's float32 weights and a JSON entry of its size, tempo edges and temperature |
| `rhythm_pitch.npz` | 7,507,080 | the rhythm and pitch networks' float32 weights and a JSON entry of their sizes, tempo edges and slot cap |
| `imitation.npz` | 601,512 | the count tables and the structure library: per training passage its mode, song, onsets, move directions and chord-change places; no pitch and no chord of any passage |

### 5.4 ASCII tab for the composition

For strum and arpeggio, `arrange()` fingers the melody with the A\* search that
`analyze()` also uses (`music_decoder.tabs.assigner.assign_tab`). The weights
and fret cap are pinned in `compose/api.py` rather than read from YAML. A note
A\* cannot place falls back to its lowest-fret position, so no note is lost.
(Fingerstyle does not use A\*: its notes are placed by `fingerstyle.py`, §5.3.1.)

[compose/tabtext.py](../src/music_decoder/compose/tabtext.py)
`render_composition_tab` (strum, arpeggio) prints two labelled blocks:

- **`Melody`:** one column per note, in playing order, with bars separated
  by `|` and four bars per line. No note can overwrite another.
- **`Chords`:** each chord's shape under its name (`x` = muted string).

String labels follow the tuning (`E A D G B e`, `D A D G A d`, …). Rhythm is
not drawn; the MIDI file is the source of truth for timing. (The shared
`tabs.render.render_ascii_tab` used by `analyze` is unchanged.)

`render_fingerstyle_tab` (fingerstyle) prints a `Fingerstyle` block and then
the same `Chords` block. The block has one column per eighth note (eight per
bar), bar lines, four bars per line, the chord name above each bar and a count
row (`1 & 2 & 3 & 4 &`) under each line. Every melody and accompaniment note
sits in its column on its string, simultaneous notes stack in one column, a
held note is drawn at its onset only, and a fret of two digits widens its
column for every string. It raises `ValueError` if two notes would share a
string and column. One bar, open C (thumb on the A string fret 3 and the D
string fret 2 on every beat, fills on the "and" of 2 and 4, melody on the e
string):

```text
   C
e|-0-------3---1---|
B|-------1---------|
G|---------------0-|
D|-----2-------2---|
A|-3-------3-------|
E|-----------------|
   1 & 2 & 3 & 4 &
```

### 5.4.1 Musicality metrics and evaluation

[compose/metrics.py](../src/music_decoder/compose/metrics.py) holds pure,
typed metric functions:

- melody: strong-beat chord tones, step / repeat / large-leap ratios, pooled
  leap recovery, ambitus, final resolution and length, distinct durations
  and IOI entropy, motif echo coverage and contour agreement, phrase-end
  length, exposed chromatic clashes, leading-tone resolution
- accompaniment: grid alignment, melody above the accompaniment and exposed
  semitone clashes (both judged over each melody note's whole sounding
  interval), final-chord ring, essential-tone coverage per bar, and cadence
  identity (the full harmony under the held final note)
- tab: hand-position shifts
- fingerstyle part (composer version 4): `moment_playable` and
  `playable_moment_ratio` (the playability check of §5.3.1), the share of
  melody onsets that are the highest sounding note
  (`melody_onset_on_top_ratio`), `bar_identity` (every essential tone of the
  bar's chord heard in the given notes) and `tab_consistent` (every MIDI note
  equals a tab note and the reverse)
- voicings: nearest-pitch proximity (a proximity guard, not a voice-leading
  score), shape defects (essential tones missing from, or foreign tones in,
  each shape played) and non-root bass (S2)
- fingerstyle performance and shapes (composer version 5): `velocity_spread`
  (F.vel_std), `mean_length_beats` (F.ring), `shape_moves` (F.shape_moves),
  `hook_restatements` (F.hook), `peak_uniqueness` (F.peak) and `contour_arch`
  (F.arch); `F.score` is the chosen candidate's symbolic score
- leaps (composer version 3): forbidden intervals (L1), recovery of leaps
  larger than a fifth (L2), unjustified large leaps (L3), the pooled
  large-leap frequency (L0), chord-change smoothness (L4, L4max) and the
  final approach (L5)

[evaluation/compose_musicality.py](../src/music_decoder/evaluation/compose_musicality.py)
defines two held-out input matrices (seeds 1000+ were never used for
tuning):

- a 400-melody validation matrix: 4 major and 4 minor keys, 5
  progressions per mode, 1–2 bars per chord, seeds 1000–1004 (each melody
  accompanied in all 3 styles)
- a 110-melody edge matrix: 3/5/7/9 bars, a single chord, secondary
  dominants including B7→Em in C, a borrowed chord, final suspended chords

It summarises every metric overall and per mode and bar length. From composer
version 6 its fingerstyle cases are built with `melody_engine="rules"`; the
tune engine has its own matrices and gates (§5.3.3).
`scripts/compose_musicality_report.py` prints that summary.
`tests/fixtures/compose/musicality_baseline.json` is the same summary for
the pre-change composer, measured on identical inputs.

Composer version 3 adds three matrices: a 90-melody **tunings** matrix (the
three human-flagged progressions in all six preset tunings), a 50-melody
**holdout** and a 50-melody **reserve**. For version 3, validation, edge and
tunings are development data; the holdout is the acceptance data. `evaluate()`
and the report script build the development matrices by default
(`--matrices acceptance|reserve|all` for the others).
`tests/fixtures/compose/musicality_v2.json` is the version-2 summary of all
five, the paired reference for the version-3 targets.
[tests/unit/test_compose_musicality.py](../tests/unit/test_compose_musicality.py)
asserts two things:

- absolute targets
- that every subgroup improves on that baseline

Composer version 4 gives fingerstyle its own melody, so `Case` carries a
second arrangement (`Case.fingerstyle`, from `arrange(style="fingerstyle")`)
beside the shared strum/arpeggio one. The report keys are:

- the unprefixed melody, voicing and strum/arpeggio keys are the v3 values,
  unchanged;
- `F.`-prefixed keys (`F.M1` ...) are the melody metrics of the fingerstyle
  melody, reported next to the unprefixed v3 values and not gated;
- `A1`-`A4`, `H1` and `H2` for `fingerstyle` use the fingerstyle melody;
- `P1` playability of every melody and accompaniment moment, `P2` melody on
  top at every onset, `P3` and `P3m` the share of bars whose accompaniment
  alone (`P3m`: with the melody) sounds every essential tone, `P3t` the same
  as `P3` over triad-family bars only (hard, always 1.0), `P4` tab = MIDI and
  `P5` the final-voicing fallback (hard, 0 on every matrix).

The definitions, numbers and reasons are in
[the design spec](superpowers/specs/2026-11-06-compose-improvements-design.md),
and for version 3 in
[the voicings and leaps spec](superpowers/specs/2026-11-07-compose-voicings-leaps-design.md).

### 5.5 Synthesis

[synth/render_wav](../src/music_decoder/synth/__init__.py) wraps
[synth/fluidsynth_wrapper.py](../src/music_decoder/synth/fluidsynth_wrapper.py)
`synthesize_midi_to_wav` with auto-selection: it picks
**`SynthBackend.FLUIDSYNTH`** when the `fluidsynth` Python module is
importable and a soundfont resolves — first
`RuntimeConfig.fluidsynth_soundfont` (relative paths against `data_dir`,
then `tests/fixtures/synthetic/soundfont/`; `synth.resolve_soundfont_path()`
does this lookup, and `doctor` and `productionize` call it too), else pretty_midi's bundled
`TimGM6mb.sf2` ([assets.bundled_soundfont](../src/music_decoder/assets.py)),
so a fresh install needs no soundfont download. Otherwise it logs a single
warning line and falls back to `SynthBackend.SINE`
(`pretty_midi.PrettyMIDI.synthesize(fs=sr)`, no external deps). Callers
can force a specific backend via the optional `backend` keyword. The
output is peak-normalized to 0.9 and written as 16-bit PCM at
`sr=22050` Hz. Composer v5: the fingerstyle WAV is rendered from a temporary
performance MIDI (`humanize`, §5.3.2), and `--sound plucked` replaces this
whole path with [synth/plucked.py](../src/music_decoder/synth/plucked.py)
(44.1 kHz).

---

## 6. Configuration

Two YAML files under [config/](../config/):

### 6.1 `config/runtime.yaml`

Loaded by
[config/runtime.py](../src/music_decoder/config/runtime.py)
`load_runtime_config()`. Fields:

- `data_dir` (default `~/.music-decoder`).
- `fluidsynth_soundfont` (default `GeneralUser-GS.sf2`).
- `youtube_cache_dir` (default `${data_dir}/yt_cache`; `${...}`
  references resolve from sibling keys via a 4-pass interpolation).
- `composition_out_dir` (default `${data_dir}/compositions`).

Every field can be overridden via `MUSIC_DECODER_<UPPERCASE>` env vars
(e.g. `MUSIC_DECODER_DATA_DIR=/tmp/md-test`). Required keys:
`youtube_cache_dir`, `composition_out_dir`. Missing
required keys raise at load time. The sample rate (22050 Hz) is
pinned in the ingest code and ffmpeg is found on `$PATH`; neither is a
setting.

### 6.2 `config/hyperparameters.yaml`

Loaded by
[config/hyperparameters.py](../src/music_decoder/config/hyperparameters.py)
`load_hyperparameters(path)` into a frozen
[`HyperparameterSet`](../src/music_decoder/config/hyperparameters.py).
The `id` field (currently `2026-05-08-v2-baseline`) is stamped into
every `AnalysisResult.metadata["hyperparameter_set"]`. Sections:

- `basic_pitch` — onset/frame thresholds, min note length, freq bounds.
- `post_processing` — `enabled`, minimum note length, note-merging gap,
  snap threshold.
- `key_detection` — `backend`.
- `beat_tracking` — `backend`.
- `chord_detection` — `backend` (`madmom_deep_chroma` or
  `template_hmm`), `qualities` list (must equal templates `QUALITIES`
  or `detect_chords` raises), `min_segment_duration_s`.
- `tab_assignment` — six A* weights and `max_fret`.

Only keys some code reads exist: the old `crepe`, `ui` and `evaluation`
sections, the key and beat tuning fields and `median_filter_window` were
removed, and `HyperparameterSet` has no fields for them. The adapters
read this YAML at call time (each through `try_load_hyperparameters()`,
with its own fallback value when the file cannot be loaded), so editing it changes the next
`analyze()` without a code change. Set `MUSIC_DECODER_HYPERPARAMETERS` to
point at a different file (the benchmark uses this to compare
configurations). `compose()` reads none of this: the composer's
parameters, including its A* tab weights, are pinned in code and versioned by
`metadata["composer_version"]`. Keys the public pipeline honours:

- `key_detection.backend` — `cnn` | `profile` ([key/\_\_init\_\_.py](../src/music_decoder/key/__init__.py)).
- `beat_tracking.backend` — `madmom` | `librosa` ([dsp/\_\_init\_\_.py](../src/music_decoder/dsp/__init__.py)).
- `chord_detection.backend` — `madmom_cnn` | `madmom_deep_chroma` | `template_hmm`
  ([chords/\_\_init\_\_.py](../src/music_decoder/chords/__init__.py)).
- every `basic_pitch` key, including `melodia_trick`, and
  `post_processing.enabled` ([transcription/\_\_init\_\_.py](../src/music_decoder/transcription/__init__.py)).
- `tab_assignment.weights` / `max_fret` ([tabs/\_\_init\_\_.py](../src/music_decoder/tabs/__init__.py)).

The v3 values were chosen on the GuitarSet dev split (§11.5) and each
carries a comment with the measurement behind it. Still hard-coded: the
chord-detection threshold / self-transition probability for `template_hmm`
and the 50 ms chord onset window in
[tabs/assigner.py](../src/music_decoder/tabs/assigner.py).

### 6.3 `config/eval_thresholds.yaml`

Three numbers consumed only by
[tests/integration/test_regression.py](../tests/integration/test_regression.py):

- `chord_recognition_score: 0.60`
- `key_mirex_score: 0.75`
- `tab_string_accuracy: 0.55`

---

## 7. CLI

[cli/main.py](../src/music_decoder/cli/main.py) — Click group `main` with
five subcommands:

- `analyze <source>`
  - `--tuning EADGBE | "Drop D" | "Drop-D" | Eb | "D standard" | "Drop C" | DADGAD`
  - `--solo-guitar / --full-mix` (default `--full-mix`).
  - `--no-separation` (boolean flag).
  - `--format pretty | json`.
- `compose`
  - `--scale "C:major"` (required).
  - `--progression "Cmaj7 Am7 Dm7 G7"` (required, space-separated).
  - `--style arpeggio | strum | fingerstyle` (default `fingerstyle`).
  - `--tempo FLOAT` (default `100.0`).
  - `--bars INT` (default `1`).
  - `--seed INT` (optional).
  - `--tuning ...` (same set as `analyze`).
  - `--sound soundfont | plucked` (default `soundfont`).
  - `--candidates INT` (default `200` with the phrase pick, else `12`;
    fingerstyle only).
  - `--rank-audio` (fingerstyle only; needs the `ml` extra and weights).
  - `--melody-model none | amt` (default `none`; fingerstyle only; needs the
    `ml` extra and weights).
  - `--melody-engine tune | rules | imitation | diffusion | rhythm-pitch`
    (default `tune`; fingerstyle only, ignored for strum and arpeggio without
    a message; the last three are experimental, 8-bar pieces only, and
    refuse `--melody-model`). The help of `--melody-engine`, `--melody-pick`
    and `--melody-model` is built from the engines' traits (§5.3.4).
  - `--melody-pick bands | phrase` (default `phrase`, or `bands` with
    `--melody-engine rules`; fingerstyle only; `phrase` with `rules` is
    refused).
  - `--out DIR` (required).
  - `--format pretty | json`.
- `ui` — launches Streamlit via `subprocess` on
  `ui/streamlit_app.py` with `--server.headless false
  --browser.gatherUsageStats false`.
- `doctor` — checks `ffmpeg` on `PATH`, importable `fluidsynth` Python
  module, and that a soundfont resolves (prints whether it is the
  installed or the bundled one); reports whether the Demucs weights are
  cached (informational — not a failure). Exits non-zero on any fail.
- `fetch-models [--no-demucs] [--no-soundfont] [--composer-models]` — idempotently
  pre-downloads the Demucs `htdemucs_6s` weights (~52 MB, torch hub cache)
  and the GeneralUser GS soundfont (~30 MB, to the configured
  `fluidsynth_soundfont` path) via [assets.py](../src/music_decoder/assets.py).
  Downloads go to a `.part` file and are validated (SF2 `RIFF…sfbk`
  header) before being moved into place. `setup.sh` runs it by default
  (`--no-models` / `--no-soundfont` opt out). `--composer-models` also
  downloads, from Hugging Face with a pinned revision and no token, the
  Audiobox Aesthetics weights (~415 MB) and the Anticipatory Music Transformer
  (~512 MB) for `compose --rank-audio` and `--melody-model amt`; it needs the
  `ml` extra and is not part of `setup.sh`.

The CLI converts `MusicDecoderError` into `click.ClickException` so the
process exits with a clean non-zero status and a one-line message.
`json` mode walks the dataclass tree via `_serialize` (recursive
`asdict` + `Path → str` + `tuple → list` coercion).

---

## 8. Streamlit UI

[ui/streamlit_app.py](../src/music_decoder/ui/streamlit_app.py) is a
single-page app with three tabs:

- **Analyze** — file uploader / YouTube URL text box, tuning dropdown,
  declared-kind radio, "Use Demucs separation" checkbox, "Analyze" button.
  On submit, calls `analyze()` with a progress callback bound to a
  `st.progress` bar. Shows: detected key + tempo, the chord progression
  rendered through
  [`ui/components/chord_progression.py`](../src/music_decoder/ui/components/chord_progression.py),
  ASCII tab via `render_ascii_tab`, and HTML5 audio playback of the
  source.
- **Compose** — tonic dropdown (12 notes), mode dropdown (`major`/
  `minor`), free-text progression box (default `"Cmaj7 Am7 Dm7 G7"`),
  style dropdown, tempo slider 40-220, bars slider 1-4, optional seed
  text box, tuning dropdown. On submit, calls `compose()` and renders
  WAV playback, ASCII tab, and download buttons for the MIDI and WAV.
- **About** — version (`music_decoder.__version__`) and the loaded
  hyperparameter-set ID.

Errors are caught at the top of each tab handler (`MusicDecoderError`
in Analyze; `MusicDecoderError | ValueError` in Compose) and rendered
via `st.error(str(e))`.

State lives in `st.session_state`. Models are loaded once per
Streamlit session (the underlying lazy imports inside the library are
cached by Python's import system; the UI doesn't decorate with
`@st.cache_resource` explicitly because the lazy imports already do
the work).

---

## 9. Failure handling

Source: [errors.py](../src/music_decoder/errors.py) and the per-stage
modules. Summary:

- **Corrupt audio / NaNs / Inf** → `CorruptAudioError` from
  `audio_file._validate`.
- **Silent audio** (`RMS < 1e-4`) → `SilentAudioError`.
- **Clip < 1.0 s** → `ClipTooShortError`.
- **YouTube download failure** (private, region-locked, network) →
  `YouTubeError` wrapping `yt_dlp.utils.DownloadError`.
- **Demucs error** → `SeparationError`; `analyze()` catches and falls
  back to original samples (logged but does not raise).
- **No key estimable** (empty chroma) → `KeyDetectionError` from
  `key.estimate_key`.
- **Degenerate beat grid** (< 4 beats) → the `chords` adapter swaps in
  a synthetic 4-beat grid spanning the audio. If that still yields no
  segments, a single `("N", "no-chord")` segment is emitted as a
  safety net.
- **A* finds no path** → all notes in all groups are dropped with
  reason `no_valid_path`; `tab` is empty.
- **Out-of-range note for tuning** → dropped with reason
  `out_of_range_for_tuning`.
- **Unsatisfiable chord** → all notes in the group dropped with reason
  `unsatisfiable_chord`.
- **Chord with > 6 notes** → highest-confidence 6 kept; rest dropped
  with reason `chord_too_dense_capped_to_6`.
- **Invalid `Scale` / `ChordSymbol` parse** → `ValueError`; the CLI
  upgrades to `ClickException`. `compose()` validates and raises
  `InvalidScaleError` / `InvalidProgressionError`.
- **No canonical voicing for chord** → `InvalidProgressionError` (the
  voicings table covers every supported quality, so this only fires if
  the chord symbol has been mutated past the parser).
- **ffmpeg / fluidsynth / soundfont missing** → caught by
  `music-decoder doctor` (exit non-zero) and surfaced lazily by the
  underlying call site otherwise. A missing configured soundfont is not
  an error: synthesis uses pretty_midi's bundled one.
- **Demucs weights not cached** → downloaded on the first full-mix
  analysis (or ahead of time by `music-decoder fetch-models`).

The Streamlit UI catches any `MusicDecoderError` at the tab boundary
and renders it as `st.error(...)`; the underlying stack trace appears
in the terminal where Streamlit was launched.

---

## 10. Dependency graph

Top-level imports (transitively pruned):

```text
api.py
 ├─ chords (recognize_chords)
 │   ├─ chords.api.detect_chords (lazy)
 │   ├─ chords.templates / recognize / labels
 │   └─ chords.backends.{template_hmm, madmom_deep_chroma}
 │       └─ chords.madmom_compat (preflight)
 ├─ compose.api.compose
 │   ├─ compose.voicings → chords.voicings
 │   ├─ compose.melody
 │   ├─ compose.arrangement → pretty_midi
 │   ├─ synth.render_wav → synth.fluidsynth_wrapper → pretty_midi/scipy
 │   └─ tabs.render.render_ascii_tab
 ├─ dsp (compute_chroma, track_beats)
 │   ├─ dsp.chroma → librosa
 │   └─ dsp.beats → librosa
 ├─ ingest (load)
 │   ├─ ingest.audio_file → ffmpeg subprocess
 │   └─ ingest.youtube → yt_dlp
 ├─ key (estimate_key)
 │   └─ key.global_estimator → key.ks → key.profiles
 ├─ separation.run_separation (lazy)
 │   └─ separation.demucs → demucs/torch/librosa
 ├─ tabs.assign_tabs
 │   └─ tabs.assigner → tabs.{astar, candidates, cost, heuristic, tuning}
 ├─ transcription.transcribe (lazy)
 │   └─ transcription.basic_pitch_wrapper → basic_pitch / TF / CoreML
 ├─ types (frozen dataclasses)
 ├─ errors
 └─ progress
```

Heavy imports (Demucs/torch, basic-pitch/TF, madmom) are deferred to
first-use to keep `import music_decoder` cheap. The UI subprocess
re-imports through Streamlit so it pays the initial load only at app
start.

---

## 11. Testing & regression

### 11.1 Layout

Under [tests/](../tests/):

- `unit/` — pure-Python tests for individual modules.
- `integration/` — three e2e suites:
  - [test_analyze_e2e.py](../tests/integration/test_analyze_e2e.py)
    runs the full pipeline against each committed synthetic fixture,
    asserts result shape (non-zero duration, ≥ 1 chord, ≥ 1 tab note).
  - [test_compose_e2e.py](../tests/integration/test_compose_e2e.py)
    runs `compose("C:major", "Cmaj7 Am7 Dm7 G7", seed=11)` and
    asserts MIDI and WAV files exist, two instruments, all melody
    pitches in C major.
  - [test_regression.py](../tests/integration/test_regression.py)
    parametrized over each synthetic fixture; gates
    `chord_recognition_score`, `key_mirex_score`, and
    `tab_string_accuracy` against `config/eval_thresholds.yaml`.
  - Opt-in (skipped by default): `MUSIC_DECODER_ML_E2E=1` runs
    [test_compose_ml_e2e.py](../tests/integration/test_compose_ml_e2e.py) with
    the real ML weights; `MUSIC_DECODER_PRODUCTION_E2E=1` runs
    [test_productionize_e2e.py](../tests/integration/test_productionize_e2e.py)
    (downloads ~180 MB of samples if missing, about 2.7 GB of RAM).
- `regression/` — placeholder for future committed-result snapshots.
- `fixtures/synthetic/` — committed `.mid` fixtures (`c_major_scale.mid`,
  `g_major_chord.mid`). The first run renders them to `.wav` with
  fluidsynth using `tests/fixtures/synthetic/soundfont/*.sf2` if present,
  else pretty_midi's bundled `TimGM6mb.sf2`; sine synthesis only if no
  soundfont exists at all. Render output is cached on disk
  alongside the MIDI with a `.synth_marker` invalidation key.

### 11.2 Markers

`pyproject.toml` `[tool.pytest.ini_options]` declares three markers:
`slow`, `regression`, `integration`. The default `make test` runs unit
+ integration; `make regression` runs only `-m regression`.

### 11.3 Metrics

[evaluation/metrics.py](../src/music_decoder/evaluation/metrics.py)
implements:

- `chord_recognition_score`: MIREX-style frame-level (10 ms grid,
  configurable). Per frame: `1.0` for exact `(root, quality)` match,
  `0.5` for matching root with different quality, `0.0` otherwise.
- `key_mirex_score`: 1.0 exact, 0.5 for fifth-related, 0.3 for
  relative major/minor, 0.2 for parallel major/minor, else 0.0.
- `tab_string_accuracy`: in time-aligned mode, calls
  `mir_eval.transcription.match_notes` to find onset+pitch matches,
  then reports the fraction whose `string` index agrees. Falls back
  to legacy index-aligned mode when intervals are not supplied.
- `note_f_measure` / `onset_f_measure` / `pitch_class_accuracy` —
  thin wrappers around `mir_eval.transcription` and a custom 100 Hz
  pitch-class frame accuracy.

### 11.4 CI

A single GitHub Actions job (per the design doc):

1. Install Python 3.11.
2. Install system deps: `ffmpeg libsndfile1 libfluidsynth3`.
3. `pip install -e ".[dev]"`.
4. `make lint typecheck test`.
5. `make regression`.

basic-pitch and madmom ship their weights in their wheels; only Demucs
downloads (on first full-mix run, or via `music-decoder fetch-models`).

---

### 11.5 GuitarSet accuracy benchmark

[scripts/benchmark_guitarset.py](../scripts/benchmark_guitarset.py) scores
the real pipeline stages on GuitarSet (360 annotated solo-guitar
recordings; expected at `tests/fixtures/guitarset/`, git-ignored; loader in
[evaluation/guitarset.py](../src/music_decoder/evaluation/guitarset.py)).
Dev split = players 00–04 (300 tracks, used for every tuning decision);
test split = player 05 (60 tracks, reported only). Audio = `audio_mono-mic`.

| stage | metric |
|---|---|
| `key` | MIREX weighted key score |
| `beats` | `mir_eval` beat F-measure (±70 ms, first 5 s trimmed) |
| `chords` | MIREX `majmin` duration-weighted recall vs lead-sheet chords |
| `notes` | onset-only note P / R / F (50 ms, ±50 cents) |
| `tab_gt` | string accuracy of `assign_tabs` on ground-truth notes |
| `tab_e2e` | string accuracy of `assign_tabs` on transcribed notes |

```bash
python scripts/benchmark_guitarset.py --split dev --stages key,chords --by-style
python scripts/benchmark_guitarset.py --split test --json out/bench/test.json
python scripts/benchmark_guitarset.py --split dev --sweep-notes   # basic-pitch decoding
python scripts/benchmark_guitarset.py --split dev --sweep-tabs    # A* weights
```

basic-pitch's raw network output is cached in `out/bench-cache/bp/`, so
decoding sweeps don't re-run the network. Results and decisions:
[docs/reports/2026-10-08-guitarset-benchmark.md](reports/2026-10-08-guitarset-benchmark.md).

## 12. Distribution

- Build backend: `hatchling >= 1.21` (declared in
  [pyproject.toml](../pyproject.toml)).
- Console entry point: `music-decoder = "music_decoder.cli.main:main"`.
- Python: `>= 3.11, < 3.13`.
- Packaging surface: `src/music_decoder/` (single namespace).
- Install: `setup.sh` (dev clones), `pipx install ./` (end users),
  or `pip install -e ".[dev]"` in a virtualenv. There is no container
  image; the tool runs directly on the host. `setup.sh` pre-downloads the
  models; with pip/pipx, run `music-decoder fetch-models` once.
- Optional extra `ml` (`pip install -e ".[ml]"`): the composer's two opt-in
  models (§5.3.2). Not installed by `setup.sh` or the default install.

There is no SQLite, no Alembic, no Postgres dependency, and no
persistence layer. The v2 pipeline is stateless: the only on-disk
state is flat-file caching (YouTube WAVs under `<data_dir>/yt_cache/`
and composition output folders).

---

## 13. Conventions

- All shared shapes are frozen dataclasses in
  [types.py](../src/music_decoder/types.py); modules construct, never
  mutate.
- Every long-running stage takes an optional `ProgressCallback` and
  emits at start (`fraction=0.0`) and end (`fraction=1.0`). The library
  doesn't emit fractions in between because the underlying ML models
  are opaque; if you wire one in, keep its emissions monotonic.
- Module-level adapters under each subpackage's `__init__.py` are the
  stable surface. Internals (e.g.
  [chords/recognize.py](../src/music_decoder/chords/recognize.py)) may
  change.
- Lazy imports for heavy ML modules (`demucs`, `basic_pitch`, `madmom`)
  go inside the function that needs them, not at module top.
- Logging via [logging_setup.py](../src/music_decoder/logging_setup.py)
  `get_logger("...")` — JSON output, structured `extra={...}`. No bare
  `print` in library code.

---

## 14. Where to make common changes

- **Add a new tuning preset**: edit
  [tabs/tuning.py](../src/music_decoder/tabs/tuning.py) `PRESETS` and
  add the display name to `TUNING_CHOICES` in the same file; the CLI
  (whose `_TUNINGS` map is built from `TUNING_CHOICES`, with its `Drop-D`
  alias inserted after `Drop D`) and
  [ui/streamlit_app.py](../src/music_decoder/ui/streamlit_app.py) list it.
- **Add a new chord quality**: extend `QUALITIES` in
  [chords/templates.py](../src/music_decoder/chords/templates.py) and
  `CHORD_INTERVALS` in
  [types.py](../src/music_decoder/types.py) (the templates and the composer
  both read that one table),
  add a row to every root in
  [chords/voicings.py](../src/music_decoder/chords/voicings.py), update
  `_QUALITY_PATTERNS` and `_QUALITY_TO_LABEL` in
  [types.py](../src/music_decoder/types.py), update
  `_QUALITY_MAP` in
  [chords/labels.py](../src/music_decoder/chords/labels.py), and add
  the quality to both tables in
  [compose/harmony.py](../src/music_decoder/compose/harmony.py):
  `ESSENTIAL_INTERVALS` (the identity tones that thinning keeps and H1/H2
  check) and `_DEGREE_STEPS` (scale-degree steps used to spell the chord for
  the chord-scale rule). `test_every_chord_quality_has_a_row_in_each_compose_table`
  fails until every table has the row. Then extend `_QUALITY_SUFFIXES` in
  `tests/unit/test_compose_api.py`. The new library shapes must also pass
  two shape audits: `test_every_library_shape_is_faithful_and_playable` in
  `tests/unit/test_chord_detection_voicings.py` (the EADGBE table) and
  `test_every_chord_in_every_preset_tuning_is_faithful_and_playable` in
  `tests/unit/test_compose_voicings.py` (every chord in every preset
  tuning); the composer voices them through `harmony.chord_pcs`. Run
  `pytest -q tests/unit/test_compose_harmony.py tests/unit/test_compose_api.py tests/unit/test_compose_musicality.py tests/unit/test_chord_detection_voicings.py tests/unit/test_compose_voicings.py`.
- **Retune or rebuild the tune engine's statistics (composer v6)**: re-run
  `python scripts/build_tune_stats.py --pop909 ~/.music-decoder/datasets/pop909-hsa/POP909 --out src/music_decoder/compose/data/tune_stats.json [--pilot FILE...]`
  (fetch the dataset with `git clone --depth 1
  https://github.com/Dsqvival/hierarchical-structure-analysis
  ~/.music-decoder/datasets/pop909-hsa`), then run
  `pytest tests/unit/test_compose_tune_gates.py tests/unit/test_compose_tune_corpus.py tests/unit/test_compose_tune_stats.py`.
  The constants that shape the melody are at the top of
  [compose/tune.py](../src/music_decoder/compose/tune.py); change them only to
  bring the gate features (§5.3.3) into the bands, and never edit the bands.
- **Tweak A* weights**: edit `tab_assignment.weights` in
  [`config/hyperparameters.yaml`](../config/hyperparameters.yaml) (re-tune
  with `scripts/benchmark_guitarset.py --sweep-tabs`). `_DEFAULT_WEIGHTS` in
  [tabs/__init__.py](../src/music_decoder/tabs/__init__.py) is only the
  fallback when the YAML can't be loaded; keep it in sync.
- **Check an accuracy change**: run the dev split of
  `scripts/benchmark_guitarset.py` before and after (§11.5); report the
  test split only once the decision is made.
- **Switch chord backend**: edit
  [`config/hyperparameters.yaml`](../config/hyperparameters.yaml)
  `chord_detection.backend` (currently `madmom_deep_chroma`; the
  alternative is `template_hmm`). The public `analyze()` adapter reads
  this at call time.
- **Use a different soundfont**: point `RuntimeConfig.fluidsynth_soundfont`
  at any `.sf2` (or `python scripts/download_soundfont.py --url … --dest …`).
  [synth/__init__.py](../src/music_decoder/synth/__init__.py)
  `render_wav` uses fluidsynth whenever `pyfluidsynth` imports (falling
  back to the bundled TimGM6mb when no configured soundfont exists) and
  the sine synth otherwise. Callers can force a specific
  backend via the optional `backend=` keyword.
- **Change the synthetic regression fixtures**: drop a `.mid` under
  [tests/fixtures/synthetic/](../tests/fixtures/synthetic/) and add
  ground truth in
  [evaluation/fixtures/synthetic.py](../src/music_decoder/evaluation/fixtures/synthetic.py)
  `_SYNTHETIC_GT`. Without a GT entry the fixture is skipped silently.

---

## 15. Open work

- **Auto scale detection inside `compose()`** — infer scale from the
  progression. Deferred.
- **Modal scales** beyond major/minor (Dorian, Mixolydian, Phrygian,
  Lydian). Deferred.
- **Chord progression suggester** — given a key, generate candidate
  progressions. Out of scope.
- **Audio export of `analyze()` results** — render the detected MIDI
  back to WAV for side-by-side playback. Cheap to add.
- **Multi-track output** — separate WAV stems for melody vs
  accompaniment. Cheap to add.
- **Caching of analysis results** — currently re-runs from scratch.
  Could add a content-hash-keyed disk cache of `AnalysisResult`.

---

## 16. References

- DRY/SOLID refactor design (module moves, removed settings):
  [`docs/superpowers/specs/2026-12-02-refactor-dry-solid-design.md`](superpowers/specs/2026-12-02-refactor-dry-solid-design.md)
- mir_eval: <https://github.com/mir-evaluation/mir_eval>
- Spotify basic-pitch: <https://github.com/spotify/basic-pitch>
- Facebook Demucs: <https://github.com/facebookresearch/demucs>
- madmom: <https://github.com/CPJKU/madmom>
- yt-dlp: <https://github.com/yt-dlp/yt-dlp>
- FluidSynth: <https://www.fluidsynth.org/>

---

## 17. Production chain: `productionize()`

Package `music_decoder.productionize` renders a composition as a mastered
instrumental. It is separate from the frozen top-level API: import
`productionize` from the package itself.

### 17.1 Flow

```text
source (Composition | take folder | composer MIDI | Song)
  -> song.py        Song: grid, sections, bass roots, piano + strings notes
  -> mix.py         each bus rendered and levelled alone, then summed
       drums.py       multi-mic kit, pattern on 8th notes, bus compressor
       bass.py        one continuous-phase sine, ducked by the kick
       piano.py       Salamander sampler, pedal + re-strike rules, hall send
       strings.py     FluidSynth CLI, band-limited, faded in
       percussion.py  optional shaker / tambourine / congas
  -> master.py      25 Hz high-pass, glue compressor, 4x soft clipper,
                    look-ahead true-peak limiter, loudness loop, WAV + MP3
  -> qc.py          acceptance checks on the WAV and the decoded MP3
```

The `pop-rap` style (`ProductionConfig(style="pop-rap")`) takes a
second path through the same package. `poprap.py` reads the composer
file once (`read_composer_parts`, shared with the boom-bap song reader)
and lays its pass over the pop-rap form as data: sections, drum hits, pad
events and note lists. `poprap_mix.py` renders each of six stems (`drums`,
`808`, `pad`, `pluck`, `fx`, `lead`) from that data, with the instruments
synthesized in code (the guitar lead is the one exception: FluidSynth
plays the installed soundfont). The mix then goes through the same
`master.py` and `qc.py`; the checks that compare against a reference
master report only values for a song without one. The two styles share
the export step in `api.py`, and the boom-bap path is unchanged. For
pop-rap, `poprap_mix.py` rolls the drums and fx off above 16 kHz (the
bright low-pass); after the MP3 is encoded, `api.py` measures its true
peak and, if it is too close to the ceiling, masters again with a lower
one (at most 3 times, recorded as `mp3_guard_passes`); and `qc.py`
reports the beat jitter without checking it, because a beat tracker is
unreliable on half-time trap.

### 17.2 Modules

| Module | Holds |
|---|---|
| `config.py` | Every level, EQ band and time constant, as frozen dataclasses; the Hisaab grid, form and reference values |
| `dsp.py` | RBJ biquads, Butterworth filters, block compressor, synthetic reverb, oversampling; `onset_start` (first sample above a threshold, minus a pre-roll) and `as_stereo` |
| `samples.py` | Sample sources pinned to a commit, download, loading, resampling, round robin |
| `song.py` | `Song`, the composer-to-form layout (`song_from_midi`, `song_from_composition`), the manifest reader; re-exports what moved to `take.py` and `hisaab.py` |
| `take.py` | `TakeInfo` (frozen: tempo, progression, scale, title, key; `with_overrides`), `read_take` (a take's manifest values), key tags (`parse_key_tag`) and the take title |
| `hisaab.py` | The Hisaab reference song: its notes (from the final note file when given, else rebuilt from the written description) and `hisaab_song()`; its grid, form and reference values stay in `config.py` |
| `verse.py` | Verse writing: per-bar harmony, voice-led piano voicings, the guide-line search, the hook skeleton |
| `instruments/` | One module per element; each returns an unlevelled stereo bus. `fluid.py` is the one FluidSynth renderer (`write_midi`, `render_notes`); the strings go through it |
| `mix.py` | Bus levels (verse RMS), mono low end, air shelf, fade-out |
| `master.py` | The master chain and export |
| `qc.py` | Measurements and the pass/fail report; `run_qc` concatenates private check-group functions, each returning a list of `Check` |
| `poprap.py` | The pop-rap song as data: form, drum hits, pad events, note lists |
| `poprap_mix.py` | The pop-rap stems, their levels and the mix |
| `api.py` | `productionize()` and `Production`; one frozen `_Delivery` per style (tail, drum grid, jitter check, section joins, MP3 guard) and one `_metadata` for both styles |

Levels are RMS over the verse sections. A `Song` without verses falls
back to its full-drum sections, then to all sections.

### 17.3 Decisions worth knowing

- **Notes come from the song, sound from the config.** A different song
  is a different `Song`; a different sound is a different
  `ProductionConfig`. No module hard-codes a level.
- **Composer layout.** The composer writes one pass over its
  progression, ending on a ringing chord. Each section replays that
  pass. Verses replace the accompaniment with one rolled, held chord
  per bar (the distinct accompaniment pitches of the bar), because
  repeated short chord stabs were rejected in listening.
- **Verse styles** (`--verse`, `ComposerArrangeConfig.verse_style`). The
  voice-led voicing per bar is the right-hand set of chord tones (always
  the third and seventh, no two a semitone apart, G3-A4) that moves the
  fewest semitones from the previous bar, solved once around the loop.
  The guide line is a Viterbi search over each bar's chord tones and
  in-scale ninth: steps cost nothing, repeats and leaps cost more,
  returning to the note of two bars before costs 0.6, thirds and sevenths
  are preferred, and the last note must lead back to the first. Under a
  skeleton melody the voicing is capped a minor third below the tune.
  `build` is the default (rated best by ear on the QA takes); `held`
  reproduces the original verse exactly.
- **Mono low end is zero-phase.** The low band is taken with
  `sosfiltfilt`. With a causal low-pass, `mix - low + mean(low)` leaves
  most of the stereo difference below the crossover in place (the
  phase shift stops the subtraction from cancelling). Every other
  filter is causal.
- **Octave bands are measured on the mono sum** from a Hann short-time
  spectrum (2048 points), after matching the mono sum to -10 LUFS. This
  reproduces the reference values of the Hisaab master within about
  1 dB per band; a stereo or filter-bank measurement of the same audio
  reads 2 to 9 dB differently in some bands.
- **The beat tracker starts from the expected tempo.** With librosa's
  default 120 BPM prior, a slow backbeat with 8th-note hats reads as
  double time. For songs without a reference master, half and double
  time also pass.
- **A take's values are read once.** `take.read_take(manifest)` returns a
  frozen `TakeInfo`; the caller's `--progression` and `--key` replace its
  values through `with_overrides`, and the song builders get it as keyword
  arguments. A take that does not record its tempo, progression or scale leaves
  them `None`, so the song builders read the tempo from the file and the chords
  from the accompaniment; `read_take` always sets `title` and `key` (without a
  scale, `title` is `"Composition"` and `key` is `""`).
- **Sample URLs are pinned to a commit** of each sample repository, and
  a download is accepted only if it starts with a FLAC or WAV header.

### 17.4 Tests

`tests/unit/test_productionize_*.py` run offline on generated samples
(`tests/productionize_helpers.py`), including one end-to-end render.
`tests/integration/test_productionize_e2e.py` renders the reference
song and a composer take with the real samples, and a pop-rap song
with each lead, and requires every acceptance check to pass (for pop-rap
also the drums' and 808's energy shares in the hooks); it needs ffmpeg,
fluidsynth and network on its first run (~180 MB of samples, ~2.7 GB of
memory per render), so it is opt-in: `make test-production` (or
`MUSIC_DECODER_PRODUCTION_E2E=1`). `make test` skips it.
