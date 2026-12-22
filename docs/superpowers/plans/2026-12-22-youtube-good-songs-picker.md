# Composer v9: YouTube good-songs corpus and retrained picker — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a resumable pipeline that collects about 10,000 YouTube songs passing the good-song bar (half Hindi), extracts their sung melodies as `Song` records without keeping audio, and retrains the phrase-model picker (and, as a second arm, the tune tables) on POP909 plus that corpus, ready for a blind listening round.

**Architecture:** A new package `music_decoder.corpus` holds one module per pipeline stage (state store, candidates, rating, download, analysis, extraction, phrases and gates, reference evaluation), all driven by one script, `scripts/youtube_corpus.py`, whose stages resume from a SQLite state file. The heavy stage keeps only non-audio analysis (`.npz`); the cheap stage turns analysis into `tune_corpus.Song` records (`.json`) and can be re-run at will. Training reuses `phrase_train` and `tune_corpus` with a songs-in API and an "aim" set; `compose` selects new model files through two environment variables.

**Tech Stack:** Python 3.11, yt-dlp, requests, Demucs (`htdemucs`), librosa `pyin`, basic-pitch, madmom, mir_eval, torch (MPS), SQLite (stdlib), pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-youtube-good-songs-picker-design.md`

## Global Constraints

- Good-song bar: `likes >= 100 * max(dislikes, 1)` and `views >= 50_000` (spec 4.2).
- Return YouTube Dislike: at most **10,000 lookups per UTC day**, counted in the state store; generic User-Agent `music-decoder-corpus/0.1` (no personal details in any request).
- Downloads: at most **1,000 per UTC day**, random gap between downloads; **no cookies unless the `--cookies-from-browser BROWSER[:PROFILE]` option is given**; a bot-block error stops the run with exit code 3 and a message asking which browser and account to use.
- **No audio kept.** Every downloaded file and stem lives in a per-song temporary directory under the data root's `tmp/`, deleted when the song's step ends (success or failure) and swept at every start.
- Data root default `~/.music-decoder/datasets/youtube-good/` (`state.sqlite`, `analysis/<id>.npz`, `songs/<id>.json`, `eval/`, `tmp/`); every script takes `--root` to override. Nothing under it is ever committed.
- Mix buckets: `"hindi"` and `"world"`; target 50/50, the Hindi share may fall to 30% (spec 4.1).
- Video duration kept: 120–420 s.
- Title drops (case-insensitive, data file): live, remix, slowed, reverb, sped up, nightcore, 8d, lofi / lo-fi, karaoke, instrumental, jukebox, mashup, nonstop, full album, hour(s) long.
- Song record names: `yt-<videoId>`; POP909 names stay as they are.
- Meter: only 4/4 songs enter the corpus.
- The writer and every guitar guarantee of `compose` are untouched; defaults of `compose` do not change in this plan.
- Run tests with `PYTHONPATH=src /Users/shubhojeet/Projects/music-decoder/.venv/bin/python -m pytest`. No test touches the network or downloads a model: network, yt-dlp, Demucs, pyin and basic-pitch are faked at the module boundary.
- Code style: ruff (line length 100), typed signatures, the package's existing error types (`music_decoder.errors`).

## Review Focus

1. **An instrumental or near-instrumental video passes the bar** (fingerstyle covers rate well) — the gates must drop it as `coverage`, not train on noise from the vocal stem. Test in Task 7.
2. **The beat tracker reports double or half tempo** — extraction must fold the beat grid into 60–160 bpm before building the sixteenth grid, or every bar holds twice or half the notes. Test in Task 6.
3. **The rating service answers 404, `deleted`, 429 or a timeout** — 404/deleted mark the video `unavailable` for good; 429 and timeouts back off and leave it unrated; none of them counts as failing the bar. Test in Task 3.
4. **The process is killed mid-song** — on the next start leftover `tmp/` folders are deleted and the song is retried (at most 2 attempts in all). Test in Task 8.
5. **Devanagari and mixed-script titles** — the dedupe key keeps Devanagari letters and treats "Tum Hi Ho | Aashiqui 2" and "Tum Hi Ho (Official Video) - Aashiqui 2" as the same song. Test in Task 2.

---

### Task 1: State store and song records

**Files:**
- Create: `src/music_decoder/corpus/__init__.py`, `src/music_decoder/corpus/state.py`, `src/music_decoder/corpus/record.py`
- Test: `tests/unit/test_corpus_state.py`, `tests/unit/test_corpus_record.py`

**Interfaces:**
- Produces:
  - `DEFAULT_ROOT: Path` (`~/.music-decoder/datasets/youtube-good`), `def layout(root: Path) -> Layout` with `Layout(root, state, analysis, songs, eval, tmp)` paths, creating the folders.
  - `class Status(StrEnum)`: `CANDIDATE, UNAVAILABLE, FAILED_BAR, PASSED, DUPLICATE, DOWNLOAD_FAILED, ANALYSIS_FAILED, ANALYZED, GATED_OUT, EXTRACTED`.
  - `class State` over SQLite: `open(path) -> State`; `add_candidates(rows: Iterable[Candidate]) -> int` (new rows only); `next_unrated(limit: int) -> list[str]`; `record_rating(video_id, views, likes, dislikes, passed: bool) -> None`; `mark(video_id, status: Status, reason: str | None = None) -> None`; `bump_attempts(video_id) -> int`; `next_to_fetch(bucket: str, limit: int) -> list[str]` (PASSED, attempts < 2, best-viewed per `norm_key`, others set DUPLICATE); `count_today(kind: Literal["rating","download"]) -> int` and `log_today(kind) -> None` (UTC day); `counts() -> dict[str, dict[str, int]]` (bucket → status → n); `get(video_id) -> Row`.
  - `@dataclass(frozen=True) Candidate(video_id, bucket, title, channel, duration_s: float | None, query, norm_key)`.
  - `record.py`: `song_to_dict(song: Song, extra: Mapping[str, Any]) -> dict`, `song_from_dict(d) -> tuple[Song, dict]`, `write_record(path, song, extra)`, `read_records(folder: Path) -> dict[str, Song]` (name → Song, sorted by name). JSON is UTF-8, keys sorted, `Chord.pcs` as a sorted list.

- [ ] **Step 1: Write the failing tests**

```python
def test_candidates_insert_once_and_rate(tmp_path):
    st = State.open(tmp_path / "s.sqlite")
    c = Candidate("abcdefghijk", "hindi", "T", "C", 200.0, "q", "t")
    assert st.add_candidates([c, c]) == 1
    assert st.next_unrated(10) == ["abcdefghijk"]
    st.record_rating("abcdefghijk", 60_000, 1_000, 5, passed=True)
    assert st.next_unrated(10) == [] and st.get("abcdefghijk").status == Status.PASSED

def test_next_to_fetch_keeps_best_viewed_per_song(tmp_path):
    # two PASSED rows with one norm_key, views 70_000 and 90_000 -> only the 90_000 one is returned,
    # the other becomes DUPLICATE; a row with attempts == 2 is never returned

def test_daily_counters_reset_by_utc_day(tmp_path, monkeypatch):
    # log_today("rating") three times -> count_today("rating") == 3; patch the clock to the next UTC day -> 0

def test_state_survives_reopen(tmp_path): ...

def test_record_round_trip(tmp_path):
    song = Song(name="yt-abcdefghijk", keys=((9, "minor"),), tempo=92,
                phrases=(("A", 0, 4), ("A", 4, 4)), notes=(SongNote(0, 4, 69),),
                chords=(Chord(0, 16, frozenset({9, 0, 4})),), bar_keys=((9, "minor"),) * 8)
    write_record(tmp_path / "yt-abcdefghijk.json", song, {"bucket": "hindi"})
    assert read_records(tmp_path) == {"yt-abcdefghijk": song}
```

- [ ] **Step 2: Run to verify they fail** — `pytest tests/unit/test_corpus_state.py tests/unit/test_corpus_record.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement** `state.py` (one `videos` table keyed by `video_id` with the Candidate fields plus `views, likes, dislikes, status, reason, attempts, updated_at`; one `daily(kind, day, n)` table; WAL mode; every write commits) and `record.py`.
- [ ] **Step 4: Run to verify they pass.**
- [ ] **Step 5: Commit** — `feat(corpus): state store and song records`

### Task 2: Candidate search

**Files:**
- Create: `src/music_decoder/corpus/candidates.py`, `src/music_decoder/corpus/data/queries.json`, `src/music_decoder/corpus/data/title_drops.txt`
- Test: `tests/unit/test_corpus_candidates.py`

**Interfaces:**
- Consumes: `Candidate`, `State.add_candidates` (Task 1).
- Produces: `def expand_queries(spec: Mapping[str, Any], bucket: str, *, broaden: bool = False) -> list[str]` (deterministic order); `def norm_key(title: str, channel: str) -> str`; `def keep_title(title: str, drops: Sequence[re.Pattern[str]]) -> bool`; `def search(query: str, n: int, *, runner: SearchRunner = ytdlp_flat_search) -> list[dict]`; `def collect(state: State, bucket: str, *, per_query: int = 100, broaden: bool = False, runner=...) -> int` (new candidates added; skips queries already run, recorded in the state store's `queries` table — add it in this task).
- `queries.json` holds, per bucket, `templates` (with `{year}`, `{genre}`, `{label}` slots), the fills, `years` (2000–2026) and `broaden_years` (1990–1999 for `hindi`). Hindi fills cover Bollywood film songs, Hindi pop, Hindi indie and the big Indian label channels; world fills cover pop, rock, r&b, rap, indie, acoustic, country, latin, k-pop.

- [ ] **Step 1: Write the failing tests**

```python
def test_norm_key_same_song_across_uploads():
    a = norm_key("Tum Hi Ho | Aashiqui 2", "T-Series")
    b = norm_key("Tum Hi Ho (Official Video) - Aashiqui 2", "T-Series")
    assert a == b

def test_norm_key_keeps_devanagari():
    assert "तुम" in norm_key("तुम ही हो | आशिकी 2", "T-Series")

def test_keep_title_drops_marked_versions():
    drops = load_drops()
    assert not keep_title("Kesariya (Slowed + Reverb)", drops)
    assert not keep_title("Arijit Singh Live in Concert", drops)
    assert keep_title("Kesariya - Brahmastra | Official Video", drops)

def test_collect_filters_duration_and_skips_run_queries(tmp_path):
    # fake runner returns entries with duration 90, 200, None, 500 -> 200 and None kept (None checked at download);
    # calling collect twice runs each query once

def test_expand_queries_is_deterministic_and_broadens():
    spec = load_queries()
    assert expand_queries(spec, "hindi") == expand_queries(spec, "hindi")
    assert len(expand_queries(spec, "hindi", broaden=True)) > len(expand_queries(spec, "hindi"))
```

- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.** `norm_key`: NFKC, lowercase, drop bracketed text, drop the words official, video, audio, lyrical, lyrics, full song, hd, 4k, ft./feat. and what follows them, split on `|`, `-` and `–`, sort the remaining parts and join (so part order does not matter), keep every Unicode letter and digit. `ytdlp_flat_search` uses `yt_dlp.YoutubeDL({"extract_flat": True, "quiet": True})` on `ytsearch{n}:{query}` and returns `id, title, channel, duration`.
- [ ] **Step 4: Run to verify they pass.**
- [ ] **Step 5: Commit** — `feat(corpus): candidate search with query lists and title filters`

### Task 3: Rating against the good-song bar

**Files:**
- Create: `src/music_decoder/corpus/rating.py`
- Test: `tests/unit/test_corpus_rating.py`

**Interfaces:**
- Consumes: `State.next_unrated`, `record_rating`, `mark`, `count_today`, `log_today` (Task 1).
- Produces: `DAILY_LOOKUPS = 10_000`; `def passes(views: int, likes: int, dislikes: int) -> bool`; `def fetch_votes(video_id: str, *, session: requests.Session) -> Votes | None` (`None` for 404 or `deleted`); `class RateLimited(Exception)`; `def rate(state: State, *, limit: int | None = None, session=..., sleep=time.sleep) -> RateReport` (stops at the daily cap; `RateReport(looked_up, passed, unavailable, stopped_for: str | None)`).

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("views,likes,dislikes,ok", [
    (50_000, 100, 0, True), (49_999, 10_000, 0, False), (60_000, 9_999, 100, False),
    (60_000, 10_000, 100, True), (60_000, 99, 0, False)])
def test_passes(views, likes, dislikes, ok):
    assert passes(views, likes, dislikes) is ok

def test_rate_stops_at_daily_cap(tmp_path): ...          # count_today already 9_999 -> exactly one lookup
def test_404_and_deleted_mark_unavailable(tmp_path): ... # status UNAVAILABLE, not FAILED_BAR
def test_429_backs_off_and_leaves_unrated(tmp_path):
    # fake session: 429, 429, 200 -> sleep called with 60 then 120; the video ends rated
def test_timeout_leaves_video_unrated(tmp_path): ...     # after 5 failed tries the run stops, stopped_for == "network"
def test_requests_carry_generic_user_agent(tmp_path): ...
```

- [ ] **Step 2–4:** fail, implement (GET `https://returnyoutubedislikeapi.com/votes?videoId=<id>`, fields `viewCount`, `likes`, `dislikes`, `deleted`; at least 0.3 s between calls; backoff 60 s doubling to at most 3,600 s), pass.
- [ ] **Step 5: Commit** — `feat(corpus): rate candidates against the good-song bar`

### Task 4: Download without keeping audio

**Files:**
- Modify: `src/music_decoder/ingest/youtube.py`
- Create: `src/music_decoder/corpus/download.py`
- Test: `tests/unit/test_ingest_youtube.py` (extend), `tests/unit/test_corpus_download.py`

**Interfaces:**
- Produces in `ingest/youtube.py`: `fetch_audio(url, *, cache_dir, cookies_from_browser: tuple[str, str | None] | None = None) -> Path` (existing behaviour unchanged when the new argument is omitted; when given, sets yt-dlp's `cookiesfrombrowser` to `(browser, profile, None, None)`); `class BotBlocked(YouTubeError)` raised when the error text contains "not a bot" or "Sign in to confirm".
- Produces in `corpus/download.py`: `DAILY_DOWNLOADS = 1_000`; `def parse_cookie_option(text: str | None) -> tuple[str, str | None] | None` (`"chrome:Profile 2"` → `("chrome", "Profile 2")`); `@contextmanager def song_tmp(layout: Layout, video_id: str) -> Iterator[Path]` (creates `tmp/<id>/`, always removes it); `def sweep_tmp(layout) -> int`; `def download(video_id, dest: Path, *, cookies=None, fetch=fetch_audio) -> Path` (raises `DurationOutOfRange` outside 120–420 s, measured from the file).

- [ ] **Step 1: Write the failing tests** — cookie option parsing; `song_tmp` removes the folder after an exception; `sweep_tmp` deletes leftovers; yt-dlp options carry `cookiesfrombrowser` only when asked (fake `YoutubeDL`); a "Sign in to confirm you're not a bot" error raises `BotBlocked`; a 100 s file raises `DurationOutOfRange`.
- [ ] **Step 2–4:** fail, implement, pass. Existing `test_ingest_youtube.py` tests still pass.
- [ ] **Step 5: Commit** — `feat(corpus): downloads into throwaway folders, cookies only on request`

### Task 5: Heavy analysis (audio → non-audio `.npz`)

**Files:**
- Create: `src/music_decoder/corpus/analysis.py`
- Modify: `src/music_decoder/separation/demucs.py` (add vocals separation beside `isolate_guitar`)
- Test: `tests/unit/test_corpus_analysis.py`

**Interfaces:**
- Produces in `separation/demucs.py`: `def separate_vocals(samples, sr) -> tuple[np.ndarray, np.ndarray]` (vocals, accompaniment = mix − vocals) using Demucs `htdemucs` (4 stems) on MPS when available.
- Produces in `corpus/analysis.py`: `ANALYSIS_VERSION = 1`; `@dataclass(frozen=True) class Analysis` with `video_id, duration_s, contour_hop_s: float, f0_midi: float32[T] (NaN unvoiced), voiced_prob: uint8[T] (0–255), bp_notes: float32[N, 4] (start_s, end_s, midi, amplitude), beat_times_s, downbeat_times_s, meter: int, tempo_bpm, key_tonic_pc, key_mode, key_margin, chords: list[(start_s, end_s, root_pc | -1, quality)]`; `def analyze(wav: Path, video_id: str, *, steps: AnalysisSteps = DEFAULT_STEPS) -> Analysis`; `def save_analysis(a, path)`, `def load_analysis(path) -> Analysis` (`np.savez_compressed`, `allow_pickle=False`, JSON meta).
- Steps, each replaceable for tests via `AnalysisSteps`: vocals (`separate_vocals`); contour (`librosa.pyin` on the vocals at 16 kHz, fmin 65 Hz, fmax 1,047 Hz, hop 10 ms, then a 5-frame median filter on f0); bp_notes (basic-pitch on the vocals); beats (`dsp.beats_madmom.track_beats_madmom` on the mix, meter from its downbeats); key (`key.estimate_key` on the accompaniment's chroma with samples); chords (`chords.api.detect_chords` on the accompaniment, the package's hyperparameters).

- [ ] **Step 1: Write the failing tests** — `analyze` with fake steps returns an `Analysis` with the fakes' values; save/load round-trips exactly, including NaNs; a saved file holds no array longer than `T` frames and no audio-rate array (assert every array's length is `<= duration_s / contour_hop_s + 1` or ≤ 10,000 rows); an analysis of 210 s is under 400 KB on disk.
- [ ] **Step 2–4:** fail, implement, pass.
- [ ] **Step 5: Commit** — `feat(corpus): analysis of vocal contour, beats, key and chords`

### Task 6: Cheap extraction (`Analysis` → `Song` without phrases)

**Files:**
- Create: `src/music_decoder/corpus/extract.py`
- Test: `tests/unit/test_corpus_extract.py`

**Interfaces:**
- Consumes: `Analysis` (Task 5), `tune_corpus.Song, SongNote, Chord` and `compose.harmony.chord_pcs`.
- Produces: `NoteMethod = Literal["contour", "basic-pitch"]`; `@dataclass(frozen=True) Grid(times_s: float64[S + 1], first_downbeat: int, tempo_bpm: float)` — the start time of each sixteenth from the first downbeat at or before the first voiced frame, plus one end time; `def fold_tempo(beat_times_s) -> np.ndarray` (drops every other beat while the median tempo > 160 bpm, inserts midpoints while < 60 bpm); `def build_grid(a: Analysis) -> Grid`; `def notes_from_contour(a, grid) -> list[SongNote]`; `def notes_from_basic_pitch(a, grid) -> list[SongNote]`; `def chords_on_grid(a, grid) -> tuple[Chord, ...]`; `def extract(a: Analysis, method: NoteMethod) -> Song` (`phrases=()`, `keys=((tonic, mode),)`, `bar_keys` the key for every bar, `tempo=round(grid.tempo_bpm)`, `name=f"yt-{a.video_id}"`).
- `notes_from_contour`: each sixteenth slot takes the median of its frames' f0 when at least half its frames have `voiced_prob >= 128`, rounded to a semitone, else rest; runs of equal slot pitch merge into one note, split where voicing drops below 128 for at least 30 ms; no note crosses a bar line (split at the bar).
- `notes_from_basic_pitch`: where notes overlap keep the louder; snap onset and offset to the nearest sixteenth; drop notes shorter than one sixteenth after snapping; split at bar lines.
- `chords_on_grid`: one chord per beat, the segment covering the beat's midpoint, `pcs = frozenset(chord_pcs(...))`, no-chord as `frozenset()`; equal neighbours merged.

- [ ] **Step 1: Write the failing tests**

```python
def test_fold_tempo_halves_double_time():
    beats = np.arange(0, 60, 60 / 180)                    # 180 bpm
    assert 85 < 60 / np.median(np.diff(fold_tempo(beats))) < 95

def test_contour_steady_pitch_becomes_one_note():
    # a synthetic Analysis at 100 bpm, f0 = 69.2 for exactly one beat from the first downbeat
    song = extract(a, "contour")
    assert [(n.onset, n.duration, n.pitch) for n in song.notes] == [(0, 4, 69)]

def test_short_ornament_does_not_make_a_note(): ...       # a 40 ms excursion to 71 inside a 69 beat -> one note 69
def test_repeated_pitch_split_by_voicing_gap(): ...        # 69, 50 ms unvoiced, 69 -> two notes
def test_note_split_at_bar_line(): ...
def test_basic_pitch_overlap_keeps_louder(): ...
def test_chords_merge_equal_neighbours_and_no_chord_is_empty(): ...
```

- [ ] **Step 2–4:** fail, implement, pass.
- [ ] **Step 5: Commit** — `feat(corpus): melody, chords and key on the sixteenth grid`

### Task 7: Phrase labels and quality gates

**Files:**
- Create: `src/music_decoder/corpus/phrases.py`, `src/music_decoder/corpus/gates.py`
- Modify: `src/music_decoder/compose/tune_corpus.py` (make `_window_starts` public as `window_starts`, keeping the old name as an alias for its callers)
- Test: `tests/unit/test_corpus_phrases.py`, `tests/unit/test_corpus_gates.py`

**Interfaces:**
- Consumes: `Song` from Task 6, `phrase_tokens.figure_hashes`, `tune_corpus.window_starts`.
- Produces: `def label_phrases(song: Song) -> Song` (returns the song with `phrases` filled); `@dataclass(frozen=True) GateConfig(meter: int = 4, max_tempo_drift: float = 0.10, min_coverage: float = 0.6, min_key_margin: float = 0.0, min_windows: int = 2, pitch_lo: int = 45, pitch_hi: int = 84)`; `@dataclass(frozen=True) GateResult(passed: bool, reasons: tuple[str, ...], measures: dict[str, float])`; `def check(song: Song, a: Analysis, cfg: GateConfig = GateConfig()) -> GateResult`. Reasons are exactly `meter`, `tempo_drift`, `coverage`, `key_margin`, `windows`, `range`.
- Phrase rule: bars from the first bar with a note to the last; a phrase starts at the first such bar, at any bar entered after a rest of at least 4 sixteenths, and after 4 bars without a start; a phrase with no notes gets the lower-case letter `x`; a melodic phrase gets the letter of the first earlier melodic phrase whose first-bar figure (`figure_hashes` over its first 6 notes) is equal, else the next unused capital.
- Gate measures: `tempo_drift = std(diff(beats)) / median(diff(beats))`; `coverage` = share of bars between the first and last note holding a note; `range` fails when the 5th–95th percentile of pitches leaves `[pitch_lo, pitch_hi]`; `windows` counts `window_starts`.

- [ ] **Step 1: Write the failing tests** — `label_phrases` on an 8-bar tune of two equal 4-bar halves gives `(("A",0,4),("A",4,4))`; a rest of one beat before bar 3 starts a phrase there; an empty middle bar run gives an `x` phrase; `check` on a song with notes in 3 of 16 bars fails with `("coverage",)` (Review Focus 1); a 3/4 analysis fails `meter`; a song with one eight-bar window fails `windows`; a clean synthetic song passes with all measures present.
- [ ] **Step 2–4:** fail, implement, pass; existing `test_compose_tune_corpus.py` still passes.
- [ ] **Step 5: Commit** — `feat(corpus): phrase labels and quality gates`

### Task 8: The pipeline script

**Files:**
- Create: `scripts/youtube_corpus.py`, `src/music_decoder/corpus/pipeline.py`
- Test: `tests/unit/test_corpus_pipeline.py`

**Interfaces:**
- Consumes: Tasks 1–7.
- Produces (`pipeline.py`): `def fetch_one(state, layout, video_id, *, cookies, download=..., analyze=...) -> Status` (bump attempts; download into `song_tmp`; analyze; save `.npz`; mark ANALYZED, or DOWNLOAD_FAILED / ANALYSIS_FAILED with the reason; `BotBlocked` propagates); `def extract_all(state, layout, *, method: NoteMethod, gates: GateConfig, only_new: bool) -> dict[str, int]` (writes `songs/yt-<id>.json` with extra `{bucket, views, likes, dislikes, method, gates}` or marks GATED_OUT with reasons; re-runnable over every ANALYZED/EXTRACTED/GATED_OUT song when `only_new=False`); `def pick_bucket(counts) -> str` (the bucket with the lower share of EXTRACTED songs; `hindi` on a tie); `def run(state, layout, *, target: int = 10_000, cookies, method, gates, clock, sleep) -> RunReport` (loops: collect when fewer than 2,000 candidates are unrated — from the bucket `pick_bucket` names, moving the Hindi bucket to `broaden=True` once its normal queries are all run — rate up to the daily cap, fetch from `pick_bucket` up to the daily cap with a random 5–30 s gap, extract each fetched song; stops at `target` EXTRACTED songs, when every query list including the broadened Hindi years is exhausted and nothing is left to rate or fetch, or on `BotBlocked` → exit code 3); `def status_text(state) -> str`.
- Script subcommands, each with `--root`: `search --bucket {hindi,world} [--broaden]`, `rate [--limit N]`, `fetch [--limit N] [--cookies-from-browser B[:P]]`, `extract [--method {contour,basic-pitch}] [--all]`, `run [--target N] [--method ...] [--cookies-from-browser ...]`, `status`, `listen --n 20 --out DIR`, `eval-reference --hooktheory FILE --n 200` (Task 9). `--method` default comes from `corpus/data/method.json` (written by the reference evaluation; `"contour"` until then). Every start runs `sweep_tmp`.
- `listen`: for `n/2` Hindi and `n/2` world EXTRACTED songs (seeded choice), render 16 bars from the song's first melodic phrase as solo piano (MIDI through `synth.render_wav`) to `DIR/<n>-<bucket>-<id>.wav`, and write `DIR/index.md` with each song's title and `https://www.youtube.com/watch?v=<id>&t=<seconds of that bar>`.

- [ ] **Step 1: Write the failing tests** — with fake download/analyze: a crash inside `analyze` leaves no `tmp/` folder and marks ANALYSIS_FAILED; the next `fetch_one` retries and a third try is never made (Review Focus 4); a stale `tmp/x/` from a killed run is removed at start; `run` with fakes stops at `target`; `BotBlocked` stops `run` and the script exits 3 with a message naming `--cookies-from-browser`; `pick_bucket` balances; `extract_all(only_new=False)` rewrites records after a method change.
- [ ] **Step 2–4:** fail, implement, pass.
- [ ] **Step 5: Commit** — `feat(corpus): resumable pipeline script`

### Task 9: Reference evaluation (measurement only)

**Files:**
- Create: `src/music_decoder/corpus/reference.py`
- Test: `tests/unit/test_corpus_reference.py`

**Interfaces:**
- Consumes: `download`, `analyze`, `extract` (Tasks 4–6), the Hooktheory JSON (`Hooktheory.json.gz` from the Sheet Sage data release).
- Produces: `def load_reference(path: Path, n: int, seed: int = 909) -> list[RefSection]` (TEST split, tags include `MELODY`, `AUDIO_AVAILABLE`, `REFINED_ALIGNMENT`, none of `TEMPO_CHANGES`/`METER_CHANGES`/`KEY_CHANGES`, 4 beats per bar, YouTube id present; seeded sample); `RefSection(key, video_id, notes_s: list[(onset_s, offset_s, midi)])` with beats mapped to seconds by linear interpolation over the refined alignment and `midi = 60 + 12 * octave + pitch_class`; `def score(ref: RefSection, est: Song, grid: Grid) -> float` (note F-measure by `mir_eval.transcription.precision_recall_f1_overlap`, onset tolerance one sixteenth at the section's tempo, pitch tolerance 50 cents, `offset_ratio=None`, estimates limited to the reference span ± 1 s, the reference shifted by the whole number of octaves that best matches the estimate's median pitch); `def evaluate(sections, layout, *, methods) -> dict` (per-method mean F, n, per-section rows; written to `eval/report.json`; when the best mean F ≥ 0.5 writes `corpus/data/method.json` with that method).
- The eval keeps its analyses under `eval/analysis/` and never adds records to `songs/`.

- [ ] **Step 1: Write the failing tests** — beat-to-second mapping over a two-point alignment; octave fold; `score` is 1.0 for an estimate equal to the reference and 0.0 for one shifted by a whole tone; `evaluate` with fakes writes `method.json` only when F ≥ 0.5.
- [ ] **Step 2–4:** fail, implement, pass.
- [ ] **Step 5: Commit** — `feat(corpus): reference evaluation of melody extraction`

### Task 10: Training on POP909 plus the corpus, aimed at the corpus

**Files:**
- Modify: `src/music_decoder/compose/phrase_train.py`, `src/music_decoder/compose/phrase_model.py`, `src/music_decoder/compose/tune_stats.py`, `scripts/train_phrase_model.py`, `scripts/build_tune_stats.py`
- Test: `tests/unit/test_compose_phrase_train.py`, `tests/unit/test_compose_phrase_model.py`, `tests/unit/test_compose_tune_stats.py` (extend)

**Interfaces:**
- Produces:
  - `phrase_train.build_songs(songs: Mapping[str, Song], out: Path, *, aim: Callable[[str], bool] | None, sources: Sequence[str], licence: str, arch, steps, seed, temperature, nucleus, figure_length, device=None) -> PhraseMeta` — today's `build` body over given songs; the surprise target (median, IQR per mode) comes from held-out songs with `aim(name)` true; a mode with fewer than 30 aimed windows falls back to every held-out song of that mode and says so in `meta.aim`. `build(root, out, ...)` keeps its signature and calls `build_songs` with POP909's songs, `aim=None`, today's `SOURCES` and `LICENCE`.
  - `PhraseMeta.aim: str = "all held-out songs"` (a defaulted last field, so today's weights still load).
  - `phrase_model.WEIGHTS_ENV = "MUSIC_DECODER_PHRASE_MODEL"`; `load_phrase_model(None)` reads the path from that variable when set.
  - `tune_stats.STATS_ENV = "MUSIC_DECODER_TUNE_STATS"`; `load_tune_stats()` reads that file when set.
  - `scripts/train_phrase_model.py --youtube SONGS_DIR` and `scripts/build_tune_stats.py --youtube SONGS_DIR` add `read_records(SONGS_DIR)`; with `--youtube`, the trainer's aim is `name.startswith("yt-")`, sources add `"YouTube songs passing the good-song bar (>=100:1 likes:dislikes, >=50,000 views, Return YouTube Dislike), melodies extracted locally; N songs"` and the licence string reads `"POP909: MIT; YouTube-derived melodies: not redistributed"`.
- [ ] **Step 1: Write the failing tests** — `build_songs` on a tiny synthetic corpus (2 layers, d 16, 20 steps, CPU) whose aimed songs are denser than the rest gives a surprise target equal to the aimed held-out windows' median; today's shipped `phrase_model.npz` still loads (meta without `aim`); with the environment variable set, `load_phrase_model()` loads the other file; with `MUSIC_DECODER_TUNE_STATS` set, `load_tune_stats()` returns that file's stats (clear the cache in the test).
- [ ] **Step 2–4:** fail, implement, pass; the whole existing compose suite still passes.
- [ ] **Step 5: Commit** — `feat(compose): train the picker on extra songs and aim it at them`

### Task 11: Blind round script

**Files:**
- Create: `scripts/blind_round.py`, `scripts/data/blind_round_pieces.json`
- Test: `tests/unit/test_blind_round.py`

**Interfaces:**
- Consumes: `compose_with_options` (fingerstyle, tune engine, phrase pick, 200 candidates — today's defaults), the environment variables of Task 10.
- Produces: `def plan_round(pieces: Sequence[Piece], arms: Mapping[str, Mapping[str, str]], seed: int) -> list[Clip]` (one clip per piece and arm, the same seed for every arm of a piece, a seeded shuffle into `clip-01 …`); `def render_round(clips, out: Path) -> None` — each clip composed in a subprocess with its arm's environment (the loaders cache), its WAV converted to MP3 with ffmpeg, `key.json` (clip → arm, piece) and `ratings.md` (one line per clip, blank score) written to `out`.
- `blind_round_pieces.json`: 8 pieces (4 major, 4 minor), each `{scale, progression, tempo, bars_per_chord, seed}`, tempos 74–120 bpm, chosen from the progression templates of the 2026-12-15 hooks run.
- Arms: `v8` (no overrides), `A` (`MUSIC_DECODER_PHRASE_MODEL` = the new weights), `B` (A plus `MUSIC_DECODER_TUNE_STATS` = the new tables).

- [ ] **Step 1: Write the failing tests** — `plan_round` gives 24 clips for 8 pieces and 3 arms, the same seed across arms of a piece, a shuffle that is stable for a seed and hides the arm from the file name; `render_round` with a fake composer writes `key.json` and `ratings.md` and passes each arm's environment.
- [ ] **Step 2–4:** fail, implement, pass.
- [ ] **Step 5: Commit** — `feat(scripts): blind listening round over composer arms`

---

## Operations (run by the controller after Task 11; not subagent tasks)

Each step records its outcome in `docs/reports/2026-12-youtube-corpus.md` (committed; holds numbers, never song data).

- **O1 Reference check (spec 5.4).** Fetch `Hooktheory.json.gz` (sha256 `917b7cd58f5f4e07d6c36acf7bfad958c99ee05472dab3555399141094698e0c`) into the data root's `eval/`, run `eval-reference --n 200`. Gate: best mean note F ≥ 0.5, else stop and report. Also report seconds per song for the heavy stage.
- **O2 Pilot (spec 5.2).** `run --target 500` with no cookies. Report pass rate per bucket, songs a day, gate drops by reason, disk used, projected finish. Set the gate thresholds from what the pilot shows, write them and the reasoning into the report, and re-run `extract --all`.
- **O3 Listening check (spec 5.3) — the user.** `listen --n 20`; send the clips and `index.md`; the full run waits for the user's word.
- **O4 Full run.** `run --target 10000`, in the background, resumable, with a weekly status report; if cookies become necessary, stop and ask the user which browser and account.
- **O5 Train.** Arm A: `train_phrase_model.py POP909 --youtube songs/ --out <data root>/models/phrase_model_v9.npz` with steps raised until validation bits stop improving (the trainer keeps the best state). Arm B: `build_tune_stats.py --pop909 … --youtube songs/ --out <data root>/models/tune_stats_v9.json`.
- **O6 Blind round (spec 5.5) — the user.** `blind_round.py`, send the 24 clips, collect ratings, apply the 1.0-point rule. Only a winning arm's files are copied into `compose/data/` (and `COMPOSER_VERSION` bumped) in a follow-up change.
