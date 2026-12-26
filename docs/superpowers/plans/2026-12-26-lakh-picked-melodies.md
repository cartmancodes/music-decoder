# Picked Melodies Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a trained, very sure melody-track picker turn `no-melody-track` Lakh songs into records kept apart from the certain ones, and let the phrase-model trainer use such records for training only.

**Architecture:** `corpus/melody_pick.py` holds the track features, a numpy evaluator for a JSON tree ensemble and the decision rule. `scripts/train_melody_picker.py` fits the ensemble with scikit-learn from files whose melody track is known and writes the JSON. `scripts/lakh_corpus.py convert-picked` is a second pass that writes to `songs-picked/` and `outcomes-picked.jsonl` and never to `songs/` or `outcomes.jsonl`. `scripts/train_phrase_model.py --train-only DIR` adds records to the training part only.

**Tech Stack:** Python 3.11, numpy, pretty_midi, scikit-learn (training script only), pytest, `concurrent.futures.ProcessPoolExecutor`.

**Spec:** `docs/superpowers/specs/2026-12-26-lakh-picked-melodies-design.md` (follows `docs/superpowers/specs/2026-12-26-lakh-full-corpus-design.md`).

## Global Constraints

- Run from the worktree root. Tests: `PYTHONPATH=src ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests/unit -n 8`. Lint: `../../.venv/bin/python -m ruff check src tests scripts` and `../../.venv/bin/python -m ruff format --check src tests scripts`. Types: `../../.venv/bin/python -m mypy --strict src`, `MYPYPATH=src ../../.venv/bin/python -m mypy --strict scripts/lakh_corpus.py` and, once it exists, `MYPYPATH=src ../../.venv/bin/python -m mypy --strict scripts/train_melody_picker.py`. All clean before each commit.
- No test touches the network or the real dataset under `~/.music-decoder`.
- `src/` never imports scikit-learn. Only `scripts/train_melody_picker.py` does.
- `convert` behaves exactly as today when no picker is given; `convert-picked` never writes `songs/` or `outcomes.jsonl`.
- Thresholds, verbatim: `MIN_PROBABILITY = 0.8`, `MIN_MARGIN = 0.7`, `MIN_MEAN_PITCH = 55.0`, bass programs 32..39, `NOT_MELODY_NAME = bass|drum|perc|kick|snare|hat|pad|string|chord|rhythm|comp|piano|guitar|gtr|organ|brass|horn|harm|back|choir|arp` (case-insensitive), `FEATURES_VERSION = 1`.
- Melody signal of a picked record: `"picked"`.
- Records and outcome rows of `convert-picked` are identical for every `--jobs` value.
- Existing tests stay as they are unless a step says otherwise.
- Commit messages follow the repo's style (`feat(corpus): …`) and end with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>` (a subagent on another model names its own model there).

## Review Focus

1. A file with one candidate track: the margin is the probability itself, so one sure candidate can be picked and one unsure candidate cannot. Test in Task 1.
2. The top candidate is excluded (bass program, low mean pitch or a name like "Bass"): the picker answers `None`; it does not fall back to the second candidate. Test in Task 1.
3. A picked song that is the same tune as a record in `songs/` is `same-tune` in `outcomes-picked.jsonl` and the record in `songs/` is untouched; after a rerun the same holds for a copy of an earlier picked record. Tests in Task 3.
4. `convert-picked` with a missing picker file, or one whose `features_version` is not 1, exits 1 with a message and writes nothing. Test in Task 3.
5. `--train-only` with a song name that is also in `--songs` stops before training; without overlap the pitch range and the validation and held-out spans are the same as without the option, even when a train-only song lies outside that range. Tests in Task 4.

---

### Task 1: Track features, tree model and the decision rule

**Files:**
- Create: `src/music_decoder/corpus/melody_pick.py`
- Modify: `src/music_decoder/corpus/midi_song.py` (`candidates` made public, used by `pick_melody`)
- Test: `tests/unit/test_corpus_melody_pick.py` (new), `tests/unit/test_corpus_midi_song.py`

**Interfaces:**
- Consumes: `midi_song.monophony`, `MIN_NOTES`, `MIN_MONOPHONY`.
- Produces:
  - `midi_song.candidates(pm: pretty_midi.PrettyMIDI) -> list[pretty_midi.Instrument]`: non-drum tracks with at least `MIN_NOTES` notes and monophony at least `MIN_MONOPHONY`, in track order.
  - `melody_pick.FEATURES_VERSION = 1`, `N_FEATURES = 25`, `MIN_PROBABILITY`, `MIN_MARGIN`, `MIN_MEAN_PITCH`, `BASS_PROGRAMS = range(32, 40)`, `NOT_MELODY_NAME` (compiled).
  - `class MelodyPickError(MusicDecoderError)`.
  - `track_features(pm: pretty_midi.PrettyMIDI, candidates: Sequence[pretty_midi.Instrument]) -> F64` of shape `(len(candidates), 25)`; the 25 columns are the table of spec section 5.1, in that order.
  - `@dataclass(frozen=True) class TreeModel` with `init: float`, `rate: float`, `trees: tuple[Tree, ...]`, `card: Mapping[str, Any]`; `Tree` holds five equal-length arrays `feature`, `threshold`, `left`, `right`, `value` (a node with `left == -1` is a leaf). `TreeModel.probabilities(x: F64) -> F64` (one per row): `1 / (1 + exp(-(init + rate * sum(tree leaf value))))`, a tree walked from node 0, left when `x[feature] <= threshold`. `TreeModel.to_dict() -> dict[str, Any]` and `TreeModel.from_dict(d) -> TreeModel`; the dict is `{"features_version": 1, "init": …, "rate": …, "trees": [{"feature": […], "threshold": […], "left": […], "right": […], "value": […]}, …], "card": {…}}`. `from_dict` raises `MelodyPickError` when `features_version` is not 1 or a key is missing.
  - `decision(probabilities: F64, mean_pitches: Sequence[float], programs: Sequence[int], names: Sequence[str]) -> int | None`: the index of the highest probability (the first on a tie) when all five conditions of spec 5.1 hold for it, else `None`. With one candidate the margin is its probability.
  - `class MelodyPicker` (picklable): `MelodyPicker(model)`; `picker(pm, candidates) -> pretty_midi.Instrument | None` = `track_features` → `model.probabilities` → `decision`; `None` for no candidates.
  - `load_picker(path: Path) -> MelodyPicker`; raises `MelodyPickError` naming the path when the file is missing, is not JSON or `from_dict` refuses it.

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_corpus_melody_pick.py`. Build `pretty_midi.PrettyMIDI` objects in memory (a helper `_track(name, program, pitches, start=0.0, step=0.5, length=0.4, velocity=80)`; add a final long note or a second track so `get_end_time()` is known).

```python
def test_features_of_a_two_track_file() -> None:
    # melody: 40 notes cycling 72, 74, 76, 74 every 0.5 s, 0.4 s long, velocity 80, program 73
    # bass:   40 notes all 36, every 0.5 s, 0.4 s long, velocity 100, program 33
    x = track_features(pm, candidates(pm))
    assert x.shape == (2, 25)
    assert x[0, 0] == pytest.approx(74.0)          # mean pitch
    assert x[0, 2] == 4.0                           # range
    assert x[0, 3] == pytest.approx(74.0 - 55.0)    # minus the mean of all notes
    assert x[0, 4] == pytest.approx(0.5)            # note share
    assert x[0, 7] == pytest.approx(0.4)            # median duration
    assert x[0, 8] == pytest.approx(0.5)            # median onset gap
    assert x[0, 9] == pytest.approx(2.0)            # mean absolute interval
    assert x[1, 10] == 1.0                          # bass repeats its pitch
    assert x[0, 11] == 1.0 and x[0, 12] == 0.0
    assert x[0, 14] == 3.0 and x[1, 14] == 1.0      # distinct pitches
    assert x[0, 15] == 80.0 and x[0, 16] == 9.0     # velocity, program // 8
    assert x[0, 17] == 2.0                          # pitched tracks
    assert x[0, 18] == 0.0 and x[1, 18] == 1.0      # tracks above
    assert x[0, 19] == pytest.approx(40 / pm.get_end_time())
    assert x[0, 20] == 1.0 and x[1, 20] == 0.0      # rank of mean pitch
    assert x[0, 23] == 0.0 and x[1, 23] == pytest.approx(38.0)


def test_features_ignore_drums_and_count_non_candidate_tracks() -> None:
    # add a drum track and a 5-note pitched track: feature 17 is 3, feature 4 uses all pitched notes,
    # and the 5-note track is not a row


def test_a_single_candidate_has_rank_zero() -> None:
    # one candidate: columns 20, 21, 22 are 0.0 and columns 23, 24 are 0.0


def test_tree_model_probabilities() -> None:
    stump = {"feature": [20, -2, -2], "threshold": [0.5, 0.0, 0.0], "left": [1, -1, -1],
             "right": [2, -1, -1], "value": [0.0, -2.0, 3.0]}
    model = TreeModel.from_dict({"features_version": 1, "init": 0.5, "rate": 0.1,
                                 "trees": [stump, stump], "card": {}})
    x = np.zeros((2, 25)); x[1, 20] = 1.0
    assert model.probabilities(x) == pytest.approx([1 / (1 + np.exp(-0.1)), 1 / (1 + np.exp(-1.1))])
    assert TreeModel.from_dict(model.to_dict()).probabilities(x) == pytest.approx(model.probabilities(x))


def test_another_features_version_is_refused() -> None:   # MelodyPickError
def test_a_missing_key_is_refused() -> None:              # MelodyPickError


@pytest.mark.parametrize(("probabilities", "expected"), [
    ([0.95, 0.10], 0),      # sure and clear
    ([0.79, 0.01], None),   # under MIN_PROBABILITY
    ([0.95, 0.30], None),   # margin 0.65 under MIN_MARGIN
    ([0.10, 0.95], 1),
])
def test_decision_thresholds(probabilities, expected) -> None:
    assert decision(np.array(probabilities), [70.0, 70.0], [73, 73], ["", ""]) == expected


def test_decision_with_one_candidate_uses_its_probability_as_margin() -> None:
    assert decision(np.array([0.85]), [70.0], [0], [""]) == 0
    assert decision(np.array([0.69]), [70.0], [0], [""]) is None


@pytest.mark.parametrize(("pitch", "program", "name"), [
    (70.0, 33, ""), (54.9, 73, ""), (70.0, 73, "Fretless BASS"), (70.0, 73, "Rhythm Guitar"),
])
def test_an_excluded_top_candidate_gives_none_not_the_runner_up(pitch, program, name) -> None:
    assert decision(np.array([0.99, 0.05]), [pitch, 70.0], [program, 73], [name, ""]) is None


def test_picker_returns_the_track_and_pickles(tmp_path) -> None:
    # the stump model above with init 0, rate 1 and leaf values -10 / +10, written to a file;
    # load_picker(path)(pm, candidates(pm)) is the melody track of the two-track file;
    # pickle.loads(pickle.dumps(picker)) picks the same track; picker(pm, []) is None


def test_load_picker_names_the_file_it_cannot_use(tmp_path) -> None:
    # missing file, a file holding "not json", and a file with features_version 2:
    # each raises MelodyPickError whose message contains the path
```

In `tests/unit/test_corpus_midi_song.py` add `test_candidates_are_the_monophonic_pitched_tracks_in_order` (a drum track, a triad track and a 10-note track are left out; two melodic tracks come back in file order).

- [ ] **Step 2: Run them and see them fail**

Run: `PYTHONPATH=src ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests/unit/test_corpus_melody_pick.py tests/unit/test_corpus_midi_song.py`
Expected: FAIL (module `melody_pick` and `candidates` do not exist).

- [ ] **Step 3: Implement** `candidates` in `midi_song.py` (move the list comprehension out of `pick_melody`, which calls it) and `melody_pick.py` as in Interfaces. Feature 5: `bins = zeros(int(end_s // 4) + 1)`, a bin is set when `int(start // 4)` falls in it. Feature 8 is 0.0 for a single note (cannot happen for a candidate; keep it safe). Tree evaluation may loop over rows and trees in plain numpy; a file has a handful of candidates.

- [ ] **Step 4: Run the tests, lint and types** (Global Constraints). Expected: all pass, clean.

- [ ] **Step 5: Commit** `feat(corpus): track features and a tree-model melody picker`.

---

### Task 2: The picker's training script

**Files:**
- Create: `scripts/train_melody_picker.py`
- Modify: `pyproject.toml` (`"scikit-learn>=1.3"` in `dependencies`)
- Test: `tests/unit/test_train_melody_picker_script.py` (new)

**Interfaces:**
- Consumes: Task 1's `track_features`, `TreeModel`, `decision`, `FEATURES_VERSION`, `load_picker`; `midi_song.candidates`, `pick_melody`, `_parse`, `_timing`, `MIN_SECONDS`; `lakh.layout`, `DEFAULT_ROOT`; `scripts/lakh_corpus.py` is not imported.
- Produces:
  - `truth_files(outcomes: Path) -> list[str]`: the `file` of each song whose latest row has outcome `kept`, `duplicate`, `same-tune`, `unquantised` or one starting with `gates:`, in the order of those latest rows.
  - `file_rows(path: Path) -> FileRows | None`: `None` when the file is unreadable, short (`MIN_SECONDS`, fewer than 2 beats), not 4/4 throughout or `pick_melody` raises; else features (n × 25), `truth` (index among the candidates of the track `pick_melody` returns), `signal`, `programs`, `names`.
  - `export(fitted: GradientBoostingClassifier, card: Mapping[str, Any]) -> TreeModel`: trees from `est.tree_` (`feature`, `threshold`, `children_left`, `children_right`, `value[:, 0, 0]`), `rate = fitted.learning_rate`, `init` = `fitted.decision_function(x0) - rate * sum(tree.predict(x0))` for one row `x0` (public API only).
  - `main(argv: Sequence[str] | None = None) -> int`; options `--root` (default `DEFAULT_ROOT`), `--n` (sample size, default all), `--seed` (default 0), `--jobs` (default 1, at least 1), `--out` (default `ROOT/models/melody_picker.json`).
  - The card: `{"date": ISO date, "sklearn": version, "files": {"name": n, "lyrics": n}, "rows": n, "rule": {"min_probability": 0.8, "min_margin": 0.7, "min_mean_pitch": 55.0}, "name_truth_5fold": {"answered": n, "right": n, "files": n}, "lyric_truth": {"answered": n, "right": n, "files": n} or null, "top1_5fold": float}`.

- [ ] **Step 1: Write the failing tests** (module starts with `pytest.importorskip("sklearn")`; load the script as `tests/unit/test_lakh_corpus_script.py` loads its script). Write MIDI files with `pretty_midi` under `tmp_path/raw/`: a helper `_song(path, seed, melody_name)` writing 80 s in 4/4 at 120 bpm with a melody track (program 73, a seeded walk between 64 and 79 in eighth notes), a bass track (program 33, quarter notes around 40) and a triad track (not monophonic); `melody_name` is `"Melody"` or `""`.

```python
def test_truth_files_takes_the_latest_row_of_each_song(tmp_path) -> None:
    # rows: s1 no-melody-track then s1 kept (f1); s2 gates:windows (f2); s3 meter (f3);
    # s4 same-tune (f4); s5 unquantised (f5); s6 kept then s6 no-melody-track
    assert truth_files(outcomes) == ["f1", "f2", "f4", "f5"]


def test_file_rows_names_the_melody_track(tmp_path) -> None:
    rows = file_rows(_song(tmp_path / "a.mid", 1, "Melody"))
    assert rows is not None and rows.signal == "name"
    assert rows.features.shape == (2, 25) and rows.truth == 0
    assert rows.programs == [73, 33] and rows.names == ["Melody", "Bass"]


def test_file_rows_is_none_without_a_known_melody(tmp_path) -> None:
    assert file_rows(_song(tmp_path / "a.mid", 1, "")) is None
    assert file_rows(tmp_path / "missing.mid") is None


def test_export_matches_scikit_learn(tmp_path) -> None:
    # 400 random rows of 25 features, y = (x[:, 0] + x[:, 5] > 0); fit GradientBoostingClassifier(random_state=0)
    model = export(fitted, {})
    assert np.abs(model.probabilities(x) - fitted.predict_proba(x)[:, 1]).max() < 1e-9


def test_main_writes_a_picker_that_loads(tmp_path, capsys) -> None:
    # 12 songs named "Melody" (seeds 1..12), outcomes.jsonl with a kept row for each
    assert main(["--root", str(tmp_path), "--jobs", "1"]) == 0
    d = json.loads((tmp_path / "models" / "melody_picker.json").read_text())
    assert d["features_version"] == 1
    assert d["card"]["files"] == {"name": 12, "lyrics": 0} and d["card"]["lyric_truth"] is None
    assert d["card"]["name_truth_5fold"]["files"] == 12
    picker = load_picker(tmp_path / "models" / "melody_picker.json")
    pm = pretty_midi.PrettyMIDI(str(_song(tmp_path / "new.mid", 99, "")))
    assert picker(pm, candidates(pm)) is None      # the runner-up is fine, the top one is a bass … see note
    assert "name truth" in capsys.readouterr().out


def test_main_with_fewer_than_five_name_truth_files_exits_1(tmp_path, capsys) -> None:
    # 3 songs: exit 1, message "at least 5", no file written


def test_n_takes_a_seeded_sample(tmp_path) -> None:
    # 12 songs, --n 6: card files name == 6; the same --seed gives the same file bytes twice
    # (apart from the card's date: compare with the date key removed)
```

Note for `test_main_writes_a_picker_that_loads`: the last picker assertion is about the pick on a new unnamed file. With melody and bass that far apart a fitted model picks the melody track; assert `picker(pm, candidates(pm)) is candidates(pm)[0]` instead of `None` if that is what the fitted model does, and say in the report which held. The other assertions are fixed.

- [ ] **Step 2: Run them and see them fail**

Run: `PYTHONPATH=src ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests/unit/test_train_melody_picker_script.py`
Expected: FAIL (no such script).

- [ ] **Step 3: Implement the script.** Order of work in `main`: read truth files (exit 1 with a message when `outcomes.jsonl` is missing); seeded sample when `--n` is given (`random.Random(seed).sample`, then back in the original order); `file_rows` for each (a `ProcessPoolExecutor(jobs)` when `jobs > 1`, results in input order); exit 1 when fewer than 5 name-truth files remain. Matrix: one row per candidate, target 1 for the truth track, group = file. 5-fold `GroupKFold(5)` over the name-truth files with `GradientBoostingClassifier(random_state=0)`: per test file apply `decision` to the fold's probabilities → answered / right counts and top-1 accuracy. Lyric truth: fit on name-truth files, `decision` on each lyric-truth file (skip when there are none). Final fit on all truth files; `export`; check the numpy probabilities against `predict_proba` on every row (exit 1, no file, when the largest difference is 1e-9 or more); write the JSON whole or not at all (temporary file then `os.replace`); print the card's numbers in sentences that contain "name truth" and "lyric truth". The sklearn import takes `# type: ignore[import-untyped]`.

- [ ] **Step 4: Run the tests, lint and types** (Global Constraints, including mypy on this script). Expected: all pass, clean.

- [ ] **Step 5: Commit** `feat(corpus): train the melody-track picker from known melody tracks`.

---

### Task 3: `convert-picked`, the second pass

**Files:**
- Modify: `src/music_decoder/corpus/midi_song.py`, `src/music_decoder/corpus/lakh.py` (`Layout`), `scripts/lakh_corpus.py`
- Test: `tests/unit/test_corpus_midi_song.py`, `tests/unit/test_lakh_corpus_script.py`

**Interfaces:**
- Consumes: Task 1's `load_picker`, `MelodyPicker`, `MelodyPickError`, `candidates`.
- Produces:
  - `midi_song.Picker = Callable[[pretty_midi.PrettyMIDI, Sequence[pretty_midi.Instrument]], pretty_midi.Instrument | None]`; `MelodySignal = Literal["name", "lyrics", "picked"]`.
  - `pick_melody(pm, picker: Picker | None = None)`: name rule, lyric rule, then the picker; a track it returns comes back with signal `"picked"`; `None` or no picker raises `MidiRejected("no-melody-track")` as today.
  - `midi_to_song(path, song_id, gates=DEFAULT_GATES, picker=None)` and `first_song(raw, song_id, files, picker=None)` pass it on.
  - `Layout.songs_picked` (`ROOT/songs-picked`, created by `layout`) and `Layout.outcomes_picked` (`ROOT/outcomes-picked.jsonl`).
  - `scripts/lakh_corpus.py convert-picked --picker FILE [--limit N] [--jobs N]` → `convert_picked(lay, *, picker: Path, limit: int | None, jobs: int = 1) -> int`.
  - `status` prints `picked records: N` and the counts of `outcomes-picked.jsonl` under the heading `picked outcomes:`; `listen --picked` samples `songs-picked/`.

- [ ] **Step 1: Write the failing tests.**

In `tests/unit/test_corpus_midi_song.py`:

```python
def test_a_picker_is_asked_only_after_name_and_lyrics(tmp_path) -> None:
    # unnamed melody + accompaniment: pick_melody(pm) raises no-melody-track;
    # pick_melody(pm, lambda pm, c: c[0]) == (candidates(pm)[0], "picked");
    # pick_melody(pm, lambda pm, c: None) raises no-melody-track;
    # a file with a track named "Melody" returns signal "name" and never calls the picker


def test_midi_to_song_and_first_song_pass_the_picker(tmp_path) -> None:
    # the unnamed file converts with a picker: facts["melody_signal"] == "picked";
    # first_song(raw, "s", [rel], picker).outcome == "converted"; without: "no-melody-track"
```

In `tests/unit/test_lakh_corpus_script.py`, with a helper `_stump_picker(path)` writing the one-stump model of Task 1's tests (init 0, rate 1, feature 20, threshold 0.5, leaf values −10 and +10: the highest candidate track is picked, a lone candidate is declined) and files whose unnamed melody track sits above an unnamed monophonic accompaniment track of at least 30 notes with mean pitch 60:

```python
def test_convert_picked_keeps_a_no_melody_song_apart(tmp_path, capsys) -> None:
    # catalogue + convert: the song is no-melody-track. Then convert-picked --picker P:
    # exit 0; songs-picked/<id>.json exists with extra melody_signal "picked", method "midi",
    # the entry's source/artist/title and the identity convert would give;
    # songs/ is empty; outcomes.jsonl has the same bytes as before;
    # outcomes-picked.jsonl has one row {"song_id", "outcome": "kept", "file"}


def test_convert_picked_leaves_other_outcomes_alone(tmp_path) -> None:
    # songs with outcomes kept, short and meter are not tried: no row for them in outcomes-picked.jsonl


def test_a_declined_song_is_no_melody_track_again_and_not_retried(tmp_path) -> None:
    # a lone unnamed candidate: row outcome "no-melody-track"; a second run prints "kept 0 of 0 songs"


def test_a_picked_copy_of_a_certain_record_is_the_same_tune(tmp_path) -> None:
    # song A: named melody, kept by convert. Song B: the same tune transposed, unnamed.
    # convert-picked: B's row is same-tune with same_as A; songs-picked/ is empty; songs/A.json unchanged


def test_two_picked_songs_of_one_tune_keep_the_first_also_after_a_rerun(tmp_path) -> None:
    # B and C unnamed, same tune: --limit 1 keeps B; the next run gives C same-tune with same_as B


def test_convert_picked_two_jobs_equal_one(tmp_path) -> None:
    # six unnamed songs (two the same tune, one declined, one unquantised): --jobs 2 into one root and
    # --jobs 1 into another give equal record files and equal outcomes-picked.jsonl bytes


@pytest.mark.parametrize("content", [None, "not json", '{"features_version": 2}'])
def test_convert_picked_refuses_a_picker_it_cannot_load(tmp_path, capsys, content) -> None:
    # exit 1, the message names the picker file, outcomes-picked.jsonl does not exist


def test_convert_picked_holds_the_lock(tmp_path) -> None:           # exit 1 while the lock is held
def test_status_counts_picked_records(tmp_path, capsys) -> None:    # "picked records: 1", "picked outcomes:"
def test_listen_picked_samples_songs_picked(tmp_path, monkeypatch) -> None:
```

- [ ] **Step 2: Run them and see them fail**

Run: `PYTHONPATH=src ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests/unit/test_corpus_midi_song.py tests/unit/test_lakh_corpus_script.py`
Expected: the new tests FAIL (no `picker` parameter, no `convert-picked`).

- [ ] **Step 3: Implement.**
  - `midi_song.py`: the `picker` parameter in the three functions.
  - `lakh.py`: the two `Layout` fields.
  - `scripts/lakh_corpus.py`: move the loop of `convert` (first songs → `_convert_song` → outcome row → progress line → `BrokenProcessPool` message) into one helper that takes the todo list, the records folder, the outcomes file, the seeded `written`/`tunes` and the first-song function; `convert` and `convert_picked` both call it, and `convert`'s output and rows do not change. `_convert_song` writes into the folder it is given. `convert_picked`: load the picker in the main process first (exit 1 with `MelodyPickError`'s message on failure, before any file is opened for writing); todo = catalogue entries, in catalogue order, whose latest outcome is `no-melody-track` and with no row in `outcomes-picked.jsonl`; seed `written` and `tunes` from `_written_order` of `songs/`, then from `songs-picked/` in the order of the `kept` rows of `outcomes-picked.jsonl` (generalise `_written_order` to take the folder and the outcomes file); workers run a module-level function that loads the picker file once per process (`functools.lru_cache`) and calls `first_song` with it. Module docstring and `--help` text describe `convert-picked`, `listen --picked` and the new status lines.

- [ ] **Step 4: Run the whole suite, lint and types** (Global Constraints). Expected: all pass, clean.

- [ ] **Step 5: Commit** `feat(corpus): convert-picked, a second pass with the melody picker`.

---

### Task 4: `--train-only` for the phrase-model trainer

**Files:**
- Modify: `src/music_decoder/compose/phrase_train.py` (`build_songs`), `scripts/train_phrase_model.py`
- Test: `tests/unit/test_compose_phrase_train.py`, and the script's test file if one exists (else add the CLI tests to `tests/unit/test_compose_phrase_train.py` the way the existing ones call the script)

**Interfaces:**
- Produces: `build_songs(..., train_only: Mapping[str, Song] | None = None)`; `scripts/train_phrase_model.py --train-only DIR`.

- [ ] **Step 1: Write the failing tests** (with the file's existing small-corpus helpers and tiny `steps`):

```python
def test_train_only_songs_join_the_training_part_only(...) -> None:
    # capture the train/valid/held-out span lists handed to _train and _bits (monkeypatch _train to
    # record its arguments and return a fresh untrained net), once without and once with train_only
    # of 5 extra songs: valid and held-out are equal in both runs; train grows by the extra songs' spans


def test_train_only_does_not_move_the_surprise_target_songs(...) -> None:
    # with aim: the aimed held-out songs are the same names with and without train_only,
    # and a train_only song the aim accepts is still in train only


def test_a_name_in_both_sets_stops_before_training(...) -> None:
    # PhraseModelError naming the song and the count; _train is not called; no file written


def test_train_only_songs_do_not_move_the_pitch_range(...) -> None:
    # a train_only song two octaves above the rest: meta.pitch_lo and meta.pitch_hi equal those of the
    # run without train_only, and the valid and held-out span lists are equal too


def test_train_only_songs_are_in_the_copy_check_figures(...) -> None:
    # the saved figures of the run with train_only contain the figure hashes of a train_only song


def test_script_train_only_needs_songs(...) -> None:        # ap.error, exit 2, message has "--songs"
def test_script_train_only_with_no_records_is_refused(...) -> None:   # exit 2, names the folder
```

- [ ] **Step 2: Run them and see them fail**

Run: `PYTHONPATH=src ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests/unit/test_compose_phrase_train.py`
Expected: the new tests FAIL (`train_only` unknown).

- [ ] **Step 3: Implement.** In `build_songs`: split `sorted(songs)` exactly as today; drop `train_only` songs without notes; a name in both → `PhraseModelError(f"{n} songs are in both the corpus and the train-only set (first: {name})")` before training; measure the pitch range on `parts["train"]` before the train-only names are added (so `lo`, `hi`, the vocabulary and the scored validation and held-out spans are those of a run without the option); then append the sorted train-only names to `parts["train"]` and their songs to the song table used for the pieces and the copy-check figures. In the script: `--train-only DIR` (`read_records`), `ap.error` without `--songs` or with an empty folder; the docstring explains the option in two sentences.

- [ ] **Step 4: Run the whole suite, lint and types** (Global Constraints). Expected: all pass, clean.

- [ ] **Step 5: Commit** `feat(compose): train-only songs for the phrase-model trainer`.

---

## Operations (the controller, after the final review)

1. `PYTHONPATH=src ../../.venv/bin/python scripts/train_melody_picker.py --jobs 8` → `~/.music-decoder/datasets/lakh/models/melody_picker.json`; note the card. Stop here if the rule is right in under 98% of its answers on either truth set (spec 5.5).
2. Snapshot `songs/` (file count and total bytes) and the sha256 of `outcomes.jsonl`; `scripts/lakh_corpus.py convert-picked --picker …/melody_picker.json --jobs 8` under `caffeinate -i -s`; compare the snapshot; audit the picked records (outcomes, program families, track names).
3. `listen --picked --n 10 --seed 26 --out …/listen-picked`, MP3s sent to the user.
4. Train 12,000 steps with `--train-only …/songs-picked` (the command of `train_full.sh` plus that option, output `phrase_model_picked_s12000.npz`) under `caffeinate`.
5. Apply the adoption rule of spec 5.5; update the report and the memory note.
