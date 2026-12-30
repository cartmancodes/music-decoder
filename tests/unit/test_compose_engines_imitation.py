"""The imitation engine: a real passage's structure, new pitches, on the shipped library."""

from __future__ import annotations

import re

import numpy as np
import pytest

from music_decoder.compose import api
from music_decoder.compose.engines import MelodyRequest
from music_decoder.compose.engines import imitation as im
from music_decoder.compose.engines.grid import LAST, REL_LO, make_grid
from music_decoder.compose.engines.imitation import ImitationEngine
from music_decoder.compose.model import Piece
from music_decoder.compose.phrase_tokens import QUALITIES
from music_decoder.compose.rules import cadence_pc
from music_decoder.errors import CompositionError, InvalidProgressionError
from music_decoder.tabs.tuning import STANDARD_EADGBE
from music_decoder.types import ChordSymbol, Scale

SEEDS = [1, 2, 3]


def request_for(scale: str, chords: str, *, bars_per_chord: int, tempo: float) -> MelodyRequest:
    piece = Piece(
        scale=Scale.parse(scale),
        progression=tuple(ChordSymbol.parse(c) for c in chords.split()),
        bars_per_chord=bars_per_chord,
        tempo_bpm=tempo,
    )
    return api._melody_request(piece, STANDARD_EADGBE, None)[0]


REQ = request_for("G:major", "G Em C D", bars_per_chord=2, tempo=76)
REQ_MINOR = request_for("E:minor", "Em Am Em B", bars_per_chord=2, tempo=78)


def _bar(request: MelodyRequest, start_s: float) -> int:
    """The bar a note starting at ``start_s`` sounds in (a start on a bar line is that bar)."""
    return int(start_s / request.piece.bar_s + 1e-9)


def test_every_note_is_reachable_in_its_bar():
    for melody in ImitationEngine().write(REQ, SEEDS):
        for n in melody:
            assert n.pitch in REQ.allowed[_bar(REQ, n.start_s)]


def test_the_last_bar_holds_one_note_on_its_first_beat_with_the_cadence_class():
    piece = REQ.piece
    want = cadence_pc(piece.scale, piece.progression[-1])
    for melody in ImitationEngine().write(REQ, SEEDS):
        last = [n for n in melody if _bar(REQ, n.start_s) == 7]
        assert len(last) == 1
        assert last[0].start_s == pytest.approx(7 * piece.bar_s)
        assert last[0].pitch % 12 == want


def test_at_least_eight_notes():
    for melody in ImitationEngine().write(REQ, SEEDS):
        assert len(melody) >= 8


def test_the_same_call_gives_the_same_melodies():
    assert ImitationEngine().write(REQ, SEEDS) == ImitationEngine().write(REQ, SEEDS)


def test_different_seeds_give_different_melodies():
    melodies = ImitationEngine().write(REQ, SEEDS)
    assert len(set(melodies)) == len(SEEDS)


def test_a_four_bar_piece_is_refused():
    short = request_for("G:major", "G Em C D", bars_per_chord=1, tempo=76)
    with pytest.raises(InvalidProgressionError) as e:
        ImitationEngine().check(short)
    assert str(e.value) == "melody_engine 'imitation' writes 8-bar pieces; this one has 4 bars"


@pytest.mark.parametrize("tempo", [40.0, 240.0])
def test_extreme_tempos_and_an_unusual_chord_write_a_melody(tempo):
    request = request_for("C:major", "Caug G Am F Caug G Am F", bars_per_chord=1, tempo=tempo)
    assert QUALITIES[int(make_grid(request, "imitation").quality[0])] == "other"
    melodies = ImitationEngine().write(request, SEEDS)
    assert len(melodies) == len(SEEDS)
    for melody in melodies:
        assert len(melody) >= 8
        for n in melody:
            assert n.pitch in request.allowed[_bar(request, n.start_s)]


def test_the_last_note_is_the_cadence_pitch_nearest_the_note_before_it():
    grid = make_grid(REQ, "imitation")
    cadence = [grid.anchor + REL_LO + int(j) for j in np.flatnonzero(grid.mask[LAST])]
    for melody in ImitationEngine().write(REQ, list(range(20))):
        prev, last = melody[-2].pitch, melody[-1].pitch
        assert last == min(cadence, key=lambda p: (abs(p - prev), p))


def test_a_tie_for_the_cadence_note_goes_to_the_lower_pitch():
    row = np.zeros(32, dtype=bool)
    row[[2, 14, 26]] = True
    nearest = im.cadence_indices(row)
    assert nearest[8] == 2 and nearest[9] == 14 and nearest[31] == 26 and nearest[0] == 2


def test_two_hundred_candidates_from_a_small_pool():
    melodies = ImitationEngine().write(REQ_MINOR, list(range(200)))
    assert len(melodies) == 200 and all(len(m) >= 8 for m in melodies)


def test_candidates_use_different_songs_until_the_pool_has_served(monkeypatch):
    dropped = []
    real = im.write_seed

    def counting(*args):
        row = real(*args)
        if row is None:
            dropped.append(1)
        return row

    monkeypatch.setattr(im, "write_seed", counting)
    engine = ImitationEngine()
    engine.write(REQ_MINOR, list(range(200)))
    pool = im.seed_pool(make_grid(REQ_MINOR, "imitation"), im.read_data(im.IMITATION_PATH))
    assert len(pool) >= 60 and len(engine.last_seed_songs) == 200
    # a dropped seed uses up its song too, so the pool serves after len(pool) - dropped candidates
    first = engine.last_seed_songs[: len(pool) - len(dropped)]
    assert len(dropped) < 20 and len(set(first)) == len(first)
    assert set(engine.last_seed_songs) <= set(pool)


class _CopiesOnce:
    """A copy table whose first answer is "a training run"."""

    def __init__(self) -> None:
        self.calls = 0

    def has_run(self, onsets16, pitches) -> bool:
        self.calls += 1
        return self.calls == 1


def test_a_realisation_that_copies_a_training_run_is_drawn_again():
    table = _CopiesOnce()
    melodies = ImitationEngine(table=lambda: table).write(REQ, [7])
    assert len(melodies) == 1 and len(melodies[0]) >= 8
    assert table.calls == 2


def test_the_copy_check_reads_sixteenth_onsets_and_midi_pitches():
    seen = []

    class Recording:
        def has_run(self, onsets16, pitches) -> bool:
            seen.append((list(onsets16), list(pitches)))
            return False

    [melody] = ImitationEngine(table=Recording).write(REQ, [5])
    tempo = REQ.piece.tempo_bpm
    assert seen == [([round(n.start_s * tempo / 15) for n in melody], [n.pitch for n in melody])]


def test_the_library_holds_no_pitches():
    with np.load(im.IMITATION_PATH, allow_pickle=False) as z:
        files = sorted(z.files)
        dirs = z["lib_dir"]
        onset = z["lib_onset"]
    stats = ["deg", "ivl_cnt", "unsigned", "reg", "centre", "ct", "literal", "diatonic"]
    library = ["lib_window", "lib_mode", "lib_song", "lib_onset", "lib_dir", "lib_change"]
    assert files == sorted(stats + library)
    assert set(np.unique(dirs).tolist()) <= {-1, 0, 1}
    assert dirs.shape == onset.shape and onset.shape[1] == 56
    assert not dirs[~onset].any()


def _passage(bars: list[list[tuple[int, int]]]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Onsets, directions and pitches of seven bars given as (slot in bar, pitch) lists."""
    onset = np.zeros(56, dtype=bool)
    pitches = np.zeros(56, dtype=np.int64)
    for b, notes in enumerate(bars):
        for s, p in notes:
            onset[8 * b + s] = True
            pitches[8 * b + s] = p
    slots = np.flatnonzero(onset)
    dirs = np.zeros(56, dtype=np.int8)
    dirs[slots[1:]] = np.sign(np.diff(pitches[slots]))
    return onset, dirs, pitches[slots].tolist()


def test_a_structure_finds_the_bars_that_repeat_an_earlier_bar():
    a = [(0, 0), (2, 2), (4, 4)]  # up, up
    b = [(0, 5), (4, 3), (6, 1)]  # down, down
    onset, dirs, _ = _passage([a, b, a, b, [(0, 7)], a, [(0, 2), (3, 2), (6, 4)]])
    st = im.structure_of(onset, dirs)
    assert st.slots == (0, 2, 4, 8, 12, 14, 16, 18, 20, 24, 28, 30, 32, 40, 42, 44, 48, 51, 54)
    assert st.bars[0] == (0, 3) and st.bars[4] == (12, 13)
    # bars 2 and 3 repeat bars 0 and 1 as one run; bar 5 repeats bar 0 on its own
    assert st.src == (-1, -1, 0, 1, -1, 0, -1)
    assert st.group == (-1, -1, 2, 2, -1, 5, -1)
    assert st.copied == 3
    assert st.dirs[0] == 0 and st.dirs[3] == 1  # bar 1's first note: up from 4 to 5


def test_a_usable_seed_has_fourteen_notes_and_a_repeat():
    a = [(0, 0), (2, 2), (4, 4)]
    b = [(0, 5), (4, 3), (6, 1)]
    onset, dirs, _ = _passage([a, b, a, b, [(0, 7)], a, [(0, 2), (3, 2), (6, 4)]])
    assert im.usable(im.structure_of(onset, dirs))
    no_repeat = [
        [(0, 0), (2, 2), (4, 4)],
        [(0, 5), (4, 3), (6, 1)],
        [(0, 2), (3, 2), (6, 4)],
        [(0, 4), (2, 5), (6, 7)],
        [(0, 5), (1, 4), (2, 2)],
        [(0, 0), (5, 2), (6, 4)],
        [(0, 2), (4, 0)],
    ]
    onset, dirs, _ = _passage(no_repeat)
    st = im.structure_of(onset, dirs)
    assert len(st.slots) == 20 and st.copied == 0 and not im.usable(st)
    sparse = [[(0, 0), (4, 2)]] * 7
    onset, dirs, _ = _passage(sparse)
    assert not im.usable(im.structure_of(onset, dirs))  # 14 notes but no bar of three


def test_a_scale_shift_moves_by_scale_steps_and_keeps_a_sharpening():
    major = (0, 2, 4, 5, 7, 9, 11)
    assert im.scale_shift(0, 2, major) == 4
    assert im.scale_shift(11, 1, major) == 12
    assert im.scale_shift(-1, -1, major) == -3
    assert im.scale_shift(6, 1, major) == 8  # F# up one step: G# (F plus a sharp, moved to G)


def test_constructing_reads_no_file(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a file was read")

    monkeypatch.setattr(np, "load", refuse)
    engine = ImitationEngine()
    engine.check(REQ)


def test_the_data_loads_once_per_engine_on_the_first_draw(monkeypatch):
    calls = []
    real = im._cached_data
    monkeypatch.setattr(im, "_cached_data", lambda path: calls.append(path) or real(path))
    engine = ImitationEngine()
    assert calls == []
    engine.write(REQ, SEEDS)
    engine.write(REQ, SEEDS)
    assert calls == [im.IMITATION_PATH]


def test_missing_data_raises_an_error_naming_the_path(monkeypatch, tmp_path):
    missing = tmp_path / "imitation.npz"
    monkeypatch.setattr(im, "IMITATION_PATH", missing)
    message = f"melody engine data not found: {missing}"
    with pytest.raises(CompositionError, match=re.escape(message)):
        ImitationEngine().write(REQ, SEEDS)


def test_unreadable_data_raises_an_error_naming_the_path(monkeypatch, tmp_path):
    broken = tmp_path / "imitation.npz"
    broken.write_bytes(b"not a numpy file")
    monkeypatch.setattr(im, "IMITATION_PATH", broken)
    message = f"melody engine data not readable: {broken}"
    with pytest.raises(CompositionError, match=re.escape(message)):
        ImitationEngine().write(REQ, SEEDS)


def test_a_seed_that_never_fits_is_an_error(monkeypatch):
    monkeypatch.setattr(im, "realise", lambda *args: (_ for _ in ()).throw(im.Infeasible()))
    message = "melody_engine 'imitation': no seed passage fits this piece's reachable pitches"
    with pytest.raises(CompositionError, match=re.escape(message)):
        ImitationEngine().write(REQ, [1])
