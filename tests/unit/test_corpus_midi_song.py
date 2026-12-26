"""From one MIDI file to a song: melody track, key and chords from the notes, then extraction."""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mido
import numpy as np
import pretty_midi
import pytest

from music_decoder.corpus import midi_song
from music_decoder.corpus.extract import extract
from music_decoder.corpus.midi_song import (
    MAX_BYTES,
    MidiRejected,
    analysis_from_midi,
    candidates,
    first_song,
    midi_to_song,
    monophony,
    pick_melody,
)

_BPM = 120.0
_BEAT = 60.0 / _BPM  # 0.5 s
_SIXTEENTH = _BEAT / 4  # 0.125 s
_EIGHTH = _BEAT / 2
_LINE = (60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62)  # a C major line, 60-72
_TRIADS = ((48, 52, 55), (43, 47, 55), (45, 48, 52), (41, 45, 48))  # C, G, Am, F below it


def _write(
    path: Path,
    *,
    bars: int = 40,
    melody_name: str = "Melody",
    length: float = 1.0,
    staccato_s: float | None = None,
    legato_every: int = 1,
    transpose: int = 0,
    jitter: float = 0.0,
    melody_triads: bool = False,
    lyrics: int = 0,
    three_four_at_s: float | None = None,
) -> int:
    """A 4/4 file at 120 bpm: a melody of eighth notes over one piano triad per half bar.

    ``length`` scales each melody note against its eighth-note slot (with ``legato_every`` > 1
    only every n-th note); a lengthened note always has a note after it to overlap. ``jitter``
    moves each onset by up to that share of a sixteenth. Returns the melody notes written.
    """
    pm = pretty_midi.PrettyMIDI(initial_tempo=_BPM)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(4, 4, 0.0))
    if three_four_at_s is not None:
        pm.time_signature_changes.append(pretty_midi.TimeSignature(3, 4, three_four_at_s))
    rng = np.random.default_rng(7)
    melody = pretty_midi.Instrument(program=0, name=melody_name)
    n = bars * 8
    for i in range(n):
        start = i * _EIGHTH + jitter * _SIXTEENTH * float(rng.uniform(-1.0, 1.0))
        scale = length if i % legato_every == 0 and (length <= 1.0 or i < n - 1) else 1.0
        end = start + (staccato_s if staccato_s is not None else _EIGHTH * scale)
        pitch = _LINE[i % len(_LINE)] + transpose
        pitches = (pitch, pitch + 4, pitch + 7) if melody_triads else (pitch,)
        for p in pitches:
            melody.notes.append(pretty_midi.Note(velocity=90, pitch=p, start=start, end=end))
    piano = pretty_midi.Instrument(program=0, name="Piano" if melody_name else "")
    for h in range(bars * 2):
        for p in _TRIADS[h % len(_TRIADS)]:
            start = h * 2 * _BEAT
            piano.notes.append(pretty_midi.Note(velocity=70, pitch=p, start=start, end=start + 1.0))
    pm.instruments.extend([melody, piano])
    for k in range(lyrics):
        pm.lyrics.append(pretty_midi.Lyric(text=f"la{k}", time=k * 4 * _EIGHTH))
    pm.write(str(path))
    return n


def _reason(path: Path) -> str:
    with pytest.raises(MidiRejected) as info:
        midi_to_song(path, "lmd-000000000000")
    return info.value.reason


def test_helper_file_converts(tmp_path: Path) -> None:
    path = tmp_path / "song.mid"
    written = _write(path)
    song, extra = midi_to_song(path, "lmd-0123456789ab")
    assert song.name == "lmd-0123456789ab"
    assert song.tempo == 120
    assert len(song.notes) == written
    assert all(n.onset % 2 == 0 for n in song.notes)
    assert song.keys == ((0, "major"),)
    first_chord = song.chords[0]
    assert first_chord.start == 0
    assert first_chord.pcs == frozenset({0, 4, 7})
    assert song.phrases  # labelled
    assert extra == {"melody_signal": "name", "melody_track": "Melody"}


def test_legato_notes_lose_nothing_in_extraction(tmp_path: Path) -> None:
    """Every note written 40% longer than its slot: the clean-up keeps every one."""
    path = tmp_path / "legato.mid"
    written = _write(path, length=1.4)
    pm = pretty_midi.PrettyMIDI(str(path))
    melody = next(i for i in pm.instruments if i.name == "Melody")
    song = extract(analysis_from_midi(pm, melody, "lmd-legato"), "basic-pitch")
    assert len(song.notes) == written
    assert [n.onset for n in song.notes] == [2 * i for i in range(written)]


def test_legato_notes_in_a_monophonic_track_convert(tmp_path: Path) -> None:
    """Every 16th note 40% too long overlaps its follower, yet the track stays monophonic."""
    path = tmp_path / "legato.mid"
    written = _write(path, length=1.4, legato_every=16)
    song, _ = midi_to_song(path, "lmd-legato")
    assert [n.onset for n in song.notes] == [2 * i for i in range(written)]


def test_staccato_notes_last_one_sixteenth(tmp_path: Path) -> None:
    path = tmp_path / "staccato.mid"
    written = _write(path, staccato_s=0.02)
    song, _ = midi_to_song(path, "lmd-staccato")
    assert len(song.notes) == written
    assert all(n.duration == 1 for n in song.notes)


def test_time_signature_change_is_meter(tmp_path: Path) -> None:
    path = tmp_path / "waltz.mid"
    _write(path, three_four_at_s=40.0)
    assert _reason(path) == "meter"


def test_no_time_signature_counts_as_four_four(tmp_path: Path) -> None:
    path = tmp_path / "unsigned.mid"
    written = _write(path)
    midi = mido.MidiFile(str(path))  # pretty_midi writes a 4/4 event by itself: drop it
    for track in midi.tracks:
        track[:] = [m for m in track if m.type != "time_signature"]
    midi.save(str(path))
    assert pretty_midi.PrettyMIDI(str(path)).time_signature_changes == []
    song, _ = midi_to_song(path, "lmd-unsigned")
    assert len(song.notes) == written


def test_thirty_seconds_is_short(tmp_path: Path) -> None:
    path = tmp_path / "short.mid"
    _write(path, bars=15)
    assert _reason(path) == "short"


def test_no_name_and_no_lyrics_is_no_melody_track(tmp_path: Path) -> None:
    path = tmp_path / "anon.mid"
    _write(path, melody_name="")
    assert _reason(path) == "no-melody-track"


def test_named_track_of_triads_is_no_melody_track(tmp_path: Path) -> None:
    path = tmp_path / "chords.mid"
    _write(path, melody_triads=True)
    assert _reason(path) == "no-melody-track"


def test_lyrics_on_the_melody_onsets_pick_it(tmp_path: Path) -> None:
    path = tmp_path / "lyrics.mid"
    _write(path, melody_name="", lyrics=40)
    song, extra = midi_to_song(path, "lmd-lyrics")
    assert extra["melody_signal"] == "lyrics"
    assert len(song.notes) == 320


def test_jittered_onsets_are_unquantised(tmp_path: Path) -> None:
    path = tmp_path / "jitter.mid"
    _write(path, length=0.5, jitter=0.4)
    assert _reason(path) == "unquantised"


def test_random_bytes_are_unreadable(tmp_path: Path) -> None:
    path = tmp_path / "noise.mid"
    path.write_bytes(np.random.default_rng(3).integers(0, 256, 4096, dtype=np.uint8).tobytes())
    assert _reason(path) == "unreadable"


def test_a_file_past_max_bytes_is_unreadable(tmp_path: Path) -> None:
    path = tmp_path / "big.mid"
    _write(path)
    with path.open("ab") as f:
        f.write(b"\0" * (MAX_BYTES + 1 - path.stat().st_size))
    assert path.stat().st_size > MAX_BYTES
    assert _reason(path) == "unreadable"


def test_melody_two_octaves_low_fails_the_gates(tmp_path: Path) -> None:
    path = tmp_path / "low.mid"
    _write(path, transpose=-24)
    reason = _reason(path)
    assert reason.startswith("gates:")
    assert "range" in reason.removeprefix("gates:").split("+")


def test_monophony() -> None:
    def note(start: float, end: float) -> pretty_midi.Note:
        return pretty_midi.Note(velocity=90, pitch=60, start=start, end=end)

    assert monophony([]) == 1.0
    assert monophony([note(0.0, 1.0)]) == 1.0
    # 20 ms of overlap is within the 30 ms allowance; 100 ms is not.
    assert monophony([note(0.0, 1.0), note(0.98, 2.0), note(1.9, 3.0)]) == 0.5
    # Pairs are taken in onset order, whatever order the notes are given in.
    assert monophony([note(2.0, 3.0), note(0.0, 1.0), note(1.0, 2.0)]) == 1.0


def test_pick_melody_prefers_the_named_track_with_most_notes(tmp_path: Path) -> None:
    path = tmp_path / "song.mid"
    _write(path)
    pm = pretty_midi.PrettyMIDI(str(path))
    short = pretty_midi.Instrument(program=0, name="Lead Vox")
    short.notes = [pretty_midi.Note(90, 70, i * 1.0, i * 1.0 + 0.5) for i in range(40)]
    pm.instruments.append(short)
    track, signal = pick_melody(pm)
    assert (track.name, signal) == ("Melody", "name")


def test_candidates_are_the_monophonic_pitched_tracks_in_order() -> None:
    def track(name: str, chords: Sequence[Sequence[int]], *, is_drum: bool = False) -> Any:
        inst = pretty_midi.Instrument(program=0, name=name, is_drum=is_drum)
        for i, chord in enumerate(chords):
            for p in chord:
                inst.notes.append(pretty_midi.Note(90, p, i * 0.5, i * 0.5 + 0.4))
        return inst

    pm = pretty_midi.PrettyMIDI()
    pm.instruments = [
        track("Drums", [[38]] * 40, is_drum=True),
        track("A", [[60 + i % 5] for i in range(40)]),
        track("Triads", [[48, 52, 55]] * 40),
        track("Short", [[67]] * 10),
        track("B", [[72]] * 30),
    ]
    assert [inst.name for inst in candidates(pm)] == ["A", "B"]


def _four_files(raw: Path) -> list[str]:
    """A missing file, an unreadable one, then two that convert."""
    (raw / "bad.mid").write_bytes(b"not a midi file")
    _write(raw / "good.mid")
    _write(raw / "good2.mid", transpose=2)
    return ["gone.mid", "bad.mid", "good.mid", "good2.mid"]


def test_first_song_returns_the_first_file_that_converts(tmp_path: Path) -> None:
    result = first_song(tmp_path, "lmd-0123456789ab", _four_files(tmp_path))
    assert (result.outcome, result.index, result.file) == ("converted", 2, "good.mid")
    assert result.song is not None and result.song.name == "lmd-0123456789ab"
    assert result.facts == {"melody_signal": "name", "melody_track": "Melody"}


def test_first_song_reports_the_last_reason(tmp_path: Path) -> None:
    _write(tmp_path / "anon.mid", melody_name="")
    result = first_song(tmp_path, "lmd-anon", ["gone.mid", "anon.mid"])
    assert (result.outcome, result.index, result.file) == ("no-melody-track", 1, "anon.mid")
    assert result.song is None
    assert result.facts == {}


def test_first_song_with_no_files(tmp_path: Path) -> None:
    result = first_song(tmp_path, "lmd-none", [])
    assert (result.outcome, result.index, result.file) == ("missing", -1, None)
    assert result.song is None


def test_first_song_records_an_unexpected_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "good.mid")

    def broken(path: Path, sid: str, *args: Any, **kw: Any) -> Any:
        raise ValueError("no downbeat")

    monkeypatch.setattr(midi_song, "midi_to_song", broken)
    result = first_song(tmp_path, "lmd-broken", ["good.mid"])
    assert (result.outcome, result.index, result.file) == ("error:ValueError", 0, "good.mid")
    assert result.song is None


def test_first_song_result_pickles(tmp_path: Path) -> None:
    _write(tmp_path / "good.mid")
    result = first_song(tmp_path, "lmd-pickled", ["good.mid"])
    assert result.song is not None
    assert pickle.loads(pickle.dumps(result)) == result


def _first_candidate(
    pm: pretty_midi.PrettyMIDI, found: Sequence[pretty_midi.Instrument]
) -> pretty_midi.Instrument | None:
    return found[0]


def _declines(
    pm: pretty_midi.PrettyMIDI, found: Sequence[pretty_midi.Instrument]
) -> pretty_midi.Instrument | None:
    return None


def test_a_picker_is_asked_only_after_name_and_lyrics(tmp_path: Path) -> None:
    path = tmp_path / "anon.mid"
    _write(path, melody_name="")
    pm = pretty_midi.PrettyMIDI(str(path))
    with pytest.raises(MidiRejected) as info:
        pick_melody(pm)
    assert info.value.reason == "no-melody-track"
    assert pick_melody(pm, _first_candidate) == (candidates(pm)[0], "picked")
    with pytest.raises(MidiRejected) as info:
        pick_melody(pm, _declines)
    assert info.value.reason == "no-melody-track"

    named = tmp_path / "named.mid"
    _write(named)
    asked: list[int] = []

    def counting(
        pm: pretty_midi.PrettyMIDI, found: Sequence[pretty_midi.Instrument]
    ) -> pretty_midi.Instrument | None:
        asked.append(len(found))
        return found[-1]

    track, signal = pick_melody(pretty_midi.PrettyMIDI(str(named)), counting)
    assert (track.name, signal) == ("Melody", "name")
    assert asked == []


def test_midi_to_song_and_first_song_pass_the_picker(tmp_path: Path) -> None:
    _write(tmp_path / "anon.mid", melody_name="")
    song, facts = midi_to_song(tmp_path / "anon.mid", "lmd-picked", picker=_first_candidate)
    assert facts == {"melody_signal": "picked", "melody_track": ""}
    assert len(song.notes) == 320
    found = first_song(tmp_path, "s", ["anon.mid"], _first_candidate)
    assert found.outcome == "converted"
    assert found.facts["melody_signal"] == "picked"
    assert first_song(tmp_path, "s", ["anon.mid"]).outcome == "no-melody-track"
