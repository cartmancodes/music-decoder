"""Render a tune over its chords to MP3: the melody on piano, the chords held softly below.

    python spikes/melody_algos/common/render.py ALGO PIECE K OUT.mp3
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import contract  # noqa: E402
from common.contract import SLOTS_PER_BAR, Spec  # noqa: E402


def render_mp3(spec: Spec, tune: Sequence[Sequence[int]], mp3: Path) -> None:
    import pretty_midi

    from music_decoder import synth

    eighth = 30.0 / spec.tempo
    bar_s = SLOTS_PER_BAR * eighth
    lead = pretty_midi.Instrument(program=0, name="melody")
    for note in contract.to_notes(spec, tune):
        lead.notes.append(pretty_midi.Note(96, note.pitch, note.start_s, note.end_s))
    pad = pretty_midi.Instrument(program=4, name="chords")
    for bar, pcs in enumerate(spec.bar_chord_pcs()):
        root = spec.chord_of_bar(bar).root_pc
        voiced = [36 + root] + sorted(48 + (pc - root) % 12 + root for pc in pcs)
        for pitch in voiced:
            pad.notes.append(pretty_midi.Note(52, pitch, bar * bar_s, (bar + 0.97) * bar_s))
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(spec.tempo))
    pm.instruments += [lead, pad]
    mp3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        midi, wav = Path(tmp) / "tune.mid", Path(tmp) / "tune.wav"
        pm.write(str(midi))
        synth.render_wav(midi, wav)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "192k", str(mp3)],
            check=True,
        )


if __name__ == "__main__":
    algo, piece, k, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    spec = contract.pieces()[piece]
    rows = contract.read_tunes(contract.ROOT / "out" / algo / "tunes.jsonl")
    tune = next(r["tune"] for r in rows if r["piece"] == piece and r["k"] == k)
    render_mp3(spec, tune, out)
    print(out)
