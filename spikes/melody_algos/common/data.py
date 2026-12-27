"""Training data for the spikes, exported once from the project's corpus.

    python spikes/melody_algos/common/data.py export

writes, under ``ROOT/data``:

``windows_train.npz``, ``windows_valid.npz``
    8-bar passages that start at a phrase start and have every onset on the eighth grid (the
    passages the judge's target is set from). Arrays, one row per passage:
    ``pitch`` int8 [N, 64]: per eighth slot, the onset's pitch relative to the song's anchor
    (the tonic at or below the song's median pitch), ``REL_LO..REL_HI``, or ``NO_ONSET``;
    ``root`` int8 [N, 64] chord root relative to the tonic (0..11); ``quality`` int8 [N, 64]
    index into ``QUALITIES`` (9 = no chord, 8 = other); ``mode`` int8 [N] (0 major, 1 minor);
    ``tempo`` int16 [N]; ``since``/``until`` int8 [N, 64] bars since the phrase began / until
    it ends (15 = unknown); ``restate`` int8 [N, 64] 1 inside a phrase whose letter occurred
    before; ``song`` int32 [N] index into ``names``; ``bar`` int16 [N] first bar in the song.
``songs_train.jsonl``, ``songs_valid.jsonl``
    Whole songs, one JSON object per line: ``name``, ``mode``, ``tonic_pc``, ``tempo``,
    ``anchor`` (MIDI), ``notes`` [[onset in sixteenths, duration in sixteenths, MIDI pitch]],
    ``chords`` [[start, end (sixteenths), root relative to the tonic, quality index]],
    ``phrases`` [[letter, first bar, bars]] (capital letters are melodic phrases; a repeated
    letter is a restatement), ``bar_keys`` [[tonic_pc, mode]].

The training part is the judge's own training part (POP909, the Lakh records and the picked
Lakh records); the validation part is the judge's validation part. The held-out songs are not
exported: they set the judge's target and the reference numbers.
"""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.contract import REL_HI, REL_LO, ROOT  # noqa: E402

NO_ONSET = -128
DATASETS = Path.home() / ".music-decoder/datasets"
DATA = ROOT / "data"


def corpus_parts() -> tuple[dict, dict[str, list[str]]]:
    """(name -> Song, split name -> names): the judge's own split, picked songs in train."""
    from music_decoder.compose import phrase_train as pt
    from music_decoder.corpus.labels import read_labels
    from music_decoder.corpus.record import read_records

    good = {n for n, v in read_labels(DATASETS / "lakh/labels.jsonl").items() if v == "good"}
    songs = {
        **pt.pop909_songs(DATASETS / "pop909-hsa/POP909"),
        **read_records(DATASETS / "lakh/songs"),
    }
    songs = {n: s for n, s in songs.items() if s.notes}
    parts = pt.split_aimed(sorted(songs), good.__contains__, pt.SPLIT_SEED)
    extra = read_records(DATASETS / "lakh/songs-picked-train")
    extra = {n: s for n, s in extra.items() if s.notes and n not in songs}
    parts["train"] = parts["train"] + sorted(extra)
    return {**songs, **extra}, parts


def passages(song) -> list[tuple[int, np.ndarray, dict[str, np.ndarray]]]:
    """(first bar, tokens[128], conditioning) of the song's eighth-only 8-bar phrase starts."""
    from music_decoder.compose import phrase_train as pt
    from music_decoder.compose.phrase_tokens import encode_song, phrase_starts

    piece = pt._Piece(song, encode_song(song, REL_LO, REL_HI), phrase_starts(song))
    return [(b, tok, cond) for b, (tok, cond) in pt._windows(piece)]


def _song_row(song) -> dict:
    from music_decoder.compose.phrase_tokens import anchor_pitch, chord_code

    middle = int(np.median([n.pitch for n in song.notes]))
    chords = []
    for c in song.chords:
        root, quality = chord_code(c.pcs, song.key_at(c.start // 16)[0])
        chords.append([c.start, c.end, root, quality])
    return {
        "name": song.name,
        "mode": song.mode,
        "tonic_pc": song.tonic_pc,
        "tempo": song.tempo,
        "anchor": anchor_pitch(song.tonic_pc, middle),
        "notes": [[n.onset, n.duration, n.pitch] for n in song.notes],
        "chords": chords,
        "phrases": [list(p) for p in song.phrases],
        "bar_keys": [[pc, mode] for pc, mode in song.bar_keys],
    }


def export() -> None:
    songs, parts = corpus_parts()
    DATA.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid"):
        names = parts[split]
        cols: dict[str, list] = {k: [] for k in (
            "pitch", "root", "quality", "mode", "tempo", "since", "until", "restate", "song", "bar"
        )}  # fmt: skip
        with (DATA / f"songs_{split}.jsonl").open("w") as fh:
            for i, name in enumerate(names):
                song = songs[name]
                fh.write(json.dumps(_song_row(song)) + "\n")
                for bar, tok, cond in passages(song):
                    pitch = np.where(tok[::2] > 0, tok[::2] - 1 + REL_LO, NO_ONSET)
                    cols["pitch"].append(pitch)
                    for k in ("root", "quality", "since", "until", "restate"):
                        cols[k].append(cond[k][::2])
                    cols["mode"].append(int(cond["mode"][0]))
                    cols["tempo"].append(song.tempo)
                    cols["song"].append(i)
                    cols["bar"].append(bar)
        np.savez_compressed(
            DATA / f"windows_{split}.npz",
            names=np.array(names),
            **{k: np.asarray(v, dtype={"tempo": np.int16, "song": np.int32, "bar": np.int16}.get(k, np.int8)) for k, v in cols.items()},
        )  # fmt: skip
        print(split, len(names), "songs", len(cols["song"]), "passages", flush=True)


@cache
def windows(split: str = "train") -> dict[str, np.ndarray]:
    """The exported passages of ``split`` ("train" or "valid") as a dict of arrays."""
    with np.load(DATA / f"windows_{split}.npz") as z:
        return {k: z[k] for k in z.files}


def songs(split: str = "train") -> list[dict]:
    """The exported whole songs of ``split`` ("train" or "valid")."""
    return [json.loads(line) for line in (DATA / f"songs_{split}.jsonl").open()]


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export()
    else:
        raise SystemExit(__doc__)
