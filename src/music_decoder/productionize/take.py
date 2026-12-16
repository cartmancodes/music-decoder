"""What a take says about itself: its tempo, progression, scale, title and key.

A take's manifest records them, and a caller of ``productionize`` may replace the
progression and the key. Key tags (``"F#m"``, ``"Bb"``) are read here too.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from music_decoder.types import FLAT_TO_SHARP, ChordSymbol, Scale


def _key_label(scale: str) -> str:
    """``"A:minor"`` -> ``"Am"``; ``"C:major"`` -> ``"C"``."""
    tonic, _, mode = scale.partition(":")
    return tonic + ("m" if mode == "minor" else "")


def parse_key_tag(key: str) -> Scale | None:
    """The scale a key tag such as ``"F#m"`` or ``"Bb"`` names (flats map to
    sharps; an ``m``, ``min`` or ``minor`` suffix makes it minor), or ``None``
    when the tag does not parse (``"C major"``, ``"Cmaj"``, ``""``)."""
    match = re.fullmatch(r"([A-G][#b]?)(m|min|minor)?", key.strip()) if key else None
    if not match:
        return None
    tonic = FLAT_TO_SHARP.get(match.group(1), match.group(1))
    return Scale(tonic, "minor" if match.group(2) is not None else "major")


def scale_title(scale: Scale) -> str:
    """The title a take in ``scale`` gets: ``"Composition in A minor"``."""
    return f"Composition in {scale.tonic} {scale.mode}"


@dataclass(frozen=True)
class TakeInfo:
    """The tempo, progression, scale, title and key of a take. ``None`` is what
    the take does not record: the song builders then read the tempo from the
    file, the chords from the accompaniment, and give their own title."""

    tempo_bpm: float | None = None
    progression: Sequence[ChordSymbol] | None = None
    scale: Scale | None = None
    title: str | None = None
    key: str = ""

    def with_overrides(
        self, *, progression: Sequence[ChordSymbol] | None, key: str | None
    ) -> TakeInfo:
        """This take with an explicit ``progression`` replacing its own. An
        explicit ``key`` that parses (``"Am"``, ``"Bb"``) replaces the scale and
        the title; one that does not (``"C major"``) is a tag only and leaves the
        scale and title alone."""
        take = self
        if progression is not None:
            take = replace(take, progression=progression)
        if key is not None:
            take = replace(take, key=key)
            named = parse_key_tag(key)
            if named is not None:
                take = replace(take, scale=named, title=scale_title(named))
        return take

    def as_kwargs(self) -> dict[str, Any]:
        """The keyword arguments of ``song_from_midi`` and ``poprap_song``. A take
        with no title leaves theirs (``"Composition (Instrumental)"``)."""
        kw: dict[str, Any] = {
            "tempo_bpm": self.tempo_bpm,
            "progression": self.progression,
            "scale": self.scale,
            "title": self.title,
            "key": self.key,
        }
        if self.title is None:
            del kw["title"]
        return kw


def read_take(metadata: Mapping[str, Any]) -> TakeInfo:
    """What a take's metadata records. The title and key are built from the
    recorded scale as written, so a flat stays a flat (``"Bb:minor"`` gives
    ``"Composition in Bb minor"`` and ``"Bbm"``)."""
    labels = metadata.get("progression") or []
    scale = str(metadata.get("scale", ""))
    tempo = metadata.get("tempo_bpm")
    return TakeInfo(
        tempo_bpm=float(tempo) if tempo is not None else None,
        progression=[ChordSymbol.parse(str(label)) for label in labels] or None,
        scale=Scale.parse(scale) if scale else None,
        title=f"Composition in {scale.replace(':', ' ')}" if scale else "Composition",
        key=_key_label(scale) if scale else "",
    )
