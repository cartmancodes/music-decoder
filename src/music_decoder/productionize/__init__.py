"""Release-quality production of composer output.

``productionize()`` takes what ``compose()`` wrote and renders it as a
mastered instrumental in one of two styles, chosen by
``ProductionConfig.style``:

- ``"boom-bap"`` (the default): a real multi-mic drum kit, a synthesized
  bass, a sampled grand piano and soundfont strings.
- ``"pop-rap"``: synthesized drums and bass (a trap beat with an 808, or a
  boom-bap beat), a pad, a pluck and a guitar, synth or piano lead. Only the
  piano lead plays samples: the boom-bap grand's, fetched when missing.

Either is mixed, mastered to a loudness target and checked against
acceptance tests.
"""

from music_decoder.productionize.api import Production, productionize
from music_decoder.productionize.config import (
    BoomBapBeatConfig,
    PopRapBeat,
    PopRapConfig,
    ProductionConfig,
)
from music_decoder.productionize.hisaab import hisaab_song
from music_decoder.productionize.qc import QcReport
from music_decoder.productionize.song import (
    ProductionError,
    Song,
    song_from_composition,
    song_from_midi,
)

__all__ = [
    "BoomBapBeatConfig",
    "PopRapBeat",
    "PopRapConfig",
    "Production",
    "ProductionConfig",
    "ProductionError",
    "QcReport",
    "Song",
    "hisaab_song",
    "productionize",
    "song_from_composition",
    "song_from_midi",
]
