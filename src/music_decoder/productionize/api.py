"""Public entry point: composer output (or a song) to a mastered release."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from music_decoder.compose.manifest import MIDI_NAME
from music_decoder.productionize import dsp
from music_decoder.productionize.config import (
    ComposerArrangeConfig,
    MasterConfig,
    PopRapBeat,
    PopRapConfig,
    PopRapLead,
    ProductionConfig,
    ProductionStyle,
    beat_master,
    beat_section_joins,
)
from music_decoder.productionize.instruments import synths
from music_decoder.productionize.master import (
    MasterReport,
    encode_mp3,
    master,
    with_lead_in,
    write_wav,
)
from music_decoder.productionize.mix import MixResult, render_mix
from music_decoder.productionize.poprap import PopRapSong, poprap_song
from music_decoder.productionize.poprap_mix import _LEADS, piano_lead_refs, render_poprap_mix
from music_decoder.productionize.qc import DrumGrid, QcReport, SectionJoins, decode_mp3, run_qc
from music_decoder.productionize.samples import PIANO_CREDIT, SampleStore
from music_decoder.productionize.song import (
    ProductionError,
    Song,
    read_manifest,
    song_from_midi,
)
from music_decoder.productionize.take import TakeInfo, read_take
from music_decoder.progress import NullProgress, ProgressCallback
from music_decoder.types import ChordSymbol, Composition


@dataclass(frozen=True)
class Production:
    """Everything :func:`productionize` wrote."""

    wav_path: Path
    mp3_path: Path
    raw_mix_path: Path
    stem_paths: dict[str, Path]
    master: MasterReport
    qc: QcReport | None
    metadata: dict[str, Any] = field(default_factory=dict)


def _check_name(name: str) -> None:
    """Refuse a run name whose files another run could write: ``a`` writes
    ``a_raw.wav`` and ``a_stem_drums.wav``, so no run may be called ``a_raw`` or
    ``a_stem_drums``. Case is ignored, as macOS file names ignore it."""
    last = Path(name).name.lower()
    if last.endswith("_raw") or "_stem_" in last:
        raise ProductionError(
            f"the name {name!r} could overwrite another production's files: "
            "a name must not end in '_raw' or contain '_stem_'"
        )


def _composer_source(
    source: Composition | Path | str,
    progression: Sequence[ChordSymbol] | None,
    key: str | None,
) -> tuple[Path, TakeInfo]:
    """The MIDI file of a composition, a composition folder or a composer MIDI
    file, and what the take records (nothing, for a file without a manifest)
    with the overrides applied. Both styles read every composer source through
    here, so one take gives one song however it is passed."""
    metadata: Mapping[str, Any] | None
    if isinstance(source, Composition):
        path, metadata = source.midi_path, source.metadata
    else:
        path = Path(source).expanduser()
        if path.is_dir():
            path = path / MIDI_NAME
        if not path.is_file():
            raise ProductionError(f"no composer MIDI file at {path}")
        metadata = read_manifest(path)
    take = read_take(metadata) if metadata is not None else TakeInfo()
    return path, take.with_overrides(progression=progression, key=key)


def resolve_song(
    source: Song | Composition | Path | str,
    *,
    progression: Sequence[ChordSymbol] | None = None,
    title: str | None = None,
    key: str | None = None,
    arrange: ComposerArrangeConfig | None = None,
) -> Song:
    """The song for any accepted source: a ``Song``, what ``compose()``
    returned, a composition folder, or a composer MIDI file. ``arrange``
    lays out composer sources (verse style and the rest). ``progression`` and
    a ``key`` that parses re-harmonize a composer source; a ``Song`` is already
    laid out, so ``key`` only tags it."""
    if isinstance(source, Song):
        song = source
    else:
        path, take = _composer_source(source, progression, key)
        song = song_from_midi(path, **take.as_kwargs(), arrange=arrange)
    if title is not None:
        song = replace(song, title=title)
    if key is not None:
        song = replace(song, key=key)
    return song


def resolve_poprap_song(
    source: Song | Composition | Path | str,
    *,
    cfg: PopRapConfig,
    progression: Sequence[ChordSymbol] | None = None,
    title: str | None = None,
    key: str | None = None,
    tempo_bpm: float | None = None,
) -> PopRapSong:
    """The pop-rap song for a composition, a composition folder or a composer
    MIDI file, re-timed to ``tempo_bpm`` when given. ``progression`` and ``key``
    act as in :func:`resolve_song`. A ready ``Song`` is a boom-bap arrangement
    and is refused."""
    if isinstance(source, Song):
        raise ProductionError("pop-rap needs a composer file or composition, not a ready Song")
    path, take = _composer_source(source, progression, key)
    song = poprap_song(path, cfg=cfg, retime_bpm=tempo_bpm, **take.as_kwargs())
    if title is not None:
        song = replace(song, title=title)
    return song


def productionize(
    source: Song | Composition | Path | str,
    *,
    out_dir: Path,
    name: str = "production",
    config: ProductionConfig | None = None,
    samples_dir: Path | None = None,
    progression: Sequence[ChordSymbol] | None = None,
    title: str | None = None,
    key: str | None = None,
    check: bool = True,
    progress: ProgressCallback | None = None,
    tempo_bpm: float | None = None,
) -> Production:
    """Render ``source``, master it, and write ``<name>.wav`` (24-bit),
    ``<name>.mp3`` (320 kbps), the float pre-master mix (``<name>_raw.wav``) and
    one float stem per element (``<name>_stem_<element>.wav``) into ``out_dir``.
    Runs with different names can share ``out_dir``; a run replaces the files of
    an earlier run with its name. A ``name`` that ends in ``_raw`` or contains
    ``_stem_`` is refused, because it could be another run's file.

    ``config.style`` picks the sound. Boom-bap (the default) renders real
    drums, bass, sampled piano and strings from a composer source or a ready
    :class:`Song`. Pop-rap renders trap drums, an 808, a pad, a pluck and a
    lead from a composer source only; it needs ``samples_dir`` only for the
    piano lead.

    ``source`` is what ``compose()`` returned, a composition folder, a
    composer MIDI file, or (boom-bap only) a ready :class:`Song`.
    ``progression`` and ``key`` override what a composer source recorded, and
    act alike on a ``Composition``, its folder and its MIDI file. ``progression``
    names the chords (otherwise the take's own, if it has any, else each bar's
    lowest accompaniment note is its bass root). ``key`` is the MP3's key tag;
    one that parses (e.g. ``"F#m"``) also replaces the take's scale, so it sets
    the home chord and the default title. ``title`` overrides the title tag.
    With ``check`` the acceptance checks run on the result; a failed check is
    reported in ``Production.qc``, not raised. ``progress`` is called with each
    stage's name as it starts.
    ``tempo_bpm`` (pop-rap only) re-times the composition before production:
    every note keeps its pitch and its place in the bar.

    With ``config.poprap.beat == "boom-bap"`` the pop-rap style plays the
    boom-bap beat: its own drums, bass, levels and master loudness
    (``PopRapConfig.boombap``), and the section joins checked against beat 1.
    """
    _check_name(name)
    cb: ProgressCallback = progress if progress is not None else NullProgress()
    cfg = config or ProductionConfig()
    if cfg.style == "pop-rap":
        return _productionize_poprap(
            source,
            out_dir=out_dir,
            name=name,
            cfg=cfg,
            progression=progression,
            title=title,
            key=key,
            check=check,
            cb=cb,
            samples_dir=samples_dir,
            tempo_bpm=tempo_bpm,
        )
    if tempo_bpm is not None:
        raise ProductionError("tempo_bpm is for the pop-rap style")
    return _productionize_boombap(
        source,
        out_dir=out_dir,
        name=name,
        cfg=cfg,
        progression=progression,
        title=title,
        key=key,
        check=check,
        cb=cb,
        samples_dir=samples_dir,
    )


@dataclass(frozen=True)
class _Delivery:
    """How a style's master is checked: the tail it ends in, the note its drum
    onsets are held to, whether the beat jitter is checked or only reported (a
    beat tracker is unreliable on half-time trap), how section joins are held,
    and the MP3 guard's settings (pop-rap only)."""

    tail_s: float
    drum_grid: DrumGrid
    check_beat_jitter: bool
    section_joins: SectionJoins
    mp3_guard: PopRapConfig | None


def _delivery(cfg: ProductionConfig) -> _Delivery:
    """The delivery of ``cfg``'s style."""
    if cfg.style == "pop-rap":
        return _Delivery(
            tail_s=cfg.poprap.form.tail_s,
            drum_grid="16th",
            check_beat_jitter=False,
            section_joins=beat_section_joins(cfg.poprap),
            mp3_guard=cfg.poprap,
        )
    return _Delivery(
        tail_s=cfg.mix.tail_s,
        drum_grid="8th",
        check_beat_jitter=True,
        section_joins="bar",
        mp3_guard=None,
    )


def _metadata(
    song: Song | PopRapSong,
    cfg: ProductionConfig,
    delivery: _Delivery,
    *,
    style: ProductionStyle,
    verse_style: str | None,
    percussion: list[str],
    credits: list[str],
    lead: PopRapLead | None,
    beat: PopRapBeat | None,
) -> dict[str, Any]:
    """What the report says about a production, in the report's key order. A
    style with the MP3 guard also counts its passes (none yet)."""
    metadata: dict[str, Any] = {
        "title": song.title,
        "verse_style": verse_style,
        "key": song.key,
        "tempo_bpm": song.grid.tempo_bpm,
        "duration_s": song.body_s + delivery.tail_s + cfg.master.lead_in_s,
        "sections": [s.name for s in song.sections],
        "notes": song.source,
        "percussion": percussion,
        "credits": credits,
        "style": style,
        "lead": lead,
        "beat": beat,
    }
    if delivery.mp3_guard is not None:
        metadata["mp3_guard_passes"] = 0
    return metadata


def _productionize_boombap(
    source: Song | Composition | Path | str,
    *,
    out_dir: Path,
    name: str,
    cfg: ProductionConfig,
    progression: Sequence[ChordSymbol] | None,
    title: str | None,
    key: str | None,
    check: bool,
    cb: ProgressCallback,
    samples_dir: Path | None = None,
) -> Production:
    song = resolve_song(source, progression=progression, title=title, key=key, arrange=cfg.arrange)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = SampleStore(samples_dir)

    with tempfile.TemporaryDirectory(prefix="productionize-") as tmp:
        mix = render_mix(song, cfg, store, Path(tmp), cb)
    delivery = _delivery(cfg)
    metadata = _metadata(
        song,
        cfg,
        delivery,
        style="boom-bap",
        verse_style=cfg.arrange.verse_style,
        percussion=[layer.option for layer in cfg.percussion.layers],
        credits=[PIANO_CREDIT],
        lead=None,
        beat=None,
    )
    return _master_and_report(
        song, mix, cfg, delivery, out_dir=out_dir, name=name, metadata=metadata, check=check, cb=cb
    )


def _productionize_poprap(
    source: Song | Composition | Path | str,
    *,
    out_dir: Path,
    name: str,
    cfg: ProductionConfig,
    progression: Sequence[ChordSymbol] | None,
    title: str | None,
    key: str | None,
    check: bool,
    cb: ProgressCallback,
    samples_dir: Path | None = None,
    tempo_bpm: float | None = None,
) -> Production:
    song = resolve_poprap_song(
        source, cfg=cfg.poprap, progression=progression, title=title, key=key, tempo_bpm=tempo_bpm
    )
    cfg = replace(cfg, master=beat_master(cfg.poprap, cfg.master))
    lead = _LEADS[cfg.poprap.lead]
    # Look for what the lead plays before writing anything: the guitar (the lead,
    # or the synth's hook-2 double) or the piano samples (fetched, or offline
    # failed on).
    if lead.needs_guitar:
        synths.require_guitar(cfg.poprap.guitar_lead)
    store = None
    if lead.needs_samples:
        store = SampleStore(samples_dir)
        store.ensure(piano_lead_refs(song, cfg.poprap))
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="productionize-") as tmp:
        mix = render_poprap_mix(song, cfg.poprap, Path(tmp), cb, store=store)
    delivery = _delivery(cfg)
    metadata = _metadata(
        song,
        cfg,
        delivery,
        style="pop-rap",
        verse_style=None,
        percussion=[],
        credits=[PIANO_CREDIT] if lead.needs_samples else [],
        lead=cfg.poprap.lead,
        beat=cfg.poprap.beat,
    )
    return _master_and_report(
        song, mix, cfg, delivery, out_dir=out_dir, name=name, metadata=metadata, check=check, cb=cb
    )


def mp3_true_peak_dbtp(mp3: Path, master_cfg: MasterConfig) -> float:
    """The MP3's true peak as ``run_qc`` measures it (decoded to float)."""
    audio, _ = decode_mp3(mp3)
    return dsp.gain_to_db(dsp.true_peak(audio, master_cfg.oversample))


_Export = tuple[MasterReport, Path, Path]  # the master's report, its WAV and its MP3


def _guard_mp3_peak(
    export: _Export,
    master_and_export: Callable[[MasterConfig], _Export],
    cfg: ProductionConfig,
    guard: PopRapConfig,
) -> tuple[_Export, int]:
    """Re-master with a lower ceiling while the MP3's true peak is within
    ``guard``'s margin of the delivery ceiling (or above it), at most
    ``guard.mp3_guard_attempts`` times. The last export and the passes made."""
    master_cfg = cfg.master
    threshold = cfg.qc.mp3_true_peak_max_dbtp - guard.mp3_guard_margin_db
    passes = 0
    while passes < guard.mp3_guard_attempts:
        excess = mp3_true_peak_dbtp(export[2], master_cfg) - threshold
        if excess <= 0.0:
            break
        master_cfg = replace(
            master_cfg,
            ceiling_dbtp=master_cfg.ceiling_dbtp - (excess + guard.mp3_guard_margin_db),
        )
        export = master_and_export(master_cfg)
        passes += 1
    return export, passes


def _master_and_report(
    song: Song | PopRapSong,
    mix: MixResult,
    cfg: ProductionConfig,
    delivery: _Delivery,
    *,
    out_dir: Path,
    name: str,
    metadata: dict[str, Any],
    check: bool,
    cb: ProgressCallback,
) -> Production:
    """Write the raw mix and stems, master, export, check and report. The part
    of :func:`productionize` the two styles share."""
    sr = song.grid.sample_rate
    raw_mix_path = write_wav(out_dir / f"{name}_raw.wav", mix.mix, sr, subtype="FLOAT")
    stem_paths = {
        stem: write_wav(out_dir / f"{name}_stem_{stem}.wav", audio, sr, subtype="FLOAT")
        for stem, audio in mix.stems.items()
    }

    tags = {"title": song.title, "TBPM": str(round(song.grid.tempo_bpm)), "genre": cfg.master.genre}
    if song.key:
        tags["TKEY"] = song.key

    def master_and_export(master_cfg: MasterConfig) -> _Export:
        cb("master", 0.0)
        mastered, rep = master(mix.mix, master_cfg, sr)
        cb("export", 0.0)
        wav = write_wav(
            out_dir / f"{name}.wav", with_lead_in(mastered, master_cfg, sr), sr, subtype="PCM_24"
        )
        return rep, wav, encode_mp3(wav, out_dir / f"{name}.mp3", tags, master_cfg)

    export = master_and_export(cfg.master)
    if delivery.mp3_guard is not None:
        export, metadata["mp3_guard_passes"] = _guard_mp3_peak(
            export, master_and_export, cfg, delivery.mp3_guard
        )
    report, wav_path, mp3_path = export

    qc = None
    if check:
        cb("checks", 0.0)
        qc = run_qc(
            song,
            wav_path,
            mp3_path,
            mix.drum_onsets_s,
            cfg.qc,
            cfg.master,
            tail_s=delivery.tail_s,
            drum_grid=delivery.drum_grid,
            check_beat_jitter=delivery.check_beat_jitter,
            section_joins=delivery.section_joins,
        )
    (out_dir / f"{name}.json").write_text(
        json.dumps(
            {
                "metadata": metadata,
                "master": asdict(report),
                "qc": qc.to_dict() if qc is not None else None,
            },
            indent=2,
        )
    )
    return Production(
        wav_path=wav_path,
        mp3_path=mp3_path,
        raw_mix_path=raw_mix_path,
        stem_paths=stem_paths,
        master=report,
        qc=qc,
        metadata=metadata,
    )
