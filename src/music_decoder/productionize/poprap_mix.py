"""Pop-rap pre-master mix: the layout rendered to buses, levelled and summed.

Every bus (drums, 808, pad, pluck, fx, lead) is rendered alone, given its
sends, set to a fixed RMS level and summed. The sum is made mono below the
crossover and faded out; the master is the only stage that sees the whole song.
Every random draw comes from its own generator, keyed by the config seed, the
stream and the event's position in it, so a render is reproducible.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from music_decoder.productionize import boombap_beat, dsp
from music_decoder.productionize.config import (
    HALL,
    PLATE,
    MixConfig,
    PopRapConfig,
    PopRapFormConfig,
    PopRapLead,
    PopRapMixConfig,
    _beat_spec,
    _BeatSpec,
    beat_config,
)
from music_decoder.productionize.dsp import Audio
from music_decoder.productionize.instruments import boombap_kit, synths, trap
from music_decoder.productionize.instruments.piano import piano_note_refs, render_piano_notes
from music_decoder.productionize.mix import MixResult, fade_out, mono_low_end
from music_decoder.productionize.poprap import (
    DrumHit,
    PopRapSong,
    drum_hits,
    lead_notes,
    pad_events,
    pluck_notes,
)
from music_decoder.productionize.samples import SampleRef, SampleStore
from music_decoder.productionize.song import NoteEvent, ProductionError
from music_decoder.progress import NullProgress, ProgressCallback

POPRAP_STEMS = ("drums", "808", "pad", "pluck", "fx", "lead")

# Random streams: the first number of each generator's seed sequence.
_KICK, _PUNCH, _CLAP, _HAT, _CRASH, _RISER, _PAD, _PLUCK_PAN = range(8)


def poprap_length(song: PopRapSong, cfg: PopRapFormConfig) -> int:
    """Samples in the render buffer: the sections plus the tail."""
    return song.grid.samples(song.body_s + cfg.tail_s)


class _Buses:
    """The stereo buses being built, and the placing of clips on them."""

    def __init__(self, n: int, sr: int, seed: int) -> None:
        self.sr = sr
        self.seed = seed
        self.audio: dict[str, Audio] = {
            k: np.zeros((n, 2)) for k in ("drums", "808", "pad", "pluck", "fx")
        }

    def rng(self, stream: int, index: int) -> np.random.Generator:
        return np.random.default_rng((self.seed, stream, index))

    def put(
        self, bus: str, clip: Audio, start_s: float, pan: float = 0.0, gain: float = 1.0
    ) -> None:
        dsp.mix_into(self.audio[bus], dsp.constant_power_pan(clip, pan), start_s, self.sr, gain)


# A beat's drums, placed on the buses: returns the kick envelope.
_DrumRenderer = Callable[[PopRapSong, PopRapConfig, _Buses, ProgressCallback], Audio]


def _kick_envelope(
    kick_times: Sequence[float], release_s: float, n: int, sr: int
) -> npt.NDArray[np.float64]:
    """``n`` samples of 1 at each kick falling linearly to 0 over ``release_s``
    (the higher where two overlap): what the pad and pluck duck under."""
    env = np.zeros(n)
    release = np.linspace(1.0, 0.0, int(release_s * sr))
    for t in kick_times:
        a = round(t * sr)
        if a < n:
            seg = env[a : a + len(release)]
            np.maximum(seg, release[: len(seg)], out=seg)
    return env


def _place_riser(buses: _Buses, hit: DrumHit, index: int) -> None:
    """The riser ``hit`` on the fx bus; ``index`` counts the risers before it."""
    riser = trap.riser(hit.length_s, buses.sr, buses.rng(_RISER, index))
    buses.put("fx", riser, hit.time_s, gain=hit.velocity)


def _render_drums(
    song: PopRapSong, cfg: PopRapConfig, buses: _Buses, progress: ProgressCallback
) -> Audio:
    """Place drums, 808 and riser; return the kick envelope (1 at a kick, 0 after its release)."""
    sr, drums = buses.sr, cfg.drums
    n = len(buses.audio["drums"])
    counts = dict.fromkeys(("kick", "clap", "hat", "crash", "riser"), 0)
    hits = drum_hits(song, drums, riser_bars=cfg.form.riser_bars)
    progress("drums", 0.0)
    progress("808", 0.0)  # the 808 is placed in the same pass
    for hit in hits:
        stream = "hat" if hit.kind == "open_hat" else hit.kind
        i = counts[stream]
        counts[stream] += 1
        t = hit.time_s
        if hit.kind == "kick":
            sub = trap.sub_808(hit.pitch, hit.length_s, drums, sr, buses.rng(_KICK, i))
            buses.put("808", sub, t, gain=hit.velocity * drums.sub_gain)
            buses.put("drums", trap.kick_punch(sr, buses.rng(_PUNCH, i)), t, gain=hit.velocity)
        elif hit.kind == "clap":
            buses.put("drums", trap.clap(sr, buses.rng(_CLAP, i)), t, hit.pan, hit.velocity)
        elif hit.kind in ("hat", "open_hat"):
            clip = trap.hat(hit.kind == "open_hat", hit.velocity, sr, buses.rng(_HAT, i))
            buses.put("drums", clip, t, hit.pan)
        elif hit.kind == "crash":
            buses.put("drums", trap.crash(sr, buses.rng(_CRASH, i)), t, hit.pan)
        else:
            _place_riser(buses, hit, i)
    kicks = [hit.time_s for hit in hits if hit.kind == "kick"]
    return _kick_envelope(kicks, drums.sidechain_release_s, n, sr)


def _hits(song: PopRapSong, cfg: PopRapConfig) -> list[DrumHit]:
    """The drum hits of ``cfg``'s beat."""
    hits: Callable[[PopRapSong, PopRapConfig], list[DrumHit]] = globals()[_beat(cfg).hits]
    return hits(song, cfg)


def _trap_hits(song: PopRapSong, cfg: PopRapConfig) -> list[DrumHit]:
    return drum_hits(song, cfg.drums, riser_bars=cfg.form.riser_bars)


def _boombap_hits(song: PopRapSong, cfg: PopRapConfig) -> list[DrumHit]:
    return boombap_beat.boombap_hits(song, cfg.boombap, cfg.drums, riser_bars=cfg.form.riser_bars)


def _beat(cfg: PopRapConfig) -> _BeatSpec:
    """``cfg``'s beat; a name outside the table plays the trap drums, as before it."""
    return _beat_spec(cfg, "trap")


def _render_boombap_drums(
    song: PopRapSong, cfg: PopRapConfig, buses: _Buses, progress: ProgressCallback
) -> Audio:
    """Place the boom-bap kit, the bass (on the 808 bus) and the riser; return the
    kick envelope. The random streams are the trap kit's, counted per stream."""
    sr, beat = buses.sr, cfg.boombap
    n = len(buses.audio["drums"])
    counts = dict.fromkeys(("kick", "clap", "hat", "crash", "riser"), 0)
    progress("drums", 0.0)
    progress("808", 0.0)  # the bass is placed in the same pass
    hits = _hits(song, cfg)
    for hit in hits:
        i = counts[hit.kind]
        counts[hit.kind] += 1
        t = hit.time_s
        if hit.kind == "kick":
            buses.put("drums", boombap_kit.kick(sr), t, gain=hit.velocity)
        elif hit.kind == "clap":
            buses.put("drums", boombap_kit.snare(sr, buses.rng(_CLAP, i)), t, hit.pan, hit.velocity)
        elif hit.kind == "hat":
            clip = boombap_kit.hat(sr, buses.rng(_HAT, i)) * hit.velocity
            buses.put("drums", clip, t, hit.pan)
        elif hit.kind == "crash":
            clip = trap.crash(sr, buses.rng(_CRASH, i)) * beat.crash_gain
            buses.put("drums", clip, t, hit.pan)
        else:
            _place_riser(buses, hit, i)
    for note in boombap_beat.bass_notes(song, beat):
        clip = boombap_kit.bass(note.pitch, note.length_s, sr, beat, start_pitch=note.from_pitch)
        buses.put("808", clip, note.start_s, gain=note.gain)
    kicks = [hit.time_s for hit in hits if hit.kind == "kick"]
    return _kick_envelope(kicks, cfg.drums.sidechain_release_s, n, sr)


def _render_pad_and_pluck(
    song: PopRapSong, cfg: PopRapConfig, buses: _Buses, progress: ProgressCallback
) -> None:
    sr = buses.sr
    progress("pad", 0.0)
    for i, event in enumerate(pad_events(song, cfg)):
        clip = synths.pad_chord(event.pitches, event.length_s, cfg.pad, sr, buses.rng(_PAD, i))
        buses.put("pad", clip, event.start_s, gain=event.gain)
    progress("pluck", 0.0)
    spread = cfg.pluck.pan_spread
    for i, note in enumerate(pluck_notes(song)):
        pan = buses.rng(_PLUCK_PAN, i).uniform(-spread, spread)
        clip = synths.pluck(
            note.pitch, note.end_s - note.start_s, note.velocity / 127, cfg.pluck, sr
        )
        buses.put("pluck", clip, note.start_s, pan)


def _fit(x: Audio, n: int) -> Audio:
    """``x`` padded with zeros or trimmed along axis 0 to exactly ``n`` samples."""
    if len(x) >= n:
        return x[:n]
    pad = [(0, n - len(x))] + [(0, 0)] * (x.ndim - 1)
    return np.pad(x, pad)


def _lead(
    kind: PopRapLead,
    notes: list[NoteEvent],
    n: int,
    song: PopRapSong,
    cfg: PopRapConfig,
    work_dir: Path,
    store: SampleStore | None,
    *,
    pedal: bool,
) -> Audio:
    """One lead as a mono clip of exactly ``n`` samples; silence when it has no notes.
    ``store`` and ``pedal`` are the piano's (:func:`_piano`).

    The renderers size their clip as ``int(total_s * sr)``, which can fall one sample
    short of ``n`` (float rounding), so the clip is fitted to ``n``.
    """
    if kind == "piano":
        assert store is not None  # _render_lead refuses the piano lead without one
        return _piano(notes, n, song, cfg, store, pedal=pedal)
    sr = song.grid.sample_rate
    if not notes:
        return np.zeros(n)
    if kind == "synth":
        clip = synths.synth_lead(notes, n / sr, cfg.synth_lead, sr)
    else:
        clip = synths.guitar_lead(notes, n / sr, cfg.guitar_lead, song.grid.tempo_bpm, work_dir, sr)
    return _fit(clip, n)


@dataclass(frozen=True)
class _LeadSpec:
    """What differs between the leads."""

    double: PopRapLead  # the instrument that doubles hook 2
    level: Callable[[PopRapMixConfig], float]  # the lead bus's RMS target, dBFS
    peak_ratio: Callable[[PopRapMixConfig], float] | None  # its soft limit, x its RMS
    needs_samples: bool  # the sampled piano: a sample store
    needs_guitar: bool  # the soundfont guitar (FluidSynth), as the lead or its double


# The hook-2 double of the guitar and the synth is the other one; the piano's is a
# second piano (the user wanted the double kept, but on piano).
_LEADS: dict[PopRapLead, _LeadSpec] = {
    "guitar": _LeadSpec(
        "synth", lambda m: m.lead_guitar_dbfs, None, needs_samples=False, needs_guitar=True
    ),
    "synth": _LeadSpec(
        "guitar", lambda m: m.lead_synth_dbfs, None, needs_samples=False, needs_guitar=True
    ),
    "piano": _LeadSpec(
        "piano",
        lambda m: m.lead_piano_dbfs,
        lambda m: m.lead_piano_peak_ratio,
        needs_samples=True,
        needs_guitar=False,
    ),
}


def _piano(
    notes: list[NoteEvent],
    n: int,
    song: PopRapSong,
    cfg: PopRapConfig,
    store: SampleStore,
    *,
    pedal: bool,
) -> npt.NDArray[np.float64]:
    """``notes`` on the boom-bap piano, levelled against the sections with a lead, as
    a mono clip of ``n`` samples. Summed to mono because a wide piano under the
    ping-pong delay pulls the mix below the stereo-correlation floor.

    With ``pedal`` (the lead) the pedal holds notes to their bar end until the song's
    tail. Without it (the hook-2 double) every note is a tail note: it rings for its
    own length, as the guitar double plays it, then releases with the piano's tail.
    """
    if not notes:
        return np.zeros(n)
    spans = [song.section_span(i) for i, s in enumerate(song.sections) if s.lead != "none"]
    clip = render_piano_notes(
        notes,
        bar_s=song.grid.bar_s,
        tail_start_s=song.body_s if pedal else 0.0,
        level_spans=spans,
        sr=song.grid.sample_rate,
        cfg=cfg.piano_lead,
        store=store,
        n_samples=n,
    )
    return _fit(clip.mean(axis=1), n)


def piano_lead_refs(song: PopRapSong, cfg: PopRapConfig) -> list[SampleRef]:
    """The samples the piano lead loads, which cover its hook-2 double too (the
    double plays some of the lead's notes, and a sample depends only on pitch and
    velocity)."""
    main, _ = lead_notes(song)
    return list(
        piano_note_refs(main, bar_s=song.grid.bar_s, tail_start_s=song.body_s, cfg=cfg.piano_lead)
    )


def _render_lead(
    song: PopRapSong, cfg: PopRapConfig, n: int, work_dir: Path, store: SampleStore | None = None
) -> Audio:
    """The main lead, the hook-2 double, then the ping-pong delay and the plate."""
    sr, bus = song.grid.sample_rate, cfg.lead_bus
    main, double = lead_notes(song)
    spec = _LEADS[cfg.lead]
    if spec.needs_samples and store is None:
        raise ProductionError("the piano lead needs a sample store")
    lead = dsp.constant_power_pan(
        _lead(cfg.lead, main, n, song, cfg, work_dir, store, pedal=True), 0.0
    )
    if double:
        doubled = _lead(spec.double, double, n, song, cfg, work_dir, store, pedal=False)
        lead += bus.double_gain * dsp.constant_power_pan(doubled, bus.double_pan)
    d = int(bus.delay_beats * song.grid.beat_s * sr)
    echo = np.zeros_like(lead)
    if 0 < d < n:
        echo[d:, 0] = lead[: n - d, 1] * bus.delay_first
    if 0 < 2 * d < n:
        echo[2 * d :, 1] = lead[: n - 2 * d, 0] * bus.delay_second
    return lead + echo + bus.plate_send * dsp.reverb(lead, PLATE, sr)


def _level(x: Audio, target_dbfs: float, silence: float, peak_ratio: float | None) -> Audio:
    """``x`` set to ``target_dbfs`` RMS over its audible samples, optionally soft-limited."""
    audible = x[np.abs(x).sum(axis=1) > silence]
    level = dsp.rms(audible)
    if level <= 0.0:
        return np.zeros_like(x)
    target = dsp.db_to_gain(target_dbfs)
    out: Audio = x * (target / level)
    if peak_ratio is not None:
        out = dsp.soft_limit(out, peak_ratio * target)
    return out


def render_poprap_mix(
    song: PopRapSong,
    cfg: PopRapConfig,
    work_dir: Path,
    progress: ProgressCallback | None = None,
    store: SampleStore | None = None,
) -> MixResult:
    """Render every bus, level it, and sum to the pre-master mix.

    ``store`` holds the piano samples; only the piano lead needs it. Under the
    boom-bap beat the drums, the bass and the levels are that beat's
    (:func:`beat_config`).
    """
    cb: ProgressCallback = progress if progress is not None else NullProgress()
    cfg = beat_config(cfg)
    sr = song.grid.sample_rate
    n = poprap_length(song, cfg.form)
    buses = _Buses(n, sr, cfg.seed)

    render_drums: _DrumRenderer = globals()[_beat(cfg).drums]
    kick_env = render_drums(song, cfg, buses, cb)
    _render_pad_and_pluck(song, cfg, buses, cb)
    duck = 1.0 - cfg.drums.sidechain_depth * kick_env
    for name in ("pad", "pluck"):
        buses.audio[name] *= duck[:, None]

    cb("lead", 0.0)
    lead = _render_lead(song, cfg, n, work_dir, store)

    cb("mix", 0.0)
    m, a, spec = cfg.mix, buses.audio, _LEADS[cfg.lead]
    dry = {
        "drums": a["drums"] + m.drums_plate_send * dsp.reverb(a["drums"], PLATE, sr),
        "808": dsp.butter(a["808"], "highpass", m.sub_highpass_hz, sr, stable=True),
        "pad": a["pad"] + m.pad_hall_send * dsp.reverb(a["pad"], HALL, sr),
        "pluck": a["pluck"] + m.pluck_hall_send * dsp.reverb(a["pluck"], HALL, sr),
        "fx": a["fx"] + m.fx_hall_send * dsp.reverb(a["fx"], HALL, sr),
        "lead": lead,
    }
    targets = {
        "drums": m.drums_dbfs,
        "808": m.sub_dbfs,
        "pad": m.pad_dbfs,
        "pluck": m.pluck_dbfs,
        "fx": m.fx_dbfs,
        "lead": spec.level(m),
    }
    for name in ("drums", "fx"):
        dry[name] = dsp.butter(dry[name], "lowpass", m.bright_lowpass_hz, sr, order=4, stable=True)
    peak_ratios = {"drums": m.peak_ratio, "808": m.peak_ratio}
    if spec.peak_ratio is not None:
        peak_ratios["lead"] = spec.peak_ratio(m)
    stems = {
        name: _level(dry[name], targets[name], m.silence, peak_ratios.get(name))
        for name in POPRAP_STEMS
    }
    total = sum(stems.values(), np.zeros((n, 2)))
    # Pop-rap keeps no crossover of its own: it uses `MixConfig`'s defaults (the boom-bap
    # style's mix settings).
    low_mono = mono_low_end(total, MixConfig.mono_below_hz, MixConfig.mono_filter_order, sr)
    mix_ = fade_out(low_mono, cfg.form.fade_out_s, cfg.form.fade_out_curve, sr)
    onsets = sorted(h.time_s for h in _hits(song, cfg) if h.kind in ("kick", "clap"))
    return MixResult(mix_, stems, tuple(onsets))
