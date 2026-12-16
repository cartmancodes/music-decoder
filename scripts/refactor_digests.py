"""Digests of every output path, so a refactor can show it changed nothing.

    python scripts/refactor_digests.py record [--force] [--only SECTION ...]
    python scripts/refactor_digests.py check [--only SECTION ...]

``record`` writes ``refactor_digests.baseline.json`` beside this script from
today's code; ``check`` recomputes every digest and prints each key that
differs, exiting 1, or ``OK <n> digests``. The sections are ``compose``,
``render``, ``analyze`` and ``cli``. Audio digests can differ between machines
(FluidSynth, soundfont, ffmpeg): this is a refactoring tool, not a test.

The baseline is not kept in git: record it on the known-good commit before a
refactor starts, ``check`` after each step, and delete it when the refactor ends.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import shlex
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import soundfile as sf
from click.testing import CliRunner

from music_decoder import analyze
from music_decoder.cli.main import main as cli_main
from music_decoder.compose import api as compose_api
from music_decoder.productionize import Production
from music_decoder.productionize import api as production_api
from music_decoder.productionize.config import (
    PercussionLayer,
    PopRapBeat,
    PopRapConfig,
    PopRapLead,
    ProductionConfig,
    ProductionStyle,
    with_percussion,
)
from music_decoder.productionize.master import MasterReport
from music_decoder.productionize.mix import render_mix
from music_decoder.productionize.qc import Check, QcReport
from music_decoder.productionize.samples import percussion_refs
from music_decoder.productionize.song import hisaab_song
from music_decoder.tabs.tuning import PRESETS
from music_decoder.types import (
    AnalysisResult,
    ChordSegment,
    ChordSymbol,
    Composition,
    KeyEstimate,
    Scale,
    TabbedNote,
    TabPosition,
    TranscribedNote,
    Tuning,
)

REPO = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("refactor_digests.baseline.json")
FIXTURES = REPO / "tests" / "fixtures" / "synthetic"
SKIPPED = "skipped: needs fluidsynth and a soundfont"


# ---- Hashing -------------------------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _plain(x: Any) -> Any:
    """``x`` as nested tuples: a dataclass as its type name and every field, so a
    custom ``repr`` or a field hidden from it cannot hide a change."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        fields = dataclasses.fields(x)
        return (type(x).__name__, *((f.name, _plain(getattr(x, f.name))) for f in fields))
    if isinstance(x, list | tuple):
        return tuple(_plain(v) for v in x)
    if isinstance(x, dict):
        return tuple((k, _plain(v)) for k, v in x.items())
    if isinstance(x, np.ndarray):
        return _digest(x)
    return x


def _digest(x: Any) -> str:
    """16 hex digits of SHA-256: bytes as they are, an array with its shape and
    dtype, anything else by the ``repr`` of :func:`_plain` (floats exactly)."""
    if isinstance(x, bytes):
        return _sha(x)
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        return _sha(f"{a.shape}|{a.dtype.str}|".encode() + a.tobytes())
    return _sha(repr(_plain(x)).encode())


def _wav_digest(path: Path) -> str:
    """The samples of a WAV file (float64 holds 16- and 24-bit PCM and float32
    exactly), with its rate and sample format."""
    audio, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return _digest((sr, sf.info(str(path)).subtype, _digest(audio)))


def _prefixed(prefix: str, digests: dict[str, str]) -> dict[str, str]:
    return {f"{prefix}/{k}": v for k, v in digests.items()}


def _chords(labels: str) -> list[ChordSymbol]:
    return [ChordSymbol.parse(c) for c in labels.split()]


# ---- compose -------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Input:
    scale: str
    chords: str
    kw: tuple[tuple[str, Any], ...] = ()  # compose_with_options arguments
    tuning: str = "EADGBE"  # a key of PRESETS

    def label(self) -> str:
        parts = [self.scale, self.chords, *(f"{k}={v}" for k, v in self.kw)]
        return " ".join(parts + ([f"tuning={self.tuning}"] if self.tuning != "EADGBE" else []))


COMPOSE_INPUTS = (
    _Input("C:major", "C G Am F", (("seed", 1),)),
    _Input("A:minor", "Am F C G", (("seed", 7), ("tempo_bpm", 92.0))),
    _Input("E:minor", "Em C G D", (("bars_per_chord", 2), ("seed", 604)), "DADGAD"),
    _Input("D:major", "D G A D", (("seed", 1),), "Drop_D"),
    _Input(
        "B:minor", "Bm Em F#7 Bm", (("bars_per_chord", 2), ("tempo_bpm", 120.0), ("seed", 27084))
    ),
    _Input("Eb:major", "Ebmaj7 Cm7 Fm7 Bb7", (("seed", 3),)),
)
COMPOSE_VARIANTS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("bands", {"melody_pick": "bands"}),
    ("rules", {"melody_engine": "rules"}),
    ("strum", {"style": "strum"}),
    ("arpeggio", {"style": "arpeggio"}),
)


def _compose_cases() -> Iterator[tuple[str, _Input, dict[str, Any], bool]]:
    """(key, input, extra arguments, real WAV) of every compose case."""
    for inp in COMPOSE_INPUTS:
        yield f"{inp.label()}/default", inp, {}, False
    for inp in COMPOSE_INPUTS[:2]:
        for name, extra in COMPOSE_VARIANTS:
            yield f"{inp.label()}/{name}", inp, extra, False
    first = COMPOSE_INPUTS[0]
    yield f"{first.label()}/candidates=1", first, {"candidates": 1}, False
    for sound in ("soundfont", "plucked"):
        yield f"{first.label()}/wav {sound}", first, {"sound": sound}, True


def _stub_render_wav(midi_path: Path, out_path: Path, *args: Any, **kwargs: Any) -> Path:
    # What the soundfont would have played (for fingerstyle, the humanised
    # performance MIDI, deleted afterwards), so the WAV digest pins it.
    call = repr((midi_path.name, args, sorted(kwargs.items())))
    out_path.write_bytes(call.encode() + midi_path.read_bytes())
    return out_path


def _strftime_format(fmt: str, *args: Any) -> str:
    # The format string stands in for the clock: the take folder keeps its shape
    # and loses the time.
    return fmt.replace("%", "")


@contextlib.contextmanager
def _composer_patched(*, real_wav: bool = False) -> Iterator[None]:
    """The clock fixed and, unless ``real_wav``, the soundfont render replaced
    by :func:`_stub_render_wav`."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(compose_api.time, "strftime", _strftime_format))
        if not real_wav:
            stack.enter_context(mock.patch.object(compose_api, "render_wav", _stub_render_wav))
        yield


def _compose_take(
    inp: _Input, out_dir: Path, extra: dict[str, Any] | None = None, *, real_wav: bool = False
) -> Composition:
    """``compose_with_options`` on ``inp``, under :func:`_composer_patched`."""
    with _composer_patched(real_wav=real_wav):
        return compose_api.compose_with_options(
            Scale.parse(inp.scale),
            _chords(inp.chords),
            tuning=PRESETS[inp.tuning],
            out_dir=out_dir,
            **dict(inp.kw),
            **(extra or {}),
        )


def compose_digests() -> dict[str, str]:
    """Melody, accompaniment, voicings, tab, ASCII tab, score, chosen candidate,
    take folder name, the files written, ``composition.mid``, ``composition.json``
    and the WAV of each case (the stub's record of what it was given, except in
    the two real WAV cases)."""
    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="refactor-digests-compose-") as tmp:
        for i, (key, inp, extra, real_wav) in enumerate(_compose_cases()):
            case_dir = Path(tmp) / f"case-{i}"
            comp = _compose_take(inp, case_dir, extra, real_wav=real_wav)
            md = comp.metadata
            # A Composition keeps no accompaniment or tab: arrange again with the
            # options the take recorded.
            tuning: Tuning = PRESETS[inp.tuning]
            arr = compose_api.arrange(
                Scale.parse(inp.scale),
                _chords(inp.chords),
                bars_per_chord=md["bars_per_chord"],
                tempo_bpm=md["tempo_bpm"],
                style=md["style"],
                tuning=tuning,
                seed=md["seed_used"],
                candidates=md["candidates"],
                melody_engine=md["melody_engine"],
                melody_pick=md["melody_pick"],
            )
            if arr.melody != comp.melody_notes or arr.voicings != comp.chord_voicings:
                raise RuntimeError(f"{key}: arranging again does not give the take's melody")
            case = {
                "melody": _digest(comp.melody_notes),
                "accompaniment": _digest(arr.accompaniment),
                "voicings": _digest(comp.chord_voicings),
                "tab": _digest((arr.melody_tab, arr.accompaniment_tab)),
                "ascii_tab": _digest(comp.ascii_tab),
                "score": _digest(md["score"]),
                "chosen_candidate": _digest(md["chosen_candidate"]),
                "folder": _digest(comp.midi_path.parent.name),
                "midi": _digest(comp.midi_path.read_bytes()),
                "manifest": _digest(comp.midi_path.with_name("composition.json").read_text()),
                "wav": (
                    _wav_digest(comp.wav_path) if real_wav else _digest(comp.wav_path.read_bytes())
                ),
                # Relative to the case folder; the take folder's name has no clock in it.
                "files": _digest(sorted(str(f.relative_to(case_dir)) for f in case_dir.rglob("*"))),
            }
            out.update(_prefixed(key, case))
    return out


# ---- render --------------------------------------------------------------------

D_MINOR = "Dm Bb F C"


@dataclasses.dataclass(frozen=True)
class _RenderCase:
    key: str
    style: ProductionStyle = "boom-bap"
    verse: str = "build"
    percussion: tuple[PercussionLayer, ...] = ()
    lead: PopRapLead = "guitar"
    beat: PopRapBeat = "trap"
    overrides: tuple[tuple[str, Any], ...] = ()  # productionize keyword arguments
    composition_source: bool = False  # the Composition object, not its folder

    @property
    def needs_guitar(self) -> bool:
        # Boom-bap composer songs play FluidSynth strings; pop-rap plays the guitar
        # unless the piano leads.
        return self.style == "boom-bap" or self.lead != "piano"

    def config(self) -> ProductionConfig:
        cfg = with_percussion(ProductionConfig(), self.percussion)
        return dataclasses.replace(
            cfg,
            style=self.style,
            arrange=dataclasses.replace(cfg.arrange, verse_style=self.verse),
            poprap=PopRapConfig(lead=self.lead, beat=self.beat),
        )

    def kwargs(self) -> dict[str, Any]:
        kw = dict(self.overrides)
        if "progression" in kw:
            kw["progression"] = _chords(kw["progression"])
        return kw


def _render_cases() -> Iterator[_RenderCase]:
    for verse in ("held", "guide-line", "skeleton", "build"):
        yield _RenderCase(f"boom-bap verse={verse}", verse=verse)
    yield _RenderCase(
        "boom-bap percussion=shaker,congas@1,6",
        percussion=(PercussionLayer("shaker"), PercussionLayer("congas", (1, 6))),
    )
    yield _RenderCase(
        f"boom-bap key=Dm progression={D_MINOR}",
        overrides=(("key", "Dm"), ("progression", D_MINOR)),
    )
    for lead in ("guitar", "synth", "piano"):
        for beat in ("trap", "boom-bap"):
            yield _RenderCase(f"pop-rap lead={lead} beat={beat}", "pop-rap", lead=lead, beat=beat)
    yield _RenderCase("pop-rap tempo=110", "pop-rap", overrides=(("tempo_bpm", 110.0),))
    yield _RenderCase(
        f"pop-rap key=Dm progression={D_MINOR}",
        "pop-rap",
        overrides=(("key", "Dm"), ("progression", D_MINOR)),
    )
    yield _RenderCase("pop-rap composition object", "pop-rap", composition_source=True)


def _render_one(case: _RenderCase, take: Composition, samples: Path, out: Path) -> dict[str, str]:
    """Put what ``case`` plays in the fake store, then productionize the take."""
    from tests.productionize_helpers import fake_lead_store, fake_store, write_drum_samples

    cfg, kw = case.config(), case.kwargs()
    source: Composition | Path = take if case.composition_source else take.midi_path.parent
    if case.style == "boom-bap":
        song = production_api.resolve_song(source, arrange=cfg.arrange, **kw)
        fake_store(samples, song, cfg)
        write_drum_samples(samples, percussion_refs(layer.option for layer in case.percussion))
    elif case.lead == "piano":
        fake_lead_store(samples, production_api.resolve_poprap_song(source, cfg=cfg.poprap, **kw))

    real_store, real_master = production_api.SampleStore, production_api.master
    mixes: list[np.ndarray] = []

    def offline_store(root: Path | None = None) -> Any:
        return real_store(root, download=False)

    def spy_master(*args: Any, **kwargs: Any) -> Any:
        # The float64 pre-master mix, finer than the float32 file.
        mixes.append(kwargs["mix"] if "mix" in kwargs else args[0])
        return real_master(*args, **kwargs)

    with (
        mock.patch.object(production_api, "SampleStore", offline_store),
        mock.patch.object(production_api, "master", spy_master),
    ):
        result = production_api.productionize(
            source, out_dir=out, config=cfg, samples_dir=samples, **kw
        )
    digests = {
        "mix": _digest(mixes[0]),
        "raw_wav": _wav_digest(result.raw_mix_path),
        **{f"stem/{k}": _wav_digest(p) for k, p in result.stem_paths.items()},
        "master_wav": _wav_digest(result.wav_path),
        "mp3": _digest(result.mp3_path.read_bytes()),
        "report": _digest((out / "production.json").read_text()),
        "files": _digest(sorted(f.name for f in out.iterdir())),
    }
    if result.qc is None:
        raise RuntimeError(f"{case.key}: productionize ran no checks")
    for i, c in enumerate(result.qc.checks):
        digests[f"qc/{i:02d} {c.name}"] = _digest((c.name, c.passed, c.value, c.expected))
    return digests


def _hisaab(samples: Path, work: Path) -> dict[str, str]:
    from tests.productionize_helpers import fake_store

    song = hisaab_song()
    cfg = ProductionConfig()
    mix = render_mix(song, cfg, fake_store(samples, song, cfg), work)
    return {
        "mix": _digest(mix.mix),
        **{f"stem/{k}": _digest(v) for k, v in mix.stems.items()},
        "drum_onsets": _digest(mix.drum_onsets_s),
    }


def render_digests() -> dict[str, str]:
    """Mix, stems, master, MP3, QC rows and report of each production of one
    composed take (A minor, Am F C G, 92 BPM, seed 7) on the fake sample store,
    and the Hisaab song through ``render_mix``. One render at a time: each
    holds several GB."""
    from tests.productionize_helpers import HAS_GUITAR

    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="refactor-digests-render-") as tmp:
        root = Path(tmp)
        take = _compose_take(COMPOSE_INPUTS[1], root / "takes")
        samples = root / "samples"
        for case in _render_cases():
            if case.needs_guitar and not HAS_GUITAR:
                print(f"  render {case.key}: {SKIPPED}")
                out[case.key] = SKIPPED
                continue
            out.update(_prefixed(case.key, _render_one(case, take, samples, root / "out")))
            shutil.rmtree(root / "out")  # each render writes about half a GB
        if HAS_GUITAR:
            out.update(_prefixed("hisaab render_mix", _hisaab(samples, root / "hisaab")))
        else:
            print(f"  render hisaab render_mix: {SKIPPED}")
            out["hisaab render_mix"] = SKIPPED
    return out


# ---- analyze -------------------------------------------------------------------


def analyze_digests() -> dict[str, str]:
    """Key, tempo, beats, duration, sample rate, metadata, each chord segment and
    each tabbed note of two fixtures."""
    out: dict[str, str] = {}
    for name in ("g_major_chord.wav", "c_major_scale.wav"):
        with contextlib.redirect_stdout(io.StringIO()):  # the transcriber prints shapes
            result = analyze(FIXTURES / name, declared_kind="solo_guitar")
        # Not the key's correlation and margin: they carry madmom's CNN key
        # probabilities, whose low digits differ from run to run.
        key = result.key
        out[f"{name}/key"] = _digest((key.tonic, key.mode, key.profile))
        out[f"{name}/tempo"] = _digest(result.tempo_bpm)
        out[f"{name}/beats"] = _digest(result.beat_times_s)
        out[f"{name}/duration"] = _digest(result.duration_s)
        out[f"{name}/sample_rate"] = _digest(result.sample_rate_hz)
        out[f"{name}/metadata"] = _digest(result.metadata)
        for i, segment in enumerate(result.chord_progression):
            out[f"{name}/chord/{i:03d}"] = _digest(segment)
        for i, note in enumerate(result.tab):
            out[f"{name}/tab/{i:03d}"] = _digest(note)
    return out


# ---- cli -----------------------------------------------------------------------

CLI_ERRORS: tuple[tuple[str, str], ...] = (
    ("compose bad scale", "compose --scale H:major --progression 'C G Am F'"),
    ("compose bad chord", "compose --scale C:major --progression 'C Xq Am F'"),
    ("compose --bars 0", "compose --scale C:major --progression 'C G Am F' --bars 0"),
    (
        "compose --melody-pick phrase --melody-engine rules",
        "compose --scale C:major --progression 'C G Am F' --melody-pick phrase"
        " --melody-engine rules",
    ),
    ("productionize boom-bap --tempo 100", "productionize take --tempo 100"),
    ("productionize --percussion cowbell", "productionize take --percussion cowbell"),
    ("productionize --name take_raw", "productionize take --name take_raw"),
)


# Successful runs, each with --format pretty and json. compose runs for real (the
# clock and soundfont patched as above); productionize and analyze are replaced
# by recorders, so these pin the options the CLI hands the library and how it
# prints a result.
CLI_COMPOSE: tuple[tuple[str, str], ...] = (
    ("compose", "compose --scale C:major --progression 'C G Am F' --seed 1"),
    (
        "compose strum with fingerstyle-only options",
        "compose --scale A:minor --progression 'Am F C G' --style strum --seed 7"
        " --rank-audio --melody-pick phrase",
    ),
)
# (key, command, whether the canned checks pass)
CLI_PRODUCTIONIZE: tuple[tuple[str, str, bool], ...] = (
    ("productionize", "productionize take", True),
    (
        "productionize pop-rap piano boom-bap tempo",
        "productionize take --style pop-rap --lead piano --beat boom-bap --tempo 96",
        True,
    ),
    (
        "productionize verse and percussion",
        "productionize take --verse held --percussion shaker --percussion congas@1,6",
        True,
    ),
    (
        "productionize key progression title name samples",
        "productionize take --key Dm --progression 'Dm G' --title 'Night Drive' --name night"
        " --samples-dir samples",
        True,
    ),
    ("productionize --hisaab", "productionize --hisaab", True),
    ("productionize --no-qc", "productionize take --no-qc", True),
    ("productionize failing checks", "productionize take", False),
)
CLI_ANALYZE: tuple[tuple[str, str], ...] = (
    ("analyze", "analyze song.wav"),
    (
        "analyze drop D solo guitar no separation",
        "analyze song.wav --tuning 'Drop D' --solo-guitar --no-separation",
    ),
)


def _canned_production(passed: bool) -> Callable[..., Production]:
    def production(*args: Any, **kwargs: Any) -> Production:
        out, name = kwargs["out_dir"], kwargs["name"]
        return Production(
            wav_path=out / f"{name}.wav",
            mp3_path=out / f"{name}.mp3",
            raw_mix_path=out / f"{name}_raw.wav",
            stem_paths={"drums": out / f"{name}_stem_drums.wav"},
            master=MasterReport(-10.5, -1.93, 4.8, 2.0, 0.9, 2),
            qc=QcReport(
                (
                    Check("loudness (WAV)", True, "-10.5 LUFS", "-10.5 +-0.3 LU"),
                    Check("section RMS (dBFS)", None, "-14.2 -13.9", ""),
                    Check("true peak (WAV)", passed, "-1.93 dBTP", "<= -1.0 dBTP"),
                )
            ),
            metadata={
                "credits": ["Piano: Salamander Grand Piano V3 by Alexander Holm (CC BY 3.0)"]
            },
        )

    return production


def _canned_analysis(*args: Any, **kwargs: Any) -> AnalysisResult:
    return AnalysisResult(
        source=str(args[0] if args else kwargs["source"]),
        audio_path=Path("song.wav"),
        duration_s=12.5,
        sample_rate_hz=44_100,
        key=KeyEstimate("A", "minor", "fusion", 0.8123, 0.21),
        chord_progression=(
            ChordSegment(0.0, 2.0, "A", "min", 0.9),
            ChordSegment(2.0, 4.0, "F", "maj", 0.8),
        ),
        tab=(
            TabbedNote(TranscribedNote(0.0, 0.5, 57, 90, 0.9), TabPosition(3, 2)),
            TabbedNote(TranscribedNote(0.5, 1.0, 60, 80, 0.8), TabPosition(4, 1)),
        ),
        tempo_bpm=92.0,
        beat_times_s=(0.0, 0.652, 1.304),
        metadata={"hyperparameter_set": "canned"},
    )


def _recorder(result: Callable[..., Any], calls: list[Any]) -> Callable[..., Any]:
    """Stands in for a library call: keeps its arguments (keywords sorted, a
    callable as its name only) and returns ``result``. A ``progress`` callback
    is called once, so its line is in the output."""

    def record(*args: Any, **kwargs: Any) -> Any:
        kw = sorted((k, "<callable>" if callable(v) else v) for k, v in kwargs.items())
        calls.append((args, kw))
        if callable(kwargs.get("progress")):
            kwargs["progress"]("drums", 0.0)
        return result(*args, **kwargs)

    return record


def cli_digests() -> dict[str, str]:
    """``--help`` of the group and of each command, (exit code, output) of the
    main error cases and of successful runs, and what the successful runs hand
    the library, at a fixed terminal width."""
    runner = CliRunner()
    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="refactor-digests-cli-") as tmp:
        real_tmp = os.path.realpath(tmp)

        def untmp(text: str) -> str:
            return text.replace(real_tmp, "<tmp>").replace(tmp, "<tmp>")

        def run(args: Sequence[str]) -> tuple[int, str]:
            result = runner.invoke(
                cli_main, list(args), prog_name="music-decoder", terminal_width=80
            )
            return result.exit_code, untmp(result.output)

        out["help/music-decoder"] = _digest(run(["--help"]))
        for name in cli_main.commands:
            out[f"help/{name}"] = _digest(run([name, "--help"]))
        for key, command in CLI_ERRORS:
            args = [*shlex.split(command), "--out", str(Path(tmp) / "out")]
            out[f"error/{key}"] = _digest(run(args))

        runs = 0
        for fmt in ("pretty", "json"):
            for key, command in CLI_COMPOSE:
                runs += 1
                args = [*shlex.split(command), "--format", fmt, "--out", f"{tmp}/run-{runs}"]
                with _composer_patched():
                    out[f"success/{key} --format {fmt}/output"] = _digest(run(args))
            for key, command, passed in CLI_PRODUCTIONIZE:
                runs += 1
                args = [*shlex.split(command), "--format", fmt, "--out", f"{tmp}/run-{runs}"]
                calls: list[Any] = []
                fake = _recorder(_canned_production(passed), calls)
                with mock.patch("music_decoder.cli.main.productionize", fake):
                    out[f"success/{key} --format {fmt}/output"] = _digest(run(args))
                out[f"success/{key} --format {fmt}/call"] = _sha(
                    untmp(repr(_plain(calls))).encode()
                )
            for key, command in CLI_ANALYZE:
                calls = []
                with mock.patch(
                    "music_decoder.cli.main.analyze", _recorder(_canned_analysis, calls)
                ):
                    out[f"success/{key} --format {fmt}/output"] = _digest(
                        run([*shlex.split(command), "--format", fmt])
                    )
                out[f"success/{key} --format {fmt}/call"] = _digest(calls)
    return out


# ---- record / check ------------------------------------------------------------

SECTIONS: dict[str, Callable[[], dict[str, str]]] = {
    "compose": compose_digests,
    "render": render_digests,
    "analyze": analyze_digests,
    "cli": cli_digests,
}


def _compute(sections: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in sections:
        start = time.monotonic()
        digests = SECTIONS[name]()
        print(f"{name}: {len(digests)} digests in {time.monotonic() - start:.0f} s", flush=True)
        out.update(_prefixed(name, digests))
    return out


def _section(key: str) -> str:
    return key.split("/", 1)[0]


def record(sections: Sequence[str], force: bool) -> int:
    if BASELINE.exists() and not force:
        print(f"{BASELINE} exists; pass --force to replace it", file=sys.stderr)
        return 1
    old = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    kept = {k: v for k, v in old.items() if _section(k) not in sections}
    now = _compute(sections)
    BASELINE.write_text(json.dumps({**kept, **now}, indent=2, sort_keys=True) + "\n")
    print(f"recorded {len(now)} digests in {BASELINE.relative_to(REPO)}")
    return 0


def check(sections: Sequence[str]) -> int:
    if not BASELINE.exists():
        print(
            f"no baseline at {BASELINE.relative_to(REPO)}: run `record` on the known-good "
            "commit first (the baseline is not kept in git)",
            file=sys.stderr,
        )
        return 1
    base = {k: v for k, v in json.loads(BASELINE.read_text()).items() if _section(k) in sections}
    now = _compute(sections)
    keys = base.keys() | now.keys()
    differ = sorted(k for k in keys if base.get(k) != now.get(k))
    if not differ:
        print(f"OK {len(now)} digests")
        return 0
    for key in differ:
        print(key)
        print(f"  baseline: {base.get(key, '(missing: only now)')}")
        print(f"  now:      {now.get(key, '(missing: only in the baseline)')}")
    print(f"{len(differ)} of {len(keys)} digests differ")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record or check the refactor digests.")
    parser.add_argument("command", choices=("record", "check"))
    parser.add_argument(
        "--only", action="append", choices=tuple(SECTIONS), help="one section (repeatable)"
    )
    parser.add_argument("--force", action="store_true", help="record over an existing baseline")
    args = parser.parse_args(argv)
    sections = [s for s in SECTIONS if args.only is None or s in args.only]
    if args.command == "record":
        return record(sections, args.force)
    return check(sections)


if __name__ == "__main__":
    if str(REPO) not in sys.path:  # tests.productionize_helpers builds the fake sample store
        sys.path.insert(0, str(REPO))
    sys.exit(main())
