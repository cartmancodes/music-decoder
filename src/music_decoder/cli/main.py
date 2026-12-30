"""Click-based CLI for music-decoder.

Subcommands:
- analyze <source>: chord progression + tab from file or YouTube URL
- compose: generate an arrangement from a scale + progression
- ui: launch the Streamlit UI
- productionize <source>: render composer output as a mastered instrumental
- doctor: verify ffmpeg, fluidsynth, models
- fetch-models: pre-download Demucs weights and the GeneralUser GS soundfont
  (and, with --composer-models, the Audiobox Aesthetics and AMT weights)
- fetch-samples: pre-download the drum, percussion and piano samples
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
from typing import Any, cast, get_args

import click
from click.core import ParameterSource

from music_decoder.api import analyze
from music_decoder.compose import engines
from music_decoder.compose.api import (
    DEFAULT_CANDIDATES,
    PHRASE_PICK_CANDIDATES,
    RANK_AUDIO_TOP_K,
    compose_with_options,
)
from music_decoder.compose.ml import MLUnavailableError
from music_decoder.compose.model import MelodyEngine, MelodyPick, Sound, Style
from music_decoder.compose.phrase_model import PhraseModelError
from music_decoder.errors import MusicDecoderError
from music_decoder.productionize import (
    Production,
    ProductionConfig,
    Song,
    hisaab_song,
    productionize,
)
from music_decoder.productionize.config import (
    DEFAULT_VERSE_STYLE,
    PERCUSSION_OPTIONS,
    VERSE_STYLES,
    PercussionLayer,
    PopRapBeat,
    PopRapLead,
    ProductionStyle,
    with_percussion,
)
from music_decoder.productionize.samples import (
    SampleStore,
    drum_refs,
    percussion_refs,
    piano_refs,
)
from music_decoder.tabs.render import render_ascii_tab
from music_decoder.tabs.tuning import TUNING_CHOICES
from music_decoder.types import AnalysisResult, ChordSymbol, Composition, Scale, Tuning


def _cli_tunings() -> dict[str, Tuning]:
    """The UI's tunings plus the CLI's `Drop-D` alias, which `--help` lists right after
    `Drop D`."""
    tunings: dict[str, Tuning] = {}
    for name, tuning in TUNING_CHOICES.items():
        tunings[name] = tuning
        if name == "Drop D":
            tunings["Drop-D"] = tuning
    return tunings


_TUNINGS = _cli_tunings()

# The CLI lists the composer styles in this order; the library's `Style` is ordered otherwise.
_COMPOSE_STYLES = ("arpeggio", "strum", "fingerstyle")


def _melody_engine_help() -> str:
    """``--melody-engine``'s help: each engine's summary, the experimental ones last."""

    def summaries(experimental: bool) -> str:
        names = engines.names_with(lambda t: t.experimental == experimental)
        return ", ".join(engines.traits(n).summary for n in names)

    return (
        f"fingerstyle: the melody generator; {summaries(False)}; "
        f"experimental, 8-bar pieces only: {summaries(True)}"
    )


def _melody_pick_help() -> str:
    """``--melody-pick``'s help: the engines it applies to and its default per engine."""
    no_phrase = engines.quoted(engines.names_with(lambda t: not t.phrase_pick))
    bands_by_default = engines.quoted(
        engines.names_with(lambda t: t.default_pick == "bands"), quote=""
    )
    return (
        f"fingerstyle, engines other than {no_phrase}: how the best candidate is chosen; "
        "phrase by a phrase model trained on real melodies, bands by real tunes' statistics "
        f"(composer version 7) [default: phrase, or bands with --melody-engine {bands_by_default}]"
    )


def _melody_model_help() -> str:
    """``--melody-model``'s help: the engines that take a melody model's prior."""
    prior_engines = engines.quoted(engines.names_with(lambda t: t.takes_prior))
    return (
        "fingerstyle: a pretrained melody model (the Anticipatory Music Transformer) "
        f"proposes the tune as a soft prior; engines {prior_engines} only "
        '(needs `pip install -e ".[ml]"` and `fetch-models --composer-models`)'
    )


def _tuning_option(command: Callable[..., object]) -> Callable[..., object]:
    return click.option("--tuning", type=click.Choice(list(_TUNINGS)), default="EADGBE")(command)


def _format_option(command: Callable[..., object]) -> Callable[..., object]:
    return click.option("--format", "fmt", type=click.Choice(["pretty", "json"]), default="pretty")(
        command
    )


@contextlib.contextmanager
def _quiet_stdout() -> Iterator[None]:
    """Redirect OS-level fd 1 to fd 2 for the duration of the block.

    Third-party libraries in the pipeline write progress/diagnostics
    straight to stdout — yt-dlp's ``[download] …`` bars, basic-pitch's
    ``Predicting MIDI for …`` line, and TensorFlow C-level logs. That
    corrupts ``--format json`` output and the documented
    ``analyze … --format json | jq`` workflow. Redirecting at the file-
    descriptor level (not just ``sys.stdout``) catches C-extension and
    subprocess writes too. The result is printed afterward to the
    restored, pristine stdout; the noise lands on stderr where it
    belongs.
    """
    sys.stdout.flush()
    saved_fd = os.dup(1)
    try:
        os.dup2(2, 1)
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved_fd, 1)
        os.close(saved_fd)


def _serialize(obj: object) -> object:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _serialize(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (tuple, list)):
        return [_serialize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    return obj


def _echo_analysis(result: AnalysisResult, fmt: str) -> None:
    if fmt == "json":
        click.echo(json.dumps(_serialize(result), indent=2, default=str))
        return
    click.echo(f"Source:     {result.source}")
    click.echo(f"Duration:   {result.duration_s:.2f}s @ {result.sample_rate_hz} Hz")
    click.echo(
        f"Key:        {result.key.tonic} {result.key.mode} (corr={result.key.correlation:.2f})"
    )
    click.echo(f"Tempo:      {result.tempo_bpm:.1f} BPM")
    click.echo(f"Chords ({len(result.chord_progression)}):")
    for seg in result.chord_progression:
        click.echo(f"  {seg.start_s:6.2f}-{seg.end_s:6.2f}s  {seg.chord.to_label()}")
    # Tablature. The full song would overplot a fixed-width tab, so show
    # a bounded excerpt (first 16s). Empty tab is a documented outcome
    # for dense mixes — say so explicitly rather than print blank staves.
    if result.tab:
        window = [t for t in result.tab if t.note.start_s <= 16.0]
        click.echo(f"Tab ({len(result.tab)} notes; first 16s):")
        click.echo(render_ascii_tab(window or list(result.tab)[:48]))
    else:
        click.echo("Tab: (no notes transcribed — common on dense full mixes)")


@click.group()
@click.version_option()
def main() -> None:
    """Music Decoder — chords, tabs, and composition suggestions."""


@main.command("analyze")
@click.argument("source")
@_tuning_option
@click.option("--solo-guitar/--full-mix", default=False)
@click.option("--no-separation", is_flag=True, default=False)
@_format_option
def cli_analyze(
    source: str,
    tuning: str,
    solo_guitar: bool,
    no_separation: bool,
    fmt: str,
) -> None:
    """Identify chord progression + guitar tab from a file or YouTube URL."""
    try:
        with _quiet_stdout():
            result = analyze(
                source,
                declared_kind="solo_guitar" if solo_guitar else "full_mix",
                tuning=_TUNINGS[tuning],
                use_separation=not no_separation,
            )
    except MusicDecoderError as e:
        raise click.ClickException(str(e)) from e

    _echo_analysis(result, fmt)


@main.command("compose")
@click.option("--scale", required=True, help="e.g. 'C:major' or 'A:minor'")
@click.option(
    "--progression", required=True, help="space-separated chord symbols, e.g. 'Cmaj7 Am7 Dm7 G7'"
)
@click.option("--style", type=click.Choice(_COMPOSE_STYLES), default="fingerstyle")
@click.option("--tempo", type=float, default=100.0)
@click.option("--bars", type=int, default=1)
@click.option("--seed", type=int, default=None)
@_tuning_option
@click.option(
    "--sound",
    type=click.Choice(get_args(Sound)),
    default="soundfont",
    help="guitar sound of the WAV",
)
@click.option(
    "--candidates",
    type=int,
    default=None,
    help=(
        "fingerstyle pieces to generate; the best by the symbolic score is kept "
        f"[default: {PHRASE_PICK_CANDIDATES} with the phrase pick, else {DEFAULT_CANDIDATES}]"
    ),
)
@click.option(
    "--rank-audio",
    is_flag=True,
    default=False,
    help=(
        f"fingerstyle: re-rank the top {RANK_AUDIO_TOP_K} candidates by Audiobox Aesthetics "
        '(needs `pip install -e ".[ml]"` and `fetch-models --composer-models`)'
    ),
)
@click.option(
    "--melody-model",
    type=click.Choice(["none", "amt"]),
    default="none",
    show_default=True,
    help=_melody_model_help(),
)
@click.option(
    "--melody-engine",
    type=click.Choice(get_args(MelodyEngine)),
    default="tune",
    show_default=True,
    help=_melody_engine_help(),
)
@click.option(
    "--melody-pick",
    type=click.Choice(get_args(MelodyPick)),
    default=None,
    help=_melody_pick_help(),
)
@click.option("--out", type=click.Path(file_okay=False), required=True)
@_format_option
def cli_compose(
    scale: str,
    progression: str,
    style: str,
    tempo: float,
    bars: int,
    seed: int | None,
    tuning: str,
    sound: str,
    candidates: int | None,
    rank_audio: bool,
    melody_model: str,
    melody_engine: str,
    melody_pick: str | None,
    out: str,
    fmt: str,
) -> None:
    """Generate a simple arrangement from a scale + chord progression."""
    _note_fingerstyle_only(style, rank_audio, melody_model, melody_pick)
    try:
        s = Scale.parse(scale)
        chords = _parse_progression(progression)
        with _quiet_stdout():
            result = compose_with_options(
                scale=s,
                progression=chords,
                bars_per_chord=bars,
                tempo_bpm=tempo,
                style=cast(Style, style),
                tuning=_TUNINGS[tuning],
                seed=seed,
                out_dir=Path(out),
                sound=cast(Sound, sound),
                candidates=candidates,
                rank_audio=rank_audio,
                melody_model=None if melody_model == "none" else "amt",
                melody_engine=cast(MelodyEngine, melody_engine),
                melody_pick=cast(MelodyPick | None, melody_pick),
            )
    except (MusicDecoderError, ValueError, MLUnavailableError, PhraseModelError) as e:
        raise click.ClickException(str(e)) from e

    covered = result.metadata.get("melody_model_seconds")
    if covered is not None and covered < len(chords) * bars * 240.0 / tempo - 1e-9:
        click.echo(f"note: the melody model guides the first {covered:g} s", err=True)
    _echo_composition(result, fmt)


def _parse_progression(text: str) -> list[ChordSymbol]:
    return [ChordSymbol.parse(c) for c in text.split()]


def _note_fingerstyle_only(
    style: str, rank_audio: bool, melody_model: str, melody_pick: str | None
) -> None:
    """Tell the user which options a non-fingerstyle ``--style`` ignores."""
    if style == "fingerstyle":
        return
    flags = (
        ("--rank-audio", rank_audio),
        ("--melody-model", melody_model != "none"),
        ("--melody-pick", melody_pick == "phrase"),
    )
    for flag, on in flags:
        if on:
            click.echo(f"note: {flag} is fingerstyle-only; ignored for {style}", err=True)


def _echo_composition(result: Composition, fmt: str) -> None:
    if fmt == "json":
        click.echo(json.dumps(_serialize(result), indent=2, default=str))
        return
    click.echo(f"MIDI:    {result.midi_path}")
    click.echo(f"WAV:     {result.wav_path}")
    click.echo("ASCII tab:")
    click.echo(result.ascii_tab)


def _parse_percussion(specs: tuple[str, ...]) -> tuple[PercussionLayer, ...]:
    """``NAME`` or ``NAME@1,6`` (0-based section numbers) per --percussion."""
    layers = []
    for spec in specs:
        name, _, sections = spec.partition("@")
        if name not in PERCUSSION_OPTIONS:
            raise click.BadParameter(
                f"unknown percussion {name!r}; choose from {', '.join(sorted(PERCUSSION_OPTIONS))}"
            )
        if not sections:
            layers.append(PercussionLayer(name))
            continue
        try:
            layers.append(PercussionLayer(name, tuple(int(s) for s in sections.split(","))))
        except ValueError as e:
            raise click.BadParameter(
                f"sections of {spec!r} must be numbers, e.g. {name}@1,6"
            ) from e
    return tuple(layers)


def _check_style_flags(
    ctx: click.Context,
    source: str | None,
    hisaab: bool,
    style: str,
    percussion: tuple[str, ...],
    tempo: float | None,
) -> None:
    """Reject the option combinations the chosen production style does not take."""
    if source is None and not hisaab:
        suffix = "" if style == "pop-rap" else " (or --hisaab)"
        raise click.UsageError(f"give a composition folder or MIDI file{suffix}")
    if style == "pop-rap":
        verse_given = ctx.get_parameter_source("verse") is ParameterSource.COMMANDLINE
        for given, option in (
            (hisaab, "--hisaab"),
            (percussion, "--percussion"),
            (verse_given, "--verse"),
        ):
            if given:
                raise click.UsageError(f"{option} is for the boom-bap style, not pop-rap")
    elif tempo is not None:
        raise click.UsageError("--tempo is for the pop-rap style, not boom-bap")


def _production_config(
    style: str, verse: str, lead: str, beat: str, percussion: tuple[str, ...]
) -> ProductionConfig:
    config = with_percussion(ProductionConfig(), _parse_percussion(percussion))
    return replace(
        config,
        style=cast(ProductionStyle, style),
        arrange=replace(config.arrange, verse_style=verse),
        poprap=replace(config.poprap, lead=cast(PopRapLead, lead), beat=cast(PopRapBeat, beat)),
    )


def _echo_production(result: Production, fmt: str) -> None:
    qc = result.qc
    if fmt == "json":
        payload = cast(dict[str, object], _serialize(result))
        if qc is not None:
            payload["qc"] = qc.to_dict()
        click.echo(json.dumps(payload, indent=2, default=str))
        return
    click.echo(f"WAV:     {result.wav_path}")
    click.echo(f"MP3:     {result.mp3_path}")
    click.echo(f"Raw mix: {result.raw_mix_path} (+ {len(result.stem_paths)} stems)")
    click.echo(
        f"Master:  {result.master.integrated_lufs:.1f} LUFS, "
        f"{result.master.true_peak_dbtp:.2f} dBTP, "
        f"limiter up to {result.master.limiter_max_reduction_db:.1f} dB"
    )
    for credit in result.metadata.get("credits", []):
        click.echo(f"Credit:  {credit}")
    if qc is not None:
        click.echo("Checks:")
        click.echo(qc.format())


@main.command("productionize")
@click.argument("source", required=False)
@click.option("--out", type=click.Path(file_okay=False), required=True)
@click.option("--name", default="production", help="file name of the master (without extension)")
@click.option("--title", default=None, help="title tag of the MP3")
@click.option("--key", default=None, help="key tag of the MP3, e.g. 'F#m'")
@click.option(
    "--progression", default=None, help="chords of SOURCE, e.g. 'Am Dm E7 Am' (default: inferred)"
)
@click.option(
    "--percussion",
    multiple=True,
    help="add shaker, tambourine or congas; NAME or NAME@SECTIONS (e.g. tambourine@1,6)",
)
@click.option(
    "--hisaab",
    is_flag=True,
    default=False,
    help="render the reference song; SOURCE is then its note file (optional)",
)
@click.option(
    "--verse",
    type=click.Choice(sorted(VERSE_STYLES)),
    default=DEFAULT_VERSE_STYLE,
    show_default=True,
    help="verse style for composer songs (see the usage guide)",
)
@click.option(
    "--style",
    type=click.Choice(get_args(ProductionStyle)),
    default="boom-bap",
    show_default=True,
    help="production style",
)
@click.option(
    "--lead",
    type=click.Choice(get_args(PopRapLead)),
    default="guitar",
    show_default=True,
    help="pop-rap lead sound",
)
@click.option(
    "--beat",
    type=click.Choice(get_args(PopRapBeat)),
    default="trap",
    show_default=True,
    help="pop-rap beat",
)
@click.option(
    "--tempo",
    type=float,
    default=None,
    help="re-time the take to this BPM (pop-rap)",
)
@click.option(
    "--samples-dir",
    type=click.Path(file_okay=False),
    default=None,
    help="sample folder (boom-bap, and the pop-rap piano lead)",
)
@click.option("--no-qc", is_flag=True, default=False, help="skip the acceptance checks")
@_format_option
@click.pass_context
def cli_productionize(
    ctx: click.Context,
    source: str | None,
    out: str,
    name: str,
    title: str | None,
    key: str | None,
    progression: str | None,
    percussion: tuple[str, ...],
    hisaab: bool,
    verse: str,
    style: str,
    lead: str,
    beat: str,
    tempo: float | None,
    samples_dir: str | None,
    no_qc: bool,
    fmt: str,
) -> None:
    """Render composer output as a mastered instrumental (WAV + MP3 + stems).

    SOURCE is a folder written by `compose` or its composition.mid.
    """
    _check_style_flags(ctx, source, hisaab, style, percussion, tempo)
    config = _production_config(style, verse, lead, beat, percussion)

    def progress(stage: str, fraction: float) -> None:
        click.echo(f"  {stage} ...", err=True)

    try:
        song: Song | str
        if hisaab:
            song = hisaab_song(Path(source) if source else None)
        else:
            song = cast(str, source)
        chords = _parse_progression(progression) if progression else None
        with _quiet_stdout():
            result = productionize(
                song,
                out_dir=Path(out),
                name=name,
                config=config,
                samples_dir=Path(samples_dir) if samples_dir else None,
                progression=chords,
                title=title,
                key=key,
                check=not no_qc,
                progress=progress,
                tempo_bpm=tempo,
            )
    except (MusicDecoderError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    _echo_production(result, fmt)
    qc = result.qc
    if qc is not None and not qc.passed:
        raise click.ClickException(
            f"{len(qc.failures)} acceptance check(s) failed: "
            + ", ".join(c.name for c in qc.failures)
        )


def _suppress_streamlit_email_prompt() -> None:
    """Pre-seed ~/.streamlit/credentials.toml so Streamlit's first-run
    interactive 'Email:' prompt never blocks on stdin.

    Streamlit shows that prompt only when the credentials file is absent
    and the server is not headless. We keep headless=false (so the
    browser still opens) and just write an empty email once, which
    permanently dismisses the prompt. Never overwrites an existing file.
    """
    cred = Path.home() / ".streamlit" / "credentials.toml"
    if cred.exists():
        return
    try:
        cred.parent.mkdir(parents=True, exist_ok=True)
        cred.write_text('[general]\nemail = ""\n')
    except OSError:
        # Non-fatal: worst case the user sees the prompt once.
        pass


@main.command("ui")
def cli_ui() -> None:
    """Launch the Streamlit UI."""
    _suppress_streamlit_email_prompt()
    entry = Path(__file__).parents[1] / "ui" / "streamlit_app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(entry),
        "--server.headless",
        "false",
        "--browser.gatherUsageStats",
        "false",
    ]
    env = os.environ.copy()
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    raise SystemExit(subprocess.call(cmd, env=env))


def _doctor_checks() -> int:
    rc = 0

    def check(name: str, ok: bool, hint: str = "") -> None:
        nonlocal rc
        click.echo(f"{name:.<32} {'OK' if ok else 'FAIL'}")
        if not ok:
            if hint:
                click.echo(f"  hint: {hint}")
            rc = 1

    check(
        "ffmpeg on PATH",
        shutil.which("ffmpeg") is not None,
        "Install ffmpeg: brew install ffmpeg / apt install ffmpeg",
    )

    from music_decoder import assets
    from music_decoder.synth import _resolve_soundfont_path, fluidsynth_importable

    if fluidsynth_importable():
        check("fluidsynth", True)
    else:
        check("fluidsynth", False, "pip install pyfluidsynth + brew install fluidsynth")

    sf = _resolve_soundfont_path()
    check(
        "soundfont",
        sf is not None,
        "no soundfont found; run: music-decoder fetch-models",
    )
    if sf is not None:
        source = "bundled TimGM6mb" if sf == assets.bundled_soundfont() else "installed"
        click.echo(f"  using {source}: {sf}")

    # Optional: only full-mix analysis needs Demucs, and it downloads lazily,
    # so a cold cache is reported but doesn't fail the health check.
    try:
        cached = assets.demucs_weights_cached()
    except Exception:
        cached = False
    click.echo(f"{'demucs weights':.<32} {'OK' if cached else 'NOT CACHED'}")
    if not cached:
        click.echo(
            "  hint: run `music-decoder fetch-models` to avoid a ~52 MB download on first use"
        )

    return rc


@main.command("doctor")
def cli_doctor() -> None:
    """Verify external dependencies and model availability."""
    rc = _doctor_checks()
    sys.exit(rc)


@main.command("fetch-models")
@click.option("--no-demucs", is_flag=True, help="Skip the Demucs separation weights (~52 MB).")
@click.option("--no-soundfont", is_flag=True, help="Skip the GeneralUser GS soundfont (~30 MB).")
@click.option(
    "--composer-models",
    is_flag=True,
    help="Also fetch the Audiobox Aesthetics weights for `compose --rank-audio` (~415 MB) "
    "and the Anticipatory Music Transformer for `compose --melody-model amt` (~512 MB); "
    'needs `pip install -e ".[ml]"`.',
)
def cli_fetch_models(no_demucs: bool, no_soundfont: bool, composer_models: bool) -> None:
    """Pre-download models so first runs don't stall (idempotent).

    Fetches the Demucs htdemucs_6s weights into the torch cache and the
    GeneralUser GS soundfont to the path in config/runtime.yaml. Composition
    works without the soundfont (pretty_midi's bundled one is used). With
    --composer-models, also the composer's optional models into the Hugging
    Face cache.
    """
    from music_decoder import assets

    steps: list[_ModelStep] = []
    if not no_demucs:
        steps.append(
            _ModelStep("Demucs htdemucs_6s weights", assets.fetch_demucs, lambda _: " (cached)")
        )
    if not no_soundfont:
        bundled = " (the bundled TimGM6mb soundfont will be used)"
        steps.append(
            _ModelStep(
                "GeneralUser GS soundfont",
                assets.fetch_soundfont,
                lambda path: f": {path}",
                failed=bundled,
                import_failed=bundled,
            )
        )
    if composer_models:
        steps += [
            _ModelStep(
                f"Audiobox Aesthetics weights ({assets.AUDIOBOX_REPO})",
                assets.fetch_audiobox,
                _path_and_size,
                import_failed=_ML_EXTRA,
            ),
            _ModelStep(
                f"Anticipatory Music Transformer weights ({assets.AMT_REPO})",
                assets.fetch_amt,
                _path_and_size,
                import_failed=_ML_EXTRA,
            ),
        ]
    rc = 0
    for step in steps:
        click.echo(f"{step.label} ...")
        try:
            result = step.fetch()
            click.echo(f"  OK{step.ok(result)}")
        except Exception as e:
            note = step.import_failed if isinstance(e, ImportError) else step.failed
            click.echo(f"  FAILED: {e}{note}")
            rc = 1
    sys.exit(rc)


_ML_EXTRA = '; install the ml extra: pip install -e ".[ml]"'


@dataclass(frozen=True)
class _ModelStep:
    """One download of ``fetch-models``: its line, and what follows "OK" or "FAILED: <error>"."""

    label: str
    fetch: Callable[[], Any]
    ok: Callable[[Any], str]  # given what fetch returned
    failed: str = ""
    import_failed: str = ""  # after an ImportError


def _path_and_size(path: Path) -> str:
    return f": {path} ({_folder_mb(path):.1f} MB)"


def _folder_mb(path: Path) -> float:
    """Size of the files under *path* in MB, following the cache's symlinks."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


@main.command("fetch-samples")
@click.option("--samples-dir", type=click.Path(file_okay=False), default=None)
@click.option("--piano", is_flag=True, help="Also fetch every piano sample (~700 MB).")
@click.option("--list", "list_only", is_flag=True, help="Print URL and local path; fetch nothing.")
def cli_fetch_samples(samples_dir: str | None, piano: bool, list_only: bool) -> None:
    """Pre-download the samples `productionize` plays (idempotent).

    Fetches the drum kit and the optional percussion. Piano samples are
    fetched as songs need them unless --piano is given.
    """
    config = ProductionConfig()
    refs = [*drum_refs(config.drums), *percussion_refs(PERCUSSION_OPTIONS)]
    if piano:
        refs += piano_refs(config.piano)
    if list_only:
        for ref in refs:
            click.echo(f"{ref.url}\t{ref.path}")
        return
    store = SampleStore(Path(samples_dir) if samples_dir else None)
    try:
        fetched = store.ensure(refs)
    except MusicDecoderError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"{len(refs)} samples in {store.root} ({fetched} downloaded)")


if __name__ == "__main__":
    main()
