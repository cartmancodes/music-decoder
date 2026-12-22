from __future__ import annotations

from typing import Any

import numpy as np

from music_decoder.logging_setup import get_logger
from music_decoder.types import LoadedAudio, SeparationResult

_log = get_logger("separation")

_MODEL = "htdemucs_6s"


def _demucs_stem(
    samples: np.ndarray[Any, np.dtype[np.float32]],
    sr: int,
    stem: str,
    *,
    allow_mps: bool,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Run Demucs htdemucs_6s on mono ``samples``; return one stem, mono, at ``sr``.

    The stem has exactly as many samples as the input. ``allow_mps`` lets the model run on
    Apple's GPU when there is no CUDA.
    """
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model(_MODEL)
    model.eval()
    if torch.cuda.is_available():
        device = "cuda"
    elif allow_mps and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    model.to(device)

    n = samples.size
    # demucs expects (channels, samples) at the model's native rate
    target_sr = model.samplerate
    if sr != target_sr:
        from librosa import resample

        samples = resample(samples, orig_sr=sr, target_sr=target_sr)
    audio_tensor = torch.from_numpy(samples).float().unsqueeze(0).unsqueeze(0)
    audio_tensor = audio_tensor.repeat(1, 2, 1)  # demucs wants stereo
    audio_tensor = audio_tensor.to(device)

    with torch.no_grad():
        sources = apply_model(model, audio_tensor, split=True, overlap=0.25)
    stem_idx = list(model.sources).index(stem)
    out = sources[0, stem_idx].mean(dim=0).cpu().numpy()
    if target_sr != sr:
        from librosa import resample

        out = resample(out, orig_sr=target_sr, target_sr=sr)
    if out.size > n:
        out = out[:n]
    elif out.size < n:
        out = np.pad(out, (0, n - out.size))
    return out.astype(np.float32)


def _apply_demucs(
    samples: np.ndarray[Any, np.dtype[np.float32]], sr: int
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Run Demucs htdemucs_6s and return the guitar stem at the same sample rate."""
    return _demucs_stem(samples, sr, "guitar", allow_mps=False)


def separate_vocals(
    samples: np.ndarray[Any, np.dtype[np.float32]], sr: int
) -> tuple[np.ndarray[Any, np.dtype[np.float32]], np.ndarray[Any, np.dtype[np.float32]]]:
    """Mono mix -> ``(vocals, accompaniment)`` at ``sr``; accompaniment is the mix minus vocals."""
    vocals = _demucs_stem(samples, sr, "vocals", allow_mps=True)
    accompaniment = (np.asarray(samples, dtype=np.float32) - vocals).astype(np.float32)
    return vocals, accompaniment


def isolate_guitar(audio: LoadedAudio) -> SeparationResult:
    if audio.source.declared_kind == "solo_guitar":
        return SeparationResult(
            guitar_samples=None,
            sr=audio.sr,
            skipped_reason="solo_guitar declared",
            bleed_estimate_db=None,
        )
    try:
        guitar = _apply_demucs(audio.samples, audio.sr)
    except Exception as e:
        _log.error("demucs_failed", extra={"error": str(e)})
        return SeparationResult(
            guitar_samples=None,
            sr=audio.sr,
            skipped_reason=f"demucs_failed: {e}",
            bleed_estimate_db=None,
        )
    return SeparationResult(
        guitar_samples=guitar,
        sr=audio.sr,
        skipped_reason=None,
        bleed_estimate_db=None,
    )
