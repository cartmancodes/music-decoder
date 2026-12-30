"""Where the melody engines' shipped data lie and how a file of it is read.

Every engine reads its ``.npz`` through :func:`read_npz`, so a missing or
unreadable file gives the same two messages, each naming the path. Nothing here
imports torch until :func:`float32_state` runs.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from music_decoder.errors import CompositionError

if TYPE_CHECKING:
    import torch
    from numpy.lib.npyio import NpzFile

ENGINE_DATA = Path(__file__).resolve().parent.parent / "data" / "engines"

T = TypeVar("T")


def read_npz(path: Path, build: Callable[[NpzFile], T]) -> T:
    """``build`` of the open file at ``path``, read with ``allow_pickle=False``.

    CompositionError names the path when the file is missing, and when opening
    it or ``build`` raises (a shape or meta check raises ValueError in ``build``)."""
    if not path.is_file():
        raise CompositionError(f"melody engine data not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as z:
            return build(z)
    except Exception as exc:
        raise CompositionError(f"melody engine data not readable: {path} ({exc})") from exc


def float32_state(
    z: NpzFile, prefix: str, dtype: type[np.floating[Any]] = np.float32
) -> dict[str, torch.Tensor]:
    """The arrays of ``z`` whose names start with ``prefix``, as float32 (or
    ``dtype``) tensors named without it, in the file's order: a network's state
    dict."""
    import torch

    return {
        k[len(prefix) :]: torch.from_numpy(np.asarray(z[k], dtype=dtype))
        for k in z.files
        if k.startswith(prefix)
    }
