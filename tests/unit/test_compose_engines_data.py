"""The melody engines' data files: one reader and its two messages."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from music_decoder.compose.engines import data
from music_decoder.errors import CompositionError


def test_the_data_folder_is_the_packages():
    assert data.ENGINE_DATA.name == "engines" and data.ENGINE_DATA.parent.name == "data"
    assert (data.ENGINE_DATA / "grid.npz").is_file()


def test_a_missing_file_is_named(tmp_path):
    missing = tmp_path / "x.npz"
    with pytest.raises(CompositionError) as e:
        data.read_npz(missing, lambda z: 1)
    assert str(e.value) == f"melody engine data not found: {missing}"


def test_a_file_that_is_not_an_npz_is_unreadable(tmp_path):
    broken = tmp_path / "x.npz"
    broken.write_bytes(b"not a numpy file")
    with pytest.raises(CompositionError) as e:
        data.read_npz(broken, lambda z: 1)
    assert str(e.value).startswith(f"melody engine data not readable: {broken} (")


def test_build_reads_the_open_file_and_its_result_is_returned(tmp_path):
    path = tmp_path / "x.npz"
    np.savez(path, a=np.arange(3))
    assert data.read_npz(path, lambda z: z["a"].tolist()) == [0, 1, 2]


def test_an_error_inside_build_is_unreadable_with_its_text(tmp_path):
    path = tmp_path / "x.npz"
    np.savez(path, a=np.arange(3))

    def build(z):
        raise ValueError("a (3,)")

    with pytest.raises(CompositionError) as e:
        data.read_npz(path, build)
    assert str(e.value) == f"melody engine data not readable: {path} (a (3,))"
    assert isinstance(e.value.__cause__, ValueError)


def test_a_missing_array_is_unreadable(tmp_path):
    path = tmp_path / "x.npz"
    np.savez(path, a=np.arange(3))
    with pytest.raises(CompositionError, match="melody engine data not readable"):
        data.read_npz(path, lambda z: z["b"])


def test_a_pickled_array_is_refused(tmp_path):
    path = tmp_path / "x.npz"
    np.savez(path, a=np.array([{"x": 1}], dtype=object))
    with pytest.raises(CompositionError, match="melody engine data not readable"):
        data.read_npz(path, lambda z: z["a"])


def test_the_state_under_a_prefix_is_float32_without_the_prefix(tmp_path):
    import torch

    path = tmp_path / "x.npz"
    np.savez(
        path, **{"w.a": np.arange(3, dtype=np.float64), "v.b": np.ones(2), "meta": np.zeros(1)}
    )
    state = data.read_npz(path, lambda z: data.float32_state(z, "w."))
    assert list(state) == ["a"]
    assert state["a"].dtype == torch.float32
    assert state["a"].tolist() == [0.0, 1.0, 2.0]


def test_the_state_takes_the_dtype_asked_for(tmp_path):
    import torch

    path = tmp_path / "x.npz"
    np.savez(path, **{"w.a": np.array([0.5, 1.25], dtype=np.float16), "v.b": np.ones(2)})
    state = data.read_npz(path, lambda z: data.float32_state(z, "w.", np.float64))
    assert list(state) == ["a"]
    assert state["a"].dtype == torch.float64
    assert state["a"].tolist() == [0.5, 1.25]


def test_the_module_loads_no_torch():
    code = (
        "import sys\n"
        "import music_decoder.compose.engines.data\n"
        "assert 'torch' not in sys.modules, 'torch'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
