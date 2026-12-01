from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_setup_regenerates_madmom_c_extensions_under_project_constraints():
    setup_script = (ROOT / "setup.sh").read_text()
    makefile = (ROOT / "Makefile").read_text()

    assert '"numpy<2" "cython<3" "scipy>=0.16" "mido>=1.2.8"' in setup_script
    assert "pip download --no-build-isolation --no-deps --no-binary :all:" in setup_script
    assert "touch" in setup_script
    assert "madmom/ml/nn/layers.py" in setup_script
    assert "pip install --no-build-isolation --no-deps" in setup_script

    assert '"numpy<2" "cython<3" "scipy>=0.16" "mido>=1.2.8"' in makefile
    assert "pip download --no-build-isolation --no-deps --no-binary :all:" in makefile
    assert "touch" in makefile
    assert "madmom/ml/nn/layers.py" in makefile
    assert "pip install --no-build-isolation --no-deps" in makefile


def test_setup_prefetches_models_by_default_with_opt_outs():
    setup_script = (ROOT / "setup.sh").read_text()
    assert "music-decoder fetch-models" in setup_script
    assert "--no-models)" in setup_script
    assert "--no-soundfont)" in setup_script
    # the old fixture-dir download (dead mirrors) is gone
    assert "tests/fixtures/synthetic/soundfont/TimGM6mb.sf2" not in setup_script


def test_setup_help_documents_model_flags():
    import subprocess

    out = subprocess.run(
        ["bash", str(ROOT / "setup.sh"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "--no-models" in out
    assert "fetch-models" in out


def test_setup_prefetches_production_samples_in_the_models_step():
    setup_script = (ROOT / "setup.sh").read_text()
    step = setup_script[setup_script.index("# --- 6.") : setup_script.index("# --- 7.")]
    skipped, _, fetched = step.partition("else")
    assert "music-decoder fetch-samples" not in skipped  # --no-models skips it
    assert "music-decoder fetch-samples" in fetched


def test_setup_help_mentions_samples():
    import subprocess

    out = subprocess.run(
        ["bash", str(ROOT / "setup.sh"), "--help"], capture_output=True, text=True, check=True
    ).stdout
    assert "samples" in out


# Stands in for python in the venv setup.sh builds: logs each pip call, downloads a tiny sdist.
_FAKE_PYTHON = """#!/usr/bin/env bash
echo "$*" >> "$PIP_LOG"
while [[ $# -gt 0 ]]; do
  if [[ $1 == --dest ]]; then tar -czf "$2/madmom-0.16.1.tar.gz" -C "$SDIST" madmom-0.16.1; fi
  shift
done
"""


def test_setup_installs_a_setuptools_that_still_has_pkg_resources(tmp_path):
    """madmom imports pkg_resources, which setuptools 82.0.0 removed. Without it,
    beats, chords and key silently fall back to weaker backends."""
    import os
    import shlex
    import subprocess

    from packaging.requirements import Requirement

    for folder in ("madmom/audio", "madmom/features", "madmom/ml/nn"):
        (tmp_path / "sdist" / "madmom-0.16.1" / folder).mkdir(parents=True)
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    for name, text in {
        "python": _FAKE_PYTHON,
        "music-decoder": "#!/usr/bin/env bash\n",
        "activate": f"export PATH={shlex.quote(str(bin_dir))}:$PATH\n",
    }.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    log = tmp_path / "pip.log"
    subprocess.run(
        ["bash", str(ROOT / "setup.sh"), "--no-system", "--no-models", "--python", "python"],
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "VENV_DIR": str(tmp_path / "venv"),
            "PIP_LOG": str(log),
            "SDIST": str(tmp_path / "sdist"),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    installs = [c.split() for c in log.read_text().splitlines() if c.startswith("-m pip install")]
    assert installs[-1][-1] == ".[dev]"  # the script ran to its last install
    wanted = [(c, Requirement(a)) for c in installs for a in c if a.startswith("setuptools")]
    assert wanted
    for command, requirement in wanted:
        assert "--upgrade" in command  # so a venv that already has 82+ is moved back
        for good in ("77.0.3", "80.10.2", "81.0.0"):  # torch needs at least 77.0.3
            assert requirement.specifier.contains(good), good
        for bad in ("82.0.0", "82.0.1", "84.2.1"):
            assert not requirement.specifier.contains(bad), bad
