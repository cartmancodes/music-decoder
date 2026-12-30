"""The composer asks the engine registry (engines spec 6.2, 6.4)."""

import ast
import dataclasses
import inspect
from typing import get_args

import pytest

from music_decoder.cli import main as cli_main
from music_decoder.compose import api, scoring
from music_decoder.compose.engines import registry
from music_decoder.compose.model import MelodyEngine
from music_decoder.errors import CompositionError
from music_decoder.types import ChordSymbol, Note, Scale

PROG = [ChordSymbol.parse(c) for c in ("C", "G", "Am", "F")]
SCALE = Scale.parse("C:major")


class _Silent:  # a melody model that proposes nothing
    def propose(self, context, *, end_s, tempo_bpm, seed):
        return []


FAKE_PROPOSER = _Silent()


class _Refusing:  # an engine that cannot write any request
    def __init__(self) -> None:
        self.writes = 0

    def check(self, request):
        raise CompositionError("no")

    def write(self, request, seeds):
        self.writes += 1
        return []


def _stand_in(monkeypatch, name, *, factory=None, **changes):
    """Register a stand-in ``name`` for this test: its traits with ``changes``,
    and ``factory`` if given. The table and the created engines are restored."""
    traits, real_factory = registry._TABLE[name]
    table = dict(registry._TABLE)
    table[name] = (dataclasses.replace(traits, **changes), factory or real_factory)
    monkeypatch.setattr(registry, "_TABLE", table)
    monkeypatch.setattr(registry, "_CREATED", {})


def _engine_name_tests(src: str) -> list[int]:
    """Lines of ``src`` that compare a variable holding an engine name (its
    name has "engine" in it) with one of the five names, or test it for
    membership in a literal holding one."""
    names = set(get_args(MelodyEngine))

    def holds_engine(node: ast.expr) -> bool:
        ident = node.id if isinstance(node, ast.Name) else getattr(node, "attr", "")
        return isinstance(node, ast.Name | ast.Attribute) and "engine" in ident

    def names_one(node: ast.expr) -> bool:
        if isinstance(node, ast.Constant):
            return node.value in names
        return isinstance(node, ast.Tuple | ast.List | ast.Set) and any(map(names_one, node.elts))

    lines = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(map(holds_engine, operands)) and any(map(names_one, operands)):
                lines.append(node.lineno)
    return lines


@pytest.mark.parametrize(
    "src",
    [
        'melody_engine == "tune"',
        "'rules' != opts.melody_engine",
        'melody_engine in ("tune", "rules")',
        'opts.melody_engine not in ["imitation"]',
        'engine in {"rhythm-pitch", "x"}',
    ],
)
def test_the_name_test_check_finds_a_comparison_or_membership(src):
    assert _engine_name_tests(src) == [1]


def test_the_name_test_check_passes_a_trait_test():
    assert _engine_name_tests('engines.traits(melody_engine).score_terms == "rules"') == []
    assert _engine_name_tests('style == "fingerstyle" and melody_pick == "phrase"') == []


def test_no_engine_name_is_tested_outside_the_registry():
    for mod in (api, scoring, cli_main):
        assert _engine_name_tests(inspect.getsource(mod)) == [], mod.__name__


@pytest.mark.parametrize("proposer", [None, FAKE_PROPOSER])
def test_the_request_is_built_once_per_compose(monkeypatch, proposer):
    calls = []
    real = api.choose_bar_shapes
    monkeypatch.setattr(api, "choose_bar_shapes", lambda *a, **k: calls.append(1) or real(*a, **k))
    api.arrange(
        SCALE,
        PROG,
        bars_per_chord=2,
        seed=5,
        candidates=6,
        melody_engine="tune",
        melody_proposer=proposer,
    )
    assert len(calls) == 1


def test_the_pick_is_validated_once_per_compose(monkeypatch):
    calls = []
    real = scoring.validate_pick

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(api, "validate_pick", counting)
    monkeypatch.setattr(scoring, "validate_pick", counting)
    api.arrange(SCALE, PROG, bars_per_chord=2, seed=5, candidates=6, melody_engine="tune")
    assert len(calls) == 1


def test_an_engine_that_takes_no_prior_refuses_a_melody_model(monkeypatch):
    _stand_in(monkeypatch, "tune", takes_prior=False)
    with pytest.raises(ValueError) as e:
        api.arrange_candidates(SCALE, PROG, melody_engine="tune", melody_proposer=FAKE_PROPOSER)
    assert str(e.value) == "a melody model needs melody_engine 'rules', got 'tune'"


def test_an_engine_that_takes_no_prior_refuses_the_melody_model_option(monkeypatch, tmp_path):
    _stand_in(monkeypatch, "tune", takes_prior=False)
    with pytest.raises(ValueError) as e:
        api.compose_with_options(
            SCALE, PROG, seed=1, out_dir=tmp_path, melody_engine="tune", melody_model="amt"
        )
    assert str(e.value) == "a melody model needs melody_engine 'rules', got 'tune'"
    assert not any(tmp_path.iterdir())


def test_a_prior_is_not_checked_for_strum(monkeypatch):
    _stand_in(monkeypatch, "tune", takes_prior=False)
    (a,) = api.arrange_candidates(
        SCALE, PROG, style="strum", seed=2, melody_engine="tune", melody_proposer=FAKE_PROPOSER
    )
    assert a.melody


def test_check_runs_before_write(monkeypatch):
    refusing = _Refusing()
    _stand_in(monkeypatch, "tune", factory=lambda: refusing)
    with pytest.raises(CompositionError, match=r"^no$"):
        api.arrange(SCALE, PROG, seed=5, candidates=3, melody_engine="tune")
    assert refusing.writes == 0


def test_one_request_serves_every_candidate(monkeypatch):
    seen: list[tuple[object, tuple[int, ...]]] = []
    real = registry.engine("tune")

    class _Recording:
        def check(self, request):
            real.check(request)

        def write(self, request, seeds):
            seen.append((request, tuple(seeds)))
            return real.write(request, seeds)

    _stand_in(monkeypatch, "tune", factory=_Recording)
    out = api.arrange_candidates(SCALE, PROG, seed=9, candidates=4, melody_engine="tune")
    ((request, seeds),) = seen
    assert seeds == scoring.candidate_seeds(9, 4)
    assert len(request.allowed) == len(PROG) and request.pitch_prior is None
    assert sorted(a.chosen_candidate for a in out) == [0, 1, 2, 3]


def test_the_prior_reaches_the_request(monkeypatch):
    line = [Note(start_s=0.0, end_s=0.5, pitch=72, velocity=80, confidence=1.0)]

    class _Fixed:
        def propose(self, context, *, end_s, tempo_bpm, seed):
            return list(line)

    seen = []
    real = registry.engine("rules")

    class _Recording:
        def check(self, request):
            real.check(request)

        def write(self, request, seeds):
            seen.append(request.pitch_prior)
            return real.write(request, seeds)

    _stand_in(monkeypatch, "rules", factory=_Recording)
    api.arrange_candidates(SCALE, PROG, seed=3, melody_engine="rules", melody_proposer=_Fixed())
    assert seen == [tuple(line)]
