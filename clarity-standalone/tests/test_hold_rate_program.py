"""Compiled nonlinear hold rates must equal the expression-tree walk exactly."""
import random

import pytest

from clarity.uniform_model import UniformModel as SysMLPlant, model_path
import simulator

# Held-state boxes and held-input ranges for the two nonlinear plants.
CASES = {
    'reactor': ([(7.0, 10.0), (300.0, 330.0)], (280.0, 310.0)),
    'tanks': ([(2.0, 20.0), (2.0, 20.0)], (0.0, 10.0)),
}


@pytest.mark.parametrize('name', sorted(CASES))
def test_compiled_hold_equals_tree_walk(name, monkeypatch):
    box, held = CASES[name]
    rng = random.Random(7)
    cases = [([rng.uniform(*b) for b in box], rng.uniform(*held)) for _ in range(40)]
    compiled = SysMLPlant(model_path(name))
    walked = SysMLPlant(model_path(name))
    fast = [compiled.step(state, u) for state, u in cases]
    programs = compiled.engine.__dict__['_hold_rate_programs']
    assert programs and all(p is not None for p in programs.values())
    monkeypatch.setattr(simulator, 'compile_hold_rates', lambda *args: None)
    slow = [walked.step(state, u) for state, u in cases]
    assert [tuple(map(float.hex, x)) for x in fast] == [tuple(map(float.hex, x)) for x in slow]
