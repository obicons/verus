"""The rate equations read from the SysML (clarity.rate_forms) against the SysML simulator's own
evaluation of the same #ContinuousHold expressions."""
import itertools

import pytest

from clarity.rate_forms import rates
from clarity.uniform_model import load, model_path

MODELS = ('pendulum', 'motor', 'buck', 'tanks', 'reactor')


def sample_states(source):
    s0 = [float(source.engine.state[k]) for k in source.state_keys]
    return [s0, [v*1.1+0.3 for v in s0], [abs(v)*0.9+1.0 for v in s0]]


@pytest.mark.parametrize('name', MODELS)
def test_split_rates_match_the_simulator(name):
    source = load(model_path(name)); r = rates(source)
    for x, u in itertools.product(sample_states(source), (0.0, 0.5, 1.0, 290.0 if name == 'reactor' else 2.0)):
        try:
            want = source.rates(x, u)
        except ValueError:   # rates through a derivative item (the pendulum): test_affine_models_match_affine_hold
            pytest.skip('the simulator evaluates these rates only inside the plant step')
        got = r.float_rates(x, u)
        for a, b in zip(got, want):
            assert abs(a-b) <= 1e-9*max(1.0, abs(b)), (name, x, u, got, want)


@pytest.mark.parametrize('name', MODELS)
def test_affine_models_match_affine_hold(name):
    source = load(model_path(name)); r = rates(source)
    try:
        offset, A, B = source.affine_hold()
    except ValueError:
        assert not r.affine()
        return
    assert r.affine()
    assert [r.exact(v) for v in r.base] == list(offset)
    assert [[r.exact(v) for v in row] for row in r.A] == [list(row) for row in A]
    assert [r.exact(v) for v in r.B] == list(B)


@pytest.mark.parametrize('name', ('tanks', 'reactor'))
def test_box_encloses_point_rates(name):
    source = load(model_path(name)); r = rates(source)
    x = [float(source.engine.state[k]) for k in source.state_keys]
    from fastq import Q
    X = [(Q.from_float(v*0.99), Q.from_float(v*1.01)) for v in x]
    u = 1.0 if name == 'tanks' else 290.0
    F = r.box(X, (Q.from_float(u), Q.from_float(u)))
    for v, (lo, hi) in zip(source.rates(x, u), F):
        assert float(lo) <= v <= float(hi)
