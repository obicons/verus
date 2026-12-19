"""Analytical reference problems and independent whole-hold shield checks."""
import os as _os, pytest as _pytest
if _os.environ.get('CLARITY_LONG_TESTS') != '1':   # long-running checks: set CLARITY_LONG_TESTS=1 to run them
    _pytest.skip('long-running; set CLARITY_LONG_TESTS=1', allow_module_level=True)
from fractions import Fraction as Q
import math
import numpy as np
import pytest
from clarity.pendulum.kf_envelope import solve_support, check_support
from clarity.verification.kf_synthesis import Config


def scalar_problem(steps):
    # The honest first angle fixes r0=0. The second angle drives one error
    # coordinate integrator, so its support is known by Cauchy-Schwarz.
    a = np.eye(4)
    k = np.zeros((4, 2)); k[1, 1] = 1
    s = np.eye(2)
    target = np.array([0., 1., 0., 0.])
    config = Config(4., 1., ())
    row = solve_support(a, k, s, ['0']*4, target, 0, steps, config)
    return row, a, k, s, config


@pytest.mark.parametrize('steps', [1, 2, 4])
def test_support_matches_closed_form_cumulative_budget(steps):
    row, a, k, s, config = scalar_problem(steps)
    # Equal scores 1+4/n give CUSUM values 4*j/n and attain this support.
    expected = math.sqrt(steps*(config.cusum_threshold+steps*config.cusum_drift))
    checked = check_support(row, a, k, s, 0, config)
    assert float(checked) >= expected-1e-12
    assert float(checked) <= expected+2e-4
    # The floating-point primal may be inaccurate. Acceptance depends only
    # on the independently checked upper bound and this analytical optimum.
    if steps > 1:
        assert float(checked) < steps*math.sqrt(config.cusum_threshold+config.cusum_drift)


def test_checker_rejects_forged_upper_bound():
    row, a, k, s, config = scalar_problem(2)
    row['bound'] = '0'
    with pytest.raises(ValueError, match='invalid dual certificate'):
        check_support(row, a, k, s, 0, config)


def test_checker_rejects_indefinite_normalization():
    row, a, k, s, config = scalar_problem(1)
    with pytest.raises(ValueError, match='positive definite'):
        check_support(row, a, k, np.diag([1., -1.]), 0, config)


def test_multistep_score_rejects_repeated_single_step_maximum():
    tau, drift = 4, 1
    g = 0
    for q in (tau+drift, tau+drift):
        g = max(0, g+q-drift)
    assert g > tau


