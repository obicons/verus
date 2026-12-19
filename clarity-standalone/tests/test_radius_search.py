"""The radius search (clarity/verification/ekf_radius.policy_search) on synthetic checks. A
hypothesis RE closes when the bound is within it; the affine bounds the check reports play the
window programs' dual bounds."""
import numpy as np
import pytest

from clarity.verification.ekf_radius import policy_search


def affine_check(bound, slopes, calls):
    """bound(RE): the bound vector; slopes(RE): its Jacobian (the reported affine bounds)."""
    def check(hyps, local):
        calls.append(local); out = {}
        for F, RE in hyps.items():
            RE = np.array(RE); B = bound(F, RE); G = slopes(F, RE)
            rows = [(c, float(B[c]), G[c]) for c in range(len(RE))] if local else None
            out[F] = (bool(np.all(B <= RE)), B.tolist(), rows)
        return out
    return check


def contraction(c, A):
    c, A = [np.array(v, float) for v in c], [np.array(v, float) for v in A]
    return (lambda F, RE: c[F]+A[F]@RE), (lambda F, RE: A[F])


def least(c, A):
    return np.linalg.solve(np.eye(len(c))-np.array(A, float), np.array(c, float))


@pytest.mark.parametrize('start', [0.156, 0.01, 1.0, 50.0])
def test_two_cases(start):
    c = [[0.3, 0.05], [0.02, 0.4]]; A = [[[0.88, 0.02], [0.01, 0.5]], [[0.6, 0.05], [0.0, 0.9]]]
    calls = []
    found, history = policy_search(affine_check(*contraction(c, A), calls), {0: [start]*2, 1: [start]*2}, 0.01)
    for F in (0, 1):
        RE = np.array(found[F])
        assert np.all(np.array(c[F])+np.array(A[F])@RE <= RE)
        assert np.all(RE <= least(c[F], A[F])*1.02+0.01)
        assert np.allclose(RE, np.round(RE/0.01)*0.01)       # on the grid
    assert len(calls) <= 20 and len(history) == len(calls)


@pytest.mark.parametrize('seed', range(40))
def test_random_contractions(seed):
    rng = np.random.default_rng(seed); n = int(rng.integers(2, 4))
    A = rng.uniform(0, 1, (n, n)); A *= rng.uniform(0.5, 0.995)/max(abs(np.linalg.eigvals(A)))
    c = rng.uniform(0.01, 1, n)*10**rng.uniform(-1, 1, n); start = rng.uniform(0.01, 1)*min(c)
    calls = []
    step = 10**np.floor(np.log10(min(least(c, A))))/100
    found, _ = policy_search(affine_check(*contraction([c], [A]), calls), {0: [start]*n}, step)
    RE = np.array(found[0])
    assert np.all(c+A@RE <= RE) and np.all(RE <= least(c, A)*1.03+step), (RE, least(c, A))   # strongly coupled cases end within 3%
    assert len(calls) <= 20, len(calls)


def test_slope_box_effect_is_tightened():
    # the reported slopes miss part of the growth (as a slope box fixed at the hypothesis):
    # the bound is c + A RE + q RE^2 but the check reports only A; tightening must still come
    # within the tolerance of the least closing hypothesis
    c = np.array([0.03, 0.1]); A = np.array([[0.97, 0.01], [0.3, 0.4]]); q = np.array([0.002, 0.0])
    bound = lambda F, RE: c+A@RE+q*RE**2
    calls = []
    found, _ = policy_search(affine_check(bound, lambda F, RE: A, calls), {0: [0.156, 0.156]}, 0.01)
    RE = np.array(found[0]); assert np.all(bound(0, RE) <= RE)
    for c_ in range(2):                                              # one grid point lower does not close
        lower = RE.copy(); lower[c_] -= 0.01; assert not np.all(bound(0, lower) <= lower)
    assert len(calls) <= 20


def test_no_closing_hypothesis_stops():
    def never(hyps, local):
        return {F: (False, [float('inf')]*len(RE), None) for F, RE in hyps.items()}
    with pytest.raises(SystemExit):
        policy_search(never, {0: [1.0]}, 0.01, rounds=10)


# -- window reuse (Radius.run_windows) -------------------------------------------------------

from fractions import Fraction
import clarity.verification.ekf_radius as er


def _fake_task(task):
    """a monotone stand-in window: bound c_x + a_x * (sum of the hypothesis), per component."""
    kind, x, F, residuals = task; RE = er._HYP[F]; s = sum(RE)
    return [Fraction(x, 100)+Fraction(1, 10)*s, Fraction(x, 200)+Fraction(1, 20)*s]


class _Fake:
    n = 2; workers = 1; b = None                  # one core: the windows run in this process
    run_windows = er.Radius.run_windows


def _run(fake, RE, reuse, monkeypatch, F='f', b=1.0):
    monkeypatch.setattr(er, '_task', _fake_task); er._HYP = {F: [Fraction(v) for v in RE]}; er._LOCAL = False
    tasks = [('cell', x, F, False) for x in range(60)]; keys = [('attacked', 'cell', x, F, b) for x in range(60)]
    return fake.run_windows(tasks, keys, False, reuse)


def test_reuse_only_from_larger_hypotheses_within_the_new_one(monkeypatch):
    fake = _Fake()
    full, n0 = _run(fake, [1, 1], True, monkeypatch)
    assert n0 == 0
    vals, n = _run(fake, [Fraction(9, 10), Fraction(9, 10)], True, monkeypatch)
    fresh, _ = _run(_Fake(), [Fraction(9, 10), Fraction(9, 10)], False, monkeypatch)
    assert n > 0
    for v, f in zip(vals, fresh):
        assert v[0][0] >= f[0][0] and v[0][1] >= f[0][1]            # a reused bound is the larger, older one
        if v[0] != f[0]:
            assert v[0][0] <= Fraction(9, 10) and v[0][1] <= Fraction(9, 10)   # and within the new hypothesis
    # a hypothesis larger in one component reuses nothing (the older program does not relax it)
    _, n = _run(fake, [Fraction(11, 10), Fraction(1, 2)], True, monkeypatch)
    assert n == 0


def test_reuse_needs_the_same_window_and_drift(monkeypatch):
    fake = _Fake()
    _run(fake, [1, 1], True, monkeypatch, b=1.0)
    _, n = _run(fake, [Fraction(9, 10)]*2, True, monkeypatch, b=2.0)
    assert n == 0


# -- combining window lengths (Radius.combine) -----------------------------------------------

class _Lengths:
    NS = [1, 2]
    combine = er.Radius.combine


def test_each_length_must_bound_every_cell():
    # cell A is tight only for 1-hold windows, cell B only for 2-hold windows: a trajectory in A
    # two holds before a decision and in B one hold before has no tight window; the bound is the
    # loose one (a per-cell least would wrongly give 1)
    A = {1: [Fraction(1)], 2: [Fraction(5)]}; B = {1: [Fraction(5)], 2: [Fraction(1)]}
    bound, starts, use = _Lengths().combine([A, B], [], 1)
    assert bound == [Fraction(5)]


def test_least_over_lengths_of_the_greatest_over_cells():
    A = {1: [Fraction(3), Fraction(1)], 2: [Fraction(2), Fraction(4)]}; B = {1: [Fraction(1), Fraction(2)], 2: [Fraction(2), Fraction(3)]}
    bound, starts, use = _Lengths().combine([A, B], [[Fraction(1), Fraction(9)]], 2)
    assert bound == [Fraction(2), Fraction(2)] and use == [2, 1] and starts == [Fraction(1), Fraction(9)]


def test_a_length_some_cell_cannot_bound_is_not_used():
    A = {1: [Fraction(1)], 2: [Fraction(9)]}; B = {2: [Fraction(1)]}      # B has no 1-hold window
    bound, _, use = _Lengths().combine([A, B], [], 1)
    assert bound == [Fraction(9)] and use == [2]
    assert _Lengths().combine([{1: [Fraction(1)]}, {2: [Fraction(1)]}], [], 1)[0] is None
