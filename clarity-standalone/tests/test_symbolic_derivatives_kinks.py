"""Generalized (Clarke) derivatives of rates with kinks in clarity/symbolic_derivatives.py.

A two-state field with abs, max and min (and exp, so smooth primitives mix with the kinks) is
checked against sampled values and simulated solutions: the rate, Jacobian and y'' enclosures
contain what the samples show, the Jacobian enclosure is a Lipschitz bound, the Taylor remainder
of every simulated solution lies in (s^2/2) times the y'' enclosure on boxes with and without a
kink, and on a box with no kink the enclosures equal those of the smooth rates the kinks reduce to
there. The smooth models' derivatives are unchanged (their files regenerate identically)."""
import math

import numpy as np
import pytest

from fastq import Q
from clarity import symbolic_derivatives as S
from clarity.symbolic_derivatives import (ABS, SIGN, Call, Const, Hold, Kink, Var, abs_, add, diff,
                                          enclose, evaluate, extremum, from_json, mul, neg, to_json)

X, Y, U = Var("x"), Var("y"), Var("u")
c = lambda p, q=1: Const(Q(p, q))


class Field(Hold):
    """A Hold built from rate trees, as SymbolicHold builds it from the SysML."""
    def __init__(self, rates, states=("x", "y"), input="u"):
        self.states, self.input, self.rates = tuple(states), input, tuple(rates)
        self.jacobian = tuple(tuple(diff(f, x) for x in self.states) for f in self.rates)
        self.input_jacobian = tuple(diff(f, self.input) for f in self.rates)
        self.second = tuple(add(*(mul(J, F) for J, F in zip(row, self.rates))) for row in self.jacobian)


# f_x = -x + |y - 1| + u/2 + exp(-x)/4,   f_y = -max(x, y)/2 + x y/10 - u/4 + min(x, 1/2)
RATES = (
    add(neg(X), abs_(add(Y, c(-1))), mul(c(1, 2), U), mul(c(1, 4), Call("exp", neg(X)))),
    add(mul(c(-1, 2), extremum("RealFunctions::max", X, Y)), mul(c(1, 10), X, Y), mul(c(-1, 4), U),
        extremum("RealFunctions::min", X, c(1, 2))),
)


def f_num(x, y, u):
    return np.array([-x + abs(y - 1) + u/2 + math.exp(-x)/4,
                     -max(x, y)/2 + x*y/10 - u/4 + min(x, 0.5)])


def box_of(xr, yr, ur):
    return {"x": tuple(map(Q, xr)), "y": tuple(map(Q, yr)), "u": tuple(map(Q, ur))}


def floats(pairs):
    return [(float(a), float(b)) for a, b in pairs]


# boxes: one far from every kink, and ones that meet |y - 1| = 0, max/min ties
SMOOTH = box_of(("1.5", "2"), ("1.25", "1.5"), ("0", "1/2"))          # y > 1, y < x, x > 1/2
KINKED = [box_of(("1/4", "1"), ("3/4", "5/4"), ("0", "1")),           # all three kinks
          box_of(("3/2", "7/4"), ("7/8", "9/8"), ("-1/2", "1/2")),    # |y - 1| only
          box_of(("1/4", "3/4"), ("0", "1/2"), ("0", "1"))]           # max(x, y) and min(x, 1/2)


def sample(box, n, rng):
    lo = np.array([float(box[k][0]) for k in "xyu"]); hi = np.array([float(box[k][1]) for k in "xyu"])
    return lo + (hi-lo)*rng.random((n, 3))


def test_rules():
    a = add(Y, c(-1))
    assert diff(abs_(a), "y") == Call(SIGN, a)
    assert diff(abs_(a), "x") == S.ZERO
    with pytest.raises(Kink):
        diff(Call(SIGN, a), "y")
    for p, q in [(Q(3), Q(-2)), (Q(-1, 3), Q(5, 7)), (Q(2), Q(2))]:
        pt = {"x": (p, p), "y": (q, q)}
        mx, mn = extremum("RealFunctions::max", X, Y), extremum("RealFunctions::min", X, Y)
        for tree, exact in ((mx, max(p, q)), (mn, min(p, q))):
            lo, hi = enclose(tree, pt)           # Arb at 256 bits, rounded outward: the exact value inside, tight
            assert lo <= exact <= hi and float(hi-lo) < 1e-60


def test_sign_and_abs_enclosures():
    a = add(Y, c(-1))
    for (lo, hi), s, m in [(("3/2", "2"), (1, 1), (0.5, 1)), (("0", "1/2"), (-1, -1), (0.5, 1)),
                           (("1/2", "3/2"), (-1, 1), (0, 0.5)), (("1", "2"), (1, 1), (0, 1))]:
        b = {"y": (Q(lo), Q(hi))}
        assert tuple(float(v) for v in evaluate(Call(SIGN, a), b)) == s
        assert tuple(float(v) for v in evaluate(abs_(a), b)) == m


def test_json_round_trip():
    h = Field(RATES)
    for tree in h.rates+tuple(e for row in h.jacobian for e in row)+h.second:
        assert from_json(to_json(tree)) == tree


def test_binding():
    class P:
        functions = {"abs": "RealFunctions::abs", "max": "RealFunctions::max", "min": "RealFunctions::min",
                     "floor": "RealFunctions::floor"}
    assert S._binding(P, "abs") == ABS and S._binding(P, "max") == "RealFunctions::max"
    with pytest.raises(ValueError):
        S._binding(P, "floor")
    import simulator
    bound = simulator.bind_functions(P.functions | {"exp": "#AnalyticFunction"})
    assert bound["abs"](-2.5) == 2.5 and bound["max"](1, 3) == 3 and bound["min"](1, 3) == 1


def test_kink_detection():
    h = Field(RATES)
    assert h.kinks(SMOOTH) == [] and h.smooth(SMOOTH)
    assert len(h.kinks(KINKED[0])) == 3
    assert h.kinks(KINKED[1]) == [h.show(add(Y, c(-1)))]
    assert len(h.kinks(KINKED[2])) == 2


def test_smooth_box_matches_classical():
    """On a box with no kink every abs is a or -a, and the enclosures are those of that smooth field."""
    smooth = (add(neg(X), add(Y, c(-1)), mul(c(1, 2), U), mul(c(1, 4), Call("exp", neg(X)))),
              add(mul(c(-1, 2), X), mul(c(1, 10), X, Y), mul(c(-1, 4), U), c(1, 2)))
    h, g = Field(RATES), Field(smooth)
    assert floats(h.enclose_rates(SMOOTH)) == floats(g.enclose_rates(SMOOTH))
    assert [floats(r) for r in h.enclose_jacobian(SMOOTH)] == [floats(r) for r in g.enclose_jacobian(SMOOTH)]
    assert floats(h.enclose_second(SMOOTH)) == floats(g.enclose_second(SMOOTH))


@pytest.mark.parametrize("box", [SMOOTH]+KINKED)
def test_samples_inside_enclosures(box):
    rng = np.random.default_rng(1)
    h = Field(RATES)
    F, J = floats(h.enclose_rates(box)), [floats(r) for r in h.enclose_jacobian(box)]
    P = sample(box, 4000, rng)
    vals = np.array([f_num(*p) for p in P])
    for i in range(2):
        assert F[i][0] <= vals[:, i].min() and vals[:, i].max() <= F[i][1]
    # Lipschitz: |f_i(a) - f_i(b)| <= sum_j max|J_ij| |a_j - b_j|, the input held
    L = np.array([[max(abs(a), abs(b)) for a, b in row] for row in J])
    A, B = sample(box, 4000, rng), sample(box, 4000, rng); B[:, 2] = A[:, 2]
    fa, fb = np.array([f_num(*p) for p in A]), np.array([f_num(*p) for p in B])
    bound = np.abs(A[:, :2]-B[:, :2])@L.T
    assert np.all(np.abs(fa-fb) <= bound*(1+1e-12)+1e-15)


def _rk4(x, u, h, n):
    out = [x]
    for _ in range(n):
        k1 = f_num(*x, u); k2 = f_num(*(x+h/2*k1), u); k3 = f_num(*(x+h/2*k2), u); k4 = f_num(*(x+h*k3), u)
        x = x+h/6*(k1+2*k2+2*k3+k4); out.append(x)
    return np.array(out)


@pytest.mark.parametrize("box", [SMOOTH]+KINKED)
def test_taylor_remainder_of_solutions(box):
    """Solutions that stay in the box: f(x(t)) has difference quotients inside the y'' enclosure, and
    x(t+s) - x(t) - s f(x(t)) lies in (s^2/2) times it, kink or none."""
    rng = np.random.default_rng(2)
    h = Field(RATES)
    D2 = np.array(floats(h.enclose_second(box)))
    lo = np.array([float(box[k][0]) for k in "xy"]); hi = np.array([float(box[k][1]) for k in "xy"])
    checked = 0
    for p in sample(box, 400, rng):
        u, T, n = p[2], 0.2, 400
        traj = _rk4(p[:2], u, T/n, n)
        inside = np.all((traj >= lo) & (traj <= hi), axis=1)
        m = n+1 if inside.all() else int(np.argmin(inside))     # the solution up to its exit from the box
        if m < 20:
            continue
        checked += 1
        traj = traj[:m]
        g = np.array([f_num(*x, u) for x in traj])
        q = np.diff(g, axis=0)/(T/n)                             # difference quotients of y'
        tol = 1e-7
        assert np.all(q >= D2[:, 0]-tol) and np.all(q <= D2[:, 1]+tol)
        for k in sorted({m//10, m//2, m-1}):
            s = k*T/n
            r = traj[k]-traj[0]-s*g[0]
            assert np.all(r >= s*s/2*D2[:, 0]-tol) and np.all(r <= s*s/2*D2[:, 1]+tol)
    assert checked >= 20


def test_kinked_jacobian_contains_both_sides():
    """Across |y - 1| = 0 the enclosure of d f_x / d y holds both one-sided derivatives (-1 and 1)."""
    h = Field(RATES)
    lo, hi = floats(h.enclose_jacobian(KINKED[1])[0])[1]
    assert lo <= -1 and hi >= 1


@pytest.mark.parametrize("model", ["pendulum", "motor", "buck", "tanks", "reactor"])
def test_smooth_models_unchanged(model):
    """Each model's derivatives from its SysML equal its recorded derivative file, and its rates
    have no kink."""
    import json
    from clarity.uniform_model import model_path
    h = S.SymbolicHold(str(model_path(model)))
    rec = json.loads((S.derivative_dir()/f"{model}.json").read_text())
    assert h.record()["trees"] == rec["trees"]
    assert not any(S.calls(f, ABS) for f in h.rates)
