"""Exact enclosures of the SysML startup hold over the whole start box.

The start is a box (SysML #ScenarioConstraint ranges) and the held input is
the SysML start input. The dynamics dx/dt = F x + G u + c are the extracted
SysML hold. Everything is exact rational interval arithmetic.

- hold_box: a box that contains x(t) for every t in [0, h] and every start in
  the box (Picard-Lindelof containment per start vertex over sub-steps, the
  hold being affine in the start). direction=-1 encloses the backward flow,
  used for the algebraic epoch -1.
- endpoint_points: every x(h) lies in the convex hull of these points. They
  are the box vertices through the exact series map Phi, Gamma, plus every
  corner of its tail box.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import itertools, math
from episode_source import require


def _mul(a, iv):
    lo, hi = a*iv[0], a*iv[1]
    return (min(lo, hi), max(lo, hi))


def _add(x, y):
    return (x[0]+y[0], x[1]+y[1])


def _outward(lo, hi):
    """[lo, hi] rounded outward to binary64 (keeps the carried end boxes' denominators small)."""
    a, b = float(lo), float(hi)
    if Q(a) > lo: a = math.nextafter(a, -math.inf)
    if Q(b) < hi: b = math.nextafter(b, math.inf)
    return (Q(a), Q(b))


def hold_box(spec, box, held, h, *, width, accept=None, direction=1):
    """A box that holds x(t) for every t in [0, h] and every start in the box (direction=-1: the
    backward flow). The hold is affine in the start, so each coordinate's extremes over the start
    box lie at its vertices: each vertex's trajectory is enclosed on its own, over n equal
    sub-steps (clarity.enclosure.picard per sub-step, from the previous sub-step's end box, carried
    outward-rounded), and the box is the hull of those enclosures. n = 1, 2, 4, ... until
    accept(box) holds, or until another halving cannot make it hold (the box shrunk by the last
    halving's gain still fails, or the gain is below width, the startup minimum width of
    Rounding-margins.json); the last box is returned either way, and the caller's checks decide.
    width is also the least width an inflated Picard side gets."""
    from clarity.enclosure import picard
    f = [[Q(v)*direction for v in row] for row in spec['F']]
    g = [[Q(v)*direction for v in row] for row in spec['G']]
    c = [Q(v)*direction for v in spec['offset']]
    box = [(Q(lo), Q(hi)) for lo, hi in box]
    drift = [sum(gi*Q(u) for gi, u in zip(row, held))+ci for row, ci in zip(g, c)]
    width = Q(width)

    def rate(X):
        out = []
        for row, d in zip(f, drift):
            iv = (d, d)
            for a, xi in zip(row, X):
                iv = _add(iv, _mul(a, xi))
            out.append(iv)
        return out
    vertices = list(itertools.product(*[sorted({lo, hi}) for lo, hi in box]))
    n, last = 1, None
    while True:
        d = Q(h)/n; hull = None
        for v in vertices:
            S = tuple((x, x) for x in v)
            for _ in range(n):
                Y = picard(S, rate, d, width, lambda X: True)
                hull = Y if hull is None else tuple((min(p[0], q[0]), max(p[1], q[1])) for p, q in zip(hull, Y))
                F = rate(Y)
                S = tuple(_outward(max(x[0]+d*r[0], y[0]), min(x[1]+d*r[1], y[1])) for x, r, y in zip(S, F, Y))
        hull = [tuple(iv) for iv in hull]
        if accept is None or accept(hull):
            return hull
        if last is not None:
            # The sub-step error is first order in the step: halving the step again gains about what the
            # last halving gained. If the box shrunk by that gain still fails accept, stop (the caller's
            # checks then fail on the returned box, which is still an enclosure).
            hope = [(lo+max(Q(0), lo-plo), hi-max(Q(0), phi-hi)) for (lo, hi), (plo, phi) in zip(hull, last)]
            if not accept(hope) or all(lo-plo <= width and phi-hi <= width for (lo, hi), (plo, phi) in zip(hull, last)):
                return hull
        last, n = hull, 2*n


def endpoint_points(kf, box, held):
    phi = [[Q(v) for v in row] for row in kf['physical_phi']]
    gamma = [[Q(v) for v in row] for row in kf['physical_gamma']]
    offset = [Q(v) for v in kf['physical_offset']]
    box = [(Q(lo), Q(hi)) for lo, hi in box]
    norm = max(sum(abs(v) for v in vertex) for vertex in itertools.product(*box))
    # |true - series| <= tail entrywise, for Phi and for each Gamma column.
    tail = Q(kf['phi_tail'])*norm+sum(Q(t)*abs(Q(u)) for t, u in zip(kf['gamma_tails'], held))
    if len(kf['gamma_tails']) > len(held):
        tail += Q(kf['gamma_tails'][-1])  # the constant-offset column
    points = []
    for vertex in itertools.product(*box):
        e = [sum(p*v for p, v in zip(row, vertex))+sum(gg*Q(u) for gg, u in zip(grow, held))+o
             for row, grow, o in zip(phi, gamma, offset)]
        for signs in itertools.product((-1, 1), repeat=len(e)):
            points.append([v+s*tail for v, s in zip(e, signs)])
    return points, tail


def contains(outer, inner):
    return all(Q(o[0]) <= Q(i[0]) and Q(i[1]) <= Q(o[1]) for o, i in zip(outer, inner))
