"""Validated enclosures of a hold, the input held (exact rational interval arithmetic).

A priori enclosure (Picard-Lindelof): a box X with x0 + [0, d] f(X, u) inside X holds the solution
over the step d from every start in x0. X is found by the standard epsilon-inflation iteration
(S. M. Rump, Verification methods, Acta Numerica 19 (2010); the same inflation as
clarity.steady_state): X = need inflated, until the need is inside X. Over a hold the step is
split into n = 1, 2, 4, ... equal sub-steps until every sub-step closes, each sub-step starting from
the previous one's end box x0 + d f(Y, u) within its enclosure Y.

No counts are given: the iteration stops when the need is inside (success), when the inflated box
leaves the rates' domain (valid(X) false) or stops changing (failure); the splitting stops when a
sub-step is below the binary64 resolution of the hold (failure).
"""
import math

from fastq import Q

from clarity.steady_state import INFLATION, TINY


def picard(X0, f_box, d, width, valid):
    """A box X with X0 + [0, d] f_box(X) inside X; ValueError when the iteration fails. width: the
    least width an inflated side gets (Rounding-margins.json)."""
    X = tuple(X0)
    while True:
        F = f_box(X)
        need = tuple((x0[0]+min(Q(0), d*f[0]), x0[1]+max(Q(0), d*f[1])) for x0, f in zip(X0, F))
        if all(x[0] <= n[0] and n[1] <= x[1] for x, n in zip(X, need)):
            return X
        r = [max(n[1]-n[0], width)/2 for n in need]
        new = tuple((n[0]-INFLATION*ri-TINY, n[1]+INFLATION*ri+TINY) for n, ri in zip(need, r))
        if new == X or not valid(new):
            raise ValueError('no Picard enclosure')
        X = new


def hold(X0, f_box, h, width, valid, end=False):
    """A box holding every state of the hold h from every start in X0: the union of the sub-step
    enclosures, the hold split into 1, 2, 4, ... equal sub-steps until every one closes (end: the
    box holding the state at the end of the hold instead). The splitting stops, refusing, when a
    doubling does not carry the enclosure further into the hold before a sub-step fails (more
    splitting cannot help there), or at the binary64 resolution of the hold."""
    n, reached = 1, None
    while True:
        hull, last, failed_at = _pieces(X0, f_box, h, n, width, valid)
        if failed_at is None:
            return last if end else hull
        if reached is not None and failed_at <= reached:
            raise ValueError('no Picard enclosure (splitting the hold makes no progress)')
        if math.ulp(float(h)) > float(h)/(2*n):
            raise ValueError('no Picard enclosure at the binary64 resolution of the hold')
        reached = failed_at
        n *= 2


def _pieces(X0, f_box, h, n, width, valid):
    """The n sub-steps' enclosures: (hull, end box, None), or (None, None, the fraction of the hold
    reached before a sub-step failed)."""
    d = h/n; start = tuple(X0); hull = tuple(X0)
    for k in range(n):
        try:
            Y = picard(start, f_box, d, width, valid)
        except ValueError:
            return None, None, Q(k, n)
        hull = tuple((min(a[0], b[0]), max(a[1], b[1])) for a, b in zip(hull, Y))
        F = f_box(Y)
        start = tuple((max(x[0]+d*f[0], y[0]), min(x[1]+d*f[1], y[1])) for x, f, y in zip(start, F, Y))
    return hull, start, None
