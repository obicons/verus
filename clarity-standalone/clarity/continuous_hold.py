"""Exact solution of an affine ODE dx/dt = Ax + Bu with u held over one interval.

x(h) = Phi x(0) + Gamma u, with Phi = e^(Ah) and Gamma = (integral_0^h e^(As) ds) B.
Both are summed from their power series in exact rationals and rounded to a
fixed number of decimals. The returned bounds cover the series tail and the
rounding, so every true entry lies within its bound of the rational value.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from functools import lru_cache
import math


def _series(A, h, terms):
    n = len(A)
    Ah = [[Q(a)*h for a in row] for row in A]
    norm = max(sum(abs(x) for x in row) for row in Ah)
    if not norm < terms+2:
        raise ValueError('hold too long for the series bound')
    phi = [[Q(int(i == j)) for j in range(n)] for i in range(n)]
    integral = [[h*phi[i][j] for j in range(n)] for i in range(n)]
    term = [row[:] for row in phi]
    for k in range(1, terms+1):
        term = [[sum(term[i][m]*Ah[m][j] for m in range(n))/k for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(n):
                phi[i][j] += term[i][j]
                integral[i][j] += term[i][j]*h/(k+1)
    # Sum over k > terms of norm^k/k!, bounded by a geometric series.
    return phi, integral, norm**(terms+1)/math.factorial(terms+1)/(1-norm/(terms+2))


def _rounded(x, digits):
    return Q(round(x*10**digits), 10**digits)


def held_input_map(A, B, h, *, terms=40, digits=30):
    h = Q(h)
    phi, integral, tail = _series(A, h, terms)
    n = len(A)
    gamma = [sum(integral[i][m]*Q(B[m]) for m in range(n)) for i in range(n)]
    half_unit = Q(1, 2*10**digits)
    return (tuple(tuple(_rounded(x, digits) for x in row) for row in phi),
            tuple(_rounded(x, digits) for x in gamma), tail+half_unit,
            h*max(abs(Q(b)) for b in B)*tail+half_unit)


def held_input_matrices(A, h, *, terms=40, digits=30):
    """Phi = e^(Ah) and Psi = integral_0^h e^(As) ds, with entrywise bounds."""
    h = Q(h)
    phi, integral, tail = _series(A, h, terms)
    half_unit = Q(1, 2*10**digits)
    return (tuple(tuple(_rounded(x, digits) for x in row) for row in phi),
            tuple(tuple(_rounded(x, digits) for x in row) for row in integral),
            tail+half_unit, h*tail+half_unit)


@lru_cache(maxsize=64)
def float_held_input_matrices(A, h):
    """Binary64 Phi and Psi for a float matrix A (tuple of tuples) and hold h."""
    phi, integral, _, _ = held_input_matrices([[Q(a) for a in row] for row in A], Q(h))
    return (tuple(tuple(float(x) for x in row) for row in phi),
            tuple(tuple(float(x) for x in row) for row in integral))
