"""The reactor's balances from the SysML rates, split by form (clarity.rate_forms).

The rates must have the form f_i = base_i + c0_i C + c1_i T + c2_i u + c3_i k(T) C with one
reaction term k(T) C, k(T) = k0 exp(-ea/T), read from the SysML: the exponential's argument gives
ea, and the term's coefficients (everything the SysML multiplies the exponential by) are c3, so
k0 = 1. Rates of any other form are refused. The model's safety proof is the uniform pipeline's
(clarity.verification.uniform).
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction


def _split(model):
    from clarity.rate_forms import rates
    r = rates(model.source)
    if r.n != 2 or len(r.terms) != 1:
        raise ValueError('the reactor rates need exactly one nonlinear (reaction) term')
    t = r.terms[0]
    if not (t.g.name == 'exp' and t.g.p == -1 and t.g.c < 0 and t.state == 1 and t.multiplier == ((0, 1),)):
        raise ValueError(f'the reaction term {t} is not exp(-ea/T) C')
    return r, t


def affine_balance(model):
    """(base, columns): f_i = base_i + sum_j columns[j][i] * (C, T, coolant, k(T) C)[j], exact."""
    r, t = _split(model)
    e = r.exact
    base = tuple(e(v) for v in r.base)
    columns = [tuple(e(r.A[i][j]) for i in range(2)) for j in range(2)]
    columns.append(tuple(e(v) for v in r.B))
    columns.append(tuple(e(v) for v in t.coef))
    return base, columns


def reaction(model):
    """(k0, ea) of k(T) = k0 exp(-ea/T), from the SysML reaction term (k0 = 1: affine_balance's
    fourth column holds the term's whole coefficient)."""
    _, t = _split(model)
    ea = -Q(t.g.c)
    if ea <= 0: raise ValueError('the reaction rate must increase with temperature (ea > 0)')
    return Q(1), ea
