"""Exact polynomial identities of the conic (quadratic) guard banks, used by the proof's own tests."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .algebra import (Poly, require, matrix, mv, mm, quadratic,
                      positive_ldl, positive_quadratic_terms)
from .support import inverse


def bank_identity(weight, flow, radius, bank):
    n = len(radius)
    require(n > 0 and len(flow) == len(weight) == n, 'conic dimension mismatch')
    require(all(r >= 0 for r in radius) and all(len(row) == n for row in weight+flow),
            'invalid conic shape or radius')
    require(len(bank['effective']) == len(bank['slack']) == n
            and all(len(row) == n for row in bank['effective']+bank['slack']), 'conic bank shape mismatch')
    positive_ldl(weight)
    tau = list(map(Q, bank['tau']))
    require(len(tau) == n and min(tau) >= 0, 'invalid conic multipliers')
    cross = [[v*radius[j] for j, v in enumerate(row)] for row in mm(weight, flow)]
    q = [[v*radius[i]*radius[j] for j, v in enumerate(row)]
         for i, row in enumerate(mm(list(map(list, zip(*flow))), mm(weight, flow)))]
    slack = [[Q(i == j)*tau[i]-q[i][j] for j in range(n)] for i in range(n)]
    require(slack == matrix(bank['slack']), 'conic slack identity mismatch')
    ldl = positive_ldl(slack)
    slack_inverse = inverse(slack)
    z = [Poly.variable('z'+str(i)) for i in range(n)]
    xi = [Poly.variable('xi'+str(i)) for i in range(n)]
    error = [r*x for r, x in zip(radius, xi)]
    actual = [a+b for a, b in zip(z, mv(flow, error))]
    shifted = [a-b for a, b in zip(xi, mv(slack_inverse, mv(list(map(list, zip(*cross))), z)))]
    left = quadratic(matrix(bank['effective']), z)+Q(bank['cost'])-quadratic(weight, actual)
    right = sum((t*(1-x*x) for t, x in zip(tau, xi)), Poly())
    right += positive_quadratic_terms(slack, shifted, decomposition=ldl)
    require(left.equals(right), 'conic robust-bound polynomial identity failed')
    return dict(identity_verified=True, squares=n, bounded_square_terms=n)


