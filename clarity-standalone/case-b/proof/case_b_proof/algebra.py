"""Small exact sparse-polynomial checker for certificate identities."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction


class CertificateError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise CertificateError(message)


class Poly:
    def __init__(self, value=0, *, terms=None):
        self.terms = value.terms.copy() if isinstance(value, Poly) else (
            {k: Q(v) for k, v in terms.items() if v} if terms is not None else
            ({(): Q(value)} if value else {}))

    @classmethod
    def variable(cls, name):
        return cls(terms={(name,): Q(1)})

    def __add__(self, other):
        result = self.terms.copy()
        for key, value in Poly(other).terms.items():
            result[key] = result.get(key, Q(0)) + value
        return Poly(terms=result)

    __radd__ = __add__

    def __neg__(self):
        return Poly(terms={k: -v for k, v in self.terms.items()})

    def __sub__(self, other):
        return self + -Poly(other)

    def __rsub__(self, other):
        return Poly(other) + -self

    def __mul__(self, other):
        other = Poly(other)
        result = {}
        for a, x in self.terms.items():
            for b, y in other.terms.items():
                key = tuple(sorted(a+b))
                result[key] = result.get(key, Q(0)) + x*y
        return Poly(terms=result)

    __rmul__ = __mul__

    def __pow__(self, power):
        require(power == 2, 'only polynomial squares are required')
        return self*self

    def equals(self, other):
        return self.terms == Poly(other).terms


def matrix(rows):
    return [list(map(Q, row)) for row in rows]


def dot(x, y):
    return sum((a*b for a, b in zip(x, y)), Q(0))


def mv(a, x):
    return [dot(row, x) for row in a]


def mm(a, b):
    return [[dot(row, col) for col in zip(*b)] for row in a]


def positive_ldl(a):
    n = len(a)
    require(n > 0 and all(len(row) == n for row in a), 'nonempty square matrix required')
    require(all(a[i][j] == a[j][i] for i in range(n) for j in range(n)), 'matrix symmetry failed')
    lower = [[Q(i == j) for j in range(n)] for i in range(n)]
    diagonal = []
    for i in range(n):
        pivot = a[i][i] - sum(lower[i][k]**2*diagonal[k] for k in range(i))
        require(pivot > 0, 'positive matrix pivot failed')
        diagonal.append(pivot)
        for j in range(i+1, n):
            lower[j][i] = (a[j][i]-sum(lower[j][k]*lower[i][k]*diagonal[k] for k in range(i)))/pivot
    require(all(sum(lower[i][k]*diagonal[k]*lower[j][k] for k in range(n)) == a[i][j]
                for i in range(n) for j in range(n)), 'LDL polynomial identity failed')
    return lower, diagonal


def quadratic(a, x):
    return dot(x, mv(a, x))


def positive_quadratic_terms(a, x, *, weight=Q(1), decomposition=None):
    """Return a positive square sum with an independently checked identity."""
    require(weight > 0, 'positive completed-square weight required')
    lower, diagonal = positive_ldl(a) if decomposition is None else decomposition
    return sum((weight*d*dot([lower[i][j] for i in range(len(a))], x)**2
                for j, d in enumerate(diagonal)), Poly())


def box_terms(coefficients, variables, radii):
    require(len(coefficients) == len(variables) == len(radii), 'box proof dimension mismatch')
    require(all(r >= 0 for r in radii), 'negative proof radius')
    support = dot(list(map(abs, coefficients)), radii)
    terms = sum((abs(c)*(r-x if c >= 0 else r+x)
                 for c, x, r in zip(coefficients, variables, radii)), Poly())
    require(terms.equals(support-dot(coefficients, variables)), 'box support identity failed')
    return support, terms
