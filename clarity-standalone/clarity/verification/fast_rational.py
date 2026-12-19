"""kf_repair.linear_bound in GMP rationals (gmpy2.mpq): the same identities and the same exact
value, with faster arithmetic."""
from clarity.methods import of as _method   # the method detected from the model's SysML (clarity.methods)
from fractions import Fraction
import gmpy2
from gmpy2 import mpq

def _q(v):
    if isinstance(v, str):
        f = Fraction(v); return mpq(f.numerator, f.denominator)
    if isinstance(v, Fraction): return mpq(v.numerator, v.denominator)
    if isinstance(v, float): return mpq(v)
    return mpq(v)

def _mv(a, x): return [sum((v*w for v, w in zip(row, x)), mpq(0)) for row in a]
def _dot(x, y): return sum((v*w for v, w in zip(x, y)), mpq(0))

def _inverse2(s):
    # Any size: exact symmetric LDL positivity, Gauss-Jordan inverse, identity check.
    n = len(s)
    if any(len(row) != n for row in s) or any(s[i][j] != s[j][i] for i in range(n) for j in range(n)):
        raise ValueError('positive definite score required')
    lower = [[mpq(int(i == j)) for j in range(n)] for i in range(n)]; diagonal = []
    for i in range(n):
        d = s[i][i]-sum((lower[i][k]**2*diagonal[k] for k in range(i)), mpq(0))
        if d <= 0: raise ValueError('positive definite score required')
        diagonal.append(d)
        for j in range(i+1, n):
            lower[j][i] = (s[j][i]-sum((lower[j][k]*lower[i][k]*diagonal[k] for k in range(i)), mpq(0)))/d
    aug = [list(row)+[mpq(int(i == j)) for j in range(n)] for i, row in enumerate(s)]
    for i in range(n):
        pivot = aug[i][i]
        if not pivot: raise ValueError('positive definite score required')
        aug[i] = [v/pivot for v in aug[i]]
        for j in range(n):
            if j != i:
                factor = aug[j][i]; aug[j] = [a-factor*b for a, b in zip(aug[j], aug[i])]
    inv = [row[n:] for row in aug]
    for i in range(n):
        for j in range(n):
            if sum((s[i][k]*inv[k][j] for k in range(n)), mpq(0)) != (1 if i == j else 0): raise ValueError('inverse identity failed')
    return inv

def square_identity(s, inv, coefficient, weight):
    if weight <= 0: raise ValueError('positive certificate weight required')
    sc = _mv(s, coefficient)
    shift = [v/(2*weight) for v in sc]
    constant = _dot(coefficient, sc)/(4*weight)
    linear = [-2*weight*v for v in _mv(inv, shift)]
    if linear != [-v for v in coefficient]: raise ValueError('completed-square linear coefficient failed')
    if weight*_dot(shift, _mv(inv, shift)) != constant: raise ValueError('completed-square constant failed')
    return constant

def budget(weights, tau, drift):
    coeff = [mpq(0)]*(len(weights)+1)
    for j, w in enumerate(weights): coeff[j] -= w; coeff[j+1] += w
    expected = [-weights[0]]+[a-b for a, b in zip(weights[:-1], weights[1:])]+[weights[-1]]
    if coeff != expected: raise ValueError('detector telescoping identity failed')
    support = tau*sum((max(mpq(0), v) for v in coeff), mpq(0))
    canonical = tau*(weights[-1]+sum((max(mpq(0), a-b) for a, b in zip(weights[:-1], weights[1:])), mpq(0)))
    if support != canonical: raise ValueError('detector box support failed')
    return drift*sum(weights, mpq(0))+support

def ceilq(v, digits=20):
    scale = 10**digits
    return Fraction(-((-int(v.numerator)*scale)//int(v.denominator)), scale)

def linear_bound(profile, row, initial):
    a, k, s = ([[_q(v) for v in r] for r in profile[name]] for name in ('A', 'K', 'S'))
    inv = _inverse2(s)
    p = [_q(float(v)) for v in row['target']]; h = row['honest']
    weights = [_q(max(float(v), 1e-18)) for v in row['lambda_']]
    nus = [_q(float(v)) for v in row['nu']]; cost = mpq(0)
    w, c, m = ([_q(v) for v in profile[name]] for name in ('w', 'correction', 'measurement'))
    initial = [_q(v) for v in initial]; n = len(p)
    for weight, nu in zip(reversed(weights), reversed(nus)):
        v = [-sum((k[i][j]*p[i] for i in range(n)), mpq(0))-nu*(1 if j == h else 0) for j in range(len(s))]
        cost += square_identity(s, inv, v, weight)
        cost += sum((abs(p[i]+nu*(1 if i == h else 0))*w[i]+abs(p[i])*c[i] for i in range(n)), mpq(0))+abs(nu)*m[h]
        p = [sum((a[i][j]*p[i] for i in range(n)), mpq(0))+nu*a[h][j] for j in range(n)]
    cfg = profile['config']
    cost += sum((abs(v)*r for v, r in zip(p, initial)), mpq(0))+budget(weights, _q(float(cfg['cusum_threshold'])), _q(float(cfg['cusum_drift'])))
    if _method(profile['device']) == 'free-coordinate': cost += w[row['coordinate']]
    return ceilq(cost, 20)
