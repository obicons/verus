"""Buck recovery check with only first-order Taylor predictions.

Region z'Wz <= 1, z = x - X0 in (inductor current, capacitor voltage), around
X0, the equilibrium of the centre duty U0 (A X0 + B U0 = 0, from the SysML rates).
Backup duty u = U0 + K.z. Prediction of the end of a hold: the first-order
Taylor step on PIECES equal pieces of the hold; its remainder is bounded
through the exact rate at the decision, |Az + B(u - U0)| (taylor_rate.plan).
Checked in exact rationals at construction:
- W positive definite; the backup duty within the SysML duty range on the whole region;
- contraction of the Taylor map under the backup, M + NK, with GAMMA;
- the backup's predicted end plus its remainder inside the region;
- the backup's current and voltage within their SysML safety bounds at every
  time of the hold (first-order Taylor on each piece);
- every SysML start group (the corners of each box) inside the region.
At runtime a duty is admitted only if the predicted end plus its own remainder
is inside. W, K, GAMMA, U0 (centre_duty) and PIECES are read from the region
file clarity/taylor_lookup/inputs/buck-recovery-region.json on first use (region()), written by the
synthesis case-b/tables/synth_buck_taylor.py (settings in the design file
section recovery; GAMMA half the synthesis contraction).
"""
from fastq import Q
from functools import lru_cache
from typing import NamedTuple
import itertools, math
from clarity.taylor_lookup.taylor_rate import plan
from clarity.taylor_lookup.recovery_region import load as _load_region


from clarity.methods import only as _only
_MODEL = _only('offset')   # the model whose SysML properties choose this method (clarity.methods)

class Region(NamedTuple):
    W: object
    K: object
    GAMMA: object
    PIECES: object
    U0: object


_REGION = None


def region():
    """The recorded region, read from its file on first use (its builder imports this module
    before the file exists)."""
    global _REGION
    if _REGION is None:
        r = _load_region(_MODEL)
        _REGION = Region(tuple(tuple(Q(v) for v in row) for row in r['W']), tuple(map(Q, r['K'])), Q(r['gamma']), int(r['pieces']), Q(r['centre_duty']))
    return _REGION


def __getattr__(name):
    """The region's values as module attributes (from this module import W)."""
    if name in Region._fields:
        return getattr(region(), name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


# design file (section recovery): the W-norm margin to the region's boundary and the relative
# rounding assumed of the native endpoint map
ETA = Q(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['endpoint_margin'])


def _grid_up(x):
    """x rounded up onto the storage grid (Rounding-margins.json): the stored budget is the one the
    readers use (they round it up onto the same grid), its exact rational may be too long to store."""
    g = Q(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['storage_grid'])
    return -((-x)//g)*g

NATIVE_RELATIVE = Q(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['native_relative_error'])


def dot(x, y): return sum((a*b for a, b in zip(x, y)), Q(0))
def mv(a, x): return tuple(dot(r, x) for r in a)
def value(z): return dot(z, mv(region().W, z))


def sqrt_upper(x):
    if x < 0: raise ValueError('negative square root')
    f = Q.from_float(math.sqrt(float(x)))
    while f*f < x: f = Q.from_float(math.nextafter(float(f), math.inf))
    return f


def positive_definite(a):
    if any(a[i][j] != a[j][i] for i in range(2) for j in range(2)): return False
    return a[0][0] > 0 and a[0][0]*a[1][1]-a[0][1]*a[1][0] > 0


def inverse2(a):
    det = a[0][0]*a[1][1]-a[0][1]*a[1][0]
    return ((a[1][1]/det, -a[0][1]/det), (-a[1][0]/det, a[0][0]/det))


def sup(c, Qm):   # an upper bound of max |c.z| over the region
    return sqrt_upper(dot(c, mv(Qm, c)))


def source_system(model):
    """Exact A, B and the hold from the SysML rates (UniformModel.affine_hold), X0 the
    equilibrium of the centre duty U0 (A X0 + B U0 + offset = 0, solved exactly), and the
    limits and start groups from the SysML values."""
    W, K, GAMMA, PIECES, U0 = region()
    offset, A, B = model.source.affine_hold()
    A = tuple(tuple(Q(v) for v in r) for r in A); B = tuple(Q(v) for v in B); offset = tuple(Q(v) for v in offset)
    det = A[0][0]*A[1][1]-A[0][1]*A[1][0]
    if det == 0: raise ValueError('the SysML rates have no unique equilibrium')
    rhs = tuple(-(offset[i]+B[i]*U0) for i in range(2))
    X0 = ((A[1][1]*rhs[0]-A[0][1]*rhs[1])/det, (A[0][0]*rhs[1]-A[1][0]*rhs[0])/det)
    if any(dot(A[i], X0)+B[i]*U0+offset[i] != 0 for i in range(2)): raise ValueError('X0 is not the U0 equilibrium')
    if any(offset): raise ValueError('the Taylor recovery plan needs rates without a constant term')
    # From the SysML (clarity.facts): the input range, and the two states' safety bounds (the first
    # symmetric, |x_1| < I; the second [Vlo, Vhi]).
    from clarity.facts import facts
    f = facts(model.source.path); b = [f['bounds'][k] for k in f['states']]
    lo, hi = (Q(x) for x in f['input_range'])
    if Q(b[0]['low']) != -Q(b[0]['high']): raise ValueError('the first state needs a symmetric SysML bound')
    I = Q(b[0]['high'])
    Vlo, Vhi = Q(b[1]['low']), Q(b[1]['high'])
    groups = tuple(tuple((Q(str(a)), Q(str(b))) for a, b in g) for g in (model.start_groups or ()))
    return A, B, Q(str(model.dt)), X0, (lo, hi), I, (Vlo, Vhi), groups


class BuckTaylorRecovery:
    """All methods take the plant state x and the duty u (table coordinates)."""
    def __init__(self, model):
        W, K, GAMMA, PIECES, U0 = region()
        self.model = model
        A, B, h, X0, duty, I, volts, groups = source_system(model)
        self.A, self.B, self.h, self.X0, self.duty, self.I, self.volts = A, B, h, X0, duty, I, volts
        self.report = _certify(A, B, h, X0, duty, I, volts, groups)
        p = _plan(A, B, h)
        # Stored on a 1e-20 grid for speed: the exact Taylor map M, N is rounded
        # to nearest and the rounding difference |M - M~||z| + |N - N~||w| is
        # added to every remainder; R and the native budget are rounded up.
        g = Q(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['storage_grid'])   # Rounding-margins.json
        near = lambda x: Q(round(x/g))*g
        up = lambda x: -((-x)//g)*g
        self.M = tuple(tuple(near(v) for v in r) for r in p['M']); self.N = tuple(near(v) for v in p['N'])
        self.dM = tuple(tuple(up(abs(a-b)) for a, b in zip(ra, rb)) for ra, rb in zip(p['M'], self.M))
        self.dN = tuple(up(abs(a-b)) for a, b in zip(p['N'], self.N))
        self.R = tuple(tuple(up(v) for v in r) for r in p['R'])
        self.native = up(Q(self.report['native_budget']))
        self.sqrtW = tuple(up(sqrt_upper(W[i][i])) for i in range(2))
        self.Wg = W

    def z(self, x): return tuple(Q(a)-b for a, b in zip(x, self.X0))

    def _left(self, x, u):
        W, K, GAMMA, PIECES, U0 = region()
        z = self.z(x); w = Q(u)-U0
        rate = tuple(abs(v) for v in (dot(self.A[i], z)+self.B[i]*w for i in range(2)))
        rem = tuple(a+b+n*abs(w) for a, b, n in zip(mv(self.R, rate), mv(self.dM, tuple(map(abs, z))), self.dN))
        return 1-ETA-self.native-dot(self.sqrtW, rem)

    def end(self, x, u):
        W, K, GAMMA, PIECES, U0 = region()
        z = self.z(x); w = Q(u)-U0
        return tuple(a+n*w for a, n in zip(mv(self.M, z), self.N))

    def accepts(self, x, u):
        if value(self.z(x)) > 1 or not self.duty[0] <= Q(u) <= self.duty[1]: return False
        left = self._left(x, u)
        if left <= 0: return False
        return value(self.end(x, u)) <= left*left

    def backup(self, x):
        W, K, GAMMA, PIECES, U0 = region()
        return U0+dot(K, self.z(x))


@lru_cache(maxsize=4)
def _plan(A, B, h):
    W, K, GAMMA, PIECES, U0 = region()
    p = plan([list(r) for r in A], list(B), h, PIECES, Q(1), Q(0), lambda a: [list(r) for r in inverse2(a)])
    to = lambda m: tuple(tuple(r) for r in m)
    return dict(M=to(p['M']), N=tuple(p['N']), R=to(p['R']), pieces=p['pieces'], d=p['d'], S=to(p['S']))


@lru_cache(maxsize=4)
def _certify(A, B, h, X0, duty, Ilim, volts, groups):
    W, K, GAMMA, PIECES, U0 = region()
    if not positive_definite(W): raise ValueError('buck recovery W is not positive definite')
    Qm = inverse2(W)
    wmax = sup(K, Qm)
    if not (duty[0] <= U0-wmax and U0+wmax <= duty[1]): raise ValueError('buck backup duty leaves the SysML duty range')
    p = _plan(A, B, h); M, N, R, d, S = p['M'], p['N'], p['R'], p['d'], p['S']
    F = tuple(tuple(M[i][j]+N[i]*K[j] for j in range(2)) for i in range(2))
    FtWF = tuple(tuple(sum(F[a][i]*W[a][b]*F[b][j] for a in range(2) for b in range(2)) for j in range(2)) for i in range(2))
    slack = tuple(tuple((1-GAMMA)*W[i][j]-FtWF[i][j] for j in range(2)) for i in range(2))
    if not positive_definite(slack): raise ValueError('buck Taylor recovery contraction failed')
    C = tuple(tuple(A[i][j]+B[i]*K[j] for j in range(2)) for i in range(2))     # z'(0) = (A + BK)z
    rate0 = tuple(sup(C[l], Qm) for l in range(2))
    zmax = tuple(sqrt_upper(Qm[i][i]) for i in range(2))
    sqrtW = tuple(sqrt_upper(W[i][i]) for i in range(2))
    native = dot(sqrtW, tuple(NATIVE_RELATIVE*(dot(tuple(map(abs, M[i])), tuple(z+abs(x) for z, x in zip(zmax, X0)))+abs(N[i])*(max(abs(duty[0]), abs(duty[1]))+abs(U0)))+Q(1, 10**300) for i in range(2)))
    backup_rem = dot(sqrtW, mv(R, rate0))
    if sqrt_upper(1-GAMMA)+backup_rem+native > 1-ETA: raise ValueError('buck backup end plus remainder leaves the region')
    # Backup current and voltage at every time of the hold, first-order Taylor per piece.
    absA = tuple(tuple(abs(v) for v in r) for r in A)
    Phi = ((Q(1), Q(0)), (Q(0), Q(1))); peak = [Q(0), Q(0)]
    for pc in p['pieces']:
        e = mv(tuple(map(tuple, pc['R'])), rate0); rate_j = mv(tuple(map(tuple, pc['rate'])), rate0)
        APhi = tuple(tuple(sum(A[i][l]*Phi[l][j] for l in range(2))+B[i]*K[j] for j in range(2)) for i in range(2))
        for c in range(2):
            lin0 = Phi[c]; lin1 = tuple(Phi[c][j]+d*APhi[c][j] for j in range(2))
            err = e[c]+d*dot(absA[c], e)
            rem = d*d/2*dot(absA[c], rate_j)
            peak[c] = max(peak[c], max(sup(lin0, Qm), sup(lin1, Qm))+err+rem)
        Phi = tuple(tuple(sum(S[i][l]*Phi[l][j] for l in range(2))+d*B[i]*K[j] for j in range(2)) for i in range(2))
    if not (-Ilim < X0[0]-peak[0] and X0[0]+peak[0] < Ilim): raise ValueError('buck backup current guard failed')
    if not (volts[0] <= X0[1]-peak[1] and X0[1]+peak[1] <= volts[1]): raise ValueError('buck backup voltage guard failed')
    if not groups: raise ValueError('no SysML start groups')
    reach = max(value(tuple(a-b for a, b in zip(corner, X0))) for g in groups for corner in itertools.product(*g))
    if reach > 1: raise ValueError('a SysML start group leaves the buck recovery region')
    return dict(checked=True, pieces=PIECES, gamma=str(GAMMA), centre=[str(v) for v in X0], centre_duty=str(U0),
                coordinate_bounds=[float(v) for v in zmax], backup_duty_offset_bound=float(wmax),
                backup_current_peak=float(abs(X0[0])+peak[0]), backup_voltage_range=[float(X0[1]-peak[1]), float(X0[1]+peak[1])],
                backup_taylor_remainder_W_norm_bound=float(backup_rem), native_budget=str(_grid_up(native)),
                start_groups_region_value=float(reach),
                prediction='first-order Taylor step on equal pieces of the hold; remainders through |Az + Bw|')
