"""Motor recovery check with only first-order Taylor predictions.

Region z'Wz <= 1 in (speed, current) with backup voltage u = Kz. Prediction of
the end of a hold: the first-order Taylor step on PIECES equal pieces of the
hold; its remainder is bounded through the exact rate at the decision,
|Az + Bu| (taylor_rate.plan). Checked in exact rationals at construction:
- W positive definite; the backup within the supply on the whole region;
- contraction of the Taylor map under the backup, M + NK, with GAMMA;
- the backup's predicted end plus its remainder inside the region;
- the backup's current within the limit at every time of the hold;
- every SysML start and target steady state (the #ScenarioConstraint speed and
  target ranges; steady states from the SysML rates) inside the region (the range
  ends and zero; the region is convex).
At runtime a voltage is admitted only if the predicted end plus its own
remainder is inside. W, K, GAMMA and PIECES are read from the region file
clarity/taylor_lookup/inputs/motor-recovery-region.json on first use (region()), written by the synthesis
case-b/tables/synth_motor_taylor.py (settings in the design file section
recovery; GAMMA half the synthesis contraction).
"""
from fastq import Q
from functools import lru_cache
from typing import NamedTuple
import math
from clarity.taylor_lookup.taylor_rate import plan
from clarity.taylor_lookup.recovery_region import load as _load_region


from clarity.methods import only as _only
_MODEL = _only('centred')   # the model whose SysML properties choose this method (clarity.methods)

class Region(NamedTuple):
    W: object
    K: object
    GAMMA: object
    PIECES: object


_REGION = None


def region():
    """The recorded region, read from its file on first use (its builder imports this module
    before the file exists)."""
    global _REGION
    if _REGION is None:
        r = _load_region(_MODEL)
        _REGION = Region(tuple(tuple(Q(v) for v in row) for row in r['W']), tuple(map(Q, r['K'])), Q(r['gamma']), int(r['pieces']))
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


class MotorTaylorRecovery:
    def __init__(self, model):
        W, K, GAMMA, PIECES = region()
        self.model = model
        A = tuple(tuple(Q(v) for v in r) for r in model.Aq); B = tuple(Q(r) for r in model.Bq)
        self.A, self.B, self.h = A, B, Q(model.hq)
        self.V, self.I = Q(str(model.V)), Q(str(model.I))
        self.report = _certify(A, B, self.h, self.V, self.I, starts(model))
        p = _plan(A, B, self.h, PIECES)
        # Stored on a 1e-20 grid for speed: the exact Taylor map M, N is rounded
        # to nearest and the rounding difference |M - M~||z| + |N - N~||u| is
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

    def _left(self, z, u):
        rate = tuple(abs(v) for v in (dot(self.A[i], z)+self.B[i]*u for i in range(2)))
        rem = tuple(a+b+n*abs(u) for a, b, n in zip(mv(self.R, rate), mv(self.dM, tuple(map(abs, z))), self.dN))
        return 1-ETA-self.native-dot(self.sqrtW, rem)

    def interval(self, z):
        """Voltages whose predicted end plus remainder is inside (any |u| <= V
        for the remainder: |Az + Bu| is convex in u, so its maximum is at +-V)."""
        W, K, GAMMA, PIECES = region()
        if value(z) > 1: raise ValueError('state outside the motor recovery region')
        left = min(self._left(z, self.V), self._left(z, -self.V))
        if left <= 0: raise ArithmeticError('Taylor remainder fills the region')
        m = mv(self.M, z); a = value(self.N); b = 2*dot(self.N, mv(W, m)); c = value(m)-left*left
        disc = b*b-4*a*c
        if a <= 0 or disc < 0: raise ArithmeticError('empty motor recovery interval')
        root = Q.from_float(math.sqrt(float(disc)))
        while root*root > disc: root = Q.from_float(math.nextafter(float(root), -math.inf))
        return max(-self.V, (-b-root)/(2*a)), min(self.V, (-b+root)/(2*a))

    def accepts(self, z, u):
        if value(z) > 1 or abs(u) > self.V: return False
        left = self._left(z, u)
        if left <= 0: return False
        end = tuple(x+n*u for x, n in zip(mv(self.M, z), self.N))
        return value(end) <= left*left

    def backup(self, z):
        W, K, GAMMA, PIECES = region()
        return dot(K, z)


def steady(model, speed):
    """The steady state at a speed (the first state), from the SysML rates: the first rate is zero
    (the input does not enter it: A00 x0 + A01 x1 = 0)."""
    A, B = model.Aq, model.Bq
    if B[0] != 0 or A[0][1] == 0: raise ValueError('the first rate must read the second state and not the input')
    return (Q(speed), -A[0][0]*Q(speed)/A[0][1])


def starts(model):
    """The SysML start states (the #ScenarioConstraint range of the first state, the second at its
    declared value) and the target steady states (the reference range times the speed scale) and zero."""
    from env import _extract_scenario_bounds
    first, second = model.source.state_keys
    speed = _extract_scenario_bounds(model.parser)[first]
    x1 = Q(model.source.initial(second))
    scale, ref = Q(model.exact_parameters.speed_scale), model.exact_reference
    return ((Q(repr(speed['lower'])), x1), (Q(repr(speed['upper'])), x1),
            *(steady(model, v) for v in (Q(0), Q(ref.low)*scale, Q(ref.high)*scale)))


@lru_cache(maxsize=4)
def _plan(A, B, h, pieces):
    p = plan([list(r) for r in A], list(B), h, pieces, Q(1), Q(0), lambda a: [list(r) for r in inverse2(a)])
    to = lambda m: tuple(tuple(r) for r in m)
    return dict(M=to(p['M']), N=tuple(p['N']), R=to(p['R']), pieces=p['pieces'], d=p['d'], S=to(p['S']))


@lru_cache(maxsize=4)
def _certify(A, B, h, V, Ilim, starts):
    W, K, GAMMA, PIECES = region()
    return certify(W, K, GAMMA, PIECES, A, B, h, V, Ilim, starts)


def certify(W, K, GAMMA, PIECES, A, B, h, V, Ilim, starts):
    """The exact acceptance of a recovery region (W, K, GAMMA, PIECES): raises ValueError when a
    condition fails, else the report. The recorded region's (_certify) and each synthesis
    candidate's (case-b/tables/synth_motor_taylor.py)."""
    value = lambda z: dot(z, mv(W, z))
    if not positive_definite(W): raise ValueError('motor recovery W is not positive definite')
    Qm = inverse2(W)
    if sup(K, Qm) >= V: raise ValueError('motor backup exceeds the supply')
    p = _plan(A, B, h, PIECES); M, N, R, d, S = p['M'], p['N'], p['R'], p['d'], p['S']
    F = tuple(tuple(M[i][j]+N[i]*K[j] for j in range(2)) for i in range(2))
    FtWF = tuple(tuple(sum(F[a][i]*W[a][b]*F[b][j] for a in range(2) for b in range(2)) for j in range(2)) for i in range(2))
    slack = tuple(tuple((1-GAMMA)*W[i][j]-FtWF[i][j] for j in range(2)) for i in range(2))
    if not positive_definite(slack): raise ValueError('motor Taylor recovery contraction failed')
    C = tuple(tuple(A[i][j]+B[i]*K[j] for j in range(2)) for i in range(2))     # x'(0) = (A + BK)z
    rate0 = tuple(sup(C[l], Qm) for l in range(2))
    zmax = tuple(sqrt_upper(Qm[i][i]) for i in range(2))
    sqrtW = tuple(sqrt_upper(W[i][i]) for i in range(2))
    native = dot(sqrtW, tuple(NATIVE_RELATIVE*(dot(tuple(map(abs, M[i])), zmax)+abs(N[i])*V)+Q(1, 10**300) for i in range(2)))
    backup_rem = dot(sqrtW, mv(R, rate0))
    if sqrt_upper(1-GAMMA)+backup_rem+native > 1-ETA: raise ValueError('motor backup end plus remainder leaves the region')
    # Backup current at every time of the hold, first-order Taylor per piece.
    absA = tuple(tuple(abs(v) for v in r) for r in A)
    Phi = ((Q(1), Q(0)), (Q(0), Q(1))); peak = Q(0)
    for pc in p['pieces']:
        e = mv(tuple(map(tuple, pc['R'])), rate0); rate_j = mv(tuple(map(tuple, pc['rate'])), rate0)
        APhi = tuple(tuple(sum(A[i][l]*Phi[l][j] for l in range(2))+B[i]*K[j] for j in range(2)) for i in range(2))
        lin0 = Phi[1]; lin1 = tuple(Phi[1][j]+d*APhi[1][j] for j in range(2))
        err = e[1]+d*dot(absA[1], e)
        rem = d*d/2*dot(absA[1], rate_j)
        peak = max(peak, max(sup(lin0, Qm), sup(lin1, Qm))+err+rem)
        Phi = tuple(tuple(sum(S[i][l]*Phi[l][j] for l in range(2))+d*B[i]*K[j] for j in range(2)) for i in range(2))
    if peak >= Ilim: raise ValueError('motor backup current guard failed')
    for s in starts:
        if value(s) > 1: raise ValueError('SysML start outside the motor recovery region')
    return dict(checked=True, pieces=PIECES, gamma=str(GAMMA), coordinate_bounds=[float(v) for v in zmax],
                backup_voltage_bound=float(sup(K, Qm)), backup_current_peak=float(peak),
                backup_taylor_remainder_W_norm_bound=float(backup_rem), native_budget=str(_grid_up(native)),
                prediction='first-order Taylor step on equal pieces of the hold; remainders through |Az + Bu|')
