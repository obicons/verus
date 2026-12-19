"""Source-bound, exactly checked invariant ellipsoid for the pendulum shield.

Four sensors. The one-hold prediction is the first-order
Taylor step on PIECES pieces of the hold, each with its (d^2/2)M remainder;
no matrix exponential. Every check includes the remainder.

The decimal W and K are synthesis proposals, not trusted solver results. Every
instance uses a cached exact-rational check of the two transition contractions,
bounded backup, roundoff budget, and full-hold angle margin. No online rollout.

W, K, GAMMA and PIECES are read from the region file
clarity/taylor_lookup/inputs/pendulum-recovery-region.json
(clarity/taylor_lookup/recovery_region.py) on first use (region()): the region's builder imports
this module before the file exists. Synthesis provenance (four
sensors, case-b/tables/synth_region_vertex.py, settings in the design
file section recovery): the ellipsoid passing these same checks (contraction
with GAMMA, backup voltage inside the SysML limit, whole-hold capture angle)
that admits every SysML start centre after the startup hold, with the largest
margin, ties by the largest volume.
Synthesized with contraction 2*GAMMA so the rounded W keeps the exact check.
Round W, K to ten decimal places.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from functools import lru_cache
import hashlib
import json
import math
from typing import NamedTuple

from clarity.taylor_lookup.recovery_region import load as _load_region


from clarity.methods import only as _only
_MODEL = _only('free-coordinate')   # the model whose SysML properties choose this method (clarity.methods)

class Region(NamedTuple):
    W: tuple
    K: tuple
    GAMMA: object     # half the synthesis contraction (rounding margin)
    PIECES: int       # first-order Taylor step on PIECES equal pieces of the hold


_REGION = None


def region():
    """The recorded region, read from its file on first use."""
    global _REGION
    if _REGION is None:
        r = _load_region(_MODEL)
        _REGION = Region(tuple(tuple(Q(v) for v in row) for row in r['W']), tuple(map(Q, r['K'])), Q(r['gamma']), int(r['pieces']))
    return _REGION


def __getattr__(name):
    """W, K, GAMMA and PIECES as module attributes (from clarity.pendulum.recoverability import W)."""
    if name in Region._fields:
        return getattr(region(), name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


# design file (section recovery): the W-norm margin to the region's boundary, the backup input's
# rounding allowance, and the relative rounding assumed of the native endpoint map
ETA = Q(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['endpoint_margin'])
BACKUP_ROUNDING = Q(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['backup_rounding'])
NATIVE_RELATIVE = Q(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['native_relative_error'])


def dot(x, y):
    return sum((a*b for a, b in zip(x, y)), Q(0))


def mv(a, x):
    return tuple(dot(row, x) for row in a)


def transpose(a):
    return tuple(zip(*a))


def mm(a, b):
    return tuple(tuple(dot(row, col) for col in transpose(b)) for row in a)


def add(a, b):
    return tuple(tuple(x+y for x, y in zip(ar, br)) for ar, br in zip(a, b))


def scale(a, c):
    return tuple(tuple(c*x for x in row) for row in a)


def eye(n):
    return tuple(tuple(Q(i == j) for j in range(n)) for i in range(n))


def positive_definite(a):
    """Exact LDL^T test; no floating-point eigenvalue acceptance."""
    if a != transpose(a):
        return False
    r = [list(row) for row in a]
    for j in range(len(r)):
        pivot = r[j][j]
        if pivot <= 0:
            return False
        for i in range(j+1, len(r)):
            for k in range(j+1, len(r)):
                r[i][k] -= r[i][j]*r[j][k]/pivot
    return True


def sqrt_bounds(x):
    if x < 0:
        raise ValueError("negative square root")
    f = math.sqrt(float(x))
    low = high = Q.from_float(f)
    while low*low > x:
        f = math.nextafter(float(low), -math.inf)
        low = Q.from_float(f)
    while high*high < x:
        f = math.nextafter(float(high), math.inf)
        high = Q.from_float(f)
    return low, high


def norm_bound(x, W=None):
    # Triangle inequality in the W norm (default the recorded region's), using positive diagonal entries.
    W = region().W if W is None else W
    return sum(sqrt_bounds(W[i][i])[1]*abs(x[i]) for i in range(3))


def value(z):
    return dot(z, mv(region().W, z))


def inverse(a):
    n = len(a)
    r = [list(row)+list(eye(n)[i]) for i, row in enumerate(a)]
    for j in range(n):
        pivot = r[j][j]
        r[j] = [x/pivot for x in r[j]]
        for i in range(n):
            if i != j:
                c = r[i][j]
                r[i] = [x-c*y for x, y in zip(r[i], r[j])]
    return tuple(tuple(row[n:]) for row in r)


def _matpow(a, k):
    r = eye(3)
    for _ in range(k):
        r = mm(r, a)
    return r


@lru_cache(maxsize=8)
def taylor_maps(A, B, h, pieces=None):
    """First-order Taylor step z + d(Az + Bu) on `pieces` pieces (default PIECES; d = h/pieces):
    map S^k, input sum_j S^j dB; carry = sum_j (I + d|A|)^j for the remainders."""
    pieces = region().PIECES if pieces is None else pieces
    d = h/pieces
    S = tuple(tuple(Q(i == j)+d*A[i][j] for j in range(3)) for i in range(3))
    T = tuple(tuple(Q(i == j)+d*abs(A[i][j]) for j in range(3)) for i in range(3))
    M, N = eye(3), (Q(0),)*3
    carry, power = [[Q(0)]*3 for _ in range(3)], eye(3)
    for _ in range(pieces):
        N = tuple(sum(S[i][k]*N[k] for k in range(3))+d*B[i] for i in range(3))
        M = mm(S, M)
        carry = [[carry[i][j]+power[i][j] for j in range(3)] for i in range(3)]
        power = mm(power, T)
    # Stored on a 1e-20 grid (the exact rationals grow very long): M, N rounded
    # to nearest with the difference returned for the remainder; carry rounded up.
    g = Q(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['storage_grid'])   # Rounding-margins.json
    near = lambda x: Q(round(x/g))*g
    up = lambda x: -((-x)//g)*g
    Mr = tuple(tuple(near(v) for v in r) for r in M); Nr = tuple(near(v) for v in N)
    dM = tuple(tuple(up(abs(a-b)) for a, b in zip(ra, rb)) for ra, rb in zip(M, Mr))
    dN = tuple(up(abs(a-b)) for a, b in zip(N, Nr))
    return Mr, Nr, tuple(tuple(up(v) for v in r) for r in carry), d, dM, dN


def taylor_remainder(A, B, h, tube, z_abs, u_abs):
    """Componentwise bound on |true endpoint - Taylor-predicted endpoint| from a
    state with |z| <= z_abs under a held |u| <= u_abs: on each piece
    (d^2/2) max|z''|, max|z''| <= |A|(|A|(z_abs + r) + |B| u_abs), r the source
    tube displacement over the hold; carried through later pieces by I + d|A|."""
    _, _, carry, d, dM, dN = taylor_maps(A, B, h)
    absA = tuple(tuple(abs(v) for v in row) for row in A)
    field = tuple(dot(row, z_abs)+abs(b)*u_abs for row, b in zip(absA, B))
    r = mv(tube, tuple(h*v for v in field))
    speed = tuple(dot(row, tuple(z+x for z, x in zip(z_abs, r)))+abs(b)*u_abs for row, b in zip(absA, B))
    local = tuple(d*d/2*v for v in mv(absA, speed))
    rounding = tuple(x+n*u_abs for x, n in zip(mv(dM, z_abs), dN))
    return tuple(a+b for a, b in zip(mv(carry, local), rounding))


@lru_cache(maxsize=8)
def certified_data(A, B, h, cap, voltage, epsilon, tube):
    """Check the recorded W, K against the source (certify)."""
    return certify(*region(), A, B, h, cap, voltage, epsilon, tube)


def certify(W, K, GAMMA, PIECES, A, B, h, cap, voltage, epsilon, tube):
    """Check a region (W, K, GAMMA, PIECES) against the source with only the first-order Taylor
    prediction on PIECES pieces of the hold, remainders included: raises ValueError when a
    condition fails. The recorded region's (certified_data) and each synthesis candidate's
    (case-b/tables/synth_region_vertex.py)."""
    if not positive_definite(W):
        raise ValueError("recovery W is not positive definite")
    inv = inverse(W)
    zmax = tuple(sqrt_bounds(inv[i][i])[1] for i in range(3))
    umax = sqrt_bounds(dot(K, mv(inv, K)))[1]
    if umax+BACKUP_ROUNDING >= voltage:
        raise ValueError("recovery backup exceeds actuator range")
    M, N, carry, d, dM, dN = taylor_maps(A, B, h, PIECES)
    absA = tuple(tuple(abs(v) for v in row) for row in A)
    # Backup u = Kz: the remainder is linear in |z|, <= D|z|, D = carry (d^2/2)
    # |A|(|A|(I + R) + |B||K|), R = tube h (|A| + |B||K|) (the hold displacement).
    BK = tuple(tuple(abs(B[i])*abs(K[j]) for j in range(3)) for i in range(3))
    R = mm(tube, scale(add(absA, BK), h))
    inner = add(mm(absA, add(eye(3), R)), BK)
    D = add(mm(carry, scale(mm(absA, inner), d*d/2)),
            add(dM, tuple(tuple(dN[i]*abs(K[j]) for j in range(3)) for i in range(3))))   # + map rounding
    backup_remainder = sum(sqrt_bounds(W[i][i])[1]*v for i, v in enumerate(mv(D, zmax)))
    unit = Q(1, 2**53)
    native_error = tuple(NATIVE_RELATIVE*(dot(tuple(map(abs, M[i])), zmax)+abs(N[i])*voltage)+Q(1, 10**300) for i in range(3))
    native_eta = norm_bound(native_error, W)
    F = tuple(tuple(M[i][j]-N[i]*K[j] for j in range(3)) for i in range(3))
    slack = add(scale(W, 1-GAMMA), scale(mm(transpose(F), mm(W, F)), -1))
    if not positive_definite(slack):
        raise ValueError("first-order Taylor recovery contraction failed")
    witness_peak = sqrt_bounds(1-GAMMA)[1]+backup_remainder+native_eta+norm_bound(N, W)*BACKUP_ROUNDING
    if witness_peak > 1-ETA:
        raise ValueError("backup endpoint plus Taylor remainder leaves the region")
    if unit*umax+Q(1, 10**300) > BACKUP_ROUNDING:
        raise ValueError("rounded backup voltage budget failed")
    # Whole-hold angle, first-order Taylor over the hold: |angle(s)| <= |angle|
    # + s|rate| + (s^2/2) max|pendulum acceleration|, any |u| <= V.
    field = tuple(dot(row, zmax)+abs(b)*voltage for row, b in zip(absA, B))
    r = mv(tube, tuple(h*v for v in field))
    speed = tuple(dot(row, tuple(z+x for z, x in zip(zmax, r)))+abs(b)*voltage for row, b in zip(absA, B))
    angle_peak = zmax[0]+h*zmax[2]+h*h/2*speed[2]+epsilon
    if angle_peak >= cap:
        raise ValueError("recovery region does not pass the first-order Taylor whole-hold angle guard")
    payload = {"W": [[str(v) for v in row] for row in W], "backup_gain": list(map(str, K)),
               "gamma": str(GAMMA), "pieces": PIECES, "A": [[str(v) for v in row] for row in A],
               "B": list(map(str, B)), "h": str(h),
               "prediction": "first-order Taylor step on equal pieces of the hold, (d^2/2)M remainder per piece",
               "taylor_map": [[str(v) for v in row] for row in M], "taylor_input": list(map(str, N)),
               "epsilon": str(epsilon)}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    report = {"checked": True, "arithmetic": "exact rational LDL and inequalities",
              "sha256": digest, "certificate": payload,
              "coordinate_bounds": list(map(float, zmax)),
              "backup_voltage_bound": float(umax+BACKUP_ROUNDING),
              "full_hold_angle_bound_radians": float(angle_peak),
              "backup_taylor_remainder_W_norm_bound": float(backup_remainder),
              "native_roundoff_W_norm_bound": float(native_eta),
              "native_budget": str(native_eta),
              "checked_contractions": ["first_order_taylor_pieces"],
              "scope": "in-region recursive feasibility; first-order Taylor prediction with exact remainder bounds"}
    return M, N, native_eta, zmax, report


class RecoveryCertificate:
    def __init__(self, shield):
        self.M, self.N, self.native, self.bounds, self.report = certified_data(
            shield.A, shield.B, shield.h, shield.limit, shield.voltage,
            shield.epsilon, shield.P)
        self.source = (shield.A, shield.B, shield.h, shield.P)
        self.voltage = shield.voltage
        self.maps = ((self.M, self.N),)
        self.a = tuple(value(d) for _, d in self.maps)
        self.threshold = (1-ETA)**2          # with zero remainder (reporting)

    def endpoint_threshold(self, z, u_abs):
        """(1 - ETA - native - |Taylor remainder|_W)^2 for state z, |u| <= u_abs."""
        A, B, h, tube = self.source
        rem = taylor_remainder(A, B, h, tube, tuple(abs(v) for v in z), u_abs)
        left = 1-ETA-self.native-norm_bound(rem)
        if left <= 0:
            raise ArithmeticError("Taylor remainder fills the region at this state")
        return left*left

    def interval(self, z):
        if value(z) > 1:
            raise ValueError("state is outside certified recoverability region")
        threshold = self.endpoint_threshold(z, self.voltage)   # any admissible |u|
        bounds = []
        for (T, d), a in zip(self.maps, self.a):
            m = mv(T, z)
            b, c = 2*dot(d, mv(region().W, m)), value(m)-threshold
            discriminant = b*b-4*a*c
            if a <= 0 or discriminant < 0:
                raise ArithmeticError("certified in-region action interval is empty")
            root = sqrt_bounds(discriminant)[0]  # lower sqrt gives inward roots
            bounds.append(((-b-root)/(2*a), (-b+root)/(2*a)))
        return max(v[0] for v in bounds), min(v[1] for v in bounds)

    def score(self, z, u):
        threshold = self.endpoint_threshold(z, abs(u))
        return max(value(tuple(v+d_i*u for v, d_i in zip(mv(T, z), d)))/threshold
                   for T, d in self.maps)

    def backup(self, z):
        # Designed with u = -K.z (the contraction map is M - NK).
        return -dot(region().K, z)


def _lo(x):
    return math.nextafter(x, -math.inf)


def _hi(x):
    return math.nextafter(x, math.inf)


def _enclose(q):
    f = float(q)
    exact_f = Q.from_float(f)
    return (f if exact_f <= q else _lo(f), f if exact_f >= q else _hi(f))


def _imul(a, b):
    p = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    return _lo(min(p)), _hi(max(p))


def _iadd(terms):
    return _lo(math.fsum(x[0] for x in terms)), _hi(math.fsum(x[1] for x in terms))


def _quadratic_upper(Wf, m):
    return _iadd([_imul(_imul(m[i], Wf[i][j]), m[j]) for i in range(3) for j in range(3)])[1]
