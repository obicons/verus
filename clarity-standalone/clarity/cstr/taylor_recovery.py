"""Reactor recovery check with only first-order Taylor predictions.

The recovery set is a union of ellipsoids along the steady-state curve
(the reactor's analogue of the single
recovery ellipsoid of the pendulum, motor and buck). Ellipsoid i:

    z'W_i z <= 1,   z = (C - C0_i, T - T0_i, p - U0_i),

with p the previous coolant (the 5 K slew makes it a state). Backup coolant
u = U0_i + K_i.z. Prediction of the end of a hold: the first-order Taylor step
x + h f(x, u), with remainder (h^2/2) x'' bounded over an a-priori enclosure of
the hold; the previous coolant becomes u. Checked in exact rationals (the
reaction rate k0*exp(-Ea/T) enclosed by Arb at 256 bits) at construction:
- W_i positive definite; the backup within the coolant range and within the
  slew of p on the whole ellipsoid (exact support functions);
- contraction of the linear part F_i of the Taylor map: F'WF <= (1 - GAMMA)W;
  on each box its exact decrease z'(W - F'WF)z is bounded below (convexity);
- the nonlinear part of the Taylor map (reaction-rate curvature) and the Taylor
  remainder, on boxes covering the ellipsoid: the backup's predicted end plus
  its remainder is inside the ellipsoid;
- concentration and temperature within their SysML limits at every time of the
  backup's hold (first-order Taylor with remainder, per box);
- the SysML start, and the state after the SysML reset hold, inside the union.
Ellipsoid data: the region file clarity/taylor_lookup/inputs/reactor-recovery-region.json,
written by the synthesis case-b/tables/synth_reactor_recovery.py (settings in the design
file section recovery).
"""
from fastq import Q
from functools import lru_cache
from pathlib import Path
import itertools, json, math
from flint import arb, fmpq, ctx
from clarity.taylor_lookup import recovery_region

from clarity.methods import only as _only
_MODEL = _only('exp-inverse')   # the model whose SysML properties choose this method (clarity.methods)

DATA = recovery_region.path(_MODEL)
# the W-norm margin to the region's boundary (Rounding-margins.json). The exact box cover starts
# from the ellipsoid's bounding box and halves failing boxes until a box side reaches the binary64
# resolution of its coordinates (no depth or starting count is given).
ETA = Q(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['endpoint_margin'])   # Rounding-margins.json


def q(v): return Q(str(v))
def dot(x, y): return sum((a*b for a, b in zip(x, y)), Q(0))
def mv(a, x): return tuple(dot(r, x) for r in a)


def sqrt_upper(x):
    if x < 0: raise ValueError('negative square root')
    if x == 0: return Q(0)
    f = Q.from_float(math.sqrt(float(x)))
    while f*f < x: f = Q.from_float(math.nextafter(float(f), math.inf))
    return f


def det3(a):
    return (a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])
            - a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
            + a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]))


def positive_definite(a):
    n = len(a)
    if any(a[i][j] != a[j][i] for i in range(n) for j in range(n)): return False
    return a[0][0] > 0 and a[0][0]*a[1][1]-a[0][1]*a[1][0] > 0 and det3(a) > 0


def inverse3(a):
    d = det3(a)
    c = [[(a[(j+1) % 3][(i+1) % 3]*a[(j+2) % 3][(i+2) % 3]-a[(j+1) % 3][(i+2) % 3]*a[(j+2) % 3][(i+1) % 3])/d
          for j in range(3)] for i in range(3)]
    return tuple(tuple(r) for r in c)


def sup(c, Qm): return sqrt_upper(dot(c, mv(Qm, c)))   # max |c.z| over z'Wz <= 1


# Interval arithmetic on exact rational pairs (lo, hi).
def iadd(*xs): return (sum((x[0] for x in xs), Q(0)), sum((x[1] for x in xs), Q(0)))
def imul(x, y):
    p = (x[0]*y[0], x[0]*y[1], x[1]*y[0], x[1]*y[1]); return (min(p), max(p))
def iscale(c, x): return (c*x[0], c*x[1]) if c >= 0 else (c*x[1], c*x[0])
def ipt(v): return (v, v)


def source_system(model):
    """Exact balances, rate constants, hold, limits and start from the SysML."""
    from clarity.cstr.verification import affine_balance, reaction
    base, columns = affine_balance(model)
    lim = model.exact_limits
    k0, ea = reaction(model)
    return dict(
        base=tuple(map(q, base)),
        cols=tuple(tuple(map(q, c)) for c in columns),          # (C, T, coolant, r) columns
        k0=k0, ea=ea,
        h=q(model.hq),
        C=(q(lim.state[0][0]), q(lim.state[0][1])),
        T=(q(lim.state[1][0]), q(lim.state[1][1])),
        U=(q(lim.input[0]), q(lim.input[1])),
        slew=q(lim.slew),
        start=(q(model.exact_initial.state[0]), q(model.exact_initial.state[1])),
        start_coolant=q(model.exact_initial.input))


class Rate:
    """Exact enclosures of k(T) = k0*exp(-Ea/T) (Arb, 256 bits), cached."""
    def __init__(self, k0, ea):
        self.k0, self.ea, self.cache = k0, ea, {}

    def at(self, t):
        v = self.cache.get(t)
        if v is None:
            old = ctx.prec; ctx.prec = 256
            try:
                e = arb(fmpq(int(self.k0.numerator), int(self.k0.denominator))) * \
                    (-arb(fmpq(int(self.ea.numerator), int(self.ea.denominator)))/arb(fmpq(int(t.numerator), int(t.denominator)))).exp()
                v = (Q(str(e.lower().fmpq())), Q(str(e.upper().fmpq())))
            finally:
                ctx.prec = old
            self.cache[t] = v
        return v

    def over(self, t):   # k over [t0, t1] (increasing in T)
        return (self.at(t[0])[0], self.at(t[1])[1])


def f_interval(s, rate, C, T, u):
    """The balances (per second) over boxes C, T, u."""
    r = imul(rate.over(T), C)
    return tuple(iadd(ipt(s['base'][i]), iscale(s['cols'][0][i], C), iscale(s['cols'][1][i], T),
                      iscale(s['cols'][2][i], u), iscale(s['cols'][3][i], r)) for i in range(2))


def dk_over(s, rate, T):
    """k'(T) = k(T)*Ea/T^2 over T = [t0, t1] (T > 0)."""
    return imul(rate.over(T), (s['ea']/(T[1]*T[1]), s['ea']/(T[0]*T[0])))


def hold_enclosure(s, rate, C, T, u):
    """A-priori enclosure of the state over the whole hold: X with
    x0 + [0, h] f(X, u) inside X (Picard-Lindelof; clarity.enclosure.picard, the least inflated
    width from Rounding-margins.json; the temperature stays positive)."""
    from clarity.enclosure import picard
    width = Q(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['recovery_minimum_width'])
    f = lambda X: f_interval(s, rate, X[0], X[1], u)
    X = picard((C, T), f, s['h'], width, lambda X: X[1][0] > 0)
    return X, f(X)


def acceleration(s, rate, X, u):
    """x'' = J(x) f(x, u) over the enclosure X (u held)."""
    C, T = X
    F = f_interval(s, rate, C, T, u)
    k = rate.over(T); dk = dk_over(s, rate, T)
    cols = s['cols']
    out = []
    for i in range(2):
        dC = iadd(ipt(cols[0][i]), iscale(cols[3][i], k))
        dT = iadd(ipt(cols[1][i]), iscale(cols[3][i], imul(dk, C)))
        out.append(iadd(imul(dC, F[0]), imul(dT, F[1])))
    return tuple(out)


class Ellipse:
    def __init__(self, s, rate, row, gamma):
        self.s, self.rate, self.gamma = s, rate, gamma
        self.x0 = (q(row['C0']), q(row['T0'])); self.U0 = q(row['U0'])
        self.W = tuple(tuple(map(q, r)) for r in row['W']); self.K = tuple(map(q, row['K']))
        h, cols = s['h'], s['cols']
        # Rational linearization of r = k(T) C at the centre (any values are
        # sound: the difference is the enclosed nonlinear part rho).
        C0, T0 = map(float, self.x0)
        kf = float(s['k0'])*math.exp(-float(s['ea'])/T0)
        self.r0 = Q.from_float(kf*C0); self.g = (Q.from_float(kf), Q.from_float(kf*float(s['ea'])/T0**2*C0))
        # end_z = c + F z + v rho
        lin = lambda i: (cols[0][i]+cols[3][i]*self.g[0], cols[1][i]+cols[3][i]*self.g[1])
        Fx = []
        for i in range(2):
            a = lin(i)
            row_ = [Q(1 if i == 0 else 0)+h*a[0], Q(1 if i == 1 else 0)+h*a[1], Q(0)]
            row_ = [row_[j]+h*cols[2][i]*self.K[j] for j in range(3)]
            Fx.append(tuple(row_))
        self.F = (Fx[0], Fx[1], self.K)
        self.c = tuple(h*(s['base'][i]+cols[0][i]*self.x0[0]+cols[1][i]*self.x0[1]+cols[2][i]*self.U0+cols[3][i]*self.r0)
                       for i in range(2))+(Q(0),)
        self.v = (h*cols[3][0], h*cols[3][1], Q(0))
        self.Qm = inverse3(self.W)
        self.ext = tuple(sqrt_upper(self.Qm[i][i]) for i in range(3))
        self.sqrtW = tuple(sqrt_upper(self.W[i][i]) for i in range(3))

    def z(self, x, p): return (q(x[0])-self.x0[0], q(x[1])-self.x0[1], q(p)-self.U0)
    def value(self, z): return dot(z, mv(self.W, z))
    def backup(self, x, p): return self.U0+dot(self.K, self.z(x, p))

    def global_checks(self):
        s, W, Qm, K = self.s, self.W, self.Qm, self.K
        if not positive_definite(W): raise ValueError('W not positive definite')
        du = sup(K, Qm)
        if not (s['U'][0] <= self.U0-du and self.U0+du <= s['U'][1]): raise ValueError('backup leaves the coolant range')
        dslew = sup(tuple(K[j]-(1 if j == 2 else 0) for j in range(3)), Qm)
        if dslew > s['slew']: raise ValueError('backup exceeds the slew limit')
        F = self.F
        FtWF = tuple(tuple(sum(F[a][i]*W[a][b]*F[b][j] for a in range(3) for b in range(3)) for j in range(3)) for i in range(3))
        slack = tuple(tuple((1-self.gamma)*W[i][j]-FtWF[i][j] for j in range(3)) for i in range(3))
        if not positive_definite(slack): raise ValueError('linear Taylor-map contraction failed')
        # Decrease form D = W - F'WF (>= GAMMA W, checked above), used per box.
        self.D = tuple(tuple(W[i][j]-FtWF[i][j] for j in range(3)) for i in range(3))
        return dict(coolant_offset_bound=float(du), slew_bound=float(dslew))

    def _frame(self):
        """Ellipsoid coordinates: z = L y, L a rational approximation of the
        Cholesky factor of W^-1, so the ellipsoid is y'Gy <= 1 with G = L'WL
        (exact, close to I). Boxes are taken in y."""
        if hasattr(self, 'L'): return
        import numpy as np
        Lf = np.linalg.cholesky(np.array([[float(v) for v in r] for r in self.Qm]))
        L = tuple(tuple(Q.from_float(float(Lf[i][j])) for j in range(3)) for i in range(3))
        Lt = tuple(tuple(L[j][i] for j in range(3)) for i in range(3))
        mm = lambda a, b: tuple(tuple(sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)) for i in range(3))
        self.L, self.G, self.DL = L, mm(Lt, mm(self.W, L)), mm(Lt, mm(self.D, L))
        self.KL = tuple(sum(self.K[k]*L[k][j] for k in range(3)) for j in range(3))
        Gi = inverse3(self.G)
        self.ey = tuple(sqrt_upper(Gi[j][j]) for j in range(3))

    @staticmethod
    def _quad(M, box):
        """Bounds of a convex y'My (M >= 0) over a box: corner maximum (exact),
        tangent-plane minimum at the centre (convexity), at least 0."""
        val = lambda y: dot(y, mv(M, y))
        hi = max(val(c) for c in itertools.product(*box))
        m = tuple((b[0]+b[1])/2 for b in box)
        g = tuple(2*v for v in mv(M, m))
        lo = val(m)+sum((min(g[j]*(box[j][0]-m[j]), g[j]*(box[j][1]-m[j])) for j in range(3)), Q(0))
        return max(Q(0), lo), hi

    @staticmethod
    def _lin(c, box):
        """Exact range of c.y over a box."""
        return (sum((min(c[j]*box[j][0], c[j]*box[j][1]) for j in range(3)), Q(0)),
                sum((max(c[j]*box[j][0], c[j]*box[j][1]) for j in range(3)), Q(0)))

    def box_ok(self, ybox):
        """True when every z = L y, y in the box, with z'Wz <= 1 satisfies the
        end condition and the whole-hold safety condition."""
        s, rate, L = self.s, self.rate, self.L
        vlo, vhi = self._quad(self.G, ybox)
        if vlo > 1: return True
        ym = tuple((b[0]+b[1])/2 for b in ybox)
        zm = mv(L, ym)
        dy = tuple((b[0]-m, b[1]-m) for b, m in zip(ybox, ym))
        dz = tuple(self._lin(L[j], dy) for j in range(3))                 # z - zm ranges
        zr = tuple((m+d[0], m+d[1]) for m, d in zip(zm, dz))
        C = (self.x0[0]+zr[0][0], self.x0[0]+zr[0][1]); T = (self.x0[1]+zr[1][0], self.x0[1]+zr[1][1])
        if T[0] <= 0: return False
        ur = self._lin(self.KL, ybox); u = (self.U0+ur[0], self.U0+ur[1])
        # Nonlinear part rho = k(T) C - r0 - g.(zC, zT), centred form over the box.
        Cm, Tm = self.x0[0]+zm[0], self.x0[1]+zm[1]
        rho_m = iadd(iscale(Cm, rate.at(Tm)), ipt(-self.r0-self.g[0]*zm[0]-self.g[1]*zm[1]))
        k = rate.over(T); dk = dk_over(s, rate, T)
        dC = iadd(k, ipt(-self.g[0])); dT = iadd(imul(dk, C), ipt(-self.g[1]))
        rho = iadd(rho_m, imul(dC, dz[0]), imul(dT, dz[1]))
        # Taylor remainder over the hold.
        X, _ = hold_enclosure(s, rate, C, T, u)
        acc = acceleration(s, rate, X, u)
        h2 = s['h']*s['h']/2
        R = tuple(iscale(h2, a) for a in acc)
        # ||R||_W over the remainder box: the convex maximum is at a corner.
        rnorm = sqrt_upper(max(self.value((a, b, Q(0))) for a in R[0] for b in R[1]))
        # End: (Fz + w)'W(Fz + w) = z'Wz - z'Dz + 2 w'WFz + w'Ww, w = c + v rho;
        # convex in rho, so the two ends of rho bound it.
        W, F = self.W, self.F
        dlo = self._quad(self.DL, ybox)[0]
        base = min(Q(1), vhi)-dlo
        worst = Q(0)
        for r in rho:
            w = tuple(ci+vi*r for ci, vi in zip(self.c, self.v))
            Ww = mv(W, w)
            g = tuple(2*sum(F[a][j]*Ww[a] for a in range(3)) for j in range(3))
            gy = tuple(sum(g[k]*L[k][j] for k in range(3)) for j in range(3))
            worst = max(worst, base+self._lin(gy, ybox)[1]+dot(w, Ww))
        if sqrt_upper(worst)+rnorm > 1-ETA: return False
        # Whole-hold safety: x(t) in x + [0, h] f(x, u) + [0, h^2/2] x''.
        Fb = f_interval(s, rate, C, T, u)
        for i, (lim, xb) in enumerate(((s['C'], C), (s['T'], T))):
            lo = xb[0]+min(Q(0), s['h']*Fb[i][0])+min(Q(0), R[i][0])
            hi = xb[1]+max(Q(0), s['h']*Fb[i][1])+max(Q(0), R[i][1])
            if not (lim[0] <= lo and hi <= lim[1]): return False
        return True

    def cover(self, n=None, resolution=None):
        """Check y-boxes covering the bounding box of y'Gy <= 1, bisecting
        failures down to the binary64 resolution (a search passes resolution: it then stops where every
        side is that fraction of the bounding box). Returns (boxes checked, deepest level)."""
        n = 1 if n is None else n   # the bounding box itself
        self._frame(); e = self.ey
        stack = [(tuple((-e[j]+2*e[j]*Q(c[j], n), -e[j]+2*e[j]*Q(c[j]+1, n)) for j in range(3)), 0)
                 for c in itertools.product(range(n), repeat=3)]
        checked = deepest = 0
        while stack:
            box, depth = stack.pop()
            checked += 1
            if self.box_ok(box): deepest = max(deepest, depth); continue
            centre = tuple(((b[0]+b[1])/2,)*2 for b in box)   # the box's centre as a point
            if not self.box_ok(centre):
                raise ValueError('recovery box check failed at the point y %s (the check fails there, so no refinement passes)' % [float(b[0]) for b in centre])
            if resolution is not None and all(b[1]-b[0] <= resolution*2*e[j] for j, b in enumerate(box)):
                # a search's refusal (recovery_synthesis): the box is at the search's resolution
                raise ValueError('recovery box check not closed at the search resolution (depth %d)' % depth)
            if all(b[1]-b[0] <= math.ulp(max(abs(float(b[0])), abs(float(b[1])), 2**-1022)) for b in box):
                raise ValueError('recovery box check failed at the binary64 resolution (depth %d): y %s' % (depth, [tuple(map(float, b)) for b in box]))
            j = max(range(3), key=lambda i: box[i][1]-box[i][0])
            m = (box[j][0]+box[j][1])/2
            for half in ((box[j][0], m), (m, box[j][1])):
                stack.append((tuple(half if i == j else box[i] for i in range(3)), depth+1))
        return checked, deepest


def taylor_end_point(s, rate, x, u):
    """End of a hold from the point x with coolant u: x + h f(x, u) + remainder box."""
    C, T = ipt(q(x[0])), ipt(q(x[1])); U = ipt(q(u))
    X, _ = hold_enclosure(s, rate, C, T, U)
    acc = acceleration(s, rate, X, U)
    F = f_interval(s, rate, C, T, U)
    h2 = s['h']*s['h']/2
    return tuple((xb[0]+s['h']*fb[0]+h2*a[0], xb[1]+s['h']*fb[1]+h2*a[1]) for xb, fb, a in zip((C, T), F, acc))


def box_inside(ell, box, p):
    """z'Wz <= 1 on the whole box (with previous coolant p): the convex
    maximum is at a corner."""
    z = tuple((b[0]-x0, b[1]-x0) for b, x0 in zip(box, ell.x0))+(ipt(q(p)-ell.U0),)
    return max(ell.value(c) for c in itertools.product(*z)) <= 1


@lru_cache(maxsize=2)
def _certify(model_hash, text):
    from clarity.cstr.model import ReactorModel
    model = ReactorModel()
    if model.source_hash != model_hash: raise ValueError('model changed')
    data = recovery_region.check_header(json.loads(text), _MODEL, 'the reactor recovery region')
    s = source_system(model); rate = Rate(s['k0'], s['ea'])
    gamma = q(data['gamma'])
    ells, reports = [], []
    for row in data['ellipses']:
        e = Ellipse(s, rate, row, gamma)
        rep = e.global_checks()
        rep['boxes'], rep['depth'] = e.cover()
        rep.update(centre=[row['C0'], row['T0'], row['U0']], extent=[float(v) for v in e.ext])
        ells.append(e); reports.append(rep)
    # The SysML start and the state after the reset hold (coolant start_coolant)
    # must be inside the union, with previous coolant start_coolant.
    start = tuple(ipt(v) for v in s['start'])
    if not any(box_inside(e, start, s['start_coolant']) for e in ells): raise ValueError('SysML start outside the recovery union')
    after = taylor_end_point(s, rate, s['start'], s['start_coolant'])
    if not any(box_inside(e, after, s['start_coolant']) for e in ells): raise ValueError('state after the reset hold outside the recovery union')
    return ells, dict(checked=True, gamma=str(gamma), ellipses=reports,
                      prediction='first-order Taylor step x + h f(x, u); remainder (h^2/2) x\'\' over a Picard enclosure of the hold')


class ReactorTaylorRecovery:
    def __init__(self, model, path=DATA):
        text = Path(path).read_text()
        self.ellipses, self.report = _certify(model.source_hash, text)
