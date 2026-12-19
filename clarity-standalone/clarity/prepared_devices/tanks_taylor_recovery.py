"""Tanks recovery check with only first-order Taylor predictions, the
tanks analogue of clarity/cstr/taylor_recovery.py (a union of ellipsoids
along the steady-state curve, proven the same way).

Ellipsoid i: z'W z <= 1, z = (L1 - x0_1, L2 - x0_2), around x0, a rational near the steady
state of the centre voltage U0 from the SysML rates (the constant term h f(x0, U0) is enclosed
exactly, so x0 need not be exact). Backup u = U0 + K.z (no slew in the
SysML amplifier). Prediction of the end of a hold: x + h f(x, u), with
remainder (h^2/2) x'' over a Picard enclosure. Checked in exact rationals (Arb
for sqrt and pi, clarity/prepared_devices/tanks_plant.py):
- W positive definite; the backup within the SysML pump range on the whole ellipsoid;
- contraction of the linear part F of the Taylor map: F'WF <= (1 - GAMMA) W;
- on boxes covering the ellipsoid (ellipsoid coordinates): for every point of
  the box inside the ellipsoid, the end plus remainder is inside, using the
  exact decrease z'(W - F'WF)z and the sqrt curvature
  rho_i(L) = sqrt(L) - sqrt(x0_i) - (L - x0_i)/(2 sqrt(x0_i)) <= 0 (concave), enclosed per box;
- both levels within their SysML safety bounds over the whole hold;
- the SysML start and the state after the SysML reset hold (its declared input) inside the union.
Data: the region file clarity/taylor_lookup/inputs/tanks-recovery-region.json, written by
the synthesis case-b/tables/synth_tanks_recovery.py (settings in the design file section recovery).
"""
from fastq import Q
from functools import lru_cache
from pathlib import Path
import itertools, json, math
from clarity.prepared_devices.tanks_plant import TanksPlant, imul, iadd, ineg
from clarity.taylor_lookup import recovery_region

from clarity.methods import only as _only
_MODEL = _only('concave')   # the model whose SysML properties choose this method (clarity.methods)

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


def pd2(a): return a[0][1] == a[1][0] and a[0][0] > 0 and a[0][0]*a[1][1]-a[0][1]*a[1][0] > 0
def inv2(a):
    d = a[0][0]*a[1][1]-a[0][1]*a[1][0]; return ((a[1][1]/d, -a[0][1]/d), (-a[1][0]/d, a[0][0]/d))


class Ellipse:
    def __init__(self, P, row, gamma):
        self.P, self.gamma = P, gamma
        self.x0 = tuple(q(v) for v in row['x0']); self.U0 = q(row['U0'])
        self.W = tuple(tuple(map(q, r)) for r in row['W']); self.K = tuple(map(q, row['K']))
        h = P.h
        self.s0 = tuple(P.sqrt(v) for v in self.x0)              # sqrt(x0_i) enclosures
        self.g0 = tuple(Q.from_float(1/(2*math.sqrt(float(v)))) for v in self.x0)   # rational slopes of the linear part
        fa, fb1, fc, fb2 = (Q.from_float(float((x[0]+x[1])/2)) for x in (P.a, P.b1, P.c, P.b2))
        self.mid = (fa, fb1, fc, fb2)
        # linear part of x + h f(x, U0 + K z) around (x0, U0), with the midpoint constants
        J = ((-fb1*self.g0[0], Q(0)), (fc*self.g0[0], -fb2*self.g0[1]))
        self.F = tuple(tuple((1 if i == j else 0)+h*(J[i][j]+(fa if i == 0 else 0)*self.K[j]) for j in range(2)) for i in range(2))
        self.Qm = inv2(self.W); self.ext = tuple(sqrt_upper(self.Qm[i][i]) for i in range(2))

    def z(self, x): return (q(x[0])-self.x0[0], q(x[1])-self.x0[1])
    def value(self, z): return dot(z, mv(self.W, z))
    def backup(self, x): return self.U0+dot(self.K, self.z(x))

    def global_checks(self):
        P, W, F = self.P, self.W, self.F
        if not pd2(W): raise ValueError('W not positive definite')
        du = sqrt_upper(dot(self.K, mv(self.Qm, self.K)))
        if not (P.U[0] <= self.U0-du and self.U0+du <= P.U[1]): raise ValueError('backup leaves the SysML input range')
        FtWF = tuple(tuple(sum(F[a][i]*W[a][b]*F[b][j] for a in range(2) for b in range(2)) for j in range(2)) for i in range(2))
        slack = tuple(tuple((1-self.gamma)*W[i][j]-FtWF[i][j] for j in range(2)) for i in range(2))
        if not pd2(slack): raise ValueError('linear Taylor-map contraction failed')
        self.D = tuple(tuple(W[i][j]-FtWF[i][j] for j in range(2)) for i in range(2))
        import numpy as np
        Lf = np.linalg.cholesky(np.array([[float(v) for v in r] for r in self.Qm]))
        self.L = tuple(tuple(Q.from_float(float(Lf[i][j])) for j in range(2)) for i in range(2))
        Lt = ((self.L[0][0], self.L[1][0]), (self.L[0][1], self.L[1][1]))
        mm = lambda a, b: tuple(tuple(sum(a[i][k]*b[k][j] for k in range(2)) for j in range(2)) for i in range(2))
        self.G = mm(Lt, mm(W, self.L)); self.DL = mm(Lt, mm(self.D, self.L))
        self.KL = tuple(sum(self.K[k]*self.L[k][j] for k in range(2)) for j in range(2))
        Gi = inv2(self.G); self.ey = tuple(sqrt_upper(Gi[j][j]) for j in range(2))
        return dict(backup_offset_bound=float(du))

    @staticmethod
    def _quad(M, box):
        val = lambda y: dot(y, mv(M, y))
        hi = max(val(c) for c in itertools.product(*box))
        m = tuple((b[0]+b[1])/2 for b in box); g = tuple(2*v for v in mv(M, m))
        lo = val(m)+sum((min(g[j]*(box[j][0]-m[j]), g[j]*(box[j][1]-m[j])) for j in range(2)), Q(0))
        return max(Q(0), lo), hi

    @staticmethod
    def _lin(c, box):
        return (sum((min(c[j]*box[j][0], c[j]*box[j][1]) for j in range(2)), Q(0)), sum((max(c[j]*box[j][0], c[j]*box[j][1]) for j in range(2)), Q(0)))

    def rho(self, X, i):
        """Range of rho_i(L) = sqrt(L) - sqrt(x0_i) - (L - x0_i) g0_i over [X0, X1] (concave: the
        extremes are at the ends, plus the maximum point where 1/(2 sqrt L) = g0_i)."""
        P = self.P; cand = [X[0], X[1]]; g0, L0, s0 = self.g0[i], self.x0[i], self.s0[i]
        Lstar = Q(1)/(4*g0*g0)
        if X[0] < Lstar < X[1]: cand.append(Lstar)
        vals = []
        for L in cand:
            s = P.sqrt(L); lin = (L-L0)*g0
            vals.append((s[0]-s0[1]-lin, s[1]-s0[0]-lin))
        lo = min(v[0] for v in vals[:2])                          # concave: minimum at an end
        hi = max(v[1] for v in vals)                              # maximum at an end or at L*
        return (lo, hi)

    def box_ok(self, ybox):
        P, L = self.P, self.L
        vlo, vhi = self._quad(self.G, ybox)
        if vlo > 1: return True
        ym = tuple((b[0]+b[1])/2 for b in ybox); zm = mv(L, ym)
        zr = tuple((zm[j]+self._lin(L[j], tuple((b[0]-m, b[1]-m) for b, m in zip(ybox, ym)))[0],
                    zm[j]+self._lin(L[j], tuple((b[0]-m, b[1]-m) for b, m in zip(ybox, ym)))[1]) for j in range(2))
        X1 = (self.x0[0]+zr[0][0], self.x0[0]+zr[0][1]); X2 = (self.x0[1]+zr[1][0], self.x0[1]+zr[1][1])
        if X1[0] <= 0 or X2[0] <= 0: return False
        ur = self._lin(self.KL, ybox); u = (self.U0+ur[0], self.U0+ur[1])
        h = P.h; fa, fb1, fc, fb2 = self.mid
        # end - x0 = F z + h (c + w) + R, from sqrt(L_i) = sqrt(x0_i) + g0_i z_i + rho_i:
        #   c = (fa U0 - fb1 sqrt(x0_1), fc sqrt(x0_1) - fb2 sqrt(x0_2)) (midpoint constants),
        #   w1 = (a - fa) u - (b1 - fb1) S1 - b1 rho1,  w2 = (c - fc) S1 - (b2 - fb2) S2 + c rho1 - b2 rho2,
        #   S_i = sqrt(x0_i) + g0_i z_i; every term an interval over the box.
        r1, r2 = self.rho(X1, 0), self.rho(X2, 1); s0 = self.s0; g0 = self.g0
        S1 = iadd(s0[0], imul((g0[0], g0[0]), (zr[0][0], zr[0][1]))); S2 = iadd(s0[1], imul((g0[1], g0[1]), (zr[1][0], zr[1][1])))
        da, db1, dc, db2 = (iadd(x, (-m, -m)) for x, m in ((P.a, fa), (P.b1, fb1), (P.c, fc), (P.b2, fb2)))
        w1 = iadd(imul(da, u), ineg(imul(db1, S1)), ineg(imul(P.b1, r1)))
        w2 = iadd(imul(dc, S1), ineg(imul(db2, S2)), imul(P.c, r1), ineg(imul(P.b2, r2)))
        # constant: h f at the centre with midpoint constants and exact sqrt(x0_i) (as intervals)
        c1 = iadd(imul((fa, fa), (self.U0, self.U0)), ineg(imul((fb1, fb1), s0[0])))
        c2 = iadd(imul((fc, fc), s0[0]), ineg(imul((fb2, fb2), s0[1])))
        W1 = iadd(c1, w1); W2 = iadd(c2, w2)                                       # end - (x0 + F z) = h (W1, W2)
        # remainder
        rem = P.piece_remainder_h(X1, X2, u)
        Wm, F = self.W, self.F
        dlo = self._quad(self.DL, ybox)[0]; base = min(Q(1), vhi)-dlo
        worst = Q(0)
        for a_ in (h*W1[0], h*W1[1]):
            for b_ in (h*W2[0], h*W2[1]):
                w = (a_, b_); Ww = mv(Wm, w)
                g = tuple(2*sum(F[aa][j]*Ww[aa] for aa in range(2)) for j in range(2))
                gy = tuple(sum(g[k]*L[k][j] for k in range(2)) for j in range(2))
                worst = max(worst, base+self._lin(gy, ybox)[1]+dot(w, Ww))
        rnorm = sqrt_upper(max(self.value((a, b)) for a in (-rem[0], rem[0]) for b in (-rem[1], rem[1])))
        if sqrt_upper(worst)+rnorm > 1-ETA: return False
        # whole-hold safety: x(t) in x + [0, h] f + [0, h^2/2] x''
        Fb = P.f_box(X1, X2, u)
        for i, (lim, xb) in enumerate(((P.L[0], X1), (P.L[1], X2))):
            lo = xb[0]+min(Q(0), h*Fb[i][0])-rem[i]; hi = xb[1]+max(Q(0), h*Fb[i][1])+rem[i]
            if not (lim[0] <= lo and hi <= lim[1]): return False
        return True

    def cover(self, n=None, resolution=None):
        n = 1 if n is None else n   # the bounding box itself
        e = self.ey
        stack = [(tuple((-e[j]+2*e[j]*Q(c[j], n), -e[j]+2*e[j]*Q(c[j]+1, n)) for j in range(2)), 0) for c in itertools.product(range(n), repeat=2)]
        checked = deepest = 0
        while stack:
            box, depth = stack.pop(); checked += 1
            if self.box_ok(box): deepest = max(deepest, depth); continue
            centre = tuple(((b[0]+b[1])/2,)*2 for b in box)   # the box's centre as a point
            if not self.box_ok(centre):
                raise ValueError('recovery box check failed at the point y %s (the check fails there, so no refinement passes)' % [float(b[0]) for b in centre])
            if resolution is not None and all(b[1]-b[0] <= resolution*2*e[j] for j, b in enumerate(box)):
                # a search's refusal (recovery_synthesis): the box is at the search's resolution
                raise ValueError('recovery box check not closed at the search resolution (depth %d)' % depth)
            if all(b[1]-b[0] <= math.ulp(max(abs(float(b[0])), abs(float(b[1])), 2**-1022)) for b in box):
                raise ValueError('recovery box check failed at the binary64 resolution (depth %d): y %s' % (depth, [tuple(map(float, b)) for b in box]))
            j = max(range(2), key=lambda i: box[i][1]-box[i][0]); m = (box[j][0]+box[j][1])/2
            for half in ((box[j][0], m), (m, box[j][1])): stack.append((tuple(half if i == j else box[i] for i in range(2)), depth+1))
        return checked, deepest


def end_box_point(P, x, u):
    """End of one hold from the point x with voltage u: x + h f(x, u) +- remainder."""
    X1, X2 = (q(x[0]), q(x[0])), (q(x[1]), q(x[1])); U = (q(u), q(u))
    F = P.f_box(X1, X2, U); rem = P.piece_remainder_h(X1, X2, U)
    return tuple((xb[0]+P.h*Fi[0]-r, xb[1]+P.h*Fi[1]+r) for xb, Fi, r in zip((X1, X2), F, rem))


@lru_cache(maxsize=2)
def _certify(model_hash, text):
    from clarity.prepared_devices.models import DeviceModel
    m = DeviceModel(_MODEL)
    if m.source_hash != model_hash: raise ValueError('model changed')
    P = TanksPlant(m); data = recovery_region.check_header(json.loads(text), _MODEL, 'the tanks recovery region'); gamma = q(data['gamma'])
    ells, reps = [], []
    for row in data['ellipses']:
        e = Ellipse(P, row, gamma); r = e.global_checks(); r['boxes'], r['depth'] = e.cover()
        r.update(centre=[*row['x0'], row['U0']], extent=[float(v) for v in e.ext]); ells.append(e); reps.append(r)
    start = P.start
    if not any(e.value(e.z(start)) <= 1 for e in ells): raise ValueError('SysML start outside the recovery union')
    after = end_box_point(P, start, q(m.source.initial(m.source.executed_input_key)))   # the SysML reset hold's input
    if not any(max(e.value((a-e.x0[0], b-e.x0[1])) for a in after[0] for b in after[1]) <= 1 for e in ells): raise ValueError('state after the reset hold outside the union')
    return ells, dict(checked=True, gamma=str(gamma), ellipses=reps)


class TanksTaylorRecovery:
    def __init__(self, model, path=DATA):
        self.ellipses, self.report = _certify(model.source_hash, Path(path).read_text())
