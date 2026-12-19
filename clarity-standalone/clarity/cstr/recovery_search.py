"""The reactor recovery box cover in binary64, for the region synthesis's search only.

The same box test and cover as the exact checker (clarity/cstr/taylor_recovery.py: Ellipse.box_ok and
Ellipse.cover), step for step, with Python floats in place of exact rationals and Arb enclosures:
k(T) = k0 exp(-Ea/T) by math.exp, no outward rounding. It decides nothing: the synthesis searches
with it (clarity.recovery_synthesis, a proposal like its binary64 LMI solves) and the exact checker
then decides the ellipsoid it proposes; the region file is accepted again by the exact checker
(clarity.taylor_lookup.recovery_region --check). A float box test differs from the exact one only by
rounding, so the two disagree only where the exact check's margin is about the binary64 resolution.
"""
import itertools
import math

from clarity.steady_state import INFLATION, TINY


def _quad(M, box):
    """Bounds of a convex y'My over a box: corner maximum, tangent-plane minimum at the centre."""
    val = lambda y: sum(y[i]*M[i][j]*y[j] for i in range(3) for j in range(3))
    hi = max(val(c) for c in itertools.product(*box))
    m = [(b[0]+b[1])/2 for b in box]
    g = [2*sum(M[i][j]*m[j] for j in range(3)) for i in range(3)]
    lo = val(m)+sum(min(g[j]*(box[j][0]-m[j]), g[j]*(box[j][1]-m[j])) for j in range(3))
    return max(0., lo), hi


def _lin(c, box):
    return (sum(min(c[j]*b[0], c[j]*b[1]) for j, b in enumerate(box)),
            sum(max(c[j]*b[0], c[j]*b[1]) for j, b in enumerate(box)))


def _imul(x, y):
    p = (x[0]*y[0], x[0]*y[1], x[1]*y[0], x[1]*y[1])
    return (min(p), max(p))


def _iscale(c, x):
    return (c*x[0], c*x[1]) if c >= 0 else (c*x[1], c*x[0])


class FloatCover:
    """The binary64 twin of one exact Ellipse (clarity/cstr/taylor_recovery.py) after its global checks."""
    def __init__(self, e):
        e._frame()
        f = float
        F2 = lambda M: [[f(v) for v in r] for r in M]
        s = e.s
        self.h, self.k0, self.ea = f(s['h']), f(s['k0']), f(s['ea'])
        self.base = [f(v) for v in s['base']]; self.cols = F2(s['cols'])
        self.Clim, self.Tlim = [f(v) for v in s['C']], [f(v) for v in s['T']]
        self.W, self.F, self.L, self.G, self.DL = F2(e.W), F2(e.F), F2(e.L), F2(e.G), F2(e.DL)
        self.c, self.v, self.KL = [f(v) for v in e.c], [f(v) for v in e.v], [f(v) for v in e.KL]
        self.x0, self.U0, self.r0, self.g = [f(v) for v in e.x0], f(e.U0), f(e.r0), [f(v) for v in e.g]
        self.ey = [f(v) for v in e.ey]
        from clarity.cstr import taylor_recovery as TR
        from clarity.design import margins
        self.eta = f(TR.ETA); self.width = f(__import__('fastq').Q(margins(TR._MODEL)['recovery_minimum_width']))
        self.inflation, self.tiny = f(INFLATION), f(TINY)

    def k(self, t): return self.k0*math.exp(-self.ea/t)

    def f_box(self, C, T, u):
        kk = (self.k(T[0]), self.k(T[1])); r = _imul(kk, C); b, cols = self.base, self.cols
        out = []
        for i in range(2):
            parts = [(b[i], b[i]), _iscale(cols[0][i], C), _iscale(cols[1][i], T), _iscale(cols[2][i], u), _iscale(cols[3][i], r)]
            out.append((sum(p[0] for p in parts), sum(p[1] for p in parts)))
        return out

    def picard(self, C, T, u):
        X0 = (C, T); X = X0; h = self.h
        while True:
            F = self.f_box(X[0], X[1], u)
            need = [(x0[0]+min(0., h*fi[0]), x0[1]+max(0., h*fi[1])) for x0, fi in zip(X0, F)]
            if all(x[0] <= n[0] and n[1] <= x[1] for x, n in zip(X, need)):
                return X
            r = [max(n[1]-n[0], self.width)/2 for n in need]
            new = tuple((n[0]-self.inflation*ri-self.tiny, n[1]+self.inflation*ri+self.tiny) for n, ri in zip(need, r))
            if new == X or not new[1][0] > 0:
                return None
            X = new

    def box_ok(self, box):
        L, W, F = self.L, self.W, self.F
        vlo, vhi = _quad(self.G, box)
        if vlo > 1: return True
        ym = [(b[0]+b[1])/2 for b in box]
        zm = [sum(L[i][j]*ym[j] for j in range(3)) for i in range(3)]
        dy = [(b[0]-m, b[1]-m) for b, m in zip(box, ym)]
        dz = [_lin(L[j], dy) for j in range(3)]
        zr = [(m+d[0], m+d[1]) for m, d in zip(zm, dz)]
        C = (self.x0[0]+zr[0][0], self.x0[0]+zr[0][1]); T = (self.x0[1]+zr[1][0], self.x0[1]+zr[1][1])
        if T[0] <= 0: return False
        ur = _lin(self.KL, box); u = (self.U0+ur[0], self.U0+ur[1])
        Cm, Tm = self.x0[0]+zm[0], self.x0[1]+zm[1]
        rho_m = Cm*self.k(Tm)-self.r0-self.g[0]*zm[0]-self.g[1]*zm[1]
        kk = (self.k(T[0]), self.k(T[1])); dk = _imul(kk, (self.ea/(T[1]*T[1]), self.ea/(T[0]*T[0])))
        dC = (kk[0]-self.g[0], kk[1]-self.g[0]); dT0 = _imul(dk, C); dT = (dT0[0]-self.g[1], dT0[1]-self.g[1])
        a, b = _imul(dC, dz[0]), _imul(dT, dz[1])
        rho = (rho_m+a[0]+b[0], rho_m+a[1]+b[1])
        X = self.picard(C, T, u)
        if X is None: return False
        Fx = self.f_box(X[0], X[1], u)
        kX = (self.k(X[1][0]), self.k(X[1][1])); dkX = _imul(kX, (self.ea/(X[1][1]**2), self.ea/(X[1][0]**2)))
        h2 = self.h*self.h/2; R = []
        for i in range(2):
            cols = self.cols
            dCi = _iscale(cols[3][i], kX); dCi = (cols[0][i]+dCi[0], cols[0][i]+dCi[1])
            dTi = _iscale(cols[3][i], _imul(dkX, X[0])); dTi = (cols[1][i]+dTi[0], cols[1][i]+dTi[1])
            p, q = _imul(dCi, Fx[0]), _imul(dTi, Fx[1])
            R.append((h2*(p[0]+q[0]), h2*(p[1]+q[1])))
        val2 = lambda a, b: W[0][0]*a*a+2*W[0][1]*a*b+W[1][1]*b*b
        rnorm = math.sqrt(max(val2(a, b) for a in R[0] for b in R[1]))
        dlo = _quad(self.DL, box)[0]
        base = min(1., vhi)-dlo; worst = 0.
        for r in rho:
            w = [ci+vi*r for ci, vi in zip(self.c, self.v)]
            Ww = [sum(W[i][j]*w[j] for j in range(3)) for i in range(3)]
            g = [2*sum(F[a_][j]*Ww[a_] for a_ in range(3)) for j in range(3)]
            gy = [sum(g[k]*L[k][j] for k in range(3)) for j in range(3)]
            worst = max(worst, base+_lin(gy, box)[1]+sum(wi*wwi for wi, wwi in zip(w, Ww)))
        if math.sqrt(max(worst, 0.))+rnorm > 1-self.eta: return False
        Fb = self.f_box(C, T, u)
        for i, (lim, xb) in enumerate(((self.Clim, C), (self.Tlim, T))):
            lo = xb[0]+min(0., self.h*Fb[i][0])+min(0., R[i][0])
            hi = xb[1]+max(0., self.h*Fb[i][1])+max(0., R[i][1])
            if not (lim[0] <= lo and hi <= lim[1]): return False
        return True

    def cover(self, resolution):
        """True when the boxes close, as Ellipse.cover; False where it would refuse (a failing centre
        point, a box at the resolution, or at the binary64 resolution)."""
        e = self.ey
        stack = [(tuple((-e[j], e[j]) for j in range(3)), 0)]
        while stack:
            box, depth = stack.pop()
            if self.box_ok(box): continue
            centre = tuple(((b[0]+b[1])/2,)*2 for b in box)
            if not self.box_ok(centre): return False
            if all(b[1]-b[0] <= resolution*2*e[j] for j, b in enumerate(box)): return False
            if all(b[1]-b[0] <= math.ulp(max(abs(b[0]), abs(b[1]), 2**-1022)) for b in box): return False
            j = max(range(3), key=lambda i: box[i][1]-box[i][0])
            m = (box[j][0]+box[j][1])/2
            for half in ((box[j][0], m), (m, box[j][1])):
                stack.append((tuple(half if i == j else box[i] for i in range(3)), depth+1))
        return True
