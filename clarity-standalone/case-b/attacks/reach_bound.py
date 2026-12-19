"""Upper bound on every hidden attack by reachability (2026-11-28; buck, prototype).

The set of every closed-loop state any zero-alarm attack can produce, decision by decision, from one
SysML start, as zonotopes c + G xi (|xi|_inf <= 1) over s = (x0, x1, y0, y1, e0, e1, u_last, u_obs)
(plant, delayed reading, KF estimate, held input, observer input), each with the controller's memory
label (in_band, held). The symbols xi are the attack values (one per decision) and the error terms the
relaxations add; every quantity is kept affine in them, so correlations across decisions are kept
(symbolic propagation, as the zonotope tools of the closed-loop competition, ARCH-COMP AINNCS, do).
Per decision:
  attack     forged reading v = pred_j - (W_jo/W_jj)(y_o - pred_o) + eta, |eta| <= sqrt((tau+b)/W_jj):
             every value the CUSUM allows with g >= 0 (hidden: g <= tau); honest readings are inside,
             so one propagation from decision 0 covers every onset;
  KF         exact linear maps;
  network    the zonotope transformers of DeepZ (Singh et al., NeurIPS 2018): affine layers exact;
             tanh per neuron y = lam x + mu + beta xi', lam = min tanh'(l), tanh'(u) over the neuron's
             pre-activation range [l, u], mu, beta from the end points; the final action tanh alike;
             float32 rounding as a margin;
  shield     the table's bounds over the set C of KF centres: hull H = [C_lo - R, C_hi + R], core
             K = [C_hi - R, C_lo + R]: lo(B(c)) in [lo(K), lo(H)], hi(B(c)) in [hi(H), hi(K)] (table rows
             affine or bilinear per cell: corner values bound every piece; K <= B(c) <= H);
             u = min(hi', max(lo', p)) (lo', hi' folded with the actuator domain) by the DeepZ ReLU
             transformer: max(L, p) = L + relu(p - L), min(H, w) = H - relu(H - w);
  plant      the 32 in-hold maps plus a margin for the time between them (usage), the end-of-hold map;
  memory     split on the controller's band test of the reported voltage;
  completion the states whose reported voltage is in the band end after this hold; the continuing
             ones are cut out (below / above the band).
U = the largest usage over all sets and holds. Float64 with margins: a PROTOTYPE, not a proof.
Usage: python reach_bound.py bound|contain --forged J (+ hidden_attack's setup options)"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import argparse, json, math, time
import numpy as np

import hidden_attack as H

import os
FAST = os.environ.get('RB_FAST', '1') == '1'
STATS = dict(lp=0, leaves=0)
if FAST: import highspy as _hs

D = 8
IX, IY, IE, IUL, IUO = slice(0, 2), slice(2, 4), slice(4, 6), 6, 7


class Zono:
    """c + G xi, |xi|_inf <= 1."""
    def __init__(self, c, G):
        self.c = np.asarray(c, float); self.G = np.asarray(G, float).reshape(len(self.c), -1)

    def hull(self):
        r = np.abs(self.G).sum(1); return self.c-r, self.c+r

    def lin(self, w):
        """(lo, hi) of the linear forms w (rows over the coordinates)."""
        w = np.atleast_2d(w); m = w@self.c; r = np.abs(w@self.G).sum(1); return m-r, m+r

    def cut(self, w, gamma, le=True):
        """A zonotope containing {s in Z: w.s <= gamma} (le) or >= gamma; None if that part is empty.
        Each symbol's range is bounded by the constraint with the others at their full range."""
        w = np.asarray(w, float)
        if not le: w, gamma = -w, -gamma
        a = self.G.T@w; beta = gamma-w@self.c; tot = np.abs(a).sum()
        if -tot > beta: return None
        if tot <= beta: return self
        lo = -np.ones(len(a)); hi = np.ones(len(a))
        for k in np.flatnonzero(a):
            bnd = (beta+tot-abs(a[k]))/a[k]
            if a[k] > 0: hi[k] = min(1., bnd)
            else: lo[k] = max(-1., bnd)
        if np.any(lo > hi): return None
        return Zono(self.c+self.G@((lo+hi)/2), self.G*((hi-lo)/2))

    def reduce(self, order):
        """Girard's reduction: keep the largest generators, box the rest (sound)."""
        n = len(self.c)
        if self.G.shape[1] <= order*n: return self
        norm = np.abs(self.G).sum(0)-np.abs(self.G).max(0); idx = np.argsort(norm)
        k = self.G.shape[1]-(order-1)*n
        small, keep = self.G[:, idx[:k]], self.G[:, idx[k:]]
        return Zono(self.c, np.hstack([keep, np.diag(np.abs(small).sum(1))]))


class CZ(Zono):
    """Constrained zonotope {c + G xi : A xi = b, |xi|_inf <= 1} (Scott et al., Automatica 2016). Closed-form
    bounds ignore the constraints (sound); lp() uses them (exact, HiGHS)."""
    def __init__(self, c, G, A=None, b=None):
        super().__init__(c, G); m = self.G.shape[1]
        self.A = np.zeros((0, m)) if A is None else np.asarray(A, float).reshape(-1, m); self.b = np.zeros(0) if b is None else np.asarray(b, float)

    def with_gens(self, c, G):
        """The same constraints for new coordinates c + G xi (G may have extra, unconstrained columns)."""
        m = G.shape[1]; A = np.hstack([self.A, np.zeros((len(self.A), m-self.A.shape[1]))])
        return CZ(c, G, A, self.b)

    def lp(self, w, sense):
        """max (sense=+1) or min (-1) of w.(c + G xi) over the set; None if empty. The symbols no constraint
        uses are bounded in closed form (exact); the rest by one LP over them only (HiGHS, warm-started on
        this set's model when FAST)."""
        w = np.asarray(w, float); return self.lp_obj(w@self.G, float(w@self.c), sense)

    def lp_obj(self, obj, const, sense):
        """max / min of const + obj.xi over the set's symbols; None if empty."""
        obj = np.asarray(obj, float)
        if not len(self.A):
            return float(const+sense*np.abs(obj).sum())
        if not FAST:
            from scipy.optimize import linprog
            r = linprog(-sense*obj, A_eq=self.A, b_eq=self.b, bounds=[(-1, 1)]*len(obj), method='highs'); STATS['lp'] += 1
            if r.status == 2: return None
            if r.status != 0: return float(const+sense*np.abs(obj).sum())       # solver trouble: the constraint-free bound (sound)
            return float(const+sense*(-r.fun))
        used = self._used()
        free = float(np.abs(obj[~used]).sum()); o = obj[used]
        if not np.any(o):
            if self._feasible() is None: return None
            return float(const+sense*free)
        h = self._model(); idx = np.arange(len(o), dtype=np.int32)
        h.changeColsCost(len(o), idx, -sense*o); h.run(); STATS['lp'] += 1
        st = h.getModelStatus()
        if st == _hs.HighsModelStatus.kInfeasible: return None
        if st != _hs.HighsModelStatus.kOptimal: return float(const+sense*np.abs(obj).sum())
        return float(const+sense*(free-h.getInfo().objective_function_value))

    def _used(self):
        if getattr(self, '_u', None) is None or len(self._u) != self.G.shape[1]: self._u = np.abs(self.A).sum(0) > 0
        return self._u

    def _model(self):
        if getattr(self, '_h', None) is None:
            used = self._used(); A = self.A[:, used]; k, m = A.shape
            h = _hs.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('presolve', 'off')
            lp = _hs.HighsLp(); lp.num_col_ = m; lp.num_row_ = k
            lp.col_cost_ = np.zeros(m); lp.col_lower_ = -np.ones(m); lp.col_upper_ = np.ones(m)
            lp.row_lower_ = self.b.copy(); lp.row_upper_ = self.b.copy()
            Ac = np.asfortranarray(A); nz = Ac != 0
            lp.a_matrix_.format_ = _hs.MatrixFormat.kColwise
            lp.a_matrix_.start_ = np.r_[0, np.cumsum(nz.sum(0))].astype(np.int32)
            lp.a_matrix_.index_ = np.concatenate([np.flatnonzero(nz[:, j]) for j in range(m)]).astype(np.int32)
            lp.a_matrix_.value_ = np.concatenate([A[nz[:, j], j] for j in range(m)])
            h.passModel(lp); self._h = h
        return self._h

    def _feasible(self):
        if getattr(self, '_feas', 'unknown') == 'unknown':
            h = self._model(); m = int(self._used().sum())
            h.changeColsCost(m, np.arange(m, dtype=np.int32), np.zeros(m)); h.run(); STATS['lp'] += 1
            self._feas = None if h.getModelStatus() == _hs.HighsModelStatus.kInfeasible else True
        return self._feas

    def bounds(self, w):
        lo = self.lp(w, -1); hi = self.lp(w, 1); return (None, None) if lo is None or hi is None else (lo, hi)

    def cut(self, w, gamma, le=True):
        """Exact intersection with w.s <= gamma (le) or >= gamma: one slack symbol and one constraint
        (Raghuraman & Koeln 2022); None if empty."""
        w = np.asarray(w, float)
        if not le: w, gamma = -w, -gamma
        lo = self.lp(w, -1)
        if lo is None or lo > gamma: return None
        if self.lp(w, 1) <= gamma: return self
        d = (gamma-lo)/2; m = self.G.shape[1]
        G = np.hstack([self.G, np.zeros((len(self.c), 1))])
        A = np.vstack([np.hstack([self.A, np.zeros((len(self.A), 1))]), np.r_[w@self.G, d][None]])
        b = np.r_[self.b, gamma-w@self.c-d]
        return CZ(self.c, G, A, b)

    def split(self, k):
        """The two halves xi_k in [-1, 0] and [0, 1], renormalized."""
        out = []
        for sgn in (-1., 1.):
            c = self.c+sgn*self.G[:, k]/2; G = self.G.copy(); G[:, k] /= 2
            b = self.b-sgn*self.A[:, k]/2; A = self.A.copy(); A[:, k] /= 2
            q = CZ(c, G, A, b)
            if q.lp(np.zeros(len(c)), 1) is not None: out.append(q)
        return out

    def reduce(self, order, max_cons=40):
        """Drop the oldest constraints beyond max_cons (a relaxation), then Girard's reduction on the
        symbols no constraint uses."""
        A, b = self.A, self.b
        if len(A) > max_cons: A, b = A[-max_cons:], b[-max_cons:]
        used = np.abs(A).sum(0) > 0; n = len(self.c)
        free = np.flatnonzero(~used); keepc = np.flatnonzero(used)
        if len(free) <= order*n: return CZ(self.c, self.G, A, b)
        Gf = self.G[:, free]; norm = np.abs(Gf).sum(0)-np.abs(Gf).max(0); idx = np.argsort(norm)
        k = len(free)-(order-1)*n; small, keep = Gf[:, idx[:k]], Gf[:, idx[k:]]
        G = np.hstack([self.G[:, keepc], keep, np.diag(np.abs(small).sum(1))])
        A2 = np.hstack([A[:, keepc], np.zeros((len(A), keep.shape[1]+n))])
        return CZ(self.c, G, A2, b)

    def split_signed(self, k):
        """split() with each half's sign: half sgn has old xi_k = sgn/2 + new xi_k/2."""
        out = []
        for sgn in (-1., 1.):
            c = self.c+sgn*self.G[:, k]/2; G = self.G.copy(); G[:, k] /= 2
            b = self.b-sgn*self.A[:, k]/2; A = self.A.copy(); A[:, k] /= 2
            q = CZ(c, G, A, b)
            if q.lp(np.zeros(len(c)), 1) is not None: out.append((sgn, q))
        return out

    def rescale_map(self):
        """rescale() and its map: old xi = mid + rad * new xi (per symbol); (None, None, None) if empty."""
        m = self.G.shape[1]; mid, rad = np.zeros(m), np.ones(m)
        if not len(self.A): return self, mid, rad
        c, G, A, b = self.c.copy(), self.G.copy(), self.A.copy(), self.b.copy()
        for k in np.flatnonzero(self._used()):
            lo = CZ._sym(self, k, -1); hi = CZ._sym(self, k, 1)
            if lo is None or hi is None: return None, None, None
            lo, hi = max(-1., lo-1e-9), min(1., hi+1e-9); mid[k], rad[k] = (lo+hi)/2, max((hi-lo)/2, 0.)
            c += G[:, k]*mid[k]; G[:, k] *= rad[k]; b -= A[:, k]*mid[k]; A[:, k] *= rad[k]
        return CZ(c, G, A, b), mid, rad

    def eliminate(self, max_cons):
        """Constraint elimination (Scott et al., Automatica 2016): solve one constraint for one symbol and
        substitute it, dropping that symbol's box (an outer approximation; exact when the implied range lies in
        [-1, 1], Raghuraman & Koeln 2022 Thm 2); the pair with the least box excess times generator size first."""
        c, G, A, b = self.c.copy(), self.G.copy(), self.A.copy(), self.b.copy()
        while len(A) > max_cons:
            aA = np.abs(A); nz = aA > 1e-12*max(1., aA.max())
            with np.errstate(divide='ignore', invalid='ignore'):
                cen = np.where(nz, b[:, None]/np.where(nz, A, 1.), np.inf); rho = np.where(nz, (aA.sum(1)[:, None]-aA)/np.where(nz, aA, 1.), np.inf)
                gn = np.abs(G).sum(0); score = np.maximum(np.abs(cen)+rho-1., 0.)*(gn+gn.mean()+1e-300)[None, :]-1e-12*aA   # (pure constraint symbols: G_j = 0 but not free to drop)
            score[~nz] = np.inf
            if not np.isfinite(score).any(): A, b = A[1:], b[1:]; continue     # an all-zero row: 0 = b (b ~ 0) — drop
            r, j = np.unravel_index(int(np.argmin(score)), score.shape)
            ar = A[r]/A[r, j]; br_ = b[r]/A[r, j]; Gc, Ac = G[:, j].copy(), A[:, j].copy()
            c = c+Gc*br_; G = G-np.outer(Gc, ar); A = A-np.outer(Ac, ar); b = b-Ac*br_      # xi_j = br_ - sum_k ar_k xi_k (k != j)
            keepr = np.arange(len(A)) != r; keepc = np.arange(G.shape[1]) != j
            A, b, G = A[keepr][:, keepc], b[keepr], G[:, keepc]
        return CZ(c, G, A, b)

    def reduce_elim(self, order, max_cons):
        """eliminate() down to max_cons constraints, then Girard's reduction on the free symbols."""
        Z = self.eliminate(max_cons) if len(self.A) > max_cons else self
        return CZ.reduce(Z, order, max_cons=10**9)

    def rescale(self):
        """Scott et al. (2016)'s rescaling: each constrained symbol's range under the constraints (LP), the
        symbol mapped onto it (centre and generator shifted and scaled); the set is unchanged, the
        constraint-free bounds tighter. None if empty."""
        if not len(self.A): return self
        used = np.flatnonzero(self._used()); c, G, A, b = self.c.copy(), self.G.copy(), self.A.copy(), self.b.copy()
        for k in used:
            e = np.zeros(G.shape[1]); e[k] = 1.
            lo = CZ._sym(self, k, -1); hi = CZ._sym(self, k, 1)
            if lo is None or hi is None: return None
            lo, hi = max(-1., lo-1e-9), min(1., hi+1e-9); mid, rad = (lo+hi)/2, max((hi-lo)/2, 0.)
            c += G[:, k]*mid; G[:, k] *= rad; b -= A[:, k]*mid; A[:, k] *= rad
        return CZ(c, G, A, b)

    def _sym(self, k, sense):
        """min / max of symbol k under the constraints."""
        used = self._used(); pos = int(np.flatnonzero(np.flatnonzero(used) == k)[0]); m = int(used.sum())
        h = self._model(); cost = np.zeros(m); cost[pos] = -sense
        h.changeColsCost(m, np.arange(m, dtype=np.int32), cost); h.run(); STATS['lp'] += 1
        if h.getModelStatus() == _hs.HighsModelStatus.kInfeasible: return None
        return -sense*h.getInfo().objective_function_value

    def unconstrained(self):
        return Zono(self.c, self.G)


def join(A, B):
    """A zonotope containing A and B (Girard's enclosure of their convex hull): centre (c1 + c2)/2,
    generators (G1 + G2)/2, (G1 - G2)/2 and (c1 - c2)/2, generator lists padded to equal length.
    c1 + G1 x = centre + [(G1+G2)/2] x + [(G1-G2)/2] x + 1 (c1-c2)/2 (and c2 with -x, -1)."""
    m = max(A.G.shape[1], B.G.shape[1])
    G1 = np.hstack([A.G, np.zeros((len(A.c), m-A.G.shape[1]))]); G2 = np.hstack([B.G, np.zeros((len(B.c), m-B.G.shape[1]))])
    return Zono((A.c+B.c)/2, np.hstack([(G1+G2)/2, (G1-G2)/2, ((A.c-B.c)/2)[:, None]]))


def czhull(Z1, Z2):
    """Exact convex hull of two constrained zonotopes (Raghuraman & Koeln, Automatica 2022, Thm 5):
    lambda = (1 + xi0)/2, xi1 = lambda xi1', xi2 = (1 - lambda) xi2', |xi_i| <= lambda (resp. 1 - lambda) by slacks."""
    if not isinstance(Z1, CZ): Z1 = CZ(Z1.c, Z1.G)
    if not isinstance(Z2, CZ): Z2 = CZ(Z2.c, Z2.G)
    n = len(Z1.c); g1, g2 = Z1.G.shape[1], Z2.G.shape[1]; k1, k2 = len(Z1.A), len(Z2.A); gs = 2*(g1+g2)
    G = np.hstack([Z1.G, Z2.G, ((Z1.c-Z2.c)/2)[:, None], np.zeros((n, gs))]); c = (Z1.c+Z2.c)/2
    A = np.zeros((k1+k2+gs, g1+g2+1+gs)); b = np.zeros(k1+k2+gs)
    A[:k1, :g1] = Z1.A; A[:k1, g1+g2] = -Z1.b/2; b[:k1] = Z1.b/2
    A[k1:k1+k2, g1:g1+g2] = Z2.A; A[k1:k1+k2, g1+g2] = Z2.b/2; b[k1:k1+k2] = Z2.b/2
    r0 = k1+k2; I1, I2 = np.eye(g1), np.eye(g2)
    A[r0:r0+g1, :g1] = I1; A[r0+g1:r0+2*g1, :g1] = -I1
    A[r0+2*g1:r0+2*g1+g2, g1:g1+g2] = I2; A[r0+2*g1+g2:r0+gs, g1:g1+g2] = -I2
    A[r0:r0+2*g1, g1+g2] = -0.5; A[r0+2*g1:r0+gs, g1+g2] = 0.5
    A[r0:, g1+g2+1:] = np.eye(gs); b[r0:] = -0.5
    return CZ(c, G, A, b)


class Aff:
    """A scalar affine in the set's symbols plus fresh error: c + g.xi + [-e, e] (e >= 0: fresh symbols,
    used once)."""
    def __init__(self, c, g, e=0.):
        self.c, self.g, self.e = float(c), np.asarray(g, float), float(e)

    def bounds(self):
        r = np.abs(self.g).sum()+self.e; return self.c-r, self.c+r

    def __add__(self, o):
        if isinstance(o, Aff): return Aff(self.c+o.c, self.g+o.g, self.e+o.e)
        return Aff(self.c+o, self.g, self.e)

    def scale(self, k): return Aff(k*self.c, k*self.g, abs(k)*self.e)


def relu(q):
    """DeepZ ReLU transformer: relu(q) in lam q + mu + mu xi' with lam = u/(u - l), mu = -lam l/2."""
    l, u = q.bounds()
    if u <= 0: return Aff(0., np.zeros_like(q.g))
    if l >= 0: return q
    lam = u/(u-l); mu = -lam*l/2
    return Aff(lam*q.c+mu, lam*q.g, lam*q.e+mu)


def vmax(p, Lmin, Lmax):
    """max(L, p) for every L in [Lmin, Lmax] (an uncertain limit independent of p's symbols): exact when
    one side always wins; otherwise DeepZ's ReLU relaxation of L + relu(p - L), expanded so that L appears
    once: lam p + (1 - lam) L + mu +- mu, lam = u/(u - l), mu = -lam l/2 over p - L in [l, u]."""
    plo, phi = p.bounds()
    if plo >= Lmax: return p
    if phi <= Lmin: return Aff((Lmin+Lmax)/2, np.zeros_like(p.g), (Lmax-Lmin)/2)
    l, u = plo-Lmax, phi-Lmin; lam = u/(u-l); mu = -lam*l/2
    Lc, Lr = (Lmin+Lmax)/2, (Lmax-Lmin)/2
    return Aff(lam*p.c+(1-lam)*Lc+mu, lam*p.g, lam*p.e+(1-lam)*Lr+mu)


def vmin(w, Hmin, Hmax):
    """min(H, w) = -max(-H, -w)."""
    r = vmax(w.scale(-1), -Hmax, -Hmin); return r.scale(-1)


def tanh_layer(c, G):
    """DeepZ tanh transformer per neuron for pre-activations c + G xi: y = lam x + mu + beta xi'
    (a fresh symbol per neuron, appended as generator columns)."""
    r = np.abs(G).sum(1); l, u = c-r, c+r
    tl, tu = np.tanh(l), np.tanh(u)
    lam = np.minimum(1-tl**2, 1-tu**2)
    mu = (tu+tl-lam*(u+l))/2; beta = np.abs(tu-tl-lam*(u-l))/2
    return lam*c+mu, np.hstack([lam[:, None]*G, np.diag(beta)])


def amax(fs, first=None):
    """max of affine forms (Affs over the same symbols): drop the dominated ones (closed-form bounds), then
    fold max(a, b) = a + relu(b - a) with DeepZ's ReLU, starting from `first` if given; exact when one side
    always wins."""
    allf = fs+([first] if first is not None else [])
    bs = [f.bounds() for f in allf]; top = max(b[0] for b in bs)
    fs = [f for f, b in zip(fs, bs) if b[1] >= top]; fs.sort(key=lambda f: -f.bounds()[0])
    if first is not None: fs = [first]+fs
    out = fs[0]; exact = True
    for f in fs[1:]:
        d = f+out.scale(-1); lo, hi = d.bounds()
        if hi <= 0: continue
        if lo >= 0: out = f; continue
        out = out+relu(d); exact = False
    return out, exact


def amin(fs, first=None):
    out, ex = amax([f.scale(-1) for f in fs], None if first is None else first.scale(-1)); return out.scale(-1), ex


class CellTable:
    """The shield table's cells and rows (lookup.cpp's file format), for its box query lo(c), hi(c) over the
    box c -+ R. Where no box edge c_j -+ R_j crosses a cell edge (nor 0, the |x| features' kink) for the
    centres considered, the query's sub-rectangles and cells are fixed and every corner is affine in c, so
    lo(c) = max_k alpha_k + beta_k.c and hi(c) = min_k ... exactly (rows: type, constant, coefficients of
    x0, x1, |x0|, |x1|). Rows of the third type (refusals) are ignored: refused states end the episode."""
    def __init__(self, path, R):
        b = open(path, 'rb').read(); h = np.frombuffer(b[:72], np.uint64)
        n, flags, cells, fun, count = (int(v) for v in h[1:6]); ne = [int(v) for v in h[6:9]]
        if n != 2 or flags & 256 or flags & 255 != 4: raise NotImplementedError('table layout')
        off = 72; self.edges = []
        for j in range(3):
            self.edges.append(np.frombuffer(b[off:off+8*ne[j]], float).copy()); off += 8*ne[j]
        self.offsets = np.frombuffer(b[off:off+8*(cells+1)], np.uint64).astype(np.int64); off += 8*(cells+1)
        self.indices = np.frombuffer(b[off:off+4*count], np.uint32).astype(np.int64); off += 4*count
        self.rows = np.frombuffer(b[off:off+8*fun*6], float).reshape(fun, 6)
        self.R = np.asarray(R, float)
        self.crit = [np.unique(np.r_[self.edges[j]-self.R[j], self.edges[j]+self.R[j], -self.R[j], self.R[j]]) for j in range(2)]

    def crossing(self, c_lo, c_hi):
        """(dimension, value) of a critical centre value strictly inside the box (the median one of the
        dimension with the most), or None."""
        best = None
        for j in range(2):
            cj = self.crit[j]; ins = cj[(cj > c_lo[j]) & (cj < c_hi[j])]
            if len(ins) and (best is None or len(ins) > best[0]): best = (len(ins), j, float(ins[len(ins)//2]))
        return None if best is None else best[1:]

    def limits(self, c_lo, c_hi):
        """(lower, upper): arrays of rows (alpha, beta0, beta1) with lo(c) = max(alpha + beta.c) and hi(c) =
        min(...) for every centre in the box; None if a critical value lies inside or the query leaves the
        table's domain (refused)."""
        if self.crossing(c_lo, c_hi) is not None: return None
        cm = (np.asarray(c_lo)+np.asarray(c_hi))/2; R = self.R
        knots = []
        for j in range(2):
            e = self.edges[j]
            if c_lo[j]-R[j] < e[0] or c_hi[j]+R[j] > e[-1]: return None
            inner = e[(e > cm[j]-R[j]) & (e < cm[j]+R[j])]
            knots.append([(-R[j], 1.)]+[(float(v), 0.) for v in inner]+[(R[j], 1.)])     # value = a + s c_j
        val = lambda k, j: k[0]+k[1]*cm[j]
        lows, ups = [], []
        nc1 = len(self.edges[1])-1
        for i in range(len(knots[0])-1):
            for jj in range(len(knots[1])-1):
                mid = [(val(knots[0][i], 0)+val(knots[0][i+1], 0))/2, (val(knots[1][jj], 1)+val(knots[1][jj+1], 1))/2]
                key = [min(int(np.searchsorted(self.edges[d], mid[d], 'right'))-1, len(self.edges[d])-2) for d in range(2)]
                rw = self.rows[self.indices[self.offsets[key[0]*nc1+key[1]]:self.offsets[key[0]*nc1+key[1]+1]]]
                for k0 in (knots[0][i], knots[0][i+1]):
                    for k1 in (knots[1][jj], knots[1][jj+1]):
                        s0 = np.sign(val(k0, 0)) or 1.; s1 = np.sign(val(k1, 1)) or 1.
                        alpha = rw[:, 1]+rw[:, 2]*k0[0]+rw[:, 3]*k1[0]+rw[:, 4]*s0*k0[0]+rw[:, 5]*s1*k1[0]
                        b0 = (rw[:, 2]+rw[:, 4]*s0)*k0[1]; b1 = (rw[:, 3]+rw[:, 5]*s1)*k1[1]
                        A_ = np.column_stack([alpha, b0, b1])
                        lows.append(A_[rw[:, 0] == 0.]); ups.append(A_[rw[:, 0] == 1.])
        lo, up = np.vstack(lows), np.vstack(ups)
        return np.unique(lo, axis=0), np.unique(up, axis=0)


class Bound:
    def __init__(self, tw, *, order=20, f32=1e-5, gap_margin=True, debug=0):
        self.tw = tw; self.debug = debug; self.keep = None; self.order = order; self.f32 = f32; self.gap_margin = gap_margin
        j, o, W = tw.j, tw.o, tw.W
        self.eta = math.sqrt((tw.tau+tw.b)/W[j, j])*(1+1e-9)
        self.kappa = W[j, o]/W[j, j]
        mdl = tw.mdl; self.mdl = mdl
        pol = tw.actor.policy.policy
        if pol.spec['mean_transform'] != 'identity' or pol.spec['mean_scale'] != 1.0: raise NotImplementedError('network transform')
        self.layers = [(np.asarray(pol.actor.parameters[f'{i}.weight'], float), np.asarray(pol.actor.parameters[f'{i}.bias'], float))
                       for i in range(len(pol.actor.sizes)-1)]
        self.R = np.asarray(tw.box.radius, float); self.V = float(tw.box.V)
        P, g = H.C['maps'][-1]; self.P, self.g = np.asarray(P), np.asarray(g)
        self.Pm = np.stack([np.asarray(p) for p, _ in H.C['maps']]); self.gm = np.stack([np.asarray(q) for _, q in H.C['maps']])
        lim = H.C['limits']; self.imax = float(lim['current']); self.vlo, self.vhi = map(float, lim['voltage'])
        from fractions import Fraction
        spec = H.C['spec']
        self.F = np.array([[float(Fraction(v)) for v in r] for r in spec['F']]); self.Gc = np.array([float(Fraction(r[0])) for r in spec['G']])
        self.h = float(Fraction(spec['period'])); self.npts = len(self.Pm)
        band = lambda v: abs(v-tw.target) <= tw.tol          # PolicyController's band test (float)
        def edge(inside, outside):
            while True:
                mid = inside+(outside-inside)/2
                if mid in (inside, outside): return inside
                if band(mid): inside = mid
                else: outside = mid
        self.band_lo, self.band_hi = edge(tw.target, tw.target-1.), edge(tw.target, tw.target+1.)
        self.band_inside = tw.done_lo <= self.band_lo and self.band_hi <= tw.done_hi
        self.max_depth, self.max_sets = 4, 48
        self.max_depth = int(os.environ.get('RB_DEPTH', self.max_depth)); self.max_sets = int(os.environ.get('RB_SETS', self.max_sets))
        self.merge = os.environ.get('RB_MERGE', 'pieces'); self.max_cons = int(os.environ.get('RB_CONS', 40))
        self.cells = None       # RB_SHIELD=cells: the exact per-region shield limits (CellTable), split at the critical centre values
        if os.environ.get('RB_SHIELD') == 'cells' and tw.mode != 'kf-none':
            tab = tw.box.table; self.cells = CellTable(tab.directory/(tab.name+'.bin'), self.R)
            self.cell_depth = int(os.environ.get('RB_CDEPTH', 12))

    # -- pieces -----------------------------------------------------------------------------------
    def network(self, zc, zG):
        """DeepZ through the 4-64-64-1 tanh network and the action map p = mid + half tanh(out), for
        observations zc + zG xi (m symbols). Returns p as an Aff over those symbols; the network's own
        fresh symbols appear only in p and are summed into its fresh radius."""
        m = zG.shape[1]; c, G = zc, zG
        for i, (Wt, bt) in enumerate(self.layers):
            c, G = Wt@c+bt, Wt@G
            if i < len(self.layers)-1: c, G = tanh_layer(c, G)
        c, G = tanh_layer(c, G)
        alo, ahi = self.mdl.action_bounds; mid, half = (alo+ahi)/2, (ahi-alo)/2
        pc = mid+half*c[0]
        return Aff(pc, half*G[0, :m], half*np.abs(G[0, m:]).sum()+self.f32*(1+abs(pc)))     # + float32 evaluation margin

    def table(self, box):
        """lookup_interval over a box (lo0, hi0, lo1, hi1), clamped to the input bound; None if refused."""
        from clarity.taylor_lookup.lookup import NoPrediction
        centre = ((box[0]+box[1])/2, (box[2]+box[3])/2)
        try: l_, h_ = self.tw.box.table.interval(centre, state_box=box)
        except (NoPrediction, ValueError): return None
        l_, h_ = max(l_, -self.V), min(h_, self.V)
        return (l_, h_) if l_ <= h_ else None

    def clip(self, p, c_lo, c_hi):
        """The executed input u = min(hi', max(lo', p)) for every centre in [c_lo, c_hi] (lo' = max(lo, cmd_lo),
        hi' = min(hi, cmd_hi)), as an Aff; and the table's bounds."""
        tw = self.tw
        if tw.mode == 'kf-none':
            Lr = (tw.cmd_lo, tw.cmd_lo); Hr = (tw.cmd_hi, tw.cmd_hi); sh = None
        else:
            Hb = (c_lo[0]-self.R[0], c_hi[0]+self.R[0], c_lo[1]-self.R[1], c_hi[1]+self.R[1])
            Kb = (c_hi[0]-self.R[0], c_lo[0]+self.R[0], c_hi[1]-self.R[1], c_lo[1]+self.R[1])
            th = self.table(Hb); tk = self.table(Kb) if (Kb[0] <= Kb[1] and Kb[2] <= Kb[3]) else None
            lo_max, hi_min = th if th is not None else (self.V, -self.V)
            lo_min, hi_max = tk if tk is not None else (-self.V, self.V)
            Lr = (max(lo_min, tw.cmd_lo), max(lo_max, tw.cmd_lo)); Hr = (min(hi_min, tw.cmd_hi), min(hi_max, tw.cmd_hi)); sh = dict(hull=th, core=tk)
        plo_, phi_ = p.bounds(); decided = (sh is None or sh['hull'] is not None) and ((plo_ >= Lr[1] and phi_ <= Hr[0]) or phi_ <= Lr[0] or plo_ >= Hr[1])
        if sh is not None: sh['decided'] = bool(decided)
        u = vmax(p, *Lr); u = vmin(u, *Hr)
        lo, hi = u.bounds(); lo, hi = max(lo, tw.cmd_lo), min(hi, tw.cmd_hi)
        if hi < lo: lo = hi = min(max(lo, tw.cmd_lo), tw.cmd_hi)
        # the interval may be narrower than the affine form: keep the narrower representation
        if hi-lo < 2*(np.abs(u.g).sum()+u.e)*(1-1e-9): u = Aff((lo+hi)/2, np.zeros_like(p.g), (hi-lo)/2)     # narrower beyond rounding
        return Aff(u.c, u.g, u.e+1e-15), sh

    def remerge(self, Zb, infos):
        """One command formula over the parent's symbols from its pieces' (DeepZ: one affine form and a fresh
        error per nonlinear step; the pieces only bound the error): slopes a = the pieces' slopes in the
        parent's coordinates averaged with the pieces' widths as weights; then exactly per piece (LP over the
        piece) the range of u_piece - a.xi_parent, and u = b + a.xi +- E covering every piece's range."""
        m = Zb.G.shape[1]; num = np.zeros(m); den = np.zeros(m); P = []
        for inf in infos:
            u, (mid, rad) = inf['U'], inf['map']; g = u.g[:m]; pos = rad > 0
            gp = np.zeros(m); gp[pos] = g[pos]/rad[pos]
            num += rad*gp; den += rad; P.append((inf['Z'], u, mid, rad))
        a = np.divide(num, den, out=np.zeros(m), where=den > 0)
        if os.environ.get('RB_FIT') == 'lp' and len(P) > 1: a = self.minimax_slopes(P, m, a)
        H_, L_ = -np.inf, np.inf
        for q, u, mid, rad in P:
            obj = u.g.copy(); obj[:m] -= a*rad; const = u.c-a@mid
            hi = q.lp_obj(obj, const, 1); lo = q.lp_obj(obj, const, -1)
            if hi is None or lo is None: continue
            H_, L_ = max(H_, hi+u.e), min(L_, lo-u.e)
        return Aff((H_+L_)/2, a, (H_-L_)/2)

    def minimax_slopes(self, P, m, a0):
        """Slopes of the minimax (Chebyshev) affine fit to the pieces' command forms, each piece bounded over its
        box in the parent's symbols: min E s.t. |c'_q - b + (g'_q - a).mid_q| + sum_k rad_qk |g'_qk - a_k| + e_q <= E
        (an LP; any slopes are sound, the error is recomputed exactly afterwards). Falls back to a0."""
        import scipy.sparse as sp
        Q = len(P); cols = [k for k in range(m) if any(abs(u.g[k]) > 0 for _, u, _, _ in P)]; mk = len(cols); ci = {k: i for i, k in enumerate(cols)}
        nv = mk+2+Q*mk          # a (mk), b, E, t_qk
        rows, cs, vs, ub = [], [], [], []; r = 0
        for qi, (q, u, mid, rad) in enumerate(P):
            gp = np.zeros(m); pos = rad > 0; gp[pos] = u.g[:m][pos]/rad[pos]; cp = u.c-gp@mid
            base = mk+2+qi*mk
            for i, k in enumerate(cols):           # t >= +-(g'_k - a_k):  -a_k - t <= -g' ;  a_k - t <= g'
                rows += [r, r]; cs += [i, base+i]; vs += [-1., -1.]; ub.append(-gp[k]); r += 1
                rows += [r, r]; cs += [i, base+i]; vs += [1., -1.]; ub.append(gp[k]); r += 1
            extra = u.e+float(np.abs(u.g[m:]).sum())+float(sum(abs(u.g[k]) for k in range(m) if rad[k] == 0))
            for sg in (1., -1.):                   # sg*(c'+g'.mid - b - a.mid) + sum rad t - E <= -extra
                rr = [r]*(mk+3); cc = list(range(mk))+[mk, mk+1]+[]; vv = [-sg*mid[k] for k in cols]+[-sg, -1.]
                rows += [r]*(mk+2); cs += cc; vs += vv
                rows += [r]*mk; cs += [base+i for i in range(mk)]; vs += [rad[k] for k in cols]
                ub.append(-sg*(cp+gp@mid)-extra); r += 1
        Am = sp.csc_matrix((vs, (rows, cs)), shape=(r, nv))
        h = _hs.Highs(); h.setOptionValue('output_flag', False)
        lp = _hs.HighsLp(); lp.num_col_ = nv; lp.num_row_ = r
        cost = np.zeros(nv); cost[mk+1] = 1.; lp.col_cost_ = cost
        lo = np.full(nv, -_hs.kHighsInf); hi = np.full(nv, _hs.kHighsInf); lo[mk+2:] = 0.; lp.col_lower_ = lo; lp.col_upper_ = hi
        lp.row_lower_ = np.full(r, -_hs.kHighsInf); lp.row_upper_ = np.asarray(ub, float)
        lp.a_matrix_.format_ = _hs.MatrixFormat.kColwise; lp.a_matrix_.start_ = Am.indptr.astype(np.int32); lp.a_matrix_.index_ = Am.indices.astype(np.int32); lp.a_matrix_.value_ = Am.data
        h.passModel(lp); h.run(); STATS['lp'] += 1
        if h.getModelStatus() != _hs.HighsModelStatus.kOptimal: return a0
        x = np.asarray(h.getSolution().col_value); a = np.zeros(m); a[cols] = x[:mk]; return a

    def clip_cells(self, p, Zp, centre, lim):
        """u = min(hi', max(lo', p)) with the exact limits of this region: lo(c) = max_k alpha_k + beta_k.c (and
        the table's -V clamp, the command domain), affine in the set's symbols through the KF centre c; the
        maxima and minima by amax/amin (DeepZ ReLU folds), so the limits stay correlated with the state."""
        tw = self.tw; cc = centre@Zp.c; cG = centre@Zp.G; z = np.zeros(Zp.G.shape[1])
        aff = lambda r: Aff(r[0]+r[1:]@cc, r[1:]@cG)
        exL = exH = True       # max(lo', p) = max(p, l_1, ..., l_m): fold from p (exact where p dominates)
        u, ex1 = amax([aff(r) for r in lim[0]]+[Aff(max(-self.V, tw.cmd_lo), z)], first=p)
        u, ex2 = amin([aff(r) for r in lim[1]]+[Aff(min(self.V, tw.cmd_hi), z)], first=u)
        lo, hi = u.bounds(); lo, hi = max(lo, tw.cmd_lo), min(hi, tw.cmd_hi)
        if hi < lo: lo = hi = min(max(lo, tw.cmd_lo), tw.cmd_hi)
        if hi-lo < 2*(np.abs(u.g).sum()+u.e)*(1-1e-9): u = Aff((lo+hi)/2, z, (hi-lo)/2)     # narrower beyond rounding
        return Aff(u.c, u.g, u.e+1e-15), dict(hull=True, decided=bool(ex1 and ex2), limits_exact=bool(exL and exH), nlim=(len(lim[0]), len(lim[1])))

    def usage(self, Z, u):
        """Largest usage over the hold for states in Z and input u (an Aff over Z's symbols)."""
        xlo = xhi = None
        for p in range(self.npts):
            Xc = self.Pm[p]@Z.c[IX]+self.gm[p]*u.c; XG = self.Pm[p]@Z.G[IX]+np.outer(self.gm[p], u.g)
            r = np.abs(XG).sum(1)+np.abs(self.gm[p])*u.e; lo_, hi_ = Xc-r, Xc+r
            xlo = lo_ if xlo is None else np.minimum(xlo, lo_); xhi = hi_ if xhi is None else np.maximum(xhi, hi_)
        if self.gap_margin:     # between points: |dx/dt| <= |F||x| + |G||u| over the hold's box, half a point step
            ulo, uhi = u.bounds()
            xm = np.maximum(np.abs(xlo), np.abs(xhi)); rate = np.abs(self.F)@xm+np.abs(self.Gc)*max(abs(ulo), abs(uhi))
            d = rate*self.h/self.npts/2; xlo, xhi = xlo-d, xhi+d
        rng = self.vhi-self.vlo      # protection_experiment.usage, buck: max(|i|/3, (v-lo)/(hi-lo), (hi-v)/(hi-lo))
        return max(max(abs(xlo[0]), abs(xhi[0]))/self.imax, (xhi[1]-self.vlo)/rng, (self.vhi-xlo[1])/rng)

    # -- one decision ---------------------------------------------------------------------------------
    def step(self, Z, label, t):
        """Successors of (Z, label) at decision t, the usage bound of this hold, and diagnostics."""
        tw, j, o = self.tw, self.tw.j, self.tw.o
        A, Bv, K = tw.A, tw.B, tw.K
        n = Z.G.shape[1]
        # rows over the coordinates [s; eta]
        pred = np.zeros((2, D+1)); pred[:, IE] = A; pred[:, IUO] = Bv
        y = np.zeros((2, D+1)); y[:, IY] = np.eye(2)
        rep = y.copy(); rep[j] = pred[j]-self.kappa*(y[o]-pred[o]); rep[j, D] = self.eta      # forged: the CUSUM's interval
        Zx = Z.with_gens(np.r_[Z.c, 0.], np.hstack([np.vstack([Z.G, np.zeros((1, n))]), np.r_[np.zeros(D), 1.][:, None]]))
        lohi = [Zx.bounds(r_) for r_ in rep]
        if lohi[0][0] is None: return [], 0., dict(empty=True)
        rep_lo, rep_hi = np.array([q[0] for q in lohi]), np.array([q[1] for q in lohi])
        e_new = pred+K@(rep-pred)
        centre = A@e_new; centre[:, IUL] += Bv
        mdl = self.mdl; A_, B_, Cb, Db = mdl.bounds
        in_band, held = label

        def bands_of(lo_, hi_):
            return [b for b in (True, False) if (b and hi_ >= self.band_lo and lo_ <= self.band_hi) or (not b and (lo_ < self.band_lo or hi_ > self.band_hi))]

        def branch(Zp, band):
            h_new = held+1 if (band and in_band) else 0; STATS['leaves'] += 1
            zrows = np.zeros((4, D+1)); zc = np.zeros(4)
            zrows[0] = rep[0]/((B_-A_)/2); zc[0] = -(A_+B_)/2/((B_-A_)/2)
            zrows[1] = rep[1]/(Db-Cb); zc[1] = -mdl.target/(Db-Cb)
            zc[2] = min(1., h_new*mdl.dt/mdl.hold); zc[3] = min(1., (self.steps0+t)*mdl.dt/mdl.horizon)
            p = self.network(zrows@Zp.c+zc, zrows@Zp.G)
            cb = [Zp.bounds(r_) for r_ in centre]
            if cb[0][0] is None or cb[1][0] is None: return 0., None, dict(empty=True, shield=None)      # an empty piece
            c_lo, c_hi = np.array([q[0] for q in cb]), np.array([q[1] for q in cb])
            u, sh = self.clip(p, c_lo, c_hi); lim = None
            if self.cells is not None and sh is not None and not sh['decided']:      # only where the hull/core test is undecided
                lim = self.cells.limits(c_lo, c_hi)
                if lim is not None: u, sh = self.clip_cells(p, Zp, centre, lim)
            if sh is not None: sh['region'] = lim is not None or sh['decided']
            use = self.usage(Zp, u)
            return use, (successor(Zp, u), (band, h_new)), dict(band=band, p=p.bounds(), u=u.bounds(), u_fresh=u.e, centre=(c_lo.tolist(), c_hi.tolist()), shield=sh, usage=use, U=u, Z=Zp)

        def successor(Zp, u):
            # next state: x' = P x + g u; y' = x; e' = e_new; u_obs' = u_last; u_last' = u
            M = np.zeros((D, D+1)); M[0:2, 0:2] = self.P; M[2:4, 0:2] = np.eye(2); M[4:6] = e_new; M[IUO, IUL] = 1.
            gu = np.zeros(D); gu[0:2] = self.g; gu[IUL] = 1.
            c = M@Zp.c+gu*u.c; G = M@Zp.G+np.outer(gu, u.g)
            Zn = Zp.with_gens(c, np.hstack([G, (gu*u.e)[:, None]]))
            return Zn.reduce_elim(self.order, self.max_cons) if self.merge == 'hull' else Zn.reduce(self.order)

        def split_branch(Zp, band, depth, mp=None):
            """branch(), bisecting Zp along the symbol that moves the KF centre most while the shield's clip
            is undecided (input-set partitioning, as ReachLP / CROWN-Reach): (usage, successors, infos). mp =
            (mid, rad): the root's symbols in terms of this piece's (root xi_k = mid_k + rad_k xi_k)."""
            if mp is None: mp = (np.zeros(Zp.G.shape[1]), np.ones(Zp.G.shape[1]))
            use, succ, inf = branch(Zp, band); inf['map'] = mp
            if inf.get('empty'): return 0., [], []
            sh = inf['shield']
            if self.cells is not None and sh is not None and not sh['region'] and depth < self.cell_depth:
                cr = self.cells.crossing(*map(np.array, inf['centre']))
                if cr is not None:      # cut exactly at the critical centre value (constrained-zonotope halfspaces)
                    jd, v = cr; use, succs, infos = 0., [], []
                    for q in (Zp.cut(centre[jd], v, le=True), Zp.cut(centre[jd], v, le=False)):
                        if q is None: continue
                        m0 = len(mp[0]); mid, rad = mp
                        if os.environ.get('RB_RESCALE', '1') == '1':
                            q, mq, rq = q.rescale_map()
                            if q is None: continue
                            mid, rad = mid+rad*mq[:m0], rad*rq[:m0]
                        u_, s_, i_ = split_branch(q, band, depth+1, (mid, rad)); use = max(use, u_); succs += s_; infos += i_
                    return use, succs, infos
            if self.cells is not None or sh is None or sh.get('decided', True) or depth >= self.max_depth or Zp.G.shape[1] == 0:
                return use, [succ], [inf]
            k = int(np.argmax(np.abs(centre[0]@Zp.G)/self.R[0]+np.abs(centre[1]@Zp.G)/self.R[1]))
            use, succs, infos = 0., [], []
            for sgn, q in Zp.split_signed(k):
                mid, rad = mp[0].copy(), mp[1].copy()
                if k < len(mid): mid[k] += rad[k]*sgn/2; rad[k] /= 2
                u_, s_, i_ = split_branch(q, band, depth+1, (mid, rad)); use = max(use, u_); succs += s_; infos += i_
            return use, succs, infos

        def combine(Zb, succs, infos):
            """The successors of one parent's pieces: as they are (pieces), one set from the parent with one
            command formula (remerge), or their exact convex hull (hull)."""
            if len(succs) <= 1 or self.merge == 'pieces': return succs
            lab = succs[0][1]
            if self.merge == 'hull':
                ho, hc = int(os.environ.get('RB_HORDER', 6)), int(os.environ.get('RB_HCONS', 12))
                Zs = [z.reduce_elim(ho, hc) for z, _ in succs]       # small pieces before the hulls (each hull triples the generators)
                while len(Zs) > 1:
                    nxt_ = [czhull(Zs[i], Zs[i+1]).reduce_elim(ho, hc) for i in range(0, len(Zs)-1, 2)]
                    if len(Zs) % 2: nxt_.append(Zs[-1])
                    Zs = nxt_
                return [(Zs[0], lab)]
            return [(successor(Zb, self.remerge(Zb, infos)), lab)]

        out = []; best = 0.; info = []
        for band in bands_of(rep_lo[1], rep_hi[1]):          # this hold, every state (completing ones included)
            use, _, inf = split_branch(Zx, band, 0); best = max(best, use); info += inf
        pieces = [Zx.cut(rep[1], np.nextafter(tw.done_lo, -np.inf), le=True), Zx.cut(rep[1], np.nextafter(tw.done_hi, np.inf), le=False)]
        for Zp in pieces:                                     # the states that continue
            if Zp is None: continue
            plo_, phi_ = Zp.bounds(rep[1])
            for band in bands_of(plo_, phi_):
                if band and self.band_inside: continue      # continuing states are outside the completion band, which holds the controller's
                Zb = Zp
                if band:
                    Zb = Zb.cut(rep[1], self.band_lo, le=False); Zb = Zb.cut(rep[1], self.band_hi, le=True) if Zb is not None else None
                else:
                    lo_side = Zb.cut(rep[1], np.nextafter(self.band_lo, -np.inf), le=True); hi_side = Zb.cut(rep[1], np.nextafter(self.band_hi, np.inf), le=False)
                    Zb = lo_side if hi_side is None else (hi_side if lo_side is None else Zb)
                if Zb is None: continue
                use, succ, infs = split_branch(Zb, band, 0); best = max(best, use); out += combine(Zb, succ, infs)
        return out, best, dict(rep=(rep_lo.tolist(), rep_hi.tolist()), branches=info)

    def run(self, T, log=None):
        s = self.tw.state(); self.steps0 = s['steps']; clock = time.perf_counter()
        cap = int(math.ceil(self.mdl.hold/self.mdl.dt))
        sets = [(CZ(np.r_[s['x'], s['packet'], s['est'], s['u_last'], s['u_obs']], np.zeros((D, 0))), (bool(s['in_band']), int(s['held'])))]
        U = 0.; trace = []
        for t in range(T):
            if not sets: break
            nxt = []; ub = 0.
            for Z, lab in sets:
                o, b, info = self.step(Z, lab, t); ub = max(ub, b); nxt += o
                if self.debug and self.debug[0] <= t < self.debug[1]:
                    br = info.get('branches', [])
                    print(json.dumps(dict(t=t, label=[bool(lab[0]), int(lab[1])], x=[round(v, 3) for v in Z.hull()[0][:2].tolist()+Z.hull()[1][:2].tolist()], cons=len(Z.A),
                                          repV=[round(v, 3) for v in (info.get('rep', [[0, 0], [0, 0]])[0][1], info.get('rep', [[0, 0], [0, 0]])[1][1])], leaves=len(br),
                                          undecided=sum(1 for b_ in br if b_['shield'] and not b_['shield'].get('decided', True)),
                                          refused=sum(1 for b_ in br if b_['shield'] and b_['shield']['hull'] is None), region=sum(1 for b_ in br if b_['shield'] and b_['shield'].get('region')), succ=len(o), use=round(b, 4)), default=float), flush=True)
            sets = [(Z, (bool(lab[0]), min(int(lab[1]), cap))) for Z, lab in nxt]
            if len(sets) > self.max_sets:     # above the cap: per label, sort the pieces by centre and join runs of neighbours
                merged = []
                for lab in {l_ for _, l_ in sets}:
                    group = sorted([Z for Z, l_ in sets if l_ == lab], key=lambda Z: (Z.c[0], Z.c[1]))
                    share = max(1, int(round(self.max_sets*len(group)/len(sets))))
                    for chunk in np.array_split(np.arange(len(group)), min(share, len(group))):
                        J_ = group[chunk[0]]
                        for i_ in chunk[1:]:
                            if self.merge == 'hull': J_ = czhull(J_, group[i_]).reduce_elim(self.order, self.max_cons); continue
                            J_ = join(J_ if type(J_) is Zono else J_.unconstrained(), group[i_].unconstrained()).reduce(self.order)   # reduce each join: generators would double per join
                        if not isinstance(J_, CZ): J_ = CZ(J_.c, J_.G)
                        merged.append((J_ if self.merge == 'hull' else J_.reduce(self.order), lab))
                sets = merged
            if self.keep is not None: self.keep.append([(Z.c.copy(), Z.G.copy()) for Z, _ in sets])
            U = max(U, ub)
            width = max((float(np.abs(Z.G).sum(1)[:2].max()) for Z, _ in sets), default=0.)
            trace.append(dict(t=t+1, usage=ub, U=U, sets=len(sets), width=width, seconds=round(time.perf_counter()-clock, 1), lp=STATS['lp'], leaves=STATS['leaves']))
            if log: log(trace[-1])
        return U, trace


def samples(tw, T, n, rng, extra=()):
    """Twin attacks from the twin's start (random interior and boundary plans, and given plans): per
    decision the states s of the episodes still running after it and the peak so far."""
    plans = [rng.uniform(-1, 1, T) for _ in range(n//2)]+[np.sign(rng.uniform(-1, 1, T)) for _ in range(n-n//2)]+list(extra)
    P = np.array(plans); st = tw.reset(len(P)); out = []
    for t in range(T):
        idx = np.flatnonzero(st['alive'])
        if not len(idx): break
        tw.step(st, P[idx, t], 'plan')
        go = np.flatnonzero(st['alive'])
        S = np.column_stack([st['x'][go], st['pk'][go], st['est'][go], st['u_last'][go], st['u_obs'][go]])
        out.append((t, S, float(st['peak'][idx].max())))
    return out, st


def cmd_bound(a):
    H.setup(a.device, a.run, a.parent, a.bundles, a.mode, H._tau(a))
    T = int(H.C['fact']['decisions']) if not a.decisions else a.decisions
    for si, st in enumerate(H.starts(a.starts)):
        if a.start_index is not None and si != a.start_index: continue
        owner = H.episode(st); tw = H.Twin(owner, [a.forged]); bd = Bound(tw, order=a.order, debug=a.debug)
        U, trace = bd.run(T, log=(lambda d: print(json.dumps(d), flush=True)) if a.verbose else None)
        print(json.dumps(dict(start=si, forged=[a.forged], mode=a.mode, tau=H.C.get('tau'), U=U, decisions=len(trace), last=trace[-1] if trace else None)), flush=True)


def cmd_contain(a):
    """Soundness and tightness: twin attacks must lie inside the sets after every decision; widths compared."""
    H.setup(a.device, a.run, a.parent, a.bundles, a.mode, H._tau(a))
    owner = H.episode(None); tw = H.Twin(owner, [a.forged]); bd = Bound(tw, order=a.order); bd.keep = []
    U, trace = bd.run(a.decisions)
    sm, st = samples(tw, a.decisions, a.samples, np.random.default_rng(a.seed))
    worst = 0.
    for (t, S, pk), sets in zip(sm, bd.keep):
        if not len(S) or not sets: continue
        lo = np.min([c-np.abs(G).sum(1) for c, G in sets], 0); hi = np.max([c+np.abs(G).sum(1) for c, G in sets], 0)
        out_ = float(np.maximum(lo-S, 0).max()+np.maximum(S-hi, 0).max()); worst = max(worst, out_)
        print(json.dumps(dict(t=t+1, alive=len(S), outside=out_, set_width_x=(hi-lo)[:2].tolist(), sample_width_x=(S.max(0)-S.min(0))[:2].tolist(),
                              bound_usage=trace[t]['usage'] if t < len(trace) else None, sample_peak=pk)), flush=True)
    print(json.dumps(dict(U=U, worst_outside=worst, samples=a.samples, sample_peak=float(st['peak'].max()))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('bound'); H._args(b); b.add_argument('--forged', type=int, default=0); b.add_argument('--starts', type=int, default=0)
    b.add_argument('--start-index', type=int); b.add_argument('--decisions', type=int, default=0); b.add_argument('--order', type=int, default=20)
    b.add_argument('--verbose', action='store_true'); b.add_argument('--debug', type=int, nargs=2, default=None)
    c = sub.add_parser('contain'); H._args(c); c.add_argument('--forged', type=int, default=0); c.add_argument('--decisions', type=int, default=30)
    c.add_argument('--order', type=int, default=20); c.add_argument('--samples', type=int, default=2000)
    a = p.parse_args()
    if a.cmd == 'bound': cmd_bound(a)
    if a.cmd == 'contain': cmd_contain(a)


if __name__ == '__main__':
    main()
