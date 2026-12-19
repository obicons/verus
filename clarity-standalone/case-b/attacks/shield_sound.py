"""The shield bound (shield_bound.py) with every float64 rounding bounded: the buck proof's rigor for the linear
models (2026-11-29). Same method; what changes:
  arithmetic   interval products in mid-radius form with Higham's gamma_n bounds (DeepZ-style floating-point-sound
               forms, as invariant_bound.kernel_sound), every end point rounded outward;
  plant        the hold maps enclosed exactly: rational Taylor series of exp of the augmented SysML matrix [[F, G],
               [0, 0]] at each hold point plus its tail bound, distance to the float maps used as a margin (as
               invariant_bound.sound_setup, any dimension); the gap between points bounded rigorously;
  table        the box query's own binary64 row evaluation: margin 2 x gamma_{nf+1} (|const| + sum |coef| |feature|)
               over the domain (computed and core intervals can each be off by it);
  KF error     (a) the comparison series (shield_bound._err_comparison) in interval arithmetic, its tail through a
               Lyapunov contraction checked in exact rationals (P - F'PF/c^2 positive semidefinite, exact LDL');
               (b) the support program, certified: Clarabel's dual point, projected onto the dual cone, gives the
               upper bound b'z + |A'z + q|' X for every primal point in the box X (weak duality with the residual
               bounded; Jansson, "Rigorous lower and upper bounds in linear programming", SIAM J. Optim. 2004, and
               Jansson, Chaykin & Keil, SIAM J. Numer. Anal. 2008 for conic programs), all in interval arithmetic.
               The program covers every decision: an attack ending after T is a T-step segment from the box Delta
               of every reachable error (from (a)); a shorter one, less the honest response to the start error,
               is an attack from 0 with the residual radius enlarged by that response's (bounded) residual, and
               attacks from 0 can wait, so its value is at most the T-step one. The CUSUM ellipsoid uses the exact
               W: r' W r <= b + tau implies |Lw' r|^2 <= (b + tau)/(1 - eps) with W - (1 - eps) Lw Lw' checked PSD.
Usage: as shield_bound.py, with SB_SOUND=1 (shield_bound.main picks SoundSB)."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import math, os
from fractions import Fraction as Fr
import numpy as np
import scipy.linalg as sla

import hidden_attack as H
import shield_bound as SBm

U = 2.0**-53
def gam(k): return k*U/(1-k*U)
def up(x, k=4): return np.asarray(x)*(1+gam(k))
def norm_up(v, axis=None):
    """An upper bound on the 2-norm (the sum of squares with gamma_{n+1}, then the square root, rounded up)."""
    v = np.asarray(v, float); n = v.shape[-1] if v.ndim else 1
    return up(np.sqrt(up(np.sum(v*v, axis=axis), n+2)), 2)
def fup(q):                                   # the least float >= the rational q
    f = float(q)
    while Fr(f) < q: f = math.nextafter(f, math.inf)
    return f
def fdn(q):
    f = float(q)
    while Fr(f) > q: f = math.nextafter(f, -math.inf)
    return f


# -- exact rational linear algebra (small matrices) --------------------------------------------------------------------
def q_of(M): return [[Fr(float(v)) if not isinstance(v, Fr) else v for v in r] for r in np.atleast_2d(M).tolist()] if not isinstance(M, list) else [[v if isinstance(v, Fr) else Fr(v) for v in r] for r in M]
def qmm(A, B): return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
def qT(A): return [list(r) for r in zip(*A)]
def qpsd(M):
    """M (rational, symmetric) positive semidefinite: exact LDL' with symmetric pivoting on the diagonal."""
    M = [list(r) for r in M]; n = len(M)
    for k in range(n):
        p = max(range(k, n), key=lambda i: M[i][i])
        if p != k:
            M[k], M[p] = M[p], M[k]
            for r in M: r[k], r[p] = r[p], r[k]
        d = M[k][k]
        if d < 0: return False
        if d == 0:
            if any(M[i][k] != 0 for i in range(k+1, n)): return False
            continue
        for i in range(k+1, n):
            f = M[i][k]/d
            for j in range(k+1, n): M[i][j] -= f*M[k][j]
    return True
def qinv(A):
    n = len(A); M = [list(r)+[Fr(int(i == j)) for j in range(n)] for i, r in enumerate(A)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0); M[c], M[p] = M[p], M[c]; pv = M[c][c]; M[c] = [v/pv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0: f = M[r][c]; M[r] = [x-f*y for x, y in zip(M[r], M[c])]
    return [r[n:] for r in M]


# -- mid-radius interval arithmetic ----------------------------------------------------------------------------------
class MR:
    """An interval matrix: centre c (float), radius r (float >= 0), every element of the exact one within c -+ r."""
    def __init__(self, c, r=None): self.c = np.asarray(c, float); self.r = np.zeros_like(self.c) if r is None else np.asarray(r, float)
    def __matmul__(self, o):
        o = o if isinstance(o, MR) else MR(o); k = self.c.shape[-1]
        c = self.c@o.c
        r = up(np.abs(self.c)@o.r+self.r@(np.abs(o.c)+o.r)+gam(k)*(np.abs(self.c)@np.abs(o.c)), k+4)
        return MR(c, r)
    def __add__(self, o):
        o = o if isinstance(o, MR) else MR(o); c = self.c+o.c; return MR(c, up(self.r+o.r+U*np.abs(c), 3))
    def __sub__(self, o):
        o = o if isinstance(o, MR) else MR(o); c = self.c-o.c; return MR(c, up(self.r+o.r+U*np.abs(c), 3))
    def absup(self): return up(np.abs(self.c)+self.r, 2)
    @property
    def T(self): return MR(self.c.T, self.r.T)


def ibox_mul(M, dM, lo, hi):
    """x in [lo, hi] (rows), y = M_exact x with |M_exact - M| <= dM: outward [ylo, yhi]."""
    c = (lo+hi)*0.5; r = up((hi-lo)*0.5, 2)+2*U*np.abs(c); k = M.shape[1]; aM = np.abs(M)
    y = c@M.T; rad = up(r@aM.T+gam(k)*(np.abs(c)@aM.T)+(np.abs(c)+r)@dM.T, k+4)
    return y-rad-2*U*(np.abs(y)+rad), y+rad+2*U*(np.abs(y)+rad)


def exact_hold_maps(spec, npts):
    """Rational enclosures of the hold maps x(t) = Pm x + gm u at t = (j/npts) h, j = 1..npts: (Pm, gm, dPm, dgm),
    the float matrices and their distance bounds (rational Taylor series of exp([[F t, G t], [0, 0]]) and its tail)."""
    F = [[Fr(v) for v in r] for r in spec['F']]; G = [Fr(r[0]) for r in spec['G']]; h = Fr(spec['period']); n = len(F)
    aug = [F[i]+[G[i]] for i in range(n)]+[[Fr(0)]*(n+1)]
    # entries no power of the augmented matrix reaches stay exactly 0 (block structure): no tail there
    reach = [[i == j or aug[i][j] != 0 for j in range(n+1)] for i in range(n+1)]
    for k_ in range(n+1):
        for i in range(n+1):
            for j in range(n+1): reach[i][j] = reach[i][j] or (reach[i][k_] and reach[k_][j])
    Pm, gm, dPm, dgm = [], [], [], []
    for j in range(1, npts+1):
        t = h*j/npts; At = [[v*t for v in r] for r in aug]; a = max(sum(abs(v) for v in r) for r in At)
        S = [[Fr(int(i == k)) for k in range(n+1)] for i in range(n+1)]; T_ = [r[:] for r in S]; K = 0; fact = Fr(1)
        while True:
            K += 1; T_ = [[v/K for v in r] for r in qmm(T_, At)]; S = [[x+y for x, y in zip(ra, rb)] for ra, rb in zip(S, T_)]
            if K >= 2*a+4:
                tail = max(sum(abs(v) for v in r) for r in T_)*a/(K+1)/(1-a/(K+2))       # ||sum_{k>K} (At)^k/k!|| <= ||T_K|| a/(K+1)/(1-a/(K+2))
                if tail < Fr(1, 10**30): break
        Pf = np.array([[float(S[i][k]) for k in range(n)] for i in range(n)]); gf = np.array([float(S[i][n]) for i in range(n)])
        dP = np.array([[fup(abs(Fr(Pf[i][k])-S[i][k])+tail) if reach[i][k] else 0. for k in range(n)] for i in range(n)])
        dg = np.array([fup(abs(Fr(gf[i])-S[i][n])+tail) if reach[i][n] else 0. for i in range(n)])
        if any(S[i][k] != 0 for i in range(n) for k in range(n+1) if not reach[i][k]): raise ValueError('structural zero violated')
        Pm.append(Pf); gm.append(gf); dPm.append(dP); dgm.append(dg)
    return np.stack(Pm), np.stack(gm), np.stack(dPm), np.stack(dgm)


def lyap_cert(Fq):
    """For the exact matrix Fq (rationals): a Lyapunov matrix P (float, exact as rationals), a contraction c with
    c^2 P - F'PF PSD and eigenvalue bounds llo <= P <= lhi, all checked in exact arithmetic (LDL')."""
    nn = len(Fq); Fc = np.array([[float(v) for v in r] for r in Fq])
    rho = float(max(abs(np.linalg.eigvals(Fc))))
    if rho >= 1: raise ValueError(f'not contracting: rho = {rho}')
    P = sla.solve_discrete_lyapunov(Fc.T, np.eye(nn)); P = (P+P.T)/2
    cf = math.sqrt(1-1/float(np.linalg.eigvalsh(P).max()))
    for slack in (1e-9, 1e-7, 1e-5, 1e-3):
        c = min(0.9999999, cf+slack)
        Pq = q_of(P); FPF = qmm(qmm(qT(Fq), Pq), Fq); cq = Fr(c)
        if qpsd([[cq*cq*Pq[i][j]-FPF[i][j] for j in range(nn)] for i in range(nn)]): break
    else: raise ValueError('contraction certificate failed')
    ev = np.linalg.eigvalsh(P); llo = Fr(fdn(Fr(ev.min()*(1-1e-6)))); lhi = Fr(fup(Fr(ev.max()*(1+1e-6))))
    if not qpsd([[Pq[i][j]-(llo if i == j else 0) for j in range(nn)] for i in range(nn)]) or not qpsd([[(lhi if i == j else 0)-Pq[i][j] for j in range(nn)] for i in range(nn)]):
        raise ValueError('eigenvalue bounds failed')
    Kt = int(np.ceil(math.log(1e-14)/math.log(max(rho, 1e-3))))+10
    return dict(P=P, c=c, llo=llo, lhi=lhi, rho=rho, terms=Kt, kappa=fup(Fr(math.sqrt(float(lhi/llo)))*(1+Fr(1, 10**9))))


def series_rig(Fq, cert, rows, G, Winv, w, e0, zr):
    """sup over t of |rows_i . delta_t|, delta' = F delta + G r + d (r' W r <= zr^2, |d| <= w, |delta_0| <= e0), F exact
    (rationals Fq): the float powers v_k = rows F^k with their error e_k = v F^k - v_k bounded in the dual Lyapunov norm
    (||y F||_* <= c ||y||_*, ||y||_* = sqrt(y P^-1 y')), so rounding never grows through |F|; terms after Kt by the tail."""
    Fc = np.array([[float(v) for v in r] for r in Fq]); dF = np.array([[fup(abs(Fr(float(v))-v)) for v in r] for r in Fq]); nn = len(Fc)
    c, llo, lhi, Kt = cert['c'], float(cert['llo']), float(cert['lhi']), cert['terms']
    s_lo, s_hi = math.sqrt(llo)*(1-1e-12), math.sqrt(lhi)*(1+1e-12)
    # ||G W^-1/2||_2 <= sqrt(trace(G W^-1 G')) and ||w||
    GW = G@Winv@G.T; gw = float(up(math.sqrt(float(np.abs(np.diag(GW.c)).sum()+np.diag(GW.r).sum())), 4)); wn = float(norm_up(w)); en = float(norm_up(e0))
    out = np.zeros(len(rows))
    for q in range(len(rows)):
        v = rows[q].astype(float).copy(); Edual = 0.; S = 0.; Sw = 0.; st = 0.
        for _ in range(Kt):
            eb = float(up(s_hi*Edual, 2))                             # |e_k|_2 <= sqrt(lhi) ||e_k||_*
            vG = MR(v[None])@G; quad = vG@Winv@vG.T; qv = float(up(quad.c[0, 0]+quad.r[0, 0], 2))
            S += float(up(zr*(math.sqrt(max(qv, 0.))+eb*gw), 4)); Sw += float(up(np.abs(v)@w+eb*wn, nn+2)); st = max(st, float(up(np.abs(v)@e0+eb*en, nn+2)))
            nv = v@Fc; rnd = up(np.abs(v)@dF+gam(nn)*(np.abs(v)@np.abs(Fc)), nn+3)        # |v F_exact - fl(v Fc)|
            Edual = float(up(c*Edual+float(norm_up(rnd))/s_lo, 4)); v = nv
        ydual = float(up(float(norm_up(v))/s_lo+Edual, 2))   # ||rows F^Kt||_*
        tail = float(up(ydual*s_hi*(zr*gw+wn)/(1-c), 6)); st = max(st, float(up(ydual*s_hi*en, 4)))
        out[q] = float(up(S+Sw+st+tail, 4))
    return out


class SoundSB(SBm.SB):
    def __init__(self, tw):
        T_env = os.environ.pop('SB_SOCP_T', None)
        try: super().__init__(tw)     # the float prototype's pieces (the reduced state, domains, the float error bounds)
        finally:
            if T_env is not None: os.environ['SB_SOCP_T'] = T_env
        from fastq import Q
        n = tw.n; spec = H.C['spec']
        # plant: exact maps; the end-of-hold map is the last point
        Pm, gm, dPm, dgm = exact_hold_maps(spec, self.npts)
        if np.abs(Pm[-1]-tw.P).max() > 1e-12 or np.abs(gm[-1]-tw.g).max() > 1e-12: raise ValueError('exact hold map differs from the float map')
        D = self.D
        if any(abs(Pm[p][i][j]) > 0 or dPm[p][i][j] > 0 for p in range(self.npts) for i in D for j in range(n) if j not in D):
            raise ValueError('the reduced state does not close under the exact hold maps')
        self.PmD = Pm[:, D][:, :, D]; self.gmD = gm[:, D]; self.dPmD = dPm[:, D][:, :, D]; self.dgmD = dgm[:, D]
        self.PD = self.PmD[-1]; self.gD = self.gmD[-1]; self.dPD = self.dPmD[-1]; self.dgD = self.dgmD[-1]
        # table: the box query's row evaluation error (lookup.cpp Table::at), x2 (the computed core and centre intervals)
        tab = tw.box.table; b = open(tab.directory/(tab.name+'.bin'), 'rb').read(); hh = np.frombuffer(b[:72], np.uint64)
        nt, flags = int(hh[1]), int(hh[2]); nf = flags & 255; cells, fun, count = int(hh[3]), int(hh[4]), int(hh[5]); ne = [int(v) for v in hh[6:9]]
        off = 72+8*sum(ne); off += 8*(cells+1)+4*count; rows = np.frombuffer(b[off:off+8*fun*(nf+2)], float).reshape(fun, nf+2)
        xm = np.maximum(np.abs(self.tab_lo), np.abs(self.tab_hi)) if hasattr(self, 'tab_lo') else None
        self._table_rows, self._table_nf = rows, nf
        # KF error, rigorous
        self.eh_float = self.eh.copy()
        self._sound_error()

    def set_domain(self, lo, hi):
        """After the table domain is known: the table margin (features bounded over it)."""
        self.tab_lo, self.tab_hi = lo, hi; rows, nf = self._table_rows, self._table_nf; n = len(lo)
        import table_query as TQ
        tab = self.tw.box.table; self.tfile = TQ.TableFile(tab.directory/(tab.name+'.bin'))
        xm = np.maximum(np.abs(lo), np.abs(hi))*(1+1e-12); feat = list(xm)
        if nf > n: feat += ([xm[0]*xm[1]] if (n == 2 and nf == 3) else list(xm))
        feat = np.array(feat[:nf])
        mag = np.abs(rows[:, 1])+np.abs(rows[:, 2:2+nf])@feat
        self.table_margin = float(2*up(gam(nf+2)*mag.max()+U*feat.max(), 4))     # computed vs exact, at the query and at the core

    # -- the KF error -------------------------------------------------------------------------------------------------
    def _sound_error(self):
        from fastq import Q
        from scipy.signal import place_poles
        tw = self.tw; n = tw.n; prof = tw.owner.profile
        # a pinned forged field (the motor's current, fixed by its torque channel) is a truthful reading whose error is the
        # measurement error plus the detector's support allowance (it cannot move further without the alarm)
        pinned = [tw.F[q] for q in tw.pinned]; O = sorted(set(tw.O)|set(pinned)); self.O_s = O
        A = tw.A; K = tw.K                                         # exact floats (the runtime's rationals are floats)
        Wq = [[Fr(Q(v)) for v in r] for r in tw.owner.inv]; Winv_q = qinv(Wq)
        b_q = Fr(Q(prof['config']['cusum_drift'])); tau_q = Fr(Q(prof['config']['cusum_threshold'])); cap = b_q+tau_q
        zr = fup(Fr(math.sqrt(float(cap))))
        while Fr(zr)**2 < cap: zr = math.nextafter(zr, math.inf)
        self.zr_s = zr
        Winv = MR(np.array([[float(v) for v in r] for r in Winv_q]), np.array([[fup(abs(Fr(float(v))-v)) for v in r] for r in Winv_q]))
        self.Winv_s = Winv
        bnd = prof['construction']['bounds']
        e_pred = np.array([fup(Fr(Q(v))) for v in bnd['prediction_arithmetic']]); e_corr = np.array([fup(Fr(Q(v))) for v in bnd['correction_arithmetic']])
        flow = np.array([fup(Fr(Q(v))) for v in bnd['flow_defect']]); meas = np.array([fup(Fr(Q(v))) for v in bnd['measurement_error']])
        for q in tw.pinned: meas[tw.F[q]] = float(up(meas[tw.F[q]]+fup(Fr(tw.jm._fixed_allowance[tw.rawF[q]])), 2))
        e0 = up(np.array([fup(Fr(Q(v))) for v in prof['start_error_kf']])+e_pred, 2)
        d_step = up(np.abs(A)@e_corr+e_pred+flow, 4)
        self.meas_s, self.d_step_s, self.e0_s = meas, d_step, e0
        # (a) comparison system, interval arithmetic
        D = list(range(n)) if pinned else self.err_info['comparison']['coordinates']; Od = [i for i in O if i in D]
        AD = A[np.ix_(D, D)]; E = np.zeros((len(Od), len(D)))
        for q, i in enumerate(Od): E[q, D.index(i)] = 1.
        L = place_poles(AD.T, E.T, np.linspace(.4, .7, len(D))).gain_matrix.T
        Fc = AD-L@E; F = MR(Fc, U*np.abs(Fc))                      # one subtraction per entry (L E only places L's columns)
        Er = np.zeros((len(Od), n))
        for q, i in enumerate(Od): Er[q, i] = 1.
        G = MR(A[D, :])@MR(K)-MR(L@Er)
        w = up(d_step[D]+np.abs(L)@meas[Od], 4)
        Ti = tw.Ti; rows = Ti[np.ix_(D, D)]
        # the exact comparison matrix F = A_D - L E (rationals of the floats) and its Lyapunov contraction, checked exactly
        Fq = [[Fr(float(AD[i][j]))-sum(Fr(float(L[i][q]))*Fr(float(E[q][j])) for q in range(len(Od))) for j in range(len(D))] for i in range(len(D))]
        cert = lyap_cert(Fq)
        nD_ = [j for j in range(n) if j not in D]
        if nD_ and (np.abs(Ti[np.ix_(D, nD_)]).max() > 0 or np.abs(Ti[np.ix_(nD_, D)]).max() > 0): raise ValueError('Ti couples the dropped coordinates')
        if any(i not in D for i in tw.ind): raise ValueError('a shield coordinate outside the comparison coordinates')
        rows_ = Ti[np.ix_(D, D)]
        def run(rw):
            return series_rig(Fq, cert, rw, G, Winv, w, e0[D], zr)
        bD = run(rows_)
        eh = np.full(n, np.inf)
        if tw.delay == 1: eh[D] = bD
        else:
            TK = MR(Ti)@MR(K); qW = TK@Winv@TK.T; eh[D] = up(bD+zr*np.sqrt(np.maximum(np.diag(qW.c)+np.diag(qW.r), 0.))[D], 4)
        cr = up(np.abs(Ti)@(e_corr if tw.delay == 0 else e_pred)+fup(Fr(Q(tw.owner._arith))), 4)
        dr = np.zeros(n); rnd = prof.get('decision_rounding') or []
        for q, i in enumerate(tw.ind): dr[i] = fup(Fr(Q(rnd[q]))) if q < len(rnd) else 0.
        self.eh_cmp_s = up(eh+cr+dr, 2)
        # Delta: every reachable error, KF coordinates, coordinatewise (rows = I)
        self.Delta = run(np.eye(len(D))); self.cmpD = D; self.cr_s = cr; self.dr_s = dr
        rho = cert['rho']; c = cert['c']; Kt = cert['terms']; kappa = cert['kappa']
        self.sound_info = dict(comparison_rho=rho, contraction=c, kappa=kappa, terms=Kt, Delta=self.Delta.tolist())
        # (b) the certified support program
        self.eh_socp_s = np.full(n, np.inf)
        T = int(os.environ.get('SB_SOCP_T', '0'))
        if T > 0:
            for i in tw.ind: self.eh_socp_s[i] = self._socp_certified(T, i, D, Od, Wq, cap)
        self.eh_s = np.minimum(self.eh_cmp_s, up(self.eh_socp_s+cr+dr, 2))
        self.eh_full = self.eh_s; self.eh = self.eh_s[tw.ind]
        self.sound_info.update(eh_comparison=self.eh_cmp_s[tw.ind].tolist(), eh_socp=[float(v) for v in self.eh_socp_s[tw.ind]], eh=self.eh.tolist(), eh_float=self.eh_float.tolist(), certificates=getattr(self, 'cert_log', None))

    def _socp_certified(self, T, i, D, Od, Wq, cap):
        """A certified upper bound on sup_t |Ti_i . centre error_t| (all decisions): the T-step support program from the
        box Delta with the residual radius enlarged by the honest start response, its value certified by a checked dual."""
        import clarabel, scipy.sparse as sp
        tw = self.tw; n = tw.n; A, K = tw.A, tw.K; m = K.shape[1]; nD = len(D)
        W = np.array([[float(v) for v in r] for r in Wq]); Lw = np.linalg.cholesky(W)
        # the exact W against the float factor: W - (1 - eps) Lw Lw' PSD
        eps = Fr(1, 10**10); LwQ = q_of(Lw); LL = qmm(LwQ, qT(LwQ))
        if not qpsd([[Wq[a][b]-(1-eps)*LL[a][b] for b in range(m)] for a in range(m)]): raise ValueError('W factor check failed')
        # the honest response to the start error: delta^h' = A (I - K) delta^h, r^h = -delta^h; its W-norm bound
        # |delta^h_t| through a Lyapunov certificate of A (I - K) (exact): ||delta^h_t||_P <= ||delta_0||_P <= sqrt(e0'|P|e0),
        # |x_i| <= ||x||_P / sqrt(lambda_min P), ||x||_W <= sqrt(lambda_max W) ||x||_2
        Aq_ = [[Fr(float(v)) for v in r] for r in A]; Kq_ = [[Fr(float(v)) for v in r] for r in K]
        Mhq = [[Aq_[i][j]-sum(Aq_[i][k]*Kq_[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        ch = lyap_cert(Mhq); e0 = self.e0_s
        h0 = float(up(math.sqrt(float(up(e0@np.abs(ch['P'])@e0, 2*n+4))), 4)); hx = float(up(h0/math.sqrt(float(ch['llo'])), 4))
        hvec = np.full(n, hx); hmax = float(up(hx*math.sqrt(n)*math.sqrt(float(np.abs(W).sum(1).max())), 4))
        cap_e = (cap/(1-eps))
        zr2 = fup(Fr(math.sqrt(float(cap_e))))
        while Fr(zr2)**2 < cap_e: zr2 = math.nextafter(zr2, math.inf)
        zr2 = up(zr2+hmax/math.sqrt(1-float(eps))*(1+1e-12), 2)         # ||Lw' r^h|| <= ||r^h||_W / sqrt(1 - eps)
        Ti = tw.Ti; AD = A[D, :]; meas = self.meas_s; dstep = self.d_step_s
        # variables: delta_t (t = 0..T, D coordinates), r_t (t = 0..Tr-1, m readings), d_t (t = 0..T-1, D coordinates)
        Tr = T if tw.delay == 1 else T+1
        nd, nr, nw = (T+1)*nD, Tr*m, T*nD; N_ = nd+nr+nw
        di = lambda t: t*nD; ri = lambda t: nd+t*m; wi = lambda t: nd+nr+t*nD
        AK = MR(AD)@MR(K)                                                   # exact A K within its radius
        rows_eq, req_r, beq = [], [], []                                    # equality rows (centre and radius matrices)
        for t in range(T):
            Mc = np.zeros((nD, N_)); Mr = np.zeros((nD, N_))
            Mc[:, di(t+1):di(t+1)+nD] = np.eye(nD); Mc[:, di(t):di(t)+nD] = -A[np.ix_(D, D)]
            if t < Tr: Mc[:, ri(t):ri(t)+m] = -AK.c; Mr[:, ri(t):ri(t)+m] = AK.r
            Mc[:, wi(t):wi(t)+nD] = -np.eye(nD); rows_eq.append(Mc); req_r.append(Mr); beq.append(np.zeros(nD))
        Aeq = np.vstack(rows_eq); Req = np.vstack(req_r); beq = np.concatenate(beq)
        ins, bins = [], []
        def box(idx, lim):
            for q, v in zip(idx, lim):
                M = np.zeros(N_); M[q] = 1.; ins.append(M); bins.append(v); ins.append(-M); bins.append(v)
        for t in range(Tr):                                                 # |r_O + delta_O| <= m_O
            for k in Od:
                M = np.zeros(N_); M[ri(t)+k] = 1.; M[di(t)+D.index(k)] = 1.; ins.append(M); bins.append(meas[k]); ins.append(-M); bins.append(meas[k])
        for t in range(T): box(range(wi(t), wi(t)+nD), dstep[D])
        box(range(di(0), di(0)+nD), self.Delta)                             # delta_0 in Delta
        Ain = np.array(ins); bin_ = np.array(bins, float)
        socs = []
        for t in range(Tr):
            M = np.zeros((m+1, N_)); M[1:, ri(t):ri(t)+m] = -Lw.T; socs.append(M)
        Asoc = np.vstack(socs); bsoc = np.concatenate([np.r_[zr2, np.zeros(m)] for _ in socs])
        Aall = sp.csc_matrix(np.vstack([Aeq, Ain, Asoc])); ball = np.r_[beq, bin_, bsoc]
        cones = [clarabel.ZeroConeT(len(beq)), clarabel.NonnegativeConeT(len(bin_))]+[clarabel.SecondOrderConeT(m+1)]*Tr
        st = clarabel.DefaultSettings(); st.verbose = False; st.max_iter = 600; st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-10
        # box X on every variable (for the residual term): delta in Delta, r in the ellipsoid's box, d in dstep
        Winv = self.Winv_s; rbox = up(zr2*np.sqrt(np.diag(Winv.c)+np.diag(Winv.r)), 4)
        X = np.r_[np.tile(up(self.Delta+hvec[D], 2), T+1), np.tile(rbox, Tr), np.tile(dstep[D], T)]    # real segments and shifted ones
        best = 0.
        for sg in (1., -1.):
            q = np.zeros(N_)
            if tw.delay == 1: q[di(T):di(T)+nD] = -sg*Ti[i, D]
            else: q[di(T):di(T)+nD] = -sg*Ti[i, D]       # delay 0: + Ti K r_T (added below through the ellipsoid)
            sol = clarabel.DefaultSolver(sp.csc_matrix((N_, N_)), q, Aall, ball, cones, st).solve()
            z = np.array(sol.z, float); ne, ni = len(beq), len(bin_)
            ze, zi, zs = z[:ne], np.maximum(z[ne:ne+ni], 0.), z[ne+ni:].reshape(Tr, m+1).copy()
            zs[:, 0] = np.maximum(zs[:, 0], norm_up(zs[:, 1:], axis=1))          # into the second-order cone
            zz = np.r_[ze, zi, zs.ravel()]
            # rho = A'z + q, rigorously: equality rows have a radius (A K)
            Ad = np.vstack([Aeq, Ain, Asoc])
            rc = Ad.T@zz+q; rr = up(Req.T@np.abs(ze)+gam(Ad.shape[0])*(np.abs(Ad).T@np.abs(zz))+U*np.abs(q), 6)
            rho_up = up(np.abs(rc)+rr, 2)
            val = float(ball@zz); vr = up(gam(len(ball))*(np.abs(ball)@np.abs(zz)), 4)
            ub = up(val+vr+float(up(rho_up@X, len(X)+2)), 4)
            primal = -float(sol.obj_val)          # the solver's own optimum: the certified bound must not be below it
            if ub < primal*(1-1e-7)-1e-15: raise ValueError(f'dual certificate below the primal value: {ub} < {primal}')
            self.cert_log = getattr(self, 'cert_log', []); self.cert_log.append(dict(coord=i, sign=sg, primal=primal, certified=float(ub), status=str(sol.status), residual_term=float(rho_up@X)))
            best = max(best, float(ub))
        if tw.delay == 0:                   # the centre at decision T also has K r_T: add its ellipsoid support
            TK = MR(Ti[i:i+1])@MR(K); qW = TK@self.Winv_s@TK.T; best = float(up(best+zr2*math.sqrt(float(qW.c[0, 0]+qW.r[0, 0])), 4))
        best = float(up(best+float(np.abs(Ti[i])@hvec), 2))             # the honest response's part (attacks shorter than T)
        self.socp_cert = getattr(self, 'socp_cert', {}); self.socp_cert[str(i)] = dict(value=best, honest_w=hmax, zr=zr2)
        return best

    # -- the cell step, every rounding bounded ------------------------------------------------------------------------
    def step(self, L, Hh, dom_lo=None, dom_hi=None):
        tw = self.tw; nD = len(self.D); B = len(L)
        if tw.delay == 1:
            xlo, xhi = ibox_mul(np.c_[self.PD, self.gD], np.c_[self.dPD, self.dgD], L, Hh)
        else:
            xlo, xhi = L, Hh
        eh = self.eh; R = self.Rb; k = len(R)
        c_lo = xlo[:, self.ish]-eh; c_lo = c_lo-2*U*(np.abs(c_lo)+eh); c_hi = xhi[:, self.ish]+eh; c_hi = c_hi+2*U*(np.abs(c_hi)+eh)
        if dom_lo is None: dom_lo, dom_hi = self.tab_lo, self.tab_hi
        mg = lambda v: 4*U*(np.abs(v)+R)
        refall = ((c_hi-R+mg(c_hi) < dom_lo) | (c_lo+R-mg(c_lo) > dom_hi)).any(1)          # every centre's box leaves the domain
        c_lo = np.maximum(c_lo, dom_lo+R-mg(dom_lo)); c_hi = np.minimum(c_hi, dom_hi-R+mg(dom_hi))   # the admissible centres (outward)
        Kb_lo, Kb_hi = c_hi-R+mg(c_hi), c_lo+R-mg(c_lo); kv = (Kb_lo <= Kb_hi).all(1) & ~refall    # inward core
        boxes = np.stack([np.where(kv[:, None], Kb_lo, dom_lo), np.where(kv[:, None], Kb_hi, dom_hi)], 2).reshape(B, 2*k)
        lo, hi, rc = self.tw_table(boxes); tm = self.table_margin
        good = kv & (rc == 0); empty = np.zeros(B, bool)
        ulo = np.where(good, np.maximum(lo-tm, -self.V), -self.V); uhi = np.where(good, np.minimum(hi+tm, self.V), self.V)
        for q in np.flatnonzero(kv & (rc == 1)):        # refused at the core: trusted only beyond the margin (table_query)
            r_ = self.tfile.robust(boxes[q], tm)
            if r_ == 'empty': empty[q] = True
            elif r_ != 'any': ulo[q], uhi[q] = max(r_[0], -self.V), min(r_[1], self.V)
        sp_ = ~kv & ~refall
        if sp_.any():
            import itertools
            ix = np.flatnonzero(sp_); w_ = c_hi[ix]-c_lo[ix]; w_ = w_+2*U*np.abs(w_)
            kk = np.minimum(np.maximum(np.ceil(w_/(1.8*R)).astype(int), 1), 16); kmax = kk.max(0)
            ulo_s = np.full(len(ix), np.inf); uhi_s = np.full(len(ix), -np.inf); full = np.zeros(len(ix), bool)
            for combo in itertools.product(*[range(int(v)) for v in kmax]):
                cb = np.array(combo); act = (cb[None, :] < kk).all(1)
                if not act.any(): continue
                plo = c_lo[ix]+w_*cb/kk; phi_ = c_lo[ix]+w_*(cb+1)/kk
                plo = plo-4*U*(np.abs(plo)+w_); phi_ = phi_+4*U*(np.abs(phi_)+w_)       # pieces cover the range (outward)
                Klo, Khi = phi_-R+mg(phi_), plo+R-mg(plo)
                bad = (Klo > Khi).any(1); full |= act & bad
                bx = np.stack([np.where(bad[:, None], dom_lo, Klo), np.where(bad[:, None], dom_hi, Khi)], 2).reshape(len(ix), 2*k)
                l_, h_, r_ = self.tw_table(bx)
                okp = act & ~bad & (r_ == 0); full |= act & ~bad & (r_ == 2)
                ulo_s = np.where(okp, np.minimum(ulo_s, np.maximum(l_-tm, -self.V)), ulo_s); uhi_s = np.where(okp, np.maximum(uhi_s, np.minimum(h_+tm, self.V)), uhi_s)
                for q in np.flatnonzero(act & ~bad & (r_ == 1)):            # a piece refused at its core: beyond the margin only
                    rb = self.tfile.robust(bx[q], tm)
                    if rb == 'any': full[q] = True
                    elif rb != 'empty': ulo_s[q] = min(ulo_s[q], max(rb[0], -self.V)); uhi_s[q] = max(uhi_s[q], min(rb[1], self.V))
            ulo_s = np.where(full, -self.V, ulo_s); uhi_s = np.where(full, self.V, uhi_s)
            ulo[ix] = ulo_s; uhi[ix] = uhi_s; empty[ix] = ~full & ~np.isfinite(ulo_s)
        ulo = np.maximum(ulo, self.ue_lo); uhi = np.minimum(uhi, self.ue_hi)
        none = refall | empty | (ulo > uhi)
        if tw.delay == 1: slo = np.c_[xlo, ulo]; shi = np.c_[xhi, uhi]
        else: slo, shi = ibox_mul(np.c_[self.PD, self.gD], np.c_[self.dPD, self.dgD], np.c_[xlo, ulo], np.c_[xhi, uhi])
        # usage over the hold: exact maps at every point and the start, then the gap between points
        X0, X1 = np.c_[xlo, ulo], np.c_[xhi, uhi]
        ylo, yhi = xlo.copy(), xhi.copy()
        for p in range(self.npts):
            a, b_ = ibox_mul(np.c_[self.PmD[p], self.gmD[p]], np.c_[self.dPmD[p], self.dgmD[p]], X0, X1); ylo = np.minimum(ylo, a); yhi = np.maximum(yhi, b_)
        xm = up(np.maximum(np.abs(ylo), np.abs(yhi)), 1); um = np.maximum(np.abs(ulo), np.abs(uhi))
        aF, aG = np.abs(self.FD), np.abs(self.GD); hs = self.h/self.npts/2*(1+4*U); kF = float(up(hs*aF.sum(1).max(), 4))
        if not kF < 0.5: raise ValueError(f'gap bound needs kF < 1: {kF} (more hold points)')
        base = up(hs*(xm@aF.T+aG[None]*um[:, None]), nD+4); Dg = up(base.max(1)/(1-kF), 4); dd = up(base+hs*aF.sum(1)[None]*Dg[:, None], 4)
        ylo, yhi = ylo-dd, yhi+dd
        use = up(self.usage_box(ylo, yhi), 4)          # a division, and for the buck one subtraction: 4 roundings at most
        use = np.where(refall | empty, 0., use)
        return slo, shi, ~none, use, dict(refused_all=int(refall.sum()), empty=int(empty.sum()), split=int(sp_.sum()))
