"""The tanks' estimation radius, re-derived (2026-11-29): the pipeline's window induction (clarity/verification/
ekf_radius.py) with the CUSUM ellipsoid itself (a second-order cone) in place of its supporting planes, every
window value certified (a checked dual point, shield_sound.certified_socp), and the windows' start cells those
of this attacker's own reachable set (tanks_bound's closure under the same radius: a joint induction) instead
of the shield certificate's recovery induction.

The window (as Radius.build): e = x - xh; one hold e' = A0 e + beta - K r (A0 the centre of the hull of the
predictor pieces' slope products over the window's states, beta the hull's deviation times the hypothesis plus
the flow defect and the runtime rounding: Radius.slope_box, Radius.mu_bound); a truthful reading's residual
r_j = (A0 e + beta)_row(j) + v_j, |v_j| <= its reading error (Radius.pv); every residual r' S^-1 r <= b + tau
(the runtime's exact score); |e_0| <= the hypothesis RE (or the initial error bound for the start windows), every
earlier error within RE. The radius closes when every window's bound is within RE.
Usage: python tanks_radius.py check|search [--cells N] [--procs P]"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import argparse, json, math, os, time
from fractions import Fraction as Fr
import numpy as np

_G = {}

GRID_MARGIN = 0.2   # the closure grid: each state's SysML limits widened by this share of their span (design)


def closure_grid(model, d, keys=None):
    """The closure grid's box (lo, hi) of tanks_bound and reactor_bound, from the SysML: each state's limits
    widened by GRID_MARGIN of their span, the tank levels and the concentration floored at 0 (both programs check
    that their rates at 0 are >= 0, so they stay there); for the reactor, the held coolant's SysML input range
    widened by one cell d[2]. The grid only has to contain the reached cells; a successor beyond it ends the
    closure as not established. keys: the reactor's state keys, in the EKF's order."""
    d = np.asarray(d, float)
    if model == 'tanks':
        from clarity.prepared_devices.models import DeviceModel
        a, b, c, e = map(float, DeviceModel('tanks').bounds); lim = [(a, b), (c, e)]; floor = [True, True]
    else:
        from clarity.initialization.sysml_teacher import facts
        f = facts('reactor'); hb = f['hold_bounds']; lim = [tuple(map(float, hb[k])) for k in keys]; floor = [True, False]
    lo = np.array([max(0., l-GRID_MARGIN*(h-l)) if fl else l-GRID_MARGIN*(h-l) for (l, h), fl in zip(lim, floor)])
    hi = np.array([h+GRID_MARGIN*(h-l) for l, h in lim])
    if model != 'tanks':
        ib = f['input_bounds']; lo = np.r_[lo, float(ib['low'])-d[2]]; hi = np.r_[hi, float(ib['high'])+d[2]]
    return lo, hi


def certified_socp(Aeq, beq, Ain, bin_, socs, zr, q, X, cones_extra=None):
    """max -q'x over {Aeq x = beq, Ain x <= bin, ||M_t x|| <= zr (one cone per M_t)}: a certified upper bound from
    Clarabel's dual point (projected onto the dual cone; |A'z + q|' X for the residual, X a box of every variable
    of the points that matter), every product rounded outward (shield_sound's arithmetic). Returns (bound, primal)."""
    import clarabel, scipy.sparse as sp
    import shield_sound as SS
    up, gam, U = SS.up, SS.gam, SS.U
    m1 = socs[0].shape[0]+1
    Asoc = np.vstack([np.vstack([np.zeros((1, Aeq.shape[1])), -M]) for M in socs]); bsoc = np.concatenate([np.r_[zr, np.zeros(m1-1)] for _ in socs])
    Ad = np.vstack([Aeq, Ain, Asoc]); b = np.r_[beq, bin_, bsoc]
    cones = [clarabel.ZeroConeT(len(beq)), clarabel.NonnegativeConeT(len(bin_))]+[clarabel.SecondOrderConeT(m1)]*len(socs)
    st = clarabel.DefaultSettings(); st.verbose = False; st.max_iter = 400; st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-10
    sol = clarabel.DefaultSolver(sp.csc_matrix((Ad.shape[1], Ad.shape[1])), q, sp.csc_matrix(Ad), b, cones, st).solve()
    z = np.array(sol.z, float); ne, ni = len(beq), len(bin_)
    ze, zi, zs = z[:ne], np.maximum(z[ne:ne+ni], 0.), z[ne+ni:].reshape(len(socs), m1).copy()
    zs[:, 0] = np.maximum(zs[:, 0], SS.norm_up(zs[:, 1:], axis=1))
    zz = np.r_[ze, zi, zs.ravel()]
    rc = Ad.T@zz+q; rr = up(gam(Ad.shape[0])*(np.abs(Ad).T@np.abs(zz))+U*np.abs(q), 6)
    rho = up(np.abs(rc)+rr, 2); val = float(b@zz); vr = float(up(gam(len(b))*(np.abs(b)@np.abs(zz)), 4))
    ub = float(up(val+vr+float(up(rho@X, len(X)+2)), 4)); primal = -float(sol.obj_val)
    if ub < primal*(1-1e-7)-1e-12: raise ValueError(f'certificate below the primal value: {ub} < {primal}')
    return ub, primal, str(sol.status)


class TanksRadius:
    def __init__(self, envelope_file, model='tanks'):
        from clarity.verification.ekf_radius import Radius
        from fastq import Q
        self.R = Radius(model, workers=1); env = json.load(open(envelope_file)); self.env = env
        self.R.set_drift(env['drift']); self.n, self.m = self.R.n, self.R.m
        self.K = np.asarray(self.R.K, float); self.rows = self.R.rows
        # the runtime's S^-1 exactly, the float factor checked against it
        import shield_sound as SS
        Wq = [[Fr(v) for v in r] for r in self.R.Sx]; W = np.array([[float(v) for v in r] for r in Wq]); Lw = np.linalg.cholesky(W)
        eps = Fr(1, 10**10); LL = SS.qmm(SS.q_of(Lw), SS.qT(SS.q_of(Lw)))
        if not SS.qpsd([[Wq[a][b]-(1-eps)*LL[a][b] for b in range(self.m)] for a in range(self.m)]): raise ValueError('S^-1 factor check failed')
        cq = Fr(self.R.cq)/(1-eps); zr = SS.fup(Fr(math.sqrt(float(cq))))
        while Fr(zr)**2 < cq: zr = math.nextafter(zr, math.inf)
        self.Lw, self.zr = Lw, zr
        Winv = np.linalg.inv(W); self.rmax = [float(v) for v in self.R.rmax]
        self.pv = [float(v) for v in self.R.pv]; self.eps = float(self.R.eps)

    def window_bounds(self, X0, F, RE, e0=None, Ns=None):
        """Per window length N (the pipeline's radius_windows): certified bounds on |e_N| from the true start box X0."""
        R = self.R; out = {}
        for N, Y, mu in R.enclosures(X0, Ns or R.NS, None):
            try: out[N] = self.window_bound(X0, F, RE, e0, N, enc=(Y, mu))
            except ValueError: break
        return out

    def window_bound(self, X0, F, RE, e0=None, N=50, key=None, enc=None, first=False):
        """Certified bounds on |e| (per component) at the end of a window of N holds from the true start box X0
        (arb list), as Radius.build: first (a start window): step 0 is the epoch-0 correction (no hold: A = I,
        beta = 0, e_0 the start's prior error), then the N holds (N = 0: that step alone). A truthful reading's
        residual r_kj = (A e_k + beta_k)_row(j) + v_kj + o_j: v its independent error (|v_kj| <= w_j) and o_j its
        calibration offset, one per window (|o_j| <= o_j bound) (Radius.read_bounds over the window's states)."""
        from fastq import Q
        from clarity.verification.ekf_radius import bounds, arb
        R = self.R; n, m = self.n, self.m
        if enc is None:
            ens = R.enclosures(X0, [N], key)
            if not ens: return None
            _, Y, mu = ens[0]
        else: Y, mu = enc
        if N:
            A = R.slope_box(Y, [float(v) for v in RE])
            A0 = np.array([[float(A[i][j].mid()) for j in range(n)] for i in range(n)])
            dev = [[max(abs(Q(bounds(A[i][j])[0])-Q(float(A0[i][j]))), abs(Q(bounds(A[i][j])[1])-Q(float(A0[i][j])))) for j in range(n)] for i in range(n)]
            bmax = np.array([float(sum(dev[i][j]*Q(float(RE[j])) for j in range(n))+mu[i])*(1+1e-12) for i in range(n)])
        else:
            A0 = np.eye(n); bmax = np.zeros(n)
        R._Y = Y; Wb, Ob = R.read_bounds(); Wb = [float(v)*(1+1e-12) for v in Wb]; Ob = [float(v)*(1+1e-12) for v in Ob]
        S = N+1 if first else N
        if S < 1: raise ValueError('empty window')
        Ak = [np.eye(n) if (first and k == 0) else A0 for k in range(S)]
        bk = [np.zeros(n) if (first and k == 0) else bmax for k in range(S)]
        e0 = np.asarray(RE if e0 is None else e0, float); RE = np.asarray(RE, float)
        TR = [j for j in range(m) if j != F]; t = len(TR)
        ne, nr, nb, nv_ = n*(S+1), m*S, n*S, t*S; NV = ne+nr+nb+nv_+t
        ei = lambda k: n*k; ri = lambda k: ne+m*k; bi = lambda k: ne+nr+n*k; vi = lambda k: ne+nr+nb+t*k; oi = ne+nr+nb+nv_
        rows_eq = []
        for k in range(S):
            M = np.zeros((n, NV)); M[:, ei(k+1):ei(k+1)+n] = np.eye(n); M[:, ei(k):ei(k)+n] = -Ak[k]; M[:, bi(k):bi(k)+n] = -np.eye(n); M[:, ri(k):ri(k)+m] = self.K
            rows_eq.append(M)
            for q_, j in enumerate(TR):
                M = np.zeros((1, NV)); row = self.rows[j]; M[0, ri(k)+j] = 1.; M[0, ei(k):ei(k)+n] = -Ak[k][row]; M[0, bi(k)+row] = -1.; M[0, vi(k)+q_] = -1.; M[0, oi+q_] = -1.
                rows_eq.append(M)
        Aeq = np.vstack(rows_eq); beq = np.zeros(len(Aeq))
        ins, bins = [], []
        def box(idx, lim):
            for qq, v in zip(idx, lim):
                M = np.zeros(NV); M[qq] = 1.; ins.append(M); bins.append(v); ins.append(-M); bins.append(v)
        box(range(ei(0), ei(0)+n), e0)
        for k in range(1, S): box(range(ei(k), ei(k)+n), RE)
        for k in range(S): box(range(bi(k), bi(k)+n), bk[k]); box(range(vi(k), vi(k)+t), [Wb[j] for j in TR])
        box(range(oi, oi+t), [Ob[j] for j in TR])
        Ain = np.array(ins); bin_ = np.array(bins, float)
        socs = []
        for k in range(S):
            M = np.zeros((m, NV)); M[:, ri(k):ri(k)+m] = self.Lw.T; socs.append(M)
        big = np.maximum(e0, RE)
        last = e0 if (first and S == 1) else np.abs(A0)@big+bmax
        rmag = last+np.abs(self.K)@np.array(self.rmax)
        X = np.r_[e0, np.tile(RE, S-1), rmag, np.tile(self.rmax, S), np.concatenate(bk), np.tile([Wb[j] for j in TR], S), [Ob[j] for j in TR]]*(1+1e-9)
        out = []
        for c in range(n):
            best = 0.
            for sg in (1., -1.):
                q = np.zeros(NV); q[ei(S)+c] = -sg
                ub, pr, stt = certified_socp(Aeq, beq, Ain, bin_, socs, self.zr, q, X)
                best = max(best, ub)
            out.append(best)
        return np.array(out)


def _work(item):
    TRd = _G['tr']; key, box, F, RE, e0, N = item
    from clarity.verification.ekf_radius import iv
    X0 = [iv(box[0]-1e-12, box[1]+1e-12), iv(box[2]-1e-12, box[3]+1e-12)]      # cells cover their rational boxes
    try:
        if N is None: return key, TRd.window_bounds(X0, F, RE)                    # a cell: every window length
        return key, TRd.window_bound(X0, F, RE, e0, N, first=True)                # a start window (epoch-0 correction first)
    except Exception as ex: return key, str(ex)[:200]


def check(TRd, F, RE, cells, procs, N=None):
    """The pipeline's combination (Radius.combine): per component, the least over the window lengths of the
    greatest bound over all cells (a cell's window of length N starts N holds before the decision), and the greatest
    over the start windows (decisions 1..max length - 1 from the SysML start, within the initial error bound)."""
    import multiprocessing as mp
    _G['tr'] = TRd; NS = TRd.R.NS
    items = [(i, c, F, RE, None, None) for i, c in enumerate(cells)]
    st = [float(v) for v in TRd.R.start]
    items += [(f's{N_}', (st[0], st[0], st[1], st[1]), F, RE, [TRd.eps]*TRd.n, N_) for N_ in range(0, max(NS))]
    with mp.get_context('fork').Pool(procs) as pool: res = pool.map(_work, items, chunksize=4)
    fails = [r for r in res if isinstance(r[1], str) or r[1] is None or (isinstance(r[1], dict) and not r[1])]
    cellv = [v for k, v in res if isinstance(k, int) and isinstance(v, dict)]
    startv = [v for k, v in res if isinstance(k, str) and isinstance(v, np.ndarray)]
    greatest = {N_: np.max([v[N_] for v in cellv], 0) for N_ in NS if cellv and all(N_ in v for v in cellv)}
    if not greatest: return np.full(TRd.n, np.inf), fails
    Fb = np.array([min(g[c] for g in greatest.values()) for c in range(TRd.n)])
    Z = np.max(startv, 0) if startv else np.zeros(TRd.n)
    return np.maximum(Fb, Z), fails


def main():
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['one', 'check', 'search', 'cover']); p.add_argument('--reached'); p.add_argument('--size', type=float, nargs='+', default=[0.05, 0.05])
    p.add_argument('--model', default='tanks'); p.add_argument('--lo', type=float, nargs='+'); p.add_argument('--hi', type=float, nargs='+')
    p.add_argument('--envelope', required=True, help='the radius stage\'s envelope.json'); p.add_argument('--procs', type=int, default=os.cpu_count())
    p.add_argument('--cells', type=int, default=0, help='only the first N cells (a test)'); p.add_argument('--N', type=int, default=50)
    p.add_argument('--hyp', type=float, nargs='+', help='hypotheses: F0 (2 values) then F1 (2 values)')
    p.add_argument('--forged', type=int, help='only this forged reading (with --hyp: its 2 values)')
    a = p.parse_args(); TRd = TanksRadius(a.envelope, a.model)
    cells = [tuple(float(v) for v in c) for c in TRd.R.cells()]
    if a.cmd in ('check', 'search') and a.reached:
        # the joint induction: the window-start cells also include this attacker's reached cells (tanks_bound /
        # reactor_bound --save), which may leave the shield certificate's recovery cells; each reached plant cell,
        # widened by 1e-9, is a window start, for the windows and for the box radius
        from fractions import Fraction as Fr_
        V = np.load(a.reached); d = np.array(a.size); glo, ghi = closure_grid(a.model, d, getattr(TRd.R.E, 'keys', None)); lo = np.array(a.lo) if a.lo else glo; hi = np.array(a.hi) if a.hi else ghi
        shape = tuple(int(np.ceil((hi[k]-lo[k])/d[k])) for k in range(len(d))); I = np.unique(np.stack(np.unravel_index(V, shape), 1)[:, :2], axis=0)
        extra = [(Fr_(float(lo[0]+i0*d[0]))-Fr_(1, 10**9), Fr_(float(lo[0]+(i0+1)*d[0]))+Fr_(1, 10**9),
                  Fr_(float(lo[1]+i1*d[1]))-Fr_(1, 10**9), Fr_(float(lo[1]+(i1+1)*d[1]))+Fr_(1, 10**9)) for i0, i1 in I]
        base = list(TRd.R.cells()); allc = base+extra; TRd.R.cells = lambda allc=allc: allc
        cells = [tuple(float(v) for v in c) for c in allc]
        print(json.dumps(dict(joint=dict(recovery_cells=len(base), reached_cells=len(extra)))), flush=True)
    if a.cells: cells = cells[:a.cells]
    env = TRd.env; hyp = {F: env['cases'][F]['hypothesis'] for F in range(len(env['cases']))}
    if a.hyp: hyp = {a.forged: a.hyp[:2]} if a.forged is not None and len(a.hyp) == 2 else {F: a.hyp[2*F:2*F+2] for F in range(len(a.hyp)//2)}
    if a.forged is not None: hyp = {a.forged: hyp[a.forged]}
    print(json.dumps(dict(setup=dict(cells=len(cells), zr=TRd.zr, pipeline_hypotheses=hyp, pv=TRd.pv, eps=TRd.eps))), flush=True)
    if a.cmd == 'one':        # one window: the pipeline's LP bound against the certified cone bound (test)
        from clarity.verification.ekf_radius import iv
        c = cells[len(cells)//2]; X0 = [iv(c[0], c[1]), iv(c[2], c[3])]
        for F in sorted(hyp):
            t0 = time.time(); ours = TRd.window_bound(X0, F, hyp[F], N=a.N); t1 = time.time()
            lp = TRd.R.window(X0, F, [Fr(str(v)) for v in hyp[F]], Ns=[a.N])
            print(json.dumps(dict(one=dict(cell=c, forged=F, cone=ours.tolist(), pipeline_lp=[float(v) for v in lp.get(a.N, [])], seconds=round(t1-t0, 2)))), flush=True)
        return
    if a.cmd == 'cover':      # the closure's reached cells (tanks_bound / reactor_bound --save) inside the windows' start cells: the joint induction
        V = np.load(a.reached); d = np.array(a.size); glo, ghi = closure_grid(a.model, d, getattr(TRd.R.E, 'keys', None)); lo = np.array(a.lo) if a.lo else glo; hi = np.array(a.hi) if a.hi else ghi
        shape = tuple(int(np.ceil((hi[k]-lo[k])/d[k])) for k in range(len(d))); I = np.unique(np.stack(np.unravel_index(V, shape), 1)[:, :2], axis=0)   # the plant coordinates
        from fractions import Fraction as Fr_
        C = TRd.R.cells(); (l0, h0), (l1, h1) = TRd.R.UB; step = [Fr_(str(v)) for v in TRd.R.E.settings['radius_cell_step']]
        kept = {(int((c[0]-l0)/step[0]), int((c[2]-l1)/step[1])) for c in C}
        bad = 0; worst = None
        for i0, i1 in I:
            b0, b1 = Fr_(float(lo[0]+i0*d[0]))-Fr_(1, 10**9), Fr_(float(lo[0]+(i0+1)*d[0]))+Fr_(1, 10**9); c0, c1 = Fr_(float(lo[1]+i1*d[1]))-Fr_(1, 10**9), Fr_(float(lo[1]+(i1+1)*d[1]))+Fr_(1, 10**9)
            if b0 < l0 or b1 > h0 or c0 < l1 or c1 > h1: bad += 1; worst = (b0, b1, c0, c1); continue
            ja = range(int((b0-l0)//step[0]), int((b1-l0)//step[0])+1); jb = range(int((c0-l1)//step[1]), int((c1-l1)//step[1])+1)
            if not all((x, y) in kept for x in ja for y in jb if l0+x*step[0] < b1 and l1+y*step[1] < c1): bad += 1; worst = (b0, b1, c0, c1)
        print(json.dumps(dict(cover=dict(reached=int(len(I)), outside_start_cells=bad, example=None if worst is None else [float(v) for v in worst]))), flush=True)
        return
    for F in sorted(hyp):
        RE = np.array(hyp[F], float)
        for it in range(12):
            t0 = time.time(); worst, fails = check(TRd, F, RE, cells, a.procs, a.N)
            closed = (worst <= RE).all() and not fails
            print(json.dumps(dict(forged=F, iteration=it, hypothesis=RE.tolist(), bound=worst.tolist(), closed=bool(closed), failures=len(fails), first_failure=fails[0] if fails else None, seconds=round(time.time()-t0, 1))), flush=True)
            if a.cmd == 'check': break
            if closed: break
            RE = np.ceil(np.maximum(worst, RE)*1.02*1000)/1000
        box = None
        if closed:   # the box half-widths for this radius (the delayed readings): the shield box and the centre error of tanks_bound --eh
            TRd.R.workers = a.procs; b_ = TRd.R.box_radius(RE.tolist()); box = None if b_ is None else b_['box_radius']
        print(json.dumps(dict(result=dict(forged=F, radius=RE.tolist(), closed=bool(closed), box_radius=box))), flush=True)


if __name__ == '__main__':
    main()
