"""Upper bound on every hidden attack from the shield and the KF alone, for any controller (2026-11-28; linear
models: motor, pendulum, buck as a check). Float64 here; with SB_SOUND=1 shield_sound.SoundSB bounds every rounding
(the proof; assumptions in BOUNDS-ASSUMPTIONS.md).

Why: the motor's closed loop moves too slowly for a one-step cell closure with the network inside, and the
shield is what keeps the plant safe. If the shield admits only safe inputs for every centre the KF can produce
under a hidden attack, the reachable set under ANY controller (the network replaced by an arbitrary proposal)
is an upper bound for the real one (shielding: Alshiekh et al., AAAI 2018; safety filters: Wabersich & Zeilinger,
Automatica 2021). Its U is independent of the learned policy.

Pieces:
  KF error  delta = prediction - reading (KF coordinates) follows delta' = N delta + A K_F L^-T z, N = A (I + K R),
            r = R delta + e_F L^-T z the hidden residual (truthful r_O = -delta_O; forged r_F the CUSUM ellipsoid's
            centre G delta_O plus L^-T z, |z|^2 <= b + tau, W_FF = L L'). Invariant set E = {delta' P delta <= rE^2},
            P = N' P N + I (discrete Lyapunov), contraction c = sqrt(1 - 1/lambda_max(P)), rE = max(r0, w / (1 - c))
            (Murguia & Ruths, arXiv 1710.06967; ellipsoidal invariant sets: Boyd et al., LMIs in system and control
            theory, 1994). Needs rho(N) < 1: the pendulum's forged sets with an angle reading have rho(N) >= 1 and
            no invariant (the attack drifts the estimate).
  centre    the shield's box centre is the physical state plus T_i times (delay 0) (I + K R) delta + K_F L^-T z, or
            (delay 1) delta' (the next prediction error); its box over E and the z ball, per shield coordinate.
  state     the reduced state s: the shield coordinates and the coordinates they depend on (closure under the plant
            matrix; the pendulum's arm angle drops out); delay 1: s = (reading, held input), x = P s_y + g u;
            delay 0: s = x.
  shield    for the centres of a cell (x box -+ centre error), the table's interval over every box c -+ R lies
            inside its interval over the core box K = [c_hi - R, c_lo + R] (table rows affine per sub-cell, the
            query monotone in the box; refused (empty) at K: refused for every centre); the input is anywhere in
            it (any controller), within the actuator's domain.
  closure   the forward closure of the cell abstraction (invariant_bound.closure's method), any dimension.
Usage: python shield_bound.py {error,contain,closure,table} --device D --forged 0[,2] ... (see main)."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths
_sys.path.insert(0, str(_Path(__file__).resolve().parent)); _sys.path.insert(0, str(casebpaths.CASE_B/'certificate'))
import argparse, json, math, os, time
import numpy as np
import scipy.linalg as sla

import hidden_attack as H
import linear_twin as LT

_G = {}


class SB:
    def __init__(self, tw):
        self.tw = tw; n = tw.n
        A, K, W = tw.A, tw.K, tw.W
        from fastq import Q
        bnd = tw.owner.profile['construction']['bounds']
        self.e_pred = np.array([float(Q(v)) for v in bnd['prediction_arithmetic']]); self.e_corr = np.array([float(Q(v)) for v in bnd['correction_arithmetic']])
        self.e0 = np.array([float(Q(v)) for v in tw.owner.profile['start_error_kf']])+self.e_pred   # |delta_0| <= start error bound + first prediction's rounding
        # the pipeline's other per-step terms (linear_bounds): the KF model's flow defect against the plant, and the SysML
        # sensors' measurement error (a reading is the true state within it: compiled from the SysML sensor model; the runtime
        # build here reads exactly, a special case). Readings are KF coordinates (the selector picks raw fields).
        self.flow = np.array([float(Q(v)) for v in bnd['flow_defect']]); self.meas = np.array([float(Q(v)) for v in bnd['measurement_error']])
        self.d_step = np.abs(A)@self.e_corr+self.e_pred+self.flow                               # |d| per decision: delta' = A (delta + K r) + d
        self.zr = math.sqrt(tw.b+tw.tau)*(1+1e-9)
        # the centre's own rounding: the decision state's prediction (delay 1) or the correction (delay 0), the coordinate
        # conversion's budget (_arith) and its decision rounding (the runtime rejects a step beyond the bundle's bounds)
        dr = np.zeros(n); rnd = tw.owner.profile.get('decision_rounding') or []
        for q, i in enumerate(tw.ind): dr[i] = float(Q(rnd[q])) if q < len(rnd) else 0.
        self.centre_round = np.abs(tw.Ti)@(self.e_corr if tw.delay == 0 else self.e_pred)+float(tw.owner._arith)+dr
        cmp_ = self._err_comparison(); fb = self._err_feedback()
        self.eh_cmp = cmp_['eh']; self.eh_fb = None if fb is None else fb['eh']
        self.eh_full = self.eh_cmp if fb is None else np.minimum(self.eh_cmp, fb['eh'])      # both sound: the smaller
        self.eh_socp = None
        if int(os.environ.get('SB_SOCP_T', '0')) > 0:        # the exact worst case (the pipeline's support program), float prototype
            T_ = int(os.environ['SB_SOCP_T']); so = self._err_socp(T_, cmp_); half = self._err_socp(T_//2, cmp_)
            so['info']['values_half_T'] = half['info']['values']           # convergence evidence (the value increases with T)
            conv = np.full(n, False)
            add = np.zeros(n)
            for i in tw.ind:
                v1, v2 = so['info']['values'][str(i)], half['info']['values'][str(i)]
                conv[i] = abs(v1-v2) <= 1e-3*max(abs(v1), 1e-300); add[i] = 10*abs(v1-v2)      # prototype margin: 10 x the last change
            so['info']['converged'] = {str(i): bool(conv[i]) for i in tw.ind}
            self.eh_socp = np.where(conv, so['eh']+add, np.inf); self.eh_full = np.minimum(self.eh_full, self.eh_socp); cmp_['info']['socp'] = so['info']
        self.eh = self.eh_full[tw.ind]; self.err_info = dict(comparison=cmp_['info'], feedback=None if fb is None else fb['info'])
        # reduced state coordinates: the shield's and usage's coordinates, closed under the plant's dependence
        use_c = {'motor': [1], 'pendulum': [1], 'buck': [0, 1]}[tw.device]
        Dset = set(tw.ind)|set(use_c); P = tw.P
        while True:
            more = {j for i in Dset for j in range(n) if abs(P[i, j]) > 0}
            if more <= Dset: break
            Dset |= more
        self.D = sorted(Dset); self.use_c = use_c
        self.meas_phys = (np.abs(tw.Ti)@self.meas)[self.D]
        self.ish = [self.D.index(i) for i in tw.ind]
        self.PD = P[np.ix_(self.D, self.D)]; self.gD = tw.g[self.D]
        self.PmD = tw.Pm[:, self.D][:, :, self.D]; self.gmD = tw.gm[:, self.D]
        lim = H.C['limits']; self.limit = {'motor': float(lim.get('current', 0) or 0), 'pendulum': float(lim.get('capture', 0) or 0)}.get(tw.device)
        if tw.device == 'buck': self.imax = float(lim['current']); self.vlo, self.vhi = map(float, lim['voltage'])
        from fractions import Fraction as Fr
        spec = H.C['spec']; Fc = np.array([[float(Fr(v)) for v in r] for r in spec['F']]); Gc = np.array([float(Fr(r[0])) for r in spec['G']])
        self.FD = Fc[np.ix_(self.D, self.D)]; self.GD = Gc[self.D]; self.h = float(Fr(spec['period'])); self.npts = len(tw.Pm)
        self.ue_lo, self.ue_hi = sorted((tw.executed(np.array([tw.cmd_lo]))[0], tw.executed(np.array([tw.cmd_hi]))[0]))
        self.V = float(tw.box.V); self.Rb = np.asarray(tw.box.radius, float)
        tab = tw.box.table; spec_t = tab.spec
        self.edges = [np.asarray(e, float) for e in (spec_t.get('edges') or [])] if isinstance(spec_t, dict) and spec_t.get('edges') else None
        self.info = dict(centre_error=self.eh.tolist(), centre_error_comparison=self.eh_cmp[tw.ind].tolist(), centre_error_feedback=None if self.eh_fb is None else self.eh_fb[tw.ind].tolist(), centre_error_socp=None if self.eh_socp is None else [float(v) if np.isfinite(v) else None for v in self.eh_socp[tw.ind]],
                         error=self.err_info, R=self.Rb.tolist(), certificate_radius=list(map(float, tw.owner.bundle.envelope['radius'])) if hasattr(tw.owner, 'bundle') else None,
                         D=self.D, delay=tw.delay, input=[self.ue_lo, self.ue_hi])


    # -- the KF error: two sound bounds on the shield centre's error, the smaller used -----------------------------------
    def _series(self, F, G, Wsq, w, rows, e0):
        """sup over t of |rows . delta_t| for delta' = F delta + G r + d, r' W r <= zr^2 (r = Wsq u, |u| <= zr), |d| <= w
        (coordinatewise), |delta_0| <= e0: the exact support of the disturbance series (Rakovic et al. 2005) over Kt terms,
        the rest through a Lyapunov norm of F (||F^j x||_P <= c^j ||x||_P)."""
        rho = float(max(abs(np.linalg.eigvals(F))))
        if rho >= 1: raise ValueError(f'comparison system not contracting: rho = {rho}')
        Pl = sla.solve_discrete_lyapunov(F.T, np.eye(len(F))); c = math.sqrt(1-1/float(np.linalg.eigvalsh(Pl).max()))
        Ph = sla.sqrtm(Pl).real; Phi = np.linalg.inv(Ph)
        Kt = int(np.ceil(math.log(1e-14)/math.log(max(rho, 1e-3))))+10; S = np.zeros(len(rows)); Sw = np.zeros(len(rows)); Fk = np.eye(len(F))
        GW = G@Wsq
        for _ in range(Kt): M = rows@Fk; S += self.zr*np.linalg.norm(M@GW, axis=1); Sw += np.abs(M)@w; Fk = F@Fk
        wb = self.zr*float(np.linalg.norm(Ph@GW, 2))+float(np.linalg.norm(Ph@w))
        tail = np.linalg.norm(rows@Fk@Phi, axis=1)*wb/(1-c)
        start = np.linalg.norm(rows@Phi, axis=1)*float(np.sqrt(e0@np.abs(Pl)@e0))
        return S+Sw+tail+start, dict(rho=rho, contraction=c, terms=Kt)

    def _err_comparison(self):
        """The pipeline's method (clarity/verification/kf_repair.coarse): the KF prediction error delta = prediction -
        reading obeys delta' = A (delta + K r) + d with the WHOLE residual r bounded by the CUSUM at every decision
        (g' = max(0, g + r'S^-1 r - b) <= tau gives r'S^-1 r <= b + tau), and the truthful readings O tie it to the error:
        r_O = -delta_O. Rewritten through them (a comparison system, gain L by pole placement at 0.4..0.7 as kf_repair
        proposes, contraction checked): A delta = (A - L E_O) delta - L r_O, so delta' = F delta + G r + d with
        F = A - L E_O, G = A K - L E_O^r. Coordinates the shield does not read and that no other coordinate depends on (the
        pendulum's arm angle: A[1:, 0] = 0) are dropped when the truthful readings cannot see them, as kf_repair does."""
        from scipy.signal import place_poles
        tw = self.tw; n = tw.n; A, K, W = tw.A, tw.K, tw.W; O = tw.O
        Wsq = np.linalg.inv(np.real(sla.sqrtm(W)))                         # r = W^-1/2 u, |u| <= zr
        w_full = self.d_step.copy()
        def attempt(D):
            Od = [i for i in O if i in D]
            if not Od: return None
            AD = A[np.ix_(D, D)]; E = np.zeros((len(Od), len(D)))
            for q, i in enumerate(Od): E[q, D.index(i)] = 1.
            try: L = place_poles(AD.T, E.T, np.linspace(.4, .7, len(D))).gain_matrix.T
            except Exception: return None
            F = AD-L@E; Er = np.zeros((len(Od), n))
            for q, i in enumerate(Od): Er[q, i] = 1.
            G = A[D, :]@K-L@Er
            if float(max(abs(np.linalg.eigvals(F)))) >= 1: return None
            return D, F, G, L
        res = attempt(list(range(n)))
        if res is None:
            D = sorted(set(tw.ind)); 
            while True:
                more = {j for i in D for j in range(n) if abs(A[i, j]) > 0}
                if more <= set(D): break
                D = sorted(set(D)|more)
            if any(abs(A[i, j]) > 0 for i in D for j in range(n) if j not in D): raise ValueError('comparison subsystem does not close')
            res = attempt(D)
            if res is None: raise ValueError('no contracting comparison system through the truthful readings')
        D, F, G, L = res
        Ti = tw.Ti; eh = np.full(n, np.inf)
        rows = Ti[np.ix_(D, D)] if tw.delay == 1 else Ti[np.ix_(D, D)]
        Od = [i for i in O if i in D]
        e0 = self.e0[D]; wD = w_full[D]+np.abs(L)@self.meas[Od]           # the truthful readings' measurement error, through L
        if tw.delay == 1:      # the centre error is the next prediction error: Ti delta_{t+1}
            b_, info = self._series(F, G, Wsq, wD, rows, e0)
            eh[D] = b_
        else:                  # delay 0: the centre error is est - z = delta + K r + correction rounding
            b_, info = self._series(F, G, Wsq, wD, rows, e0)
            TK = (Ti@K)[D]; eh[D] = b_+self.zr*np.linalg.norm(TK@Wsq, axis=1)
        rnd_ = np.zeros(n); rnd_[D] = self._series(F, np.zeros_like(G), Wsq, wD, rows, np.zeros(len(D)))[0]   # the runtime rounding's share
        eh = (eh+self.centre_round)*(1+1e-9)
        info.update(coordinates=D, truthful=[i for i in O if i in D], poles=[.4, .7])
        return dict(eh=eh, info=info, round=rnd_)


    def _err_socp(self, T, cmp_):
        """The support program the pipeline certifies with dual multipliers (kf_repair.linear_bound: one certificate per
        shield coordinate and sign): maximize +-row . (centre error at decision T) over every hidden attack, i.e. over
        residuals r_0..r_T with r_t' W r_t <= zr^2 (the CUSUM, every decision), the truthful ones tied to the state
        (r_{t,O} = -delta_{t,O}), delta_{t+1} = A (delta_t + K r_t), |delta_0| <= e0 (the start). Convex (an SOCP),
        solved by Clarabel. The reachable set grows with T (an attack may wait), so its value increases to the supremum
        over all decisions; the remainder after T is bounded by the comparison system (its contraction, from the comparison
        bound of delta_T's own size), and the runtime rounding by the comparison series. FLOAT PROTOTYPE: the solver's
        value is not yet a checked dual certificate."""
        import clarabel, scipy.sparse as sp
        tw = self.tw; n = tw.n; A, K, W = tw.A, tw.K, tw.W; O = tw.O; m = K.shape[1]
        Lw = np.linalg.cholesky(W)                                    # r' W r = |Lw' r|^2
        nd, nr = (T+1)*n, (T+1)*m; nw = T*n; N_ = nd+nr+nw
        di = lambda t: t*n; ri = lambda t: nd+t*m; wi = lambda t: nd+nr+t*n
        Aeq, beq = [], []
        for t in range(T):                                           # delta_{t+1} - A delta_t - A K r_t - d_t = 0
            M = np.zeros((n, N_)); M[:, di(t+1):di(t+1)+n] = np.eye(n); M[:, di(t):di(t)+n] = -A; M[:, ri(t):ri(t)+m] = -A@K; M[:, wi(t):wi(t)+n] = -np.eye(n)
            Aeq.append(M); beq.append(np.zeros(n))
        # the residuals the detector checks before the centre is used: r_0..r_{T-1} for delay 1 (the centre at decision T-1 is
        # delta_T; decision T's residual comes after that hold ran, so it is not constrained), r_0..r_T for delay 0 (the centre
        # at decision T uses r_T, which passed the detector)
        Tr = T if tw.delay == 1 else T+1
        ins, bins = [], []
        for t in range(Tr):                                          # |r_{t,O} + delta_{t,O}| <= m_O (the reading's measurement error)
            for i in O:
                M = np.zeros((1, N_)); M[0, ri(t)+i] = 1.; M[0, di(t)+i] = 1.; ins += [M, -M]; bins += [self.meas[i], self.meas[i]]
        for t in range(Tr, T+1):                                     # unused residuals: 0
            M = np.zeros((m, N_)); M[:, ri(t):ri(t)+m] = np.eye(m); Aeq.append(M); beq.append(np.zeros(m))
        for t in range(T):                                           # |d_t| <= the per-step defect and rounding
            M = np.zeros((n, N_)); M[:, wi(t):wi(t)+n] = np.eye(n); ins += [M, -M]; bins += [self.d_step, self.d_step]
        Aeq = np.vstack(Aeq); beq = np.concatenate(beq)
        M0 = np.zeros((2*n, N_)); M0[:n, :n] = np.eye(n); M0[n:, :n] = -np.eye(n)          # |delta_0| <= e0
        Ain = np.vstack([M0]+ins); bin_ = np.r_[self.e0, self.e0, np.concatenate([np.atleast_1d(v) for v in bins])]
        socs = []
        for t in range(Tr):                                          # (zr, Lw' r_t) in the second-order cone
            M = np.zeros((m+1, N_)); M[1:, ri(t):ri(t)+m] = -Lw.T; socs.append((M, np.r_[self.zr, np.zeros(m)]))
        Aall = sp.csc_matrix(np.vstack([Aeq, Ain]+[M for M, _ in socs])); ball = np.r_[beq, bin_, np.concatenate([b for _, b in socs])]
        cones = [clarabel.ZeroConeT(len(beq)), clarabel.NonnegativeConeT(len(bin_))]+[clarabel.SecondOrderConeT(m+1)]*Tr
        st = clarabel.DefaultSettings(); st.verbose = False; st.max_iter = 400; st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-9
        return self._socp_solve(T, Aall, ball, cones, st, di, ri, N_, cmp_)

    def _socp_solve(self, T, Aall, ball, cones, st, di, ri, N_, cmp_):
        import clarabel, scipy.sparse as sp
        tw = self.tw; n = tw.n; K = tw.K; m = K.shape[1]
        Ti = tw.Ti; eh = np.full(n, np.inf); vals = {}
        for i in tw.ind:
            best = 0.
            for sg in (1., -1.):
                q = np.zeros(N_)
                if tw.delay == 1: q[di(T):di(T)+n] = -sg*Ti[i]          # the centre error: Ti delta_T (the next prediction error)
                else: q[di(T):di(T)+n] = -sg*Ti[i]; q[ri(T):ri(T)+m] = -sg*(Ti@K)[i]     # delay 0: Ti (delta_T + K r_T)
                sol = clarabel.DefaultSolver(sp.csc_matrix((N_, N_)), q, Aall, ball, cones, st).solve()
                if 'Solved' not in str(sol.status): raise RuntimeError(f'support program: {sol.status}')
                best = max(best, -float(sol.obj_val))
            vals[i] = best
        for i in tw.ind: eh[i] = (vals[i]*(1+1e-3)+self.centre_round[i])*(1+1e-9)
        return dict(eh=eh, info=dict(T=T, values={str(k): v for k, v in vals.items()}))

    def _err_feedback(self):
        """The earlier bound (sound where it applies): the forged residual inside its CUSUM ellipsoid around the truthful
        residual's conditional mean, the truthful residual fed back (r_O = -delta_O): delta' = N delta + A K_F L^-T z,
        N = A (I + K R). Needs rho(N) < 1 (it ignores the bound on r_O, so it may not contract when the comparison does)."""
        tw = self.tw; n = tw.n; A, K, W = tw.A, tw.K, tw.W
        F = [f for q, f in enumerate(tw.F) if q not in tw.pinned]; O = [i for i in range(n) if i not in F]
        # a pinned forged field (the motor's current) is honest up to the detector's support allowance a: r = -delta + a there
        al = np.zeros(n)
        for q in tw.pinned: al[tw.F[q]] = tw.allow[tw.rawF[q]]*(1+1e-9)
        R = np.zeros((n, n))
        for i in O: R[i, i] = -1.
        if F:
            WFF = W[np.ix_(F, F)]; LF = np.linalg.cholesky(WFF); R[np.ix_(F, O)] = np.linalg.solve(WFF, W[np.ix_(F, O)])
            KFz = K[:, F]@np.linalg.inv(LF.T)
        else: KFz = np.zeros((n, 1))
        N = A@(np.eye(n)+K@R)
        if float(max(abs(np.linalg.eigvals(N)))) >= 1: return None
        Rm = np.zeros((n, n))
        for i in O: Rm[i, i] = 1.
        if F: Rm[np.ix_(F, O)] = -np.linalg.solve(W[np.ix_(F, F)], W[np.ix_(F, O)])
        mO = np.zeros(n); mO[O] = self.meas[O]
        G = A@KFz; Wsq = np.eye(KFz.shape[1]); w_full = self.d_step+np.abs(A@K)@al+np.abs(A@K@Rm)@mO
        if not F: G = np.zeros((n, 1))
        rows = tw.Ti if tw.delay == 1 else tw.Ti@(np.eye(n)+K@R)
        if not F: self_zr, self.zr = self.zr, 0.
        b_, info = self._series(N, G, Wsq, w_full, rows, self.e0)
        if not F: self.zr = self_zr
        if tw.delay == 0: b_ = b_+(self.zr*np.linalg.norm(tw.Ti@KFz, axis=1) if F else 0.)+np.abs(tw.Ti)@(np.abs(K)@al+np.abs(K@Rm)@mO)
        else: b_ = b_+np.abs(tw.Ti)@(np.abs(A@K)@al)
        return dict(eh=(b_+self.centre_round)*(1+1e-9), info=info)

    # -- interval helpers --------------------------------------------------------------------------
    @staticmethod
    def imul(M, lo, hi):
        """[lo, hi] boxes (B, m) through M (k, m): the interval product, (B, k) each."""
        c = (lo+hi)/2; r = (hi-lo)/2
        return c@M.T-r@np.abs(M).T, c@M.T+r@np.abs(M).T

    def table_batch(self, boxes):
        return self.tw_table(boxes)

    def tw_table(self, boxes):
        """lookup_interval for boxes (B, 2k) (lo0, hi0, lo1, hi1, ...), at the box centre: (lo, hi, rc)."""
        import ctypes
        tw = self.tw; tab = tw.box.table; N = len(boxes); k = boxes.shape[1]//2
        if getattr(tw, '_lookup', None) is None:
            f = tab.lib._FuncPtr(('lookup_interval', tab.lib)); f.argtypes = [ctypes.c_void_p]*4; f.restype = ctypes.c_int
            tw._lookup = (f, tab.handle, LT._batch_lookup_n(), ctypes.cast(tab.lib.lookup_interval, ctypes.c_void_p).value)
        f, handle, batch, fp = tw._lookup
        Bx = np.ascontiguousarray(boxes, float); Pt = np.ascontiguousarray((Bx[:, 0::2]+Bx[:, 1::2])/2)
        Out = np.zeros((N, 2)); rc = np.ones(N, np.int64); ks = np.ascontiguousarray(np.arange(N), np.int64)
        if batch is not None: batch(fp, handle, k, N, ks.ctypes.data, Pt.ctypes.data, Bx.ctypes.data, Out.ctypes.data, rc.ctypes.data)
        else:
            for q in range(N): rc[q] = f(handle, Pt.ctypes.data+8*k*q, Bx.ctypes.data+16*k*q, Out.ctypes.data+16*q)
        return Out[:, 0], Out[:, 1], rc

    # -- one decision from many cells ----------------------------------------------------------------
    def usage_box(self, ylo, yhi):
        """The usage (protection_experiment.usage_rows) over each row's box [ylo, yhi] of reduced states, before the
        caller's outward rounding: |coordinate| / limit (motor, pendulum), or for the buck the current over its limit
        and the voltage's distance into its band, max(v - lo, hi - v) / (hi - lo)."""
        ylo, yhi = np.atleast_2d(ylo), np.atleast_2d(yhi)
        if self.tw.device != 'buck':
            uc = [self.D.index(i) for i in self.use_c]
            return np.max(np.maximum(np.abs(ylo[:, uc]), np.abs(yhi[:, uc])), 1)/self.limit
        ci, vi = self.D.index(0), self.D.index(1); w = self.vhi-self.vlo
        return np.maximum.reduce([np.maximum(np.abs(ylo[:, ci]), np.abs(yhi[:, ci]))/self.imax, (yhi[:, vi]-self.vlo)/w, (self.vhi-ylo[:, vi])/w])

    def step(self, L, Hh, dom_lo=None, dom_hi=None):
        """Cells [L, Hh] over s: successor boxes (lo, hi), has-successor, usage."""
        tw = self.tw; nD = len(self.D); B = len(L)
        if tw.delay == 1:      # s = (x_{t-1}, u_last), the true previous state: x = P x_{t-1} + g u_last
            xlo, xhi = self.imul(np.c_[self.PD, self.gD], L, Hh)
        else:
            xlo, xhi = L, Hh
        c_lo = xlo[:, self.ish]-self.eh; c_hi = xhi[:, self.ish]+self.eh
        R = self.Rb; k = len(R)
        if dom_lo is None: dom_lo, dom_hi = self.tab_lo, self.tab_hi
        refall = ((c_hi-R < dom_lo) | (c_lo+R > dom_hi)).any(1)
        c_lo = np.maximum(c_lo, dom_lo+R); c_hi = np.minimum(c_hi, dom_hi-R)
        Kb_lo, Kb_hi = c_hi-R, c_lo+R; kv = (Kb_lo <= Kb_hi).all(1) & ~refall
        boxes = np.stack([np.where(kv[:, None], Kb_lo, dom_lo), np.where(kv[:, None], Kb_hi, dom_hi)], 2).reshape(B, 2*k)
        lo, hi, rc = self.tw_table(boxes)
        empty = kv & (rc == 1)                              # empty at the core: empty for every centre (refused)
        good = kv & (rc == 0)
        ulo = np.where(good, np.maximum(lo, -self.V), -self.V); uhi = np.where(good, np.minimum(hi, self.V), self.V)
        # centres spread over 2R (no common core box): split each coordinate's centre range into pieces under 1.8 R; every
        # centre lies in a piece, and the table's interval for it lies in that piece's core interval, so the input is in the
        # union of the pieces' core intervals (a piece empty at its core admits nothing; all empty: refused)
        sp_ = ~kv & ~refall
        if sp_.any():
            ix = np.flatnonzero(sp_); w_ = c_hi[ix]-c_lo[ix]
            kk = np.minimum(np.maximum(np.ceil(w_/(1.8*R)).astype(int), 1), 16)       # pieces per coordinate, per cell
            kmax = kk.max(0); ulo_s = np.full(len(ix), np.inf); uhi_s = np.full(len(ix), -np.inf); full = np.zeros(len(ix), bool)
            import itertools
            for combo in itertools.product(*[range(int(v)) for v in kmax]):
                cb = np.array(combo); act = (cb[None, :] < kk).all(1)
                if not act.any(): continue
                plo = c_lo[ix]+w_*cb/kk; phi_ = c_lo[ix]+w_*(cb+1)/kk
                Klo, Khi = phi_-R, plo+R; bx = np.stack([Klo, Khi], 2).reshape(len(ix), 2*k)
                l_, h_, r_ = self.tw_table(np.where(act[:, None], bx, np.stack([dom_lo+0*Klo, dom_hi+0*Khi], 2).reshape(len(ix), 2*k)))
                okp = act & (r_ == 0); full |= act & (r_ == 2)                 # outside the domain: any input (conservative)
                ulo_s = np.where(okp, np.minimum(ulo_s, np.maximum(l_, -self.V)), ulo_s); uhi_s = np.where(okp, np.maximum(uhi_s, np.minimum(h_, self.V)), uhi_s)
            ulo_s = np.where(full, -self.V, ulo_s); uhi_s = np.where(full, self.V, uhi_s)
            ulo[ix] = ulo_s; uhi[ix] = uhi_s                                   # all pieces empty: ulo > uhi (refused below)
            empty[ix] = ~full & ~np.isfinite(ulo_s)
        ulo = np.maximum(ulo, self.ue_lo); uhi = np.minimum(uhi, self.ue_hi)
        none = refall | empty | (ulo > uhi)
        # successor
        if tw.delay == 1:
            slo = np.c_[xlo, ulo]; shi = np.c_[xhi, uhi]
        else:
            nlo, nhi = self.imul(np.c_[self.PD, self.gD], np.c_[xlo, ulo], np.c_[xhi, uhi]); slo, shi = nlo, nhi
        # usage over the hold: the points, and the gap between them (|x(t) - x_k| <= hs max|dx/dt|)
        X = np.c_[xlo, ulo], np.c_[xhi, uhi]
        ylo = np.full((B, nD), np.inf); yhi = np.full((B, nD), -np.inf)
        for p in range(self.npts):
            a, b_ = self.imul(np.c_[self.PmD[p], self.gmD[p]], *X); ylo = np.minimum(ylo, a); yhi = np.maximum(yhi, b_)
        a, b_ = xlo, xhi; ylo = np.minimum(ylo, a); yhi = np.maximum(yhi, b_)          # the hold's start
        xm = np.maximum(np.abs(ylo), np.abs(yhi)); um = np.maximum(np.abs(ulo), np.abs(uhi))
        aF, aG = np.abs(self.FD), np.abs(self.GD); hs = self.h/self.npts/2; kF = hs*aF.sum(1).max()
        if not kF < 0.5: raise ValueError(f'gap bound needs kF < 1: {kF}')
        base = hs*(xm@aF.T+aG[None]*um[:, None]); Dg = base.max(1)/(1-kF); dd = base+hs*aF.sum(1)[None]*Dg[:, None]
        ylo, yhi = ylo-dd, yhi+dd
        use = self.usage_box(ylo, yhi)
        use = np.where(refall | empty, 0., use)
        return slo, shi, ~none, use, dict(refused_all=int(refall.sum()), empty=int(empty.sum()), split=int((~kv & ~refall).sum()))


# -- n-dimensional cell closure (bitmap) --------------------------------------------------------------
def _cwork(keys):
    sb, d, o, shape, nu = _G['sb'], _G['d'], _G['o'], _G['shape'], _G['nu']
    I = np.stack(np.unravel_index(keys, shape), 1); L = o+I*d; Hh = o+(I+1)*d
    slo, shi, has, use, fl = sb.step(L, Hh)
    slo, shi = slo-1e-6*d, shi+1e-6*d
    a = np.floor((slo-o)/d).astype(np.int64); b = np.floor((shi-o)/d).astype(np.int64)
    k = int(np.argmax(use)) if len(use) else 0
    return np.concatenate([a[has], b[has]], 1), (float(use[k]) if len(use) else 0.), (I[k].tolist() if len(use) else None), fl


def closure(sb, d, lo, hi, seeds, procs, log, max_cells=300_000_000):
    """Forward closure of the cell abstraction over the box [lo, hi] (cell sizes d), from the seed boxes."""
    import multiprocessing as mp
    d = np.asarray(d, float); o = np.asarray(lo, float); shape = tuple(int(np.ceil((hi[k]-lo[k])/d[k])) for k in range(len(d)))
    _G.update(sb=sb, d=d, o=o, shape=shape, nu=None)
    V = np.zeros(shape, bool); front = []
    for slo, shi in seeds:
        a = np.floor((np.asarray(slo)-1e-6*d-o)/d).astype(int); b = np.floor((np.asarray(shi)+1e-6*d-o)/d).astype(int)
        if (a < 0).any() or (b >= np.array(shape)).any(): raise RuntimeError('seed outside the domain')
        V[tuple(slice(a[k], b[k]+1) for k in range(len(d)))] = True
    frontier = np.flatnonzero(V.ravel()); U = 0.; argU = None; level = 0; clock = time.perf_counter(); tot = {}
    with mp.get_context('fork').Pool(procs) as pool:
        while len(frontier):
            n = max(1, min(len(frontier)//(procs*8)+1, 20000)); chunks = [frontier[i:i+n] for i in range(0, len(frontier), n)]
            res = pool.map(_cwork, chunks) if procs > 1 else [_cwork(c) for c in chunks]
            for r in res:
                if r[1] > U: U, argU = r[1], r[2]
                for kk, v in r[3].items(): tot[kk] = tot.get(kk, 0)+v
            SP = np.concatenate([r[0] for r in res]) if res else np.zeros((0, 2*len(d)), np.int64)
            m = len(d); a, b = SP[:, :m], SP[:, m:]
            if len(SP) and ((a < 0).any() or (b >= np.array(shape)).any()):   # not closed: the bound is not established
                log(dict(stopped='successor outside the domain', successors=dict(lo=(o+a.min(0)*d).tolist(), hi=(o+(b.max(0)+1)*d).tolist()),
                         domain=dict(lo=o.tolist(), hi=(o+np.array(shape)*d).tolist()), level=level, U=U))
                return U, False, V
            R_ = np.zeros(shape, bool)
            for q in range(len(SP)): R_[tuple(slice(a[q, k], b[q, k]+1) for k in range(m))] = True
            newm = R_ & ~V; V |= newm; frontier = np.flatnonzero(newm.ravel()); level += 1
            log(dict(level=level, frontier=int(len(frontier)), visited=int(V.sum()), U=U, argmax=None if argU is None else (o+np.array(argU)*d).round(5).tolist(), seconds=round(time.perf_counter()-clock, 1), **tot))
            if V.sum() > max_cells: break
    return U, len(frontier) == 0, V


def setup(a):
    import os as _os
    R = a.art
    H.setup(a.device, f'{R}/{a.device}/certificate/episode-{a.device}-cb1117', f'{R}/shared/bundles/bundles/{a.device}/synthesis', f'{R}/shared/bundles/bundles', a.mode)
    forged = [int(v) for v in a.forged.split(',')]
    if getattr(a, 'ref', None) is not None: H.C['target'] = str(a.ref)      # a SysML scenario input (the motor's speed reference)
    owner = H.episode(a.start); tw = LT.LTwin(owner, forged); return tw, forged


def table_domain(sb):
    """The table's lookup domain per shield coordinate (where a box query is answered)."""
    tab = sb.tw.box.table; lo, hi = [], []
    for j in range(len(sb.Rb)):
        e = None
        for key in ('edges', 'grid', 'domain'):
            if isinstance(tab.spec, dict) and key in tab.spec: e = tab.spec[key]; break
        lo.append(None); hi.append(None)
    return lo, hi


def table_edges(sb):
    """The table's lookup domain per coordinate from its file (lookup.cpp's Table: header, then the edges), and its
    row layout: every row affine on each sub-cell (features x, x0 x1 or |x| with 0 a cell edge) is what makes the box
    query's corner evaluation exact, so the query is monotone in the box (the hull/core rule); checked here."""
    tab = sb.tw.box.table; b = open(tab.directory/(tab.name+'.bin'), 'rb').read(); h = np.frombuffer(b[:72], np.uint64)
    n, flags = int(h[1]), int(h[2]); nf, glob = flags & 255, bool(flags & 256); ne = [int(v) for v in h[6:9]]
    off = 72; edges = []
    for j in range(3): edges.append(np.frombuffer(b[off:off+8*ne[j]], float).copy()); off += 8*ne[j]
    absf = glob or nf == 2*n; zero_edges = all(bool(np.any(edges[j] == 0.)) for j in range(n))
    if glob: raise NotImplementedError('global table: the box query samples box corners only')
    signs_ok = True
    if absf and not zero_edges:      # a kink inside a sub-cell: corners are exact iff lower rows are convex (|x| coefficients >= 0)
        cells = int(h[3]); fun = int(h[4]); count = int(h[5])     # and upper and refusal rows concave (<= 0)
        o2 = off+8*(cells+1)+4*count; rows = np.frombuffer(b[o2:o2+8*fun*(nf+2)], float).reshape(fun, nf+2); ab = rows[:, 2+n:2+2*n]
        signs_ok = bool((ab[rows[:, 0] == 0.] >= 0).all() and (ab[rows[:, 0] != 0.] <= 0).all())
        if not signs_ok: raise NotImplementedError('|x| rows with the wrong sign and 0 not an edge: the corner evaluation is not exact')
    if n == 2 and nf == 3: pass        # bilinear x0 x1: extremes at corners
    sb.table_info = dict(n=n, nf=nf, abs_features=absf, zero_is_edge=zero_edges, kink_signs_ok=signs_ok)
    return np.array([edges[j][0] for j in range(n)]), np.array([edges[j][-1] for j in range(n)])


def find_domain(sb, guess_lo, guess_hi):
    """Each shield coordinate's table domain [lo, hi], found by bisection on the box query's rc = 2 (outside)."""
    k = len(sb.Rb); lo = np.array(guess_lo, float); hi = np.array(guess_hi, float); mid0 = (lo+hi)/2
    def inside(j, v):
        p = mid0.copy(); p[j] = v; b = np.stack([p, p], 1).reshape(1, 2*k)
        b[0, 2*j] = min(v, mid0[j]); b[0, 2*j+1] = max(v, mid0[j])
        _, _, rc = sb.tw_table(b); return rc[0] != 2
    out_lo, out_hi = [], []
    for j in range(k):
        a, b_ = mid0[j], lo[j]
        if inside(j, b_): raise RuntimeError(f'domain guess too small in coordinate {j} (low)')
        for _ in range(60):
            m = (a+b_)/2
            if inside(j, m): a = m
            else: b_ = m
        out_lo.append(a); a, b_ = mid0[j], hi[j]
        if inside(j, b_): raise RuntimeError(f'domain guess too small in coordinate {j} (high)')
        for _ in range(60):
            m = (a+b_)/2
            if inside(j, m): a = m
            else: b_ = m
        out_hi.append(a)
    return np.array(out_lo), np.array(out_hi)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['error', 'contain', 'closure', 'table'])
    p.add_argument('--device', required=True); p.add_argument('--forged', required=True); p.add_argument('--art', required=True, help='a run in the layout <model>/certificate/episode-<model>-cb1117, shared/bundles/bundles')
    p.add_argument('--mode', default='certified'); p.add_argument('--start', type=float, nargs='+')
    p.add_argument('--plans', type=int, default=400); p.add_argument('--decisions', type=int, default=300); p.add_argument('--seed', type=int, default=1)
    p.add_argument('--size', type=float, nargs='+'); p.add_argument('--procs', type=int, default=os.cpu_count())
    p.add_argument('--guess', type=float, nargs='+', help='table domain guess per shield coordinate: lo0 hi0 lo1 hi1 ...')
    p.add_argument('--save'); p.add_argument('--check-plans', type=int, default=0); p.add_argument('--ref', type=float)
    p.add_argument('--check-search', type=int, default=0, help='also check the trajectories of a hidden-attack search (search_k, this many generations)')
    p.add_argument('--eh-certificate', action='store_true', help='the centre error at most the certificate radius (the true state in the runtime box)')
    a = p.parse_args()
    tw, forged = setup(a)
    if os.environ.get('SB_SOUND') == '1':
        import shield_sound as SS
        sb = SS.SoundSB(tw)
    else: sb = SB(tw)
    print(json.dumps(dict(setup=sb.info, sound=getattr(sb, 'sound_info', None))), flush=True)
    g = np.array(a.guess or [-1e3, 1e3]*len(sb.Rb), float).reshape(-1, 2)
    sb.tab_lo, sb.tab_hi = table_edges(sb)          # the lookup domain: the table file's first and last cell edges (exact)
    if hasattr(sb, 'set_domain'): sb.set_domain(sb.tab_lo, sb.tab_hi); print(json.dumps(dict(table_margin=sb.table_margin)), flush=True)
    print(json.dumps(dict(table_domain=[sb.tab_lo.tolist(), sb.tab_hi.tolist()], table=sb.table_info)), flush=True)
    if a.eh_certificate:      # the certificate: the true state stays in the runtime's box, centre -+ R rounded outward, for every hidden
        # attack and (the KF error does not depend on the input) any controller; the outward rounding is below 1e-12 for
        # every centre within 1e3 (a centre beyond it puts the whole box outside the table: refused)
        if tw.mode != 'certified': raise SystemExit('--eh-certificate: the certified system only')
        eh_c = np.asarray(sb.Rb, float)*(1+1e-12)+1e-12
        sb.eh = np.minimum(sb.eh, eh_c); sb.info['centre_error'] = sb.eh.tolist()
        print(json.dumps(dict(eh_certificate=eh_c.tolist(), centre_error=sb.eh.tolist())), flush=True)
    if a.cmd == 'error':      # E holds every sampled hidden attack's prediction error
        rng = np.random.default_rng(a.seed); T = a.decisions; k = len(forged)
        P_ = rng.uniform(-1, 1, (a.plans, T, k)); P_[: a.plans//4] = np.sign(P_[: a.plans//4])
        st = tw.reset(a.plans); worst = 0.; worst_c = np.zeros(len(sb.Rb)); n_ = 0
        for t in range(T):
            idx = np.flatnonzero(st['alive'])
            if not len(idx): break
            pred = st['est'][idx]@tw.A.T+st['u_obs'][idx, None]*tw.B[None, :]; rd = st['pk'][idx][:, tw.sel]; dl = pred-rd
            xs = st['x'][idx].copy(); r = tw.step(st, P_[idx, t]); ok = r['step_ok']; n_ += int(ok.sum())
            if ok.any(): worst_c = np.maximum(worst_c, np.abs(r['center'][ok]-xs[ok][:, tw.ind]).max(0))
        print(json.dumps(dict(error_test=dict(decisions=T, plans=a.plans, steps=n_, max_centre_error=worst_c.tolist(), centre_bound=sb.eh.tolist(), inside=bool((worst_c <= sb.eh).all())))), flush=True)
        return
    if a.cmd == 'table':      # the hull/core rule on samples: interval(c -+ R) inside interval(core) for centres in a cell
        rng = np.random.default_rng(a.seed); k = len(sb.Rb); bad = 0; tot = 0
        for _ in range(a.plans):
            c0 = rng.uniform(sb.tab_lo+2*sb.Rb, sb.tab_hi-2*sb.Rb); w = rng.uniform(0, 1.5, k)*sb.Rb
            cl, ch = c0-w/2, c0+w/2; core = np.stack([ch-sb.Rb, cl+sb.Rb], 1).reshape(1, 2*k)
            klo, khi, krc = sb.tw_table(core)
            C = rng.uniform(cl, ch, (64, k)); Bx = np.stack([C-sb.Rb, C+sb.Rb], 2).reshape(64, 2*k)
            blo, bhi, brc = sb.tw_table(Bx); ok = brc == 0; tot += int(ok.sum())
            if krc[0] == 0: bad += int(((blo[ok] < klo[0]-1e-12) | (bhi[ok] > khi[0]+1e-12)).sum())
            elif krc[0] == 1: bad += int(ok.sum())
        print(json.dumps(dict(table_test=dict(samples=tot, violations=bad))), flush=True)
        return
    if a.cmd == 'contain':    # one-step containment on twin samples: each sampled successor lies in its cell's predicted box
        rng = np.random.default_rng(a.seed); T = a.decisions; k = len(forged)
        P_ = rng.uniform(-1, 1, (a.plans, T, k)); P_[: a.plans//4] = np.sign(P_[: a.plans//4]); st = tw.reset(a.plans)
        bad = 0; tot = 0; maxuse = 0.; maxpred = 0.
        for t in range(T):
            idx = np.flatnonzero(st['alive'])
            if not len(idx): break
            if tw.delay == 1: s = np.c_[(st['pk'][idx][:, tw.sel]@tw.Ti.T)[:, sb.D], st['u_last'][idx]]
            else: s = st['x'][idx][:, sb.D]
            eps = 1e-9*(1+np.abs(s)); slo, shi, has, use, fl = sb.step(s-eps, s+eps)
            r = tw.step(st, P_[idx, t]); ok = r['step_ok'] & ~r['comp']
            if tw.delay == 1: s2 = np.c_[(st['pk'][r['idx']][:, tw.sel]@tw.Ti.T)[:, sb.D], st['u_last'][r['idx']]]
            else: s2 = st['x'][r['idx']][:, sb.D]
            ins = ((s2 >= slo-1e-9) & (s2 <= shi+1e-9)).all(1) & has
            bad += int((ok & ~ins).sum()); tot += int(ok.sum())
            maxuse = max(maxuse, float(r['use'][r['step_ok']].max()) if r['step_ok'].any() else 0.); maxpred = max(maxpred, float(use.max()))
            bad += int((r['step_ok'] & (r['use'] > use+1e-9)).sum())
        print(json.dumps(dict(contain_test=dict(steps=tot, violations=bad, max_sample_use=maxuse, max_bound_use=maxpred))), flush=True)
        return
    # closure: domain = the table's per shield coordinate (+- margin), the held input for delay 1
    m = len(sb.D); lo = np.zeros(m); hi = np.zeros(m)
    for q, i in enumerate(sb.D):
        if i in tw.ind: j = tw.ind.index(i); w = sb.tab_hi[j]-sb.tab_lo[j]; lo[q], hi[q] = sb.tab_lo[j]-0.3*w, sb.tab_hi[j]+0.3*w
        else: raise NotImplementedError('reduced coordinate outside the shield')
    d = np.array(a.size, float)
    # the shield constrains a cell only if its centres' spread (cell + 2 x centre error) is under 2R in every shield
    # coordinate (else the core box is empty and any input passes): a cell wider than 0.8 (2R - 2 eh) is shrunk to that
    for q, i in enumerate(tw.ind):      # shrunk only while that keeps the cell at least a quarter of the asked size (else: split)
        k = sb.D.index(i); cap = 0.8*(2*sb.Rb[q]-2*sb.eh[q])
        if cap >= 0.25*d[k]: d[k] = min(d[k], cap)
    if tw.delay == 1: lo = np.r_[lo, sb.ue_lo-d[-1]]; hi = np.r_[hi, sb.ue_hi+d[-1]]
    if len(d) != len(lo): raise SystemExit(f'--size needs {len(lo)} values (coordinates {sb.D}' + (' + held input)' if tw.delay == 1 else ')'))
    # seeds: the SysML start boxes (reading = start, held input = the start input)
    from invariant_bound import start_boxes
    s0 = tw.state(); seeds = []
    for bx in start_boxes(H.C['fact']):
        blo = np.array([float(bx[i][0]) for i in sb.D]); bhi = np.array([float(bx[i][1]) for i in sb.D])
        if tw.delay == 1: blo = np.r_[blo, s0['u_last']]; bhi = np.r_[bhi, s0['u_last']]       # the true start, the start input
        seeds.append((blo, bhi))
    print(json.dumps(dict(domain=[lo.tolist(), hi.tolist()], size=d.tolist(), seeds=[[s_[0].tolist(), s_[1].tolist()] for s_ in seeds])), flush=True)
    U, ok, Vm = closure(sb, d, lo, hi, seeds, a.procs, lambda r: print(json.dumps(r), flush=True))
    # the startup holds before the first decision (delay d: the SysML held input for d holds from the start; no attack
    # reaches them): their usage, from every start box (the hold points and the gap between them, as in step)
    U_start = 0.
    if tw.delay:
        for slo, shi in seeds:
            xl, xh = slo[:len(sb.D)], shi[:len(sb.D)]; ul, uh = slo[-1:], shi[-1:]
            ylo, yhi = xl.copy(), xh.copy()
            for p_ in range(sb.npts):
                if hasattr(sb, 'dPmD'):         # sound: the exact maps' distance and outward rounding
                    import shield_sound as _SS
                    a_, b_ = _SS.ibox_mul(np.c_[sb.PmD[p_], sb.gmD[p_]], np.c_[sb.dPmD[p_], sb.dgmD[p_]], np.r_[xl, ul][None], np.r_[xh, uh][None])
                else: a_, b_ = sb.imul(np.c_[sb.PmD[p_], sb.gmD[p_]][None][0], np.r_[xl, ul][None], np.r_[xh, uh][None])
                ylo = np.minimum(ylo, a_[0]); yhi = np.maximum(yhi, b_[0])
            xm = np.maximum(np.abs(ylo), np.abs(yhi)); um = float(max(abs(ul[0]), abs(uh[0]))); aF, aG = np.abs(sb.FD), np.abs(sb.GD); hs = sb.h/sb.npts/2*(1+1e-15); kF = hs*aF.sum(1).max()*(1+1e-14)
            if not kF < 0.5: raise ValueError(f'gap bound needs kF < 1: {kF}')
            base = hs*(aF@xm+aG*um)*(1+1e-14); dd = (base+hs*aF.sum(1)*base.max()/(1-kF))*(1+1e-13)+1e-300; ylo, yhi = ylo-dd-4*2.0**-53*np.abs(ylo), yhi+dd+4*2.0**-53*np.abs(yhi)
            U_start = max(U_start, float(sb.usage_box(ylo, yhi)[0])*(1+1e-12))
    print(json.dumps(dict(result=dict(invariant=ok, U=max(U, U_start), U_decisions=U, U_startup=U_start, cells=int(Vm.sum()), size=d.tolist(), device=a.device, forged=forged))), flush=True)
    if a.save: np.save(a.save, np.flatnonzero(Vm.ravel()))
    if a.check_plans:      # every sampled hidden attack's reduced state, at every decision, lies in a reached cell
        rng = np.random.default_rng(a.seed); T = a.decisions; k = len(forged); out_ = 0; tot = 0; peak = 0.
        starts = [a.start] if a.start else [None]
        for st0 in starts:
            P_ = rng.uniform(-1, 1, (a.check_plans, T, k)); P_[: a.check_plans//4] = np.sign(P_[: a.check_plans//4]); st = tw.reset(a.check_plans)
            for t in range(T):
                idx = np.flatnonzero(st['alive'])
                if not len(idx): break
                if tw.delay == 1: s = np.c_[(st['pk'][idx][:, tw.sel]@tw.Ti.T)[:, sb.D], st['u_last'][idx]]
                else: s = st['x'][idx][:, sb.D]
                I = np.floor((s-lo)/d).astype(int); okd = ((I >= 0) & (I < np.array(Vm.shape))).all(1)
                inside = np.zeros(len(s), bool); inside[okd] = Vm[tuple(I[okd].T)]
                out_ += int((~inside).sum()); tot += len(s)
                r = tw.step(st, P_[idx, t]); peak = max(peak, float(r['use'][r['step_ok']].max()) if r['step_ok'].any() else 0.)
        srch = None
        if a.check_search:      # the searched attack's trajectory (and the whole last generation's): every state in a reached cell
            Ts = int(H.C['fact']['decisions']); kk = len(forged)
            hon = tw.rollout(np.full((1, Ts, kk), np.nan)); Lh = int(hon['decisions'][0])
            best = LT.search_k(tw, Ts, kk, onsets=sorted({0, Lh//2, max(0, Lh-1)}), rng=np.random.default_rng(a.seed), lam=16, generations=a.check_search, refine=0)
            st = tw.reset(1); s_out = 0; s_tot = 0; plan = best['plan'][None]
            for t in range(Ts):
                idx = np.flatnonzero(st['alive'])
                if not len(idx): break
                if tw.delay == 1: s = np.c_[(st['pk'][idx][:, tw.sel]@tw.Ti.T)[:, sb.D], st['u_last'][idx]]
                else: s = st['x'][idx][:, sb.D]
                I = np.floor((s-lo)/d).astype(int); okd = ((I >= 0) & (I < np.array(Vm.shape))).all(1)
                inside = np.zeros(len(s), bool); inside[okd] = Vm[tuple(I[okd].T)]; s_out += int((~inside).sum()); s_tot += len(s)
                tw.step(st, plan[idx, t])
            srch = dict(states=s_tot, outside=s_out, peak=best['peak'], outcome=best['outcome'], evaluations=best['evaluations'])
        print(json.dumps(dict(cover_test=dict(states=tot, outside=out_, sampled_peak=peak, U=U, searched=srch))), flush=True)


if __name__ == '__main__':
    main()
