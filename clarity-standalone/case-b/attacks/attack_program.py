"""The stealthy-attack convex program (2026-11-16), shared by the attacker and the yardstick.

KF coordinates. e_0: prior error at the current decision (KF prior minus truth);
r_0: its residual. Forged readings get injections d_t (U selects them); truthful
readings carry rounding q_t (P selects them): known 0 in the attacker's plan,
free in [-w, w] for the yardstick's upper value.
  e_1     = e_0 + K (r_0 + U d_0)
  e_{t+1} = M e_t + K (U d_t + P q_t),          M = (I - K C) A,  t >= 1
  r_t     = -C A e_t + U d_t + P q_t,            t >= 1
  ||L' r_t|| <= sqrt(budget_t)                   (S^-1 = L L'; CUSUM, threshold 0)
  maximize sign * (A e_H)[c]                      (the prior error H decisions ahead)
Built once per horizon H with sparse blocks; a solve only changes b and q.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import numpy as np
import scipy.sparse as sp
import clarabel


class AttackProgram:
    def __init__(self, A, K, C, S, forged, H, *, rounding=None):
        A, K, C = map(np.asarray, (A, K, C))
        n, m = A.shape[0], C.shape[0]
        self.n, self.m, self.H = n, m, H
        truthful = [i for i in range(m) if i not in forged]
        U = np.eye(m)[:, forged]; P = np.eye(m)[:, truthful]
        k, p = U.shape[1], (P.shape[1] if rounding is not None else 0)
        self.k, self.p, self.A, self.K = k, p, A, K
        L = np.linalg.cholesky(np.linalg.inv(S)); self.L = L
        M = (np.eye(n)-K@C)@A
        nd, ne, nz = k*H, n*(H+1), p*H
        self.od, self.oe, self.oz = 0, nd, nd+ne
        nv = nd+ne+nz
        Hm = H-1   # steps t = 1 .. H-1
        # --- equalities: E block rows 0..H
        Ie = sp.eye(ne, format='csr')
        shift = sp.diags([np.r_[0., np.ones(Hm)]], [-1], shape=(H+1, H+1))      # (t+1, t) for t >= 1
        Eq_e = Ie-sp.kron(shift, sp.csr_matrix(M))
        dsel = sp.vstack([sp.csr_matrix((1, H)), sp.eye(H)])                     # row t+1 <- d_t
        Eq_d = -sp.kron(dsel, sp.csr_matrix(K@U))
        blocks = [Eq_d, Eq_e]
        if p:
            zsel = sp.vstack([sp.csr_matrix((1, H)), sp.diags([np.r_[0., np.ones(Hm)]], [0])])   # q_t for t >= 1
            blocks.append(-sp.kron(zsel, sp.csr_matrix(K@P)))
        Aeq = sp.hstack(blocks, format='csr')
        # --- second-order cones, one per step: s = [sqrt(budget); L' r_t] = b - A x
        LU, LCA, LP = L.T@U, L.T@C@A, L.T@P
        cone_d = sp.kron(sp.eye(H), sp.vstack([sp.csr_matrix((1, k)), sp.csr_matrix(-LU)]))
        esel = sp.hstack([sp.diags([np.r_[0., np.ones(Hm)]], [0]), sp.csr_matrix((H, 1))])       # e_t for t >= 1
        cone_e = sp.kron(esel, sp.vstack([sp.csr_matrix((1, n)), sp.csr_matrix(LCA)]))
        cblocks = [cone_d, cone_e]
        if p:
            cblocks.append(sp.kron(sp.diags([np.r_[0., np.ones(Hm)]], [0]), sp.vstack([sp.csr_matrix((1, p)), sp.csr_matrix(-LP)])))
        Acone = sp.hstack(cblocks, format='csr')
        rows = [Aeq, Acone]; cones = [clarabel.ZeroConeT(ne)]+[clarabel.SecondOrderConeT(1+m)]*H
        if p:
            box = sp.hstack([sp.csr_matrix((2*nz, nd+ne)), sp.vstack([sp.eye(nz), -sp.eye(nz)])])
            rows.append(box); cones.append(clarabel.NonnegativeConeT(2*nz))
            self.box_b = np.tile(np.asarray(rounding, float), 2*H)
        self.Amat = sp.vstack(rows, format='csc'); self.cones = cones; self.nv = nv
        self.ne, self.cone0 = ne, ne
        self.P0 = sp.csc_matrix((nv, nv))
        st = clarabel.DefaultSettings(); st.verbose = False; st.max_iter = 400
        self.settings = st

    def solve(self, e0, r0, budgets, coordinate, sign, q1=None):
        """budgets: per-step detector budgets (length H); q1: the known rounding of
        the next packet (reading units, all m readings), if known.
        Returns (value, d (H x k)) or (None, None)."""
        n, m, H = self.n, self.m, self.H
        b = np.zeros(self.Amat.shape[0])
        b[0:n] = e0
        b[n:2*n] = e0+self.K@r0
        c0 = self.cone0
        b[c0:c0+(1+m)*H:1+m] = np.sqrt(np.maximum(budgets, 0.))
        b[c0+1:c0+1+m] = self.L.T@r0
        if q1 is not None and H > 1:
            # step 1: r_1 = -C A e_1 + U d_1 + q1 (truthful rounding known)
            b[c0+(1+m)+1:c0+2*(1+m)] = self.L.T@np.asarray(q1, float)
            b[n*2:n*3] = b[n*2:n*3] + self.K@np.asarray(q1, float) if H > 1 else b[n*2:n*3]
        if self.p:
            b[c0+(1+m)*H:] = self.box_b
        q = np.zeros(self.nv)
        q[self.oe+n*H:self.oe+n*(H+1)] = -sign*self.A[coordinate]
        sol = clarabel.DefaultSolver(self.P0, q, self.Amat, b, self.cones, self.settings).solve()
        self.status = str(sol.status)
        if self.status not in ('Solved', 'AlmostSolved'):
            return None, None
        x = np.asarray(sol.x, float)
        return -float(sol.obj_val), x[:self.k*H].reshape(H, self.k)


class CusumAttackProgram:
    """The attack program with the exact CUSUM (threshold tau > 0), in normalized
    units: v_t = L' r_t / sqrt(b), score s_t >= |v_t|^2 (rotated cone), CUSUM
    g_t in multiples of the drift b:
        s_t <= drift_t/b + g_{t+1} - g_t,   0 <= g_{t+1} <= tau/b,   g_0 = g0/b.
    An attacker may spend the threshold and earn it back. Same dynamics and
    objective as AttackProgram (prior error of the chosen coordinate at H)."""
    def __init__(self, A, K, C, S, forged, H, tau, drift, *, rounding=None):
        A, K, C = map(np.asarray, (A, K, C))
        n, m = A.shape[0], C.shape[0]
        self.n, self.m, self.H, self.tau, self.b = n, m, H, float(tau), float(drift)
        U = np.eye(m)[:, forged]; k = U.shape[1]
        truthful = [i for i in range(m) if i not in forged]
        P = np.eye(m)[:, truthful]; p = len(truthful) if rounding is not None else 0
        self.p = p
        self.k, self.A, self.K = k, A, K
        L = np.linalg.cholesky(np.linalg.inv(S)); self.L = L; self.Ln = L/np.sqrt(self.b)
        M = (np.eye(n)-K@C)@A
        nd, ne = k*H, n*(H+1)
        D = lambda t: k*t; E = lambda t: nd+n*t; Sv = lambda t: nd+ne+t; G = lambda t: nd+ne+H+t
        Z = lambda t: nd+ne+H+(H+1)+p*(t-1)       # truthful rounding q_t, t >= 1 (yardstick only)
        self.oe = nd; nv = nd+ne+H+(H+1)+p*max(0, H-1)
        rows, cols, vals = [], [], []
        def put(r0, c0, block):
            block = np.atleast_2d(block); ii, jj = np.nonzero(block)
            rows.extend((r0+ii).tolist()); cols.extend((c0+jj).tolist()); vals.extend(block[ii, jj].tolist())
        r = 0
        put(r, E(0), np.eye(n)); r += n
        for t in range(H):
            put(r, E(t+1), np.eye(n)); put(r, D(t), -K@U)
            if t > 0: put(r, E(t), -M)
            if t > 0 and p: put(r, Z(t), -K@P)
            r += n
        put(r, G(0), [[1.]]); self.row_g0 = r; r += 1
        self.n_zero = r
        self.row_budget = r
        for t in range(H):                       # s_t - g_{t+1} + g_t <= drift_t/b
            put(r, Sv(t), [[1.]]); put(r, G(t+1), [[-1.]]); put(r, G(t), [[1.]]); r += 1
        self.row_gbox = r
        for t in range(1, H+1):                  # 0 <= g_t <= tau/b
            put(r, G(t), [[-1.]]); r += 1
            put(r, G(t), [[1.]]); r += 1
        self.row_zbox = r
        for t in range(1, H):                    # |q_t| <= rounding bound (yardstick)
            for j in range(p):
                put(r, Z(t)+j, [[1.]]); r += 1
                put(r, Z(t)+j, [[-1.]]); r += 1
        self.zbox = np.tile(np.repeat([rounding[i] for i in truthful], 2), max(0, H-1)) if p else np.zeros(0)
        self.n_nonneg = r-self.n_zero
        LnU, LnCA = self.Ln.T@U, self.Ln.T@C@A
        self.row_cone = []
        for t in range(H):                       # ||(2 v_t, s_t - 1)|| <= s_t + 1
            self.row_cone.append(r)
            put(r, Sv(t), [[-1.]]); put(r+1, Sv(t), [[-1.]])
            put(r+2, D(t), -2*LnU)
            if t > 0: put(r+2, E(t), 2*LnCA)
            if t > 0 and p: put(r+2, Z(t), -2*(self.Ln.T@P))
            r += 2+m
        self.Amat = sp.csc_matrix((vals, (rows, cols)), shape=(r, nv))
        self.cones = [clarabel.ZeroConeT(self.n_zero), clarabel.NonnegativeConeT(self.n_nonneg)]+[clarabel.SecondOrderConeT(2+m)]*H
        self.nv = nv; self.P0 = sp.csc_matrix((nv, nv))
        st = clarabel.DefaultSettings(); st.verbose = False; st.max_iter = 2000
        st.tol_gap_abs = 1e-7; st.tol_gap_rel = 1e-7; st.tol_feas = 1e-7
        self.settings = st

    def solve(self, e0, r0, drifts, g0, coordinate, sign, q1=None):
        n, m, H = self.n, self.m, self.H
        bv = np.zeros(self.Amat.shape[0])
        bv[0:n] = e0; bv[n:2*n] = e0+self.K@r0
        if q1 is not None and H > 1: bv[2*n:3*n] += self.K@np.asarray(q1, float)
        bv[self.row_g0] = g0/self.b
        bv[self.row_budget:self.row_budget+H] = np.asarray(drifts, float)/self.b
        bv[self.row_gbox+1:self.row_gbox+2*H:2] = self.tau/self.b
        if self.p: bv[self.row_zbox:self.row_zbox+len(self.zbox)] = self.zbox
        for row in self.row_cone: bv[row] = 1.; bv[row+1] = -1.
        c0 = self.row_cone[0]; bv[c0+2:c0+2+m] = 2*(self.Ln.T@r0)
        if q1 is not None and H > 1:
            c1 = self.row_cone[1]; bv[c1+2:c1+2+m] = 2*(self.Ln.T@np.asarray(q1, float))
        q = np.zeros(self.nv); q[self.oe+n*H:self.oe+n*(H+1)] = -sign*self.A[coordinate]
        sol = clarabel.DefaultSolver(self.P0, q, self.Amat, bv, self.cones, self.settings).solve()
        self.status = str(sol.status)
        if self.status not in ('Solved', 'AlmostSolved'):
            return None, None
        x = np.asarray(sol.x, float)
        return -float(sol.obj_val), x[:self.k*H].reshape(H, self.k)
