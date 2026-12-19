"""Upper bound on every hidden attack by an inductive invariant (2026-11-28; buck, prototype).

Instead of unrolling the loop decision by decision (reach_bound.py), find a set S of closed-loop states
that holds the start and that one decision maps into itself under every zero-alarm attack (a robust
positively invariant set); then every attacked episode stays in S, and U = the largest usage of a hold
from S. Methods followed:
  error split   the KF's model is the plant (to 1 ulp), so the estimation error eps = A^-1 (pred - y)
                follows eps' = M eps + K_j eta whatever the controller does (Murguia & Ruths, arXiv
                1710.06967): its own invariant set E (a Jordan-coordinate ball, radius from the contraction
                of M), independent of the rest;
  reduced state the rest is s = (y0, y1, u_last): the delayed reading and the held input (the plant state
                is x = P y + g u_last; the controller's memory is constant on continuing states, its band
                being the completion band; its time input is taken over [0, 1]);
  closure       (`closure`, the one that works) S = a union of grid cells: the forward closure of the cell
                abstraction from the start's cell (cell-to-cell mapping; abstraction-based verification;
                Zhou & Tripakis's union of boxes, arXiv 2312.10842): every reached cell's one-step image is
                covered by reached cells, so the union is invariant by construction. The reachable states
                lie on a thin set (the input is nearly a function of the reading plus the attack's spread),
                which a union of cells follows and a convex set does not;
  template      (`run`, fails here: the convex hull of the thin set holds states that leave it) template
                polyhedra (Sankaranarayanan, Sipma & Manna, VMCAI 2005), the one-step support iteration of
                Teichrib & Schulze Darup (arXiv 2504.11125), Kleene iteration with widening;
  one step      per box the closed loop of reach_bound (DeepZ network, the table shield's hull/core or
                exact cell limits, centres whose box leaves the table refused, the hold's usage), one
                decision only, so nothing compounds (`--k` > 1: k decisions per transition; looser here, the
                bounding box of a k-step image loses the reading-input correlation).
Kernels: `--kernel sound` (kernel_sound, sound_setup) bounds every float64 rounding and encloses the hold maps
exactly: the proof (assumptions in BOUNDS-ASSUMPTIONS.md); `cell` and `batch` are float64 prototypes (and `batch`'s
CuPy/torch variants, kernel_xp, an experiment: CPU was faster).
Usage: python invariant_bound.py closure --forged 0 (+ hidden_attack's setup options) --size DI DV DU [--save F]"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import argparse, json, math, os, time
import numpy as np

import hidden_attack as H
import reach_bound as RB

NS = 9          # symbols per box: y0, y1, u_last (the box), eps0, eps1 (E), eta (attack), time input, m0, m1 (measurement error)


def jordan(M):
    """Real T with M = T [[a, -b], [b, a]] T^-1 (complex pair) and the spectral radius."""
    ev, V = np.linalg.eig(M); k = int(np.argmax(ev.imag)) if np.iscomplexobj(ev) and abs(ev.imag).max() > 0 else None
    if k is None: raise NotImplementedError('real eigenvalues')
    T = np.column_stack([V[:, k].real, V[:, k].imag]); return T, float(abs(ev[k]))


class Inv:
    def __init__(self, bd, *, ndir=24):
        self.bd = bd; tw = bd.tw; self.tw = tw; j, o = tw.j, tw.o
        if j != 0 and os.environ.get('RB_KERNEL') != 'sound': raise NotImplementedError('forged voltage: the sound kernel only')
        A, K = tw.A, tw.K; self.A = A
        if np.abs(A-bd.P).max() > 1e-12 or np.abs(tw.B-bd.g).max() > 1e-12: raise ValueError('the KF model is not the plant')
        self.hbar = math.sqrt((tw.tau+tw.b)/tw.W[j, j])*(1+1e-9)
        # eps' = A eps + K r, r_o = -(A eps)_o, r_j = kappa (A eps)_o + eta
        self.M = A-np.outer(K[:, o], A[o])+bd.kappa*np.outer(K[:, j], A[o]); self.Kj = K[:, j].copy()
        T, rho = jordan(self.M); Ti = np.linalg.inv(T)
        if rho >= 1: raise ValueError('eps dynamics not contracting')
        s = tw.state(); pred = s['est']@A.T+s['u_obs']*tw.B; eps0 = np.linalg.solve(A, pred-s['packet'])
        r0 = float(np.linalg.norm(Ti@eps0)); rw = float(np.linalg.norm(Ti@self.Kj))*self.hbar
        self.rE = max(r0, rw/(1-rho))*(1+1e-6)+1e-15          # ||T^-1 eps||_2 <= rE for ever (induction)
        self.TE = T*self.rE                                    # E inside T [-rE, rE]^2 (box over the ball)
        self.s0 = np.array([s['packet'][0], s['packet'][1], s['u_last']])
        self.info = dict(rho_eps=rho, rE=self.rE, eps0=eps0.tolist(), hbar=self.hbar, eps_box=np.abs(self.TE).sum(1).tolist())
        # template directions over s = (y0, y1, u): Jordan directions of the plant in the y plane, +-u, mixed
        TP, _ = jordan(bd.P); TPi = np.linalg.inv(TP)
        self.sig = np.array([0.3, 0.1, 0.1])                    # rough spreads (normalisation of the directions only)
        dirs = []
        for th in np.linspace(0, 2*np.pi, ndir, endpoint=False):
            dy = TPi.T@np.array([math.cos(th), math.sin(th)]); dy = dy*self.sig[:2]; dy /= np.linalg.norm(dy)
            dirs.append(np.r_[dy, 0.]); dirs += [np.r_[dy, 1.]/math.sqrt(2), np.r_[dy, -1.]/math.sqrt(2)]
        dirs += [np.array([0., 0., 1.]), np.array([0., 0., -1.])]
        for k in range(2):
            for sg in (1., -1.): e = np.zeros(3); e[k] = sg; dirs.append(e)
        self.D = np.array(dirs)/self.sig[None, :]               # covectors in s coordinates
        self.D /= np.linalg.norm(self.D*self.sig[None, :], axis=1)[:, None]

    # -- one decision from a box ------------------------------------------------------------------
    def box_step(self, lo, hi):
        """For s in the box [lo, hi] (and every eps in E, attack, time): the support of the successor in
        every template direction (-inf if no successor), the hold's usage bound, flags."""
        bd, tw = self.bd, self.tw; mdl = bd.mdl; A_, B_, Cb, Db = mdl.bounds
        c = (lo+hi)/2; r = (hi-lo)/2; z = np.zeros(NS)
        def form(c0, g): return np.asarray(c0, float), np.asarray(g, float)
        Gy = np.zeros((2, NS)); Gy[0, 0], Gy[1, 1] = r[0], r[1]; cy = c[:2]
        gu = np.zeros(NS); gu[2] = r[2]; cu = c[2]
        Ge = np.zeros((2, NS)); Ge[:, 3:5] = self.TE                       # eps
        geta = np.zeros(NS); geta[5] = self.hbar
        x_c = bd.P@cy+bd.g*cu; x_G = bd.P@Gy+np.outer(bd.g, gu)
        AE = self.A@Ge                                                      # A eps (centre 0)
        rep0_c, rep0_G = cy[0], Gy[0]+AE[0]+bd.kappa*AE[1]+geta
        rep1_c, rep1_G = cy[1], Gy[1]
        ob_c = np.array([(rep0_c-(A_+B_)/2)/((B_-A_)/2), (rep1_c-mdl.target)/(Db-Cb), 0., 0.5])
        ob_G = np.vstack([rep0_G/((B_-A_)/2), rep1_G/(Db-Cb), np.zeros(NS), np.r_[np.zeros(6), 0.5]])
        p = bd.network(ob_c, ob_G)
        epn_G = self.M@Ge+np.outer(self.Kj, geta)                           # eps' (centre 0)
        cen_c, cen_G = x_c, x_G+self.A@epn_G
        rr = np.abs(cen_G).sum(1); c_lo, c_hi = cen_c-rr, cen_c+rr
        if bd.cells is not None:          # every centre's box c -+ R leaves the table's domain: refused (no hold, the episode ends)
            E_ = bd.cells.edges
            if any(c_hi[k]-bd.R[k] < E_[k][0] or c_lo[k]+bd.R[k] > E_[k][-1] for k in range(2)):
                return np.full(len(self.D), -np.inf), 0., dict(done=False, refused=True, refused_all=True, cells=False, succ=None)
            # centres whose box leaves the domain are refused (no hold, no successor): the shield's limits only
            # over the others (the forms below still cover the whole box: a superset of the continuing states)
            c_lo = np.maximum(c_lo, [E_[k][0]+bd.R[k] for k in range(2)]); c_hi = np.minimum(c_hi, [E_[k][-1]-bd.R[k] for k in range(2)])
        u, sh = bd.clip(p, c_lo, c_hi); cells = False
        if bd.cells is not None and sh is not None and not sh['decided']:
            lim = bd.cells.limits(c_lo, c_hi)
            if lim is not None:
                class _Z: pass
                Zc = _Z(); Zc.c, Zc.G = cen_c, cen_G
                u, sh = bd.clip_cells(p, Zc, np.eye(2), lim); cells = True
        use = self.usage(x_c, x_G, u)
        refused = sh is not None and sh.get('hull') is None
        done = lo[1] >= tw.done_lo and hi[1] <= tw.done_hi
        if done: return np.full(len(self.D), -np.inf), use, dict(done=True, refused=refused, cells=cells, succ=None)
        # successor s' = (x, u)
        sc = np.r_[x_c, u.c]; sG = np.vstack([x_G, u.g])
        sup = self.D@sc+np.abs(self.D@sG).sum(1)+np.abs(self.D[:, 2])*u.e
        rad = np.abs(sG).sum(1); rad[2] += u.e
        return sup, use, dict(done=False, refused=refused, cells=cells, succ=(sc-rad, sc+rad))

    # -- many boxes at once (the same operations as box_step, vectorized over the boxes) ------------------
    def _table_batch(self, boxes):
        """Bound.table for many boxes (lo0, hi0, lo1, hi1): (lo, hi, ok) with the table's interval over each box
        at its centre, clamped to -+V; ok False where the query refuses or the interval is empty."""
        import ctypes
        tw = self.tw; tab = tw.box.table
        if not hasattr(self, '_lk'):
            f = tab.lib._FuncPtr(('lookup_interval', tab.lib)); f.argtypes = [ctypes.c_void_p]*4; f.restype = ctypes.c_int
            self._lk = (f, tab.handle, H._batch_lookup(), ctypes.cast(tab.lib.lookup_interval, ctypes.c_void_p).value)
        f, handle, batch, fp = self._lk; N = len(boxes)
        Bx = np.ascontiguousarray(boxes, float); Pt = np.ascontiguousarray(np.stack([(Bx[:, 0]+Bx[:, 1])/2, (Bx[:, 2]+Bx[:, 3])/2], 1))
        Out = np.zeros((N, 2)); rc = np.ones(N, np.int64); ks = np.ascontiguousarray(np.arange(N), np.int64)
        if batch is not None: batch(fp, handle, N, ks.ctypes.data, Pt.ctypes.data, Bx.ctypes.data, Out.ctypes.data, rc.ctypes.data)
        else:
            for k in range(N): rc[k] = f(handle, Pt.ctypes.data+16*k, Bx.ctypes.data+32*k, Out.ctypes.data+16*k)
        lo, hi = Out[:, 0], Out[:, 1]; ok = (rc == 0) & (lo <= hi); V = self.bd.V
        lo, hi = np.maximum(lo, -V), np.minimum(hi, V); ok &= lo <= hi
        return lo, hi, ok

    @staticmethod
    def _vmax(pc, pg, pe, Lmin, Lmax):
        """reach_bound.vmax over a batch: p = (pc, pg, pe) affine forms, limits [Lmin, Lmax]."""
        r = np.abs(pg).sum(1)+pe; plo, phi = pc-r, pc+r
        keep = plo >= Lmax; flat = ~keep & (phi <= Lmin); mix = ~keep & ~flat
        l, u = plo-Lmax, phi-Lmin
        with np.errstate(divide='ignore', invalid='ignore'): lam = np.where(mix, u/(u-l), 0.)
        mu = -lam*l/2; Lc, Lr = (Lmin+Lmax)/2, (Lmax-Lmin)/2
        oc = np.where(keep, pc, np.where(flat, Lc, lam*pc+(1-lam)*Lc+mu))
        og = np.where(keep[:, None], pg, np.where(flat[:, None], 0., lam[:, None]*pg))
        oe = np.where(keep, pe, np.where(flat, Lr, lam*pe+(1-lam)*Lr+mu))
        return oc, og, oe

    def batch_step(self, L, Hh):
        """box_step for many boxes [L_i, Hh_i]: successor boxes (lo, hi), usage, has-successor, flags. Boxes whose
        shield is undecided and whose exact cell limits apply are recomputed one by one by box_step."""
        bd, tw = self.bd, self.tw; mdl = bd.mdl; A_, B_, Cb, Db = mdl.bounds; B = len(L)
        c = (L+Hh)/2; r = (Hh-L)/2
        Gy = np.zeros((B, 2, NS)); Gy[:, 0, 0], Gy[:, 1, 1] = r[:, 0], r[:, 1]; cy = c[:, :2]
        gu = np.zeros((B, NS)); gu[:, 2] = r[:, 2]; cu = c[:, 2]
        Ge = np.zeros((2, NS)); Ge[:, 3:5] = self.TE
        geta = np.zeros(NS); geta[5] = self.hbar
        x_c = cy@bd.P.T+bd.g[None, :]*cu[:, None]; x_G = np.einsum('ij,bjs->bis', bd.P, Gy)+bd.g[None, :, None]*gu[:, None, :]
        AE = self.A@Ge
        rep0_G = Gy[:, 0]+(AE[0]+bd.kappa*AE[1]+geta)[None, :]
        ob_c = np.stack([(cy[:, 0]-(A_+B_)/2)/((B_-A_)/2), (cy[:, 1]-mdl.target)/(Db-Cb), np.zeros(B), np.full(B, 0.5)], 1)
        ob_G = np.zeros((B, 4, NS)); ob_G[:, 0] = rep0_G/((B_-A_)/2); ob_G[:, 1] = Gy[:, 1]/(Db-Cb); ob_G[:, 3, 6] = 0.5
        # network (Bound.network, DeepZ) over the batch. The fresh symbols each tanh layer adds (a diagonal per
        # neuron) are kept implicitly: only their row sums and their images through the later layers are needed
        # (beta >= 0, lam >= 0), so no (B, 64, 64) diagonal is built. Same quantities as Bound.network.
        alo, ahi = mdl.action_bounds; mid, half = (alo+ahi)/2, (ahi-alo)/2
        if os.environ.get('RB_NET') == 'diag':
            cc, G = ob_c, ob_G; nl = len(bd.layers)
            def tanh_b(cc, G):
                rr = np.abs(G).sum(2); l, u = cc-rr, cc+rr; tl, tu = np.tanh(l), np.tanh(u)
                lam = np.minimum(1-tl**2, 1-tu**2); mu = (tu+tl-lam*(u+l))/2; beta = np.abs(tu-tl-lam*(u-l))/2
                k = cc.shape[1]; D_ = np.zeros((len(cc), k, k)); D_[:, np.arange(k), np.arange(k)] = beta
                return lam*cc+mu, np.concatenate([lam[:, :, None]*G, D_], 2)
            for i, (Wt, bt) in enumerate(bd.layers):
                cc, G = cc@Wt.T+bt[None, :], np.einsum('ij,bjs->bis', Wt, G)
                if i < nl-1: cc, G = tanh_b(cc, G)
            cc, G = tanh_b(cc, G)
            pc = mid+half*cc[:, 0]; pg = half*G[:, 0, :NS]; pe = half*np.abs(G[:, 0, NS:]).sum(1)+bd.f32*(1+np.abs(pc))
        else:
            (W1, b1), (W2, b2), (W3, b3) = bd.layers
            def coef(cc, rr):
                l, u = cc-rr, cc+rr; tl, tu = np.tanh(l), np.tanh(u)
                lam = np.minimum(1-tl**2, 1-tu**2); mu = (tu+tl-lam*(u+l))/2; beta = np.abs(tu-tl-lam*(u-l))/2
                return lam, mu, beta
            c1 = ob_c@W1.T+b1; G1 = np.matmul(W1, ob_G)                                  # (B,64), (B,64,NS)
            lam1, mu1, be1 = coef(c1, np.abs(G1).sum(2)); c1 = lam1*c1+mu1; G1 = lam1[:, :, None]*G1
            c2 = c1@W2.T+b2; G2 = np.matmul(W2, G1); F2 = be1@np.abs(W2).T                  # F2: row sums of |W2 diag(be1)|
            lam2, mu2, be2 = coef(c2, np.abs(G2).sum(2)+F2); c2 = lam2*c2+mu2; G2 = lam2[:, :, None]*G2
            w = W3[0][None, :]*lam2                                                          # (B,64): W3 diag(lam2)
            c3 = c2@W3[0]+b3[0]; g3 = np.einsum('bi,bis->bs', W3[0][None, :]*np.ones_like(lam2), G2)
            f1 = np.abs(np.einsum('bi,ij->bj', w, W2))*be1                                   # layer-1 fresh symbols at the output
            f2 = np.abs(W3[0])[None, :]*be2                                                  # layer-2 fresh symbols at the output
            fs = f1.sum(1)+f2.sum(1)
            lam3, mu3, be3 = coef(c3, np.abs(g3).sum(1)+fs); c3 = lam3*c3+mu3
            pc = mid+half*c3; pg = half*lam3[:, None]*g3; pe = half*(lam3*fs+be3)+bd.f32*(1+np.abs(pc))
        # KF centre, refusals
        cen_c = x_c; cen_G = x_G+(self.A@(self.M@Ge+np.outer(self.Kj, geta)))[None]
        rr = np.abs(cen_G).sum(2); c_lo, c_hi = cen_c-rr, cen_c+rr
        E_ = bd.cells.edges if bd.cells is not None else None; R = bd.R
        refall = np.zeros(B, bool)
        if E_ is not None:
            for k in range(2): refall |= (c_hi[:, k]-R[k] < E_[k][0]) | (c_lo[:, k]+R[k] > E_[k][-1])
            c_lo = np.maximum(c_lo, [E_[k][0]+R[k] for k in range(2)]); c_hi = np.minimum(c_hi, [E_[k][-1]-R[k] for k in range(2)])
        # shield (Bound.clip): table over the hull and core boxes
        Hb = np.stack([c_lo[:, 0]-R[0], c_hi[:, 0]+R[0], c_lo[:, 1]-R[1], c_hi[:, 1]+R[1]], 1)
        Kb = np.stack([c_hi[:, 0]-R[0], c_lo[:, 0]+R[0], c_hi[:, 1]-R[1], c_lo[:, 1]+R[1]], 1)
        V = bd.V; th_lo, th_hi, th_ok = self._table_batch(Hb)
        kv = (Kb[:, 0] <= Kb[:, 1]) & (Kb[:, 2] <= Kb[:, 3]); tk_lo, tk_hi, tk_ok = self._table_batch(np.where(kv[:, None], Kb, Hb)); tk_ok &= kv
        lo_max = np.where(th_ok, th_lo, V); hi_min = np.where(th_ok, th_hi, -V); lo_min = np.where(tk_ok, tk_lo, -V); hi_max = np.where(tk_ok, tk_hi, V)
        Lr0, Lr1 = np.maximum(lo_min, tw.cmd_lo), np.maximum(lo_max, tw.cmd_lo); Hr0, Hr1 = np.minimum(hi_min, tw.cmd_hi), np.minimum(hi_max, tw.cmd_hi)
        prr = np.abs(pg).sum(1)+pe; plo_, phi_ = pc-prr, pc+prr
        decided = th_ok & (((plo_ >= Lr1) & (phi_ <= Hr0)) | (phi_ <= Lr0) | (plo_ >= Hr1))
        uc, ug, ue = self._vmax(pc, pg, pe, Lr0, Lr1)
        uc, ug, ue = self._vmax(-uc, -ug, ue, -Hr1, -Hr0); uc, ug = -uc, -ug
        ur = np.abs(ug).sum(1)+ue; lo, hi = np.maximum(uc-ur, tw.cmd_lo), np.minimum(uc+ur, tw.cmd_hi)
        bad = hi < lo; v_ = np.minimum(np.maximum(lo, tw.cmd_lo), tw.cmd_hi); lo = np.where(bad, v_, lo); hi = np.where(bad, v_, hi)
        narrow = hi-lo < 2*ur*(1-1e-9)
        uc = np.where(narrow, (lo+hi)/2, uc); ug = np.where(narrow[:, None], 0., ug); ue = np.where(narrow, (hi-lo)/2, ue)+1e-15
        if getattr(self, '_dbg', False): self._dbg_out = dict(pc=pc, pg=pg, pe=pe, uc=uc, ug=ug, ue=ue, x_c=x_c, x_G=x_G)
        # usage of the hold (Inv.usage), over the 32 points at once
        Xc = np.einsum('pij,bj->bpi', bd.Pm, x_c)+bd.gm[None]*uc[:, None, None]
        XG = np.einsum('pij,bjs->bpis', bd.Pm, x_G)+bd.gm[None, :, :, None]*ug[:, None, None, :]
        rad = np.abs(XG).sum(3)+np.abs(bd.gm)[None]*ue[:, None, None]
        xlo, xhi = (Xc-rad).min(1), (Xc+rad).max(1)
        ulo_, uhi_ = uc-(np.abs(ug).sum(1)+ue), uc+(np.abs(ug).sum(1)+ue)
        xm = np.maximum(np.abs(xlo), np.abs(xhi)); rate = xm@np.abs(bd.F).T+np.abs(bd.Gc)[None]*np.maximum(np.abs(ulo_), np.abs(uhi_))[:, None]
        dd = rate*bd.h/bd.npts/2; xlo, xhi = xlo-dd, xhi+dd; rng = bd.vhi-bd.vlo
        use = np.maximum(np.maximum(np.maximum(np.abs(xlo[:, 0]), np.abs(xhi[:, 0]))/bd.imax, (xhi[:, 1]-bd.vlo)/rng), (bd.vhi-xlo[:, 1])/rng)
        done = (L[:, 1] >= tw.done_lo) & (Hh[:, 1] <= tw.done_hi)
        use = np.where(refall, 0., use)
        sc = np.concatenate([x_c, uc[:, None]], 1); sG = np.concatenate([x_G, ug[:, None, :]], 1)
        srad = np.abs(sG).sum(2); srad[:, 2] += ue
        succ = ~refall & ~done
        fl = dict(refused=int((~th_ok & ~refall).sum()+refall.sum()), refused_all=int(refall.sum()), done=int((done & ~refall).sum()), cells=0)
        slo, shi = sc-srad, sc+srad
        # undecided shields where the exact cell limits apply: one by one (box_step), as the scalar code does
        if bd.cells is not None:
            for i in np.flatnonzero(~decided & ~refall):
                if bd.cells.limits(c_lo[i], c_hi[i]) is None: continue
                _, u1, f1 = self.box_step(L[i], Hh[i]); use[i] = u1; fl['cells'] += int(f1['cells'])
                if f1['succ'] is None: succ[i] = False
                else: slo[i], shi[i] = f1['succ']
        return slo, shi, use, succ, fl

    # -- the batched kernel on another array library (CuPy or PyTorch, GPU) ---------------------------------
    def _xp(self, name):
        """(xp, put, get): a numpy-like namespace for 'numpy' | 'cupy' | 'torch', host->device and device->host."""
        if name == 'numpy': return np, np.asarray, np.asarray
        if name == 'cupy':
            import cupy as cp; return cp, (lambda a: cp.asarray(a, dtype=cp.float64) if np.asarray(a).dtype.kind == 'f' else cp.asarray(a)), cp.asnumpy
        import torch
        dev = torch.device('cuda')
        class T:
            float64 = torch.float64
            abs, tanh, minimum, maximum, einsum, matmul, floor = torch.abs, torch.tanh, torch.minimum, torch.maximum, torch.einsum, torch.matmul, torch.floor
            @staticmethod
            def zeros(shape): return torch.zeros(shape, dtype=torch.float64, device=dev)
            @staticmethod
            def full(shape, v): return torch.full((shape,) if isinstance(shape, int) else shape, float(v), dtype=torch.float64, device=dev)
            @staticmethod
            def stack(xs, axis): return torch.stack(xs, axis)
            @staticmethod
            def concatenate(xs, axis): return torch.cat(xs, axis)
            @staticmethod
            def where(c, a, b):
                a = a if torch.is_tensor(a) else torch.tensor(a, dtype=torch.float64, device=dev)
                b = b if torch.is_tensor(b) else torch.tensor(b, dtype=torch.float64, device=dev)
                return torch.where(c, a, b)
        put = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64 if np.asarray(a).dtype.kind == 'f' else None, device=dev)
        return T, put, (lambda a: a.detach().cpu().numpy())

    def kernel_xp(self, L, Hh, lib='numpy'):
        """batch_step's arithmetic (implicit network, shield, usage) on `lib`; the table queries on the host. Returns
        host arrays (slo, shi, use, succ, decided, refall, c_lo, c_hi, th_ok) for batch_step's bookkeeping."""
        xp, put, get = self._xp(lib); bd, tw = self.bd, self.tw; mdl = bd.mdl; A_, B_, Cb, Db = mdl.bounds; B = len(L)
        K = getattr(self, '_kc', {}).get(lib)
        if K is None:
            Ge = np.zeros((2, NS)); Ge[:, 3:5] = self.TE; geta = np.zeros(NS); geta[5] = self.hbar; AE = self.A@Ge
            (W1, b1), (W2, b2), (W3, b3) = bd.layers
            K = dict(P=put(bd.P), g=put(bd.g), rep0=put(AE[0]+bd.kappa*AE[1]+geta), cenG=put(self.A@(self.M@Ge+np.outer(self.Kj, geta))),
                     W1=put(W1), b1=put(b1), W2=put(W2), aW2T=put(np.abs(W2).T), b2=put(b2), w3=put(W3[0]), aw3=put(np.abs(W3[0])), b3=float(b3[0]),
                     Pm=put(bd.Pm), gm=put(bd.gm), agm=put(np.abs(bd.gm)), aFT=put(np.abs(bd.F).T), aGc=put(np.abs(bd.Gc)))
            if not hasattr(self, '_kc'): self._kc = {}
            self._kc[lib] = K
        Ld, Hd = put(L), put(Hh); c = (Ld+Hd)/2; r = (Hd-Ld)/2
        Gy = xp.zeros((B, 2, NS)); Gy[:, 0, 0] = r[:, 0]; Gy[:, 1, 1] = r[:, 1]; cy = c[:, :2]
        gu = xp.zeros((B, NS)); gu[:, 2] = r[:, 2]; cu = c[:, 2]
        x_c = cy@K['P'].T+K['g'][None, :]*cu[:, None]; x_G = xp.einsum('ij,bjs->bis', K['P'], Gy)+K['g'][None, :, None]*gu[:, None, :]
        ob_c = xp.stack([(cy[:, 0]-(A_+B_)/2)/((B_-A_)/2), (cy[:, 1]-mdl.target)/(Db-Cb), xp.zeros(B), xp.full(B, 0.5)], 1)
        ob_G = xp.zeros((B, 4, NS)); ob_G[:, 0] = (Gy[:, 0]+K['rep0'][None, :])/((B_-A_)/2); ob_G[:, 1] = Gy[:, 1]/(Db-Cb); ob_G[:, 3, 6] = 0.5
        def coef(cc, rr):
            l, u = cc-rr, cc+rr; tl, tu = xp.tanh(l), xp.tanh(u)
            lam = xp.minimum(1-tl**2, 1-tu**2); mu = (tu+tl-lam*(u+l))/2; beta = xp.abs(tu-tl-lam*(u-l))/2
            return lam, mu, beta
        c1 = ob_c@K['W1'].T+K['b1']; G1 = xp.matmul(K['W1'], ob_G)
        lam1, mu1, be1 = coef(c1, xp.abs(G1).sum(2)); c1 = lam1*c1+mu1; G1 = lam1[:, :, None]*G1
        c2 = c1@K['W2'].T+K['b2']; G2 = xp.matmul(K['W2'], G1); F2 = be1@K['aW2T']
        lam2, mu2, be2 = coef(c2, xp.abs(G2).sum(2)+F2); c2 = lam2*c2+mu2; G2 = lam2[:, :, None]*G2
        w = K['w3'][None, :]*lam2
        c3 = c2@K['w3']+K['b3']; g3 = xp.einsum('i,bis->bs', K['w3'], G2)
        fs = (xp.abs(w@K['W2'])*be1).sum(1)+(K['aw3'][None, :]*be2).sum(1)
        lam3, mu3, be3 = coef(c3, xp.abs(g3).sum(1)+fs); c3 = lam3*c3+mu3
        alo, ahi = mdl.action_bounds; mid, half = (alo+ahi)/2, (ahi-alo)/2
        pc = mid+half*c3; pg = half*lam3[:, None]*g3; pe = half*(lam3*fs+be3)+bd.f32*(1+xp.abs(pc))
        cen_G = x_G+K['cenG'][None]; rr = xp.abs(cen_G).sum(2); c_lo, c_hi = x_c-rr, x_c+rr
        # host: refusals and the table queries
        h_lo, h_hi = get(c_lo), get(c_hi); E_ = bd.cells.edges if bd.cells is not None else None; R = bd.R; refall = np.zeros(B, bool)
        if E_ is not None:
            for k in range(2): refall |= (h_hi[:, k]-R[k] < E_[k][0]) | (h_lo[:, k]+R[k] > E_[k][-1])
            h_lo = np.maximum(h_lo, [E_[k][0]+R[k] for k in range(2)]); h_hi = np.minimum(h_hi, [E_[k][-1]-R[k] for k in range(2)])
        Hb = np.stack([h_lo[:, 0]-R[0], h_hi[:, 0]+R[0], h_lo[:, 1]-R[1], h_hi[:, 1]+R[1]], 1)
        Kb = np.stack([h_hi[:, 0]-R[0], h_lo[:, 0]+R[0], h_hi[:, 1]-R[1], h_lo[:, 1]+R[1]], 1)
        V = bd.V; th_lo, th_hi, th_ok = self._table_batch(Hb)
        kv = (Kb[:, 0] <= Kb[:, 1]) & (Kb[:, 2] <= Kb[:, 3]); tk_lo, tk_hi, tk_ok = self._table_batch(np.where(kv[:, None], Kb, Hb)); tk_ok &= kv
        Lr0 = put(np.maximum(np.where(tk_ok, tk_lo, -V), tw.cmd_lo)); Lr1 = put(np.maximum(np.where(th_ok, th_lo, V), tw.cmd_lo))
        Hr0 = put(np.minimum(np.where(th_ok, th_hi, -V), tw.cmd_hi)); Hr1 = put(np.minimum(np.where(tk_ok, tk_hi, V), tw.cmd_hi))
        def vmax(pc, pg, pe, Lmin, Lmax):
            r_ = xp.abs(pg).sum(1)+pe; plo, phi = pc-r_, pc+r_
            keep = plo >= Lmax; flat = ~keep & (phi <= Lmin); mix = ~keep & ~flat
            l, u = plo-Lmax, phi-Lmin; den = xp.where(mix, u-l, 1.); lam = xp.where(mix, u/den, 0.)
            mu = -lam*l/2; Lc, Lr = (Lmin+Lmax)/2, (Lmax-Lmin)/2
            oc = xp.where(keep, pc, xp.where(flat, Lc, lam*pc+(1-lam)*Lc+mu))
            og = xp.where(keep[:, None], pg, xp.where(flat[:, None], 0., lam[:, None]*pg))
            oe = xp.where(keep, pe, xp.where(flat, Lr, lam*pe+(1-lam)*Lr+mu))
            return oc, og, oe
        prr = xp.abs(pg).sum(1)+pe; plo_, phi_ = pc-prr, pc+prr
        decided = get(((plo_ >= Lr1) & (phi_ <= Hr0)) | (phi_ <= Lr0) | (plo_ >= Hr1)) & th_ok
        uc, ug, ue = vmax(pc, pg, pe, Lr0, Lr1)
        uc, ug, ue = vmax(-uc, -ug, ue, -Hr1, -Hr0); uc, ug = -uc, -ug
        ur = xp.abs(ug).sum(1)+ue; lo = xp.maximum(uc-ur, xp.full(B, tw.cmd_lo)); hi = xp.minimum(uc+ur, xp.full(B, tw.cmd_hi))
        bad = hi < lo; v_ = xp.minimum(xp.maximum(lo, xp.full(B, tw.cmd_lo)), xp.full(B, tw.cmd_hi)); lo = xp.where(bad, v_, lo); hi = xp.where(bad, v_, hi)
        narrow = hi-lo < 2*ur*(1-1e-9)
        uc = xp.where(narrow, (lo+hi)/2, uc); ug = xp.where(narrow[:, None], 0., ug); ue = xp.where(narrow, (hi-lo)/2, ue)+1e-15
        Xc = xp.einsum('pij,bj->bpi', K['Pm'], x_c)+K['gm'][None]*uc[:, None, None]
        XG = xp.einsum('pij,bjs->bpis', K['Pm'], x_G)+K['gm'][None, :, :, None]*ug[:, None, None, :]
        rad = xp.abs(XG).sum(3)+K['agm'][None]*ue[:, None, None]
        xlo, xhi = (Xc-rad).min(1), (Xc+rad).max(1)
        if lib == 'torch': xlo, xhi = xlo.values, xhi.values
        uab = xp.abs(ug).sum(1)+ue; um = xp.maximum(xp.abs(uc-uab), xp.abs(uc+uab))
        xm = xp.maximum(xp.abs(xlo), xp.abs(xhi)); rate = xm@K['aFT']+K['aGc'][None]*um[:, None]
        dd = rate*bd.h/bd.npts/2; xlo, xhi = xlo-dd, xhi+dd; rng = bd.vhi-bd.vlo
        use = xp.maximum(xp.maximum(xp.maximum(xp.abs(xlo[:, 0]), xp.abs(xhi[:, 0]))/bd.imax, (xhi[:, 1]-bd.vlo)/rng), (bd.vhi-xlo[:, 1])/rng)
        sc = xp.concatenate([x_c, uc[:, None]], 1); sG = xp.concatenate([x_G, ug[:, None, :]], 1)
        srad = xp.abs(sG).sum(2); srad[:, 2] += ue
        slo, shi, use = get(sc-srad), get(sc+srad), get(use)
        done = (L[:, 1] >= tw.done_lo) & (Hh[:, 1] <= tw.done_hi)
        use = np.where(refall, 0., use); succ = ~refall & ~done
        return slo, shi, use, succ, decided, refall, h_lo, h_hi, th_ok, done

    # -- floating-point-sound kernel (numpy) -------------------------------------------------------------------
    def sound_setup(self, kappa_tanh=4):
        """Constants for kernel_sound: exact enclosures of the hold maps (rational Taylor series and tail bound) and
        their distance to the float64 maps used; the hold's start point added (so every time of the hold is within
        half a point spacing of a checked point); the table's row magnitude for its rounding; the eps set E
        re-derived with exact arithmetic (Euclidean norm in the coordinates z = T^-1 eps, ||N||_2 <= sqrt(||N^T N||_inf))."""
        from fractions import Fraction as Fr
        from scipy.linalg import expm
        bd, tw = self.bd, self.tw; spec = H.C['spec']; n = 2
        Fq = [[Fr(v) for v in r] for r in spec['F']]; Gq = [Fr(r[0]) for r in spec['G']]; hq = Fr(spec['period'])
        aug = [[Fq[i][j] for j in range(n)]+[Gq[i]] for i in range(n)]+[[Fr(0)]*(n+1)]
        def mm(A, B): return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
        def expq(t, K=30):
            At = [[a*t for a in r] for r in aug]; S = [[Fr(int(i == j)) for j in range(n+1)] for i in range(n+1)]; T_ = S
            for k in range(1, K+1): T_ = [[v/k for v in r] for r in mm(T_, At)]; S = [[a+b for a, b in zip(ra, rb)] for ra, rb in zip(S, T_)]
            a = max(sum(abs(v) for v in r) for r in At); assert a < K+2
            fact = Fr(1)
            for k in range(1, K+2): fact *= k
            tail = a**(K+1)/fact/(1-a/(K+2))           # ||sum_{k>K} (At)^k/k!||_inf
            return S, tail
        npts = bd.npts; maps = [(np.eye(n), np.zeros(n))]+[(bd.Pm[k], bd.gm[k]) for k in range(npts)]
        dP, dg = [], []
        for j, (Pf, gf) in enumerate(maps):
            if j == 0: dP.append(np.zeros((n, n))); dg.append(np.zeros(n)); continue
            S, tail = expq(hq*j/npts)
            dP.append(np.array([[float(abs(Fr(float(Pf[i][k]))-S[i][k])+tail)*(1+1e-9) for k in range(n)] for i in range(n)]))
            dg.append(np.array([float(abs(Fr(float(gf[i]))-S[i][n])+tail)*(1+1e-9) for i in range(n)]))
        self.sm = dict(Pm=np.stack([m[0] for m in maps]), gm=np.stack([m[1] for m in maps]), dPm=np.stack(dP), dgm=np.stack(dg), dt_tanh=kappa_tanh*2.0**-53)
        assert np.allclose(maps[-1][0], bd.P) and np.allclose(maps[-1][1], bd.g)
        rows = bd.cells.rows if bd.cells is not None else None
        self.sm['table_round'] = 0. if rows is None else float(16*2.0**-53*(np.abs(rows[:, 1])+4.5*np.abs(rows[:, 2:]).sum(1)).max()*1.01)
        # eps set E, exact: z = Ti eps, N = Ti M Ti^-1, ||N||_2^2 <= ||N^T N||_inf; disturbance Ti (K_j eta + KF rounding)
        A, K = tw.A, tw.K; j, o = tw.j, tw.o; W = tw.W
        Aq = [[Fr(float(v)) for v in r] for r in A]; Kq = [[Fr(float(v)) for v in r] for r in K]; kap = Fr(float(W[j, o]))/Fr(float(W[j, j]))
        Mq = [[Aq[r][c]-Kq[r][o]*Aq[o][c]+kap*Kq[r][j]*Aq[o][c] for c in range(2)] for r in range(2)]
        T, _ = jordan(np.array([[float(v) for v in r] for r in Mq])); Ti = np.linalg.inv(T)
        Tiq = [[Fr(float(v)) for v in r] for r in Ti]; det = Tiq[0][0]*Tiq[1][1]-Tiq[0][1]*Tiq[1][0]
        Tq = [[Tiq[1][1]/det, -Tiq[0][1]/det], [-Tiq[1][0]/det, Tiq[0][0]/det]]
        Nq = mm(mm(Tiq, Mq), Tq); NtN = mm([[Nq[c][r] for c in range(2)] for r in range(2)], Nq); s2 = max(sum(abs(v) for v in r) for r in NtN)
        rho = float(s2)**0.5*(1+1e-12)
        assert Fr(rho)**2 >= s2 and rho < 1, 'eps dynamics not certifiably contracting'
        def n2(v): return (float(sum(x*x for x in v))**0.5)*(1+1e-12)
        kj = [sum(Tiq[r][c]*Kq[c][j] for c in range(2)) for r in range(2)]
        # the runtime's own rounding, as the bundle bounds it (the runtime rejects a prediction or correction beyond these):
        # delta = A eps gains |A| e_corr + e_pred per decision, so eps gains A^-1 of that, z = Ti eps
        from fastq import Q as _Q
        bnd = tw.owner.profile['construction']['bounds']
        e_pred = [Fr(_Q(v)) for v in bnd['prediction_arithmetic']]; e_corr = [Fr(_Q(v)) for v in bnd['correction_arithmetic']]
        dA = Aq[0][0]*Aq[1][1]-Aq[0][1]*Aq[1][0]; Ainv = [[Aq[1][1]/dA, -Aq[0][1]/dA], [-Aq[1][0]/dA, Aq[0][0]/dA]]
        TA = mm(Tiq, Ainv); aTA = [[abs(v) for v in r] for r in TA]
        wr = [sum(abs(Aq[r][c])*e_corr[c] for c in range(2))+e_pred[r] for r in range(2)]
        dkf = n2([sum(aTA[r][c]*wr[c] for c in range(2)) for r in range(2)])
        # any start: |delta_0| <= the bundle's start error bound (the runtime rejects a start beyond it) + the first prediction's rounding
        e0 = [Fr(_Q(v))+e_pred[c] for c, v in enumerate(tw.owner.profile['start_error_kf'])]
        z0 = n2([sum(aTA[r][c]*e0[c] for c in range(2)) for r in range(2)])
        self.sm['e_pred'] = np.array([float(v) for v in e_pred])*(1+1e-9); self.sm['arith'] = float(tw.owner._arith)
        rnd = tw.owner.profile.get('decision_rounding') or []; self.sm['dround'] = np.array([float(_Q(v)) for v in rnd] if rnd else [0., 0.])
        meas = [Fr(_Q(v)) for v in bnd['measurement_error']]            # the SysML sensors' reading error (pipeline: linear_bounds)
        mk = [sum(Tiq[r][c]*(Kq[c][o]-kap*Kq[c][j]) for c in range(2)) for r in range(2)]
        dm = n2([abs(v)*meas[o] for v in mk])                              # |Ti (K_o - kappa K_j)| m_o (one channel: exact as a norm)
        self.sm['meas'] = np.array([float(v) for v in meas])*(1+1e-9)
        rE = max(z0, (n2(kj)*self.hbar+dkf+dm)/(1-rho))*(1+1e-9)
        self.sm['TE'] = np.array([[float(v) for v in r] for r in Tq])*rE*(1+1e-9)      # E inside Ti^-1 [-rE, rE]^2
        self.sm['M'] = np.array([[float(v) for v in r] for r in Mq]); self.sm['rho_eps'] = rho; self.sm['rE'] = rE

    def kernel_sound(self, L, Hh):
        """kernel_xp('numpy') with every float64 rounding bounded (DeepZ's floating-point-sound transformers: each
        computed form's rounding error, by the standard bounds gamma_n |W|(|c| + sum|G|) for n-term products and u|.|
        per elementwise operation, joins its fresh error term), the exact hold maps, outward/inward table boxes.
        Same outputs as kernel_xp."""
        bd, tw = self.bd, self.tw; mdl = bd.mdl; A_, B_, Cb, Db = mdl.bounds; B = len(L); sm = self.sm
        u = 2.0**-53; gam = lambda k: k*u/(1-k*u); up = lambda x, k=4: x*(1+gam(k))
        ab = np.abs; dt = sm['dt_tanh']
        c = (L+Hh)/2; r = (Hh-L)/2*(1+2*u)+2*u*ab(c)                              # the cell inside c -+ r
        # forms over the symbols (y0, y1, u_last, eps0, eps1, eta, time): (centre, generators, error)
        P, g = bd.P, bd.g; aP, ag = ab(P), ab(g); dP, dg = sm['dPm'][-1], sm['dgm'][-1]
        cy, cu = c[:, :2], c[:, 2]; ry, ru = r[:, :2], r[:, 2]
        rho_read = 1.0001*u*(ab(cy)+ry)                                             # reading = float of the plant state
        x_c = cy@P.T+g[None, :]*cu[:, None]
        x_G = np.zeros((B, 2, NS)); x_G[:, :, 0] = P[None, :, 0]*ry[:, 0:1]; x_G[:, :, 1] = P[None, :, 1]*ry[:, 1:2]; x_G[:, :, 2] = g[None, :]*ru[:, None]
        ms = sm['meas']        # s = (x_{t-1}, u_last): the TRUE previous state; its reading is x_{t-1} + m (symbols 7, 8)
        e_x = up(gam(3)*((ab(cy)@aP.T)+ag[None, :]*ab(cu)[:, None])+gam(2)*(ry@aP.T+ag[None, :]*ru[:, None])
                 +(ab(cy)+ry)@dP.T+dg[None, :]*(ab(cu)+ru)[:, None]+rho_read@aP.T)
        TE = sm['TE']; Ge = np.zeros((2, NS)); Ge[:, 3:5] = TE; geta = np.zeros(NS); geta[5] = self.hbar*(1+1e-9)
        AE = self.A@Ge; eAE = gam(2)*(ab(self.A)@ab(Ge))
        jf, of = tw.j, tw.o                                                          # forged and truthful readings
        rep_g = AE[jf]+bd.kappa*AE[of]+geta; e_rep = up(eAE[jf].sum()+ab(bd.kappa)*eAE[of].sum()+4*u*ab(rep_g).sum()+ab(bd.kappa)*2*u*ab(AE[of]).sum())
        rep_G = np.zeros((B, 2, NS)); rep_G[:, 0, 0] = ry[:, 0]; rep_G[:, 1, 1] = ry[:, 1]; rep_G[:, jf] += rep_g[None, :]
        rep_G[:, of, 7+of] += ms[of]; rep_G[:, jf, 7+of] += -bd.kappa*ms[of]
        rep_e = rho_read.copy(); rep_e[:, jf] += e_rep+4*u*ab(bd.kappa)*ms[of]; rep_e[:, of] += 2*u*ms[of]   # reported = reading (+ the forged deviation)
        h0, h1 = (B_-A_)/2, (Db-Cb)
        ob_c = np.stack([(cy[:, 0]-(A_+B_)/2)/h0, (cy[:, 1]-mdl.target)/h1, np.zeros(B), np.full(B, 0.5)], 1)
        ob_G = np.zeros((B, 4, NS)); ob_G[:, 0] = rep_G[:, 0]/h0; ob_G[:, 1] = rep_G[:, 1]/h1; ob_G[:, 3, 6] = 0.5
        ob_e = np.zeros((B, 4)); ob_e[:, 0] = up(rep_e[:, 0]/ab(h0)+3*u*(ab(ob_c[:, 0])+ab(ob_G[:, 0]).sum(1))); ob_e[:, 1] = up(rep_e[:, 1]/ab(h1)+3*u*(ab(ob_c[:, 1])+ab(ob_G[:, 1]).sum(1)))
        r1 = up(ab(rep_G[:, 1]).sum(1)+rep_e[:, 1], NS+1); rep1_lo, rep1_hi = cy[:, 1]-r1-2*u*ab(cy[:, 1]), cy[:, 1]+r1+2*u*ab(cy[:, 1])
        def lin(W, b, cc, G, e):
            n_ = W.shape[1]; aW = ab(W)
            c2 = cc@W.T+b; G2 = np.matmul(W, G)
            e2 = up(e@aW.T+gam(n_+1)*(ab(cc)@aW.T+ab(b))+gam(n_)*(ab(G).sum(2)@aW.T))
            return c2, G2, e2
        def relax(cc, rad):
            """tanh on [cc - rad, cc + rad]: lam, mu, beta_safe with tanh(x) in lam x + mu -+ beta_safe."""
            l = cc-rad-4*u*(ab(cc)+rad); h = cc+rad+4*u*(ab(cc)+rad)
            tl, th = np.tanh(l), np.tanh(h)
            lam = np.maximum(np.minimum(1-tl**2, 1-th**2), 0.); mu = (th+tl-lam*(h+l))/2; beta = ab(th-tl-lam*(h-l))/2
            ops = 8*u*(ab(th)+ab(tl)+lam*(ab(h)+ab(l)))
            beta_s = up(beta+2*dt+2*ops+(2*dt+4*u)*(h-l))
            return lam, mu, beta_s
        def apply(lam, mu, beta_s, cc, G, e):
            c2 = lam*cc+mu; G2 = lam[:, :, None]*G
            e2 = up(lam*e+beta_s+3*u*(ab(lam*cc)+ab(mu))+u*ab(G2).sum(2))
            return c2, G2, e2
        (W1, b1), (W2, b2), (W3, b3) = bd.layers
        c1, G1, e1 = lin(W1, b1, ob_c, ob_G, ob_e)
        lam1, mu1, bs1 = relax(c1, up(ab(G1).sum(2)+e1, NS+2)); c1, G1, be1 = apply(lam1, mu1, bs1, c1, G1, e1)      # be1: fresh per neuron
        aW2 = ab(W2); c2 = c1@W2.T+b2; G2 = np.matmul(W2, G1)
        e2 = up(gam(65)*(ab(c1)@aW2.T+ab(b2))+gam(64)*(ab(G1).sum(2)@aW2.T)); F2 = up(be1@aW2.T, 65)
        lam2, mu2, bs2 = relax(c2, up(ab(G2).sum(2)+F2+e2, NS+3)); c2, G2, be2 = apply(lam2, mu2, bs2, c2, G2, e2)
        w3 = W3[0]; aw3 = ab(w3)
        c3 = c2@w3+b3[0]; g3 = np.einsum('i,bis->bs', w3, G2)
        wl = w3[None, :]*lam2; v = wl@W2; f1 = up((ab(v)+gam(66)*(ab(wl)@aW2))*be1, 3).sum(1); f2 = up(aw3[None, :]*be2, 2).sum(1)
        e3 = gam(65)*(ab(c2)@aw3+ab(b3[0]))+gam(64)*(ab(G2).sum(2)@aw3)
        fs = up(f1+f2+e3, 130)
        lam3, mu3, bs3 = relax(c3[:, None], up(ab(g3).sum(1)+fs, NS+2)[:, None]); lam3, mu3, bs3 = lam3[:, 0], mu3[:, 0], bs3[:, 0]
        alo, ahi = mdl.action_bounds; mid, half = (alo+ahi)/2, (ahi-alo)/2
        t_c = lam3*c3+mu3; t_g = lam3[:, None]*g3; t_e = up(lam3*fs+bs3+3*u*(ab(lam3*c3)+ab(mu3))+u*ab(t_g).sum(1))
        pc = mid+half*t_c; pg = half*t_g; pe = up(half*t_e+3*u*(ab(mid)+ab(half*t_c))+u*ab(pg).sum(1))+bd.f32
        if getattr(self, '_expose', False): self._exp = dict(pc=pc, pg=pg, pe=pe-bd.f32)
        # KF centre: x + A eps' (the runtime's centre in float64: + its rounding, generous)
        cenG_c = self.A@(sm['M']@Ge+np.outer(self.Kj, geta))
        cenG_c[:, 7+of] += self.A@(tw.K[:, of]-bd.kappa*tw.K[:, jf])*ms[of]       # eps' gains (K_o - kappa K_j) m_o (the truthful reading's error)
        cen_G = x_G+cenG_c[None]
        cen_e = up(e_x+gam(4)*(ab(self.A)@(ab(sm['M'])@ab(Ge)+np.outer(ab(self.Kj), ab(geta)))).sum(1)[None, :]+gam(4)*(ab(self.A)@ab(tw.K[:, of]-bd.kappa*tw.K[:, jf]))[None, :]*ms[of]+sm['e_pred'][None, :]+sm['arith']+sm['dround'][None, :])      # the runtime's centre: one point prediction (its bound) and the conversion budget
        rr = up(ab(cen_G).sum(2)+cen_e, NS+2); c_lo, c_hi = x_c-rr-2*u*ab(x_c), x_c+rr+2*u*ab(x_c)
        E_ = bd.cells.edges; R = bd.R; refall = np.zeros(B, bool); mg = lambda v: 4*u*(ab(v)+R.max())
        for k in range(2): refall |= (c_hi[:, k]-R[k]+mg(c_hi[:, k]) < E_[k][0]) | (c_lo[:, k]+R[k]-mg(c_lo[:, k]) > E_[k][-1])
        c_lo = np.maximum(c_lo, [E_[k][0]+R[k]-mg(E_[k][0]) for k in range(2)]); c_hi = np.minimum(c_hi, [E_[k][-1]-R[k]+mg(E_[k][-1]) for k in range(2)])
        Hb = np.stack([c_lo[:, 0]-R[0]-mg(c_lo[:, 0]), c_hi[:, 0]+R[0]+mg(c_hi[:, 0]), c_lo[:, 1]-R[1]-mg(c_lo[:, 1]), c_hi[:, 1]+R[1]+mg(c_hi[:, 1])], 1)
        Kb = np.stack([c_hi[:, 0]-R[0]+mg(c_hi[:, 0]), c_lo[:, 0]+R[0]-mg(c_lo[:, 0]), c_hi[:, 1]-R[1]+mg(c_hi[:, 1]), c_lo[:, 1]+R[1]-mg(c_lo[:, 1])], 1)
        V = bd.V; tr = sm['table_round']; th_lo, th_hi, th_ok = self._table_batch(Hb)
        kv = (Kb[:, 0] <= Kb[:, 1]) & (Kb[:, 2] <= Kb[:, 3]); tk_lo, tk_hi, tk_ok = self._table_batch(np.where(kv[:, None], Kb, Hb)); tk_ok &= kv
        lo_max = np.where(th_ok, th_lo+tr, V); hi_min = np.where(th_ok, th_hi-tr, -V); lo_min = np.where(tk_ok, tk_lo-tr, -V); hi_max = np.where(tk_ok, tk_hi+tr, V)
        Lr0, Lr1 = np.maximum(lo_min, tw.cmd_lo), np.maximum(lo_max, tw.cmd_lo); Hr0, Hr1 = np.minimum(hi_min, tw.cmd_hi), np.minimum(hi_max, tw.cmd_hi)
        def vmax(pc, pg, pe, Lmin, Lmax):
            r_ = up(ab(pg).sum(1)+pe, NS+1); plo, phi = pc-r_-2*u*ab(pc), pc+r_+2*u*ab(pc)
            keep = plo >= Lmax; flat = ~keep & (phi <= Lmin); mix = ~keep & ~flat
            l, h = plo-Lmax, phi-Lmin; l = l-2*u*(ab(plo)+ab(Lmax)); h = h+2*u*(ab(phi)+ab(Lmin))
            den = np.where(mix, h-l, 1.); lam = np.where(mix, h/den, 0.)
            mu = -lam*l/2+4*u*(ab(h)+ab(l)); Lc, Lr = (Lmin+Lmax)/2, (Lmax-Lmin)/2+2*u*(ab(Lmin)+ab(Lmax))
            oc = np.where(keep, pc, np.where(flat, Lc, lam*pc+(1-lam)*Lc+mu))
            og = np.where(keep[:, None], pg, np.where(flat[:, None], 0., lam[:, None]*pg))
            rnd = 4*u*(ab(lam*pc)+ab((1-lam)*Lc)+ab(mu))+u*ab(og).sum(1)
            oe = np.where(keep, pe, np.where(flat, Lr+2*u*ab(Lc), up(lam*pe+(1-lam)*Lr+mu+rnd)))
            return oc, og, oe
        prr = up(ab(pg).sum(1)+pe, NS+1); plo_, phi_ = pc-prr-2*u*ab(pc), pc+prr+2*u*ab(pc)
        decided = (((plo_ >= Lr1) & (phi_ <= Hr0)) | (phi_ <= Lr0) | (plo_ >= Hr1)) & th_ok
        uc, ug, ue = vmax(pc, pg, pe, Lr0, Lr1)
        uc, ug, ue = vmax(-uc, -ug, ue, -Hr1, -Hr0); uc, ug = -uc, -ug
        ur = up(ab(ug).sum(1)+ue, NS+1); lo = np.maximum(uc-ur-2*u*ab(uc), tw.cmd_lo); hi = np.minimum(uc+ur+2*u*ab(uc), tw.cmd_hi)
        bad = hi < lo; v_ = np.minimum(np.maximum(lo, tw.cmd_lo), tw.cmd_hi); lo = np.where(bad, v_, lo); hi = np.where(bad, v_, hi)
        narrow = hi-lo < 2*ur*(1-1e-9)
        uc = np.where(narrow, (lo+hi)/2, uc); ug = np.where(narrow[:, None], 0., ug); ue = np.where(narrow, (hi-lo)/2*(1+2*u)+2*u*ab((lo+hi)/2), ue)
        # usage over the hold: points 0..npts with the exact maps' radii, and the gap between points (rigorous)
        Pm, gm, dPm, dgm = sm['Pm'], sm['gm'], sm['dPm'], sm['dgm']
        Xc = np.einsum('pij,bj->bpi', Pm, x_c)+gm[None]*uc[:, None, None]
        XG = np.einsum('pij,bjs->bpis', Pm, x_G)+gm[None, :, :, None]*ug[:, None, None, :]
        xa = ab(x_c)+ab(x_G).sum(2)+e_x; ua = ab(uc)+ab(ug).sum(1)+ue
        rad = up(ab(XG).sum(3)+np.einsum('pij,bj->bpi', ab(Pm), e_x)+ab(gm)[None]*ue[:, None, None]
                 +gam(3)*(np.einsum('pij,bj->bpi', ab(Pm), ab(x_c))+ab(gm)[None]*ab(uc)[:, None, None])+gam(3)*(np.einsum('pij,bjs->bpi', ab(Pm), ab(x_G))+ab(gm)[None]*ab(ug).sum(1)[:, None, None])
                 +np.einsum('pij,bj->bpi', dPm, xa)+dgm[None]*ua[:, None, None], 2*NS)
        xlo, xhi = (Xc-rad-2*u*ab(Xc)).min(1), (Xc+rad+2*u*ab(Xc)).max(1)
        xm = np.maximum(ab(xlo), ab(xhi)); aF, aG = ab(bd.F), ab(bd.Gc); hs = bd.h/bd.npts/2
        kF = hs*aF.sum(1).max(); assert kF < 0.5
        # x(t) between points is within hs = (h/npts)/2 of a point: |x(t) - x_k| <= hs max|dx/dt|, |dx/dt| <= |F||x(t)| + |G||u|,
        # |x(t)| <= xm + D with D = max distance: D <= hs max(|F|xm + |G|u) + kF D, kF = hs ||F||_inf
        base = hs*(xm@aF.T+aG[None]*ua[:, None]); D = up(base.max(1)/(1-kF), 4)
        dd = up(base+hs*aF.sum(1)[None]*D[:, None], 4)
        xlo, xhi = xlo-dd, xhi+dd; rng = bd.vhi-bd.vlo
        use = up(np.maximum(np.maximum(np.maximum(ab(xlo[:, 0]), ab(xhi[:, 0]))/bd.imax, (xhi[:, 1]-bd.vlo)/rng), (bd.vhi-xlo[:, 1])/rng), 4)
        sc = np.concatenate([x_c, uc[:, None]], 1); sG = np.concatenate([x_G, ug[:, None, :]], 1)
        srad = up(ab(sG).sum(2), NS+1); srad[:, :2] += e_x; srad[:, 2] += ue       # the next cell: the true state x_t
        slo, shi = sc-srad-2*u*ab(sc), sc+srad+2*u*ab(sc)
        done = (rep1_lo >= tw.done_lo) & (rep1_hi <= tw.done_hi)     # every reported voltage (forged or not) completes
        use = np.where(refall, 0., use); succ = ~refall & ~done
        return slo, shi, use, succ, decided, refall, c_lo, c_hi, th_ok, done

    def batch_step_xp(self, L, Hh, lib):
        """batch_step on `lib` (same results; the undecided-shield fallback one by one on the host)."""
        if lib == 'sound':
            slo, shi, use, succ, decided, refall, c_lo, c_hi, th_ok, done = self.kernel_sound(L, Hh)
            fl = dict(refused=int((~th_ok & ~refall).sum()+refall.sum()), refused_all=int(refall.sum()), done=int((done & ~refall).sum()), cells=0)
            return slo, shi, use, succ, fl          # undecided shields keep the hull/core clip (sound)
        slo, shi, use, succ, decided, refall, c_lo, c_hi, th_ok, done = self.kernel_xp(L, Hh, lib); bd = self.bd
        fl = dict(refused=int((~th_ok & ~refall).sum()+refall.sum()), refused_all=int(refall.sum()), done=int((done & ~refall).sum()), cells=0)
        if bd.cells is not None:
            for i in np.flatnonzero(~decided & ~refall):
                if bd.cells.limits(c_lo[i], c_hi[i]) is None: continue
                _, u1, f1 = self.box_step(L[i], Hh[i]); use[i] = u1; fl['cells'] += int(f1['cells'])
                if f1['succ'] is None: succ[i] = False
                else: slo[i], shi[i] = f1['succ']
        return slo, shi, use, succ, fl

    def zstep(self, sc, sG):
        """One decision from the zonotope s = sc + sG xi (|xi| <= 1), for every eps in E, attack and time input
        (four fresh symbols per decision; E is invariant, so a fresh eps each decision is sound): the successor
        zonotope (or None: refused or completed), the hold's usage bound, flags."""
        bd, tw = self.bd, self.tw; mdl = bd.mdl; A_, B_, Cb, Db = mdl.bounds
        m = sG.shape[1]; n = m+4; G = np.zeros((3, n)); G[:, :m] = sG
        cy, Gy = sc[:2], G[:2]; cu, gu = sc[2], G[2]
        Ge = np.zeros((2, n)); Ge[:, m:m+2] = self.TE
        geta = np.zeros(n); geta[m+2] = self.hbar
        gt = np.zeros(n); gt[m+3] = 0.5
        x_c = bd.P@cy+bd.g*cu; x_G = bd.P@Gy+np.outer(bd.g, gu)
        AE = self.A@Ge
        rep0_G = Gy[0]+AE[0]+bd.kappa*AE[1]+geta
        ob_c = np.array([(cy[0]-(A_+B_)/2)/((B_-A_)/2), (cy[1]-mdl.target)/(Db-Cb), 0., 0.5])
        ob_G = np.vstack([rep0_G/((B_-A_)/2), Gy[1]/(Db-Cb), np.zeros(n), gt])
        p = bd.network(ob_c, ob_G)
        cen_c, cen_G = x_c, x_G+self.A@(self.M@Ge+np.outer(self.Kj, geta))
        rr = np.abs(cen_G).sum(1); c_lo, c_hi = cen_c-rr, cen_c+rr
        fl = dict(done=False, refused=False, refused_all=False, cells=False)
        if bd.cells is not None:
            E_ = bd.cells.edges
            if any(c_hi[k]-bd.R[k] < E_[k][0] or c_lo[k]+bd.R[k] > E_[k][-1] for k in range(2)):
                fl.update(refused=True, refused_all=True); return None, 0., fl
            c_lo = np.maximum(c_lo, [E_[k][0]+bd.R[k] for k in range(2)]); c_hi = np.minimum(c_hi, [E_[k][-1]-bd.R[k] for k in range(2)])
        u, sh = bd.clip(p, c_lo, c_hi)
        if bd.cells is not None and sh is not None and not sh['decided']:
            lim = bd.cells.limits(c_lo, c_hi)
            if lim is not None:
                class _Z: pass
                Zc = _Z(); Zc.c, Zc.G = cen_c, cen_G
                u, sh = bd.clip_cells(p, Zc, np.eye(2), lim); fl['cells'] = True
        use = self.usage(x_c, x_G, u)
        fl['refused'] = sh is not None and sh.get('hull') is None
        r1 = np.abs(Gy[1]).sum(); y1lo, y1hi = cy[1]-r1, cy[1]+r1
        if y1lo >= tw.done_lo and y1hi <= tw.done_hi: fl['done'] = True; return None, use, fl
        nc = np.r_[x_c, u.c]; nG = np.hstack([np.vstack([x_G, u.g]), np.array([[0.], [0.], [u.e]])])
        return (nc, nG), use, fl

    def kstep(self, lo, hi, k):
        """k decisions from the box [lo, hi]: the bounding box of the states after them (None if none), the
        largest usage of their holds, flags."""
        sc = (lo+hi)/2; sG = np.diag((hi-lo)/2); use = 0.; agg = dict(done=False, refused=False, refused_all=False, cells=False)
        for _ in range(k):
            z, u_, fl = self.zstep(sc, sG); use = max(use, u_)
            for q in agg: agg[q] |= fl[q]
            if z is None: return None, use, agg
            sc, sG = z
        rad = np.abs(sG).sum(1); return (sc-rad, sc+rad), use, agg

    def usage(self, x_c, x_G, u):
        bd = self.bd; xlo = xhi = None
        for k in range(bd.npts):
            Xc = bd.Pm[k]@x_c+bd.gm[k]*u.c; XG = bd.Pm[k]@x_G+np.outer(bd.gm[k], u.g)
            r = np.abs(XG).sum(1)+np.abs(bd.gm[k])*u.e; lo_, hi_ = Xc-r, Xc+r
            xlo = lo_ if xlo is None else np.minimum(xlo, lo_); xhi = hi_ if xhi is None else np.maximum(xhi, hi_)
        ulo, uhi = u.bounds()
        xm = np.maximum(np.abs(xlo), np.abs(xhi)); rate = np.abs(bd.F)@xm+np.abs(bd.Gc)*max(abs(ulo), abs(uhi))
        d = rate*bd.h/bd.npts/2; xlo, xhi = xlo-d, xhi+d
        rng = bd.vhi-bd.vlo
        return max(max(abs(xlo[0]), abs(xhi[0]))/bd.imax, (xhi[1]-bd.vlo)/rng, (bd.vhi-xlo[1])/rng)

    # -- cover and iteration ----------------------------------------------------------------------
    def cover(self, h, n):
        """Boxes of a grid over the bounding box of S = {s: D s <= h} that may meet S (separation tested on S's
        template normals and the box axes: a superset of the meeting boxes), y1 edges at the completion band."""
        lo, hi = self.bbox(h)
        edges = [np.linspace(lo[k], hi[k], n[k]+1) for k in range(3)]
        e1 = edges[1]; extra = [v for v in (self.tw.done_lo, self.tw.done_hi) if lo[1] < v < hi[1]]
        edges[1] = np.unique(np.r_[e1, extra])
        g = np.meshgrid(*[np.arange(len(e)-1) for e in edges], indexing='ij'); idx = np.stack([q.ravel() for q in g], 1)
        L = np.stack([edges[k][idx[:, k]] for k in range(3)], 1); Hh = np.stack([edges[k][idx[:, k]+1] for k in range(3)], 1)
        C = (L+Hh)/2; R = (Hh-L)/2
        mn = C@self.D.T-np.abs(R)@np.abs(self.D).T            # min over the box of d.s
        keep = (mn <= h[None, :]+1e-12).all(1)
        return L[keep], Hh[keep]

    def bbox(self, h):
        """Bounding box of {s: D s <= h} (LPs)."""
        from scipy.optimize import linprog
        lo, hi = np.zeros(3), np.zeros(3)
        for k in range(3):
            e = np.zeros(3); e[k] = 1.
            r1 = linprog(-e, A_ub=self.D, b_ub=h, bounds=[(None, None)]*3, method='highs'); r2 = linprog(e, A_ub=self.D, b_ub=h, bounds=[(None, None)]*3, method='highs')
            if r1.status or r2.status: raise ValueError('template polytope empty or unbounded')
            hi[k], lo[k] = -r1.fun, r2.fun
        return lo, hi


_G = {}
def _work(chunk):
    inv = _G['inv']; L, Hh = chunk; sup = np.full(len(inv.D), -np.inf); use = 0.; nref = ncell = ndone = 0; RB.STATS['leaves'] = 0
    for lo, hi in zip(L, Hh):
        s, u, f = inv.box_step(lo, hi); sup = np.maximum(sup, s); use = max(use, u)
        nref += f['refused']; ncell += f['cells']; ndone += f['done']
    return sup, use, nref, ncell, ndone


def image(inv, h, n, procs):
    L, Hh = inv.cover(h, n)
    chunks = [(L[i::procs*4], Hh[i::procs*4]) for i in range(procs*4)]
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(procs) as pool: res = pool.map(_work, chunks)
    else: res = [_work(c) for c in chunks]
    sup = np.max([r[0] for r in res], 0); use = max(r[1] for r in res)
    return sup, use, dict(boxes=len(L), refused=sum(r[2] for r in res), cells=sum(r[3] for r in res), done=sum(r[4] for r in res))


def run(inv, h0, n, procs, iters, grow, log):
    h = h0.copy(); clock = time.perf_counter()
    for it in range(iters):
        sup, use, st = image(inv, h, n, procs)
        excess = sup-h
        ok = bool((sup <= h).all())
        lo, hi = inv.bbox(h)
        log(dict(it=it, invariant=ok, U=use, max_excess=float(excess.max()), n_excess=int((excess > 0).sum()), bbox=[lo.round(4).tolist(), hi.round(4).tolist()],
                 seconds=round(time.perf_counter()-clock, 1), **st))
        if ok: return h, use, True
        h = np.maximum(h, sup+grow*np.maximum(0., sup-h))+np.where(sup > h, 1e-4, 0.)      # widening: growth plus a margin
    return h, use, False


def f32_network_margin(bd, obs_abs, eps_tanh):
    """A proven bound on |p_runtime - p_exact|: the runtime's command proposal (observations rounded to float32,
    the float32 MLP x @ W.T + b with np.tanh, then p = mid + half tanh(out) in float64) against the exact-math
    network at the exact float64 observations, for |obs_i| <= obs_abs[i]. Standard rounding-error analysis
    (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., sec. 3.1 and 3.5): a float32 dot product
    with bias, n + 1 terms, in any order with or without FMA, errs by at most gamma_{n+1} (|W||x| + |b|), gamma_k =
    k u / (1 - k u), u = 2^-24; an input error d passes as |W| d; tanh is 1-Lipschitz and np.tanh's own float32
    error is eps_tanh (measured exhaustively over all float32 inputs). Exact rational arithmetic throughout."""
    from fractions import Fraction as Fr
    u = Fr(1, 1 << 24); g = lambda k: k*u/(1-k*u)
    W = [np.asarray(w, np.float64) for w, _ in bd.layers]; b = [np.asarray(c, np.float64) for _, c in bd.layers]
    fr = lambda a: [[Fr(float(v)) for v in row] for row in np.atleast_2d(a)]
    absW = [[[abs(v) for v in row] for row in fr(w)] for w in W]; absb = [[abs(Fr(float(v))) for v in c] for c in b]
    et = Fr(float(eps_tanh))+Fr(1, 1 << 52)                     # + float64 tanh's error (<= 1 ulp near 1)
    B = [Fr(float(v)) for v in obs_abs]
    e = [u*x+Fr(1, 10**15) for x in B]                            # float32 rounding of the float64 observation (+ its own float64 error)
    X = [x+d for x, d in zip(B, e)]                               # |x_hat| bound
    for i in range(len(W)):
        n = len(absW[i][0])
        d = [sum(a*di for a, di in zip(row, e))+g(n+1)*(sum(a*x for a, x in zip(row, X))+bb) for row, bb in zip(absW[i], absb[i])]
        if i < len(W)-1:
            e = [di+et for di in d]; X = [Fr(1)]*len(d)            # |tanh32| <= 1
        else: out = d[0]
    alo, ahi = bd.mdl.action_bounds; half = (Fr(float(ahi))-Fr(float(alo)))/2
    return half*out+Fr(2, 10**15)                                 # + the float64 action map's rounding


def start_boxes(fact, exact=False):
    """The SysML start constraint as a union of boxes over the state keys (and/or of >=, <= on the scenario refs;
    other atoms, such as the fixed target, must hold as constants), exact rationals."""
    from fractions import Fraction as Fr
    keys = fact['state_keys']
    def val(e): return Fr(e[1]) if e[0] == 'number' else (-val(e[1]) if e[0] == 'neg' and val(e[1]) is not None else None)
    def dnf(e):
        op = e[0]
        if op == 'or': return [b for x in e[1:] for b in dnf(x)]
        if op == 'and':
            def meet(a, b):
                m = dict(a)
                for k, (lo, hi) in b.items():
                    plo, phi = m.get(k, (None, None))
                    m[k] = (lo if plo is None else plo if lo is None else max(plo, lo), hi if phi is None else phi if hi is None else min(phi, hi))
                return m
            out = [{}]
            for x in e[1:]: out = [meet(a, b) for a in out for b in dnf(x)]
            return out
        if op in ('>=', '<='):
            ref, num = e[1], e[2]
            if ref[0] != 'ref': raise NotImplementedError(str(e))
            k = ref[1].split(':', 1)[1]; v = val(num)
            if k not in keys: return [{}]                                  # not a plant state (the target): a constant
            return [{k: (v, None)}] if op == '>=' else [{k: (None, v)}]
        if op == '==' and val(e[1]) is not None and val(e[1]) == val(e[2]): return [{}]
        if op == '==' and e[1][0] == 'ref' and val(e[2]) is not None:     # a state fixed to a number (pendulum, motor current)
            k = e[1][1].split(':', 1)[1]; v = val(e[2])
            return [{k: (v, v)}] if k in keys else [{}]
        if op == '==' and e[1][0] == 'ref' and e[2][0] == 'ref': return [{}]   # sensor = plant, step = step: not a state bound
        raise NotImplementedError(str(e)[:200])
    boxes = dnf(['and', *fact['scenario_constraints']])          # the listed constraints all hold
    out = []; whole = [(Fr(lo), Fr(hi)) for lo, hi in fact['start_box']] if fact.get('start_box') else None
    for b in boxes:
        bx = [b.get(k, (None, None)) for k in keys]
        if whole is not None:      # a side the constraint leaves open: the SysML start box's (a superset)
            bx = [(w[0] if lo is None else max(lo, w[0]), w[1] if hi is None else min(hi, w[1])) for (lo, hi), w in zip(bx, whole)]
        if any(lo is None or hi is None for lo, hi in bx): raise ValueError('unbounded start box')
        out.append([(lo, hi) if exact else (float(lo), float(hi)) for lo, hi in bx])
    return out


class Grid:
    """A fixed grid over s = (y0, y1, u): origin (0, done_lo, 0), cell sizes d; the voltage cells tile the
    completion band exactly up to float rounding (cells inside [done_lo, done_hi] complete)."""
    def __init__(self, inv, d):
        self.d = np.asarray(d, float); self.o = np.array([0., inv.tw.done_lo, 0.]); self.nu = int(round(1/self.d[2]))
    def box(self, idx): return self.o+idx*self.d, self.o+(idx+1)*self.d
    def span(self, lo, hi):
        a = np.floor((lo-self.o)/self.d).astype(np.int64); b = np.floor((hi-self.o)/self.d).astype(np.int64)
        a[2] = min(max(a[2], 0), self.nu-1); b[2] = min(max(b[2], 0), self.nu-1); return a, b
    @staticmethod
    def key(i): return ((i[..., 0]+(1 << 20))*(1 << 21)+(i[..., 1]+(1 << 20)))*(1 << 12)+i[..., 2]
    @staticmethod
    def unkey(k):
        u = k % (1 << 12); k = k//(1 << 12); v = k % (1 << 21)-(1 << 20); c = k//(1 << 21)-(1 << 20); return np.stack([c, v, u], -1)


def _cwork(keys):
    t0 = time.perf_counter(); inv, grid = _G['inv'], _G['grid']; out = []; spans = []; use = 0.; arg = None; nref = nall = ncell = ndone = 0
    span_mode = _G.get('book') == 'bitmap'
    if _G.get('kernel') in ('batch', 'sound'):
        I = Grid.unkey(np.asarray(keys)); L = grid.o+I*grid.d; Hh = grid.o+(I+1)*grid.d
        sound = _G.get('kernel') == 'sound'
        step = (lambda L_, H_: inv.batch_step_xp(L_, H_, 'sound')) if sound else inv.batch_step
        blk = int(_G.get('block', 1))
        if blk > 1:     # adaptive blocks: the frontier cells of each b^3 block as one box (their bounding box holds every
            # one of them, so its image covers theirs: sound); blocks whose usage exceeds the threshold are redone cell by cell
            bi = I//blk; ub, inv_ = np.unique(Grid.key(bi), return_inverse=True); nb = len(ub)
            bl = np.full((nb, 3), np.iinfo(np.int64).max); bh = np.full((nb, 3), np.iinfo(np.int64).min)
            np.minimum.at(bl, inv_, I); np.maximum.at(bh, inv_, I)
            sb = step(grid.o+bl*grid.d, grid.o+(bh+1)*grid.d)
            fine = np.isin(inv_, np.flatnonzero(sb[2] > _G.get('block_thr', 0.)))
            sf = step(L[fine], Hh[fine]) if fine.any() else None
            coarse = ~np.isin(np.arange(nb), np.unique(inv_[fine]))
            parts = [(sb[0][coarse], sb[1][coarse], sb[2][coarse], sb[3][coarse], bl[coarse])]
            if sf is not None: parts.append((sf[0], sf[1], sf[2], sf[3], I[fine]))
            slo = np.concatenate([p[0] for p in parts]); shi = np.concatenate([p[1] for p in parts]); use_ = np.concatenate([p[2] for p in parts])
            has = np.concatenate([p[3] for p in parts]); I = np.concatenate([p[4] for p in parts])
            fl = {k: sb[4][k]+(sf[4][k] if sf is not None else 0) for k in sb[4]}; fl['cells'] = nb+int(fine.sum())      # kernel evaluations
        else: slo, shi, use_, has, fl = step(L, Hh)
        if sound: slo, shi = slo-1e-6*grid.d, shi+1e-6*grid.d     # outward by 1e-6 cell: the index map's rounding
        k_ = int(np.argmax(use_)) if len(use_) else 0; use = float(use_[k_]) if len(use_) else 0.; arg = I[k_].tolist() if len(use_) else None
        a = np.floor((slo-grid.o)/grid.d).astype(np.int64); b = np.floor((shi-grid.o)/grid.d).astype(np.int64)
        a[:, 2] = np.clip(a[:, 2], 0, grid.nu-1); b[:, 2] = np.clip(b[:, 2], 0, grid.nu-1); a, b = a[has], b[has]
        if span_mode: succ = np.concatenate([a, b], 1)
        else:
            out = []
            for q in range(len(a)):
                g = np.meshgrid(*[np.arange(a[q, k], b[q, k]+1) for k in range(3)], indexing='ij'); out.append(Grid.key(np.stack([z.ravel() for z in g], 1)))
            succ = np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)
        return succ, use, arg, fl['refused'], fl['refused_all'], fl['cells'], fl['done'], time.perf_counter()-t0
    for idx in Grid.unkey(np.asarray(keys)):
        lo, hi = grid.box(idx)
        if _G.get('k', 1) == 1: _, u, f = inv.box_step(lo, hi)
        else: sb, u, f = inv.kstep(lo, hi, _G['k']); f['succ'] = sb
        if u > use: use, arg = u, idx.tolist()
        nref += f['refused']; nall += f.get('refused_all', False); ncell += f['cells']; ndone += f['done']
        if f['succ'] is None: continue
        a, b = grid.span(*f['succ'])
        if span_mode: spans.append(np.r_[a, b]); continue
        g = np.meshgrid(*[np.arange(a[k], b[k]+1) for k in range(3)], indexing='ij')
        out.append(Grid.key(np.stack([q.ravel() for q in g], 1)))
    if span_mode: succ = np.array(spans, np.int64).reshape(-1, 6)
    else: succ = np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)
    return succ, use, arg, nref, nall, ncell, ndone, time.perf_counter()-t0


def closure(inv, d, procs, max_cells, log, seeds=None):
    """Forward closure of the cell abstraction from the start's cell: every reached cell's one-step image
    (all its states, every hidden attack, every eps in E, every time input) is covered by reached cells, so
    their union is invariant and holds every attacked trajectory (cell-to-cell mapping / abstraction-based
    verification; Zhou & Tripakis's union of boxes). Bookkeeping: sorted key arrays ('keys') or a bitmap
    over a fixed domain filled from the workers' successor spans ('bitmap')."""
    import multiprocessing as mp
    grid = Grid(inv, d); _G['grid'] = grid; bitmap = _G.get('book') == 'bitmap'
    i0 = np.floor((inv.s0-grid.o)/grid.d).astype(np.int64); start = Grid.key(i0[None, :])
    if seeds is not None:          # every cell meeting a start box x the start input (outward by 1e-6 cell)
        ks = []
        for bx, u0 in seeds:
            lo = np.array([bx[0][0], bx[1][0], u0])-1e-6*grid.d; hi = np.array([bx[0][1], bx[1][1], u0])+1e-6*grid.d
            a, b = grid.span(lo, hi); g = np.meshgrid(*[np.arange(a[k], b[k]+1) for k in range(3)], indexing='ij')
            ks.append(Grid.key(np.stack([q.ravel() for q in g], 1)))
        start = np.unique(np.concatenate(ks)); log(dict(seed_cells=len(start)))
    if bitmap:      # fixed index domain (generous around the table); a span leaving it stops the run (no silent loss)
        dlo = np.floor((np.array([-1.5, 4.8, 0.])-grid.o)/grid.d).astype(np.int64); dhi = np.floor((np.array([4.0, 7.2, 1.])-grid.o)/grid.d).astype(np.int64)
        dlo[2], dhi[2] = 0, grid.nu-1; shape = tuple((dhi-dlo+1).tolist())
        V = np.zeros(shape, bool); I0 = Grid.unkey(start)-dlo
        if (I0 < 0).any() or (I0 >= np.array(shape)).any(): raise RuntimeError('start outside the bitmap domain')
        V[I0[:, 0], I0[:, 1], I0[:, 2]] = True
        frontier = start.copy(); nvis = len(start)
    else:
        visited = start.copy(); frontier = start.copy()
    U = 0.; argU = None; clock = time.perf_counter(); level = 0
    tot = dict(refused=0, refused_all=0, cells=0, done=0)
    with mp.get_context('fork').Pool(procs) as pool:
        while len(frontier):
            t0 = time.perf_counter()
            n = max(1, min(len(frontier)//(procs*8), int(_G.get('chunk', 2000)))); chunks = [frontier[i:i+n] for i in range(0, len(frontier), n)]
            res = pool.map(_cwork, chunks) if procs > 1 else [_cwork(c) for c in chunks]
            t1 = time.perf_counter()
            for r in res:
                if r[1] > U: U, argU = r[1], r[2]
                tot['refused'] += r[3]; tot['refused_all'] += r[4]; tot['cells'] += r[5]; tot['done'] += r[6]
            work = sum(r[7] for r in res)
            if bitmap:
                SP = np.concatenate([r[0] for r in res]) if res else np.zeros((0, 6), np.int64)
                a, b = SP[:, :3]-dlo, SP[:, 3:]-dlo
                if len(SP) and ((a < 0).any() or (b >= np.array(shape)).any()): raise RuntimeError('successor outside the bitmap domain')
                R = np.zeros(shape, bool) if len(SP) else None
                for q in range(len(SP)): R[a[q, 0]:b[q, 0]+1, a[q, 1]:b[q, 1]+1, a[q, 2]:b[q, 2]+1] = True
                t2 = time.perf_counter()
                if len(SP):
                    lo_, hi_ = a.min(0), b.max(0)+1; sl = tuple(slice(lo_[k], hi_[k]) for k in range(3))
                    newm = R[sl] & ~V[sl]; V[sl] |= newm; idx = np.argwhere(newm)+lo_
                    frontier = Grid.key(idx+dlo); nvis += len(frontier)
                else: frontier = np.zeros(0, np.int64)
                t3 = time.perf_counter(); nv = nvis; lo = hi = None
            else:
                succ = np.unique(np.concatenate([r[0] for r in res])) if res else np.zeros(0, np.int64)
                t2 = time.perf_counter()
                frontier = np.setdiff1d(succ, visited, assume_unique=True); visited = np.union1d(visited, frontier)
                t3 = time.perf_counter(); nv = len(visited)
                I = Grid.unkey(visited); lo = (grid.o+I.min(0)*grid.d).round(4).tolist(); hi = (grid.o+(I.max(0)+1)*grid.d).round(4).tolist()
            level += 1; t4 = time.perf_counter()
            log(dict(level=level, frontier=len(frontier), visited=nv, U=U, argmax=None if argU is None else [grid.box(np.array(argU))[0].round(4).tolist(), grid.box(np.array(argU))[1].round(4).tolist()],
                     bbox=[lo, hi], seconds=round(time.perf_counter()-clock, 2), t_map=round(t1-t0, 3), t_merge=round(t2-t1, 3), t_set=round(t3-t2, 3), t_log=round(t4-t3, 3), worker_s=round(work, 2), **tot))
            if nv > max_cells: break
    if bitmap: visited = Grid.key(np.argwhere(V)+dlo)
    return U, len(frontier) == 0, visited


def initial(inv, n_plans, rng, T):
    """Template supports of the start and of twin attack states (only a first guess: soundness comes from
    the final check)."""
    out, _ = RB.samples(inv.tw, T, n_plans, rng)
    S = [inv.s0[None, :]]+[np.column_stack([q[1][:, 2], q[1][:, 3], q[1][:, 6]]) for q in out]
    S = np.vstack(S); return (S@inv.D.T).max(0)


def main():
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['run', 'closure'])
    p.add_argument('--size', type=float, nargs=3, default=[0.02, 0.005, 0.01]); p.add_argument('--max-cells', type=int, default=3_000_000); p.add_argument('--save'); p.add_argument('--k', type=int, default=1); p.add_argument('--starts', default='default', choices=['default', 'sysml']); p.add_argument('--book', default='keys', choices=['keys', 'bitmap']); p.add_argument('--kernel', default='cell', choices=['cell', 'batch', 'sound']); p.add_argument('--eps-tanh', type=float, help='proven float32 network margin from this np.tanh float32 error (else the old fixed margin)'); p.add_argument('--block', type=int, default=1); p.add_argument('--block-thr', type=float, default=0.); p.add_argument('--check-plans', type=int, default=0)
    p.add_argument('--device', default='buck'); p.add_argument('--run', required=True); p.add_argument('--parent', required=True); p.add_argument('--bundles', required=True)
    p.add_argument('--mode', default='certified'); p.add_argument('--tau', type=float); p.add_argument('--tau-k', type=float)
    p.add_argument('--forged', type=int, default=0); p.add_argument('--cells', type=int, nargs=3, default=[30, 30, 20])
    p.add_argument('--procs', type=int, default=os.cpu_count()); p.add_argument('--iters', type=int, default=60); p.add_argument('--grow', type=float, default=0.5)
    p.add_argument('--ndir', type=int, default=24); p.add_argument('--plans', type=int, default=400); p.add_argument('--shield', default='cells')
    a = p.parse_args()
    if a.shield == 'cells': os.environ['RB_SHIELD'] = 'cells'
    if a.kernel == 'sound': os.environ['RB_KERNEL'] = 'sound'
    H.setup(a.device, a.run, a.parent, a.bundles, a.mode, H._tau(a))
    tw = H.Twin(H.episode(None), [a.forged]); bd = RB.Bound(tw); bd.steps0 = 0
    if a.eps_tanh is not None:      # obs bounds over the bitmap domain (current [-1.5, 4], voltage [4.8, 7.2]) plus the forged deviation
        # (current: hbar 0.12 + the eps set; voltage: about 0.002) and the reading error (0.075 A, 0.0012 V): 4.5 A, 1.25 V; hold and time <= 1
        from fractions import Fraction as Fr
        A_, B_, Cb, Db = bd.mdl.bounds; m = f32_network_margin(bd, [max(abs(4.5-(A_+B_)/2), abs(-1.8-(A_+B_)/2))/((B_-A_)/2), 1.25/(Db-Cb), 1., 1.], a.eps_tanh)
        bd.f32 = float(m)*(1+1e-12)
        print(json.dumps(dict(f32_margin=bd.f32, eps_tanh=a.eps_tanh)), flush=True)
    inv = Inv(bd, ndir=a.ndir); _G['inv'] = inv
    if a.kernel == 'sound':
        if a.eps_tanh is None: raise SystemExit('--kernel sound needs --eps-tanh (the proven float32 network margin)')
        inv.sound_setup(); print(json.dumps(dict(sound=dict(rho_eps=inv.sm['rho_eps'], rE=inv.sm['rE'], table_round=inv.sm['table_round'], max_dPm=float(inv.sm['dPm'].max()), max_dgm=float(inv.sm['dgm'].max())))), flush=True)
    print(json.dumps(dict(setup=inv.info, directions=len(inv.D), s0=inv.s0.tolist())), flush=True)
    _G['k'] = a.k; _G['book'] = a.book; _G['kernel'] = a.kernel; _G['block'] = a.block; _G['block_thr'] = a.block_thr
    if a.cmd == 'closure':
        seeds = None
        if a.starts == 'sysml':
            s0 = tw.state()
            if s0['u_last'] != s0['u_obs'] or s0['g'] != 0. or s0['steps'] != 0: raise ValueError('start initialization differs from the checked one')
            seeds = [(bx, s0['u_last']) for bx in start_boxes(H.C['fact'])]
            print(json.dumps(dict(start_boxes=[[list(map(float, iv)) for iv in bx] for bx, _ in seeds], start_input=s0['u_last'])), flush=True)
        if a.kernel == 'sound':      # the cells hold the true previous state: the seeds are the true start
            s0 = tw.state()
            base = [(bx, u0) for bx, u0 in seeds] if seeds is not None else [([(float(v), float(v)) for v in s0['packet']], s0['u_last'])]      # the start (the first packet reads it)
            seeds = base
        U, ok, vis = closure(inv, a.size, a.procs, a.max_cells, lambda d: print(json.dumps(d), flush=True), seeds=seeds)
        # the startup hold before the first decision (delay 1: the SysML start input held for one hold; no attack reaches it):
        # its usage over every start (the corners of each start box: usage is convex in the state at each hold point; the gap
        # between points as in the kernel)
        import protection_experiment as PE
        s0 = tw.state(); u0 = s0['u_last']
        boxes = [bx for bx, _ in base] if a.kernel == 'sound' else ([bx for bx, _ in seeds] if seeds else [[(v, v) for v in s0['packet']]])
        F_, G_ = bd.F, bd.Gc; hs = bd.h/bd.npts/2; kF = hs*np.abs(F_).sum(1).max(); U_start = 0.
        for bx in boxes:
            X0 = np.array(np.meshgrid(*[list(iv) for iv in bx])).reshape(len(bx), -1).T
            Y = np.einsum('pij,nj->npi', bd.Pm, X0)+bd.gm[None]*u0; Y = np.concatenate([Y, X0[:, None, :]], 1)
            xm = np.abs(Y).max((0, 1)); base = hs*(np.abs(F_)@xm+np.abs(G_)*abs(u0)); dd = base+hs*np.abs(F_).sum(1)*base.max()/(1-kF)
            if a.kernel == 'sound':     # the float maps' distance to the exact ones and the evaluation's rounding
                ax = np.abs(X0).max(0); err = (inv.sm['dPm'][1:]@ax).max(0)+inv.sm['dgm'][1:].max(0)*abs(u0)+4*2.0**-53*(np.abs(bd.Pm)@ax).max(0)+4*2.0**-53*np.abs(bd.gm).max(0)*abs(u0)
                dd = (dd+err)*(1+1e-12)+1e-15
            corners = np.array(np.meshgrid(*[[-1, 1]]*len(bx))).reshape(len(bx), -1).T
            Yd = (Y.reshape(-1, 1, len(bx))+corners[None]*dd[None, None, :]).reshape(-1, len(bx))
            U_start = max(U_start, float(PE.usage_rows('buck', Yd, H.C['limits']).max()))
        print(json.dumps(dict(result=dict(invariant=ok, U=max(U, U_start), U_decisions=U, U_startup=U_start, cells=len(vis), size=a.size, k=a.k, book=a.book, kernel=a.kernel, starts=a.starts, forged=a.forged))), flush=True)
        if a.save: np.save(a.save, vis)
        if a.check_plans:      # every sampled hidden attack's state (reading, held input), at every decision, lies in a reached cell
            grid = _G['grid']; vk = np.sort(vis); rng = np.random.default_rng(1); T = int(H.C['fact']['decisions']); out_ = tot = 0
            sts = [None]
            if a.starts == 'sysml':          # the start boxes' corners (floats inside the exact SysML bounds)
                from fractions import Fraction as Fr_
                exact = start_boxes(H.C['fact'], exact=True)
                for bx in exact:
                    for c0 in (H._float_above(bx[0][0]), H._float_below(bx[0][1])):
                        for c1 in (H._float_above(bx[1][0]), H._float_below(bx[1][1])): sts.append([c0, c1])
            for st0 in sts:
                tw2 = H.Twin(H.episode(st0), [a.forged]); P_ = rng.uniform(-1, 1, (a.check_plans, T)); P_[:a.check_plans//4] = np.sign(P_[:a.check_plans//4])
                st = tw2.reset(a.check_plans)
                for t in range(T):
                    idx = np.flatnonzero(st['alive'])
                    if not len(idx): break
                    S = np.c_[st['pk'][idx], st['u_last'][idx]]; I = np.floor((S-grid.o)/grid.d).astype(np.int64)
                    k = Grid.key(I); pos = np.searchsorted(vk, k); pos = np.minimum(pos, len(vk)-1); out_ += int((vk[pos] != k).sum()); tot += len(k)
                    tw2.step(st, P_[idx, t])
            print(json.dumps(dict(cover_test=dict(starts=len(sts), states=tot, outside=out_))), flush=True)
        return
    h0 = initial(inv, a.plans, np.random.default_rng(0), int(H.C['fact']['decisions']))
    h, U, ok = run(inv, h0, a.cells, a.procs, a.iters, a.grow, lambda d: print(json.dumps(d), flush=True))
    print(json.dumps(dict(result=dict(invariant=ok, U=U, start_inside=bool((inv.D@inv.s0 <= h+1e-12).all()), h=h.tolist()))), flush=True)


if __name__ == '__main__':
    main()
