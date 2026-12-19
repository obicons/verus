"""The estimation radius R of an EKF model (the coupled tanks, the exothermic reactor): the bound
on |x - xh| (componentwise) at every decision of an episode, for each forged reading the threat
model allows, under the runtime of ekf_runtime.py. Generated from the SysML (the rate equations
as exact forms, the sensor readings, the recovery region of the shield tables) and the EKF design
(ekf_model.py); every enclosure is interval arithmetic (python-flint arb) and every linear-program
value is checked by weak duality in exact rational arithmetic.

Claim (one reading forged, the others truthful, any start of the attack): at every filter epoch,
|x - xh| <= rE componentwise, with rE the hypothesis of the forged reading.

Reading timing (linear_spec.measurement_delay, from the SysML execution order): the readings at
decision k measure the state at decision k - 1, so the runtime's estimate at decision k is of x_{k-1}
(filter epoch k - 1) and the window equations below are those of the filter epochs: the same
equations with every reading index moved back one hold (Larsen, Andersen, Ravn and Poulsen, IEEE CDC
1998). The first reading (epoch 0) measures the SysML start, before the reset hold, and is corrected
against the start itself: a step with no hold (A = I, mu = 0) from the start's prior error (within
the initial error bound). The box of decision k is centred at Phi(xh_{k-1}, u_{k-1}): x_k - centre =
A e + mu for the one-hold A and mu below, so the box half-widths are R_box = max over the window-start
cells and the start of |A| R + |mu| (box_radius), with R the attacked radius.

One hold, u the executed input (the same for the plant and the predictor):
  e- = x+ - Phi(xh) = A e + mu, Phi the runtime predictor (the EKF's pieces of the SysML rates
  with binary64 coefficients); A the product of the pieces' mean-value slopes I + hp J, J in the
  interval hull of the Jacobian forms over the states the true and the estimated pieces visit;
  mu the true flow (exact coefficients) minus Phi at the true state, plus the runtime rounding
  (Rounding-margins.json, arithmetic_budget, checked at runtime).
  r = y - H Phi(xh): r_j = (e-)_row(j) + v_j for a truthful reading (|v_j| <= p_j, half its SysML
  quantization step; for a calibration-offset reading, v_j = o_j + w_j over a window: the offset
  o_j = a + c (m - reference) shared by the window's readings, m the midpoint of the window's hull
  of that state, |o_j| <= max|a| + max|c| |m - reference|, and |w_j| <= the rounding + max|c| (hull
  width)/2; one shared program column per truthful offset reading), r_f arbitrary; every executed hold has r' S^-1 r <= b + tau exactly (the
  runtime scores the residual in exact arithmetic); e+ = e- - K r (+ the correction rounding).
Induction over filter epochs: a window of N holds whose true start lies in a cell meeting the recovery
region (hold ends lie in it: the certificate's recovery induction), e_0 anywhere within rE, every
earlier error within rE; for the first epochs (0 to max N - 1), the window from the SysML start: the
epoch-0 correction step (no hold) from the start's prior error within the initial error bound, then
the holds. The linear program bounds e_N over the window equations, supporting planes
of the CUSUM ellipsoid, the |r| box and the boxes of beta, v and e_k. The error at a decision n is
bounded by the window of any one length N ending there, whose start (the true state N holds
earlier) lies in some cell, a different one for each length: so each component is bounded by the
least over the lengths N of the greatest window bound over all cells (min over N of max over
cells; a length with a cell it cannot bound is not used), and the first decisions by their start
windows (each one decision, all of them). The hypotheses are computed: policy iteration with the window programs' dual
solutions, then a bisection that tightens them (policy_search), from each reading's SysML precision.

The CUSUM drift b (the rule every model uses: drift_margin x a proven bound on every honest score)
comes first, from the same windows with every reading truthful and no CUSUM assumption: an honest
radius rH closes by the same induction, the linear programs also bound every honest residual
|r_j| <= rho_j, and the score bound is the exact maximum of r' S^-1 r over that box (at a vertex,
honest_score.box_score_bound). An honest score is then at most b / drift_margin < b, so the honest
CUSUM sum stays 0 (no alarm), and an honest history is one the attacked programs allow (the forged
reading may be the true one): the attacked radius covers it. The radius file holds the drift, the
honest hypothesis and the attacked ones; the certificate rechecks all three."""
from clarity.methods import of as _method   # the method detected from the model's SysML (clarity.methods)
import json
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from flint import arb, ctx

from fastq import Q
from .ekf_model import EKFModel, float_form, offset_rounding
from .ekf_runtime import arithmetic_budget

ctx.prec = 128


# -- interval arithmetic over forms ------------------------------------------------------

def iv(lo, hi):
    return arb(lo).union(arb(hi))


def bounds(a):
    """[low, high] as binary64 numbers containing the ball (rounded outward)."""
    return math.nextafter(float(a.lower()), -math.inf), math.nextafter(float(a.upper()), math.inf)


def arb_exact(c):
    c = Fraction(int(Fraction(c).numerator), int(Fraction(c).denominator)) if not isinstance(c, Fraction) else c
    return arb(int(c.numerator))/arb(int(c.denominator))


def eval_form(form, values, exact):
    """Interval value of a form (exact: its exact coefficients; else its binary64 ones)."""
    total = arb(0)
    items = sorted(dict(form).items(), key=repr) if isinstance(form, dict) else form
    for monomial, c in items:
        term = arb_exact(c) if exact else arb(float(c))
        for atom, k in monomial:
            if atom[0] == 'var':
                v = values[atom[1]]
            elif atom[0] == 'const':
                v = arb.pi()
            else:
                a = eval_form(dict(atom[2]) if exact else float_form(atom[2]), values, exact)
                v = a.exp() if atom[1] == 'exp' else a.sqrt()
            term = term*(v**k)
        total = total+term
    return total


class Radius:
    def __init__(self, model, workers=None):
        from clarity.workers import count
        self.model = model; self.workers = workers or count()
        E = self.E = EKFModel(model)
        self.K, self.Sinv = E.design(); self.tau = E.threshold
        self.margin = Q(str(E.cusum['drift_margin']))
        s = E.settings
        self.NS = list(s['radius_windows']); self.round = float(s['radius_rounding'])
        from clarity.design import load
        self.eps = Fraction(str(load(model)['case_b']['initial_error_bound']))
        from clarity.initialization.sysml_teacher import facts
        f = facts(model); self.hold = f['hold_bounds']; ib = f['input_bounds']
        self.U = iv(math.nextafter(float(ib['low']), -math.inf), math.nextafter(float(ib['high']), math.inf))   # outward
        self.n, self.m = E.n, E.m
        self.H = E.H
        self.rows = [int(np.argmax(E.H[j])) for j in range(self.m)]
        self.ellipses = recovery_ellipses(model, E.keys)              # exact rationals: [(centre, W, W^-1)]
        self.UB = union_box(self.ellipses, [self.hold.get(k) for k in E.keys])
        self.Sx = [[Q(float(v)) for v in row] for row in self.Sinv]   # the runtime's S^-1, exactly
        self.S_exact = invert(self.Sx)
        self.dirs = directions(self.m, self.rows)
        self.b = None
        # the reading error: half the quantization step plus the binary64 rounding of quantize
        # (reading_error), over the state's SysML hold bounds
        self.pv = [reading_error(E.steps_exact[j], max(abs(Q(v)) for v in self.hold[E.keys[self.rows[j]]] if v is not None))
                   for j in range(self.m)]
        self.budget = Q(arithmetic_budget(model))
        self.offs = list(E.offsets); self._Y = None
        for j, o in enumerate(self.offs):   # an offset reading's rounding: quantize of x + offset, |x + offset| <= X + 1
            if o:
                X = max(abs(Q(v)) for v in self.hold[E.keys[self.rows[j]]] if v is not None)
                self.pv[j] = reading_error(E.steps_exact[j], X+1)+Q(offset_rounding(X))
        self.start = [exact_value(E.u.initial(k)) for k in E.keys]
        from .ekf_runtime import reading_delay
        self.delay = reading_delay(E)   # one hold, from the SysML execution order: the start windows' epoch-0 step
        from clarity.uniform_model import readings
        self.names = readings(model)

    def set_drift(self, b):
        """The attacked programs' CUSUM ellipsoid r' S^-1 r <= cq, cq = b + tau (the runtime's exact
        score): its supporting planes and the |r| box."""
        self.b = float(b); self.cq = Q(self.b)+Q(float(self.tau))
        self.sup = [sqrt_up(self.cq*quad(d, self.S_exact)) for d in self.dirs]
        self.rmax = [sqrt_up(self.cq*self.S_exact[j][j]) for j in range(self.m)]

    # -- enclosures -------------------------------------------------------------------
    def rates_box(self, Y, exact=True):
        vals = dict(zip(self.E.keys, Y)); vals[self.E.input] = self.U
        return [eval_form(f, vals, exact) for f in (self.E.exact_forms if exact else self.E.forms)]

    def hold_enclosure(self, X):
        """Y contains the true flow (exact rates) and the predictor pieces (binary64 rates) from
        any state in X during a hold, under any input in range; the hold end, clipped to the
        recovery union's box."""
        h = arb_exact(self.E.h_exact); Y = list(X)
        for _ in range(80):
            f = [a.union(b) for a, b in zip(self.rates_box(Y, True), self.rates_box(Y, False))]
            if not all(v.is_finite() for v in f):
                raise ValueError('the rates are not defined on the box')
            reach = [x+iv(0, 1)*h*r for x, r in zip(X, f)]
            if all(y.contains(r) for y, r in zip(Y, reach)):
                end = [x+h*r for x, r in zip(X, f)]
                clipped = []
                for e, (lo, hi) in zip(end, self.UB):
                    a, b = bounds(e); clipped.append(arb_exact(max(Q(a), lo)).union(arb_exact(min(Q(b), hi))))
                return Y, clipped
            # widen by a quarter of the flow's excursion beyond X, as far as needed
            new = []
            for x, r, y in zip(X, reach, Y):
                (xl, xh), (rl, rh), (yl, yh) = bounds(x), bounds(r), bounds(y)
                lo, hi = min(yl, rl), max(yh, rh)
                new.append(iv(lo-0.25*max(xl-rl, 0.0)-1e-9, hi+0.25*max(rh-xh, 0.0)+1e-9))
            Y = new
        raise ValueError('no Picard enclosure')

    def jacobian_box(self, Y):
        vals = dict(zip(self.E.keys, Y)); vals[self.E.input] = self.U
        from clarity.initialization.sysml_teacher import derivative
        if not hasattr(self, '_jexact'):
            self._jexact = [[derivative(f, k) for k in self.E.keys] for f in self.E.exact_forms]
        return [[eval_form(g, vals, True).union(eval_form(float_form(g), vals, False)) for g in row] for row in self._jexact]

    def slope_box(self, Y, rE):
        """Interval hull of the product of the pieces' slope matrices I + hp S, S the slope of the
        binary64 rates between a true piece state (in Y) and an estimated one (within D of it, D a
        checked fixed point): the error of one hold is A e for an A in the hull."""
        n = self.n; hp = arb(self.E.hp); D = [1.05*float(v) for v in rE]
        for _ in range(8):
            X = dict(zip(self.E.keys, Y)); Ehat = dict(zip(self.E.keys, [y+iv(-d, d) for y, d in zip(Y, D)]))
            X[self.E.input] = self.U
            S = []
            for f in self.E.forms:
                _, _, sl = slope_value(f, {k: v for k, v in X.items()}, Ehat, False)
                S.append([sl.get(k, arb(0)) for k in self.E.keys])
            if not all(v.is_finite() for row in S for v in row):
                raise ValueError('no slope bound on the box')
            F = [[(arb(1) if i == j else arb(0))+hp*S[i][j] for j in range(n)] for i in range(n)]
            A = F; need = list(map(float, rE))
            for s_ in range(self.E.pieces):
                if s_:
                    A = [[sum((A[i][k]*F[k][j] for k in range(n)), arb(0)) for j in range(n)] for i in range(n)]
                mag = [[max(abs(Q(bounds(A[i][j])[0])), abs(Q(bounds(A[i][j])[1]))) for j in range(n)] for i in range(n)]
                need = [max(Q(need[i]), sum(mag[i][j]*Q(float(rE[j])) for j in range(n))) for i in range(n)]
            if all(a <= Q(d) for a, d in zip(need, D)):   # exact: every estimated piece state within D
                return A
            D = [max(d, 1.05*float(a)) for d, a in zip(D, need)]
        raise ValueError('no deviation bound')

    def mu_bound(self, Y):
        """|true flow - runtime predictor| from the true state over one hold, per component: per
        piece the Taylor remainder (hp^2/2)|J f| over Y and the coefficient mismatch hp|f_exact -
        f_binary64| over Y, carried through the later pieces by |I + hp J|; plus the runtime's
        prediction and correction rounding."""
        n = self.n; hp = arb(self.E.hp)
        f = self.rates_box(Y, True); J = self.jacobian_box(Y)
        acc = [sum((J[i][j]*f[j] for j in range(n)), arb(0)) for i in range(n)]
        vals = dict(zip(self.E.keys, Y)); vals[self.E.input] = self.U
        mis = [mismatch(a, vals) for a in self.E.exact_forms]
        loc = [hp*hp/2*abs_ball(a)+hp*abs_ball(c) for a, c in zip(acc, mis)]
        G = [[abs_ball((arb(1) if i == j else arb(0))+hp*J[i][j]) for j in range(n)] for i in range(n)]
        tot = [arb(0)]*n; Gk = [[arb(1) if i == j else arb(0) for j in range(n)] for i in range(n)]
        for _ in range(self.E.pieces):
            tot = [t+sum((Gk[i][j]*loc[j] for j in range(n)), arb(0)) for i, t in enumerate(tot)]
            Gk = [[sum((G[i][k]*Gk[k][j] for k in range(n)), arb(0)) for j in range(n)] for i in range(n)]
        if not all(t.is_finite() for t in tot):
            raise ValueError('no flow-defect bound on the box')
        return [Q(bounds(t)[1])+2*self.budget for t in tot]

    # -- the window linear program ------------------------------------------------------
    def read_bounds(self):
        """Per reading: (the independent part w, the window-shared calibration offset o) of its error bound."""
        w = list(self.pv); o = [Q(0)]*self.m
        for j, of in enumerate(self.offs):
            if not of: continue
            r = self.rows[j]
            lo, hi = bounds(self._Y[r]) if self._Y is not None else tuple(float(v) for v in self.hold[self.E.keys[r]])
            lo, hi = Q(lo), Q(hi); ref = Q(of['reference'])
            am = max(abs(Q(v)) for v in of['offset_bounds']); cm = max(abs(Q(v)) for v in of['slope_bounds'])
            o[j] = am+cm*abs((lo+hi)/2-ref); w[j] = self.pv[j]+cm*(hi-lo)/2
        return w, o

    def build(self, A0, bmax, N, F, RE, e0, first=False):
        """The window program of N steps. F: the forged reading, or None for the honest case (every reading
        truthful, no CUSUM rows; the residual box from the prediction error and the reading error).
        first: step 0 is the epoch-0 correction of a start window (no hold: A = I, beta = 0; e_0 the
        start's prior error), the later steps the holds."""
        n, m = self.n, self.m; TR = [j for j in range(m) if j != F]; t = len(TR)
        ne, nr, nb = n*(N+1), m*N, n*N; ob, ov = ne+nr, ne+nr+nb; nv = ov+t*N
        W_, O_ = self.read_bounds(); oo = nv; nv = nv+t   # one shared offset column per truthful reading
        per = n+t; A = np.asarray(A0, float); K = np.asarray(self.K, float); k = np.arange(N)[:, None]
        Ak = np.repeat(A[None], N, 0)
        if first:
            Ak[0] = np.eye(n)
        ii, jn, jm = np.arange(n)[None, :], np.arange(n), np.arange(m)
        re_ = k*per+ii                                            # e_{k+1} - A0 e_k - beta_k + K r_k = 0
        R_ = [re_, np.repeat(re_[..., None], n, 2), np.repeat(re_[..., None], m, 2), re_]
        C_ = [n*(k+1)+ii, np.broadcast_to((n*k)[..., None]+jn, (N, n, n)), np.broadcast_to((ne+m*k)[..., None]+jm, (N, n, m)), ob+n*k+ii]
        V_ = [np.ones((N, n)), -Ak, np.broadcast_to(K, (N, n, m)), -np.ones((N, n))]
        if t:                                                    # r_kj - (A0 e_k + beta_k)_row(j) - v_kj = 0
            tr = np.array(TR)[None, :]; row = np.array([self.rows[j] for j in TR]); rt = k*per+n+np.arange(t)[None, :]
            R_ += [rt, np.repeat(rt[..., None], n, 2), rt, rt]
            C_ += [ne+m*k+tr, np.broadcast_to((n*k)[..., None]+jn, (N, t, n)), ob+n*k+row[None, :], ov+np.arange(t)[None, :]*N+k]
            V_ += [np.ones((N, t)), -Ak[:, row, :], -np.ones((N, t)), -np.ones((N, t))]
            R_ += [rt]; C_ += [np.broadcast_to(oo+np.arange(t)[None, :], (N, t))]; V_ += [-np.ones((N, t))]   # - o_j
        flat = lambda xs: np.concatenate([np.asarray(x).ravel() for x in xs])
        Aeq = sp.csr_matrix((flat(V_), (flat(R_), flat(C_))), shape=(N*per, nv))
        big = [max(a, b) for a, b in zip(e0, RE)]
        if F is None:
            Aub, bub = None, []
            pred = [sum(abs(Q(A0[i][j]))*big[j] for j in range(n))+bmax[i] for i in range(n)]   # |A0 e + beta|
            if first:   # the epoch-0 residual: |e_0| within e0
                pred = [max(p, e) for p, e in zip(pred, e0)] if N > 1 else list(e0)
            rbox = [pred[self.rows[j]]+W_[j]+O_[j] for j in range(m)]
        else:
            if not hasattr(self, '_dirs'):
                self._dirs = np.array([[float(v) for v in d] for d in self.dirs])
            nd = len(self.dirs); di, dj = np.nonzero(self._dirs)
            Aub = sp.csr_matrix((np.tile(self._dirs[di, dj], N), ((k*nd+di[None, :]).ravel(), (ne+m*k+dj[None, :]).ravel())), shape=(N*nd, nv))
            bub = self.sup*N; rbox = self.rmax
        # the last error's box: |A e + beta| + |K r| over every earlier error's bound (e_0 within e0)
        hold = [sum(abs(Q(A0[i][j]))*big[j] for j in range(n))+bmax[i] for i in range(n)]
        step = list(e0) if first and N == 1 else hold   # the window's last step: the epoch-0 correction, or a hold
        rmag = [step[i]+sum(abs(Q(float(self.K[i, j])))*rbox[j] for j in range(m)) for i in range(n)]
        beta = [[Q(0)]*n if first and s_ == 0 else bmax for s_ in range(N)]
        hi = ([*e0] + [v for _ in range(N-1) for v in RE] + rmag + [v for _ in range(N) for v in rbox] +
              [v for b in beta for v in b] + [W_[j] for j in TR for _ in range(N)] + [O_[j] for j in TR])
        return Aeq, Aub, bub, hi, nv

    def verified_max(self, lp, idx, local=None):
        """WindowLP.verified_max of one program and one objective."""
        return WindowLP(lp).verified_max(idx, local)

    def enclosures(self, X0, Ns, key=None):
        """Per window length N (until one fails): the hull Y of the true and predicted states over
        the window and the flow-defect bound mu over Y. Neither depends on the hypothesis, so with
        a key they are computed once per process and kept (the same values every check)."""
        cache = self.__dict__.setdefault('_enclosures', {})
        if key is not None and key in cache:
            return cache[key]
        out = []; X = list(X0); Ys = []; n_ = 0
        for N in Ns:
            if N == 0:   # the start window of epoch 0: no hold (its states: the start)
                out.append((0, list(X0), [Q(0)]*self.n)); continue
            try:
                while n_ < N:
                    Y, X = self.hold_enclosure(X); Ys.append(Y); n_ += 1
                Y = [hull([y[i] for y in Ys]) for i in range(self.n)]
                mu = self.mu_bound(Y)
            except ValueError:
                break
            out.append((N, Y, mu))
        if key is not None:
            cache[key] = out
        return out

    def window(self, X0, F, RE, e0=None, Ns=None, residuals=False, local=False, key=None, start=False):
        """Exact bounds (per N) on |e_N| for windows of N holds from the true start box X0 (residuals:
        also on |r|, the window's last residual, appended). start: a start window, whose first step
        is the epoch-0 correction (no hold) before the N holds (N = 0: that step alone), so it bounds
        the error at epoch N. local: also, per N, each error component's dual bound at RE and its
        slopes in RE (verified_max), as (out, affine). key: the window start's name for the kept
        enclosures (enclosures)."""
        out = {}; aff = {}
        for N, Y, mu in self.enclosures(X0, Ns or self.NS, key):
            S = N+1 if start else N                              # the program's steps
            try:
                A = self.slope_box(Y, [float(v) for v in RE]) if N else [[arb(int(i == j)) for j in range(self.n)] for i in range(self.n)]
            except ValueError:
                break
            A0 = [[float(A[i][j].mid()) for j in range(self.n)] for i in range(self.n)]
            dev = [[max(abs(Q(bounds(A[i][j])[0])-Q(A0[i][j])), abs(Q(bounds(A[i][j])[1])-Q(A0[i][j]))) for j in range(self.n)]
                   for i in range(self.n)]   # exact: the slope box minus its binary64 centre
            bmax = [sum(dev[i][j]*RE[j] for j in range(self.n))+mu[i] for i in range(self.n)]
            self._Y = Y   # the window's state hull, for the offset bounds
            lp = self.build(A0, bmax, S, F, RE, e0 or RE, first=start)
            loc = None
            if local:
                hj, steps = [], []
                for j in range(self.n):
                    v = float(RE[j]); w = v+max(v, 1e-12)*1e-6; r = list(RE); r[j] = Q(w)
                    br = [sum(dev[i][k]*r[k] for k in range(self.n))+mu[i] for i in range(self.n)]
                    hj.append(np.array([float(h) for h in self.build(A0, br, S, F, r, e0 or r, first=start)[3]])); steps.append(w-v)
                loc = (np.array([float(h) for h in lp[3]]), hj, steps)
            W = WindowLP(lp)                                     # one model, re-solved per objective
            vals = [W.verified_max(self.n*S+c, loc) for c in range(self.n)]
            if residuals:
                vals += [W.verified_max(self.n*(S+1)+self.m*(S-1)+j) for j in range(self.m)]
            if None in vals:
                continue
            if local:
                aff[N] = [(v[1], v[2]) for v in vals[:self.n]]; vals = [v[0] for v in vals[:self.n]]+vals[self.n:]
            out[N] = vals
        return (out, aff) if local else out

    # -- cells, cases and the check ------------------------------------------------------
    def cells(self):
        """The window-start cells: an exact grid of the union's box (no gaps between cells), a cell
        kept when it meets a recovery ellipse (exact minimum of the quadratic over the cell)."""
        step = [Q(str(v)) for v in self.E.settings['radius_cell_step']]
        (l0, h0), (l1, h1) = self.UB
        n0, n1 = math.ceil((h0-l0)/step[0]), math.ceil((h1-l1)/step[1])
        out = []
        for i in range(n0):
            for j in range(n1):
                box = (l0+i*step[0], l0+(i+1)*step[0], l1+j*step[1], l1+(j+1)*step[1])
                if any(qmin_box(W, c0, box) <= 1 for c0, W, _ in self.ellipses):
                    out.append(box)
        return out

    def forged_cases(self):
        sys.path.insert(0, str(Path_root()/'case-b/attacks'))
        import attack_spec
        spec = attack_spec.load(); t = attack_spec.truthful(spec, self.model)
        sets = [s for s in attack_spec.forged_sets(self.m, t) if len(s) == self.m-t]
        if any(len(s) != 1 for s in sets):
            raise SystemExit(f'the radius method covers one forged reading at a time; the threat model forges {self.m-t}')
        return [s[0] for s in sets]

    def run_windows(self, tasks, keys, local, reuse):
        """The window tasks in one pool. With reuse, a task is not run when an earlier check (key:
        the same window, the same drift) at a hypothesis at least this one in every component
        bounded its window within this hypothesis: that check's program is valid for every error
        within its own hypothesis, so for every error within this one, and its exact bound bounds
        the window here too (this hypothesis's own program, with its own slope box and binary64
        centre, may give another bound: the search confirms its result without reuse) (local: only from a check that kept the window's affine bounds, for the policy
        step). Returns (per task None or (bounds, affine bounds or None), the number reused)."""
        memo = self.__dict__.setdefault('_memo', {}); n = self.n
        vals = [None]*len(tasks); run = []
        for j, (t, k) in enumerate(zip(tasks, keys)):
            RE = _HYP[t[2]]; hit = None
            if reuse:
                for h, v in memo.get(k, ()):
                    rows = v[0].values() if isinstance(v[0], dict) else [v[0]]
                    if (all(a >= b for a, b in zip(h, RE)) and all(x <= r for row in rows for x, r in zip(row[:n], RE))
                            and (v[1] is not None or not local)):      # local: the window's affine bounds kept too
                        hit = (v[0], _reanchor(v[1], h, RE)); break
            if hit is None:
                run.append(j)
            else:
                vals[j] = hit
        if run:
            if self.workers <= 1:
                got = [_task(tasks[j]) for j in run]
            else:
                if getattr(self, '_pool', None) is None:
                    import atexit
                    self._pool = Workers(self.workers); atexit.register(self._pool.close)
                groups = [[] for _ in range(self.workers)]
                for j in run:                                    # the same worker for the same start, every check
                    groups[(keys[j][2] if keys[j][1] == 'cell' else 7919+keys[j][2]) % self.workers].append((j, tasks[j]))
                res = self._pool.run(groups, (_HYP, local, self.b))
                got = [res[j] for j in run]
            for j, v in zip(run, got):
                if v is not None:
                    v = v if local else (v, None)
                    memo.setdefault(keys[j], []).append((list(_HYP[tasks[j][2]]), v))
                vals[j] = v
        return vals, len(tasks)-len(run)

    def combine(self, cells, starts, width):
        """The bound of every decision from the window bounds: per component, the least over the
        window lengths N of the greatest bound over all cells (a cell N holds before a decision is
        where its window of length N starts, a different one for each N; a length some cell cannot
        bound is not used), and the greatest over the start windows (the first decisions, one each).
        cells: per cell its bounds per length; starts: per start window its bounds. Returns
        (bound over the cells, bound over the starts, per component the length used; None when no
        length bounds every cell)."""
        greatest = {}
        for N in self.NS:
            if cells and all(v is not None and N in v for v in cells):
                greatest[N] = [max(v[N][c] for v in cells) for c in range(width)]
        Z = [max((v[c] for v in starts), default=Q(0)) for c in range(width)]
        if not greatest:
            return None, Z, None
        use = [min(greatest, key=lambda N: greatest[N][c]) for c in range(width)]
        return [greatest[use[c]][c] for c in range(width)], Z, use

    def check_all(self, hyp, local=False, reuse=False):
        """Every cell window and every start window, for every forged reading, in one pool
        (local: also each case's affine bounds, 'affine': (component, value, slopes) per window;
        reuse: windows an earlier check already bounds within the hypothesis are not rerun,
        run_windows)."""
        global _R, _LOCAL
        _R = self; _LOCAL = local
        t0 = time.time(); C = self.cells(); e0 = [Q(self.eps)]*self.n
        tasks = [('cell', x, F, False) for F in hyp for x in C]+[('start', n_, F, False) for F in hyp for n_ in range(0, max(self.NS))]
        keys = [('attacked', 'cell', i, F, self.b) for F in hyp for i in range(len(C))]+[('attacked', 'start', n_, F, self.b) for F in hyp for n_ in range(0, max(self.NS))]
        global _HYP
        _HYP = {F: [Q(float(v)) for v in hyp[F]] for F in hyp}
        vals, reused = self.run_windows(tasks, keys, local, reuse)
        out = {}; n = self.n
        for F in hyp:
            RE = _HYP[F]; mine = [(t, w) for t, w in zip(tasks, vals) if t[2] == F]
            finite = all(w is not None for _, w in mine)
            cells = [w[0] for t, w in mine if t[0] == 'cell' and w is not None]
            starts = [w[0] for t, w in mine if t[0] == 'start' and w is not None]
            Fb, Z, use = self.combine(cells if finite else [], starts, n)
            finite = finite and Fb is not None
            worst = None
            if finite:                                             # the cell giving the most exceeded component
                c = max(range(n), key=lambda c: float(Fb[c]/RE[c]))
                worst = next(t[1] for t, w in mine if t[0] == 'cell' and w[0][use[c]][c] == Fb[c])
            affine = []
            if local and finite:                                   # per component: the length used, every cell
                for t, w in mine:
                    if w[1]:
                        affine += ([(c, at, g) for c, (at, g) in enumerate(w[1])] if t[0] == 'start' else
                                   [(c,)+tuple(w[1][use[c]][c]) for c in range(n) if use[c] in w[1]])
            closed = finite and all(b <= r for b, r in zip(Fb, RE)) and all(z <= r for z, r in zip(Z, RE))
            Fb = Fb if finite else [Q(0)]*n
            out[F] = dict(forged=self.names[F], hypothesis=[float(v) for v in hyp[F]], cells=len(C),
                          window_bound=[float(v) if finite else math.inf for v in Fb], start_bound=[float(v) for v in Z],
                          closed=bool(closed), worst_cell=[float(v) for v in worst] if worst else None,
                          lengths=use, windows=len(mine), reused=reused)
            if local:
                out[F]['affine'] = affine
        return out, round(time.time()-t0, 1)

    def honest_check(self, RH, local=False, reuse=False):
        """The honest windows (every reading truthful, no CUSUM assumption) under the hypothesis
        RH: closed when every decision's error bound (combine) is within RH; the residual box rho
        (every decision's bound on |r_j|, combined the same way); the score bound and the drift from it (local: also the
        affine bounds, as check_all; reuse: as check_all, the reused windows' residual bounds
        included)."""
        global _R, _HYP, _LOCAL
        _R = self; _HYP = {None: [Q(float(v)) for v in RH]}; _LOCAL = local
        t0 = time.time(); C = self.cells()
        tasks = [('cell', x, None, True) for x in C]+[('start', n_, None, True) for n_ in range(0, max(self.NS))]
        keys = [('honest', 'cell', i) for i in range(len(C))]+[('honest', 'start', n_) for n_ in range(0, max(self.NS))]
        vals, reused = self.run_windows(tasks, keys, local, reuse)
        n, m = self.n, self.m; finite = all(w is not None for w in vals)
        cells = [w[0] for t, w in zip(tasks, vals) if t[0] == 'cell' and w is not None]
        starts = [w[0] for t, w in zip(tasks, vals) if t[0] == 'start' and w is not None]
        B, Zs, use = self.combine(cells if finite else [], starts, n+m)   # errors and residuals alike
        finite = finite and B is not None
        E = [max(a, b) for a, b in zip(B, Zs[:n])] if finite else [Q(0)]*n
        rho = [max(a, b) for a, b in zip(B[n:], Zs[n:])] if finite else [Q(0)]*m
        affine = None
        if local:
            affine = []
            for t, w in zip(tasks, vals):
                if finite and w is not None and w[1]:
                    affine += ([(c, at, g) for c, (at, g) in enumerate(w[1])] if t[0] == 'start' else
                               [(c,)+tuple(w[1][use[c]][c]) for c in range(n) if use[c] in w[1]])
        closed = finite and all(e <= r for e, r in zip(E, _HYP[None]))
        out = dict(hypothesis=[float(v) for v in RH], closed=bool(closed), error_bound=[float(v) if finite else math.inf for v in E], cells=len(C),
                   residual_box=[str(v) for v in rho], seconds=round(time.time()-t0, 1), windows=len(tasks), reused=reused)
        if local:
            out['affine'] = affine
        if closed:
            from .honest_score import box_score_bound
            bound = box_score_bound(rho, self.Sx)
            value = self.margin*Q(str(bound))
            b = float(value)
            if Q(b) < value:
                b = math.nextafter(b, math.inf)                    # rounded up: the runtime's binary64 drift
            out.update(score_bound=str(bound), score_bound_float=float(bound), drift_margin=str(self.margin), drift=b)
        return out

    def honest_search(self, rounds=40):
        """An honest hypothesis that closes, from each state's SysML reading precision, by
        policy_search on the grid of a hundredth of the radius rounding; its check (the drift)."""
        def check(hyps, local):
            r = self.honest_check(hyps[None], local, reuse=True)
            print(f"honest: {np.round(hyps[None], 6).tolist()} -> {np.round(r['error_bound'], 6).tolist()} "
                  f"{'closed' if r['closed'] else 'open'} ({r['seconds']}s, {r['reused']} of {r['windows']} windows reused)", flush=True)
            return {None: (r['closed'], r['error_bound'], r.get('affine'))}
        RH = [float(self.E.p[self.rows.index(i)]) if i in self.rows else float(max(self.E.p)) for i in range(self.n)]
        found = policy_search(check, {None: RH}, self.round/100, rounds)[0]
        kept = {}
        def full(hyps):
            r = self.honest_check(hyps[None]); kept[tuple(hyps[None])] = r   # every window rerun: the drift
            return {None: (r['closed'], r['error_bound'])}
        found = self.confirm(found, full, self.round/100)[None]
        return kept[tuple(found)]

    def certify(self, hyp, honest_hyp, drift):
        """Recheck: the honest hypothesis closes and gives this drift, and every attacked
        hypothesis closes under it."""
        honest = self.honest_check(honest_hyp)
        if not honest['closed'] or honest.get('drift') != drift:
            return dict(closed=False, honest=honest, reason='the honest hypothesis does not close or gives another drift')
        self.set_drift(drift)
        Fs = self.forged_cases()
        if sorted(hyp) != sorted(Fs):
            raise SystemExit(f'hypotheses for {sorted(hyp)}, the threat model needs {sorted(Fs)}')
        res, sec = self.check_all({F: hyp[F] for F in Fs})
        cases = [dict(res[F], seconds=sec) for F in Fs]
        closed = all(c['closed'] for c in cases); radius = np.max([hyp[F] for F in Fs], 0).tolist()
        box = self.box_radius(radius) if closed else None
        return dict(cases=cases, closed=closed and box is not None, radius=radius,
                    box_radius=box['box_radius'] if box else None, box=box, reading_delay=self.delay,
                    drift=drift, honest=honest, initial_error_bound=str(self.eps),
                    arithmetic='interval enclosures (arb) and exact rational weak duality',
                    design=dict(K=self.K.tolist(), drift=self.b, threshold=self.tau, prediction_pieces=self.E.pieces))

    def box_radius(self, radius):
        """R_box: the half-widths of the box the runtime centres at Phi(xh_{k-1}, u_{k-1}) for the
        true state x_k. x_{k-1} lies in a window-start cell (a decision's state: the recovery
        induction) or is the SysML start, |x_{k-1} - xh_{k-1}| <= R (the attacked radius, at every
        filter epoch), and over the hold x_k - Phi(xh_{k-1}) = A e + mu with A in the slope box and
        |mu| <= the flow-defect bound of that one-hold enclosure (slope_box, mu_bound). So per
        component R_box = the greatest over the cells and the start of sum_j |A_ij| R_j + |mu_i| (|A| R + |mu|),
        exact, rounded up to binary64."""
        global _R
        _R = self; RE = [Q(float(v)) for v in radius]; t0 = time.time()
        tasks = [('cell', c, RE) for c in self.cells()]+[('start', None, RE)]
        if self.workers <= 1:
            vals = [_box_task(t) for t in tasks]
        else:
            import multiprocessing as mp
            with mp.get_context('fork').Pool(self.workers) as pool:
                vals = pool.map(_box_task, tasks, chunksize=max(1, len(tasks)//(8*self.workers)))
        if any(v is None for v in vals):
            return None
        exact = [max(v[i] for v in vals) for i in range(self.n)]
        def up(q):
            b = float(q)
            return math.nextafter(b, math.inf) if Q(b) < q else b
        worst = [tasks[max(range(len(vals)), key=lambda k: vals[k][i])][0] for i in range(self.n)]
        return dict(box_radius=[up(v) for v in exact], exact=[str(v) for v in exact], radius=[float(v) for v in RE],
                    cells=len(tasks)-1, worst=worst, seconds=round(time.time()-t0, 1))

    def start_hypotheses(self):
        return {F: [float(self.E.p[self.rows.index(i)]) if i in self.rows else float(max(self.E.p)) for i in range(self.n)] for F in self.forged_cases()}

    def search(self, start, rounds=40):
        """Hypotheses that close, from start, by policy_search, one per forged reading, on the
        grid of the radius rounding."""
        def check(hyps, local):
            res, sec = self.check_all(hyps, local, reuse=True)
            print(f'round: ' + '; '.join(f"{r['forged']} {np.round(r['hypothesis'], 4).tolist()} -> "
                                         f"{np.round(np.maximum(r['window_bound'], r['start_bound']), 4).tolist()} "
                                         f"{'closed' if r['closed'] else 'open'}" for r in res.values()) + f' ({sec}s, '
                  f"{next(iter(res.values()))['reused']} of {sum(r['windows'] for r in res.values())} windows reused)", flush=True)
            return {F: (r['closed'], np.maximum(r['window_bound'], r['start_bound']).tolist(), r.get('affine')) for F, r in res.items()}
        best, history = policy_search(check, start, self.round, rounds)
        history = [{self.names[F]: v for F, v in h.items()} for h in history]
        return self.confirm(best, lambda hyps: {F: (r['closed'], np.maximum(r['window_bound'], r['start_bound']))
                                                for F, r in self.check_all(hyps)[0].items()}, self.round), history

    def confirm(self, found, full, step, tries=10):
        """The search's hypotheses checked with every window rerun (each its own program, as the
        certificate checks it): a component whose bound exceeds it moves up one grid point of the
        step, until every case closes."""
        found = {F: np.array(v, float) for F, v in found.items()}
        for _ in range(tries):
            res = full({F: v.tolist() for F, v in found.items()})
            print('confirm: '+'; '.join(f"{np.round(found[F], 4).tolist()} {'closed' if c else 'open'}" for F, (c, B) in res.items()), flush=True)
            if all(c for c, _ in res.values()):
                return {F: v.tolist() for F, v in found.items()}
            for F, (c, B) in res.items():
                if not c:
                    B = np.asarray(B, float); up = np.where(~np.isfinite(B) | (B > found[F]), found[F]+step, found[F])
                    found[F] = np.round(np.ceil(up/step-1e-9)*step, 12)
        raise SystemExit('the hypotheses do not close with every window rerun')

    def compute(self):
        honest = self.honest_search(); self.set_drift(honest['drift'])
        start = self.start_hypotheses()
        found, history = self.search(start)
        for _ in range(3):
            r = self.certify(found, honest['hypothesis'], honest['drift'])
            if r['closed']:
                break
            found, more = self.search(found); history += more
        r['search'] = dict(start=start, rounds=len(history), rounding=self.round, history=history)
        return r


def _reanchor(aff, h, RE):
    """Affine bounds (value at h, slopes) as (value at RE, slopes): value + slopes.(RE - h)."""
    if aff is None:
        return None
    d = np.array([float(a)-float(b) for a, b in zip(RE, h)])
    move = lambda pairs: [(at+float(np.dot(g, d)), g) for at, g in pairs]
    return {N: move(p) for N, p in aff.items()} if isinstance(aff, dict) else move(aff)


def policy_point(RE, rows):
    """The least x with value + slopes.(x - RE) <= x_c for every affine bound (c, value, slopes)
    (a linear program; the bounds' least fixed point while the windows keep their dual solutions
    and slope boxes), or None."""
    from scipy.optimize import linprog as lp
    RE = np.asarray(RE, float); A = np.array([np.asarray(g, float)-np.eye(len(RE))[c] for c, _, g in rows])
    b = np.array([-(at-float(np.dot(g, RE))) for _, at, g in rows])
    res = lp(1/RE, A_ub=A, b_ub=b, bounds=[(0, None)]*len(RE), method='highs')
    return res.x if res.status == 0 and np.all(np.isfinite(res.x)) and np.all(res.x > 0) else None


def policy_search(check, start, step, rounds=40, margin=1.01, bracket=0.9, settle=0.02, tolerance=1.005):
    """A hypothesis on the grid of the step that closes, per case (forged reading), from start.
    check(hypotheses, local) gives each case's (closed, bound, affine bounds when local).
    Policy iteration (Gaubert, Goubault, Taly, Zennou, ESOP 2007): each check's window programs,
    with their dual solutions, bound the error affinely in the hypothesis; the next hypothesis is
    the least fixed point of those bounds (policy_point) plus the margin, never above the lowest
    closed one (twice the bound, never below the hypothesis, when there is none or no progress).
    It ends at a closed hypothesis when the next would gain less than the settle fraction, or when
    a step from a closed one opens (the affine bounds hold the windows' slope boxes, which shrink
    with the hypothesis, so lower hypotheses may close: they are then sought by bisection).
    Tightening, on the step's grid: the closed hypothesis rounded up to the grid is checked (a
    component the bound exceeds moves up one grid point until it closes); then each component is
    bisected on the log scale between a lower end (the bracket fraction, or a probe's value where
    the bound exceeded it) and the upper end (the last probe that closed), every component at
    once, until the ends are adjacent grid points or within the tolerance; a component that never
    opened gets a wider bracket (its log-width doubled each time: galloping), and one whose lower
    end was found while another component was higher by more than the settle fraction is
    bracketed again (lowering the others lowers its bound). The search only proposes: the hypothesis returned is the last
    one check closed, on the grid, and the certificate rechecks it. Returns (the closed
    hypotheses, the history of checks)."""
    up = lambda x: np.round(np.ceil(np.asarray(x)/step-1e-9)*step, 12)
    down = lambda x: np.round(np.floor(np.asarray(x)/step+1e-9)*step, 12)
    hyp = {F: np.array(v, float) for F, v in start.items()}; history = []; active = set(hyp)
    best = {}; phase = {F: 'policy' for F in hyp}; lo, hi, opened, widen, ctx = {}, {}, {}, {}, {}
    for _ in range(rounds):
        if not active:
            break
        local = any(phase[F] == 'policy' for F in active)
        res = check({F: hyp[F].tolist() for F in sorted(active, key=repr)}, local)
        history.append({F: dict(hypothesis=hyp[F].tolist(), bound=list(B), closed=bool(c), step=phase[F]) for F, (c, B, _) in res.items()})
        for F, (closed, B, rows) in res.items():
            RE = hyp[F]; B = np.array(B, float); n = len(RE)
            exceeds = ~np.isfinite(B) | (B > RE)
            if phase[F] == 'policy':
                if closed and (F not in best or np.sum(np.log(RE)) < np.sum(np.log(best[F]))):
                    best[F] = RE.copy()
                x = policy_point(RE, rows) if rows else None
                if F not in best:                             # no closed hypothesis yet
                    grow = np.maximum(2*B, RE) if np.all(np.isfinite(B)) else 2*RE
                    nxt = x*margin if x is not None else grow
                    hyp[F] = grow if np.allclose(nxt, RE, rtol=1e-3) else nxt; continue
                if closed and x is not None:
                    nxt = np.minimum(x*margin, best[F])
                    if not np.all(nxt >= RE*(1-settle)):
                        hyp[F] = nxt; continue
                lo[F] = np.round(np.minimum(down(best[F]*bracket), up(best[F])-step), 12); opened[F] = np.zeros(n, bool); widen[F] = np.ones(n)
                ctx[F] = np.tile(up(best[F]), (n, 1))         # per component: the hypothesis its lower end was found at
                if not closed:                                # a step from a closed hypothesis opened
                    lo[F] = np.where(exceeds, np.maximum(lo[F], np.round(np.minimum(down(RE), up(best[F])-step), 12)), lo[F]); opened[F] |= exceeds
                    ctx[F][exceeds] = RE
                hi[F] = None; phase[F] = 'anchor'; hyp[F] = up(best[F])
                if np.array_equal(hyp[F], RE) and closed:
                    hi[F] = RE.copy(); phase[F] = 'tighten'
                else:
                    continue
            elif phase[F] == 'anchor':                        # the closed hypothesis on the grid
                if not closed:
                    hyp[F] = np.where(exceeds, up(RE+step), RE); continue   # up() rounds
                hi[F] = RE.copy(); phase[F] = 'tighten'
            elif closed:                                      # a probe
                hi[F] = RE.copy()
            else:
                ex = exceeds if np.any(exceeds & (hi[F]-lo[F] > step*1.001)) else (hi[F] > RE)
                lo[F] = np.where(ex, np.maximum(lo[F], RE), lo[F]); opened[F] |= ex; ctx[F][ex] = RE
            done = (hi[F]-lo[F] <= step*1.001) | (hi[F] <= lo[F]*tolerance)
            if np.all(done):                                  # lower ends found while other components were higher
                stale = np.array([np.any(np.delete(hi[F] < ctx[F][c]*(1-settle), c)) for c in range(n)])
                if np.any(stale):
                    lo[F] = np.where(stale, np.round(np.minimum(down(hi[F]*bracket), hi[F]-step), 12), lo[F])
                    for c in np.flatnonzero(stale):
                        ctx[F][c] = hi[F]; opened[F][c] = False; widen[F][c] = 1
                    done &= ~stale
            wide = done & ~opened[F] & (hi[F] < up(best[F])*bracket**0.5)  # still closing far down: gallop
            widen[F] = np.where(wide, widen[F]*2, widen[F])
            lo[F] = np.where(wide, np.round(np.minimum(down(hi[F]*bracket**widen[F]), hi[F]-step), 12), lo[F]); done &= ~wide
            if np.all(done):
                active.discard(F); continue
            hyp[F] = np.round(np.where(done, hi[F], np.clip(up(np.sqrt(lo[F]*hi[F])), lo[F]+step, hi[F]-step)), 12)
    if active or len(hi) != len(hyp) or any(v is None for v in hi.values()):
        raise SystemExit('no closed hypotheses within the search rounds')
    return {F: hi[F].tolist() for F in hi}, history


class WindowLP:
    """One window program, solved by HiGHS (highspy) as scipy's linprog(method='highs') solves it
    (the inequality rows first, presolve, the dual simplex; the duals are HiGHS's row duals) and
    re-solved for each objective from the previous basis (another optimal dual than a fresh solve
    may give, so an exact bound may differ in its last digits; each is checked exactly). The program's entries are converted to
    exact rationals once, for every objective's check."""

    def __init__(self, lp):
        import highspy
        self.Aeq, self.Aub, self.bub, self.hi, self.nv = lp
        Aeq, Aub = self.Aeq, self.Aub
        self.nu = 0 if Aub is None else Aub.shape[0]
        self.bf = np.array([float(v) for v in self.bub]) if Aub is not None else np.zeros(0)
        self.hf = np.array([float(v) for v in self.hi])
        A = (sp.vstack([Aub, Aeq]) if Aub is not None else Aeq).tocsc()
        h = highspy.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('presolve', 'on')
        h.setOptionValue('simplex_strategy', 1)                  # dual simplex, as scipy's linprog
        h.setOptionValue('threads', 1)                           # one core per worker
        L = highspy.HighsLp(); L.num_col_ = self.nv; L.num_row_ = A.shape[0]
        L.col_cost_ = np.zeros(self.nv); L.col_lower_ = -self.hf; L.col_upper_ = self.hf
        L.row_lower_ = np.concatenate([np.full(self.nu, -highspy.kHighsInf), np.zeros(Aeq.shape[0])])
        L.row_upper_ = np.concatenate([self.bf, np.zeros(Aeq.shape[0])])
        L.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        L.a_matrix_.start_ = A.indptr; L.a_matrix_.index_ = A.indices; L.a_matrix_.value_ = A.data
        h.passModel(L); self.h = h; self.hs = highspy; self.last = None; self.exact = None

    def solve(self, idx):
        """(the equality rows' duals, the inequality rows' duals) of max z_idx, or None."""
        if self.last is not None:
            self.h.changeColsCost(1, np.array([self.last], dtype=np.int32), np.array([0.0]))
        self.h.changeColsCost(1, np.array([idx], dtype=np.int32), np.array([-1.0])); self.last = idx
        self.h.run()
        if self.h.getModelStatus() != self.hs.HighsModelStatus.kOptimal:
            return None
        rd = np.array(self.h.getSolution().row_dual)
        return rd[self.nu:], rd[:self.nu]

    def verified_max(self, idx, local=None):
        """max of variable idx over the program, checked exactly by weak duality: for any lambda
        and mu >= 0, phi'z <= mu'b_ub + sum_i |d_i| hi_i with d = phi - A_eq'lambda - A_ub'mu
        (b_eq = 0, the variable boxes symmetric). The true constraint set is symmetric (the
        CUSUM ellipsoid, the boxes, homogeneous equations), so this also bounds |variable|.
        local = (hi at the hypothesis, hi at each hypothesis component raised, the raises): also
        the same dual bound in binary64 and its slopes in the hypothesis (the boxes hi are affine
        in it while the window's slope box stays), for the search's proposals only."""
        got = self.solve(idx)
        if got is None:
            return None
        eqm, ubm = got; Aeq, Aub, bub, hi, nv = self.Aeq, self.Aub, self.bub, self.hi, self.nv
        lam = [Q(float(v)) for v in -eqm]
        mu = [Q(max(float(v), 0.0)) for v in -ubm] if Aub is not None else []
        if self.exact is None:
            self.exact = [(M.row, M.col, [Q(float(v)) for v in M.data]) for M in ((Aeq.tocoo(),)+((Aub.tocoo(),) if Aub is not None else ()))]
        d = [Q(0)]*nv; d[idx] = Q(1)
        for (rows, cols, vals), w in zip(self.exact, (lam, mu)):
            for r, c, v in zip(rows, cols, vals):
                if w[r]:
                    d[c] -= v*w[r]
        value = sum((u*b for u, b in zip(mu, bub) if u), Q(0))+sum((abs(x)*h for x, h in zip(d, hi) if x), Q(0))
        if local is None:
            return value
        h0, hj, steps = local; phi = np.zeros(nv); phi[idx] = 1.0
        lf = -eqm; mf = np.maximum(-ubm, 0.0) if Aub is not None else None
        ad = np.abs(phi-Aeq.T @ lf-(Aub.T @ mf if Aub is not None else 0.0))
        at = (float(mf @ self.bf) if Aub is not None else 0.0)+float(ad @ h0)
        return value, at, np.array([float(ad @ (h-h0))/st for h, st in zip(hj, steps)])


class Workers:
    """Worker processes that stay for every check (fork): each window start always goes to the
    same worker, which keeps its enclosures (Radius.enclosures). A check sends each worker its
    tasks and the state they read (the hypotheses, local, the drift)."""

    def __init__(self, n):
        import multiprocessing as mp
        ctx = mp.get_context('fork'); self.conns, self.procs = [], []
        for _ in range(n):
            a, b = ctx.Pipe(); p = ctx.Process(target=_serve, args=(b,), daemon=True); p.start(); b.close()
            self.conns.append(a); self.procs.append(p)

    def run(self, groups, state):
        for c, g in zip(self.conns, groups):
            c.send((state, g))
        replies = [c.recv() for c in self.conns]                  # every reply read, so no pipe holds an old one
        failed = [r for r in replies if isinstance(r, str)]
        if failed:
            raise RuntimeError('radius worker failed:\n'+failed[0])
        out = {}
        for r in replies:
            out.update(r)
        return out

    def close(self):
        for c, p in zip(self.conns, self.procs):
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
            p.join(timeout=5)


def _serve(conn):
    global _HYP, _LOCAL
    import traceback
    while True:
        msg = conn.recv()
        if msg is None:
            return
        (hyp, local, drift), tasks = msg
        try:
            if drift is not None and _R.b != drift:
                _R.set_drift(drift)
            _HYP = hyp; _LOCAL = local
            conn.send({j: _task(t) for j, t in tasks})
        except Exception:
            conn.send(traceback.format_exc())


_R = None; _HYP = None; _LOCAL = False


def _task(task):
    """One window task: a start window's bounds, or a cell's bounds per window length (and, with
    _LOCAL, each error component's affine bounds (value at the hypothesis, slopes))."""
    kind, x, F, residuals = task; R = _R; RE = _HYP[F]
    if kind == 'start':
        s = R.start; X0 = [arb_exact(v) for v in s]
        w = R.window(X0, F, RE, e0=[Q(R.eps)]*R.n, Ns=[x], residuals=residuals, local=_LOCAL, key=('start', x), start=True)
        if not _LOCAL:
            return w.get(x)
        v, aff = w
        return (v[x], aff[x]) if x in v else None
    X0 = [arb_exact(x[0]).union(arb_exact(x[1])), arb_exact(x[2]).union(arb_exact(x[3]))]
    w = R.window(X0, F, RE, residuals=residuals, local=_LOCAL, key=('cell', x))
    v, aff = w if _LOCAL else (w, None)
    if not v:
        return None
    return (v, aff) if _LOCAL else v                         # per window length (combined in combine)


def _box_task(task):
    """One window start's bound on |x_k - Phi(xh_{k-1}, u_{k-1})|: sum_j |A_ij| R_j + mu_i over one hold."""
    kind, x, RE = task; R = _R
    X0 = [arb_exact(v) for v in R.start] if kind == 'start' else [arb_exact(x[0]).union(arb_exact(x[1])), arb_exact(x[2]).union(arb_exact(x[3]))]
    try:
        Y, _ = R.hold_enclosure(X0); A = R.slope_box(Y, [float(v) for v in RE]); mu = R.mu_bound(Y)
    except ValueError:
        return None
    mag = [[max(abs(Q(bounds(A[i][j])[0])), abs(Q(bounds(A[i][j])[1]))) for j in range(R.n)] for i in range(R.n)]
    return [sum(mag[i][j]*RE[j] for j in range(R.n))+mu[i] for i in range(R.n)]


def Path_root():
    from clarity.paths import ROOT
    return ROOT


def sqrt_clamped(a):
    """sqrt(max(a, 0)) over an interval: the runtime's square root of a clamped argument."""
    if float(a.upper()) <= 0:
        return arb(0)
    if float(a.lower()) >= 0:
        return a.sqrt()
    return arb(0).union(arb(a.upper()).sqrt())


def slope_value(form, X, E, exact):
    """(value over X, value over E, slopes): f(x) - f(xh) = sum_k S_k (x_k - xh_k) for every x in
    X (true states) and xh in E (estimated states, square-root arguments clamped at 0 as the runtime
    does), by slope arithmetic over the form: products by the rule S(uw) = S(u) w(E) + u(X) S(w),
    calls by S(g(a)) = S_g(a(X), a(E)) S(a) with S_sqrt = 1/(sqrt(A) + sqrt(B)) and S_exp = exp(A u B)."""
    vx, ve, sl = arb(0), arb(0), {}
    items = sorted(dict(form).items(), key=repr) if isinstance(form, dict) else form
    for monomial, c in items:
        coef = arb_exact(c) if exact else arb(float(c))
        tx, te, ts = coef, coef, {}
        for atom, k in monomial:
            if atom[0] == 'var':
                key = atom[1]
                if key not in E:          # the held input: the same for the plant and the predictor
                    ax = ae = X[key]; as_ = {}
                else:
                    ax, ae = X[key], E[key]; as_ = {key: arb(1)}
            elif atom[0] == 'const':
                ax = ae = arb.pi(); as_ = {}
            else:
                inner = dict(atom[2]) if exact else float_form(atom[2])
                bx, be, bs = slope_value(inner, X, E, exact)
                if atom[1] == 'sqrt':
                    ae = sqrt_clamped(be); ax = bx.sqrt(); g = 1/(ax+ae)
                else:
                    ax, ae = bx.exp(), be.exp(); g = bx.union(be).exp()
                as_ = {v: g*w for v, w in bs.items()}
            # the power: x^k - xh^k = P (x - xh)
            if k == 1:
                px, pe, P = ax, ae, arb(1)
            elif k > 1:
                px, pe = ax**k, ae**k; P = sum((ax**i*ae**(k-1-i) for i in range(k)), arb(0))
            else:
                px, pe = ax**k, ae**k; P = arb(k)*(ax.union(ae)**(k-1))
            ps = {v: P*w for v, w in as_.items()}
            # product rule with the running term
            new_s = {v: w*pe for v, w in ts.items()}
            for v, w in ps.items():
                new_s[v] = new_s.get(v, arb(0))+tx*w
            tx, te, ts = tx*px, te*pe, new_s
        vx, ve = vx+tx, ve+te
        for v, w in ts.items():
            sl[v] = sl.get(v, arb(0))+w
    return vx, ve, sl


def mismatch(form, vals):
    """A bound on |f_exact - f_binary64| over the box: the same form with exact and with binary64
    coefficients (at every level of nesting), bounded term by term from the coefficient
    differences, never by subtracting two independent enclosures."""
    total = arb(0)
    for monomial, c in sorted(dict(form).items(), key=repr):
        c = Fraction(c); cf = float(c)
        dc = abs(arb_exact(c)-arb_exact(Fraction(cf)))
        exact_vals, float_vals, deltas = [], [], []
        for atom, k in monomial:
            if atom[0] == 'var':
                a = vals[atom[1]]; af = a; da = arb(0)
            elif atom[0] == 'const':
                a = arb.pi(); af = arb(math.pi); da = abs(a-af)
            else:
                arg = dict(atom[2]); ae = eval_form(arg, vals, True); afv = eval_form(float_form(atom[2]), vals, False)
                dg = mismatch(arg, vals); w = ae.union(afv)
                if atom[1] == 'exp':
                    a, af, slope = ae.exp(), afv.exp(), w.exp()
                else:
                    a, af, slope = ae.sqrt(), afv.sqrt(), 1/(2*w.sqrt())
                da = abs(slope)*dg
            # |a^k - af^k| <= |k| max(|a|, |af|)^(k-1) |a - af|
            mag = abs_ball(a.union(af))
            exact_vals.append(a**k); float_vals.append(af**k)
            deltas.append(arb(abs(k))*(mag**(k-1))*da if k != 1 else da)
        # |prod a_i - prod af_i| <= sum_i prod_{j<i} |af_j| delta_i prod_{j>i} |a_j|
        mono_exact = arb(1)
        for v in exact_vals:
            mono_exact = mono_exact*v
        dm = arb(0)
        for i, d in enumerate(deltas):
            term = d
            for j, v in enumerate(float_vals[:i]):
                term = term*abs_ball(v)
            for v in exact_vals[i+1:]:
                term = term*abs_ball(v)
            dm = dm+term
        total = total+dc*abs_ball(mono_exact)+abs(arb(cf))*dm
    return total


def abs_ball(a):
    lo, hi = bounds(a); return arb(max(abs(lo), abs(hi)))


def quad(d, S):
    return sum(Q(float(d[i]))*S[i][k]*Q(float(d[k])) for i in range(len(d)) for k in range(len(d)))


def hull(balls):
    out = balls[0]
    for b in balls[1:]:
        out = out.union(b)
    return out


def sqrt_up(q):
    x = arb(int(q.numerator))/arb(int(q.denominator))
    return Q(bounds(x.sqrt())[1])


def invert(M):
    """Exact inverse of a small rational matrix (Gauss-Jordan)."""
    n = len(M); A = [list(row)+[Q(int(i == j)) for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0); A[c], A[p] = A[p], A[c]
        piv = A[c][c]; A[c] = [v/piv for v in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]; A[r] = [a-f*b for a, b in zip(A[r], A[c])]
    return [row[n:] for row in A]


def directions(m, rows):
    """Supporting-plane directions of the CUSUM ellipsoid in reading space: a circle (two
    readings) or a spherical spiral (more), the axes, and the differences of two readings of the
    same state."""
    if m == 2:
        k = np.arange(32); d = np.stack([np.cos(2*np.pi*k/32), np.sin(2*np.pi*k/32)], 1)
    else:
        n_ = 64; g = (1+5**0.5)/2; k = np.arange(n_); z = 1-2*(k+0.5)/n_; r = np.sqrt(1-z*z)
        d = np.stack([r*np.cos(2*np.pi*k/g), r*np.sin(2*np.pi*k/g), z], 1) if m == 3 else np.random.default_rng(0).normal(size=(256, m))
        d = d/np.linalg.norm(d, axis=1)[:, None]
    extra = [np.eye(m)[j]*s for j in range(m) for s in (1, -1)]
    for a in range(m):
        for b in range(a+1, m):
            if rows[a] == rows[b]:
                v = np.zeros(m); v[a], v[b] = 1, -1; extra += [v/math.sqrt(2), -v/math.sqrt(2)]
    return [list(map(float, x)) for x in np.vstack([d, extra])]


def qmin_box(W, c, box):
    """min of (x-c)'W(x-c) over a 2-D box (W positive definite), in exact rationals: 0 if the
    centre is inside, else the least over the four edges of the one-variable minimum (clamped)."""
    lo, hi = (box[0], box[2]), (box[1], box[3])
    if all(lo[i] <= c[i] <= hi[i] for i in range(2)):
        return Q(0)
    best = None
    for i in range(2):
        o = 1-i
        for xi in (lo[i], hi[i]):
            zi = xi-c[i]; t = -W[i][o]*zi/W[o][o]; t = min(max(t, lo[o]-c[o]), hi[o]-c[o])
            z = [Q(0), Q(0)]; z[i] = zi; z[o] = t
            v = sum(z[a]*W[a][b]*z[b] for a in range(2) for b in range(2))
            best = v if best is None or v < best else best
    return best


def recovery_ellipses(model, keys):
    """The shield's recovery region in state coordinates, exactly: [(centre, W, W^-1)] with
    z'Wz <= 1 (the reactor's ellipsoids over (state, coolant) projected onto the state: W^-1 is
    the state block of the full inverse)."""
    from clarity.taylor_lookup.recovery_region import load as load_region   # inputs/<model>-recovery-region.json
    q = lambda v: Q(str(v))
    out = []
    rec = load_region(model)
    if _method(model) == 'concave':
        for r in rec['ellipses']:
            W = [[q(v) for v in w] for w in r['W']]; out.append(([q(v) for v in r['x0']], W, invert(W)))
        return out
    for r in rec['ellipses']:
        full = invert([[q(v) for v in w] for w in r['W']]); Winv = [row[:2] for row in full[:2]]
        out.append(([q(r['C0']), q(r['T0'])], invert(Winv), Winv))
    return out


def union_box(ellipses, hold):
    """The recovery union's bounding box per state, exactly (an ellipse's extent is
    c_i +- sqrt((W^-1)_ii), the square root rounded up), cut at the lower SysML safety bound."""
    out = []
    for i in range(2):
        lo = min(c[i]-sqrt_up(Winv[i][i]) for c, _, Winv in ellipses)
        hi = max(c[i]+sqrt_up(Winv[i][i]) for c, _, Winv in ellipses)
        if hold[i] and hold[i][0] is not None:
            lo = max(lo, Q(hold[i][0]))
        out.append((lo, hi))
    return out


def reading_error(step, X):
    """A bound on |y - x| for y the binary64 value of the SysML quantize(x, step) =
    step*floor(x/step + 0.5) (sysml-models/simulator.py), |x| <= X, rounding to nearest (unit
    roundoff u = 2^-53): with s' = fl(step) (|s' - step| <= u step), the floor's argument is
    within eta = u(2 + u)|x|/s' + u/2 of x/s' + 1/2, so |s' k - x| <= s'(1/2 + eta), and the
    product adds u|s' k|."""
    u = Q(1, 2**53); s = Q(step); X = Q(X)
    s_hi, s_lo = s*(1+u), s*(1-u)
    eta = u*(2+u)*X/s_lo+u/2
    core = s_hi*(Q(1, 2)+eta)
    return core+u*(X+core)


def exact_value(v):
    """A SysML literal value as an exact rational (a binary64 value by its shortest repr)."""
    from fractions import Fraction as F
    return Q(str(F(repr(v)))) if isinstance(v, float) else Q(str(F(v)))


def file_hypotheses(path, names):
    return {names.index(c['forged']): c['hypothesis'] for c in json.loads(open(path).read())['cases']}


def file_honest(path):
    """(the honest hypothesis, the drift) of a radius file."""
    d = json.loads(open(path).read()); return d['honest']['hypothesis'], d['drift']


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=__import__('clarity.methods', fromlist=['nonlinear_models']).nonlinear_models(), required=True)
    p.add_argument('action', choices=('write', 'check'))
    p.add_argument('path', type=str)
    p.add_argument('--workers', type=int, help='worker processes (default: CLARITY_WORKERS, 1)')
    a = p.parse_args(); R = Radius(a.model, a.workers)
    if a.action == 'write':
        r = R.compute(); json.dump(r, open(a.path, 'w'), indent=1)
        print(json.dumps({k: v for k, v in r.items() if k != 'search'}), flush=True)
        if not r['closed']:
            raise SystemExit('radius not closed')
    else:
        print(json.dumps(R.certify(file_hypotheses(a.path, R.names), *file_honest(a.path))), flush=True)
