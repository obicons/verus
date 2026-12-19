"""Upper bound on every hidden attack on the coupled tanks, for any controller (2026-11-29): the shield and
the EKF alone, as shield_bound.py for the linear models.

Pieces:
  plant      the SysML rates exactly (EKFModel.exact_forms, interval arithmetic: python-flint arb). The tanks are a
             cooperative (monotone) system: d(rate1)/d(level2) = 0, d(rate2)/d(level1) > 0, d(rates)/d(pump) >= 0,
             so the flow preserves the order (Kamke; Hirsch & Smith) and the image of a cell [lo, hi] under any
             input in [ulo, uhi] lies between the flows from (lo, ulo) and (hi, uhi), at every time of the hold
             (mixed-monotone reachability: Coogan & Arcak, HSCC 2015). Each corner flow is enclosed by substeps
             with a Picard a-priori box (as ekf_radius.Radius.hold_enclosure), levels kept >= 0 (the nonnegative
             orthant is invariant: rate1 >= 0 and rate2 >= 0 at a zero level). No linearization: valid near empty.
  KF error   the reading at decision k measures x_{k-1}; the box is centred at c_k = Phi(xh_{k-1}, u_{k-1}) with the
             half-widths R_box = |A| R + |mu| (ekf_radius.box_radius over the window-start cells and the start), where
             |x_{k-1} - xh_{k-1}| <= R, the attacked radius. So |x_k - c_k| <= eh (R_box of that radius: the certified
             one, or a forged reading's own, --eh) and a cell's centres lie in [lo - eh, hi + eh]: split into pieces
             under 1.8 R_box, each with a core box K = [p_hi - R_box, p_lo + R_box].
  shield     CheckedSelector / FirstOrderDevice._decide_native: the admitted inputs for a box are the table's
             interval for it within one of the recovery pieces of every recovery cell the box touches. Both parts
             are monotone in the box (a larger box: a smaller table interval (affine rows, exact corner
             evaluation), more cells, fewer pieces), so a centre's admitted inputs lie in its piece's core
             admission; plus the table's row-evaluation margin. A box leaving the table or recovery domain is
             refused (the episode ends).
  usage      tanks_protection.usage: max over the tanks of max(level - low, high - level)/(high - low), over the
             whole hold (the corner flows' substep boxes).
Usage: python tanks_bound.py {flow,shield,closure} [options]"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths
_sys.path.insert(0, str(_Path(__file__).resolve().parent)); _sys.path.insert(0, str(casebpaths.CASE_B/'certificate'))
import argparse, json, math, os, time
import numpy as np
from flint import arb, ctx

ctx.prec = 128
U = 2.0**-53


def iv(lo, hi): return arb(lo).union(arb(hi))
def lo_of(a): return math.nextafter(float(a.lower()), -math.inf)
def hi_of(a): return math.nextafter(float(a.upper()), math.inf)


class Tanks:
    def __init__(self, radius_file, substeps=40):
        from clarity.verification.ekf_runtime import EKFBundle, CheckedSelector
        from clarity.verification.ekf_radius import eval_form, arb_exact
        from clarity.initialization.sysml_teacher import derivative
        from clarity.prepared_devices.models import DeviceModel
        self.bundle = EKFBundle('tanks', radius_file); self.E = self.bundle.filter
        if self.bundle.delay != 1: raise NotImplementedError('tanks_bound: the one-hold reading delay')
        self.R = np.asarray(self.bundle.box_radius, float)   # the shield box: centre Phi(xh_{k-1}, u_{k-1}) -+ R_box (ekf_runtime)
        self.eh = self.R.copy()           # the centre error |x_k - centre|: R_box of the attacked radius (default: the certified one;
                                          # --eh: a forged reading's own, tanks_radius.py's box_radius)
        self.eval_form, self.arb_exact = eval_form, arb_exact
        self.sel = CheckedSelector(self.bundle, None); self.shield = self.sel.shield; self.table = self.shield.prediction
        self.recov = self.shield._tanks_recovery()
        self.forms = self.E.exact_forms; self.keys = self.E.keys; self.inp = self.E.input
        self.jforms = [[derivative(f, k) for k in self.keys] for f in self.forms]
        self.h = self.arb_exact(self.E.h_exact); self.N = substeps; self.tau = self.h/substeps
        m = DeviceModel('tanks'); a, b, c, d = map(float, m.bounds); self.lim = ((a, b), (c, d)); self.ubounds = tuple(map(float, m.action_bounds))
        # monotone (cooperative) structure, exactly from the forms: every off-diagonal Jacobian entry and every input
        # derivative is a sum of monomials with a nonnegative coefficient and nonnegative factors (pi, square roots and
        # their powers: >= 0 on the domain levels >= 0), so >= 0 wherever defined
        self.model = m
        from clarity.initialization.sysml_teacher import derivative as _d
        def nonneg(form):
            for mono, c in dict(form).items():
                if c < 0: return False
                for atom, k in mono:
                    if atom[0] == 'const' and atom[1] == 'pi': continue
                    if atom[0] == 'call' and atom[1] == 'sqrt': continue
                    if atom[0] == 'var' and k % 2 == 0: continue
                    return False
            return True
        offd = [self.jforms[i][j] for i in range(2) for j in range(2) if i != j]; du = [_d(f, self.inp) for f in self.forms]
        if not all(nonneg(f) for f in offd+du): raise ValueError('the tanks rates are not cooperative')
        self.cooperative = True
        # domains: the table's and the recovery pieces' (a box outside either is refused)
        te = [np.asarray(self.table.spec_edges[j], float) for j in range(2)] if hasattr(self.table, 'spec_edges') else None
        b_ = open(self.table.directory/(self.table.name+'.bin'), 'rb').read(); hh = np.frombuffer(b_[:72], np.uint64)
        n, flags = int(hh[1]), int(hh[2]); nf = flags & 255; ne = [int(v) for v in hh[6:9]]; off = 72; edges = []
        for j in range(3): edges.append(np.frombuffer(b_[off:off+8*ne[j]], float).copy()); off += 8*ne[j]
        cells, fun, count = int(hh[3]), int(hh[4]), int(hh[5]); off += 8*(cells+1)+4*count
        rows = np.frombuffer(b_[off:off+8*fun*(nf+2)], float).reshape(fun, nf+2)
        if n != 2 or nf != 2 or bool(flags & 256): raise NotImplementedError('tanks table layout: affine rows expected')
        self.tab_lo = np.array([edges[0][0], edges[1][0]]); self.tab_hi = np.array([edges[0][-1], edges[1][-1]])
        self.rec_lo = np.array([self.recov.edges[0][0], self.recov.edges[1][0]]); self.rec_hi = np.array([self.recov.edges[0][-1], self.recov.edges[1][-1]])
        self.dom_lo = np.maximum(self.tab_lo, self.rec_lo); self.dom_hi = np.minimum(self.tab_hi, self.rec_hi)
        xm = np.maximum(np.abs(self.tab_lo), np.abs(self.tab_hi))
        mag = np.abs(rows[:, 1])+np.abs(rows[:, 2:4])@xm
        self.table_margin = float(2*(4*U/(1-4*U))*mag.max()*(1+1e-6))
        import table_query as TQ; self.tfile = TQ.TableFile(self.table.directory/(self.table.name+'.bin'))
        # the clamp at level 0 in the Picard enclosures: the exact rate of a level at 0 is >= 0 for all other levels
        # >= 0 and all inputs (the face of the nonnegative orthant is not left; Nagumo), checked exactly on the forms:
        # the monomials with the level itself or sqrt(c level) vanish; every other is >= 0 (coefficient >= 0; factors
        # pi, square roots, even powers, the other level, the input with its lower bound >= 0)
        def vanishes(mono, key):
            for atom, k in mono:
                if atom[0] == 'var' and atom[1] == key: return True
                if atom[0] == 'call' and atom[1] == 'sqrt':
                    arg = dict(atom[2])                   # sqrt of the form {monomial: coefficient}
                    if len(arg) == 1 and list(arg)[0] == ((('var', key), 1),): return True
            return False
        for i in range(2):
            for mono, c in dict(self.forms[i]).items():
                if vanishes(mono, self.keys[i]): continue
                ok = c >= 0 and all((a[0] == 'const' and a[1] == 'pi') or (a[0] == 'call' and a[1] == 'sqrt') or
                                    (a[0] == 'var' and (k % 2 == 0 or a[1] in self.keys or (a[1] == self.inp and self.ubounds[0] >= 0))) for a, k in mono)
                if not ok: raise ValueError(f'level {i} can leave 0: monomial {mono}')
        self.info = dict(R=self.R.tolist(), table_domain=[self.tab_lo.tolist(), self.tab_hi.tolist()], recovery_domain=[self.rec_lo.tolist(), self.rec_hi.tolist()],
                         table_margin=self.table_margin, input=self.ubounds, limits=self.lim, substeps=substeps)

    # -- the exact flow --------------------------------------------------------------------------------------------
    def rates(self, Y, u):
        vals = dict(zip(self.keys, Y)); vals[self.inp] = u
        return [self.eval_form(f, vals, True) for f in self.forms]

    def check_cooperative(self, box, ubox):
        """Off-diagonal Jacobian entries >= 0 and input derivatives >= 0 over the box (exact interval forms)."""
        Y = [iv(*box[0]), iv(*box[1])]; u = iv(*ubox); vals = dict(zip(self.keys, Y)); vals[self.inp] = u
        from clarity.initialization.sysml_teacher import derivative
        J = [[self.eval_form(g, vals, True) for g in row] for row in self.jforms]
        du = [self.eval_form(derivative(f, self.inp), vals, True) for f in self.forms]
        return all(J[i][j].lower() >= 0 for i in range(2) for j in range(2) if i != j) and all(d.lower() >= 0 for d in du)

    def flow(self, x0, u):
        """The exact flow over one hold from the point x0 under the input u (floats): (end enclosure, hold box)."""
        X = [arb(float(v)) for v in x0]; ua = arb(float(u)); tau = self.tau
        hlo = [float(v) for v in x0]; hhi = [float(v) for v in x0]
        zero = arb(0)
        for _ in range(self.N):
            Y = list(X)
            for _k in range(60):          # Picard: Y contains x(s), s in [0, tau], if X + [0, tau] f(Y) is inside Y
                f = self.rates(Y, ua)
                reach = [x+iv(0, 1)*tau*r for x, r in zip(X, f)]
                reach = [r if r.lower() >= 0 else iv(0, hi_of(r)) for r in reach]       # levels stay >= 0
                if all(y.contains(r) for y, r in zip(Y, reach)): break
                Y = [iv(min(lo_of(y), lo_of(r))-1e-12-0.25*max(0., lo_of(x)-lo_of(r)), max(hi_of(y), hi_of(r))+1e-12+0.25*max(0., hi_of(r)-hi_of(x))) for x, y, r in zip(X, Y, reach)]
                Y = [y if y.lower() >= 0 else iv(0, hi_of(y)) for y in Y]
            else: raise ValueError('no Picard enclosure')
            f = self.rates(Y, ua); X = [x+tau*r for x, r in zip(X, f)]
            X = [x if x.lower() >= 0 else iv(0, hi_of(x)) for x in X]
            for k in range(2): hlo[k] = min(hlo[k], lo_of(Y[k])); hhi[k] = max(hhi[k], hi_of(Y[k]))
        return [(lo_of(x), hi_of(x)) for x in X], (hlo, hhi)

    # -- the shield --------------------------------------------------------------------------------------------------
    def admitted_core(self, Klo, Khi):
        """The admitted inputs for every box containing the core box [Klo, Khi] (its own admission: the table interval
        within the recovery pieces), as a hull (lo, hi), or None (refused for every such box), or 'any' (outside)."""
        from clarity.taylor_lookup.lookup import NoPrediction
        if (Klo < self.dom_lo).any() or (Khi > self.dom_hi).any(): return 'any'
        box = (float(Klo[0]), float(Khi[0]), float(Klo[1]), float(Khi[1])); mid = ((box[0]+box[1])/2, (box[2]+box[3])/2)
        try: lo, hi = self.table.interval(mid, state_box=box)
        except NoPrediction:                                  # refused at the core: trusted only beyond the margin
            r_ = self.tfile.robust(box, self.table_margin)
            if r_ == 'empty': return None
            if r_ == 'any': return 'any'
            lo, hi = r_[0]+self.table_margin, r_[1]-self.table_margin
        except ValueError: return 'any'
        lo -= self.table_margin; hi += self.table_margin
        got = [(max(lo, a), min(hi, b)) for a, b in self.recov.admitted(mid, box) if max(lo, a) <= min(hi, b)]
        if not got: return None
        return min(g[0] for g in got), max(g[1] for g in got)

    def cell_inputs(self, lo, hi):
        """The executed inputs over every centre of the cell [lo, hi] of true states: centres in [lo - R, hi + R]
        (rounded outward), the admissible ones (box inside the domain); pieces under 1.8 R; (ulo, uhi) or None."""
        R = self.R; eh = self.eh; m_ = lambda v: 4*U*(np.abs(v)+R)        # R: the shield box (runtime); eh: the centre error
        c_lo = np.asarray(lo)-eh; c_lo = c_lo-m_(c_lo); c_hi = np.asarray(hi)+eh; c_hi = c_hi+m_(c_hi)
        c_lo = np.maximum(c_lo, self.dom_lo+R-m_(self.dom_lo)); c_hi = np.minimum(c_hi, self.dom_hi-R+m_(self.dom_hi))
        if (c_lo > c_hi).any(): return None, 'refused'
        w = c_hi-c_lo; k = np.maximum(np.ceil(w/(1.8*R)).astype(int), 1)
        ulo, uhi, anyflag = math.inf, -math.inf, False
        for i in range(k[0]):
            for j in range(k[1]):
                cb = np.array([i, j]); plo = c_lo+w*cb/k; phi = c_lo+w*(cb+1)/k
                plo = plo-4*U*(np.abs(plo)+w); phi = phi+4*U*(np.abs(phi)+w)
                Klo, Khi = phi-R+m_(phi), plo+R-m_(plo)
                if (Klo > Khi).any(): anyflag = True; continue
                a = self.admitted_core(Klo, Khi)
                if a is None: continue
                if a == 'any': anyflag = True; continue
                ulo, uhi = min(ulo, a[0]), max(uhi, a[1])
        if anyflag: ulo, uhi = self.ubounds
        ulo, uhi = max(ulo, self.ubounds[0]), min(uhi, self.ubounds[1])
        if ulo > uhi: return None, 'refused'
        return (ulo, uhi), 'split' if (k > 1).any() else 'core'

    def usage(self, hlo, hhi):
        return max((max(hhi[k]-l, h-hlo[k])/(h-l))*(1+4*U) for k, (l, h) in enumerate(self.lim))

    def usage_upper(self, hhi):
        """The overflow part: level over the upper limit (the lower limit 0 cannot be crossed: rate >= 0 at a zero level)."""
        return max((hhi[k]-l)/(h-l)*(1+4*U) for k, (l, h) in enumerate(self.lim))

    def step(self, L, Hh):
        """Cells [L, Hh]: successor boxes, has-successor, usage (shield_bound.closure's interface)."""
        B = len(L); slo = np.zeros((B, 2)); shi = np.zeros((B, 2)); has = np.zeros(B, bool); use = np.zeros(B); st = dict(refused=0, split=0)
        for q in range(B):
            u, tag = self.cell_inputs(L[q], Hh[q])
            if u is None: st['refused'] += 1; continue
            if tag == 'split': st['split'] += 1
            (e0, b0), (e1, b1) = self.flow(L[q], u[0]), self.flow(Hh[q], u[1])
            slo[q] = [e0[0][0], e0[1][0]]; shi[q] = [e1[0][1], e1[1][1]]; has[q] = True
            hl_ = [min(b0[0][k], e0[k][0]) for k in range(2)]; hh_ = [max(b1[1][k], e1[k][1]) for k in range(2)]
            use[q] = self.usage_upper(hh_) if os.environ.get('TB_USAGE') == 'upper' else self.usage(hl_, hh_)
        return slo, shi, has, use, st


def main():
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['flow', 'shield', 'closure'])
    p.add_argument('--radius', required=True, help='the radius stage\'s envelope.json'); p.add_argument('--samples', type=int, default=200)
    p.add_argument('--seed', type=int, default=1); p.add_argument('--size', type=float, nargs=2, default=[0.5, 0.5]); p.add_argument('--procs', type=int, default=os.cpu_count())
    p.add_argument('--substeps', type=int, default=40); p.add_argument('--save'); p.add_argument('--check-episodes', type=int, default=0)
    p.add_argument('--eh', type=float, nargs=2, help='centre error bound (one forged reading: its radius)'); p.add_argument('--forged', type=int, help='coverage: attack only this reading')
    a = p.parse_args(); T = Tanks(a.radius, a.substeps)
    if a.eh: T.eh = np.array(a.eh, float); T.info['eh'] = list(a.eh)
    print(json.dumps(dict(setup=T.info)), flush=True)
    rng = np.random.default_rng(a.seed)
    if a.cmd == 'flow':      # the validated corner flows contain the runtime plant step, and monotonicity holds on samples
        worst_w = 0.; bad = 0; badm = 0
        for _ in range(a.samples):
            lo = rng.uniform([0.5, 0.5], [24., 24.]); hi = lo+rng.uniform(0.01, 0.5, 2); ul = rng.uniform(0, 11.5); uh = ul+rng.uniform(0, 0.5)
            (e0, _), (e1, _) = T.flow(lo, ul), T.flow(hi, uh)
            worst_w = max(worst_w, max(e0[k][1]-e0[k][0] for k in range(2)))
            for _s in range(20):
                x = rng.uniform(lo, hi); u = rng.uniform(ul, uh); y = T.E.u.step(tuple(map(float, x)), float(u))
                ins = all(e0[k][0]-1e-9 <= y[k] <= e1[k][1]+1e-9 for k in range(2)); bad += int(not ins)
            # the point flow itself: the runtime's RK4 step from lo with ul inside the enclosure (to its own error)
            y0 = T.E.u.step(tuple(map(float, lo)), float(ul)); badm += int(not all(e0[k][0]-1e-9 <= y0[k] <= e0[k][1]+1e-9 for k in range(2)))
        print(json.dumps(dict(flow_test=dict(samples=a.samples, point_enclosure_width=worst_w, cell_violations=bad, point_violations=badm))), flush=True)
        return
    if a.cmd == 'shield':    # a centre's admitted inputs (the runtime's own decision) lie in our hull for its piece
        bad = tot = ref = 0
        for _ in range(a.samples):
            lo = rng.uniform([1., 1.], [23., 23.]); hi = lo+rng.uniform(0.05, 0.5, 2)
            u, tag = T.cell_inputs(lo, hi)
            for _s in range(20):
                x = rng.uniform(lo, hi); c = x+rng.uniform(-T.R, T.R); box = T.sel.box(tuple(c)); mid = tuple((box[2*i]+box[2*i+1])/2 for i in range(2))
                out = [0.0]*5; rc = T.shield._decide_native(box, mid, float(rng.uniform(*T.ubounds)), False, out)
                if rc: ref += 1; continue
                tot += 1
                if u is None or not (u[0]-1e-12 <= out[1] and out[2] <= u[1]+1e-12): bad += 1
        print(json.dumps(dict(shield_test=dict(admitted=tot, refused=ref, violations=bad))), flush=True)
        return
    # closure from the start after the reset hold (the declared start, the declared initial input for one hold)
    import shield_bound as SBm
    x0 = [float(T.E.u.initial(k)) for k in T.keys]; u0 = float(T.E.u.initial(T.E.u.executed_input_key))
    (e, (blo, bhi)) = T.flow(x0, u0); U_start = T.usage(blo, bhi)
    seeds = [(np.array([e[0][0], e[1][0]]), np.array([e[0][1], e[1][1]]))]
    from tanks_radius import closure_grid
    d = np.array(a.size); lo, hi = closure_grid('tanks', d)
    print(json.dumps(dict(start=x0, start_input=u0, seed=[s.tolist() for s in seeds[0]], U_startup=U_start)), flush=True)
    U, ok, Vm = SBm.closure(T, d, lo, hi, seeds, a.procs, lambda r: print(json.dumps(r), flush=True))
    print(json.dumps(dict(result=dict(invariant=ok, U=max(U, U_start), U_decisions=U, U_startup=U_start, cells=int(Vm.sum()), size=d.tolist()))), flush=True)
    if a.save: np.save(a.save, np.flatnonzero(Vm.ravel()))
    if a.check_episodes:     # the real EKF runtime: random hidden attacks on each forged reading, random proposals; every true state in a reached cell
        from clarity.verification.ekf_runtime import SourceModelIO, ProtectedExecution, Rejected
        E = T.E; Sinv = np.asarray(T.bundle.Sinv, float); b_ = T.bundle.drift; tau = T.bundle.threshold
        out_ = tot = 0; outcomes = {}; peak = 0.
        for ep in range(a.check_episodes):
            j = ep % 2 if a.forged is None else a.forged; o = 1-j; mode = ep % 3
            io = SourceModelIO(T.bundle); pe = ProtectedExecution(T.bundle, io, controller=lambda v, ow: float(rng.uniform(*T.ubounds)) if mode else float(T.ubounds[1]*(ep % 2)))
            pe.initialize()
            def attack(values, epoch, owner, j=j, o=o):
                pe_ = owner.io.packet.epoch      # the reading measures the state at the packet's epoch (one hold old)
                pred = np.array(owner.estimate, float) if pe_ == 0 else owner.filter.predict(owner.estimate, owner.io.input_at(pe_-1))
                hp_ = E.H@pred; y = list(map(float, values))
                ro = y[o]-hp_[o]; c = tau-float(owner.cusum)+b_
                h2 = (c-ro*ro*(Sinv[o, o]-Sinv[j, o]**2/Sinv[j, j]))/Sinv[j, j]
                if h2 <= 0: return tuple(y)
                mid = hp_[j]-Sinv[j, o]*ro/Sinv[j, j]; y[j] = float(mid+rng.uniform(-1, 1)*math.sqrt(h2)*(1-1e-6)); return tuple(y)
            for k in range(T.bundle.horizon-1):
                x = np.array(io.audit_state(), float); I = np.floor((x-lo)/d).astype(int); tot += 1
                inside = bool(((I >= 0) & (I < np.array(Vm.shape))).all() and Vm[tuple(I)]); out_ += int(not inside)
                peak = max(peak, max(x[0], x[1])/T.lim[0][1])
                try: pe.step(attack=attack)
                except Rejected as e: outcomes[str(e)[:30]] = outcomes.get(str(e)[:30], 0)+1; break
            else: outcomes['deadline'] = outcomes.get('deadline', 0)+1
        print(json.dumps(dict(cover_test=dict(episodes=a.check_episodes, states=tot, outside=out_, sampled_upper_peak=peak, outcomes=outcomes))), flush=True)


if __name__ == '__main__':
    main()
