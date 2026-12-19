"""Upper bound on every hidden attack on the exothermic reactor, for any controller (2026-11-29): the shield and
the EKF alone, as tanks_bound.py for the tanks.

Pieces:
  state      a cell over (concentration, temperature, held coolant): the coolant's slew limit makes the admitted
             coolants depend on the previous one.
  plant      the SysML balances exactly (EKFModel.exact_forms, python-flint arb). The reactor is not monotone (the
             Arrhenius term couples the states with opposite signs), so a cell's image is enclosed directly: the
             cell box and the coolant interval through substeps, each with a Picard a-priori box (as
             ekf_radius.Radius.hold_enclosure); concentration kept >= 0 (its rate is > 0 at zero concentration).
  KF error   the reading at decision k measures x_{k-1}; the box is centred at c_k = Phi(xh_{k-1}, u_{k-1}) with the
             half-widths R_box (ekf_radius.box_radius), and |x_k - c_k| <= eh, R_box of the attacked radius (a forged
             reading's own: tanks_radius.py --model reactor); centres split into pieces under 1.8 R_box, each with a
             core box.
  shield     CheckedSelector.admitted / FirstOrderReactor.pieces: the table's interval for the box (its
             concentration clamped at 0) within the slew window of the previous coolant, inside one of the recovery
             pieces of every recovery cell the box touches that meets the reaction-invariant band; the band is driven by
             the readings, so any band: the union of the touched cells' pieces. Monotone in the box (affine and bilinear rows: exact
             corner evaluation; more cells, fewer pieces) and in the window (a cell's previous coolants: the
             union of their windows); plus the table's row-evaluation margin.
  usage      reactor_protection.usage: the concentration or the temperature beyond its SysML operating range.
Usage: python reactor_bound.py {flow,shield,closure} [options]"""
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


class Reactor:
    def __init__(self, radius_file, substeps=60):
        from clarity.verification.ekf_runtime import EKFBundle, CheckedSelector
        from clarity.verification.ekf_radius import eval_form, arb_exact
        from clarity.initialization.sysml_teacher import facts
        self.bundle = EKFBundle('reactor', radius_file); self.E = self.bundle.filter
        if self.bundle.delay != 1: raise NotImplementedError('reactor_bound: the one-hold reading delay')
        self.R = np.asarray(self.bundle.box_radius, float)   # the shield box: centre Phi(xh_{k-1}, u_{k-1}) -+ R_box (ekf_runtime)
        self.eh = self.R.copy()           # the centre error |x_k - centre|: R_box of the attacked radius (--eh: a forged reading's own)
        self.true_cell = False            # --true-cell: the admitted coolant lies in a piece of a recovery cell holding the true state
        self.eval_form, self.arb_exact = eval_form, arb_exact
        self.sel = CheckedSelector(self.bundle, None); self.shield = self.sel.shield; self.table = self.shield.prediction; self.recov = self.shield.recovery
        self.forms = self.E.exact_forms; self.keys = self.E.keys; self.inp = self.E.input
        self.h = self.arb_exact(self.E.h_exact); self.N = substeps; self.tau = self.h/substeps
        f = facts('reactor'); ib = f['input_bounds']; self.ulo_, self.uhi_, self.slew = float(ib['low']), float(ib['high']), float(ib['slew'])
        hb = f['hold_bounds']; self.lim = [tuple(map(float, hb[k])) for k in self.keys]
        b_ = open(self.table.directory/(self.table.name+'.bin'), 'rb').read(); hh = np.frombuffer(b_[:72], np.uint64)
        n, flags = int(hh[1]), int(hh[2]); nf = flags & 255; ne = [int(v) for v in hh[6:9]]; off = 72; edges = []
        for j in range(3): edges.append(np.frombuffer(b_[off:off+8*ne[j]], float).copy()); off += 8*ne[j]
        cells, fun, count = int(hh[3]), int(hh[4]), int(hh[5]); off += 8*(cells+1)+4*count
        rows = np.frombuffer(b_[off:off+8*fun*(nf+2)], float).reshape(fun, nf+2)
        if n != 2 or nf != 3 or bool(flags & 256): raise NotImplementedError('reactor table layout: rows in x0, x1, x0 x1 expected')
        self.tab_lo = np.array([edges[0][0], edges[1][0]]); self.tab_hi = np.array([edges[0][-1], edges[1][-1]])
        self.rec_lo = np.array([self.recov.edges[0][0], self.recov.edges[1][0]]); self.rec_hi = np.array([self.recov.edges[0][-1], self.recov.edges[1][-1]])
        self.dom_lo = np.maximum(self.tab_lo, self.rec_lo); self.dom_hi = np.minimum(self.tab_hi, self.rec_hi)
        xm = np.maximum(np.abs(self.tab_lo), np.abs(self.tab_hi)); feat = np.array([xm[0], xm[1], xm[0]*xm[1]])
        mag = np.abs(rows[:, 1])+np.abs(rows[:, 2:5])@feat
        self.table_margin = float(2*(5*U/(1-5*U))*mag.max()*(1+1e-6)+4*U*feat.max())
        import table_query as TQ; self.tfile = TQ.TableFile(self.table.directory/(self.table.name+'.bin'))
        # the clamp at concentration 0 in the Picard enclosures: the exact rate of the concentration at 0 is >= 0 for
        # every temperature in [1, 1e4] K and every coolant (Nagumo), checked in arb
        vals = {self.keys[0]: arb(0), self.keys[1]: iv(1, 1e4)}; vals[self.inp] = iv(self.ulo_, self.uhi_)
        r0 = self.eval_form(self.forms[0], vals, True)
        if not (r0.is_finite() and r0.lower() >= 0): raise ValueError(f'the concentration can leave 0: rate {r0}')
        self.info = dict(R=self.R.tolist(), table_domain=[self.tab_lo.tolist(), self.tab_hi.tolist()], recovery_domain=[self.rec_lo.tolist(), self.rec_hi.tolist()],
                         table_margin=self.table_margin, input=[self.ulo_, self.uhi_], slew=self.slew, limits=self.lim, substeps=substeps)

    # -- the exact flow of a box under an input interval ------------------------------------------------------------
    def rates(self, Y, u):
        vals = dict(zip(self.keys, Y)); vals[self.inp] = u
        return [self.eval_form(f, vals, True) for f in self.forms]

    def flow_box(self, lo, hi, ulo, uhi):
        """Every state the exact flow reaches over one hold from the box [lo, hi] under any input in [ulo, uhi]:
        (end box, hold box), outward."""
        X = [iv(lo[k], hi[k]) for k in range(2)]; ua = iv(ulo, uhi); tau = self.tau
        hlo = list(map(float, lo)); hhi = list(map(float, hi))
        for _ in range(self.N):
            Y = list(X)
            for _k in range(60):
                f = self.rates(Y, ua)
                if not all(v.is_finite() for v in f): raise ValueError('rates not finite on the box')
                reach = [x+iv(0, 1)*tau*r for x, r in zip(X, f)]
                reach[0] = reach[0] if reach[0].lower() >= 0 else iv(0, hi_of(reach[0]))         # concentration >= 0
                if all(y.contains(r) for y, r in zip(Y, reach)): break
                Y = [iv(min(lo_of(y), lo_of(r))-1e-12-0.25*max(0., lo_of(x)-lo_of(r)), max(hi_of(y), hi_of(r))+1e-12+0.25*max(0., hi_of(r)-hi_of(x))) for x, y, r in zip(X, Y, reach)]
                if Y[0].lower() < 0: Y[0] = iv(0, hi_of(Y[0]))
            else: raise ValueError('no Picard enclosure')
            f = self.rates(Y, ua); X = [x+tau*r for x, r in zip(X, f)]
            if X[0].lower() < 0: X[0] = iv(0, hi_of(X[0]))
            for k in range(2): hlo[k] = min(hlo[k], lo_of(Y[k])); hhi[k] = max(hhi[k], hi_of(Y[k]))
        return [(lo_of(x), hi_of(x)) for x in X], (hlo, hhi)

    # -- the shield ----------------------------------------------------------------------------------------------------
    def true_pieces(self, xl, xh):
        """The recovery pieces that can hold the admitted coolant when the true state lies in [xl, xh] and inside the
        runtime's box (|x - centre| <= eh <= R_box): the runtime keeps every touched cell meeting the band, the band
        holds the true z (the certificate's band step), so every cell holding the true state is kept, and the coolant
        lies in a piece of each. Their union over the recovery cells meeting [xl, xh] (closed, widened by 1e-9) holds it
        for every band. None: no restriction (outside the recovery domain)."""
        lo = [max(float(xl[0]), 0.0)-1e-9, float(xl[1])-1e-9]; hi = [float(xh[0])+1e-9, float(xh[1])+1e-9]
        cells = self.recov._cells(((lo[0]+hi[0])/2, (lo[1]+hi[1])/2), (lo[0], hi[0], lo[1], hi[1]))
        if cells is None: return None
        return [(float(a), float(b)) for c in cells for a, b in self.recov.pieces[int(self.recov.offsets[c]):int(self.recov.offsets[c+1])]]

    def admitted_core(self, Klo, Khi, dlo, dhi, true=None):
        """The admitted coolants for every box containing the core [Klo, Khi] (concentration clamped at 0, as the
        runtime clamps its box) within the window [dlo, dhi]: a hull (lo, hi), None (refused for every such box) or 'any'.
        true: the pieces of true_pieces, in place of the touched cells' (the true-cell rule)."""
        from clarity.taylor_lookup.lookup import NoPrediction
        Klo = np.array([max(float(Klo[0]), 0.0), float(Klo[1])])          # the runtime clamps the concentration side at 0
        if (Klo < self.dom_lo).any() or (Khi > self.dom_hi).any(): return 'any'
        box = (float(Klo[0]), float(Khi[0]), float(Klo[1]), float(Khi[1])); mid = ((box[0]+box[1])/2, (box[2]+box[3])/2)
        try: lo, hi = self.table.interval(mid, state_box=box, allowed=(dlo, dhi))
        except NoPrediction:                                  # refused at the core (or the window): beyond the margin only
            r_ = self.tfile.robust(box, self.table_margin, window=(dlo, dhi))
            if r_ == 'empty': return None
            if r_ == 'any': return 'any'
            lo, hi = r_[0]+self.table_margin, r_[1]-self.table_margin
        except ValueError: return 'any'
        lo = max(lo-self.table_margin, dlo); hi = min(hi+self.table_margin, dhi)
        # the reaction-invariant band (ekf_runtime: the runtime's band observers, driven by the readings, so by the
        # attacker) keeps only the touched cells meeting it, and the admitted pieces are the intersection over the cells
        # kept: fewer cells admit more. For every band, they lie in the union of the touched cells' own pieces.
        if true is not None: own = true
        else:
            cells = self.recov._cells(mid, box)
            if cells is None: return 'any'
            own = [(float(a), float(b)) for c in cells for a, b in self.recov.pieces[int(self.recov.offsets[c]):int(self.recov.offsets[c+1])]]
        got = [(max(lo, a), min(hi, b)) for a, b in own if max(lo, a) <= min(hi, b)]
        if not got: return None
        return min(g[0] for g in got), max(g[1] for g in got)

    def cell_inputs(self, lo, hi):
        """The executed coolants over every centre and previous coolant of the cell [lo, hi] (3 coordinates)."""
        R = self.R; eh = self.eh; m_ = lambda v: 4*U*(np.abs(v)+R)
        xl, xh = np.asarray(lo[:2]), np.asarray(hi[:2]); pl, ph = float(lo[2]), float(hi[2])
        dlo = max(self.ulo_, math.nextafter(pl-self.slew, -math.inf)); dhi = min(self.uhi_, math.nextafter(ph+self.slew, math.inf))   # the windows' union
        if dlo > dhi: return None, 'refused'
        c_lo = xl-eh; c_lo = c_lo-m_(c_lo); c_hi = xh+eh; c_hi = c_hi+m_(c_hi)
        # centres the runtime refuses for the domain: box side below the domain; for the concentration the box is
        # clamped at 0 and the query point (the unclamped middle, about the centre) must lie in the clamped box
        lo_c = self.dom_lo+R-m_(self.dom_lo)
        if self.dom_lo[0] <= 0: lo_c[0] = -1e-9
        c_lo = np.maximum(c_lo, lo_c); c_hi = np.minimum(c_hi, self.dom_hi-R+m_(self.dom_hi))
        if (c_lo > c_hi).any(): return None, 'refused'
        w = c_hi-c_lo; k = np.maximum(np.ceil(w/(1.8*R)).astype(int), 1)
        TP = self.true_pieces(xl, xh) if self.true_cell else None
        if TP is not None:
            TP = [(max(a, dlo), min(b, dhi)) for a, b in TP if max(a, dlo) <= min(b, dhi)]
            if not TP: return None, 'refused'
        ulo, uhi, anyflag = math.inf, -math.inf, False
        for i in range(k[0]):
            for j in range(k[1]):
                cb = np.array([i, j]); plo = c_lo+w*cb/k; phi = c_lo+w*(cb+1)/k
                plo = plo-4*U*(np.abs(plo)+w); phi = phi+4*U*(np.abs(phi)+w)
                Klo, Khi = phi-R+m_(phi), plo+R-m_(plo)
                Klo[0] = max(Klo[0], 0.0)
                if (Klo > Khi).any(): anyflag = True; continue
                a = self.admitted_core(Klo, Khi, dlo, dhi, TP)
                if a is None: continue
                if a == 'any': anyflag = True; continue
                ulo, uhi = min(ulo, a[0]), max(uhi, a[1])
        if anyflag: ulo, uhi = dlo, dhi
        ulo, uhi = max(ulo, dlo), min(uhi, dhi)
        if TP is not None: ulo, uhi = max(ulo, min(a for a, _ in TP)), min(uhi, max(b for _, b in TP))   # the true cell's pieces
        if ulo > uhi: return None, 'refused'
        return (ulo, uhi), 'split' if (k > 1).any() else 'core'

    def usage(self, hlo, hhi):
        return max(max(hhi[k]-l, h-hlo[k])/(h-l)*(1+4*U) for k, (l, h) in enumerate(self.lim))

    def step(self, L, Hh):
        B = len(L); slo = np.zeros((B, 3)); shi = np.zeros((B, 3)); has = np.zeros(B, bool); use = np.zeros(B); st = dict(refused=0, split=0)
        for q in range(B):
            u, tag = self.cell_inputs(L[q], Hh[q])
            if u is None: st['refused'] += 1; continue
            if tag == 'split': st['split'] += 1
            e, (bl, bh) = self.flow_box(L[q][:2], Hh[q][:2], u[0], u[1])
            slo[q] = [e[0][0], e[1][0], u[0]]; shi[q] = [e[0][1], e[1][1], u[1]]; has[q] = True
            use[q] = self.usage([min(bl[k], e[k][0]) for k in range(2)], [max(bh[k], e[k][1]) for k in range(2)])
        return slo, shi, has, use, st


def main():
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['flow', 'shield', 'closure'])
    p.add_argument('--radius', required=True, help='the radius stage\'s envelope.json'); p.add_argument('--samples', type=int, default=200)
    p.add_argument('--seed', type=int, default=1); p.add_argument('--size', type=float, nargs=3, default=[0.25, 1.0, 1.0]); p.add_argument('--procs', type=int, default=os.cpu_count())
    p.add_argument('--substeps', type=int, default=60); p.add_argument('--save'); p.add_argument('--check-episodes', type=int, default=0)
    p.add_argument('--eh', type=float, nargs=2); p.add_argument('--forged', type=int)
    p.add_argument('--true-cell', action='store_true', help='the true-cell rule (true_pieces); needs eh <= the runtime box radius')
    a = p.parse_args(); T = Reactor(a.radius, a.substeps)
    if a.eh: T.eh = np.array(a.eh, float); T.info['eh'] = list(a.eh)
    if a.true_cell:   # the true state inside the runtime's box: |x - centre| <= eh <= R_box
        if (T.eh > T.R).any(): raise SystemExit(f'--true-cell needs eh <= R_box: eh {T.eh.tolist()}, R_box {T.R.tolist()}')
        T.true_cell = True; T.info['true_cell'] = True
    print(json.dumps(dict(setup=T.info)), flush=True); rng = np.random.default_rng(a.seed)
    if a.cmd == 'flow':      # the box enclosure contains the runtime plant step from every sampled state and coolant
        bad = 0; wmax = [0., 0.]
        for _ in range(a.samples):
            lo = rng.uniform([0.5, 302.], [9.5, 388.]); hi = lo+rng.uniform([0.01, 0.1], [0.25, 1.0]); ul = rng.uniform(273, 321); uh = min(322., ul+rng.uniform(0, 1.))
            e, _ = T.flow_box(lo, hi, ul, uh)
            for k in range(2): wmax[k] = max(wmax[k], (e[k][1]-e[k][0])/(hi[k]-lo[k]))
            for _s in range(20):
                x = rng.uniform(lo, hi); u = rng.uniform(ul, uh); y = T.E.u.step(tuple(map(float, x)), float(u))
                bad += int(not all(e[k][0]-1e-9 <= y[k] <= e[k][1]+1e-9 for k in range(2)))
        print(json.dumps(dict(flow_test=dict(samples=a.samples, violations=bad, width_growth=wmax))), flush=True)
        return
    if a.cmd == 'shield':    # a centre's admitted coolants (the runtime's own) lie in the hull for its cell
        bad = tot = ref = 0
        if T.true_cell:   # the most permissive band the certificate allows: the true z alone (fewest cells kept)
            from fastq import Q
            from clarity.cstr.invariant_band import Invariant
            from clarity.cstr.model import ReactorModel
            lam = Invariant(ReactorModel()).lam
        for _ in range(a.samples):
            lo = np.r_[rng.uniform([1., 305.], [9., 385.]), rng.uniform(273, 321)]; hi = lo+np.r_[rng.uniform([0.05, 0.2], [0.25, 1.0]), rng.uniform(0, 1)]
            u, tag = T.cell_inputs(lo, hi)
            for _s in range(10):
                x = rng.uniform(lo[:2], hi[:2]); c = x+rng.uniform(-T.eh, T.eh); prev = float(rng.uniform(lo[2], hi[2]))
                if T.true_cell: zq = Q.from_float(float(x[1]))+lam*Q.from_float(float(x[0])); T.sel.band = (zq, zq, lam)
                try: pcs = T.sel.admitted(tuple(map(float, c)), prev)
                except Exception: ref += 1; continue
                if not pcs: ref += 1; continue
                tot += 1
                if u is None or not all(u[0]-1e-12 <= a_ and b_ <= u[1]+1e-12 for a_, b_ in pcs): bad += 1
        print(json.dumps(dict(shield_test=dict(admitted=tot, refused=ref, violations=bad))), flush=True)
        return
    import shield_bound as SBm
    x0 = [float(T.E.u.initial(k)) for k in T.keys]; u0 = float(T.E.u.initial(T.E.u.executed_input_key))
    e, (blo, bhi) = T.flow_box(x0, x0, u0, u0); U_start = T.usage(blo, bhi)              # the reset hold
    seeds = [(np.array([e[0][0], e[1][0], u0]), np.array([e[0][1], e[1][1], u0]))]
    from tanks_radius import closure_grid
    d = np.array(a.size); lo, hi = closure_grid('reactor', d, T.keys)
    print(json.dumps(dict(start=x0, start_input=u0, seed=[s.tolist() for s in seeds[0]], U_startup=U_start)), flush=True)
    U, ok, Vm = SBm.closure(T, d, lo, hi, seeds, a.procs, lambda r: print(json.dumps(r), flush=True))
    print(json.dumps(dict(result=dict(invariant=ok, U=max(U, U_start), U_decisions=U, U_startup=U_start, cells=int(Vm.sum()), size=d.tolist()))), flush=True)
    if a.save: np.save(a.save, np.flatnonzero(Vm.ravel()))
    if a.check_episodes:     # the real EKF runtime: random hidden attacks on one reading, random proposals; every state in a reached cell
        from clarity.verification.ekf_runtime import SourceModelIO, ProtectedExecution, Rejected
        E = T.E; Sinv = np.asarray(T.bundle.Sinv, float); b_ = T.bundle.drift; tau = T.bundle.threshold; m = E.m
        out_ = tot = 0; outcomes = {}; peak = 0.
        for ep in range(a.check_episodes):
            j = ep % m if a.forged is None else a.forged; O = [i for i in range(m) if i != j]
            io = SourceModelIO(T.bundle); pe = ProtectedExecution(T.bundle, io, controller=lambda v, ow: float(rng.uniform(T.ulo_, T.uhi_)))
            pe.initialize()
            def attack(values, epoch, owner, j=j, O=O):
                pe_ = owner.io.packet.epoch      # the reading measures the state at the packet's epoch (one hold old)
                pred = np.array(owner.estimate, float) if pe_ == 0 else owner.filter.predict(owner.estimate, owner.io.input_at(pe_-1))
                hp_ = E.H@pred; y = np.array(values, float)
                ro = y[O]-hp_[O]; c = tau-float(owner.cusum)+b_
                WFF = Sinv[j, j]; WFO = Sinv[j, O]; Sch = Sinv[np.ix_(O, O)]-np.outer(WFO, WFO)/WFF
                h2 = (c-ro@Sch@ro)/WFF
                if h2 <= 0: return tuple(y)
                mid = hp_[j]-WFO@ro/WFF; y[j] = float(mid+rng.uniform(-1, 1)*math.sqrt(h2)*(1-1e-6)); return tuple(y)
            for k in range(T.bundle.horizon-1):
                x = np.array(io.audit_state(), float); s = np.r_[x, pe._held_input]; I = np.floor((s-lo)/d).astype(int); tot += 1
                inside = bool(((I >= 0) & (I < np.array(Vm.shape))).all() and Vm[tuple(I)]); out_ += int(not inside)
                peak = max(peak, max(max(x[i]-l, h-x[i])/(h-l) for i, (l, h) in enumerate(T.lim)))
                try: pe.step(attack=attack)
                except Rejected as ex: outcomes[str(ex)[:30]] = outcomes.get(str(ex)[:30], 0)+1; break
            else: outcomes['deadline'] = outcomes.get('deadline', 0)+1
        print(json.dumps(dict(cover_test=dict(episodes=a.check_episodes, states=tot, outside=out_, sampled_peak=peak, outcomes=outcomes))), flush=True)


if __name__ == '__main__':
    main()
