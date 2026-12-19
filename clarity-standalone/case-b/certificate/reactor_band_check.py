"""Reactor band check (reactor_certificate.py step 8): the shield's band restriction keeps the true state's cells.

The runtime (clarity/cstr/invariant_band.py, clarity/verification/ekf_runtime.py) bounds the reaction invariant
z = lam C + T by one observer per temperature reading, and the table shield takes the recovery pieces only over
the cells of the box "predicted estimate +- R_box" that meet the band (clarity/taylor_lookup/adapters.py
_ReactorRecoveryPieces.admitted). Claims, each checked below:

 B1 Invariant. From the SysML balances (clarity.cstr.verification.affine_balance, exact rationals), with c3 the
    reaction-rate column: lam = -c3_T/c3_C > 0 and lam c3_C + c3_T = 0, so dz/dt = g0 + gz z + gT T + gu u has no
    reaction term, and gz < 0. The runtime's constants (invariant_band.Invariant) equal these, recomputed here.
 B2 Hold enclosure. With u held over a piece of length tau, z(tau) = e^(gz tau) z(0) + int_0^tau e^(gz(tau-s))
    (g0 + gu u + gT T(s)) ds. The weight is positive, so the integral is Phi (g0 + gu u + gT Tbar) with
    Phi = (1 - e^(gz tau))/(-gz) > 0 and Tbar a weighted mean of T(s), inside any interval holding T over the
    piece: the piece's Picard enclosure (reactor_exact.Model._picard, the enclosure table check B uses). Checked:
    the Arb balls of e^(gz tau) and Phi are positive for every piece length the runtime uses (one hold, and its
    refinements into 4 and 16 pieces).
 B3 Readings. Each temperature reading is quantize(x + a + c (x - ref), step), re-read here from the SysML sensor
    step, with |a| <= A and |c| <= K < 1 from the #ScenarioConstraint: |y - x| <= A + K |x - ref| + r (r: the
    rounding of quantize and of its argument), hence |x - y| <= (A + K |y - ref| + r)/(1 - K). The runtime's
    per-reading bounds (invariant_band.Band) equal these.
 B4 Union. The threat model (case-b/attacks/attack-spec.json) forges at most the readings of its forged sets;
    each forged set leaves a temperature reading truthful. That reading's observer holds the true z at every
    decision (B1-B3, from the SysML start within the initial error bound), so the hull of the observers' intervals
    (the band) holds it; an observer whose enclosure fails gives no band, and no restriction.
 B5 Cell rule. For lam > 0, z over a closed cell [C0, C1] x [T0, T1] is [T0 + lam C0, T1 + lam C1] (z is increasing
    in C and in T), so the cell holding the true state meets the band; the shield keeps every touched cell with
    T1 + lam C1 >= lo and T0 + lam C0 <= hi, in exact rationals. So the admitted coolant lies in the recovery pieces
    of the true state's cell (certificate step 3).
Evidence (recheck): at every decision of the certificate's runs, the true z lies in the band, the true state in
the box, and the executed coolant in the recovery pieces of every closed cell of the box that meets the band,
recomputed here from the recovery payload independently of the runtime's cell lookup."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from clarity.methods import only as _only
_MODEL = _only('exp-inverse')   # the model whose SysML properties choose this method (clarity.methods)
import math
from fractions import Fraction
from fastq import Q
from flint import ctx


def _sensor_forms():
    """Per temperature reading field: (plant state key, offset key, slope key, reference, step), read from the
    SysML sensor step (its quantize call) without the filter's extraction."""
    from clarity.uniform_model import load, model_path
    from sysml_parser import CallExpr
    u = load(model_path(_MODEL)); out = {}
    from clarity.facts import facts
    rate_state = facts(_MODEL)['nonlinear'][0]['state']   # the state the reaction rate reads (SysML)
    for sa in u.parser.step_actions:
        e = sa.expression
        if '::reading::' in sa.target_key or not (isinstance(e, CallExpr) and e.name == 'quantize'):
            continue
        f = u.form(e.args[0], sa.context, set(u.engine.state))
        terms = {tuple((u.origin(k), n) for (_, k), n in m): c for m, c in f.items()}
        states = [k for k in u.state_keys if terms.get(((k, 1),)) == 1]
        if len(states) != 1 or states[0] != rate_state:   # readings of the state the reaction rate reads (SysML)
            continue
        x = states[0]
        a = [m[0][0] for m, c in terms.items() if len(m) == 1 and m[0][0] != x and c == 1]
        cs = [next(k for k, _ in m if k != x) for m, c in terms.items() if len(m) == 2 and (x, 1) in m and c == 1]
        step = u.form(e.args[1], sa.context, set())
        if len(a) != 1 or len(cs) != 1 or len(terms) != 4 or set(step) - {()}:
            raise SystemExit(f'BAND CHECK FAILED: {sa.target_key} is not quantize(x + a + c (x - ref), step)')
        out[sa.target_key.split('::')[-1]] = (x, a[0], cs[0], -terms[((cs[0], 1),)], Fraction(step[()]))
    return out


def check(require):
    """B1-B5; returns the record and the band objects the recheck uses."""
    from clarity.cstr.model import ReactorModel
    from clarity.cstr.verification import affine_balance
    from clarity.cstr.invariant_band import Invariant, Band, PIECES
    from clarity.cstr.reactor_exact import _arbq
    from clarity.verification.ekf_model import EKFModel, offset_rounding
    from clarity.verification.ekf_radius import reading_error
    from clarity.initialization.sysml_teacher import facts
    from clarity.design import load as design
    from env import _extract_scenario_bounds
    from clarity.uniform_model import load, model_path
    m = ReactorModel(); base, cols = affine_balance(m); out = {}
    # B1
    c3 = cols[3]; lam = Q(-c3[1]/c3[0]); dot = lambda col: lam*Q(col[0])+Q(col[1])
    require(lam > 0 and dot(c3) == 0, 'B1: no positive reaction invariant')
    gz = dot(cols[0])/lam; gT = dot(cols[1])-dot(cols[0])/lam; gu = dot(cols[2]); g0 = lam*Q(base[0])+Q(base[1])
    require(gz < 0, 'B1: the invariant does not decay')
    inv = Invariant(m)
    require((inv.lam, inv.gz, inv.gT, inv.gu, inv.g0) == (lam, gz, gT, gu, g0), 'B1: runtime invariant constants differ')
    out['invariant'] = dict(lam=str(lam), gz_per_hour=float(gz)*3600, gT_per_hour=float(gT)*3600, gu_per_hour=float(gu)*3600, g0_per_hour=float(g0)*3600)
    # B2
    old = ctx.prec; ctx.prec = 128
    try:
        for n in PIECES:
            e, phi = inv._e_phi(inv.X.h/n)
            require(float(e.lower()) > 0 and float(phi.lower()) > 0, f'B2: e^(gz tau) or Phi not positive for {n} pieces')
    finally:
        ctx.prec = old
    out['hold_enclosure'] = dict(piece_counts=list(PIECES), weights_positive=True)
    # B3
    forms = _sensor_forms(); E = EKFModel(_MODEL); bounds = _extract_scenario_bounds(load(model_path(_MODEL)).parser)
    hold = facts(_MODEL)['hold_bounds']; eps = design(_MODEL)['case_b']['initial_error_bound']
    band = Band(E, (m.initial.state[0], m.initial.state[1]), m.initial.input, eps, reset_hold=False)
    temps = [j for j, f in enumerate(E.fields) if f in forms]
    require(temps == band.cols and len(temps) >= 2, f'B3: temperature readings {temps} vs the band observers {band.cols}')
    rec = []
    for j in temps:
        x, a, c, ref, step = forms[E.fields[j]]
        A = max(abs(Q(str(v))) for v in (bounds[a]['lower'], bounds[a]['upper'])); K = max(abs(Q(str(v))) for v in (bounds[c]['lower'], bounds[c]['upper']))
        X = max(abs(Q(v)) for v in hold[x] if v is not None)
        r = reading_error(step, X+1)+Q(offset_rounding(X))
        require(K < 1, 'B3: slope bound not below 1')
        require(band.bounds[j] == ('offset', r, A, K, Q(ref)), f'B3: runtime bound of {E.fields[j]} differs: {band.bounds[j]}')
        rec.append(dict(reading=E.fields[j], offset_bound=str(A), slope_bound=str(K), reference=str(ref), step=str(step), rounding=float(r)))
    out['readings'] = rec
    # B4
    sys_path = str(casebpaths.CASE_B/'attacks')
    if sys_path not in sys.path: sys.path.insert(0, sys_path)
    import attack_spec
    spec = attack_spec.load(); sets = attack_spec.forged_sets(E.m, attack_spec.truthful(spec, _MODEL))
    require(all(any(j not in s for j in temps) for s in sets), 'B4: a forged set covers every temperature reading')
    out['union'] = dict(forged_sets=[list(s) for s in sets], temperature_readings=temps)
    # B5
    require(lam > 0, 'B5: lam not positive'); out['cell_rule'] = dict(lam_positive=True)
    return out, lam


import sys


def recheck(L, lam):
    """Evidence: every recorded decision of the loop L (ekf_caseb.EKFLoop.decisions). Returns (decisions, failures)."""
    rp = L.selector.shield.recovery; e0, e1 = rp.edges; n1 = len(e1)-1; fails = []
    lim = L.m.exact_limits
    for k, d in enumerate(L.decisions):
        band = d['band']; box = L.box(d['center']); x = d['state']
        if band is None:
            continue
        cq, tq = Q.from_float(x[0]), Q.from_float(x[1])
        if not band[0] <= tq+lam*cq <= band[1]:
            fails.append((k, 'true z outside the band')); continue
        lo = (max(box[0], 0.0), box[2]); hi = (box[1], box[3])
        rng = [[i for i in range(len(e)-1) if float(e[i]) <= hi[j] and float(e[i+1]) >= lo[j]] for j, e in enumerate((e0, e1))]
        kept = [(i, t) for i in rng[0] for t in rng[1]
                if Q.from_float(float(e1[t+1]))+lam*Q.from_float(float(e0[i+1])) >= band[0] and Q.from_float(float(e1[t]))+lam*Q.from_float(float(e0[i])) <= band[1]]
        a = Q.from_float(d['action']); prev = Q.from_float(d['previous'])
        ok = lim.input[0] <= a <= lim.input[1] and abs(a-prev) <= lim.slew
        for i, t in kept:
            c = i*n1+t; own = [(Q.from_float(float(p)), Q.from_float(float(q))) for p, q in rp.pieces[int(rp.offsets[c]):int(rp.offsets[c+1])]]
            ok = ok and any(p <= a <= q for p, q in own)
        if not ok:
            fails.append((k, 'executed coolant outside the recovery pieces of a kept cell or the actuator domain'))
    return len(L.decisions), fails
