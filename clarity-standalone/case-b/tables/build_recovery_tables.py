"""OFFLINE: add the recovery check to the pendulum and motor
lookup tables, so a shield decision is one native table lookup.

For every table cell (a box of states) this computes, once, a voltage interval
[u_lo, u_hi] such that for every state in the cell and every voltage in the
interval the first-order Taylor prediction of the end of the hold, plus its
remainder bound, is inside the recovery region. The condition is convex in the
state (the region norm and the remainder are convex), so it holds on the cell
when it holds at the cell's corners; it is convex in the voltage, so it holds
on the interval when it holds at the interval's two ends. Both ends are
verified in exact rationals at every corner. The interval is stored as two
constant rows of the cell (a cell with no interval gets an always-refusing
row); the cell's Taylor rows (angle or current over the hold) stay as they are.
The table is then cell-local (no global evaluation outside the grid)."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import itertools, json, math, struct, sys, hashlib
from pathlib import Path
import numpy as np
ROOT = casebpaths.REPO
for p in (ROOT, ROOT/'rl', ROOT/'sysml-models'): sys.path.insert(0, str(p))
from fastq import Q
from clarity.taylor_lookup import prepare
HERE = ROOT/'clarity/taylor_lookup'
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()


_RM = {}   # the model's float prefilter margins (set by build)


def up_float(q):
    f = float(q)
    return f if Q.from_float(f) >= q else math.nextafter(f, math.inf)


def down_float(q):
    f = float(q)
    return f if Q.from_float(f) <= q else math.nextafter(f, -math.inf)


def interval_for_cell(corners, feasible_float, feasible_exact, V, feasible_scan=None):
    """Largest voltage interval (float search, then exact check of both ends). feasible_scan: the
    float test of every voltage of an array at once (the same test, vectorized)."""
    us = np.linspace(-V, V, 801)
    if feasible_scan is not None:
        # the vectorized test, its two boundary grid points re-decided by the scalar test (the
        # admissible voltages are an interval: the condition is convex in the voltage)
        idx = np.nonzero(feasible_scan(corners, us))[0]
        if not len(idx): return None
        i, j = int(idx[0]), int(idx[-1])
        while i > 0 and feasible_float(corners, us[i-1]): i -= 1
        while i <= j and not feasible_float(corners, us[i]): i += 1
        while j < len(us)-1 and feasible_float(corners, us[j+1]): j += 1
        while j >= i and not feasible_float(corners, us[j]): j -= 1
        if i > j: return None
        lo, hi = us[i], us[j]
    else:
        ok = [u for u in us if feasible_float(corners, u)]
        if not ok: return None
        lo, hi = min(ok), max(ok)
    def edge(inside, outside):
        for _ in range(50):
            mid = (inside+outside)/2
            inside, outside = (mid, outside) if feasible_float(corners, mid) else (inside, mid)
        return inside
    lo = edge(lo, max(-V, lo-2*V/800)) if lo > -V else lo
    hi = edge(hi, min(V, hi+2*V/800)) if hi < V else hi
    # inward by a relative hair, then exact check of both float ends
    width = hi-lo
    ir, iw = _RM['interval_inset_relative'], _RM['interval_inset_width']
    lo = min(lo+ir*max(1., abs(lo))+iw*width, hi); hi = max(hi-ir*max(1., abs(hi))-iw*width, lo)
    lo, hi = float(lo), float(hi)
    for _ in range(20):
        if feasible_exact(corners, Q.from_float(lo)) and feasible_exact(corners, Q.from_float(hi)): return lo, hi
        lo, hi = lo+_RM['piece_shrink']*max(1., abs(lo)), hi-_RM['piece_shrink']*max(1., abs(hi))
        if lo > hi: return None
    return None


def pendulum_checks():
    from clarity.pendulum.residual_detector import PendulumPhysics
    from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield
    import clarity.pendulum.recoverability as R
    sh = PendulumLipschitzShield(PendulumPhysics.from_sysml().source_path)
    rec = sh.recovery; A, B, h, tube = rec.source; V = float(sh.voltage)
    M, N = rec.M, rec.N; Mf = np.array([[float(v) for v in r] for r in M]); Nf = np.array([float(v) for v in N])
    Wq = R.W; Wf = np.array([[float(v) for v in r] for r in Wq]); base = 1-R.ETA-rec.native
    sqrtW = np.sqrt(np.diag(Wf))
    affine = {}

    def rem_float(zabs, uabs):
        # the remainder's components are affine in |u| (field |A||z| + |B||u|, the tube, the
        # per-piece term and the map rounding are each affine in |u|): their two exact rational
        # coefficient vectors per state box give every voltage's remainder exactly, as the
        # remainder computed at that voltage
        key = tuple(float(v) for v in zabs)
        if key not in affine:
            affine.clear()
            za = tuple(Q.from_float(float(v)) for v in zabs)
            r0 = R.taylor_remainder(A, B, h, tube, za, Q(0)); r1 = R.taylor_remainder(A, B, h, tube, za, Q(1))
            affine[key] = (r0, tuple(b-a for a, b in zip(r0, r1)))
        r0, r1 = affine[key]; u = Q.from_float(float(uabs))
        return float(sum(sqrtW[i]*float(r0[i]+r1[i]*u) for i in range(3)))*(1+_RM['float_slack'])

    def ff_scan(corners, us):
        # the remainder's affine form in binary64 (the boundary points are re-decided by ff)
        zabs = np.max(np.abs(corners), axis=0); r0 = rem_float(zabs, 0.); r1 = rem_float(zabs, 1.)-r0
        left = float(base)-(r0+r1*np.abs(us))
        ends = (corners@Mf.T)[None, :, :]+us[:, None, None]*Nf[None, None, :]
        q = np.einsum('uci,ij,ucj->uc', ends, Wf, ends)
        return (left > 0) & np.all(np.sqrt(np.maximum(q, 0.)) <= (left*(1-_RM['float_slack']))[:, None], axis=1)
    def ff(corners, u):
        zabs = np.max(np.abs(corners), axis=0); left = float(base)-rem_float(zabs, abs(u))
        if left <= 0: return False
        return all(float(np.sqrt(max(0., (Mf@c+Nf*u)@Wf@(Mf@c+Nf*u)))) <= left*(1-_RM['float_slack']) for c in corners)
    def fe(corners, u):
        zabs = tuple(Q.from_float(float(v)) for v in np.max(np.abs(corners), axis=0))
        left = base-R.norm_bound(R.taylor_remainder(A, B, h, tube, zabs, abs(u)))
        if left <= 0: return False
        for c in corners:
            z = tuple(Q.from_float(float(v)) for v in c)
            end = tuple(a+n*u for a, n in zip(R.mv(M, z), N))
            if R.value(end) > left*left: return False
        return True
    def ff_pairs(corners, us):
        zabs = np.max(np.abs(corners), axis=0); left = float(base)-rem_float(zabs, max(abs(u) for u in us))
        if left <= 0: return False
        return all(float(np.sqrt(max(0., (Mf@c+Nf*u)@Wf@(Mf@c+Nf*u)))) <= left*(1-_RM['float_slack']) for c, u in zip(corners, us))
    def fe_point(corners, z, u):
        zabs = tuple(Q.from_float(float(v)) for v in np.max(np.abs(corners), axis=0))
        umax = max(abs(sum((-k*Q.from_float(float(x)) for k, x in zip(R.K, c)), Q(0))) for c in corners)+abs(u+sum((k*x for k, x in zip(R.K, z)), Q(0)))
        left = base-R.norm_bound(R.taylor_remainder(A, B, h, tube, zabs, max(umax, abs(u))))
        if left <= 0: return False
        end = tuple(a+n*u for a, n in zip(R.mv(M, z), N))
        return R.value(end) <= left*left
    _G.update(ff_pairs=ff_pairs, fe_point=fe_point, ff_scan=ff_scan)
    # The pendulum region was designed with backup u = -K.z (F = M - NK).
    return ff, fe, V, [-float(v) for v in R.K], tuple(-v for v in R.K)


def motor_checks():
    from clarity.dc_motor.model import MotorModel
    from clarity.dc_motor.taylor_recovery import MotorTaylorRecovery, value
    m = MotorModel(); rec = MotorTaylorRecovery(m); V = float(m.V)
    Mf = np.array([[float(v) for v in r] for r in rec.M]); Nf = np.array([float(v) for v in rec.N])
    Af = np.array([[float(v) for v in r] for r in rec.A]); Bf = np.array([float(v) for v in rec.B])
    Rf = np.array([[float(v) for v in r] for r in rec.R]); dMf = np.array([[float(v) for v in r] for r in rec.dM]); dNf = np.array([float(v) for v in rec.dN])
    import clarity.dc_motor.taylor_recovery as MR
    Wf = np.array([[float(v) for v in r] for r in MR.W]); sqrtW = np.array([float(v) for v in rec.sqrtW]); base = 1-MR.ETA-rec.native
    def rem_float(corners, u):
        return max(float(sqrtW@(Rf@np.abs(Af@c+Bf*u)+dMf@np.abs(c)+dNf*abs(u))) for c in corners)*(1+_RM['float_slack'])
    def ff(corners, u):
        left = float(base)-rem_float(corners, u)
        if left <= 0: return False
        return all(float(np.sqrt(max(0., (Mf@c+Nf*u)@Wf@(Mf@c+Nf*u)))) <= left*(1-_RM['float_slack']) for c in corners)
    def fe(corners, u):
        zs = [tuple(Q.from_float(float(v)) for v in c) for c in corners]
        left = min(rec._left(z, u) for z in zs)
        if left <= 0: return False
        for z in zs:
            end = tuple(a+n*u for a, n in zip(MR.mv(rec.M, z), rec.N))
            if value(end) > left*left: return False
        return True
    def ff_scan(corners, us):
        X = np.abs((corners@Af.T)[None, :, :]+us[:, None, None]*Bf[None, None, :])
        rem = (X@Rf.T)@sqrtW+(np.abs(corners)@dMf.T)@sqrtW+np.abs(us)[:, None]*float(dNf@sqrtW)
        left = float(base)-np.max(rem, axis=1)*(1+_RM['float_slack'])
        ends = (corners@Mf.T)[None, :, :]+us[:, None, None]*Nf[None, None, :]
        q = np.einsum('uci,ij,ucj->uc', ends, Wf, ends)
        return (left > 0) & np.all(np.sqrt(np.maximum(q, 0.)) <= (left*(1-_RM['float_slack']))[:, None], axis=1)
    def ff_pairs(corners, us):
        left = float(base)-max(float(sqrtW@(Rf@np.abs(Af@c+Bf*u)+dMf@np.abs(c)+dNf*abs(u))) for c, u in zip(corners, us))*(1+_RM['float_slack'])
        if left <= 0: return False
        return all(float(np.sqrt(max(0., (Mf@c+Nf*u)@Wf@(Mf@c+Nf*u)))) <= left*(1-_RM['float_slack']) for c, u in zip(corners, us))
    def fe_point(corners, z, u):
        # The remainder for this corner and its own voltage; every corner is
        # checked with its own voltage (the band is affine in z).
        left = rec._left(z, u)
        if left <= 0: return False
        end = tuple(a+n*u for a, n in zip(MR.mv(rec.M, z), rec.N))
        return value(end) <= left*left
    _G.update(ff_pairs=ff_pairs, fe_point=fe_point, ff_scan=ff_scan)
    return ff, fe, V, [float(v) for v in MR.K], MR.K


_G = {}
def _cell(ix):
    edges, rows, nf, n = _G['edges'], _G['rows'], _G['nf'], _G['n']
    corners = np.array(list(itertools.product(*[(e[j], e[j+1]) for e, j in zip(edges, ix)])), float)
    taylor = [int(i) for i in prepare.prune(rows, prepare.vertices(edges, ix, nf))]
    iv = interval_for_cell(corners, _G['ff'], _G['fe'], _G['V'], _G.get('ff_scan'))
    if iv is not None: return taylor, ('const', iv)
    band = band_for_cell(corners)
    return taylor, (('band', band) if band is not None else None)


def band_for_cell(corners):
    """u = K.z + t, t in [t_lo, t_hi]: the condition is convex in (z, t), so it
    is checked at every cell corner and both ends of t (exactly). The stored
    rows are affine: u >= K.z + t_lo and u <= K.z + t_hi, with t shrunk by the
    binary64 evaluation error of K.z on the cell."""
    Kf, Kq, V = _G['Kf'], _G['Kq'], _G['V']
    zmax = np.max(np.abs(corners), axis=0); slack = _RM['float_slack']*(float(np.abs(Kf)@zmax)+1.)
    def ff(cs, t):
        return all(abs(float(np.dot(Kf, c))+t) <= V and _G['ff'](np.array([c]), float(np.dot(Kf, c))+t) for c in cs) and \
               _G['ff'](cs, float(np.max([abs(np.dot(Kf, c)) for c in cs]))+abs(t)) if False else \
               all(abs(float(np.dot(Kf, c))+t) <= V for c in cs) and _band_float(cs, t)
    def fe(cs, t):
        for c in cs:
            z = tuple(Q.from_float(float(v)) for v in c); u = sum((k*x for k, x in zip(Kq, z)), Q(0))+t
            if abs(u) > Q.from_float(V) or not _G['fe_point'](cs, z, u): return False
        return True
    iv = interval_for_cell(corners, ff, fe, float(V))
    if iv is None: return None
    lo, hi = iv[0]+slack, iv[1]-slack
    if lo > hi or not (fe(corners, Q.from_float(lo)) and fe(corners, Q.from_float(hi))): return None
    return lo, hi


def _band_float(cs, t):
    Kf = _G['Kf']
    us = [float(np.dot(Kf, c))+t for c in cs]
    return _G['ff_pairs'](cs, us)


def build(name, checks, counts=None):
    import multiprocessing as mp
    nm, edges, nf, rows, offsets, indices = prepare.lti(name)
    if counts:
        edges = [np.linspace(e[0], e[-1], c+1) for e, c in zip(edges, counts)]
    # the float prefilter's margins for this model (Rounding-margins.json); the exact recheck decides
    _RM.clear(); _RM.update({k: float(__import__('fractions').Fraction(v)) for k, v in
                             __import__('clarity.design', fromlist=['margins']).margins(name).items() if isinstance(v, str) and k in
                             ('float_slack', 'interval_inset_relative', 'interval_inset_width', 'piece_shrink')})
    ff, fe, V, Kf, Kq = checks()
    n = len(edges); cells = list(itertools.product(*(range(len(e)-1) for e in edges)))
    _G.update(edges=edges, rows=rows, nf=nf, n=n, ff=ff, fe=fe, V=V, Kf=np.array(Kf), Kq=Kq)
    with mp.get_context('fork').Pool(__import__('clarity.workers', fromlist=['count']).count()) as pool:
        results = pool.map(_cell, cells, chunksize=16)
    new_rows = [list(r) for r in rows]; new_offsets = [0]; new_indices = []; empty = 0; zero = [0.]*nf
    bands = 0
    for taylor, iv in results:
        own = list(taylor)
        if iv is None:
            new_rows.append([2., -1.]+zero); own.append(len(new_rows)-1); empty += 1
        elif iv[0] == 'const':
            new_rows.append([0., iv[1][0]]+zero); own.append(len(new_rows)-1)
            new_rows.append([1., iv[1][1]]+zero); own.append(len(new_rows)-1)
        else:
            bands += 1; Kpad = list(Kf)+[0.]*(nf-n)
            new_rows.append([0., iv[1][0]]+Kpad); own.append(len(new_rows)-1)
            new_rows.append([1., iv[1][1]]+Kpad); own.append(len(new_rows)-1)
        new_indices.extend(own); new_offsets.append(len(new_indices))
    rows = np.asarray(new_rows, np.float64); offsets = np.asarray(new_offsets, np.uint64); indices = np.asarray(new_indices, np.uint32)
    path = HERE/'payload'/(name+'.bin')
    with path.open('wb') as f:        # cell-local table: no global flag
        f.write(struct.pack('<9Q', 0x434c415249545933, n, nf, len(offsets)-1, len(rows), len(indices), *(list(map(len, edges))+[0]*(3-n))))
        for e in edges: np.asarray(e, np.float64).tofile(f)
        offsets.tofile(f); indices.tofile(f); rows.tofile(f)
    p = prepare.predictor(name)
    print(name, dict(cells=len(cells), cells_without_recovery_interval=empty, cells_with_backup_band=bands, rows=len(rows)), flush=True)
    return dict(model=name, source=f'sysml-models/uniform/{name}/model.sysml',
                source_sha256=p.source_hash, hold_seconds=str(p.h), dimension=n, features=nf, cells=len(offsets)-1,
                functions=len(rows), mean_candidates=len(indices)/(len(offsets)-1), bytes=path.stat().st_size, sha256=sha(path),
                first_order_bound_source_sha256=sha(HERE/'inputs'/(name+'.json')), recovery_rows='per-cell first-order Taylor recovery interval',
                cells_without_recovery_interval=empty, grid=[len(e)-1 for e in edges])


if __name__ == '__main__':
    m = json.loads((HERE/'manifest.json').read_text())
    # The table grids (design files; recorded in the manifest).
    from clarity.design import load as design
    # the models whose SysML properties choose the free-coordinate and the centred recovery method
    from clarity.methods import only
    pendulum, motor = only('free-coordinate'), only('centred')
    pc, mc = design(pendulum)['tables']['recovery_grid'], design(motor)['tables']['recovery_grid']
    for name, checks, counts in ((pendulum, pendulum_checks, pc), (motor, motor_checks, mc)):
        m['models'][name] = build(name, checks, counts)
    m['files'] = {str(q.relative_to(HERE)): sha(q) for q in sorted(HERE.rglob('*')) if q.is_file() and q.relative_to(HERE).parts[0] in ('payload', 'inputs')}
    m.pop('runtime_sources', None); m.pop('original_sources', None); m.pop('retained_motor_sources', None)
    (HERE/'manifest.json').write_text(json.dumps(m, indent=2)+'\n')
