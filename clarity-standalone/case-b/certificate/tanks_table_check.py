"""Independent exact checks of the tanks table, as
reactor_table_check.py for the reactor, from the SysML source (exact rationals;
Arb for sqrt and pi via clarity/prepared_devices/tanks_plant.py).

Scope: the cells that can hold the true state, i.e. every native cell meeting
the recovery union widened by MARGIN. The truth stays in the union: its cell's
admitted pump voltage lies in that cell's recovery pieces (D), which end every
hold inside an ellipsoid. The check proves every other cell lies outside the
widened union.

P. rates: the table's rate coefficients enclose the exact ones read from the SysML rates.
A. scalar rows: on every interval [e_i, e_i+1], line v = base + slope (L - e_i)
   and error satisfy v.lo(L) <= sqrt(L) <= v.hi(L) + error (sqrt concave: lower
   line at both ends; upper via a tangent at both ends).
B. acceleration rows (spec cells meeting the scope): the stored affine-in-u
   bounds contain L'' = J(x) f(x, u) (closed form, TanksPlant.acceleration) over an exact Picard enclosure of the hold,
   at both voltage limits (L'' is affine in u for each x).
C. safety rows (native cells in scope): every first-order Taylor constraint of
   the method (16 pieces, Bernstein control points, both limits, both levels),
   derived from P-B, is implied by a stored row, including native rounding;
   rows are affine in (L1, L2), so corners suffice.
D. recovery pieces: equal the loaded payload and pass the exact recheck.
Usage: python tanks_table_check.py [P] [A] [B] [C] [D]"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from clarity.methods import only as _only
_MODEL = _only('concave')   # the model whose SysML properties choose this method (clarity.methods)
import sys, json, time, os, bisect, math, struct, hashlib
from pathlib import Path
import numpy as np

from fastq import Q
from clarity.prepared_devices.tanks_plant import TanksPlant, imul
from clarity.prepared_devices.models import DeviceModel

ROOT = casebpaths.REPO; HERE = ROOT/'clarity/taylor_lookup'
SPEC = json.loads((HERE/f'inputs/{_MODEL}.json').read_text())
m = DeviceModel(_MODEL); Pl = TanksPlant(m)
qf = lambda v: Q.from_float(float(v)) if not isinstance(v, str) else Q(v)
MARGIN = Q(0)                         # the truth is inside the union itself (recovery induction, D)
GAMMA = Q(8, 2**53-8)
from clarity.design import load as _design
PIECES = int(_design(_MODEL)['tables']['hold_subdivisions'])   # the table method's hold pieces (design file)
UNDER = Q(1, 2**1073)   # the absolute rounding allowance of one underflowing product (see err)


_ELL = None
def in_scope(box):
    """False only when the box widened by MARGIN provably misses every recovery
    ellipsoid: the exact minimum of z'Wz over the widened box exceeds 1 for
    every ellipsoid. Otherwise in scope."""
    global _ELL
    if _ELL is None:
        from clarity.prepared_devices.tanks_taylor_recovery import TanksTaylorRecovery
        _ELL = TanksTaylorRecovery(m).ellipses
    wb = [(lo-MARGIN, hi+MARGIN) for lo, hi in box]
    for e in _ELL:
        zb = [(lo-c, hi-c) for (lo, hi), c in zip(wb, e.x0)]
        if box_min(e.W, zb) <= 1: return True
    return False


def box_min(W, zb):
    """Exact minimum of the positive definite z'Wz over the box zb (2-D): 0 if the
    box contains 0, else the minimum over its four edges (1-D convex quadratics)."""
    if all(l <= 0 <= h for l, h in zb): return Q(0)
    best = None
    for j in range(2):                       # edges with z_j fixed at an end
        o = 1-j
        for zj in zb[j]:
            # q(t) = W_jj zj^2 + 2 W_jo zj t + W_oo t^2, t in zb[o]
            t = -W[j][o]*zj/W[o][o]; t = min(max(t, zb[o][0]), zb[o][1])
            v = W[j][j]*zj*zj+2*W[j][o]*zj*t+W[o][o]*t*t
            best = v if best is None else min(best, v)
    return best


def check_parameters():
    """The table's rate coefficients (the inputs' `rates`) enclose the exact ones read from the
    SysML rates (clarity.rate_forms), term by term."""
    from clarity.rate_forms import rates
    r = rates(m.source); R = SPEC['rates']; bad = []
    def enc(name, stored, exact):
        if not (qf(stored[0]) <= exact[0] and exact[1] <= qf(stored[1])): bad.append(name)
    for i in range(r.n):
        enc(f'base{i}', R['base'][i], r.base[i]); enc(f'B{i}', R['B'][i], r.B[i])
        for j in range(r.n): enc(f'A{i}{j}', R['A'][i][j], r.A[i][j])
    if len(R['terms']) != len(r.terms): return bad+['terms']
    for k, (st, t) in enumerate(zip(R['terms'], r.terms)):
        if st['state'] != t.state or [tuple(x) for x in st['multiplier']] != list(t.multiplier): bad.append(f'term{k}')
        for i in range(r.n): enc(f'term{k}.{i}', st['coef'][i], t.coef[i])
    return bad


def check_scalar():
    e = SPEC['scalar']['edges']; rows = SPEC['scalar']['rows']; bad = []
    for i, r in enumerate(rows):
        a, b = qf(e[i]), qf(e[i+1])
        base, slope, err = (qf(r[0]), qf(r[1])), (qf(r[2]), qf(r[3])), qf(r[4])
        lo = lambda L: base[0]+slope[0]*(L-a); hi = lambda L: base[1]+slope[1]*(L-a)
        if not (lo(a) <= Pl.sqrt(a)[0] and lo(b) <= Pl.sqrt(b)[0]): bad.append(('lower', i))
        # tangent at L0 where 1/(2 sqrt L0) = slope: sqrt(L) <= sqrt(L0) + (L - L0)/(2 sqrt(L0))
        t = min(max(1/(4*float(slope[0])**2), float(a)), float(b)); L0 = Q.from_float(t); s0 = Pl.sqrt(L0)
        tan = lambda L: s0[1]+(L-L0)*(1/(2*s0[0]) if L >= L0 else 1/(2*s0[1]))
        if not all(tan(L) <= hi(L)+err for L in (a, b)): bad.append(('upper', i))
    return bad


def check_acceleration():
    Le = SPEC['edges']; n2 = len(Le[1])-1; rows = SPEC['acceleration_rows']; U = (Pl.U[0], Pl.U[1])
    bad = []; n = 0; skipped = 0
    for a in range(len(Le[0])-1):
        for b in range(n2):
            X1 = (qf(Le[0][a]), qf(Le[0][a+1])); X2 = (qf(Le[1][b]), qf(Le[1][b+1]))
            if not in_scope((X1, X2)): skipped += 1; continue
            r = rows[a*n2+b]; n += 1
            if r is None: bad.append(('missing', a, b)); continue
            Xh = Pl.hold_enclosure(X1, X2, U)   # the exact Picard enclosure of the whole hold
            for u in U:
                acc = Pl.acceleration(Xh, (u, u))
                for y in range(2):
                    lo = qf(r[4*y])+qf(r[4*y+2])*u; hi = qf(r[4*y+1])+qf(r[4*y+3])*u
                    if not (lo <= acc[y][0] and acc[y][1] <= hi): bad.append((a, b, y, float(u)))
    return bad, n, skipped


def read_payload():
    b = (HERE/f'payload/{_MODEL}.bin').read_bytes(); h = struct.unpack('<9Q', b[:72])
    n, nf, cells, functions, count = h[1], h[2] & 255, h[3], h[4], h[5]; ne = h[6:9]; o = 72; edges = []
    for j in range(3): edges.append(np.frombuffer(b, np.float64, ne[j], o)); o += 8*ne[j]
    offsets = np.frombuffer(b, np.uint64, cells+1, o); o += 8*(cells+1)
    indices = np.frombuffer(b, np.uint32, count, o); o += 4*count
    rows = np.frombuffer(b, np.float64, functions*(nf+2), o).reshape(functions, nf+2)
    return dict(edges=edges[:n], offsets=offsets, indices=indices, rows=rows, nf=nf)


def scalar_interval(L):
    e = SPEC['scalar']['edges']; j = min(len(e)-2, max(0, bisect.bisect_right(e, float((L[0]+L[1])/2))-1))
    if not (qf(e[j]) <= L[0] and L[1] <= qf(e[j+1])): raise ValueError('cell crosses a scalar interval')
    r = SPEC['scalar']['rows'][j]; ej = qf(e[j])
    base, slope, err = (qf(r[0]), qf(r[1])), (qf(r[2]), qf(r[3])), qf(r[4])
    # sqrt(L) in [ (base_lo - slope_lo ej) + slope_lo L,  (base_hi - slope_hi ej + err) + slope_hi L ]
    return (base[0]-slope[0]*ej, slope[0]), (base[1]-slope[1]*ej+err, slope[1])


def derived_constraints(L1, L2):
    """(c0, c1, c2, d): c0 + c1 L1 + c2 L2 + d u >= 0, the first-order Taylor safety constraints."""
    (s1l, s1lk), (s1h, s1hk) = scalar_interval(L1); (s2l, s2lk), (s2h, s2hk) = scalar_interval(L2)
    a, b1, c, b2 = Pl.a, Pl.b1, Pl.c, Pl.b2
    # f1 = a u - b1 sqrt(L1); f2 = c sqrt(L1) - b2 sqrt(L2); sqrt bounds affine in L (L >= 0)
    f1_lo = (-b1[1]*s1h, -b1[1]*s1hk, Q(0)); f1_hi = (-b1[0]*s1l, -b1[0]*s1lk, Q(0))
    f2_lo = (c[0]*s1l-b2[1]*s2h, c[0]*s1lk, -b2[1]*s2hk); f2_hi = (c[1]*s1h-b2[0]*s2l, c[1]*s1hk, -b2[0]*s2lk)
    g_lo, g_hi = (a[0], Q(0)), (a[1], Q(0))                # pump coefficient (u >= 0)
    Le = SPEC['edges']; n2 = len(Le[1])-1
    ia = bisect.bisect_right(Le[0], float((L1[0]+L1[1])/2))-1; ib = bisect.bisect_right(Le[1], float((L2[0]+L2[1])/2))-1
    acc = SPEC['acceleration_rows'][ia*n2+ib]
    lim = [(qf(v[0]), qf(v[1])) for v in SPEC['limits']]
    h = Pl.h; ctrl = set()
    for i in range(PIECES):
        x, y = h*i/PIECES, h*(i+1)/PIECES; ctrl.update(((x, x*x/2), ((x+y)/2, x*y/2), (y, y*y/2)))
    out = []
    for yi, (flo, fhi) in enumerate(((f1_lo, f1_hi), (f2_lo, f2_hi))):
        alo = (qf(acc[4*yi]), qf(acc[4*yi+2])); ahi = (qf(acc[4*yi+1]), qf(acc[4*yi+3]))
        for gw, aw in ctrl:
            cl = [gw*v for v in flo]; cl[0] += aw*alo[0]-lim[yi][0]; cl[1+yi] += 1
            out.append(tuple(cl)+(gw*g_lo[yi]+aw*alo[1],))
            ch = [-gw*v for v in fhi]; ch[0] += lim[yi][1]-aw*ahi[0]; ch[1+yi] -= 1
            out.append(tuple(ch)+(-(gw*g_hi[yi]+aw*ahi[1]),))
    return out


def check_cell_rows(task):
    a, b, L1, L2, stored = task
    U = (Pl.U[0], Pl.U[1]); pts = [(Q(1), x, y) for x in L1 for y in L2]
    rows = [(int(r[0]), tuple(qf(v) for v in r[1:])) for r in stored]
    val = lambda row, p: sum((v*x for v, x in zip(row, p)), Q(0))
    def mag(row, p):
        if all(v == 0 for v in row[1:]): return Q(0)
        return sum((abs(v*x) for v, x in zip(row, p)), Q(0))
    # the native evaluation error: GAMMA times the terms' magnitudes, plus, for a product that
    # underflows, its absolute rounding error (at most 2^-1075 each; the sums are exact there): 2^-1073
    # per product covers both products with the (1 + u) growth of the later additions
    def err(row, p):
        if all(v == 0 for v in row[1:]): return Q(0)
        return GAMMA*mag(row, p)+UNDER*(len(row)-1)
    fails = []
    for c in derived_constraints(L1, L2):
        d = c[3]; cf = c[:3]
        if d == 0:
            if all(val(cf, p) >= 0 for p in pts): continue
            if not any(k == 2 and all(val(r, p)+err(r, p) <= val(cf, p) for p in pts) for k, r in rows): fails.append('refusal')
            continue
        t = tuple(-v/d for v in cf)
        if d > 0:
            if all(val(t, p) <= U[0] for p in pts): continue
            if not any(k == 0 and all(val(r, p)-err(r, p) >= val(t, p) for p in pts) for k, r in rows): fails.append('lower')
        else:
            if all(val(t, p) >= U[1] for p in pts): continue
            if not any(k == 1 and all(val(r, p)+err(r, p) <= val(t, p) for p in pts) for k, r in rows): fails.append('upper')
    if not any(k == 0 and all(val(r, p)-err(r, p) >= U[0] for p in pts) for k, r in rows): fails.append('range-low')
    if not any(k == 1 and all(val(r, p)+err(r, p) <= U[1] for p in pts) for k, r in rows): fails.append('range-high')
    return (a, b, len(fails), fails[:1])


def check_rows(workers=None):
    import multiprocessing as mp
    P = read_payload(); E1, E2 = P['edges']; n2 = len(E2)-1; tasks = []; skipped = 0
    for key in range(len(P['offsets'])-1):
        a, b = divmod(key, n2)
        L1 = (qf(E1[a]), qf(E1[a+1])); L2 = (qf(E2[b]), qf(E2[b+1]))
        if not in_scope((L1, L2)): skipped += 1; continue
        stored = [P['rows'][P['indices'][i]] for i in range(int(P['offsets'][key]), int(P['offsets'][key+1]))]
        tasks.append((a, b, L1, L2, stored))
    with mp.get_context('fork').Pool(workers or __import__('clarity.workers', fromlist=['count']).count()) as pool: res = pool.map(check_cell_rows, tasks, chunksize=64)
    return [r for r in res if r[2]], len(res), skipped


def _recheck(task):
    import build_tanks_table as B
    ix, piece = task; return ix, B.check_cell(ix, piece)


def check_recovery(workers=None):
    import multiprocessing as mp
    import build_tanks_table as B
    man = json.loads((HERE/'manifest.json').read_text())['models'][_MODEL]; npz = HERE/f'payload/{_MODEL}-recovery.npz'
    if hashlib.sha256(npz.read_bytes()).hexdigest() != man['recovery_sha256']: return ['hash'], 0
    Z = np.load(npz); rec = json.loads((HERE/f'inputs/{_MODEL}-recovery-rows.json').read_text())
    B.setup(); P = read_payload(); B.G.update(edges=[np.array(e) for e in P['edges']]); n2 = len(P['edges'][1])-1; bad = []; tasks = []
    for key in range(len(Z['offsets'])-1):
        a, b = divmod(key, n2); stored = [tuple(v) for v in Z['pieces'][int(Z['offsets'][key]):int(Z['offsets'][key+1])]]
        recd = rec.get('%d,%d' % (a, b), [])
        if [(float(x[0]), float(x[1])) for x in recd] != [(float(x), float(y)) for x, y in stored]: bad.append(('mismatch', a, b)); continue
        for x in recd: tasks.append(((a, b), (x[0], x[1], [tuple(pp) for pp in x[2]])))
    with mp.get_context('fork').Pool(workers or __import__('clarity.workers', fromlist=['count']).count()) as pool: res = pool.map(_recheck, tasks, chunksize=64)
    return bad+[('piece fails', ix) for ix, ok in res if not ok], len(tasks)


if __name__ == '__main__':
    t0 = time.time(); w = __import__('clarity.workers', fromlist=['count']).count()
    if 'P' in sys.argv: print('P parameters:', check_parameters() or 'the table constants enclose the exact SysML ones', flush=True)
    if 'A' in sys.argv: b_ = check_scalar(); print('A sqrt rows:', len(SPEC['scalar']['rows']), 'intervals;', 'all verified' if not b_ else b_[:5], f'({time.time()-t0:.0f}s)', flush=True)
    if 'B' in sys.argv: b_, n, sk = check_acceleration(); print('B acceleration rows:', n, 'cells in scope,', sk, 'outside;', 'all verified' if not b_ else (len(b_), b_[:3]), f'({time.time()-t0:.0f}s)', flush=True)
    if 'C' in sys.argv: b_, n, sk = check_rows(w); print('C safety rows:', n, 'cells in scope,', sk, 'outside;', 'all implied' if not b_ else (len(b_), b_[:3]), f'({time.time()-t0:.0f}s)', flush=True)
    if 'D' in sys.argv: b_, n = check_recovery(w); print('D recovery pieces:', n, 'pieces;', 'all match and pass' if not b_ else b_[:3], f'({time.time()-t0:.0f}s)', flush=True)
