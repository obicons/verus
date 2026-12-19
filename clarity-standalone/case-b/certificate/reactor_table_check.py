"""Independent exact checks of the reactor table inputs, from the
SysML source, in exact rationals with Arb enclosures of k(T) = k0 exp(-Ea/T):

A. scalar rows: on every temperature interval [e_i, e_i+1] the stored line
   v(T) = base + slope (T - e_i) (interval coefficients) and error satisfy
   v.lo(T) - error <= k(T) <= v.hi(T). k is convex for T < Ea/2, so the upper
   bound holds iff it holds at both ends; the lower bound holds if the tangent
   at an interior point (k(T) >= tangent) lies above v.lo - error at both ends.
B. acceleration rows: for every state cell and both coolant limits, the stored
   affine-in-u bounds contain y'' = J(x) f(x, u) over an exact Picard
   enclosure of the whole hold from the cell (coolant anywhere in its range).
   y'' is affine in u for each x, so the two coolant limits suffice.
Usage: python reactor_table_check.py [A] [B] [--cells N]"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from clarity.methods import only as _only
_MODEL = _only('exp-inverse')   # the model whose SysML properties choose this method (clarity.methods)
import sys, json, time, os
from pathlib import Path
from fastq import Q
from flint import arb, fmpq, ctx
from clarity.cstr.model import ReactorModel
from clarity.cstr.reactor_exact import Model

ROOT = casebpaths.REPO; SPEC = json.loads((ROOT/f'clarity/taylor_lookup/inputs/{_MODEL}.json').read_text())
m = ReactorModel(); M = Model(m)
qf = lambda v: Q.from_float(float(v))


def arbq(x): x = Q(x); return arb(fmpq(int(x.numerator), int(x.denominator)))
def ends(a): return Q(str(a.lower().fmpq())), Q(str(a.upper().fmpq()))


def k_and_dk(T):
    old = ctx.prec; ctx.prec = 256
    try:
        k = arbq(M.k0)*(-arbq(M.ea)/arbq(T)).exp(); dk = k*arbq(M.ea)/(arbq(T)*arbq(T))
        return ends(k), ends(dk)
    finally: ctx.prec = old


def check_scalar():
    e = SPEC['scalar']['edges']; rows = SPEC['scalar']['rows']; bad = []
    require = lambda c, msg: bad.append(msg) if not c else None
    for i, r in enumerate(rows):
        a, b = qf(e[i]), qf(e[i+1]); w = b-a
        base, slope, err = (qf(r[0]), qf(r[1])), (qf(r[2]), qf(r[3])), qf(r[4])
        hi = lambda T: base[1]+slope[1]*(T-a); lo = lambda T: base[0]+slope[0]*(T-a)
        require(M.k(a)[1] <= hi(a) and M.k(b)[1] <= hi(b), f'upper fails on interval {i}')
        # tangent at the point where k' equals the line slope (approximately; any point is sound)
        # Tangent point where k'(T0) = slope (Newton in binary64; any T0 in the interval is sound).
        import math
        t, ka, ea_ = float(a+w/2), float(M.k0), float(M.ea)
        for _ in range(30):
            kk = ka*math.exp(-ea_/t); d1 = kk*ea_/t**2; d2 = d1*(ea_/t**2-2/t)
            t = min(max(t-(d1-float(slope[0]))/d2, float(a)), float(b))
        T0 = Q.from_float(t)
        (kl, kh), (dl, dh) = k_and_dk(T0)
        tan_lo = lambda T: kl+(dl if T >= T0 else dh)*(T-T0)
        require(all(tan_lo(T) >= lo(T)-err for T in (a, b)), f'lower fails on interval {i}')
    return bad


def check_acceleration(limit=None):
    Ce, Te = SPEC['edges']; nT = len(Te)-1; rows = SPEC['acceleration_rows']
    U = (Q(m.exact_limits.input[0]), Q(m.exact_limits.input[1]))   # the SysML coolant range
    bad = []; n = 0
    for a in range(len(Ce)-1):
        for b in range(nT):
            if limit is not None and n >= limit: return bad, n
            idx = a*nT+b; r = rows[idx]; n += 1
            if r is None: continue
            C = (qf(Ce[a]), qf(Ce[a+1])); T = (qf(Te[b]), qf(Te[b+1]))
            X = M.hold_enclosure(C, T, U)   # the exact Picard enclosure of the whole hold
            for u in U:
                acc = M.acceleration(X, (u, u))
                for y in range(2):
                    lo = qf(r[4*y])+qf(r[4*y+2])*u; hi = qf(r[4*y+1])+qf(r[4*y+3])*u
                    if not (lo <= acc[y][0] and acc[y][1] <= hi):
                        bad.append((idx, y, float(u), float(lo), float(acc[y][0]), float(acc[y][1]), float(hi)))
    return bad, n


if __name__ == '__main__':
    t0 = time.time(); lim = int(sys.argv[sys.argv.index('--cells')+1]) if '--cells' in sys.argv else None
    if 'A' in sys.argv:
        bad = check_scalar(); print('A scalar rows:', 'all', len(SPEC['scalar']['rows']), 'intervals verified' if not bad else f'{len(bad)} failures, e.g. {bad[:3]}', f'({time.time()-t0:.0f}s)', flush=True)
    if 'B' in sys.argv:
        bad, n = check_acceleration(lim)
        print('B acceleration rows:', n, 'cells checked;', 'all verified' if not bad else f'{len(bad)} failures, e.g. {bad[:3]}', f'({time.time()-t0:.0f}s)', flush=True)


# ---------------------------------------------------------------- C. safety rows
# Rows are [kind, v0, vC, vT, vCT]: value v(x) = v0 + vC C + vT T + vCT C T, kind 0
# u >= v, kind 1 u <= v, kind 2 refuse where v < 0. Within a cell every row and
# every derived constraint is bilinear in (C, T), so differences are checked at
# the 4 cell corners; the native binary64 evaluation error is bounded by GAMMA
# times the sum of the terms' magnitudes (also maximal at the corners).
GAMMA = Q(8, 2**53-8)
UNDER = Q(1, 2**1073)   # the absolute rounding allowance of one underflowing product (see err)
from clarity.design import load as _design
PIECES = int(_design(_MODEL)['tables']['hold_subdivisions'])   # the table method's hold pieces (design file)


def read_payload():
    import struct, numpy as np
    b = (ROOT/f'clarity/taylor_lookup/payload/{_MODEL}.bin').read_bytes(); h = struct.unpack('<9Q', b[:72])
    n, nf, cells, functions, count = h[1], h[2] & 255, h[3], h[4], h[5]; ne = h[6:9]; o = 72; edges = []
    for j in range(3): edges.append(np.frombuffer(b, np.float64, ne[j], o)); o += 8*ne[j]
    offsets = np.frombuffer(b, np.uint64, cells+1, o); o += 8*(cells+1)
    indices = np.frombuffer(b, np.uint32, count, o); o += 4*count
    rows = np.frombuffer(b, np.float64, functions*(nf+2), o).reshape(functions, nf+2)
    return dict(edges=edges[:n], offsets=offsets, indices=indices, rows=rows)


def derived_constraints(C, T):
    """Exact first-order Taylor safety constraints of one cell: (kind, c) with
    c = (c0, cC, cT, cCT, d): c0 + cC C + cT T + cCT C T + d u >= 0."""
    e = SPEC['scalar']['edges']; j = min(len(e)-2, max(0, __import__('bisect').bisect_right(e, float((T[0]+T[1])/2))-1))
    if not (qf(e[j]) <= T[0] and T[1] <= qf(e[j+1])): raise ValueError('cell crosses a scalar interval')
    r = SPEC['scalar']['rows'][j]; ej = qf(e[j]); base = (qf(r[0]), qf(r[1])); slope = (qf(r[2]), qf(r[3])); err = qf(r[4])
    # r = k C with k in [lin_lo - err, lin_hi], lin = base + slope (T - ej), C >= 0:
    rlo = (Q(0), base[0]-slope[0]*ej-err, Q(0), slope[0])      # coefficients on (1, C, T, CT)
    rhi = (Q(0), base[1]-slope[1]*ej, Q(0), slope[1])
    b0, cl = M.base, M.cols
    def aff(const, cC, cT, rate, rc): return tuple(v+rc*w for v, w in zip((const, cC, cT, Q(0)), rate))
    fC_lo = aff(b0[0], cl[0][0], Q(0), rhi if cl[3][0] < 0 else rlo, cl[3][0])
    fC_hi = aff(b0[0], cl[0][0], Q(0), rlo if cl[3][0] < 0 else rhi, cl[3][0])
    fT_lo = aff(b0[1], Q(0), cl[1][1], rlo if cl[3][1] > 0 else rhi, cl[3][1])
    fT_hi = aff(b0[1], Q(0), cl[1][1], rhi if cl[3][1] > 0 else rlo, cl[3][1])
    g = (Q(0), cl[2][1])                                          # coolant coefficient of each balance
    lim = [(qf(SPEC['limits'][0][0]), qf(SPEC['limits'][0][1])), (qf(SPEC['limits'][1][0]), qf(SPEC['limits'][1][1]))]
    Ce, Te = SPEC['edges']; nT = len(Te)-1
    a_ = int(round(float(C[0])/float(qf(Ce[1])-qf(Ce[0])))); b_ = __import__('bisect').bisect_left(Te, float(T[0]))
    acc = SPEC['acceleration_rows'][a_*nT+b_]
    h = M.h; out = []
    ctrl = set()
    for i in range(PIECES):
        a, b = h*i/PIECES, h*(i+1)/PIECES
        ctrl.update(((a, a*a/2), ((a+b)/2, a*b/2), (b, b*b/2)))
    for y, (flo, fhi) in enumerate(((fC_lo, fC_hi), (fT_lo, fT_hi))):
        alo = (qf(acc[4*y]), qf(acc[4*y+2])); ahi = (qf(acc[4*y+1]), qf(acc[4*y+3]))
        for gw, aw in ctrl:
            # lower limit: y + gw (f_lo + g u) + aw (alo0 + alo1 u) - L >= 0
            c = [gw*v for v in flo]; c[0] += aw*alo[0]-lim[y][0]; c[1+y] += 1
            out.append(tuple(c)+(gw*g[y]+aw*alo[1],))
            # upper limit: U - y - gw (f_hi + g u) - aw (ahi0 + ahi1 u) >= 0
            c = [-gw*v for v in fhi]; c[0] += lim[y][1]-aw*ahi[0]; c[1+y] -= 1
            out.append(tuple(c)+(-(gw*g[y]+aw*ahi[1]),))
    return out


def corners(C, T): return [(Q(1), c, t, c*t) for c in C for t in T]


def check_cell_rows(task):
    a, b, C, T, stored = task
    U = (qf(SPEC['action'][0]), qf(SPEC['action'][1]))
    pts = corners(C, T)
    rows = [(int(r[0]), tuple(qf(v) for v in r[1:])) for r in stored]
    def val(row, p): return sum((v*x for v, x in zip(row, p)), Q(0))
    def mag(row, p):
        # native: v = r0, then v += r_j * feature_j; exact when every r_j (j >= 1) is 0
        if all(v == 0 for v in row[1:]): return Q(0)
        return sum((abs(v*x) for v, x in zip(row, p)), Q(0))
    # the native evaluation error: GAMMA times the terms' magnitudes, plus, for a product that
    # underflows, its absolute rounding error (at most 2^-1075 each; the sums are exact there), the
    # feature C T's own included, which the coefficient vCT scales: 2^-1073 per product and |vCT| 2^-1073
    # for the feature cover them with the (1 + u) growth of the later additions
    def err(row, p):
        if all(v == 0 for v in row[1:]): return Q(0)
        return GAMMA*mag(row, p)+UNDER*(len(row)-1+abs(row[3]))
    # every stored lower row must be evaluable: native value within GAMMA*mag of exact
    fails = []
    for c in derived_constraints(C, T):
        d = c[4]; cf = c[:4]
        if d == 0:
            if all(val(cf, p) >= 0 for p in pts): continue
            # needs a refusing row rho with rho - cf <= 0 at the corners (native error included)
            if not any(k == 2 and all(val(r, p)+err(r, p) <= val(cf, p) for p in pts) for k, r in rows):
                fails.append(('refusal', c)); 
            continue
        target = tuple(-v/d for v in cf)          # u >= target (d > 0) or u <= target (d < 0)
        if d > 0:
            if all(val(target, p) <= U[0] for p in pts): continue           # implied by the coolant range
            if not any(k == 0 and all(val(r, p)-err(r, p) >= val(target, p) for p in pts) for k, r in rows):
                fails.append(('lower', c))
        else:
            if all(val(target, p) >= U[1] for p in pts): continue
            if not any(k == 1 and all(val(r, p)+err(r, p) <= val(target, p) for p in pts) for k, r in rows):
                fails.append(('upper', c))
    # the coolant range rows themselves
    if not any(k == 0 and all(val(r, p)-err(r, p) >= U[0] for p in pts) for k, r in rows): fails.append(('range-low', None))
    if not any(k == 1 and all(val(r, p)+err(r, p) <= U[1] for p in pts) for k, r in rows): fails.append(('range-high', None))
    return (a, b, len(fails), fails[:1])


def check_rows(limit=None, workers=None):
    import multiprocessing as mp
    P = read_payload(); Ce, Te = P['edges']; nT = len(Te)-1; tasks = []
    for key in range(len(P['offsets'])-1):
        if limit is not None and key >= limit: break
        a, b = divmod(key, nT)
        stored = [P['rows'][P['indices'][i]] for i in range(int(P['offsets'][key]), int(P['offsets'][key+1]))]
        tasks.append((a, b, (qf(Ce[a]), qf(Ce[a+1])), (qf(Te[b]), qf(Te[b+1])), stored))
    with mp.get_context('fork').Pool(workers or __import__('clarity.workers', fromlist=['count']).count()) as pool:
        res = pool.map(check_cell_rows, tasks, chunksize=64)
    bad = [r for r in res if r[2]]
    return bad, len(res)


if __name__ == '__main__' and 'C' in sys.argv:
    t0 = time.time(); lim = int(sys.argv[sys.argv.index('--cells')+1]) if '--cells' in sys.argv else None
    bad, n = check_rows(lim, __import__('clarity.workers', fromlist=['count']).count())
    print('C safety rows:', n, 'cells;', 'every derived first-order Taylor constraint implied by a stored row' if not bad else f'{len(bad)} cells fail, e.g. {[(x[0], x[1], x[3][0][0]) for x in bad[:5]]}', f'({time.time()-t0:.0f}s)', flush=True)


# ------------------------------------------------------- D. recovery pieces
# The pieces the runtime loads (payload/reactor-recovery.npz, hash-bound in the
# lookup manifest) must equal the recorded pieces, and every piece is rechecked
# exactly: every corner of the cell's end-of-hold box (first-order Taylor plus
# remainder), with previous coolant = u, is inside the piece's ellipsoid at both
# ends of the piece (convex in u); overlapping pieces cover the stored interval.
def _recheck_piece(task):
    sys.path.insert(0, str(casebpaths.CASE_B/'tables'))
    import build_reactor_table as B
    ix, piece = task
    return ix, B.check_cell(ix, piece)


def check_recovery(workers=None):
    import numpy as np, hashlib, multiprocessing as mp
    sys.path.insert(0, str(casebpaths.CASE_B/'tables'))
    import build_reactor_table as B
    d = ROOT/'clarity/taylor_lookup'; man = json.loads((d/'manifest.json').read_text())['models'][_MODEL]
    npz = d/f'payload/{_MODEL}-recovery.npz'
    if hashlib.sha256(npz.read_bytes()).hexdigest() != man['recovery_sha256']: return ['recovery payload hash differs from the manifest'], 0
    Z = np.load(npz); rec = json.loads((d/f'inputs/{_MODEL}-recovery-rows.json').read_text())
    B.setup(); P = read_payload(); B.G.update(edges=[np.array(e) for e in P['edges']])
    nT = len(P['edges'][1])-1; bad = []; tasks = []
    for key in range(len(Z['offsets'])-1):
        a, b = divmod(key, nT); stored = [tuple(v) for v in Z['pieces'][int(Z['offsets'][key]):int(Z['offsets'][key+1])]]
        recd = rec.get('%d,%d' % (a, b), [])
        if [(float(x[0]), float(x[1])) for x in recd] != [(float(x), float(y)) for x, y in stored]: bad.append(('mismatch', a, b)); continue
        for x in recd: tasks.append(((a, b), (x[0], x[1], [tuple(pp) for pp in x[2]])))
    with mp.get_context('fork').Pool(workers or __import__('clarity.workers', fromlist=['count']).count()) as pool:
        res = pool.map(_recheck_piece, tasks, chunksize=32)
    bad += [('piece fails', ix) for ix, ok in res if not ok]
    return bad, len(tasks)


if __name__ == '__main__' and 'D' in sys.argv:
    t0 = time.time(); bad, n = check_recovery(__import__('clarity.workers', fromlist=['count']).count())
    print('D recovery pieces:', n, 'pieces;', 'all match the loaded payload and pass the exact recheck' if not bad else f'{len(bad)} failures, e.g. {bad[:3]}', f'({time.time()-t0:.0f}s)', flush=True)
