"""OFFLINE: the reactor lookup table with Taylor recovery rows, as
build_buck_table.py for the buck.

The first-order Taylor safety rows of every cell are kept unchanged (read from
the current payload). Each cell then gets its proven coolant pieces:
intervals [u_lo, u_hi] with which every state of the cell ends the hold inside
one of the recovery ellipsoids (clarity/cstr/taylor_recovery.py) by the
first-order Taylor prediction plus its remainder, with the previous coolant
equal to u. They are stored per cell in payload/reactor-recovery.npz (several
disjoint pieces may exist; the runtime uses those within the slew window).
The native payload keeps the safety rows unchanged.

End of the hold from the cell with coolant u: the box
    cell + h f(cell, u) + (h^2/2) x''(hold enclosure),
whose corners are affine in u; ellipsoid membership of a corner is convex in u,
so an interval is proven by checking its two ends, in exact rationals (Arb for
the reaction rate). An interval may be the union of overlapping intervals of
different ellipsoids (each u in it is inside one of them).
Usage: python build_reactor_table.py [--check]
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import itertools, json, math, struct, sys, hashlib, os, time
from pathlib import Path
import numpy as np
ROOT = casebpaths.REPO
for p in (ROOT,): sys.path.insert(0, str(p))
from fastq import Q
import clarity.cstr.taylor_recovery as TR
HERE = ROOT/'clarity/taylor_lookup'
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
from clarity.methods import only as _only
_MODEL = _only('exp-inverse')   # the model whose SysML properties choose this method (clarity.methods)

# the float prefilter's margins (Rounding-margins.json); the exact recheck decides
_RM = {k: float(__import__('fractions').Fraction(v)) for k, v in __import__('clarity.design', fromlist=['margins']).margins(_MODEL).items()
       if isinstance(v, str) and k in ('float_slack', 'interval_inset_absolute', 'interval_inset_width', 'piece_shrink', 'underflow_pad',
                                       'piece_minimum_width', 'piece_inset_absolute', 'piece_inset_relative')}

G = {}
MAGIC = 0x434c415249545933


def read_payload(path):
    b = Path(path).read_bytes(); h = struct.unpack('<9Q', b[:72])
    assert h[0] == MAGIC
    n, nf, cells, functions, count = h[1], h[2] & 255, h[3], h[4], h[5]; ne = h[6:9]; o = 72
    edges = []
    for j in range(3):
        edges.append(np.frombuffer(b, np.float64, ne[j], o)); o += 8*ne[j]
    offsets = np.frombuffer(b, np.uint64, cells+1, o); o += 8*(cells+1)
    indices = np.frombuffer(b, np.uint32, count, o); o += 4*count
    rows = np.frombuffer(b, np.float64, functions*(nf+2), o).reshape(functions, nf+2)
    return dict(n=n, nf=nf, flags=h[2], edges=edges[:n], offsets=offsets, indices=indices, rows=rows)


def setup():
    from clarity.cstr.model import ReactorModel
    model = ReactorModel()
    rec = TR.ReactorTaylorRecovery(model)
    s = rec.ellipses[0].s
    G.update(model=model, rec=rec, s=s, rate=TR.Rate(s['k0'], s['ea']),
             E=[(np.array([float(e.x0[0]), float(e.x0[1]), float(e.U0)]), np.array([[float(v) for v in r] for r in e.W])) for e in rec.ellipses])


def end_box(C, T):
    """Exact end box of the hold from the cell, as (lo, hi) per state with the
    coolant term separated: end_i(u) in [lo_i + h colU_i u, hi_i + h colU_i u]."""
    s, rate = G['s'], G['rate']
    U = s['U']
    X, _ = TR.hold_enclosure(s, rate, C, T, U)
    acc = TR.acceleration(s, rate, X, U)
    h = s['h']; h2 = h*h/2
    r = TR.imul(rate.over(T), C)
    out = []
    for i, xb in enumerate((C, T)):
        fn = TR.iadd(TR.ipt(s['base'][i]), TR.iscale(s['cols'][0][i], C), TR.iscale(s['cols'][1][i], T), TR.iscale(s['cols'][3][i], r))
        out.append((xb[0]+h*fn[0]+h2*acc[i][0], xb[1]+h*fn[1]+h2*acc[i][1]))
    return out, tuple(h*s['cols'][2][i] for i in range(2))


def inside_exact(e, box, gu, u):
    """Every corner of the end box (coolant u, previous coolant u) inside e."""
    u = Q(u)
    for a in box[0]:
        for b in box[1]:
            z = (a+gu[0]*u-e.x0[0], b+gu[1]*u-e.x0[1], u-e.U0)
            if e.value(z) > 1: return False
    return True


def float_interval(c, W, box, gu, lo, hi):
    """Coolants u in [lo, hi] with every end corner inside the ellipsoid (float)."""
    a, b = lo, hi
    for x in box[0]:
        for y in box[1]:
            # z(u) = z0 + u d
            z0 = np.array([x-c[0], y-c[1], -c[2]]); d = np.array([gu[0], gu[1], 1.0])
            A = d@W@d; B = 2*z0@W@d; Cc = z0@W@z0-1
            disc = B*B-4*A*Cc
            if disc < 0: return None
            r = math.sqrt(disc); u1, u2 = (-B-r)/(2*A), (-B+r)/(2*A)
            a, b = max(a, u1), min(b, u2)
            if a > b: return None
    return a, b


def cell(ix):
    edges = G['edges']; s = G['s']
    C = (Q.from_float(float(edges[0][ix[0]])), Q.from_float(float(edges[0][ix[0]+1])))
    T = (Q.from_float(float(edges[1][ix[1]])), Q.from_float(float(edges[1][ix[1]+1])))
    centre = np.array([float(sum(C))/2, float(sum(T))/2])
    near = [i for i, (c, W) in enumerate(G['E'])
            if float((np.r_[centre, c[2]]-c)[:2]@np.linalg.inv(np.linalg.inv(W)[:2, :2])@(np.r_[centre, c[2]]-c)[:2]) <= 1.2]
    if not near: return ix, None
    box, gu = end_box(C, T)
    fbox = [tuple(map(float, b)) for b in box]; fgu = tuple(map(float, gu))
    lo, hi = float(s['U'][0]), float(s['U'][1])
    ivs = []
    for i in near:
        c, W = G['E'][i]
        iv = float_interval(c, W, fbox, fgu, lo, hi)
        if iv is None: continue
        a, b = iv; w = b-a
        if w <= _RM['piece_minimum_width']: continue
        a, b = a+_RM['piece_inset_absolute']+_RM['piece_inset_relative']*w, b-_RM['piece_inset_absolute']-_RM['piece_inset_relative']*w
        e = G['rec'].ellipses[i]
        for _ in range(30):
            if a > b: break
            if inside_exact(e, box, gu, Q.from_float(a)) and inside_exact(e, box, gu, Q.from_float(b)):
                ivs.append((a, b, i)); break
            a, b = a+_RM['piece_shrink']*max(1, w), b-_RM['piece_shrink']*max(1, w)
    if not ivs: return ix, None
    # Connected components of the verified intervals (exact float comparisons).
    ivs.sort()
    comps = []; cur = [ivs[0][0], ivs[0][1], [ivs[0][2]]]
    for a, b, i in ivs[1:]:
        if a <= cur[1]: cur[1] = max(cur[1], b); cur[2].append(i)
        else: comps.append(cur); cur = [a, b, [i]]
    comps.append(cur)
    return ix, [(c[0], c[1], [p for p in ivs if p[2] in c[2]]) for c in comps]


def check_cell(ix, row):
    """Independent recheck of one cell's interval from the stored pieces."""
    edges = G['edges']
    C = (Q.from_float(float(edges[0][ix[0]])), Q.from_float(float(edges[0][ix[0]+1])))
    T = (Q.from_float(float(edges[1][ix[1]])), Q.from_float(float(edges[1][ix[1]+1])))
    box, gu = end_box(C, T)
    a, b, pieces = row
    pieces = sorted(pieces)
    if Q.from_float(pieces[0][0]) > Q.from_float(a) or Q.from_float(max(p[1] for p in pieces)) < Q.from_float(b): return False
    reach = Q.from_float(a)
    for pa, pb, i in pieces:
        if Q.from_float(pa) > reach: return False
        e = G['rec'].ellipses[i]
        if not (inside_exact(e, box, gu, Q.from_float(pa)) and inside_exact(e, box, gu, Q.from_float(pb))): return False
        reach = max(reach, Q.from_float(pb))
        if reach >= Q.from_float(b): return True
    return reach >= Q.from_float(b)


def main():
    import multiprocessing as mp
    t0 = time.time()
    setup()
    src = Path(os.environ.get('SAFETY_PAYLOAD', HERE/(f'payload/{_MODEL}.bin')))
    P = read_payload(src)
    assert P['nf'] == 3 and P['n'] == 2
    edges = [np.array(e) for e in P['edges']]
    G.update(edges=edges)
    shape = [len(e)-1 for e in edges]
    cells = list(itertools.product(*(range(n) for n in shape)))
    with mp.get_context('fork').Pool(__import__('clarity.workers', fromlist=['count']).count()) as pool:
        results = pool.map(cell, cells, chunksize=32)
    print('cells built', len(results), f'{time.time()-t0:.0f}s', flush=True)
    if '--probe' in sys.argv: return
    # Independent recheck of every stored piece.
    tasks = [(ix, c) for ix, r in results if r is not None for c in r]
    with mp.get_context('fork').Pool(__import__('clarity.workers', fromlist=['count']).count()) as pool:
        ok = pool.starmap(check_cell, tasks, chunksize=32)
    if not all(ok): raise SystemExit('recheck failed for %d pieces' % (len(ok)-sum(ok)))
    print('recheck passed', len(ok), f'{time.time()-t0:.0f}s', flush=True)
    # Recovery payload: per cell (row-major over the table cells), its proven coolant pieces.
    offsets = [0]; pieces = []; empty = 0
    for ix, r in results:
        if r is None: empty += 1
        else: pieces.extend((c[0], c[1]) for c in r)
        offsets.append(len(pieces))
    path = HERE/(f'payload/{_MODEL}-recovery.npz')
    with path.open('wb') as f:
        np.savez(f, edges0=edges[0], edges1=edges[1], offsets=np.asarray(offsets, np.int64), pieces=np.asarray(pieces, np.float64).reshape(-1, 2))
    json.dump({'%d,%d' % ix: [[c[0], c[1], [[a, b, i] for a, b, i in c[2]]] for c in r] for ix, r in results if r is not None},
              open(HERE/(f'inputs/{_MODEL}-recovery-rows.json'), 'w'))
    summary = dict(cells=len(results), cells_without_recovery_interval=empty, pieces=len(pieces))
    print(_MODEL, summary, flush=True)
    m = json.loads((HERE/'manifest.json').read_text())
    m['models'][_MODEL].update(recovery_rows='per-cell first-order Taylor recovery pieces (union of ellipsoids), payload/'+_MODEL+'-recovery.npz',
        cells_without_recovery_interval=empty, recovery_pieces=len(pieces), recovery_sha256=sha(path),
        recovery_source_sha256=sha(HERE/(f'inputs/{_MODEL}-recovery-region.json')))
    m['files'] = {str(q.relative_to(HERE)): sha(q) for q in sorted(HERE.rglob('*')) if q.is_file() and q.relative_to(HERE).parts[0] in ('payload', 'inputs')}
    m.pop('runtime_sources', None); m.pop('original_sources', None); m.pop('retained_motor_sources', None)
    (HERE/'manifest.json').write_text(json.dumps(m, indent=2)+'\n')
    print('done', f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
