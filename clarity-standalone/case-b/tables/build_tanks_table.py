"""OFFLINE: Taylor recovery pieces for the tanks table, as
build_reactor_table.py for the reactor. The table's first-order Taylor safety
rows are unchanged. Each cell gets its proven pump-voltage pieces: intervals
[u_lo, u_hi] with which every state of the cell ends the hold inside one of the
recovery ellipsoids (clarity/prepared_devices/tanks_taylor_recovery.py) by the
first-order Taylor prediction x + h f(x, u) plus its remainder.

End box of the hold from the cell (exact, tanks_plant enclosures):
  L1+ in [L1lo + h (a_lo u - b1_hi s1_hi) - R1, L1hi + h (a_hi u - b1_lo s1_lo) + R1]   (u >= 0)
  L2+ in [L2lo + h (c_lo s1_lo - b2_hi s2_hi) - R2, L2hi + h (c_hi s1_hi - b2_lo s2_lo) + R2]
with R the remainder over a Picard enclosure for u anywhere in the SysML input range. The
corners are affine in u and membership is convex in u, so a piece is proven
by its two ends. Stored in payload/tanks-recovery.npz (hash in the manifest);
pieces with their ellipsoid indices in inputs/tanks-recovery-rows.json.
Usage: python build_tanks_table.py"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import itertools, json, math, struct, sys, hashlib, os, time
from pathlib import Path
import numpy as np
ROOT = casebpaths.REPO
sys.path.insert(0, str(ROOT))
from fastq import Q
HERE = ROOT/'clarity/taylor_lookup'
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
from clarity.methods import only as _only
_MODEL = _only('concave')   # the model whose SysML properties choose this method (clarity.methods)

# the float prefilter's margins (Rounding-margins.json); the exact recheck decides
_RM = {k: float(__import__('fractions').Fraction(v)) for k, v in __import__('clarity.design', fromlist=['margins']).margins(_MODEL).items()
       if isinstance(v, str) and k in ('float_slack', 'interval_inset_absolute', 'interval_inset_width', 'piece_shrink', 'underflow_pad',
                                       'piece_minimum_width', 'piece_inset_absolute', 'piece_inset_relative')}

G = {}
MAGIC = 0x434c415249545933


def read_payload(path):
    b = Path(path).read_bytes(); h = struct.unpack('<9Q', b[:72])
    n, nf, cells, functions, count = h[1], h[2] & 255, h[3], h[4], h[5]; ne = h[6:9]; o = 72; edges = []
    for j in range(3): edges.append(np.frombuffer(b, np.float64, ne[j], o)); o += 8*ne[j]
    offsets = np.frombuffer(b, np.uint64, cells+1, o); o += 8*(cells+1)
    indices = np.frombuffer(b, np.uint32, count, o); o += 4*count
    rows = np.frombuffer(b, np.float64, functions*(nf+2), o).reshape(functions, nf+2)
    return dict(n=n, nf=nf, edges=edges[:n], offsets=offsets, indices=indices, rows=rows)


def setup():
    from clarity.prepared_devices.models import DeviceModel
    from clarity.prepared_devices.tanks_plant import TanksPlant
    from clarity.prepared_devices.tanks_taylor_recovery import TanksTaylorRecovery
    m = DeviceModel(_MODEL); P = TanksPlant(m); rec = TanksTaylorRecovery(m)
    G.update(P=P, rec=rec, E=[(np.array([float(v) for v in e.x0]), np.array([[float(v) for v in r] for r in e.W])) for e in rec.ellipses])


def end_box(L1, L2):
    """((lo const, lo u-slope, hi const, hi u-slope) for L1+, (lo, hi) for L2+)."""
    P = G['P']; U = P.U; h = P.h
    rem = P.piece_remainder_h(L1, L2, U)
    s1, s2 = P.s_over(L1), P.s_over(L2)
    e1 = (L1[0]-h*P.b1[1]*s1[1]-rem[0], h*P.a[0], L1[1]-h*P.b1[0]*s1[0]+rem[0], h*P.a[1])
    e2 = (L2[0]+h*(P.c[0]*s1[0]-P.b2[1]*s2[1])-rem[1], L2[1]+h*(P.c[1]*s1[1]-P.b2[0]*s2[0])+rem[1])
    return e1, e2


def corners_at(e1, e2, u):
    u = Q(u); return [(c1, c2) for c1 in (e1[0]+e1[1]*u, e1[2]+e1[3]*u) for c2 in e2]


def inside_exact(ell, e1, e2, u):
    return all(ell.value((a-ell.x0[0], b-ell.x0[1])) <= 1 for a, b in corners_at(e1, e2, u))


def float_interval(x0, W, e1, e2, lo, hi):
    a, b = lo, hi
    for (c1, d1) in ((float(e1[0]), float(e1[1])), (float(e1[2]), float(e1[3]))):
        for c2 in map(float, e2):
            z0 = np.array([c1-x0[0], c2-x0[1]]); d = np.array([d1, 0.0])
            A = d@W@d; B = 2*z0@W@d; C = z0@W@z0-1
            if A == 0:
                if C > 0: return None
                continue
            disc = B*B-4*A*C
            if disc < 0: return None
            r = math.sqrt(disc); a, b = max(a, (-B-r)/(2*A)), min(b, (-B+r)/(2*A))
            if a > b: return None
    return a, b


def cell(ix):
    edges = G['edges']; P = G['P']
    L1 = (Q.from_float(float(edges[0][ix[0]])), Q.from_float(float(edges[0][ix[0]+1])))
    L2 = (Q.from_float(float(edges[1][ix[1]])), Q.from_float(float(edges[1][ix[1]+1])))
    c = np.array([float(sum(L1))/2, float(sum(L2))/2])
    near = [i for i, (x0, W) in enumerate(G['E']) if float((c-x0)@W@(c-x0)) <= 1.3]
    if not near: return ix, None
    try: e1, e2 = end_box(L1, L2)
    except ValueError: return ix, None
    lo, hi = float(P.U[0]), float(P.U[1]); ivs = []
    for i in near:
        x0, W = G['E'][i]; iv = float_interval(x0, W, e1, e2, lo, hi)
        if iv is None: continue
        a, b = iv; w = b-a
        if w <= _RM['piece_minimum_width']: continue
        a, b = a+_RM['piece_inset_absolute']+_RM['piece_inset_relative']*w, b-_RM['piece_inset_absolute']-_RM['piece_inset_relative']*w; ell = G['rec'].ellipses[i]
        for _ in range(30):
            if a > b: break
            if inside_exact(ell, e1, e2, Q.from_float(a)) and inside_exact(ell, e1, e2, Q.from_float(b)): ivs.append((a, b, i)); break
            a, b = a+_RM['piece_shrink']*max(1, w), b-_RM['piece_shrink']*max(1, w)
    if not ivs: return ix, None
    ivs.sort(); comps = []; cur = [ivs[0][0], ivs[0][1], [ivs[0][2]]]
    for a, b, i in ivs[1:]:
        if a <= cur[1]: cur[1] = max(cur[1], b); cur[2].append(i)
        else: comps.append(cur); cur = [a, b, [i]]
    comps.append(cur)
    return ix, [(c_[0], c_[1], [p for p in ivs if p[2] in c_[2]]) for c_ in comps]


def check_cell(ix, row):
    edges = G['edges']
    L1 = (Q.from_float(float(edges[0][ix[0]])), Q.from_float(float(edges[0][ix[0]+1])))
    L2 = (Q.from_float(float(edges[1][ix[1]])), Q.from_float(float(edges[1][ix[1]+1])))
    e1, e2 = end_box(L1, L2); a, b, pieces = row; pieces = sorted(pieces); reach = Q.from_float(a)
    if Q.from_float(pieces[0][0]) > reach: return False
    for pa, pb, i in pieces:
        if Q.from_float(pa) > reach: return False
        ell = G['rec'].ellipses[i]
        if not (inside_exact(ell, e1, e2, Q.from_float(pa)) and inside_exact(ell, e1, e2, Q.from_float(pb))): return False
        reach = max(reach, Q.from_float(pb))
        if reach >= Q.from_float(b): return True
    return reach >= Q.from_float(b)


def main():
    import multiprocessing as mp
    t0 = time.time(); setup()
    P_ = read_payload(HERE/(f'payload/{_MODEL}.bin')); edges = [np.array(e) for e in P_['edges']]; G.update(edges=edges)
    cells = list(itertools.product(*(range(len(e)-1) for e in edges)))
    with mp.get_context('fork').Pool(__import__('clarity.workers', fromlist=['count']).count()) as pool:
        results = pool.map(cell, cells, chunksize=64)
    print('cells built', len(results), f'{time.time()-t0:.0f}s', flush=True)
    tasks = [(ix, c) for ix, r in results if r is not None for c in r]
    with mp.get_context('fork').Pool(__import__('clarity.workers', fromlist=['count']).count()) as pool:
        ok = pool.starmap(check_cell, tasks, chunksize=64)
    if not all(ok): raise SystemExit('recheck failed for %d pieces' % (len(ok)-sum(ok)))
    print('recheck passed', len(ok), f'{time.time()-t0:.0f}s', flush=True)
    offsets = [0]; pieces = []; empty = 0
    for ix, r in results:
        if r is None: empty += 1
        else: pieces.extend((c[0], c[1]) for c in r)
        offsets.append(len(pieces))
    path = HERE/(f'payload/{_MODEL}-recovery.npz')
    with path.open('wb') as f:
        np.savez(f, edges0=edges[0], edges1=edges[1], offsets=np.asarray(offsets, np.int64), pieces=np.asarray(pieces, np.float64).reshape(-1, 2))
    json.dump({'%d,%d' % ix: [[c[0], c[1], [[a, b, i] for a, b, i in c[2]]] for c in r] for ix, r in results if r is not None}, open(HERE/(f'inputs/{_MODEL}-recovery-rows.json'), 'w'))
    m = json.loads((HERE/'manifest.json').read_text())
    m['models'][_MODEL].update(recovery_rows='per-cell first-order Taylor recovery pieces (union of ellipsoids), payload/'+_MODEL+'-recovery.npz',
        cells_without_recovery_interval=empty, recovery_pieces=len(pieces), recovery_sha256=sha(path),
        recovery_source_sha256=sha(HERE/(f'inputs/{_MODEL}-recovery-region.json')))
    m['files'] = {str(q.relative_to(HERE)): sha(q) for q in sorted(HERE.rglob('*')) if q.is_file() and q.relative_to(HERE).parts[0] in ('payload', 'inputs')}
    m.pop('runtime_sources', None); m.pop('original_sources', None); m.pop('retained_motor_sources', None)
    (HERE/'manifest.json').write_text(json.dumps(m, indent=2)+'\n')
    print(_MODEL, dict(cells=len(results), cells_without_recovery_interval=empty, pieces=len(pieces)), f'done {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
