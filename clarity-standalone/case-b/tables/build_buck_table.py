"""OFFLINE: the buck lookup table with its recovery rows, as
build_recovery_tables.py for the pendulum and motor.

Grid: the recovery region bounding box (its upper edges from the SysML safety bounds, the current's moved inside
its strict bound by the design's margin; its lower edges the design's box_lower),
the design's recovery_grid cells (section tables); outside the grid the table refuses (cell-local, no global rows).
Per cell: the first-order Taylor safety rows (current and voltage over the hold,
pruned to the cell), then either one duty interval [u_lo, u_hi] with which every
state of the cell ends the hold inside the recovery region by the first-order
Taylor prediction plus its remainder, or an affine band u = K.x + t (the backup
gain), or one refusing row. Both ends are checked in exact rationals at every
cell corner (the condition is convex in the state and in the duty)."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import itertools, json, math, struct, sys, hashlib, os
from pathlib import Path
import numpy as np
ROOT = casebpaths.REPO
for p in (ROOT, ROOT/'rl', ROOT/'sysml-models'): sys.path.insert(0, str(p))
from fastq import Q
from clarity.taylor_lookup import prepare
HERE = ROOT/'clarity/taylor_lookup'
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
G = {}


from clarity.methods import only as _only
_MODEL = _only('offset')   # the model whose SysML properties choose this method (clarity.methods)

# the float prefilter's margins (Rounding-margins.json); the exact recheck decides
_RM = {k: float(__import__('fractions').Fraction(v)) for k, v in __import__('clarity.design', fromlist=['margins']).margins(_MODEL).items()
       if isinstance(v, str) and k in ('float_slack', 'interval_inset_absolute', 'interval_inset_width', 'piece_shrink', 'underflow_pad',
                                       'piece_minimum_width', 'piece_inset_absolute', 'piece_inset_relative')}

def setup():
    from clarity.prepared_devices.models import DeviceModel
    import clarity.prepared_devices.buck_taylor_recovery as BR
    rec = BR.BuckTaylorRecovery(DeviceModel(_MODEL))
    f = lambda m: np.array([[float(v) for v in r] for r in m])
    G.update(rec=rec, BR=BR, M=f(rec.M), N=np.array([float(v) for v in rec.N]), A=f(rec.A), B=np.array([float(v) for v in rec.B]),
             R=f(rec.R), dM=f(rec.dM), dN=np.array([float(v) for v in rec.dN]), W=f(BR.W), sqrtW=np.array([float(v) for v in rec.sqrtW]),
             base=float(1-BR.ETA-rec.native), X0=np.array([float(v) for v in rec.X0]), U0=float(BR.U0),
             K=np.array([float(v) for v in BR.K]), lo=float(rec.duty[0]), hi=float(rec.duty[1]))


def ff_pairs(xs, us):
    """Float prefilter: every corner x with its own duty u ends inside (with margin)."""
    left = G['base']
    for x, u in zip(xs, us):
        z = x-G['X0']; w = u-G['U0']
        rem = G['sqrtW']@(G['R']@np.abs(G['A']@z+G['B']*w)+G['dM']@np.abs(z)+G['dN']*abs(w))
        left = min(left, G['base']-rem*(1+_RM['float_slack']))
    if left <= 0: return False
    for x, u in zip(xs, us):
        e = G['M']@(x-G['X0'])+G['N']*(u-G['U0'])
        if float(np.sqrt(max(0., e@G['W']@e))) > left*(1-_RM['float_slack']): return False
    return True


def ff_scan(xs, U):
    """ff_pairs for every row of U (each row one duty per corner) at once."""
    Z = xs-G['X0']; Wd = U-G['U0']
    X = np.abs((Z@G['A'].T)[None, :, :]+Wd[:, :, None]*G['B'][None, None, :])
    rem = (X@G['R'].T)@G['sqrtW']+((np.abs(Z)@G['dM'].T)@G['sqrtW'])[None, :]+np.abs(Wd)*float(G['dN']@G['sqrtW'])
    left = G['base']-np.max(rem, axis=1)*(1+_RM['float_slack'])
    E = (Z@G['M'].T)[None, :, :]+Wd[:, :, None]*G['N'][None, None, :]
    q = np.einsum('nci,ij,ncj->nc', E, G['W'], E)
    return (left > 0) & np.all(np.sqrt(np.maximum(q, 0.)) <= (left*(1-_RM['float_slack']))[:, None], axis=1)


def fe_pairs(xs, us):
    """Exact, as the checker: left = min over corners; every end inside."""
    rec, BR = G['rec'], G['BR']
    xs = [tuple(Q.from_float(float(v)) for v in x) for x in xs]
    left = min(rec._left(x, u) for x, u in zip(xs, us))
    if left <= 0: return False
    return all(BR.value(rec.end(x, u)) <= left*left for x, u in zip(xs, us))


def search(feasible, lo, hi, scan=None):
    """scan: the float test of an array of values at once (the same test, vectorized)."""
    us = np.linspace(lo, hi, 801); ok = list(us[scan(us)]) if scan is not None else [u for u in us if feasible(u)]
    if not ok: return None
    a, b = min(ok), max(ok)
    def edge(inside, outside):
        for _ in range(50):
            mid = (inside+outside)/2
            inside, outside = (mid, outside) if feasible(mid) else (inside, mid)
        return inside
    step = (hi-lo)/800
    a = edge(a, max(lo, a-step)) if a > lo else a
    b = edge(b, min(hi, b+step)) if b < hi else b
    return a, b


def cell(ix):
    edges = G['edges']
    corners = np.array(list(itertools.product(*[(e[j], e[j+1]) for e, j in zip(edges, ix)])), float)
    taylor = [int(i) for i in prepare.prune(G['rows'], prepare.vertices(edges, ix, 4))]
    lo, hi = G['lo'], G['hi']
    # constant interval
    iv = search(lambda u: ff_pairs(corners, [u]*4), lo, hi, lambda us: ff_scan(corners, np.repeat(us[:, None], len(corners), axis=1)))
    if iv is not None:
        a, b = iv; w = b-a
        a = min(a+_RM['interval_inset_absolute']+_RM['interval_inset_width']*w, b); b = max(b-_RM['interval_inset_absolute']-_RM['interval_inset_width']*w, a)
        for _ in range(20):
            if fe_pairs(corners, [Q.from_float(a)]*4) and fe_pairs(corners, [Q.from_float(b)]*4):
                return ix, taylor, ('const', (a, b))
            a, b = a+_RM['piece_shrink'], b-_RM['piece_shrink']
            if a > b: break
    # affine band u = K.x + t (each corner its own duty), duty within [0, 1]
    K = G['K']; kx = corners@K
    def band(t):
        us = kx+t
        return bool(np.all(us >= lo) and np.all(us <= hi)) and ff_pairs(corners, us)
    tl, th = lo-kx.max(), hi-kx.min()
    def band_scan(ts):
        U = kx[None, :]+ts[:, None]
        return np.all(U >= lo, axis=1) & np.all(U <= hi, axis=1) & ff_scan(corners, U)
    iv = search(band, tl, th, band_scan)
    if iv is None: return ix, taylor, None
    slack = _RM['float_slack']*(float(np.abs(K)@np.max(np.abs(corners), axis=0))+1.)
    a, b = iv[0]+_RM['interval_inset_absolute']+slack, iv[1]-_RM['interval_inset_absolute']-slack
    Kq = G['BR'].K
    def exact(t):
        us = [sum((k*Q.from_float(float(v)) for k, v in zip(Kq, c)), Q(0))+Q.from_float(t) for c in corners]
        return all(Q.from_float(lo) <= u <= Q.from_float(hi) for u in us) and fe_pairs(corners, us)
    for _ in range(20):
        if a > b: return ix, taylor, None
        # the checker shrinks t by the binary64 evaluation pad of K.x; check that range
        n = 2; mag = max(sum(abs(float(k))*abs(float(v)) for k, v in zip(Kq, c)) for c in corners)
        pad = 2*n/(2**53-2*n)*2*(abs(a)+abs(b)+mag)+_RM['underflow_pad']
        if exact(a+pad) and exact(b-pad): return ix, taylor, ('band', (a, b))
        a, b = a+_RM['piece_shrink'], b-_RM['piece_shrink']
    return ix, taylor, None


def main():
    import multiprocessing as mp
    setup()
    nm, _, nf, rows, _, _ = prepare.lti(_MODEL)
    from clarity.design import load as design
    table = design(_MODEL)['tables']   # the grid, design lower edges and current margin
    counts = list(table['recovery_grid'])
    # The table box: the SysML upper limits (the current edge a design margin below
    # the strict current limit) and the design lower edges.
    from clarity.prepared_devices.models import DeviceModel
    _, imax, _, vmax = map(float, DeviceModel(_MODEL).bounds)
    box = [[table['box_lower'][0], imax-table['current_margin']], [table['box_lower'][1], vmax]]
    edges = [np.linspace(*box[0], counts[0]+1), np.linspace(*box[1], counts[1]+1)]
    G.update(edges=edges, rows=rows)
    cells = list(itertools.product(*(range(len(e)-1) for e in edges)))
    with mp.get_context('fork').Pool(__import__('clarity.workers', fromlist=['count']).count()) as pool:
        results = pool.map(cell, cells, chunksize=16)
    new_rows = [list(r) for r in rows]; offsets = [0]; indices = []; empty = bands = 0; zero = [0.]*nf
    for ix, taylor, iv in results:
        own = list(taylor)
        if iv is None:
            new_rows.append([2., -1.]+zero); own.append(len(new_rows)-1); empty += 1
        elif iv[0] == 'const':
            new_rows.append([0., iv[1][0]]+zero); own.append(len(new_rows)-1)
            new_rows.append([1., iv[1][1]]+zero); own.append(len(new_rows)-1)
        else:
            bands += 1; Kpad = list(G['K'])+[0.]*(nf-2)
            new_rows.append([0., iv[1][0]]+Kpad); own.append(len(new_rows)-1)
            new_rows.append([1., iv[1][1]]+Kpad); own.append(len(new_rows)-1)
        indices.extend(own); offsets.append(len(indices))
    rows = np.asarray(new_rows, np.float64); offsets = np.asarray(offsets, np.uint64); indices = np.asarray(indices, np.uint32)
    path = HERE/(f'payload/{_MODEL}.bin')
    with path.open('wb') as f:
        f.write(struct.pack('<9Q', 0x434c415249545933, 2, nf, len(offsets)-1, len(rows), len(indices), *(list(map(len, edges))+[0])))
        for e in edges: np.asarray(e, np.float64).tofile(f)
        offsets.tofile(f); indices.tofile(f); rows.tofile(f)
    p = prepare.predictor(_MODEL)
    summary = dict(cells=len(cells), cells_without_recovery_interval=empty, cells_with_backup_band=bands, rows=len(rows))
    print(_MODEL, summary, flush=True)
    m = json.loads((HERE/'manifest.json').read_text())
    m['models'][_MODEL] = dict(model=_MODEL, source=f'sysml-models/uniform/{_MODEL}/model.sysml', source_sha256=p.source_hash,
        hold_seconds=str(p.h), dimension=2, features=nf, cells=len(offsets)-1, functions=len(rows),
        mean_candidates=len(indices)/(len(offsets)-1), bytes=path.stat().st_size, sha256=sha(path),
        first_order_bound_source_sha256=sha(HERE/(f'inputs/{_MODEL}.json')), recovery_rows='per-cell first-order Taylor recovery interval',
        cells_without_recovery_interval=empty, grid=counts, grid_box=box)
    m['files'] = {str(q.relative_to(HERE)): sha(q) for q in sorted(HERE.rglob('*')) if q.is_file() and q.relative_to(HERE).parts[0] in ('payload', 'inputs')}
    m.pop('runtime_sources', None); m.pop('original_sources', None); m.pop('retained_motor_sources', None)
    (HERE/'manifest.json').write_text(json.dumps(m, indent=2)+'\n')


if __name__ == '__main__':
    main()
