"""The shield table's box query (clarity/taylor_lookup/lookup.cpp, Table::box and Table::at, non-global tables) in
Python, returning its values rather than only its refusal: the table interval [lo, hi] of a box and the least
value of its refusal rows, every corner of every sub-rectangle evaluated (no early exit). Used where the native
query refuses a core box: that refusal may come from rounding alone, so it is trusted only beyond the margin
(2026-11-29).

Robust decision for every box B containing the core box K (the runtime's box for a centre of K's piece): with m the
row-evaluation error (each computed value within m of the exact one) and tm = 2 m,
  computed lo(B) >= exact lo(B) - m >= exact lo(K) - m >= our lo(K) - tm   (exact corners: rows affine per sub-cell),
  computed hi(B) <= our hi(K) + tm,  and a refusal row: computed v(B) at its least corner <= our min v(K) + tm,
so every B is refused when our lo(K) - our hi(K) > 2 tm or our min v(K) < -tm; otherwise B admits at most
[lo(K) - tm, hi(K) + tm]."""
import math
import numpy as np


class TableFile:
    def __init__(self, path):
        b = open(path, 'rb').read(); h = np.frombuffer(b[:72], np.uint64)
        if int(h[0]) != 0x434c415249545933: raise ValueError('not a lookup table')
        self.n = int(h[1]); flags = int(h[2]); self.glob = bool(flags & 256); self.nf = flags & 255
        cells, fun, count = int(h[3]), int(h[4]), int(h[5]); ne = [int(v) for v in h[6:9]]
        if self.glob: raise NotImplementedError('global tables')
        off = 72; self.edges = []
        for j in range(3): self.edges.append(np.frombuffer(b[off:off+8*ne[j]], float).copy()); off += 8*ne[j]
        self.offsets = np.frombuffer(b[off:off+8*(cells+1)], np.uint64).astype(np.int64); off += 8*(cells+1)
        self.indices = np.frombuffer(b[off:off+4*count], np.uint32).astype(np.int64); off += 4*count
        self.rows = np.frombuffer(b[off:off+8*fun*(self.nf+2)], float).reshape(fun, self.nf+2)

    def _key(self, mid):
        key = 0
        for j in range(self.n):
            e = self.edges[j]; k = int(np.searchsorted(e, mid[j], side='right'))-1; k = min(k, len(e)-2); key = key*(len(e)-1)+k
        return key

    def features(self, p):
        n = self.n; f = [p[0], p[1], p[2] if n == 3 else p[0]*p[1], 0., 0., 0.]
        if self.nf == 2*n:
            for j in range(n): f[n+j] = abs(p[j])
        return np.array(f[:self.nf])

    def query(self, box):
        """(lo, hi, min refusal value, rc): rc 2 outside the domain, else 0 with the values (lo > hi or min < 0: refused)."""
        n = self.n; knots = []
        for j in range(n):
            lo, hi = float(box[2*j]), float(box[2*j+1]); e = self.edges[j]
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi or lo < e[0] or hi > e[-1]: return None, None, None, 2
            knots.append([lo]+[float(v) for v in e if lo < v < hi]+[hi])
        if n == 2: knots.append([0., 0.])
        LO, HI, MV = -math.inf, math.inf, math.inf
        import itertools
        for i in range(len(knots[0])-1):
            for jj in range(len(knots[1])-1):
                for kk in range(len(knots[2])-1):
                    mid = [(knots[0][i]+knots[0][i+1])/2, (knots[1][jj]+knots[1][jj+1])/2, (knots[2][kk]+knots[2][kk+1])/2]
                    key = self._key(mid)
                    rw = self.rows[self.indices[self.offsets[key]:self.offsets[key+1]]]
                    for c in range(1 << n):
                        p = [knots[0][i+((c >> 0) & 1)], knots[1][jj+((c >> 1) & 1)], knots[2][kk+((c >> 2) & 1)]]
                        v = rw[:, 1]+rw[:, 2:2+self.nf]@self.features(p)
                        t = rw[:, 0]
                        if (t == 0).any(): LO = max(LO, float(v[t == 0].max()))
                        if (t == 1).any(): HI = min(HI, float(v[t == 1].min()))
                        if ((t != 0) & (t != 1)).any(): MV = min(MV, float(v[(t != 0) & (t != 1)].min()))
        return LO, HI, MV, 0

    def robust(self, box, tm, window=None):
        """For every box containing `box`: 'empty' (refused for all), 'any' (outside: no information) or (lo, hi)."""
        lo, hi, mv, rc = self.query(box)
        if rc == 2: return 'any'
        if lo-hi > 2*tm or mv < -tm: return 'empty'
        lo, hi = lo-tm, hi+tm
        if window is not None:
            if hi < window[0] or lo > window[1]: return 'empty'
            lo, hi = max(lo, window[0]), min(hi, window[1])
        return lo, hi


def _test():
    """Test: query equals the native lookup_interval (refusals and values) on random boxes of the four tables."""
    import sys, types, numpy as np
    import tanks_bound as TB, reactor_bound as RB, shield_bound as SBm
    from clarity.taylor_lookup.lookup import NoPrediction
    def tables():
        out = {'tanks': TB.Tanks('/pool/claude-attk/art45/tanks/radius/envelope.json').table,
               'reactor': RB.Reactor('/pool/claude-attk/art45/reactor/radius/envelope.json').table}
        for dev in ('motor', 'pendulum'):
            a = types.SimpleNamespace(art='/pool/claude-attk/art45', device=dev, forged='0', mode='certified', start=None, ref=None)
            tw, _ = SBm.setup(a); out[dev] = tw.box.table
        return out
    rng = np.random.default_rng(0); res = {}
    for dev, tab in tables().items():
        tf = TableFile(tab.directory/(tab.name+'.bin')); n = tf.n; e = tf.edges
        agree = bad = refused = 0; worst = 0.
        for _ in range(3000):
            c = np.array([rng.uniform(e[j][0], e[j][-1]) for j in range(n)]); w = np.array([rng.uniform(0, 0.08)*(e[j][-1]-e[j][0]) for j in range(n)])
            box = []; [box.extend([c[j]-w[j], c[j]+w[j]]) for j in range(n)]
            lo, hi, mv, rc = tf.query(box)
            try: nl, nh = tab.interval(tuple(c), state_box=tuple(box)); nrc = 0
            except NoPrediction as ex: nrc = 1 if 'no prepared' in str(ex) or 'empty' in str(ex) else 2
            mine = 2 if rc == 2 else (1 if (lo > hi or mv < 0) else 0)
            if mine != nrc: bad += 1; continue
            if nrc == 0: worst = max(worst, abs(lo-nl), abs(hi-nh)); agree += 1
            else: refused += 1
        res[dev] = dict(agree=agree, refused=refused, mismatch=bad, max_value_diff=worst); print(dev, res[dev], flush=True)


if __name__ == '__main__':
    import sys as _s, pathlib as _p; _s.path.insert(0, str(_p.Path(__file__).resolve().parent)); _test()
