"""The reactor's native base-pipeline shield: ReactorAdapter._sensor_select (the invariant band of
clarity/cstr/invariant_band.py, the hold carry, FirstOrderReactor.pieces with the band cut, the
nearest admitted coolant), emulated in double-double with a running error bound (shield.h).

Every constant comes from the Python reference's own objects: the episode band's reading bounds,
observers and invariant (lam, g0, gz, gT, gu, the Arb balls of e^(gz tau) and Phi), the exact
SysML balances and rate constant (clarity.cstr.reactor_exact.Model), the SysML coolant range and
slew limit, the lookup table and its recovery pieces. The band's state (each observer's interval of
the invariant, on the 2^-64 grid after its first hold) is kept natively; where a decision falls
back to the reference, the reference's band object gets that state first and gives it back after.
"""
import ctypes as C
import math

from fastq import Q

from .generate import Unsupported, split, rn, upper, literal, array, ARB_REL
from clarity.cstr.reactor_exact import WIDTH

# The reference's 128-bit Arb products in the band's hold (Invariant.piece): each endpoint Python
# uses is taken within ARB128_REL of the exact value (relative to |e Z| + |Phi d|), the balls' own
# widths counted twice. Used only to reproduce the reference's grid values (see generate.ARB_REL).
ARB128_REL = 2.0**-100
NEXP = 12          # Taylor terms of exp(r), |r| <= EXP_R
EXP_R = 0.0055     # > ln2/128: the reduced argument of exp after x = k ln2/64 + r


def _dd(q):
    c, _, d = split(q, 2)
    return '{'+literal(c[0])+','+literal(c[1])+','+literal(d)+'}'


def _ball(a):
    """(midpoint, half-width) rationals of an Arb ball."""
    lo, hi = Q(str(a.lower().fmpq())), Q(str(a.upper().fmpq()))
    return (lo+hi)/2, (hi-lo)/2


def _dd_ball(a, widen=1):
    mid, rad = _ball(a)
    c, _, d = split(mid, 2)
    return '{'+literal(c[0])+','+literal(c[1])+','+literal(upper(Q(d)+widen*rad))+'}'


def _exp_constants():
    """ln2/64 and 2^(j/64) (j < 64) as D enclosures (Arb at 256 bits), 1/n! exactly rounded, and the
    Taylor remainder bound |r|^(N+1)/(N+1)! e^|r| for |r| <= EXP_R."""
    from flint import arb, ctx
    old = ctx.prec; ctx.prec = 256
    try:
        l64 = _dd_ball(arb(2).log()/64)
        table = [_dd_ball(arb(2)**(arb(j)/64)) for j in range(64)]
    finally:
        ctx.prec = old
    fact = [Q(1, math.factorial(n)) for n in range(NEXP+1)]
    rem = upper(Q(EXP_R)**(NEXP+1)/math.factorial(NEXP+1)*2)        # e^|r| < 2
    return l64, table, [_dd(f) for f in fact], rem


def source_lines(*, band, shield, n_observers):
    """The generated constants of the reactor shield (generate.generate, kind 'reactor')."""
    from clarity.cstr.invariant_band import PIECES, SHIFT
    inv = band.inv; X = inv.X; lam = inv.lam
    if SHIFT != 1 << 64: raise Unsupported('band grid other than 2^-64')
    if len(band.rows) != 3 or sorted(set(band.rows)) != [0, 1]: raise Unsupported('reactor readings layout')
    rows, cols = list(band.rows), list(band.cols)
    if len(cols) != n_observers: raise Unsupported('observers')
    kinds, h1, a1, a2, ref = [], [], [], [], []
    for b in band.bounds:
        if b[0] == 'plain':
            kinds.append(0); h1.append(_dd(b[1])); a1.append(_dd(0)); a2.append(_dd(0)); ref.append(_dd(0))
        else:
            _, r, am, cm, rf = b
            kinds.append(1); h1.append(_dd(0)); a1.append(_dd((am+r)/(1-cm))); a2.append(_dd(cm/(1-cm))); ref.append(_dd(rf))
    l = shield.model.exact_limits
    lim = [Q(l.input[0]), Q(l.input[1]), Q(l.slew)]
    if any(Q.from_float(float(v)) != v for v in lim):
        raise Unsupported('coolant limits are not binary64 values')
    # the native hold refines the band's hold through 1, 4, 16 pieces (shield.h, n = 1 << 2i)
    if tuple(PIECES) != (1, 4, 16): raise Unsupported('band pieces other than the native 1, 4, 16')
    taus = [X.h/n for n in PIECES]
    ephi = [inv._e_phi(t) for t in taus]
    c = X.cols
    # per coefficient: 0 (zero: the term is exactly 0), +-1 (its sign), +-2 (exactly +-1: no product)
    signs = [[0 if c[k][i] == 0 else (2 if c[k][i] > 0 else -2) if abs(c[k][i]) == 1 else 1 if c[k][i] > 0 else -1
              for i in range(2)] for k in range(4)]
    l64, table, fact, rem = _exp_constants()
    lines = ['#define SHIELD_DD 1', '#define SHIELD_REACTOR 1', 'struct D{double h,l,e;};',
             f'static const double ARB_REL={literal(ARB_REL)},ARB128_REL={literal(ARB128_REL)},EXP_R={literal(EXP_R)},EXP_REM={literal(rem)};',
             f'constexpr int NOBS={len(cols)},NEXP={NEXP};',
             array('ROWS', rows, 'int'), array('COLS', cols, 'int'), array('BKIND', kinds, 'int'),
             'static const D HALF[3]={'+','.join(h1)+'},OA1[3]={'+','.join(a1)+'},OA2[3]={'+','.join(a2)+'},OREF[3]={'+','.join(ref)+'};',
             f'static const D LAM={_dd(lam)},INVLAM={_dd(1/lam)},G0={_dd(inv.g0)},GT={_dd(inv.gT)},GU={_dd(inv.gu)};',
             'static const D EPS[3]={'+','.join(_dd_ball(e, 2) for e, _ in ephi)+'},PHI[3]={'+','.join(_dd_ball(p, 2) for _, p in ephi)+'};',
             f'static const D HOLD={_dd(X.h)},K0={_dd(X.k0)},NEGEA={_dd(-X.ea)},WMIN={_dd(WIDTH)};',
             'static const D BASE[2]={'+','.join(_dd(v) for v in X.base)+'};',
             'static const D CO[4][2]={'+','.join('{'+','.join(_dd(c[k][i]) for i in range(2))+'}' for k in range(4))+'};',
             array('COSIGN', signs, 'int'),
             f'static const double CMIN={literal(float(lim[0]))},CMAX={literal(float(lim[1]))},CSLEW={literal(float(lim[2]))};',
             f'static const D L64={l64};', 'static const D T64[64]={'+','.join(table)+'};',
             'static const D INVFACT[NEXP+1]={'+','.join(fact)+'};']
    return lines, dict(observers=len(cols))


def _to_d(q):
    """An exact rational as (h, l, e): h + l the nearest double-double, e >= the rest."""
    c, _, d = split(q, 2)
    return c[0], c[1], d


def _from_dd(h, l):
    return Q.from_float(h)+Q.from_float(l)


class NativeReactor:
    """ReactorAdapter._sensor_select, natively (module docstring)."""
    def __init__(self, adapter, band):
        from .generate import CODES
        from . import _library
        s = adapter.shield
        self.adapter, self.shield = adapter, s
        self.lib, self.meta = _library('reactor', band=band, shield=s, n_observers=len(band.cols))
        P, D = C.c_void_p, C.c_double
        lib = self.lib
        lib.reactor_decide.argtypes = [P, P, D, D, P]; lib.reactor_decide.restype = C.c_int
        lib.reactor_load.argtypes = [P, P, P]; lib.reactor_state.argtypes = [P, P, P]
        table = s.prediction
        self.ctx = lib.shield_create(C.cast(table.lib.lookup_interval, C.c_void_p).value, table.handle)
        import numpy as np
        rec = s.recovery
        e0, e1 = (np.ascontiguousarray(e, dtype=np.float64) for e in rec.edges)
        offsets = np.ascontiguousarray(rec.offsets, dtype=np.int64); pieces = np.ascontiguousarray(rec.pieces, dtype=np.float64)
        if pieces.ndim != 2 or pieces.shape[1] != 2 or len(offsets) != (len(e0)-1)*(len(e1)-1)+1:
            raise ValueError('reactor recovery pieces have an unexpected layout')
        self._arrays = (e0, e1, offsets, pieces)
        lib.shield_pieces(self.ctx, e0.ctypes.data, len(e0), e1.ctypes.data, len(e1), offsets.ctypes.data, pieces.ctypes.data)
        self.k = len(band.cols)
        self.y = (C.c_double*3)(); self.out = (C.c_double*8)()
        self.yp, self.outp = C.addressof(self.y), C.addressof(self.out)
        self.zs = (C.c_double*(6*self.k))(); self.valid = (C.c_int*self.k)()
        self.codes = {i+1: name for i, name in enumerate(CODES)}
        self.fallbacks = self.decisions = 0
        self.band = None; self.synced = True

    def start(self, band):
        """A new episode's band (its observers at the SysML start)."""
        self.band = band; self._load(band); self.synced = True

    def _load(self, band):
        for n, z in enumerate(band.Z):
            self.valid[n] = int(z is not None)
            if z is not None:
                for k in range(2):
                    self.zs[6*n+3*k:6*n+3*k+3] = _to_d(z[k])
        self.lib.reactor_load(self.ctx, C.addressof(self.zs), C.addressof(self.valid))

    def state(self):
        """The native observers' intervals (exact, or with an error bound before the first hold)."""
        self.lib.reactor_state(self.ctx, C.addressof(self.zs), C.addressof(self.valid))
        out = []
        for n in range(self.k):
            if not self.valid[n]:
                out.append(None); continue
            z = []
            for k in range(2):
                h, l, e = self.zs[6*n+3*k:6*n+3*k+3]
                z.append((_from_dd(h, l), e))
            out.append(tuple(z))
        return out

    def _sync(self):
        """The reference band gets the native observers (exact: on the grid after a native hold)."""
        if self.synced: return
        Z = []
        for z in self.state():
            if z is None: Z.append(None); continue
            if z[0][1] or z[1][1]: raise RuntimeError('native band state is not exact')
            Z.append((z[0][0], z[1][0]))
        self.band.Z = Z; self.synced = True

    def select(self, env, band, command, previous, step):
        from clarity.cstr.shield import NoSafeAction
        y = self.y; st = env.env._twin.engine.state     # env.value reads copies of it
        for i, k in enumerate(self.adapter._reading_keys):
            y[i] = st[k]
        self.decisions += 1
        rc = self.lib.reactor_decide(self.ctx, self.yp, float(previous), float(command), self.outp)
        if rc == 1:
            self.fallbacks += 1
            self._sync()
            try:
                return self.adapter._reference_select(env, band, command, previous, step)
            finally:
                self._load(band); self.synced = True
        self.synced = False
        if rc:
            name = self.codes[rc]
            if name == 'E_INCONSISTENT': raise ValueError('inconsistent sensor readings')
            if name == 'E_PICARD': raise ValueError('no Picard enclosure')
            if name == 'E_SLEW': raise NoSafeAction('previous coolant outside actuator domain')
            raise NoSafeAction('the table admits no coolant for the sensor box')
        o = self.out
        self.adapter.last_box = (o[1], o[2], o[3], o[4])
        return o[0]

