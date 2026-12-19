"""The reactor's reaction-invariant band, for the table shield on the box "estimate +- R".

From the SysML balances (clarity.cstr.verification.affine_balance, exact rationals):
f_i = base_i + c0_i C + c1_i T + c2_i u + c3_i r, with r the reaction rate. The combination
z = lam C + T with lam c3_C + c3_T = 0 has no reaction term (the reaction invariant of a stirred
tank, Dochain, Perrier and Ydstie 1992): dz/dt = g0 + gz z + gT T + gu u. Over a piece of length
tau with u held and T(s) within [Tl, Th] (a Picard enclosure of the SysML hold,
clarity.cstr.reactor_exact.Model), z(tau) = e^(gz tau) z(0) + Phi (g0 + gu u + gT Tbar) with
Phi = (1 - e^(gz tau))/(-gz) > 0 and Tbar within [Tl, Th] (a positively weighted mean of T(s)).
e^(gz tau) and Phi are Arb balls; every interval endpoint is rounded outward.

One observer per temperature reading: it starts at the SysML start (within the initial error
bound), and at each decision bounds T by its reading and that reading's SysML error bound
(ekf_model.sensor_offsets: the calibration offset and the quantization), C by (Z - T)/lam, and
carries Z over the hold with the executed input. With at most one reading forged, at least one
temperature reading is truthful, so the union of the observers' intervals holds the true z. The
band is that union's hull; an observer whose enclosure fails gives no band (no restriction)."""
from fastq import Q
from flint import ctx

from clarity.cstr.reactor_exact import Model, _arbq, _ends

from clarity.methods import only as _only
_MODEL = _only('exp-inverse')   # the model whose SysML properties choose this method (clarity.methods)

SHIFT = 1 << 64
# the Picard piece counts per hold tried in turn (design file, case_b.band_pieces)
PIECES = tuple(__import__('clarity.design', fromlist=['load']).load(_MODEL)['case_b']['band_pieces'])


def _out(lo, hi):
    """Outward rounding to the 2^-64 grid."""
    return (Q((lo.numerator*SHIFT)//lo.denominator, SHIFT), Q(-((-hi.numerator*SHIFT)//hi.denominator), SHIFT))


class Invariant:
    def __init__(self, model):
        self.X = X = Model(model); b, c = X.base, X.cols
        self.lam = lam = -c[3][1]/c[3][0]
        dot = lambda col: lam*col[0]+col[1]
        if lam <= 0 or dot(c[3]) != 0:
            raise ValueError('no positive reaction invariant')
        aC = dot(c[0]); self.gz = aC/lam; self.gT = dot(c[1])-aC/lam; self.gu = dot(c[2]); self.g0 = dot(b)
        if not self.gz < 0:
            raise ValueError('the invariant does not decay')
        self._ep = {}

    def _e_phi(self, tau):
        if tau not in self._ep:
            old = ctx.prec; ctx.prec = 128
            try:
                e = (_arbq(self.gz)*_arbq(tau)).exp(); self._ep[tau] = (e, (1-e)/(-_arbq(self.gz)))
            finally:
                ctx.prec = old
        return self._ep[tau]

    def piece(self, Z, T, u, tau):
        e, phi = self._e_phi(tau); g = (self.gT*T[0], self.gT*T[1])
        d = (self.g0+self.gu*u+min(g), self.g0+self.gu*u+max(g))
        old = ctx.prec; ctx.prec = 128
        try:
            lo = _ends(e*_arbq(Z[0])+phi*_arbq(d[0]))[0]; hi = _ends(e*_arbq(Z[1])+phi*_arbq(d[1]))[1]
        finally:
            ctx.prec = old
        return _out(lo, hi)

    def hold(self, Z, box, u):
        """Z over one hold from the state box (C, T intervals), the input u held."""
        X = self.X
        for n in PIECES:
            try:
                h = X.h/n; start = box; uu = (u, u); z = Z
                for _ in range(n):
                    Y = X._picard(start, uu, h)
                    z = self.piece(z, Y[1], u, h)
                    F = X.f_box(Y[0], Y[1], uu)
                    start = tuple(_out(max(x[0]+h*f[0], y[0]), min(x[1]+h*f[1], y[1])) for x, f, y in zip(start, F, Y))
                return z
            except ValueError:
                continue
        raise ValueError('no Picard enclosure')


class Band:
    """The band of z = lam C + T for the shield (see the module docstring)."""
    def __init__(self, filt, start, start_input, initial_error, reset_hold=True):
        from clarity.cstr.model import ReactorModel
        from clarity.verification.ekf_model import sensor_offsets, offset_rounding
        from clarity.verification.ekf_radius import reading_error
        from clarity.initialization.sysml_teacher import facts
        self.inv = Invariant(ReactorModel()); lam = self.inv.lam
        keys = filt.keys; rows = [int(max(range(filt.n), key=lambda i: filt.H[j][i])) for j in range(filt.m)]
        from clarity.facts import facts as _facts   # one observer per calibration-offset reading (SysML)
        self.cols = [j for j, r in enumerate(_facts(filt.model)['readings']) if r['offset']]
        hold = facts(filt.model)['hold_bounds']; offs = sensor_offsets(filt.model)
        self.bounds = []; self.rows = rows
        for j in range(filt.m):
            X = max(abs(Q(v)) for v in hold[keys[rows[j]]] if v is not None)
            o = offs[j]; step = filt.steps_exact[j]
            if o is None:
                self.bounds.append(('plain', reading_error(step, X)))
            else:
                r = reading_error(step, X+1)+Q(offset_rounding(X)); am = max(abs(Q(v)) for v in o['offset_bounds']); cm = max(abs(Q(v)) for v in o['slope_bounds'])
                if not cm < 1:
                    raise ValueError('offset slope bound must be below 1')
                self.bounds.append(('offset', r, am, cm, Q(o['reference'])))
        eps = Q(str(initial_error)); c0, t0 = (Q.from_float(float(v)) for v in start)
        box = ((c0-eps, c0+eps), (t0-eps, t0+eps))
        z0 = (t0-eps+lam*(c0-eps), t0+eps+lam*(c0+eps))
        self.Z = [z0 for _ in self.cols]; self.boxes = [box for _ in self.cols]; self.band = None
        if reset_hold:
            self.advance(start_input)   # the SysML reset hold

    def interval(self, j, y):
        """The true value of reading j's state for its reading y, within the reading's SysML error bound."""
        return self._temperature(y, self.bounds[j])

    def _temperature(self, y, b):
        """The true value for reading y: |y - x| within the reading's SysML error bound."""
        y = Q.from_float(float(y))
        if b[0] == 'plain':
            half = b[1]
        else:
            _, r, am, cm, ref = b
            half = (am+cm*abs(y-ref)+r)/(1-cm)     # |x - y| <= am + cm |x - ref| + r, |x - ref| <= |y - ref| + |x - y|
        return (y-half, y+half)

    def observe(self, values):
        """The decision's readings (as the runtime accepted them): each observer's state box, and the band."""
        lam = self.inv.lam
        for n, j in enumerate(self.cols):
            b = self.bounds[j]
            if self.Z[n] is None:
                self.boxes[n] = None; continue
            T = self._temperature(values[j], b); Z = self.Z[n]
            self.boxes[n] = (_out((Z[0]-T[1])/lam, (Z[1]-T[0])/lam), T)
        self.band = None if any(z is None for z in self.Z) else (min(z[0] for z in self.Z), max(z[1] for z in self.Z), lam)
        return self.band

    def current(self):
        """The band of the observers' present intervals (None when one has no enclosure)."""
        return None if any(z is None for z in self.Z) else (min(z[0] for z in self.Z), max(z[1] for z in self.Z), self.inv.lam)

    def state_box(self, values):
        """The (C, T) box of every state the readings allow (each within its SysML error bound; C also within the
        hull of the observers' (Z - T)/lam), as exact intervals; call after observe(values)."""
        lo = [None, None]; hi = [None, None]
        for j, y in enumerate(values):
            a, b = self.interval(j, y); r = self.rows[j]
            lo[r] = a if lo[r] is None else max(lo[r], a); hi[r] = b if hi[r] is None else min(hi[r], b)
        if all(bx is not None for bx in self.boxes) and self.boxes:
            lo[0] = max(lo[0], min(bx[0][0] for bx in self.boxes)); hi[0] = min(hi[0], max(bx[0][1] for bx in self.boxes))
        if any(a > b for a, b in zip(lo, hi)):
            raise ValueError('inconsistent sensor readings')
        return ((lo[0], hi[0]), (lo[1], hi[1]))

    def hold_end(self, box, u):
        """A box holding the state at the end of one hold from the state box, the input u held (Picard pieces)."""
        X = self.inv.X; u = Q.from_float(float(u))
        for n in PIECES:
            try:
                h = X.h/n; start = box; uu = (u, u)
                for _ in range(n):
                    Y = X._picard(start, uu, h); F = X.f_box(Y[0], Y[1], uu)
                    start = tuple(_out(max(x[0]+h*f[0], y[0]), min(x[1]+h*f[1], y[1])) for x, f, y in zip(start, F, Y))
                return start
            except ValueError:
                continue
        raise ValueError('no Picard enclosure')

    def advance(self, u):
        """Each observer over the hold the executed input u starts."""
        u = Q.from_float(float(u))
        for n in range(len(self.cols)):
            if self.Z[n] is None or self.boxes[n] is None:
                self.Z[n] = None; continue
            try:
                self.Z[n] = self.inv.hold(self.Z[n], self.boxes[n], u)
            except (ValueError, ArithmeticError):
                self.Z[n] = None
