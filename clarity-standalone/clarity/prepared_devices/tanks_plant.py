"""Coupled tanks plant, exact enclosures from the uniform SysML model.

The SysML #ContinuousHold rates, read as exact forms (clarity.rate_forms), have the form
  f1 = a u - b1 s1,  f2 = c s1 - b2 s2,   s_i = sqrt(L_i),
and a, b1, c, b2 are their coefficients, exact rational intervals (Arb, 256 bits, where the
SysML writes pi or a square root of a constant). Rates of any other form are refused.
The rates f, the Jacobian J and y'' = J f over a box are not written here: they are
the model's derivative file (clarity/symbolic_derivatives.py), derived from the
SysML at the start of the table build, bounded over the box by its enclose methods.
Levels must stay positive (sqrt).

Interface (the tanks EKF, table and recovery programs): h, hp, p,
piece_remainder, slope_vertices, centre_step, positive(box).
"""
from fastq import Q
from flint import arb, fmpq, ctx



from clarity.methods import only as _only
_MODEL = _only('concave')   # the model whose SysML properties choose this method (clarity.methods)

def _arb(x): x = Q(x); return arb(fmpq(int(x.numerator), int(x.denominator)))
def _fq(f): return Q(int(f.p), int(f.q))     # an fmpq as the same exact rational (no decimal text)
def _ends(a): return _fq(a.lower().fmpq()), _fq(a.upper().fmpq())
ZERO = Q(0)
# the least width of an inflated enclosure side (Rounding-margins.json); the enclosure rule: clarity.enclosure
_M = __import__('clarity.design', fromlist=['margins']).margins(_MODEL)
WIDTH, REMAINDER_WIDTH = Q(_M['picard_minimum_width']), Q(_M['remainder_minimum_width'])
def imul(x, y):
    p = (x[0]*y[0], x[0]*y[1], x[1]*y[0], x[1]*y[1]); return (min(p), max(p))
def iadd(*xs): return (sum((x[0] for x in xs), ZERO), sum((x[1] for x in xs), ZERO))
def ineg(x): return (-x[1], -x[0])


def coefficients(source):
    """(a, b1, c, b2) from the SysML rates: f1 = a u - b1 sqrt(L1), f2 = c sqrt(L1) - b2 sqrt(L2)."""
    from clarity.rate_forms import rates
    r = rates(source); z = (Q(0), Q(0))
    by_state = {t.state: t for t in r.terms if t.g.key() == ('sqrt', '1', 1) and not t.multiplier}
    if (r.n != 2 or len(r.terms) != 2 or set(by_state) != {0, 1} or any(v != z for v in r.base)
            or any(v != z for row in r.A for v in row) or r.B[1] != z or by_state[1].coef[0] != z):
        raise ValueError('the tanks rates are not f1 = a u - b1 sqrt(L1), f2 = c sqrt(L1) - b2 sqrt(L2)')
    neg = lambda v: (-v[1], -v[0])
    return r.B[0], neg(by_state[0].coef[0]), by_state[0].coef[1], neg(by_state[1].coef[1])


class TanksPlant:
    def __init__(self, model=None):
        from clarity.prepared_devices.models import DeviceModel
        model = model or DeviceModel(_MODEL); src = model.source
        self.a, self.b1, self.c, self.b2 = coefficients(src)
        self.h = Q(str(src.initial(f'{src.plant_context}::stepDurationSeconds')))
        # pieces per hold: the SysML plant integration step
        step = Q(str(src.initial(f'{src.plant_context}::integrationStepSeconds')))
        self.pieces = int(self.h/step)
        if self.pieces*step != self.h: raise ValueError('the hold is not a whole number of integration steps')
        self.hp = self.h/self.pieces
        # From the SysML (clarity.facts): each level's reading precision (half its quantization
        # step), the input range, each level's safety bounds, the declared start.
        from clarity.facts import facts
        f = facts(src.path); keys = f['states']
        steps = {r['state']: Q(r['step']) for r in f['readings']}
        self.p = tuple(steps[k]/2 for k in keys)
        self.U = tuple(Q(x) for x in f['input_range'])
        self.L = tuple((Q(f['bounds'][k]['low']), Q(f['bounds'][k]['high'])) for k in keys)
        self.start = tuple(Q(str(src.initial(k))) for k in keys)
        self.cache = {}
        from clarity.symbolic_derivatives import derivatives
        self.d = derivatives(model)      # f, J and y'' from the SysML (the derivative file)
        self.fa, self.fb1, self.fc, self.fb2 = (float(sum(x)/2) for x in (self.a, self.b1, self.c, self.b2))

    def sqrt(self, L):
        """Exact rational enclosure of sqrt(L), L >= 0 rational."""
        L = Q(L); s = self.cache.get(L)
        if s is None:
            if L < 0: raise ValueError('negative level')
            old = ctx.prec; ctx.prec = 256
            try: s = _ends(_arb(L).sqrt())
            finally: ctx.prec = old
            s = (max(s[0], ZERO), s[1]); self.cache[L] = s
        return s

    def s_over(self, X): return (self.sqrt(X[0])[0], self.sqrt(X[1])[1])          # sqrt increasing
    def q_over(self, X):                                                          # 1/sqrt(L), L > 0
        if X[0] <= 0: raise ValueError('level not positive: sqrt slope unbounded')
        s = self.s_over(X); return (1/s[1], 1/s[0])

    def positive(self, box): return all(b[0] > 0 for b in box)

    def f_box(self, X1, X2, u):
        """Enclosures of the rates over the box, the voltage in u (the derivative file)."""
        return tuple(self.d.enclose_rates(self.d.box((X1, X2), u)))

    def hold_enclosure(self, X1, X2, u):
        """A box holding every level of the whole hold from the cell (X1, X2), the voltage anywhere in
        u (clarity.enclosure.hold: Picard enclosures, the hold split until every sub-step closes;
        the levels stay positive)."""
        from clarity.enclosure import hold
        return hold((X1, X2), lambda X: self.f_box(X[0], X[1], u), self.h, WIDTH, self.positive)

    def _picard(self, X0, u, h):
        from clarity.enclosure import picard
        return picard(X0, lambda X: self.f_box(X[0], X[1], u), h, WIDTH, self.positive)

    def acceleration(self, X, u):
        """Enclosures of L'' = J f over the box X, voltage in u (the derivative file)."""
        if not self.positive(X):
            raise ValueError('level not positive: sqrt slope unbounded')
        return self.d.enclose_second(self.d.box(X, u))

    def jac_box(self, X1, X2):
        """Enclosures of the Jacobian's entries over the box, any voltage in range (the derivative file)."""
        if not self.positive((X1, X2)):
            raise ValueError('level not positive: sqrt slope unbounded')
        return tuple(tuple(row) for row in self.d.enclose_jacobian(self.d.box((X1, X2), self.U)))

    def piece_remainder_h(self, X1, X2, u): return self.piece_remainder(X1, X2, u, self.h)

    def piece_remainder(self, X1, X2, u, dt=None):
        """|R| for one step of dt (default one piece hp) from any state in the box:
        Picard enclosure, then (dt^2/2)|J f|."""
        hp = self.hp if dt is None else dt
        from clarity.enclosure import picard
        X = picard((X1, X2), lambda Y: self.f_box(Y[0], Y[1], u), hp, REMAINDER_WIDTH, self.positive)
        F = self.f_box(X[0], X[1], u); J = self.jac_box(X[0], X[1]); h2 = hp*hp/2
        acc = [iadd(imul(J[i][0], F[0]), imul(J[i][1], F[1])) for i in range(2)]
        return tuple(h2*max(abs(a[0]), abs(a[1])) for a in acc)

    def slope_vertices(self, X1, X2):
        """The matrices I + hp J_v, J_v the corners of the box of the Jacobian's entries over the box (binary64)."""
        import numpy as np
        J = self.jac_box(X1, X2); hp = self.hp; out = []
        for a in J[0][0]:
            for b in J[1][0]:
                for c in J[1][1]:
                    out.append(np.array([[float(1+hp*a), 0.0], [float(hp*b), float(1+hp*c)]]))
        return out

    def centre_step(self, c, u):
        L1, L2 = Q.from_float(float(c[0])), Q.from_float(float(c[1]))
        u = (Q(u), Q(u)) if not isinstance(u, tuple) else u
        F = self.f_box((L1, L1), (L2, L2), u)
        return tuple((x+self.hp*Fi[0], x+self.hp*Fi[1]) for x, Fi in zip((L1, L2), F))

    def field(self, x, u):
        """binary64 rates (runtime prediction, not used in any bound)."""
        import math
        s1, s2 = math.sqrt(max(x[0], 0.0)), math.sqrt(max(x[1], 0.0))
        return (self.fa*u-self.fb1*s1, self.fc*s1-self.fb2*s2)
