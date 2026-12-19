"""The reactor's SysML balances in exact arithmetic, for the Case B
certificate's table check and error envelope: f_i = base_i + c0_i C + c1_i T + c2_i u
+ c3_i r with r = k(T) C, k(T) = k0 exp(-Ea/T) enclosed by Arb (256 bits); intervals
are pairs of exact rationals. The rates and y'' = J f over a box (f_box, acceleration)
are the model's derivative file (clarity/symbolic_derivatives.py), derived from the
SysML at the start of the table build."""
from fastq import Q
from flint import arb, fmpq, ctx
import numpy as np


from clarity.methods import only as _only
_MODEL = _only('exp-inverse')   # the model whose SysML properties choose this method (clarity.methods)

def _arbq(x): x = Q(x); return arb(fmpq(int(x.numerator), int(x.denominator)))
def _fq(f): return Q(int(f.p), int(f.q))     # an fmpq as the same exact rational (no decimal text)
def _ends(a): return _fq(a.lower().fmpq()), _fq(a.upper().fmpq())
ZERO = Q(0)
# the least width of an inflated enclosure side (Rounding-margins.json); the enclosure rule: clarity.enclosure
WIDTH = Q(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['picard_minimum_width'])


def imul(x, y):
    p = (x[0]*y[0], x[0]*y[1], x[1]*y[0], x[1]*y[1]); return (min(p), max(p))
def iadd(*xs): return (sum((x[0] for x in xs), ZERO), sum((x[1] for x in xs), ZERO))
def iscale(c, x): return (c*x[0], c*x[1]) if c >= 0 else (c*x[1], c*x[0])


class Model:
    """Exact SysML balances, rate constant, hold and reading precisions of the reactor."""
    def __init__(self, model):
        from clarity.cstr.verification import affine_balance
        base, cols = affine_balance(model)
        q = lambda v: Q(str(v))
        self.base = tuple(map(q, base)); self.cols = tuple(tuple(map(q, c)) for c in cols)
        from clarity.cstr.verification import reaction
        self.k0, self.ea = reaction(model)   # k(T) = k0 exp(-ea/T), from the SysML reaction term
        self.h = q(model.hq)
        src = model.source
        from clarity.verification.ekf_model import EKFModel   # the largest reading error per state, from the SysML sensor
        E = EKFModel(_MODEL); rows = [int(np.argmax(E.H[j])) for j in range(E.m)]
        self.p = tuple(max(q(E.p[j]) for j in range(E.m) if rows[j] == i) for i in range(E.n))
        self.cache = {}
        from clarity.symbolic_derivatives import derivatives
        self.d = derivatives(model)      # f, J and y'' from the SysML (the derivative file)

    def k(self, T):
        """Exact enclosure of k(T), T > 0 rational."""
        T = Q(T); v = self.cache.get(T)
        if v is None:
            old = ctx.prec; ctx.prec = 256
            try: v = _ends(_arbq(self.k0)*(-_arbq(self.ea)/_arbq(T)).exp())
            finally: ctx.prec = old
            self.cache[T] = v
        return v

    def k_over(self, T): return (self.k(T[0])[0], self.k(T[1])[1])          # k increasing in T (ea > 0, reaction())

    def f_box(self, C, T, u):
        """Enclosures of the rates over the box, the coolant in u (the derivative file)."""
        return tuple(self.d.enclose_rates(self.d.box((C, T), u)))

    def hold_enclosure(self, C, T, u):
        """A box holding every state of the whole hold from the cell (C, T), the coolant anywhere in u
        (clarity.enclosure.hold: Picard enclosures, the hold split until every sub-step closes;
        the temperature stays positive)."""
        from clarity.enclosure import hold
        return hold((C, T), lambda X: self.f_box(X[0], X[1], u), self.h, WIDTH, lambda X: X[1][0] > 0)

    def _picard(self, X0, u, h):
        from clarity.enclosure import picard
        return picard(X0, lambda X: self.f_box(X[0], X[1], u), h, WIDTH, lambda X: X[1][0] > 0)

    def acceleration(self, X, u):
        """Enclosures of y'' = J(x) f(x, u) over the box X, coolant in u (the derivative file)."""
        return self.d.enclose_second(self.d.box(X, u))
