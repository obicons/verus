"""The plant's #ContinuousHold rate equations, read from the SysML model and split by their form.

Each rate is read as an exact symbolic form (clarity.uniform_model.UniformModel.hold_forms) and
written as

    f_i(x, u) = base_i + sum_j A_ij x_j + B_i u + sum_k C_ik g_k(x_s(k)) prod_m x_m^p(k, m),

where g_k is one call of a function of one state (sqrt, exp, log, sin or cos of c x^p), and a
coefficient is an exact rational times the constants the form holds (pi, a function of a constant).
Code that needs a model's equations (the exact plant enclosures, the table inputs, the recovery
checks) reads them from here, never from parameter names. A coefficient is an exact rational
interval (lo, hi): a point when the form gives a rational, else an outward Arb enclosure at 256 bits.
A square root of c x (c > 0 rational) is written sqrt(c) sqrt(x), so the function is sqrt(x).
"""
from fastq import Q
from flint import arb, fmpq, ctx

PRECISION = 256


def arbq(x):
    x = Q(x)
    return arb(fmpq(int(x.numerator), int(x.denominator)))


def ends(a):
    """An Arb ball as the exact rational interval it encloses."""
    lo, hi = a.lower().fmpq(), a.upper().fmpq()
    return Q(int(lo.p), int(lo.q)), Q(int(hi.p), int(hi.q))


def ball(lo, hi):
    """An exact rational interval as an Arb ball that contains it."""
    a, b = arbq(lo), arbq(hi)
    return a if lo == hi else a.union(b)


class _Precision:
    def __enter__(self):
        self.old = ctx.prec; ctx.prec = PRECISION
    def __exit__(self, *exc):
        ctx.prec = self.old


# The functions the forms may call: value, first and second derivative, on Arb balls.
FUNCTIONS = {
    'sqrt': (lambda v: v.sqrt(), lambda v: 1/(2*v.sqrt()), lambda v: -1/(4*v*v.sqrt())),
    'exp': (lambda v: v.exp(), lambda v: v.exp(), lambda v: v.exp()),
    'log': (lambda v: v.log(), lambda v: 1/v, lambda v: -1/(v*v)),
    'sin': (lambda v: v.sin(), lambda v: v.cos(), lambda v: -v.sin()),
    'cos': (lambda v: v.cos(), lambda v: -v.sin(), lambda v: -v.cos()),
}


class Scalar:
    """g(x) = F(c x^p), a function of one state: value and derivatives in x on Arb balls,
    and exact rational enclosures over intervals."""
    def __init__(self, name, c, p):
        if name not in FUNCTIONS:
            raise ValueError(f'unsupported function {name} in the SysML rates')
        self.name, self.c, self.p = name, Q(c), int(p)
        self.F, self.F1, self.F2 = FUNCTIONS[name]
        self.cache = {}

    def key(self):
        return (self.name, str(self.c), self.p)

    def __repr__(self):
        arg = f'{self.c}*x' + (f'^{self.p}' if self.p != 1 else '')
        return f'{self.name}({arg})'

    def _arg(self, x):
        c, p = arbq(self.c), self.p
        return c*x**p, c*p*x**(p-1), c*p*(p-1)*x**(p-2) if p not in (0, 1) else arb(0)

    def value(self, x):
        with _Precision():
            v, _, _ = self._arg(x); return self.F(v)

    def d1(self, x):
        with _Precision():
            v, v1, _ = self._arg(x); return self.F1(v)*v1

    def d2(self, x):
        with _Precision():
            v, v1, v2 = self._arg(x); return self.F2(v)*v1*v1+self.F1(v)*v2

    def at(self, x):
        """Exact enclosure of g at a rational point (cached)."""
        x = Q(x); v = self.cache.get(x)
        if v is None:
            with _Precision():
                v = ends(self.value(arbq(x)))
            self.cache[x] = v
        return v

    def _hull(self, fn, lo, hi, depth=0):
        """Exact enclosure of fn (an Arb function of x) over [lo, hi]: Arb on the interval, split
        in halves where a ball is too wide to give a finite enclosure (Arb balls lose precision
        over wide intervals)."""
        lo, hi = Q(lo), Q(hi)
        with _Precision():
            v = fn(ball(lo, hi))
            ok = v.is_finite() and (depth >= 24 or v.rad() <= abs(v.mid())/8 or lo == hi)
            if ok:
                return ends(v)
        if depth >= 40:
            raise ValueError(f'{self} has no finite enclosure near [{float(lo)}, {float(hi)}]')
        mid = (lo+hi)/2
        a, b = self._hull(fn, lo, mid, depth+1), self._hull(fn, mid, hi, depth+1)
        return min(a[0], b[0]), max(a[1], b[1])

    def slope_sign(self, lo, hi):
        """+1 or -1 when g' keeps that sign on [lo, hi], else 0."""
        lo_, hi_ = self._hull(self.d1, lo, hi)
        return 1 if lo_ > 0 else -1 if hi_ < 0 else 0

    def bend(self, lo, hi):
        """+1 convex, -1 concave on [lo, hi] (from g''), else 0. Where g'' is unbounded at an end
        (sqrt at 0), the sign is taken on the interval without a 2^-20 sliver at that end."""
        lo, hi = Q(lo), Q(hi)
        try:
            lo_, hi_ = self._hull(self.d2, lo, hi)
        except ValueError:
            sliver = (hi-lo)/2**20
            try:
                lo_, hi_ = self._hull(self.d2, lo+sliver, hi)
            except ValueError:
                lo_, hi_ = self._hull(self.d2, lo, hi-sliver)
        return 1 if lo_ >= 0 else -1 if hi_ <= 0 else 0

    def over(self, X):
        """Exact enclosure of g over the interval X: its ends where g is monotone there, else Arb."""
        lo, hi = Q(X[0]), Q(X[1])
        if lo == hi:
            return self.at(lo)
        s = self.slope_sign(lo, hi)
        if s > 0:
            return self.at(lo)[0], self.at(hi)[1]
        if s < 0:
            return self.at(hi)[0], self.at(lo)[1]
        return self._hull(self.value, lo, hi)

    def d1_over(self, X):
        return self._hull(self.d1, X[0], X[1])

    def d2_over(self, X):
        return self._hull(self.d2, X[0], X[1])

    def float(self, x):
        import math
        v = float(self.c)*float(x)**self.p
        return {'sqrt': math.sqrt, 'exp': math.exp, 'log': math.log, 'sin': math.sin, 'cos': math.cos}[self.name](v)


class Term:
    """One nonlinear term: coef_i g(x_state) prod_m x_m^power_m, in every rate i."""
    def __init__(self, g, state, multiplier, coef):
        self.g, self.state, self.multiplier, self.coef = g, state, tuple(multiplier), list(coef)

    def __repr__(self):
        m = ''.join(f'*x{j}' + (f'^{k}' if k != 1 else '') for j, k in self.multiplier)
        return f'{self.g}[x{self.state}]{m}'


class Rates:
    """The plant's rates from its SysML #ContinuousHold forms (module docstring)."""
    def __init__(self, source):
        self.source = source
        self.keys = list(source.state_keys); self.input = source.input_key
        self.n = len(self.keys)
        forms = source.hold_forms()
        if len(forms) != self.n:
            raise ValueError('one #ContinuousHold rate per plant state expected')
        zero = (Q(0), Q(0))
        self.base = [zero]*self.n
        self.A = [[zero]*self.n for _ in range(self.n)]
        self.B = [zero]*self.n
        terms = {}
        for i, form in enumerate(forms):
            for monomial, coefficient in form.items():
                constant, variable = self._split(monomial)
                c = self._enclose(Q(coefficient), constant)
                if not variable:
                    self.base[i] = _add(self.base[i], c); continue
                vars_ = [(a[1], k) for a, k in variable if a[0] == 'var']
                calls = [(a, k) for a, k in variable if a[0] == 'call']
                if not calls and len(vars_) == 1 and vars_[0][1] == 1:
                    key = vars_[0][0]
                    if key == self.input:
                        self.B[i] = _add(self.B[i], c)
                    else:
                        j = self.keys.index(key); self.A[i][j] = _add(self.A[i][j], c)
                    continue
                if len(calls) != 1 or calls[0][1] != 1 or any(k == self.input for k, _ in vars_):
                    raise ValueError(f'rate term {monomial} outside the supported forms '
                                     '(affine, plus one function of one state times state powers)')
                g, state, scale = self._scalar(calls[0][0])
                c = _mul(c, scale)
                mult = tuple(sorted((self.keys.index(k), p) for k, p in vars_))
                tk = (g.key(), state, mult)
                if tk not in terms:
                    terms[tk] = Term(g, state, mult, [zero]*self.n)
                terms[tk].coef[i] = _add(terms[tk].coef[i], c)
        self.terms = list(terms.values())

    def _split(self, monomial):
        """(constant atoms, variable atoms) of a monomial."""
        constant, variable = [], []
        for atom, k in monomial:
            if atom[0] == 'const' or (atom[0] == 'call' and not self._variables(atom[2])):
                constant.append((atom, k))
            else:
                variable.append((atom, k))
        return constant, variable

    def _variables(self, frozen):
        out = set()
        for monomial, _ in frozen:
            for atom, _ in monomial:
                if atom[0] == 'var':
                    out.add(atom[1])
                elif atom[0] == 'call':
                    out |= self._variables(atom[2])
        return out

    def _enclose(self, q, constant):
        """The exact coefficient q times the constant atoms, as an exact rational interval."""
        if not constant:
            return (q, q)
        with _Precision():
            v = arbq(q)
            for atom, k in constant:
                v = v*self._constant(atom)**k
            return ends(v)

    def _constant(self, atom):
        if atom == ('const', 'pi'):
            return arb.pi()
        if atom[0] == 'call':
            arg = arb(0)
            for monomial, c in atom[2]:
                term = arbq(Q(c))
                for a, k in monomial:
                    term = term*self._constant(a)**k
                arg = arg+term
            return FUNCTIONS[atom[1]][0](arg)
        raise ValueError(f'unknown constant {atom}')

    def _scalar(self, atom):
        """(g, state index, coefficient scale) for a call of one state: F(c x^p)."""
        name, arg = atom[1], atom[2]
        if len(arg) != 1:
            raise ValueError(f'{name} of a sum is outside the supported forms')
        (monomial, c), = arg
        constant, variable = self._split(monomial)
        if len(variable) != 1 or variable[0][0][0] != 'var' or variable[0][0][1] == self.input:
            raise ValueError(f'{name} argument is not a power of one state')
        (atom_, p), = variable
        cc = self._enclose(Q(c), constant)
        if cc[0] != cc[1]:
            raise ValueError(f'{name} argument coefficient is irrational')
        cc = cc[0]; state = self.keys.index(atom_[1]); scale = (Q(1), Q(1))
        if name == 'sqrt' and p == 1 and cc > 0:      # sqrt(c x) = sqrt(c) sqrt(x)
            with _Precision():
                scale = ends(arbq(cc).sqrt())
            cc = Q(1)
        return Scalar(name, cc, p), state, scale

    # -- views ---------------------------------------------------------------------------------
    def affine(self):
        """True when the rates have no nonlinear term."""
        return not self.terms

    def exact(self, v):
        if v[0] != v[1]:
            raise ValueError('coefficient is not an exact rational')
        return v[0]

    def scalar(self):
        """The one function g all nonlinear terms share (the table's scalar function)."""
        keys = {t.g.key() for t in self.terms}
        if len(keys) != 1:
            raise ValueError(f'the nonlinear terms use {len(keys)} functions; one expected')
        return self.terms[0].g

    def box(self, X, U):
        """Exact enclosures of every rate over the state box X and input interval U."""
        out = []
        for i in range(self.n):
            acc = self.base[i]
            for j in range(self.n):
                acc = _add(acc, _mul(self.A[i][j], X[j]))
            acc = _add(acc, _mul(self.B[i], U))
            for t in self.terms:
                v = t.g.over(X[t.state])
                for j, p in t.multiplier:
                    v = _mul(v, _pow(X[j], p))
                acc = _add(acc, _mul(t.coef[i], v))
            out.append(acc)
        return out

    def jacobian(self, X):
        """Exact enclosures of the state Jacobian over the box X: J[i][j] = d f_i / d x_j."""
        J = [[self.A[i][j] for j in range(self.n)] for i in range(self.n)]
        for t in self.terms:
            g = t.g.over(X[t.state]); dg = t.g.d1_over(X[t.state])
            mult = dict(t.multiplier)
            prod = (Q(1), Q(1))
            for j, p in t.multiplier:
                prod = _mul(prod, _pow(X[j], p))
            for j in range(self.n):
                # d/dx_j of g(x_s) prod x_m^p
                d = (Q(0), Q(0))
                if j == t.state:
                    d = _add(d, _mul(dg, prod))
                if j in mult:
                    p = mult[j]; rest = (Q(1), Q(1))
                    for m, pm in t.multiplier:
                        rest = _mul(rest, _pow(X[m], pm - (1 if m == j else 0)))
                    d = _add(d, _mul(g, _mul((Q(p), Q(p)), rest)))
                if d != (Q(0), Q(0)):
                    for i in range(self.n):
                        J[i][j] = _add(J[i][j], _mul(t.coef[i], d))
        return J

    def acceleration(self, X, U):
        """Exact enclosures of x'' = J(x) f(x, u) over the box X, the input held in U."""
        F = self.box(X, U); J = self.jacobian(X)
        out = []
        for i in range(self.n):
            acc = (Q(0), Q(0))
            for j in range(self.n):
                acc = _add(acc, _mul(J[i][j], F[j]))
            out.append(acc)
        return out

    def float_rates(self, x, u):
        """The rates in binary64 from the split form (a reference evaluation)."""
        mid = lambda v: float((v[0]+v[1])/2)
        out = []
        for i in range(self.n):
            s = mid(self.base[i])+sum(mid(self.A[i][j])*x[j] for j in range(self.n))+mid(self.B[i])*u
            for t in self.terms:
                v = t.g.float(x[t.state])
                for j, p in t.multiplier:
                    v *= x[j]**p
                s += mid(t.coef[i])*v
            out.append(s)
        return out


def _add(a, b):
    return (a[0]+b[0], a[1]+b[1])


def _mul(a, b):
    a = (Q(a[0]), Q(a[1])); b = (Q(b[0]), Q(b[1]))
    p = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    return (min(p), max(p))


def _pow(a, k):
    if k == 0:
        return (Q(1), Q(1))
    if k < 0:
        if a[0] <= 0 <= a[1]:
            raise ValueError('negative power of an interval containing zero')
        a = (1/Q(a[1]), 1/Q(a[0])); k = -k
    out = (Q(1), Q(1))
    for _ in range(k):
        out = _mul(out, a)
    if k % 2 == 0 and a[0] < 0 < a[1]:
        out = (Q(0), out[1])
    return out


_RATES = {}


def rates(model):
    """The Rates of a model, by name or UniformModel, built once per process and source."""
    from clarity.uniform_model import load, model_path
    source = load(model_path(model)) if isinstance(model, str) else model
    key = source.source_hash
    if key not in _RATES:
        _RATES[key] = Rates(source)
    return _RATES[key]
