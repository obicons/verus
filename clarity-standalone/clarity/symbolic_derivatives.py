"""Exact symbolic derivatives of a uniform SysML model's #ContinuousHold rates.

The nonlinear counterpart of UniformModel.affine_hold: the rates are read from
the SysML into expression trees (as UniformModel.form reads them), then
differentiated mechanically. Nothing here names a model, a state or a
constant; it accepts whatever equations the SysML gives.

Expression tree: Const (an exact rational), Pi (the SysML constant pi), Var (a
state or input key), Sum, Prod, Pow (an integer power) and Call (a one-argument
primitive the model imports or declares, bound as simulator.bind_functions
binds it). The constructors add, mul and power simplify as they build: they fold
constants, drop zero terms, collect like terms and like factors, and expand
products over sums, so a derivative comes out as a sum of terms.

diff(expr, key) applies the textbook rules:
    d(a+b) = da + db        d(ab) = a db + b da        d(a^n) = n a^(n-1) da
    d sqrt(a) = da / (2 sqrt(a))                       d exp(a) = exp(a) da
Applied to the rates f it gives the Jacobian J; y'' = J f is the second time
derivative under a held input.

Rates with kinks. RealFunctions::abs is the one non-smooth primitive; the
two-argument RealFunctions::max and min are written exactly through it,
max(a, b) = (a + b)/2 + |a - b|/2 and min(a, b) = (a + b)/2 - |a - b|/2.
Its rule is d|a| = sign(a) da, where the node sign(a) encloses over a box as
1 when a >= 0 on the whole box (|a| is a there), -1 when a <= 0 on it, and
the interval [-1, 1] when the box meets both signs: Clarke's generalized
gradient of |.| at 0 (F. H. Clarke, Optimization and Nonsmooth Analysis,
Wiley 1983, Prop. 2.2.4 and Thm. 2.6.6). So the rates need only be locally
Lipschitz, not differentiable. On a box where no abs argument meets both signs
(Hold.kinks empty), every abs is a or -a there, f is smooth on the box, and J
and y'' = J f are the classical derivatives, enclosed exactly as for smooth
rates. On a box that meets a kink, the J enclosure contains Clarke's
generalized Jacobian there; along a solution x(t) (continuously
differentiable, x' = f), t -> f(x(t)) is then Lipschitz and its derivative,
almost everywhere, lies in the y'' enclosure (Clarke Thm. 2.6.6 with the
chain rule for x in C^1), so y' is Lipschitz with that bound and
y(t+s) - y(t) - s y'(t) lies in (s^2/2) times the y'' enclosure without
y'' existing. sign has no derivative: diff of a sign node raises Kink, and a
term holding one is enclosed by plain interval arithmetic.

enclose(expr, box) bounds a tree over a box of its variables with Arb
(python-flint, 256 bits; each value carried as its two endpoints, see
evaluate): per term, diff gives its derivative in each variable;
where Arb proves that derivative's sign over the box, the term is monotone in
that variable. A term monotone in every variable is evaluated at the two box
corners that minimise and maximise it; any other term is evaluated over the
whole box by plain interval arithmetic (and reported as such).
SymbolicHold.enclose_second bounds y'' this way and also as the interval
product of J and f bounded separately, and keeps the intersection.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from fastq import Q


# -- expression tree ----------------------------------------------------------
@dataclass(frozen=True)
class Const:
    value: object                      # an exact rational (fastq Q)


@dataclass(frozen=True)
class Pi:
    pass


@dataclass(frozen=True)
class Var:
    key: str


@dataclass(frozen=True)
class Sum:
    terms: tuple


@dataclass(frozen=True)
class Prod:
    factors: tuple


@dataclass(frozen=True)
class Pow:
    base: object
    exponent: int


@dataclass(frozen=True)
class Call:
    function: str                      # the primitive's binding (see PRIMITIVES)
    arg: object


ZERO, ONE = Const(Q(0)), Const(Q(1))


@lru_cache(maxsize=None)
def _order(e) -> str:
    return repr(e)


def _const(v) -> Const:
    return Const(Q(v))


def add(*xs):
    """The simplified sum: nested sums flattened, like terms collected, zeros dropped."""
    collected: dict = {}
    order: list = []

    def take(x):
        if isinstance(x, Sum):
            for t in x.terms:
                take(t)
            return
        coef, rest = _split(x)
        if rest not in collected:
            collected[rest] = Q(0)
            order.append(rest)
        collected[rest] += coef
    for x in xs:
        take(x)
    terms = []
    for rest in order:
        c = collected[rest]
        if c != 0:
            terms.append(Const(c) if rest is None else _scaled(c, rest))
    if not terms:
        return ZERO
    if len(terms) == 1:
        return terms[0]
    return Sum(tuple(sorted(terms, key=_order)))


def _split(x):
    """(coefficient, the rest) of a term; the rest is None for a constant."""
    if isinstance(x, Const):
        return x.value, None
    if isinstance(x, Prod) and isinstance(x.factors[0], Const):
        rest = x.factors[1:]
        return x.factors[0].value, rest[0] if len(rest) == 1 else Prod(rest)
    return Q(1), x


def _scaled(c, rest):
    if c == 1:
        return rest
    factors = rest.factors if isinstance(rest, Prod) else (rest,)
    return Prod((Const(c), *factors))


def mul(*xs):
    """The simplified product: constants folded, like factors collected into
    integer powers, and the product expanded over any sum factor."""
    coef = Q(1)
    exponents: dict = {}
    order: list = []

    def take(x, n=1):
        nonlocal coef
        if isinstance(x, Const):
            coef *= x.value ** n
        elif isinstance(x, Prod):
            for f in x.factors:
                take(f, n)
        elif isinstance(x, Pow):
            take(x.base, n * x.exponent)
        else:
            if x not in exponents:
                exponents[x] = 0
                order.append(x)
            exponents[x] += n
    for x in xs:
        take(x)
    if coef == 0:
        return ZERO
    factors = [b if n == 1 else Pow(b, n) for b in order if (n := exponents[b]) != 0]
    sums = [f for f in factors if isinstance(f, Sum)]
    if sums:
        first = sums[0]
        rest = [f for f in factors if f is not first]
        return add(*(mul(Const(coef), t, *rest) for t in first.terms))
    factors.sort(key=_order)
    if coef != 1:
        factors.insert(0, Const(coef))
    if not factors:
        return Const(coef)
    if len(factors) == 1:
        return factors[0]
    return Prod(tuple(factors))


def power(base, n: int):
    """base^n for an integer n, simplified (as mul collects it)."""
    if not isinstance(n, int):
        raise ValueError(f"non-integer power {n}")
    if n == 0:
        return ONE
    return mul(Pow(base, n)) if not isinstance(base, Const) else Const(base.value ** n)


def neg(x):
    return mul(Const(Q(-1)), x)


# -- primitives -----------------------------------------------------------------
# Each callable a model may use, by its binding as simulator.bind_functions
# binds it: imported standard-library members by qualified name, and
# #AnalyticFunction calc defs by name. Per primitive: its Arb evaluation (each
# is increasing on its domain, so evaluate takes it at the range's ends) and
# its derivative in its argument. A model calling anything else is rejected.
PRIMITIVES = {
    "RealFunctions::sqrt": (lambda a: a.sqrt(),
                            lambda arg: mul(Const(Q(1, 2)), power(Call("RealFunctions::sqrt", arg), -1))),
    "exp": (lambda a: a.exp(),
            lambda arg: Call("exp", arg)),
}

# The non-smooth primitive and its generalized derivative (module docstring, "Rates with kinks").
ABS = "RealFunctions::abs"
SIGN = "sign"                          # internal: the generalized derivative of abs, never read from SysML
TWO_ARGUMENT = {"RealFunctions::max": 1, "RealFunctions::min": -1}   # written through abs (the sign of |a - b|/2)


class Kink(ValueError):
    """diff of a sign node: sign(a) has no derivative where a changes sign."""


def _binding(parser, name: str) -> str:
    source = parser.functions.get(name)
    if source is None:
        raise ValueError(f"call to undeclared function {name}")
    binding = name if source == "#AnalyticFunction" else source
    if binding not in PRIMITIVES and binding != ABS and binding not in TWO_ARGUMENT:
        raise ValueError(f"no derivative rule for function {name} ({source})")
    return binding


def abs_(a):
    """|a| as a tree node."""
    return Call(ABS, a)


def extremum(binding: str, a, b):
    """max(a, b) or min(a, b), exactly: (a + b)/2 +- |a - b|/2."""
    half = Const(Q(1, 2))
    return add(mul(half, a), mul(half, b),
               mul(Const(Q(TWO_ARGUMENT[binding], 2)), abs_(add(a, neg(b)))))


# -- differentiation --------------------------------------------------------------
@lru_cache(maxsize=None)
def diff(e, key: str):
    """d e / d key, simplified."""
    if isinstance(e, (Const, Pi)):
        return ZERO
    if isinstance(e, Var):
        return ONE if e.key == key else ZERO
    if isinstance(e, Sum):
        return add(*(diff(t, key) for t in e.terms))
    if isinstance(e, Prod):
        return add(*(mul(diff(f, key), *e.factors[:i], *e.factors[i + 1:])
                     for i, f in enumerate(e.factors)))
    if isinstance(e, Pow):
        return mul(Const(Q(e.exponent)), power(e.base, e.exponent - 1), diff(e.base, key))
    if isinstance(e, Call):
        if e.function == SIGN:
            raise Kink(f"sign({show(e.arg)}) has no derivative")
        if e.function == ABS:
            return mul(Call(SIGN, e.arg), diff(e.arg, key))
        return mul(PRIMITIVES[e.function][1](e.arg), diff(e.arg, key))
    raise TypeError(f"not an expression: {e!r}")


@lru_cache(maxsize=None)
def variables(e) -> frozenset:
    if isinstance(e, Var):
        return frozenset({e.key})
    if isinstance(e, Sum):
        return frozenset().union(*map(variables, e.terms))
    if isinstance(e, Prod):
        return frozenset().union(*map(variables, e.factors))
    if isinstance(e, Pow):
        return variables(e.base)
    if isinstance(e, Call):
        return variables(e.arg)
    return frozenset()


def terms(e) -> tuple:
    return e.terms if isinstance(e, Sum) else (e,)


def calls(e, function: str) -> list:
    """Every Call node of the given primitive in a tree (inner calls included)."""
    if isinstance(e, Call):
        return ([e] if e.function == function else []) + calls(e.arg, function)
    if isinstance(e, Sum):
        return [c for t in e.terms for c in calls(t, function)]
    if isinstance(e, Prod):
        return [c for f in e.factors for c in calls(f, function)]
    if isinstance(e, Pow):
        return calls(e.base, function)
    return []


# -- reading the SysML ------------------------------------------------------------
def tree(model, expr, context: str, variable_keys, earlier=None):
    """The expression tree of a SysML expression, resolved as UniformModel.form
    resolves it: literals as written, parameters as their exact source
    literals, the keys in `variable_keys` as variables, keys in `earlier`
    replaced by their trees, calls bound to their primitives."""
    from sysml_parser import LiteralExpr, RefExpr, BinaryExpr, UnaryExpr, CallExpr
    from clarity.uniform_model import exact
    state = model.engine.state
    resolver = model._Evaluator(state, context, model.parser.ref_bindings, model.system, strict=True)
    earlier = earlier or {}

    def t(e):
        if isinstance(e, LiteralExpr):
            if type(e.value) is bool:
                raise ValueError(f"{context}: boolean in an arithmetic expression")
            return _const(exact(e.value, e.text))
        if isinstance(e, RefExpr):
            local = model._canonical(state, f"{context}::" + "::".join(e.path))
            if local in earlier:
                return earlier[local]
            key = resolver._resolve_key(e.path)
            if key is None and tuple(e.path) == ("pi",):
                return Pi()
            if key is None:
                raise ValueError(f"{context}: unresolved " + ".".join(e.path))
            key = model._canonical(state, key)
            if key in earlier:
                return earlier[key]
            if key in variable_keys:
                return Var(key)
            return _const(exact(state[key], model.key_text(key)))
        if isinstance(e, UnaryExpr) and e.op == "-":
            return neg(t(e.operand))
        if isinstance(e, BinaryExpr) and e.op == "+":
            return add(t(e.left), t(e.right))
        if isinstance(e, BinaryExpr) and e.op == "-":
            return add(t(e.left), neg(t(e.right)))
        if isinstance(e, BinaryExpr) and e.op == "*":
            return mul(t(e.left), t(e.right))
        if isinstance(e, BinaryExpr) and e.op == "/":
            divisor = t(e.right)
            if divisor == ZERO:
                raise ValueError(f"{context}: division by zero")
            return mul(t(e.left), power(divisor, -1))
        if isinstance(e, CallExpr):
            binding = _binding(model.parser, e.name)
            if binding in TWO_ARGUMENT and len(e.args) == 2:
                return extremum(binding, t(e.args[0]), t(e.args[1]))
            if binding not in TWO_ARGUMENT and len(e.args) == 1:
                return Call(binding, t(e.args[0]))
            raise ValueError(f"{context}: {e.name} called with {len(e.args)} arguments")
        raise ValueError(f"{context}: expression outside the symbolic arithmetic")
    return t(expr)


class Hold:
    """A model's #ContinuousHold rates f(x, u) as trees, their Jacobians
    J = df/dx and B = df/du, and y'' = J f (the second time derivative with
    the input held): derived from the SysML (SymbolicHold) or read from the
    model's derivative file, which the table build writes first (derivatives)."""
    states: tuple
    input: str
    rates: tuple
    jacobian: tuple
    input_jacobian: tuple
    second: tuple

    def box(self, state_box, input_range) -> dict:
        """The variable box: each state's (low, high) and the input's (low, high)."""
        out = {k: (Q(a), Q(b)) for k, (a, b) in zip(self.states, state_box)}
        out[self.input] = (Q(input_range[0]), Q(input_range[1]))
        return out

    def enclose_rates(self, box: dict) -> list:
        """Exact rational enclosures (low, high) of each rate over the box."""
        return [enclose(f, box) for f in self.rates]

    def enclose_jacobian(self, box: dict) -> list:
        """Exact rational enclosures of each entry of J = df/dx over the box."""
        return [[enclose(e, box) for e in row] for row in self.jacobian]

    def enclose_second(self, box: dict) -> list:
        """Exact rational enclosures (low, high) of y'' = J f over the box. Two
        enclosures of each row, both valid, are intersected: the expanded sum
        y''_i bounded term by term (enclose), and each J_ij and f_j enclosed
        by itself, then multiplied and summed as intervals. Multiplying out
        J f can split one quantity into terms that each take their worst
        corner (the reactor); keeping J and f apart can lose a factor
        common to both (the square roots of the tanks). Neither is chosen by
        model: the intersection keeps the tighter end of each."""
        rates = self.enclose_rates(box)
        out = []
        for i, row in enumerate(self.jacobian):
            lo, hi = enclose(self.second[i], box)
            flo, fhi = Q(0), Q(0)
            for J_ij, (a, b) in zip(row, rates):
                c, d = enclose(J_ij, box)
                products = (a * c, a * d, b * c, b * d)
                flo, fhi = flo + min(products), fhi + max(products)
            lo, hi = max(lo, flo), min(hi, fhi)
            if lo > hi:
                raise ValueError("the two enclosures of y'' do not meet")
            out.append((lo, hi))
        return out

    def kinks(self, box: dict) -> list:
        """The abs arguments of the rates whose enclosure over the box meets both signs (as text).
        Empty: the rates are smooth on the box, and J and y'' = J f are their classical
        derivatives there. Otherwise the enclosures are of Clarke's generalized derivatives
        (module docstring), which need only Lipschitz rates."""
        from flint import ctx
        old = ctx.prec
        ctx.prec = 256
        try:
            out = []
            for a in sorted({c.arg for f in self.rates for c in calls(f, ABS)}, key=_order):
                lo, hi = evaluate(a, box)
                if lo < 0 < hi:
                    out.append(self.show(a))
            return out
        finally:
            ctx.prec = old

    def smooth(self, box: dict) -> bool:
        """True when no kink of the rates is in the box (kinks)."""
        return not self.kinks(box)

    def name(self, key: str) -> str:
        return key.rsplit("::", 1)[-1]

    def show(self, e) -> str:
        return show(e, self.name)


class SymbolicHold(Hold):
    """The derivatives derived from the model's SysML."""

    def __init__(self, model):
        from clarity.uniform_model import load
        self.model = load(model) if isinstance(model, str) else model
        m = self.model
        self.states = tuple(m.state_keys)
        self.input = m.input_key
        keys = set(self.states) | {self.input}
        earlier, rates = {}, []
        # The plant step's assignments, as UniformModel.hold_forms reads them.
        for sa in m.parser.step_actions:
            if sa.context != m.plant_context:
                continue
            hold = "ContinuousHold" in sa.metadata
            if sa.condition is not None and (hold or not rates):
                raise ValueError(f"{m.path.name}: conditional assignment in the plant step")
            if hold:
                rates.append(tree(m, sa.expression, m.plant_context, keys, earlier))
            elif not rates:
                earlier[m._canonical(m.engine.state, sa.target_key)] = \
                    tree(m, sa.expression, m.plant_context, keys, earlier)
        self.rates = tuple(rates)
        self.jacobian = tuple(tuple(diff(f, x) for x in self.states) for f in self.rates)
        self.input_jacobian = tuple(diff(f, self.input) for f in self.rates)
        self.second = tuple(add(*(mul(J_ij, f_j) for J_ij, f_j in zip(row, self.rates)))
                            for row in self.jacobian)

    def record(self) -> dict:
        """The derivative file's content: the SysML it was derived from (path and sha256), the
        state and input keys, every tree (to_json) and, for reading, each as text."""
        from clarity.paths import ROOT
        text = lambda e: self.show(e)
        groups = dict(rates=self.rates, jacobian=self.jacobian, input_jacobian=self.input_jacobian, second=self.second)
        nested = lambda g, f: [nested(x, f) for x in g] if isinstance(g, tuple) else f(g)
        return dict(schema=SCHEMA, model=self.model.path.parent.name,
                    source=self.model.path.relative_to(ROOT.resolve()).as_posix(),
                    source_sha256=self.model.source_hash, states=list(self.states), input=self.input,
                    trees={k: nested(g, to_json) for k, g in groups.items()},
                    text={k: nested(g, text) for k, g in groups.items()})


class FileHold(Hold):
    """The derivatives read from a derivative file (record)."""

    def __init__(self, record: dict):
        if record.get("schema") != SCHEMA:
            raise ValueError(f"not a derivative file of schema {SCHEMA}")
        self.record = record
        self.states = tuple(record["states"])
        self.input = record["input"]
        t = record["trees"]
        self.rates = tuple(from_json(x) for x in t["rates"])
        self.jacobian = tuple(tuple(from_json(x) for x in row) for row in t["jacobian"])
        self.input_jacobian = tuple(from_json(x) for x in t["input_jacobian"])
        self.second = tuple(from_json(x) for x in t["second"])


# -- derivative files -------------------------------------------------------------
# One file per uniform model, DERIVATIVES/<model folder>.json, written by the table
# build before anything else (clarity/taylor_lookup/regenerate.py, step 0) from the
# model's SysML, and recorded into the checkout with the tables. Code that needs a
# model's derivatives reads them from its file (derivatives); a file whose SysML
# changed since it was written is refused.
SCHEMA = "clarity.symbolic-derivatives.v1"


def derivative_dir():
    from clarity.paths import ROOT
    return ROOT / "clarity/taylor_lookup/derivatives"


def to_json(e):
    if isinstance(e, Const):
        return ["const", str(e.value)]
    if isinstance(e, Pi):
        return ["pi"]
    if isinstance(e, Var):
        return ["var", e.key]
    if isinstance(e, Sum):
        return ["sum", [to_json(t) for t in e.terms]]
    if isinstance(e, Prod):
        return ["prod", [to_json(f) for f in e.factors]]
    if isinstance(e, Pow):
        return ["pow", to_json(e.base), e.exponent]
    if isinstance(e, Call):
        return ["call", e.function, to_json(e.arg)]
    raise TypeError(f"not an expression: {e!r}")


def from_json(x):
    """The tree of a to_json form, rebuilt exactly as written (no simplification)."""
    kind = x[0]
    if kind == "const":
        return Const(Q(x[1]))
    if kind == "pi":
        return Pi()
    if kind == "var":
        return Var(x[1])
    if kind == "sum":
        return Sum(tuple(from_json(t) for t in x[1]))
    if kind == "prod":
        return Prod(tuple(from_json(f) for f in x[1]))
    if kind == "pow":
        return Pow(from_json(x[1]), int(x[2]))
    if kind == "call":
        if x[1] not in PRIMITIVES and x[1] not in (ABS, SIGN):
            raise ValueError(f"no primitive {x[1]}")
        return Call(x[1], from_json(x[2]))
    raise ValueError(f"unknown tree node {kind}")


def write(name: str, directory) -> Path:
    """Derive the model's derivatives from its SysML and write its file."""
    import json
    from pathlib import Path
    from clarity.uniform_model import model_path
    record = SymbolicHold(str(model_path(name))).record()
    out = Path(directory) / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n")
    return out


_LOADED: dict = {}


def derivatives(model) -> FileHold:
    """A model's derivatives from its derivative file. `model`: a uniform model folder name, or
    an object with the loaded uniform model (`.source`) or its SysML path (`.path`). The file
    must have been written from the model's present SysML."""
    import hashlib
    import json
    from pathlib import Path
    from clarity.uniform_model import model_path
    if isinstance(model, str):
        path = model_path(model) if "/" not in model else Path(model)
    else:
        path = Path(getattr(getattr(model, "source", model), "path"))
    path = path.resolve()
    name = path.parent.name
    source_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    key = (name, source_sha)
    if key not in _LOADED:
        f = derivative_dir() / f"{name}.json"
        if not f.exists():
            raise FileNotFoundError(f"{f}: no derivative file for {name}; the table build writes it "
                                    f"(python -m clarity.symbolic_derivatives --model {name} --output {f.parent})")
        record = json.loads(f.read_text())
        if record.get("source_sha256") != source_sha:
            raise ValueError(f"{f} was derived from another version of {path}; rebuild it from the SysML")
        _LOADED[key] = FileHold(record)
    return _LOADED[key]


# -- Arb evaluation and enclosures ------------------------------------------------
def _arb(q):
    from flint import arb, fmpq
    q = Q(q)
    return arb(fmpq(int(q.numerator), int(q.denominator)))


def _q(a):
    f = a.fmpq()
    return Q(int(f.p), int(f.q))


def _span(ball):
    """The exact Arb endpoints (lower, upper) of a ball."""
    if not ball.is_finite():
        raise ValueError("no finite enclosure over the box")
    return ball.lower(), ball.upper()


def evaluate(e, box: dict):
    """An enclosure (lower, upper) of e over the box {key: (low, high)} (a
    point where low == high). Each value is carried as its two endpoints,
    exact Arb points; every operation is computed on endpoints with Arb and
    rounded outward (lower end of the lower result, upper end of the upper),
    since an Arb ball over a wide box loses the endpoints' order."""
    from flint import arb
    memo: dict = {}

    def mul2(a, b):
        products = [p * q for p in a for q in b]
        return min(p.lower() for p in products), max(p.upper() for p in products)

    def ev(x):
        if x in memo:
            return memo[x]
        if isinstance(x, Const):
            v = _span(_arb(x.value))
        elif isinstance(x, Pi):
            v = _span(arb.pi())
        elif isinstance(x, Var):
            lo, hi = box[x.key]
            v = _arb(lo).lower(), _arb(hi).upper()
        elif isinstance(x, Sum):
            parts = [ev(t) for t in x.terms]
            v = _span(sum((p[0] for p in parts), arb(0)))[0], _span(sum((p[1] for p in parts), arb(0)))[1]
        elif isinstance(x, Prod):
            v = ev(x.factors[0])
            for f in x.factors[1:]:
                v = mul2(v, ev(f))
        elif isinstance(x, Pow):
            lo, hi = ev(x.base)
            n = x.exponent
            if n < 0:
                if lo <= 0 <= hi:
                    raise ValueError(f"{x!r}: a negative power of a range holding zero")
                lo, hi = _span(1 / hi)[0], _span(1 / lo)[1]
                n = -n
            if n % 2 or lo >= 0:                      # increasing on the range
                v = _span(lo ** n)[0], _span(hi ** n)[1]
            elif hi <= 0:                             # even power, decreasing
                v = _span(hi ** n)[0], _span(lo ** n)[1]
            else:                                     # even power over zero
                v = arb(0), max(_span(lo ** n)[1], _span(hi ** n)[1])
        elif isinstance(x, Call) and x.function == ABS:
            lo, hi = ev(x.arg)
            if lo >= 0:
                v = lo, hi
            elif hi <= 0:
                v = -hi, -lo
            else:                                     # the box meets the kink
                v = arb(0), max(-lo, hi)
        elif isinstance(x, Call) and x.function == SIGN:
            lo, hi = ev(x.arg)
            v = (arb(1), arb(1)) if lo >= 0 else (arb(-1), arb(-1)) if hi <= 0 else (arb(-1), arb(1))
        elif isinstance(x, Call):
            f = PRIMITIVES[x.function][0]             # increasing on its domain
            lo, hi = ev(x.arg)
            v = _span(f(lo))[0], _span(f(hi))[1]
        else:
            raise TypeError(f"not an expression: {x!r}")
        if not (v[0].is_finite() and v[1].is_finite()):
            raise ValueError(f"no finite enclosure of {x!r} over the box")
        memo[x] = v
        return v
    return ev(e)


def _term_enclosure(term, box):
    """(low, high, how) for one term: 'monotone' with the corner evaluations,
    or 'interval' when a derivative's sign is not proved over the box."""
    directions = {}
    for key in sorted(variables(term)):
        lo, hi = box[key]
        if lo == hi:
            directions[key] = 0
            continue
        try:
            slope_lo, slope_hi = evaluate(diff(term, key), box)
        except Kink:                                  # a sign node: no derivative to prove monotonicity
            directions = None
            break
        if slope_lo >= 0:
            directions[key] = 1
        elif slope_hi <= 0:
            directions[key] = -1
        else:
            directions = None
            break
    if directions is None:
        lo, hi = evaluate(term, box)
        return _q(lo), _q(hi), "interval"
    low_corner = {k: (box[k][0],) * 2 if d >= 0 else (box[k][1],) * 2 for k, d in directions.items()}
    high_corner = {k: (box[k][1],) * 2 if d >= 0 else (box[k][0],) * 2 for k, d in directions.items()}
    return (_q(evaluate(term, low_corner)[0]), _q(evaluate(term, high_corner)[1]), "monotone")


def resolve(e, box: dict):
    """e on the box: every abs or sign node whose argument Arb proves to keep one sign over the
    box replaced by its branch there (|a| by a or -a, sign(a) by 1 or -1), and the tree simplified
    again. Equal to e on the box; a box with no kink gives the smooth tree, so it is enclosed as
    tightly as smooth rates are. A tree with no abs or sign node is returned as it is."""
    if isinstance(e, Call):
        arg = resolve(e.arg, box)
        if e.function in (ABS, SIGN):
            lo, hi = evaluate(arg, box)
            if lo >= 0:
                return arg if e.function == ABS else ONE
            if hi <= 0:
                return neg(arg) if e.function == ABS else Const(Q(-1))
        return Call(e.function, arg)
    if isinstance(e, Sum):
        return add(*(resolve(t, box) for t in e.terms))
    if isinstance(e, Prod):
        return mul(*(resolve(f, box) for f in e.factors))
    if isinstance(e, Pow):
        return power(resolve(e.base, box), e.exponent)
    return e


def enclose(e, box: dict, prec: int = 256, detail: bool = False):
    """An exact rational enclosure (low, high) of e over the box, term by term
    (see the module docstring), after resolving the kinks the box avoids (resolve).
    detail=True also returns each term's method."""
    from flint import ctx
    old = ctx.prec
    ctx.prec = prec
    try:
        if calls(e, ABS) or calls(e, SIGN):
            e = resolve(e, box)
        low, high, how = Q(0), Q(0), []
        for t in terms(e):
            a, b, m = _term_enclosure(t, box)
            low, high = low + a, high + b
            how.append(m)
    finally:
        ctx.prec = old
    return ((low, high), how) if detail else (low, high)


# -- display ----------------------------------------------------------------------
def show(e, name=lambda k: k) -> str:
    def s(x, top=False):
        if isinstance(x, Const):
            return str(x.value)
        if isinstance(x, Pi):
            return "pi"
        if isinstance(x, Var):
            return name(x.key)
        if isinstance(x, Sum):
            body = " + ".join(s(t) for t in x.terms).replace("+ -", "- ")
            return body if top else f"({body})"
        if isinstance(x, Prod):
            return "*".join(s(f) for f in x.factors)
        if isinstance(x, Pow):
            return f"{s(x.base)}^{x.exponent}" if x.exponent > 0 else f"{s(x.base)}^({x.exponent})"
        if isinstance(x, Call):
            return f"{x.function.rsplit('::', 1)[-1]}({s(x.arg, True)})"
        return repr(x)
    return s(e, True)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Symbolic derivatives of a uniform model's #ContinuousHold rates.")
    p.add_argument("--model", required=True, help="uniform model folder names, comma separated")
    p.add_argument("--output", help="write each model's derivative file into this folder (default: print them)")
    args = p.parse_args(argv)
    if args.output:
        for name in args.model.split(","):
            print(write(name, args.output))
        return
    from clarity.uniform_model import model_path
    h = SymbolicHold(str(model_path(args.model)))
    names = [h.name(k) for k in h.states]
    for i, n in enumerate(names):
        print(f"f[{n}] = {h.show(h.rates[i])}")
    for i, n in enumerate(names):
        for j, m in enumerate(names):
            print(f"d f[{n}] / d {m} = {h.show(h.jacobian[i][j])}")
        print(f"d f[{n}] / d {h.name(h.input)} = {h.show(h.input_jacobian[i])}")
    for i, n in enumerate(names):
        print(f"{n}'' = {h.show(h.second[i])}")


if __name__ == "__main__":
    main()
