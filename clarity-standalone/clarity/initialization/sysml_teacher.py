"""The pretraining teacher (the reference feedback controller the network imitates),
derived from the SysML model.

From the SysML (clarity.uniform_model): the plant's #ContinuousHold rate equations as exact
forms, its states and input, the safety properties and the input bounds (the DSTL
companion's hold bounds and action bounds), the tracked state (the plant state whose
sensor reading the #Completion condition compares with the #ScenarioInput target) and, for
a state-feedback law, the gains the SysML controller declares. From the design file
(training.pretraining.teacher): the law and its gains.

Laws (the input enters exactly one rate, to the first degree; that state is z, the tracked
state y; x* is the steady state with y at its target):
  cascade        z drives y. The reference z* solves ydot(y, z*) = output_gain (y* - y),
                 clipped to inner_limit_fraction of z's safety bound when given; the input
                 solves zdot(x, u) = inner_gain (z* - z), plus dz*/dy ydot when feedforward.
  rate-feedback  the input solves zdot(x, u) = gain sum_j (x*_j - x_j).
  state-feedback u = -sum_j k_j (x_j - x*_j); k_j the SysML controller attribute the
                 design file names for state j.
The command is clipped to the SysML input range and, given the previous input, its slew
limit. Gains are per second, the SysML rates' time unit, unless the design file gives a
time_unit_seconds to scale them by."""
import math
import sys
from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from clarity.paths import ROOT

for _p in (ROOT/'sysml-models', ROOT/'rl', ROOT/'tools/dstl/src'):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

FUNCTIONS = {'exp': math.exp, 'sqrt': math.sqrt, 'log': math.log, 'sin': math.sin, 'cos': math.cos}


# -- exact forms (clarity.uniform_model): evaluation and differentiation ------------------

def evaluate(form, values):
    total = 0.0
    for monomial, c in form:
        term = float(c)
        for atom, k in monomial:
            term *= atom_value(atom, values)**k
        total += term
    return total


def atom_value(atom, values):
    if atom[0] == 'var':
        return values[atom[1]]
    if atom[0] == 'const':
        return {'pi': math.pi}[atom[1]]
    return FUNCTIONS[atom[1]](evaluate(atom[2], values))


def frozen(form):
    from clarity.uniform_model import _freeze
    return _freeze(form) if isinstance(form, dict) else form


def derivative(form, key):
    """d form / d key, as a form (dict)."""
    from clarity.uniform_model import _mul, _add, _canon
    out = {}
    for monomial, c in (form.items() if isinstance(form, dict) else form):
        for i, (atom, k) in enumerate(monomial):
            rest = [(a, p) for j, (a, p) in enumerate(monomial) if j != i]
            if atom[0] == 'const':
                continue
            if atom[0] == 'var':
                if atom[1] != key:
                    continue
                inner = {(): Fraction(1)}
                own = [(atom, k-1)] if k != 1 else []
            else:
                inner = derivative(dict(atom[2]), key)
                if not inner:
                    continue
                if atom[1] == 'exp':        # (exp a)^k -> k exp(a)^k a'
                    own = [(atom, k)]
                elif atom[1] == 'sqrt':     # (sqrt a)^k -> (k/2) sqrt(a)^(k-2) a'
                    own = [(atom, k-2)] if k != 2 else []
                    c = c*Fraction(1, 2)
                else:
                    raise ValueError('no derivative rule for '+atom[1])
            term = {_canon([*rest, *[(a, p) for a, p in own if p]]): c*k}
            out = _add(out, _mul(term, inner))
    return out


def split_input(form, key):
    """(r, b) with form = r + b * key, b free of key; rejects any other dependence on key."""
    from clarity.uniform_model import _canon
    r, b = {}, {}
    for monomial, c in form.items():
        powers = dict(monomial)
        k = powers.get(('var', key), 0)
        inside = any(a[0] == 'call' and key in repr(a[2]) for a in powers)
        if inside or k not in (0, 1):
            raise ValueError(f'the input {key} does not enter this rate to the first degree')
        if k:
            b[_canon(tuple((a, p) for a, p in monomial if a != ('var', key)))] = c
        else:
            r[monomial] = c
    return r, b


# -- the SysML facts the teacher reads ---------------------------------------------------

@lru_cache(None)
def facts(model):
    from clarity.uniform_model import load, model_path
    from clarity_dstl import bindings
    from clarity.verification.uniform import companion_hold_bounds
    u = load(model_path(model))
    keys = list(u.state_keys)
    forms = dict(zip(keys, u.hold_forms()))
    driven = [k for k, f in forms.items() if any(a == ('var', u.input_key) for m in f for a, _ in m)]
    spec = bindings.get_binding(bindings.GENERIC).build_spec(bindings.extract_model(model_path(model), model_kind=bindings.GENERIC))
    hold = {k.replace('.', '::'): v for k, v in companion_hold_bounds(spec).items()}
    tracked, target = tracked_state(u, spec)
    return dict(u=u, keys=keys, input=u.input_key, forms=forms, driven=driven, hold_bounds=hold,
                tracked=tracked, target=target, input_bounds=input_bounds(u, spec))


def signals(i, nodes):
    n = nodes[i]
    if n.kind == 'Signal':
        return {n.source_path}
    return set().union(*[signals(o, nodes) for o in n.operands]) if n.operands else set()


def constant(i, nodes):
    from decimal import Decimal
    n = nodes[i]
    if n.kind in ('Parameter', 'Literal'):
        return Fraction(Decimal(n.value))
    a = [constant(o, nodes) for o in n.operands]
    if not a or None in a or n.kind not in ('Add', 'Sub', 'Mul', 'Div', 'Abs'):
        return None
    return {'Add': lambda: a[0]+a[1], 'Sub': lambda: a[0]-a[1], 'Mul': lambda: a[0]*a[1], 'Div': lambda: a[0]/a[1],
            'Abs': lambda: abs(a[0])}[n.kind]()


def comparisons(spec):
    nodes = spec.node_map()
    for n in spec.nodes:
        if n.kind in ('Le', 'Ge', 'Lt', 'Gt'):
            yield n, *(nodes[o] for o in n.operands), nodes


def tracked_state(u, spec):
    """The plant state whose sensor reading the completion condition compares with the
    #ScenarioInput target: the companion's comparisons pair a target signal with a reading
    signal, and the SysML sensor step is run to find the plant state the reading measures."""
    # the controller: the part whose definition declares the #Neural action; its #ScenarioInput
    # attributes are the targets
    controllers = [name for name, inst in u.parser.part_instances.items()
                   if any('Neural' in d.metadata for d in u.parser.part_defs[inst.part_type].action_defs)]
    if len(controllers) != 1:
        raise ValueError(f'{u.path.name}: expected one part with a #Neural action, found {controllers}')
    prefix = controllers[0].replace('::', '.')+'.'
    scenario = {q.qualified_name.replace('::', '.') for q in u.parser.parameters
                if 'ScenarioInput' in (q.metadata or []) and q.qualified_name.replace('::', '.').startswith(prefix)}
    targets = {s for n, a, b, nodes in comparisons(spec) for s in signals(a.id, nodes) | signals(b.id, nodes) if s in scenario}
    readings, paired = set(), set()
    for n, a, b, nodes in comparisons(spec):
        sa, sb = signals(a.id, nodes), signals(b.id, nodes)
        for x, y in ((sa, sb), (sb, sa)):
            if x & targets:
                paired |= x & targets
                readings |= {s for s in y if s not in targets and '@' not in s and s.replace('.', '::') not in u.state_keys}
    measured = set()
    for r in readings:
        measured |= probe(u, r.replace('.', '::'))
    if len(measured) != 1:
        raise ValueError(f'{u.path.name}: the completion condition measures {sorted(measured)}, not one plant state')
    if len(paired) != 1:
        raise ValueError(f'{u.path.name}: the completion condition compares {sorted(paired)}, not one target')
    return measured.pop(), paired.pop()


def probe(u, reading_key):
    """The plant states a sensor reading changes with: the SysML sensor step, run with each
    plant state moved in turn."""
    engine = u.engine
    context = reading_key.rsplit('::', 1)[0]
    base = dict(engine.state)
    found = set()
    try:
        for key in u.state_keys:
            values = []
            for v in (1.0, 2.0):
                engine.state.clear(); engine.state.update(base)
                for k in u.state_keys:   # the state and its copies on the plant's physical ports
                    field = k.split('::')[-1]
                    for c in [k, *(c for c in base if c.endswith('::physical::'+field))]:
                        engine.state[c] = 1.5 if k != key else v
                engine.execute_part_step(context, u.dt)
                values.append(engine.state.get(reading_key))
            if values[0] != values[1]:
                found.add(key)
    finally:
        engine.state.clear(); engine.state.update(base)
    return found


def input_bounds(u, spec):
    """The executed input's range and slew limit, from the companion's comparisons of it with
    constants and with the previous input plus or minus a constant (the SysML requirements)."""
    lo = hi = slew = None; executed = None
    for n, a, b, nodes in comparisons(spec):
        for sig, other, left in ((a, b, True), (b, a, False)):
            if sig.kind != 'Signal' or sig.source_path.replace('.', '::') in u.state_keys or '@' in sig.source_path:
                continue
            if not any(s.replace('.', '::') == u.input_key or 'executed' in s.lower() for s in [sig.source_path]):
                continue
            upper = (n.kind in ('Le', 'Lt')) == left
            c = constant(other.id, nodes)
            if c is not None:
                executed = sig.source_path
                lo, hi = (lo, c if hi is None else min(hi, c)) if upper else (c if lo is None else max(lo, c), hi)
            elif other.kind in ('Add', 'Sub') and len(other.operands) == 2:
                d = constant(other.operands[1], nodes)
                if d is not None and nodes[other.operands[0]].kind == 'Signal':
                    slew = abs(d) if slew is None else min(slew, abs(d))
    return dict(signal=executed, low=None if lo is None else float(lo), high=None if hi is None else float(hi),
                slew=None if slew is None else float(slew))


# -- the teacher -------------------------------------------------------------------------

class Teacher:
    def __init__(self, model, settings=None):
        from clarity.design import load
        self.model = model
        self.s = settings if settings is not None else load(model)['training']['pretraining']['teacher']
        f = facts(model)
        self.keys, self.input, self.y = f['keys'], f['input'], f['tracked']
        self.law = self.s['law']
        self.forms = {k: frozen(v) for k, v in f['forms'].items()}
        if self.law != 'state-feedback':   # the input drives one state z
            if len(f['driven']) != 1:
                raise ValueError(f"{model}: law {self.law} needs the input in exactly one rate equation, it is in {len(f['driven'])}")
            self.z = f['driven'][0]
            rest, b = split_input(f['forms'][self.z], self.input)
            self.r, self.b = frozen(rest), frozen(b)
            self.dforms = {(k, j): frozen(derivative(f['forms'][k], j)) for k in (self.y, self.z) for j in self.keys}
        self.bounds = f['hold_bounds']
        scale = self.number(self.s.get('time_unit_seconds', 1))
        self.k = {name: self.number(v)/scale for name, v in self.s.items() if name.endswith('gain')}
        self.target_name = f['target'].split('.')[-1]   # the #ScenarioInput target the tracked state follows
        if self.law == 'state-feedback':
            controller = f['u']
            self.gains = {state: float(controller.values[gain]) for state, gain in self.s['gains'].items()}
        ib = f['input_bounds']
        self.low, self.high, self.slew = ib['low'], ib['high'], ib['slew']

    def number(self, v):
        """A gain: a number, or an expression over SysML attributes written part.attribute."""
        if not isinstance(v, str):
            return float(v)
        import ast
        u = facts(self.model)['u']

        def ev(n):
            if isinstance(n, ast.Expression): return ev(n.body)
            if isinstance(n, ast.Constant): return float(n.value)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                return float(u.values[f'{u.system}::{n.value.id}::{n.attr}'])
            if isinstance(n, ast.BinOp):
                a, b = ev(n.left), ev(n.right)
                return {ast.Add: a+b, ast.Sub: a-b, ast.Mult: a*b, ast.Div: a/b if b else math.inf}[type(n.op)]
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -ev(n.operand)
            raise ValueError('unsupported teacher gain expression: '+v)
        return ev(ast.parse(v, mode='eval'))

    def values(self, x, u=0.0):
        d = dict(zip(self.keys, map(float, x))); d[self.input] = float(u)
        return d

    def steady(self, target):
        """x* with the tracked state at its target and every rate zero."""
        key = f'_steady_{target!r}'
        if key in self.__dict__:
            return self.__dict__[key]
        others = [k for k in self.keys if k != self.y]

        def residual(z):
            vals = dict.fromkeys(self.keys, 0.0); vals[self.y] = float(target); vals[self.z] = z; vals[self.input] = 0.0
            return evaluate(self.forms[self.y], vals)
        if len(self.keys) == 2 and self.z != self.y:
            lo, hi = self.bounds[self.z]
            zs = brentq(residual, float(lo), float(hi), xtol=1e-15, rtol=4*np.finfo(float).eps)
            x = {self.y: float(target), self.z: zs}
        else:   # linear: solve A x + B u + c = 0 with the tracked state fixed
            from clarity.uniform_model import load, model_path
            offset, A, B = load(model_path(self.model)).affine_hold()
            A = np.array(A, float); B = np.array(B, float); c = np.array(offset, float)
            i = self.keys.index(self.y)
            M = np.column_stack([np.delete(A, i, axis=1), B]); rhs = -(c+A[:, i]*float(target))
            sol = np.linalg.solve(M, rhs)
            x = dict(zip(others, sol[:-1])); x[self.y] = float(target)
        out = [x[k] for k in self.keys]
        self.__dict__[key] = out
        return out

    def input_for(self, x, zdot):
        """The input whose zdot(x, u) equals the given rate (z's rate is affine in u)."""
        vals = self.values(x)
        return (zdot-evaluate(self.r, vals))/evaluate(self.b, vals)

    def reference(self, x, target):
        """(z*, dz*/dy): z* with ydot(y, z*) = output_gain (y* - y), clipped to the inner limit,
        and its derivative along y (zero where clipped or at a bound)."""
        vals = self.values(x); ky = self.k['output_gain']; want = ky*(float(target)-vals[self.y])
        dy = lambda z: evaluate(self.dforms[(self.y, self.y)], {**vals, self.z: z})
        dz = lambda z: evaluate(self.dforms[(self.y, self.z)], {**vals, self.z: z})
        linear = all(a[0] == 'var' and k == 1 for m, _ in self.forms[self.y] for a, k in m)
        if linear:   # ydot = c + sum a_j x_j: z exactly
            others = evaluate(self.forms[self.y], {**vals, self.z: 0.0})
            zs = (want-others)/dz(0.0); slope = -(dy(0.0)+ky)/dz(0.0)
        else:        # ydot monotone in z over z's safety bounds
            g = lambda z: evaluate(self.forms[self.y], {**vals, self.z: z})-want
            lo, hi = (float(v) for v in self.bounds[self.z])
            if g(lo)*g(hi) > 0:
                zs = lo if abs(g(lo)) < abs(g(hi)) else hi; slope = 0.0
            else:
                zs = brentq(g, lo, hi, xtol=1e-13, rtol=4*np.finfo(float).eps); slope = -(dy(zs)+ky)/dz(zs)
        frac = self.s.get('inner_limit_fraction')
        if frac is not None:
            lo, hi = (float(v) for v in self.bounds[self.z]); m = float(frac)*min(abs(lo), abs(hi))
            if not -m <= zs <= m:
                zs = min(m, max(-m, zs)); slope = 0.0
        return zs, slope

    def command(self, x, target, previous=None):
        x = list(map(float, x))
        if self.law == 'state-feedback':
            xs = self.steady(target)
            u = -sum(self.gains[k.split('::')[-1]]*(xi-si) for k, xi, si in zip(self.keys, x, xs))
        elif self.law == 'rate-feedback':
            xs = self.steady(target)
            u = self.input_for(x, self.k['gain']*sum(si-xi for xi, si in zip(x, xs)))
        elif self.law == 'cascade':
            zs, slope = self.reference(x, target)
            zdot = self.k['inner_gain']*(zs-x[self.keys.index(self.z)])
            if self.s.get('feedforward'):   # dz*/dt = dz*/dy ydot, ydot at the current state
                zdot = slope*evaluate(self.forms[self.y], self.values(x))+zdot
            u = self.input_for(x, zdot)
        else:
            raise ValueError('unknown teacher law: '+self.law)
        if previous is not None and self.slew is not None:
            u = min(previous+self.slew, max(previous-self.slew, u))
        if self.low is not None:
            u = max(self.low, u)
        if self.high is not None:
            u = min(self.high, u)
        return u
