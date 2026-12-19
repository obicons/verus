"""Everything the pipeline needs to know about a continuous model, read from its SysML file once.

facts(model) collects, from the SysML (and the DSTL companion generated from it):
- the plant: its states (SysML order), its input, the executed input, the hold, the deadline,
  the required hold, the declared initial values;
- the rate equations split by form (clarity.rate_forms): affine or not, and the nonlinear terms;
- the sensors: each reading's field, the state it measures, its quantization step, its scale and
  whether it carries a calibration offset; the reading delay (the SysML execution order);
- the safety bounds of every bounded state (the companion's throughout-each-hold bounds), the
  input range, and a slew limit on the executed input where a #Prohibition sets one;
- the start groups, the tracked state and the target of the completion condition, and the
  controller's #Neural interface;
and computes from them:
- the shield state (the bounded states and the states their rate equations read, closed under
  reading) and the free coordinates (the other states);
- the invariants (state combinations whose rate has no nonlinear term);
- the detected properties that choose the pipeline's methods (`properties`).

`python -m clarity.facts --model M[,M...] --output DIR` writes them as DIR/<model>.facts.json.
Every value is exact (rationals as strings) or a SysML name; nothing is typed per model.
"""
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import json

SCHEMA = 'clarity.facts.v1'


def _source(model):
    from clarity.uniform_model import load, model_path
    if isinstance(model, Path) or (isinstance(model, str) and '/' in model):
        return load(Path(model))
    return load(model_path(model))


def _name(model):
    return Path(model).parent.name if isinstance(model, Path) or '/' in str(model) else str(model)


@lru_cache(maxsize=32)
def _cached(path, sha):
    """The facts of the SysML file at path: read once, then saved beside it as .facts.json (a
    generated file, keyed by the SysML file's hash and the extraction code's hash) and reused."""
    import hashlib, os
    code = hashlib.sha256(b''.join((Path(__file__).parent/n).read_bytes() for n in _CODE)).hexdigest()
    saved = Path(path).with_name('.facts.json')
    try:
        record = json.loads(saved.read_text())
        if record.get('sysml_sha256') == sha and record.get('code_sha256') == code:
            return record['facts']
    except (OSError, ValueError, KeyError):
        pass
    f = json.loads(json.dumps(_collect(path), default=str))
    tmp = saved.with_name(f'.facts.{os.getpid()}.tmp')
    try:
        tmp.write_text(json.dumps(dict(sysml_sha256=sha, code_sha256=code, facts=f), indent=1)+'\n')
        os.replace(tmp, saved)
    except OSError:
        pass
    return f


# the extraction code (relative to clarity/): a change to any of it reads the SysML again
_CODE = ('facts.py', 'rate_forms.py', 'uniform_model.py', 'verification/linear_spec.py', 'verification/ekf_model.py',
         'taylor_lookup/table_inputs.py', 'initialization/sysml_teacher.py')


def facts(model):
    """The model's facts (a dict), once per SysML file content."""
    u = _source(model)
    return _cached(str(u.path.resolve()), u.source_hash)


def _rel(u, key):
    """A full key relative to the system part (as UniformModel.value and start_groups take it)."""
    return key.split(u.system + '::', 1)[1]


def _slew(u):
    """The executed input's slew limit: a #Prohibition bounding it within previous +- c (both sides,
    the same constant c), previous another value. None when the SysML sets none."""
    from sysml_parser import BinaryExpr, RefExpr
    executed = u.executed_input_key
    found = []
    for req in u.prohibitions():
        ev = u._Evaluator(u.engine.state, req.context, u.parser.ref_bindings, u.system, strict=True,
                          functions=u.engine.functions)
        def key(e):
            if not isinstance(e, RefExpr):
                return None
            k = ev._resolve_key(e.path)
            return None if k is None else u.origin(u._canonical(u.engine.state, k))
        stack = [req.expression]
        while stack:
            e = stack.pop()
            if isinstance(e, BinaryExpr) and e.op == 'and':
                stack += [e.left, e.right]; continue
            if not (isinstance(e, BinaryExpr) and e.op in ('>=', '<=')) or key(e.left) != executed:
                continue
            r = e.right
            if not (isinstance(r, BinaryExpr) and r.op in ('+', '-')):
                continue
            previous = key(r.left)
            if previous is None or previous == executed:
                continue
            try:
                c = Fraction(u.evaluate(r.right, req.context, Fraction, lambda k, p: None))
            except (ValueError, TypeError):
                continue
            found.append((e.op, 1 if r.op == '+' else -1, previous, c))
    if not found:
        return None
    if {(op, sign) for op, sign, _, _ in found} != {('>=', -1), ('<=', 1)} or len({(p, c) for _, _, p, c in found}) != 1:
        raise ValueError(f'{u.path.name}: the slew requirement is not executed within previous +- c')
    _, _, previous, c = found[0]
    return dict(previous=previous, limit=str(c))


def _nullspace(rows, n):
    """A basis of {l : row . l = 0 for every row}, exact (Gauss-Jordan over the rationals)."""
    m = [list(r) for r in rows]; pivots = []; i = 0
    for j in range(n):
        p = next((k for k in range(i, len(m)) if m[k][j] != 0), None)
        if p is None:
            continue
        m[i], m[p] = m[p], m[i]; m[i] = [v/m[i][j] for v in m[i]]
        for k in range(len(m)):
            if k != i and m[k][j] != 0:
                f = m[k][j]; m[k] = [a-f*b for a, b in zip(m[k], m[i])]
        pivots.append(j); i += 1
    basis = []
    for free in (j for j in range(n) if j not in pivots):
        v = [Fraction(0)]*n; v[free] = Fraction(1)
        for r, j in enumerate(pivots):
            v[j] = -m[r][free]
        basis.append(v)
    return basis


def _invariants(r):
    """The combinations l of the states with l . coef_k = 0 for every nonlinear term k (their rate
    has no nonlinear term); needs exact coefficients."""
    if not r.terms or any(v[0] != v[1] for t in r.terms for v in t.coef):
        return []
    rows = [[Fraction(str(v[0])) for v in t.coef] for t in r.terms]
    return [[str(x) for x in v] for v in _nullspace(rows, r.n)]


class _Lin:
    """a q + b, q a reading's quantize value: to read the constant factor a reading applies to it."""
    def __init__(self, a, b=Fraction(0)): self.a, self.b = Fraction(a), Fraction(b)
    def _c(self, o): return o if isinstance(o, _Lin) else _Lin(0, o)
    def __add__(self, o): o = self._c(o); return _Lin(self.a+o.a, self.b+o.b)
    __radd__ = __add__
    def __neg__(self): return _Lin(-self.a, -self.b)
    def __sub__(self, o): return self+(-self._c(o))
    def __rsub__(self, o): return self._c(o)-self
    def __mul__(self, o):
        if isinstance(o, _Lin): raise ValueError('a reading multiplies two quantized values')
        return _Lin(self.a*o, self.b*o)
    __rmul__ = __mul__
    def __truediv__(self, o):
        if isinstance(o, _Lin): raise ValueError('a reading divides by a quantized value')
        return _Lin(self.a/o, self.b/o)


def _readings(u, path):
    """Per reading field the controller accepts (SysML order): the plant state it measures, the
    quantization step, the scale (the reading is quantize(.)/scale), and whether it carries a
    calibration offset (quantize(x + a + c (x - reference), step))."""
    from types import SimpleNamespace
    from sysml_parser import CallExpr, RefExpr
    from clarity.uniform_model import readings
    from clarity.verification.ekf_model import _offset_form
    assigns = {}
    for sa in u.parser.step_actions:
        assigns.setdefault(sa.target_key.split('::')[-1], []).append(sa)
    out = []
    for field in readings(path):
        item = [sa for sa in assigns.get(field, []) if '::reading::' in sa.target_key]
        if len(item) != 1:
            raise ValueError(f'{u.path.name}: reading {field} is not assigned once in the sensor step')
        sa = item[0]
        if isinstance(sa.expression, RefExpr):   # the item field from a sensor attribute
            local = [a for a in assigns.get(sa.expression.path[-1], []) if '::reading::' not in a.target_key and a.context == sa.context]
            if len(local) != 1:
                raise ValueError(f'{u.path.name}: reading {field}: its sensor value is not assigned once')
            sa = local[0]
        calls = []
        stack = [sa.expression]
        while stack:
            e = stack.pop()
            if isinstance(e, CallExpr) and e.name == 'quantize':
                calls.append(e); continue
            for name in ('left', 'right', 'operand'):
                if getattr(e, name, None) is not None:
                    stack.append(getattr(e, name))
        if len(calls) != 1:
            raise ValueError(f'{u.path.name}: reading {field} is not one quantize(.) term')
        q = calls[0]
        step = u.form(q.args[1], sa.context, set())
        if set(step) - {()}:
            raise ValueError(f'{u.path.name}: reading {field}: the quantization step is not constant')
        if isinstance(q.args[0], RefExpr):
            state = u.origin(u._canonical(u.engine.state, u.ref_key(q.args[0].path, sa.context))); offset = False
        else:
            state = _offset_form(u, SimpleNamespace(expression=q, context=sa.context), u.path.name, field)[0]; offset = True
        if state not in u.state_keys:
            raise ValueError(f'{u.path.name}: reading {field} does not measure a plant state')
        lookup = lambda k, p: Fraction(0) if k is not None and u.is_mutable(k) else None
        v = u.evaluate(sa.expression, sa.context, Fraction, lookup,
                       lambda name, args: _Lin(1) if name == 'quantize' else (_ for _ in ()).throw(ValueError(name)))
        if not isinstance(v, _Lin) or v.b != 0 or v.a == 0:
            raise ValueError(f'{u.path.name}: reading {field} is not a constant multiple of its quantized value')
        from sysml_parser import BinaryExpr
        e = sa.expression   # direct: quantize(.) itself, or quantize(.) divided by a constant
        direct = e is q or (isinstance(e, BinaryExpr) and e.op == '/' and e.left is q)
        out.append(dict(field=field, state=state, step=str(Fraction(step.get((), 0))), scale=str(1/v.a), offset=offset, direct=direct,
                        attribute=sa.target_key))
    return out


def _completion_tolerance(spec, target):
    """The completion condition's band around the target: the constant c of reading >= target - c
    and reading <= target + c in the companion (the same c on both sides)."""
    from clarity.initialization.sysml_teacher import comparisons, signals, constant
    t = target.replace('::', '.')
    found = set()
    for n, a, b, nodes in comparisons(spec):
        for side in (a, b):
            if side.kind in ('Add', 'Sub') and len(side.operands) == 2:
                x, y = (nodes[o] for o in side.operands)
                if x.kind == 'Signal' and x.source_path == t:
                    c = constant(y.id, nodes)
                    if c is not None:
                        found.add(c)
    if len(found) != 1:
        raise ValueError(f'the completion band around {target} is not one constant: {sorted(found)}')
    return found.pop()


def _target_range(u, target):
    """The target's range: its #ScenarioConstraint bounds, or its declared value when it has none."""
    from env import _extract_scenario_bounds
    b = _extract_scenario_bounds(u.parser).get(target)
    if b is None:
        v = str(u.initial(target)); return [v, v]
    return [str(Fraction(repr(b['lower']))), str(Fraction(repr(b['upper'])))]


def _completion(u):
    """The #Completion input's condition, read from the controller's call of its #Neural action: a
    conjunction of bounds on readings, each reading.field within [c - t, c + t] where c is the target
    or 0. Per reading field: dict(field, centre ('target' or '0'), tolerance)."""
    from sysml_parser import SubactionCallStmt, IfStmt, BinaryExpr, RefExpr, UnaryExpr
    neural = [a for d in u.parser.part_defs.values() for a in d.action_defs if 'Neural' in a.metadata]
    completion = [p.name for p in neural[0].in_params if 'Completion' in p.metadata]
    def find(stmts):
        for st in stmts:
            if isinstance(st, SubactionCallStmt) and st.type_name == neural[0].name:
                return st
            if isinstance(st, IfStmt):
                r = find(st.body) or find(st.else_body)
                if r: return r
    call = None; ctx = None
    for context, body in u.parser.step_action_bodies:
        call = find(body)
        if call: ctx = context; break
    if call is None or len(completion) != 1:
        raise ValueError(f'{u.path.name}: no #Completion binding of the #Neural action')
    expr = next(b.expr for b in call.bindings if getattr(b, 'name', None) == completion[0])
    target_ref = None
    bounds = {}
    stack = [expr]
    while stack:
        e = stack.pop()
        if isinstance(e, BinaryExpr) and e.op == 'and':
            stack += [e.left, e.right]; continue
        if not (isinstance(e, BinaryExpr) and e.op in ('>=', '<=') and isinstance(e.left, RefExpr)):
            raise ValueError(f'{u.path.name}: the completion condition is not a conjunction of reading bounds')
        field = e.left.path[-1]; r = e.right; centre = '0'; sign = 1
        if isinstance(r, BinaryExpr) and r.op in ('+', '-') and isinstance(r.left, RefExpr):
            centre = 'target'; sign = 1 if r.op == '+' else -1; r = r.right
        elif isinstance(r, UnaryExpr) and r.op == '-':
            sign = -1; r = r.operand
        t = Fraction(u.evaluate(r, ctx, Fraction, lambda k, p: None))
        bounds.setdefault(field, {})[(e.op, sign)] = (centre, t)
    out = []
    for field, b in bounds.items():
        if set(b) != {('>=', -1), ('<=', 1)} or len(set(b.values())) != 1:
            raise ValueError(f'{u.path.name}: the completion bound on {field} is not centre +- tolerance')
        centre, t = next(iter(b.values()))
        out.append(dict(field=field, centre=centre, tolerance=str(t)))
    return out


def _task_seconds(u, name):
    """A task duration the SysML subset names by convention (the DSTL binding reads the same names:
    episodeDeadlineSeconds, requiredHoldSeconds), wherever the model declares it; None if it does not."""
    found = [k for k in u.values if k.split('::')[-1] == name]
    if not found:
        return None
    if len(found) != 1:
        raise ValueError(f'{u.path.name}: {name} declared {len(found)} times')
    return str(u.initial(found[0]))


def _collect(path):
    from clarity.uniform_model import load, readings
    from clarity.rate_forms import rates
    from clarity.verification.linear_spec import measurement_delay
    from clarity.taylor_lookup.table_inputs import companion, hold_bounds, action_range
    from clarity.initialization.sysml_teacher import tracked_state
    from clarity.uniform_model import start_groups, neural_interface
    u = load(Path(path))
    keys = list(u.state_keys)
    r = rates(u)
    spec = companion(Path(path))
    hb = hold_bounds(spec)
    paths = [k.replace('::', '.') for k in keys]
    bounds = {keys[i]: dict(low=str(hb[p][0][0]), low_strict=hb[p][0][1], high=str(hb[p][1][0]), high_strict=hb[p][1][1])
              for i, p in enumerate(paths) if p in hb and None not in hb[p]}
    lo, hi = action_range(u, spec)
    # the shield state: the bounded states and the states their rates read, closed under reading
    reads = [[j for j in range(len(keys)) if r.A[i][j] != (0, 0)] for i in range(len(keys))]
    for t in r.terms:
        for i in range(len(keys)):
            if t.coef[i] != (0, 0):
                reads[i] += [t.state, *(m for m, _ in t.multiplier)]
    state = {keys.index(k) for k in bounds}
    while True:
        more = state | {j for i in state for j in reads[i]}
        if more == state:
            break
        state = more
    name = Path(path).parent.name
    sensor = _readings(u, Path(path))
    tracked, target = tracked_state(u, spec)
    groups = start_groups(u.path, tuple(_rel(u, k) for k in keys),
                          initial={f'{u.parser.system_part}::{_rel(u, k)}': float(u.initial(k)) for k in keys})
    ins, types, out, out_type, required = neural_interface(u.parser)
    value = lambda rel: str(u.value(rel, exact_value=True))
    nonlinear = []
    for t in r.terms:
        X = bounds.get(keys[t.state])
        bend = t.g.bend(Fraction(X['low']), Fraction(X['high'])) if X else 0
        nonlinear.append(dict(function=t.g.name, argument=dict(coefficient=str(t.g.c), power=t.g.p),
                              state=keys[t.state], multiplier=[[keys[m], p] for m, p in t.multiplier],
                              bend=bend))
    slew = _slew(u)
    inv = _invariants(r)
    exact = lambda v: str(v[0]) if v[0] == v[1] else [str(v[0]), str(v[1])]
    f = dict(
        schema=SCHEMA, model=name, source=str(Path(path)), sha256=u.source_hash, system=u.system,
        states=keys, input=u.input_key, executed_input=u.executed_input_key,
        hold=str(u.initial(f'{u.plant_context}::stepDurationSeconds')),
        deadline=_task_seconds(u, 'episodeDeadlineSeconds'), required_hold=_task_seconds(u, 'requiredHoldSeconds') or '0',
        initial={k: str(u.initial(k)) for k in keys+[u.executed_input_key]},
        rates=dict(base=[exact(v) for v in r.base], A=[[exact(v) for v in row] for row in r.A], B=[exact(v) for v in r.B]),
        nonlinear=nonlinear,
        readings=sensor, delay=measurement_delay(u),
        bounds=bounds, input_range=[str(Fraction(lo)), str(Fraction(hi))], slew=slew,
        shield_state=[keys[i] for i in sorted(state)], free=[k for i, k in enumerate(keys) if i not in state],
        invariants=inv,
        tracked=tracked, target=target.replace('.', '::'), completion_tolerance=str(_completion_tolerance(spec, target)),
        target_range=_target_range(u, target.replace('.', '::')), completion=_completion(u),
        start_groups=[[[str(a), str(b)] for a, b in g] for g in (groups or [])],
        controller=dict(inputs=list(ins), types=list(types), output=out, output_type=out_type, required=list(required)),
    )
    f['properties'] = properties(f)
    return f


def properties(f):
    """The detected properties that choose the pipeline's methods."""
    affine = not f['nonlinear']
    p = dict(
        affine=affine,
        reading_delay=f['delay'],
        slew=f['slew'] is not None,
        invariant=bool(f['invariants']) and not affine,
        offset_readings=any(s['offset'] for s in f['readings']),
        scaled_readings=any(Fraction(s['scale']) != 1 for s in f['readings']),
        free_coordinates=bool(f['free']),
        bounded_states=len(f['bounds']),
        concave_one_state=bool(f['nonlinear']) and all(t['bend'] < 0 and not t['multiplier'] for t in f['nonlinear']),
        exp_inverse_times_state=bool(f['nonlinear']) and all(
            t['function'] == 'exp' and t['argument']['power'] == -1 and len(t['multiplier']) == 1 for t in f['nonlinear']),
    )
    return p


def main():
    import argparse
    from clarity.verification.uniform import MODELS
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('--model', default=','.join(MODELS))
    a.add_argument('--output', type=Path)
    args = a.parse_args()
    for m in args.model.split(','):
        f = facts(m)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output/f'{m}.facts.json').write_text(json.dumps(f, indent=1, default=str)+'\n')
        print(m, json.dumps(f['properties']), flush=True)


if __name__ == '__main__':
    main()
