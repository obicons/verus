"""The inputs of the shield tables (clarity/taylor_lookup/inputs/<model>.json), computed from the
SysML model, its DSTL companion and the design file (section `tables`).

Linear models (the #ContinuousHold rates are affine, x' = A x + B u):
  - the table state: the states the safety properties constrain, closed under the rate
    equations (a state whose rate reads another state brings that state in), in SysML order;
  - limits: the companion's throughout-each-hold bounds of the constrained states (a strict
    bound moved inward by the design file's `strict_margin`; every bound moved inward by its
    `limit_cushion`, the binary64 value of the number written, if it gives one);
  - action: the SysML input range; h: the SysML hold;
  - A, B: the rates on the table state; A2 = A A and AB = A B (the second derivative
    y'' = A2 x + AB u under a held input);
  - S = h |A2[y]| (I - h|A|)^-1 per constrained state y: over one hold, |x(s) - x(0)| <=
    h (I - h|A|)^-1 |x'(0)| componentwise (Groenwall), so |A2[y] (x(s) - x(0))| <= S |x'(0)|.

Nonlinear models (the coupled tanks, the exothermic reactor):
  - edges: per state, the design file's grid (`tables.grid`: points, then a uniform step from
    `from`) up to the state's SysML upper limit;
  - rates: the SysML rates split by form (clarity.rate_forms): per rate its constant, state and
    input coefficients, and per nonlinear term its state, multiplier states and coefficients,
    each an exact rational interval rounded outward to binary64; `monotone`, the sign of each
    rate's derivative in each other state over the table domain;
  - scalar: the one function g of one state the nonlinear terms share (the tanks' sqrt(level),
    the reactor's exp(-E/(R T))), on the design file's `tables.scalar_grid`: per interval the
    secant's value and slope as enclosures and the interpolation error (b - a)^2/8 max|g''|, and
    `bend` (+1 convex, -1 concave over the domain: the side the error lies on);
  - acceleration_rows: per grid cell, bounds c + d u on y'' = J(x) f(x, u) over the exact Picard
    enclosure of the whole hold from the cell under any input in range, as the certificates
    check them (Accelerations): [c_lo, c_hi, d_lo, d_hi] per constrained state (an input range
    in u >= 0), rounded outward; a cell without an enclosure is null.

Usage: python -m clarity.taylor_lookup.table_inputs [--model M] [--output DIR] [--compare]
[--workers N] (--compare: every field against the recorded inputs in clarity/taylor_lookup/inputs, exactly; the acceleration
and scalar rows by containment and width)."""
import json
from fractions import Fraction
from pathlib import Path

from clarity.paths import ROOT
import sys
for _p in (ROOT/'sysml-models', ROOT/'rl', ROOT/'tools/dstl/src'):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

COMMITTED = ROOT/'clarity/taylor_lookup/inputs'
TEXT = dict(nominal_time_order=1, remainder='signed second-derivative interval times s^2/2; nominal center is first order',
            displacement_proof='nonnegative exact inverse of I-h|A|; global for this LTI field', convex_in_action=True,
            state_domain='no added state cutoff; original recovery/domain gates remain in adapters')


def source_path(name):
    """The model's SysML file relative to the repository: the same in every copy of it."""
    from clarity.verification.uniform import MODELS
    return MODELS[name].relative_to(ROOT).as_posix()


def companion(name):
    """The DSTL companion of the model (a model name or a SysML file path), generated from the
    SysML and parsed back."""
    import tempfile
    from clarity.verification.uniform import dstl_companion, MODELS
    path = MODELS[name] if name in MODELS else Path(name)
    with tempfile.TemporaryDirectory() as tmp:
        return dstl_companion(path, Path(tmp)/f'{path.stem}.dstl.sysml')['_spec']


def hold_bounds(spec):
    """{state path: [(low, strict), (high, strict)]} from the companion's throughout-each-hold
    comparisons; strict for < and >."""
    from decimal import Decimal
    nodes = spec.node_map()

    def const(i):
        n = nodes[i]
        if n.kind in ('Parameter', 'Literal'):
            return Fraction(Decimal(n.value))
        a = [const(o) for o in n.operands]
        if None in a or n.kind not in ('Add', 'Sub', 'Mul', 'Div', 'Abs'):
            return None
        return {'Add': lambda: a[0]+a[1], 'Sub': lambda: a[0]-a[1], 'Mul': lambda: a[0]*a[1],
                'Div': lambda: a[0]/a[1], 'Abs': lambda: abs(a[0])}[n.kind]()
    bounds = {}
    for n in spec.nodes:
        if n.kind not in ('Le', 'Ge', 'Lt', 'Gt'):
            continue
        a, b = (nodes[o] for o in n.operands)
        for sig, other, left in ((a, b, True), (b, a, False)):
            if sig.kind != 'Signal' or '@hold' not in sig.source_path:
                continue
            c = const(other.id)
            if c is None:
                continue
            path, suffix = sig.source_path.split('@')
            lower = (n.kind in ('Ge', 'Gt')) == left
            strict = n.kind in ('Lt', 'Gt')
            entry = bounds.setdefault(path, [None, None])
            if lower and suffix == 'holdMin' and (entry[0] is None or c > entry[0][0]):
                entry[0] = (c, strict)
            elif not lower and suffix == 'holdMax' and (entry[1] is None or c < entry[1][0]):
                entry[1] = (c, strict)
    return bounds


def decimal(x):
    return repr(float(x))


def action_range(u, spec):
    """The executed input's range: the SysML requirement on it (the companion), else the hull of
    the constant values the SysML assigns to it (an actuator that clips its command assigns its
    extremes, the motor's H-bridge)."""
    from clarity.initialization.sysml_teacher import input_bounds
    r = input_bounds(u, spec)
    if r['low'] is not None and r['high'] is not None:
        return r['low'], r['high']
    from sysml_parser import AssignStmt, IfStmt
    values = []

    def walk(body, context):
        for stmt in body or []:
            if isinstance(stmt, AssignStmt) and u.origin(f'{context}::'+'::'.join(stmt.target)) == u.executed_input_key:
                try:
                    form = u.form(stmt.expr, context, set())
                except ValueError:
                    continue
                if set(form) <= {()}:
                    values.append(Fraction(form.get((), 0)))
            elif isinstance(stmt, IfStmt):
                walk(stmt.body, context); walk(stmt.else_body, context)
    for context, body in u.parser.step_action_bodies:
        walk(body, context)
    for context, machine in u.parser.instance_state_machines.items():
        for t in machine.transitions:
            walk(t.do_action, context)
    if len(set(values)) < 2:
        raise ValueError('no range of the executed input: neither a SysML requirement nor constant assignments')
    return float(min(values)), float(max(values))


def lti_inputs(name, design):
    from clarity.uniform_model import load
    from clarity.verification.uniform import MODELS
    u = load(MODELS[name])
    offset, A, B = u.affine_hold()
    if any(offset):
        raise ValueError(f'{name}: the rates have a constant term')
    keys = list(u.state_keys); paths = [k.replace('::', '.') for k in keys]
    spec = companion(name); bounds = hold_bounds(spec)
    constrained = [i for i, p in enumerate(paths) if p in bounds and None not in bounds[p]]
    if not constrained:
        raise ValueError(f'{name}: no state with throughout-each-hold bounds in the companion')
    state = set(constrained)
    while True:
        more = {j for i in state for j in range(len(keys)) if A[i][j]}
        if more <= state:
            break
        state |= more
    state = sorted(state)
    margin = Fraction(str(design['strict_margin']))
    cushion = Fraction(float(design.get('limit_cushion', 0)))
    limits = []
    for i in constrained:
        (lo, slo), (hi, shi) = bounds[paths[i]]
        limits.append([str((lo+margin if slo else lo)+cushion), str((hi-margin if shi else hi)-cushion)])
    a = [[A[i][j] for j in state] for i in state]; b = [B[i] for i in state]; n = len(state)
    a2 = [[sum(a[i][k]*a[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    ab = [sum(a[i][k]*b[k] for k in range(n)) for i in range(n)]
    h = u.value('plant::stepDurationSeconds', exact_value=True)
    # (I - h|A|)^-1 by exact Gauss-Jordan; nonnegative when it exists (an M-matrix inverse)
    m = [[(Fraction(i == j)-h*abs(a[i][j])) for j in range(n)]+[Fraction(i == j) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if m[r][c] != 0); m[c], m[p] = m[p], m[c]
        pivot = m[c][c]; m[c] = [v/pivot for v in m[c]]
        for r in range(n):
            if r != c and m[r][c]:
                f = m[r][c]; m[r] = [v-f*w for v, w in zip(m[r], m[c])]
    inverse = [row[n:] for row in m]
    if any(v < 0 for row in inverse for v in row):
        raise ValueError(f'{name}: I - h|A| has no nonnegative inverse (the hold is too long for the bound)')
    yi = [state.index(i) for i in constrained]
    S = [[h*sum(abs(a2[y][k])*inverse[k][j] for k in range(n)) for j in range(n)] for y in yi]
    lo, hi = action_range(u, spec)
    return dict(model=name, kind='lti', n=n, yi=yi, h=str(h), source=source_path(name), source_sha256=u.source_hash,
                limits=limits, action=[decimal(lo), decimal(hi)], **{k: TEXT[k] for k in ('nominal_time_order', 'remainder')},
                **(dict(preserved_numerical_cushion=str(cushion)) if cushion else {}),
                A=[[str(v) for v in row] for row in a], B=[str(v) for v in b], A2=[[str(v) for v in row] for row in a2],
                AB=[str(v) for v in ab], S=[[str(v) for v in row] for row in S],
                **{k: TEXT[k] for k in ('displacement_proof', 'convex_in_action', 'state_domain')})


# -- nonlinear models ------------------------------------------------------------------------

INTERPOLATION = 'affine secant with certified signed interpolation error'
CORNERS = 'I+s*Df has fixed required signs on initial-state domain, 0<=s<=h'


def grid(spec, upper):
    """The design file's grid of one state: its points, then from `from` in steps of `step` up
    to the SysML upper limit."""
    points = [float(v) for v in spec.get('points', [])]
    start, step = Fraction(str(spec['from'])), Fraction(str(spec['step']))
    count = (Fraction(upper)-start)/step
    if count.denominator != 1:
        raise ValueError(f'the grid step {step} does not reach the limit {upper} from {start}')
    return points+[float(start+i*step) for i in range(int(count)+1)]


def _arb(x):
    from flint import arb, fmpq
    x = Fraction(x); return arb(fmpq(int(x.numerator), int(x.denominator)))


def _ends(a):
    """The exact rational endpoints of an Arb ball, as strings."""
    return str(Fraction(str(a.lower().fmpq()))), str(Fraction(str(a.upper().fmpq())))


def _floats(a):
    """An Arb ball rounded outward to binary64 (low, high)."""
    import math
    lo, hi = a.lower(), a.upper()
    l, h = float(lo), float(hi)
    if Fraction(l) > Fraction(str(lo.fmpq())): l = math.nextafter(l, -math.inf)
    if Fraction(h) < Fraction(str(hi.fmpq())): h = math.nextafter(h, math.inf)
    return l, h


def rate_structure(u):
    """The SysML rates split by form (clarity.rate_forms), coefficients rounded outward to binary64."""
    from clarity.rate_forms import rates
    r = rates(u)
    out = lambda v: [_rounded(v[0], False), _rounded(v[1], True)]
    return dict(base=[out(v) for v in r.base], A=[[out(v) for v in row] for row in r.A], B=[out(v) for v in r.B],
                terms=[dict(state=t.state, multiplier=[list(m) for m in t.multiplier], coef=[out(v) for v in t.coef])
                       for t in r.terms])


def monotone(u, edges):
    """Per rate y and other state j, the sign of d f_y / d x_j over the table domain (+1 or -1; +1
    where it is zero): the corner of a cell where the rate is least. Refused where it changes sign."""
    from clarity.rate_forms import rates
    from fastq import Q
    r = rates(u)
    X = [(Q.from_float(float(e[0])), Q.from_float(float(e[-1]))) for e in edges]
    J = r.jacobian(X); out = []
    for y in range(r.n):
        row = []
        for j in range(r.n):
            lo, hi = J[y][j]
            if j == y or lo >= 0:
                row.append(1)
            elif hi <= 0:
                row.append(-1)
            else:
                raise ValueError(f'rate {y} is not monotone in state {j} over the table domain')
        out.append(row)
    return out


def scalar_function(u):
    """(g, g'') as Arb functions: the one function of one state the SysML rates' nonlinear terms share."""
    from clarity.rate_forms import rates
    g = rates(u).scalar()
    return g, g.value, g.d2


def scalar_rows(u, edges):
    from flint import ctx
    g, f, f2 = scalar_function(u)
    old = ctx.prec; ctx.prec = 256
    try:
        rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            A, B = _arb(Fraction(a)), _arb(Fraction(b))
            base = f(A); slope = (f(B)-f(A))/(B-A)
            error = (B-A)**2/8*abs(f2(A.union(B)))
            rows.append([*_floats(base), *_floats(slope), _floats(error)[1]])
        return rows
    finally:
        ctx.prec = old


def scalar_bend(u, edges):
    from fastq import Q
    g = scalar_function(u)[0]
    bend = g.bend(Q.from_float(float(edges[0])), Q.from_float(float(edges[-1])))
    if not bend:
        raise ValueError(f'{g} is neither convex nor concave over the scalar grid')
    return bend


def _rounded(q, up):
    """The exact rational q rounded outward to binary64."""
    import math
    from fastq import Q
    f = float(q)
    while (Q.from_float(f) < q) if up else (Q.from_float(f) > q):
        f = math.nextafter(f, math.inf if up else -math.inf)
    return f


class Accelerations:
    """The certificates' construction (case-b/certificate/<model>_table_check.py, check B), in their
    exact arithmetic: per cell, the model's exact enclosure of the whole hold under any input in
    range (hold_enclosure of clarity/cstr/reactor_exact.Model, clarity/prepared_devices/
    tanks_plant.TanksPlant), and y'' = J(x) f(x, u) over it at the two input limits (acceleration).
    The row's lower line runs through the two lower ends, its upper line through the two upper
    ends: for each x, y'' is affine in u, so its lower envelope over the box is concave in u and
    lies above the lower line over the whole input range (the upper envelope, below the upper)."""
    def __init__(self, name, action):
        from fastq import Q
        from clarity.methods import recovery
        from clarity.uniform_model import model_path
        method = recovery(name)   # chosen from the model's SysML (clarity.methods)
        if method == 'exp-inverse':
            from clarity.cstr.model import ReactorModel
            from clarity.cstr.reactor_exact import Model
            m = ReactorModel(model_path(name)); self.model = Model(m)
            exact = (m.exact_limits.input[0], m.exact_limits.input[1])
        elif method == 'concave':
            from clarity.prepared_devices.models import DeviceModel
            from clarity.prepared_devices.tanks_plant import TanksPlant
            self.model = TanksPlant(DeviceModel(name)); exact = self.model.U
        else:
            raise ValueError(f'{name}: no exact acceleration construction')
        self.U = tuple(Q(str(Fraction(v))) for v in action)
        if [Fraction(str(v)) for v in self.U] != [Fraction(str(v)) for v in exact]:
            raise ValueError(f'{name}: the input range {action} differs from the exact model\'s {exact}')

    def row(self, cell):
        """[c_lo, c_hi, d_lo, d_hi] per state, rounded outward; None if the cell has no enclosure."""
        from fastq import Q
        X = tuple((Q.from_float(float(lo)), Q.from_float(float(hi))) for lo, hi in cell)
        try:
            Y = self.model.hold_enclosure(X[0], X[1], self.U)
            lo_u, hi_u = self.U
            at = [self.model.acceleration(Y, (u, u)) for u in (lo_u, hi_u)]
        except ValueError:
            return None
        out = []
        for (l0, h0), (l1, h1) in zip(*at):
            dl, dh = (l1-l0)/(hi_u-lo_u), (h1-h0)/(hi_u-lo_u)
            out += [_rounded(l0-dl*lo_u, False), _rounded(h0-dh*lo_u, True), _rounded(dl, False), _rounded(dh, True)]
        return out


ACCELERATIONS = None


def _row(cell):
    return ACCELERATIONS.row(cell)


def nonlinear_inputs(name, design, workers=1):
    import itertools
    import multiprocessing as mp
    from clarity.uniform_model import load
    from clarity.verification.uniform import MODELS
    u = load(MODELS[name]); keys = list(u.state_keys); paths = [k.replace('::', '.') for k in keys]
    spec = companion(name); bounds = hold_bounds(spec)
    constrained = [i for i, p in enumerate(paths) if p in bounds and None not in bounds[p]]
    margin = Fraction(str(design['strict_margin']))
    limits = []
    for i in constrained:
        (lo, slo), (hi, shi) = bounds[paths[i]]
        limits.append([decimal(lo+margin if slo else lo), decimal(hi-margin if shi else hi)])
    lo, hi = action_range(u, spec)
    if lo < 0:
        raise ValueError(f'{name}: the acceleration rows need an input range in u >= 0')
    edges = [grid(g, bounds[paths[i]][1][0]) for i, g in enumerate(design['grid'])]
    scalar_edges = grid(design['scalar_grid'], bounds[paths[design['scalar_grid'].get('state', 0)]][1][0])
    global ACCELERATIONS
    ACCELERATIONS = Accelerations(name, (lo, hi))
    cells = [list(zip((e[i] for e, i in zip(edges, ix)), (e[i+1] for e, i in zip(edges, ix))))
             for ix in itertools.product(*(range(len(e)-1) for e in edges))]
    with mp.get_context('fork').Pool(workers) as pool:
        rows = pool.map(_row, cells, chunksize=64)
    h = u.value('plant::stepDurationSeconds', exact_value=True)
    from clarity.rate_forms import rates
    return dict(model=name, kind='nonlinear', n=len(keys), yi=constrained, h=str(h), source=source_path(name),
                source_sha256=u.source_hash, limits=limits, action=[decimal(lo), decimal(hi)], **{k: TEXT[k] for k in ('nominal_time_order', 'remainder')},
                edges=edges, acceleration_rows=rows, rates=rate_structure(u), monotone=monotone(u, edges),
                scalar=dict(edges=scalar_edges, rows=scalar_rows(u, scalar_edges), bend=scalar_bend(u, scalar_edges),
                            function=repr(rates(u).scalar()), interpolation=INTERPOLATION),
                convex_in_action=True, first_order_corner_monotonicity=CORNERS)


def compare_rows(committed, computed):
    """Acceleration or scalar rows: how many computed rows lie within the recorded ones (each
    bound no looser), and the largest widening (computed width / recorded width)."""
    within, wider, missing = 0, 0.0, 0
    for a, b in zip(committed, computed):
        if b is None:
            missing += 1; continue
        if a is None:
            continue
        ok = True
        for k in range(0, len(a)-1 if len(a) % 2 else len(a), 2):
            if not (a[k] <= b[k] and b[k+1] <= a[k+1]):
                ok = False
            wa, wb = a[k+1]-a[k], b[k+1]-b[k]
            if wa > 0:
                wider = max(wider, wb/wa)
        within += ok
    return dict(rows=len(computed), committed_rows=len(committed), within_committed=within, missing=missing, largest_width_ratio=wider)


def compare(name, computed):
    """Each field against the recorded inputs: equal, or both values (exact for numbers)."""
    committed = json.loads((COMMITTED/f'{name}.json').read_text())
    out = {}
    for k in sorted(set(committed) | set(computed)):
        if k in ('source',):
            continue
        a, b = committed.get(k), computed.get(k)
        same = a == b
        if not same and a is not None and b is not None:
            try:
                same = json.dumps(a, default=str) == json.dumps(b, default=str) or \
                    _fractions(a) == _fractions(b)
            except (ValueError, TypeError, ZeroDivisionError):
                pass
        out[k] = 'equal' if same else dict(committed=a, computed=b)
    return out


def _fractions(x):
    if isinstance(x, list):
        return [_fractions(v) for v in x]
    if isinstance(x, (str, int, float)) and not isinstance(x, bool):
        return Fraction(str(x))
    return x


def inputs(name, workers=1):
    """The model's table inputs (lti_inputs or nonlinear_inputs, as the SysML rates are affine or not)."""
    from clarity.design import load
    from clarity.uniform_model import load as load_model
    from clarity.verification.uniform import MODELS
    design = load(name)['tables']
    try:
        load_model(MODELS[name]).affine_hold()
    except ValueError:
        return nonlinear_inputs(name, design, workers)
    return lti_inputs(name, design)


def main():
    import argparse, os
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--model', default=','.join(__import__('clarity.methods', fromlist=['models']).models())); p.add_argument('--output', type=Path)
    p.add_argument('--compare', action='store_true'); p.add_argument('--workers', type=int, default=__import__('clarity.workers', fromlist=['count']).count())
    a = p.parse_args(); report = {}
    for name in a.model.split(','):
        computed = inputs(name, a.workers)
        if a.output:
            a.output.mkdir(parents=True, exist_ok=True); (a.output/f'{name}.json').write_text(json.dumps(computed, indent=1)+'\n')
        if a.compare:
            rows = {}
            if computed['kind'] == 'nonlinear':
                committed = json.loads((COMMITTED/f'{name}.json').read_text())
                rows = dict(acceleration_rows=compare_rows(committed['acceleration_rows'], computed['acceleration_rows']),
                            scalar_rows=compare_rows(committed['scalar']['rows'], computed['scalar']['rows']),
                            scalar_edges='equal' if committed['scalar']['edges'] == computed['scalar']['edges'] else 'differ')
                computed = {k: v for k, v in computed.items() if k not in ('acceleration_rows', 'scalar')}
            report[name] = dict(compare(name, computed), **rows)
            if rows:
                report[name].pop('acceleration_rows', None); report[name].pop('scalar', None)
            print(name, json.dumps({k: v for k, v in report[name].items() if v != 'equal'}, default=str)[:3000] or 'all equal',
                  '| equal:', sorted(k for k, v in report[name].items() if v == 'equal'), flush=True)
    return report


if __name__ == '__main__':
    main()
