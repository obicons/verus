"""Generate, build and load the native protected decision of one linear Case B model.

Everything model-specific comes from the extracted records: the bundle profile (A, B, K, S,
offsets, budgets, CUSUM tuning), the construction record (C, D, observation offset, coordinate
maps, shield region indices), the joint sensor model built from the SysML equations, the SysML
actuator program and the dispatch rules (kf_protocol.rules). The generated source is a build
product (clarity/native_step/build/, git-ignored): it is regenerated from those records and
rebuilt whenever its text, core.h, the flags or the compiler change.
"""
import hashlib
import json
import math
import os
from pathlib import Path
from fastq import Q

HERE = Path(__file__).resolve().parent
UNIT = Q(1, 2**53)
ETA = Q(1, 2**1074)
# Rejection codes, in the order core.h's functions test them; the Python owner raises the
# exception the Python reference path raises (clarity/native_step/__init__.py ERRORS).
CODES = ('E_STALE', 'E_INVALID', 'E_POINT', 'E_PREDICTION', 'E_ALARM', 'E_CORRECTION', 'E_ACCEPT', 'E_HISTORY',
         'E_OVERFLOW', 'E_CENTER', 'E_STATE', 'E_BOX', 'E_NOACTION', 'E_DOMAIN', 'E_EMPTYLOOKUP', 'E_EMPTY',
         'E_REALIZE', 'E_NOCOMMAND', 'E_PROPOSAL', 'E_OUTSIDE', 'E_ACTION', 'E_FACTS', 'E_CERTIFY',
         'E_AUTHORIZE', 'E_ACTUATOR', 'E_ZERODIV')


class Unsupported(ValueError):
    """The records use a construct the native path does not cover; the Python path runs."""


def rn(q):
    """The nearest binary64 value (gmpy2 and Fraction conversions round to nearest, ties to even)."""
    f = float(Q(q))
    if not math.isfinite(f):
        raise Unsupported('constant overflows binary64')
    return f


def down(q):
    """The largest binary64 value <= q."""
    q = Q(q); f = rn(q)
    return math.nextafter(f, -math.inf) if Q(f) > q else f


def upper(q):
    """The smallest binary64 value >= q."""
    q = Q(q); f = rn(q)
    return math.nextafter(f, math.inf) if Q(f) < q else f


def coefficient(q):
    """(c, d): c the nearest double of q, d >= |q - c|."""
    q = Q(q); c = rn(q)
    return c, upper(abs(q-Q(c)))


def gamma(k):
    """Higham's gamma_k = k u/(1 - k u), u = 2^-53, rounded upward."""
    return upper(k*UNIT/(1-k*UNIT)) if k else 0.0


def literal(x):
    x = float(x)
    if not math.isfinite(x):
        raise Unsupported('nonfinite constant')
    return x.hex()


def array(name, values, ctype='double'):
    def flat(v):
        return '{'+','.join(flat(w) for w in v)+'}' if isinstance(v, (list, tuple)) else (literal(v) if ctype == 'double' else str(int(v)))
    dims = []
    v = values
    while isinstance(v, (list, tuple)):
        dims.append(max(len(v), 1)); v = v[0] if v else 0.0
    return f'static const {ctype} {name}'+''.join(f'[{d}]' for d in dims)+'='+flat(values)+';'


# -- SysML expression nodes in Python float semantics (linear_contract._compile) -------------
class Emitter:
    def __init__(self):
        self.lines = []; self.count = 0

    def tmp(self, ctype, expression):
        name = f't{self.count}'; self.count += 1
        self.lines.append(f'{ctype} {name}={expression};')
        return name

    def truth(self, value, kind):
        return f'({value}!=0.0)' if kind == 'f' else value

    def node(self, node, env):
        from clarity.verification.linear_contract import _evaluate
        def refs(n):
            if n[0] == 'ref': return {n[1]}
            return set().union(*(refs(p) for p in n[1:] if isinstance(p, list)))
        if not refs(node):
            try:
                value = _evaluate(node, {}, float)
            except Exception as exc:
                raise Unsupported('constant source expression raises: '+str(exc))
            if isinstance(value, bool):
                return ('true' if value else 'false'), 'b'
            if isinstance(value, int) and abs(value) > 2**53:
                raise Unsupported('large integer constant')
            return literal(value), 'f'
        kind = node[0]
        if kind == 'ref':
            if node[1] not in env:
                raise Unsupported('unbound source symbol '+node[1])
            return env[node[1]]
        if kind == 'neg':
            a, t = self.node(node[1], env)
            if t != 'f': raise Unsupported('negated Boolean')
            return self.tmp('double', f'-{a}'), 'f'
        if kind == 'not':
            a, t = self.node(node[1], env)
            return self.tmp('bool', f'!{self.truth(a, t)}'), 'b'
        if kind == 'if':
            c, tc = self.node(node[1], env)
            c = self.tmp('bool', self.truth(c, tc))
            outer = self.lines
            self.lines = []; a, ta = self.node(node[2], env); yes = self.lines
            self.lines = []; b, tb = self.node(node[3], env); no = self.lines
            self.lines = outer
            if ta != tb: raise Unsupported('conditional branches of different types')
            ctype = 'double' if ta == 'f' else 'bool'
            name = f't{self.count}'; self.count += 1
            self.lines.append(f'{ctype} {name};if({c}){{'+''.join(yes)+f'{name}={a};}}else{{'+''.join(no)+f'{name}={b};}}')
            return name, ta
        a, ta = self.node(node[1], env)
        b, tb = self.node(node[2], env)
        if kind in ('+', '-', '*', '/'):
            if ta != 'f' or tb != 'f': raise Unsupported('arithmetic on a Boolean')
            if kind == '/':
                self.lines.append(f'if({b}==0.0)return E_ZERODIV;')
            return self.tmp('double', f'{a}{kind}{b}'), 'f'
        if kind in ('<', '<=', '>', '>='):
            if ta != 'f' or tb != 'f': raise Unsupported('ordered comparison of a Boolean')
            return self.tmp('bool', f'{a}{kind}{b}'), 'b'
        if kind in ('==', '!='):
            if ta != tb: raise Unsupported('mixed comparison')
            return self.tmp('bool', f'{a}{kind}{b}'), 'b'
        if kind in ('and', 'or'):
            op = '&&' if kind == 'and' else '||'
            return self.tmp('bool', f'{self.truth(a, ta)}{op}{self.truth(b, tb)}'), 'b'
        raise Unsupported('unsupported source operation '+kind)


def actuator_source(program):
    """execute_bound_actuator(path, proposal, scalar=float): the request fields, every guard in
    order (a guard selects only when it is the Boolean True), exactly one enabled transition,
    then that transition's effect."""
    e = Emitter()
    env = {'proposal': ('proposal', 'f')}
    request = {}
    for field, node in program['request']:
        request['request:'+field] = e.node(node, env)
    guards = []
    for _, guard, _ in program['transitions']:
        value, kind = e.node(guard, request)
        guards.append(value if kind == 'b' else 'false')
    lines = e.lines
    lines.append('int count=0,selected=-1;')
    for i, g in enumerate(guards):
        lines.append(f'if({g}){{count++;selected={i};}}')
    lines.append('if(count!=1)return E_ACTUATOR;')
    for i, (_, _, effect) in enumerate(program['transitions']):
        e.lines = []
        value, kind = e.node(effect, request)
        if kind != 'f': raise Unsupported('non-numeric actuator effect')
        lines.append(f'if(selected=={i}){{'+''.join(e.lines)+f'out={value};return 0;}}')
    lines.append('return E_ACTUATOR;')
    return 'static int actuator(double proposal,double&out){'+''.join(lines)+'}'


# -- the dispatch gate (kf_protocol.rules, the same table the nuXmv model is emitted from) ----
def gate_source():
    from clarity.verification import kf_protocol as P
    phases = [p.strip() for p in P.STATE_TYPES['phase'].strip('{}').split(',')]
    integers = {'step', 'estimate_epoch', 'checked_epoch'}
    tokens = {'checked_action', 'candidate_action', 'delivered_action'}
    def expr(x):
        if x.op == 'field':
            name = x.args[0]
            if name == 'horizon': return '((__int128)HORIZON)'
            owner = 'g' if name in P.STATE_TYPES else 'e'
            if name == 'phase': return 'g.phase'
            kind = P.STATE_TYPES.get(name) or P.INPUT_TYPES[name]
            return f'((__int128){owner}.{name})' if kind == 'integer' else f'{owner}.{name}'
        if x.op == 'literal':
            v = x.args[0]
            if isinstance(v, bool): return 'true' if v else 'false'
            if isinstance(v, str): return 'PHASE_'+v
            return f'((__int128){int(v)})'
        a = [expr(y) for y in x.args]
        if x.op == 'and': return '('+'&&'.join(a)+')'
        if x.op == 'not': return '(!'+a[0]+')'
        if x.op == 'eq': return '('+a[0]+'=='+a[1]+')'
        if x.op == 'lt': return '('+a[0]+'<'+a[1]+')'
        if x.op == 'add': return '('+a[0]+'+'+a[1]+')'
        if x.op == 'ite': return '('+a[0]+'?'+a[1]+':'+a[2]+')'
        raise Unsupported('gate operation '+x.op)
    def ctype(name, kind):
        if name in tokens: return 'uint64_t'
        return 'int64_t' if kind == 'integer' or name == 'phase' else 'bool'
    def stored(name, kind):
        # The gate state is part of the owner's 8-byte-field state (core.h State): a Boolean is 0 or 1.
        return 'uint64_t' if name in tokens else 'int64_t'
    out = [f'enum{{'+','.join(f'PHASE_{p}={i}' for i, p in enumerate(phases))+'};']
    out.append('struct Gate{'+''.join(f'{stored(k, v)} {k};' for k, v in P.STATE_TYPES.items())+'};')
    out.append('struct Evidence{'+''.join(f'{ctype(k, v)} {k};' for k, v in P.INPUT_TYPES.items())+'};')
    out.append('struct Transition{Gate state;bool authorized;};')
    guards, updates = P.rules()
    for event in ('observe', 'certify', 'execute'):
        body = [f'if(!{expr(guards[event])}){{Gate h=g;h.phase=PHASE_halted;return Transition{{h,false}};}}', 'Gate n=g;']
        for name, value in updates[event].items():
            body.append(f'n.{name}=({stored(name, P.STATE_TYPES[name])}){expr(value)};')
        body.append(f'return Transition{{n,{"true" if event == "execute" else "false"}}};')
        out.append(f'static Transition transition_{event}(const Gate&g,const Evidence&e){{'+''.join(body)+'}')
    return '\n'.join(out), phases


def generate(owner):
    """The generated C++ source of owner's protected decision, and its description."""
    from clarity.verification.linear_kf import matrix
    from clarity.verification.linear_spec import actuator_program
    from clarity.verification.linear_binding import source_path
    from clarity.verification.linear_sensor import ExtractedSensorModel
    from clarity.verification.kf_certificate_replay import positive_inverse
    from clarity.taylor_lookup.lookup import LookupTable
    profile = owner.profile; block = profile['construction']; kf = block['kf']; bounds = block['bounds']
    record = owner.io.program.record
    if len(owner.io.model.source_spec['input_symbols']) != 1: raise Unsupported('one executed input required')
    from clarity.verification.kf_checked_runtime import CheckedSelector
    from clarity.verification.taylor_box import TaylorBoxSelector
    # core.h is CheckedSelector.action/facts on TaylorBoxSelector (select, interval, facts, _box)
    # with the bundle radius; a subclass or another selector runs on the Python path.
    if type(owner.selector) is not CheckedSelector or type(owner.selector.box) is not TaylorBoxSelector:
        raise Unsupported('the table shield selector required')
    if not isinstance(owner.selector.box.table, LookupTable): raise Unsupported('table shield required')
    if int(profile['construction']['kf']['delay_steps'])+3 > 64: raise Unsupported('input history longer than the native ring')
    a = matrix(profile['A']); b = [Q(v) for v in profile['B']]; offset = [Q(v) for v in kf['offset']]
    n = len(a); fields = list(record['raw_fields']); f = len(fields)
    # prediction (point_map coefficients and their rounding), budgets rounded down
    pa = [[coefficient(v) for v in row] for row in a]; pb = [coefficient(v) for v in b]; po = [coefficient(v) for v in offset]
    pbud = [down(v) for v in bounds['prediction_arithmetic']]
    # selected residual: selector(raw) - C p - D u - observation offset
    selector = matrix(record['selector_matrix']); soff = [Q(v) for v in record['selector_offset']]
    for row_nodes, row, o in zip(record['selector'], selector, soff):   # the matrix is the nodes' affine map
        from clarity.verification.linear_contract import evaluate
        zero = {'raw:'+k: Q(0) for k in fields}
        if evaluate(row_nodes, zero, Q) != o or any(evaluate(row_nodes, dict(zero, **{'raw:'+k: Q(1)}), Q)-o != row[j] for j, k in enumerate(fields)):
            raise ValueError('selector matrix differs from the selector nodes')
    c = matrix(kf['C']); d = matrix(kf['D']); oo = [Q(v) for v in kf['observation_offset']]
    m = len(selector)
    residual = [selector[i]+[-v for v in c[i]]+[-d[i][0]] for i in range(m)]
    residual0 = [soff[i]-oo[i] for i in range(m)]
    # joint support rows: received - lift(received_independent) - previous - input - bias
    joint = ExtractedSensorModel(owner.io.model); joint.set_source_domain(bounds)
    allowance = joint._fixed_allowance
    support = []
    for k in range(f):
        row = [Q(int(k == j)) for j in range(f)]
        for weight, i in zip(joint._liftq[k], joint.independent): row[i] -= weight
        row += [-v for v in joint._previousq[k]]+[-joint._inputq[k][0]]
        const = -joint._biasq[k]
        if not any(row) and not const and allowance[k] >= 0: continue      # identically zero mismatch
        scale = math.lcm(*[v.denominator for v in row+[const]])
        if scale >= 2**53 or any(abs(v*scale) >= 2**53 for v in row+[const]): scale = 1
        support.append(([v*scale for v in row], const*scale, down(Q(allowance[k])*scale), k))
    # score: the exact positive inverse of S
    inv = positive_inverse(matrix(profile['S'])); gm = m*UNIT/(1-m*UNIT)
    sm = [[coefficient(v) for v in row] for row in inv]
    sp = [[upper(gm*abs(Q(cv))+Q(dv)) for cv, dv in row] for row in sm]
    sn = [[upper(abs(Q(cv))+Q(dv)) for cv, dv in row] for row in sm]
    # the reference's drift and threshold (ProtectedExecution: fq of the bundle values), rounded down
    drift = down(Q(float(profile['config']['cusum_drift'])))
    thr = down(Q(float(profile['config']['cusum_threshold'])))
    kk = [[coefficient(v) for v in row] for row in matrix(profile['K'])]
    kn = [[upper(abs(Q(cv))+Q(dv)) for cv, dv in row] for row in kk]
    cbud = [down(v) for v in bounds['correction_arithmetic']]
    # centre: inverse coordinates (value - coordinate offset)
    ti = matrix(kf['inverse_coordinates']); shift = [Q(v) for v in block['model']['coordinate_offset']]
    cc = [[coefficient(v) for v in row] for row in ti]; cc0 = [coefficient(-sum(v*s for v, s in zip(row, shift))) for row in ti]
    abud = down(profile['arithmetic_budget'])
    indices = list(bounds['shield_region']['indices'])
    box = owner.selector.box; binding = box.binding
    radius = list(box.radius)
    if radius != [float(v) for v in owner.bundle.envelope['radius']]: raise ValueError('shield radius differs from the bundle')
    terms = max(f+n+1, 2*f+1, 1+2*m, n)
    gate, phases = gate_source()
    program = actuator_program(source_path(owner.io.model))
    lines = ['// Generated by clarity/native_step/generate.py from the extracted records; a build product.',
             '#include <cstdint>',
             f'constexpr int N={n},M={m},F={f},SD={len(indices)},NS={len(support)};',
             f'constexpr int64_t HORIZON={int(owner.gate.horizon)};',
             'enum{'+','.join(f'{name}={i+1}' for i, name in enumerate(CODES))+'};',
             f'static const double UNIT={literal(2.0**-53)},ETA={literal(2.0**-1074)},GM={literal(gamma(m))},UNDER_M={literal(m*2.0**-1074)};',
             f'static const double DRIFT={literal(drift)},THR={literal(thr)},ABUD={literal(abud)},VLIM={literal(box.V)},IBD={literal(down(binding.input_bound))},CMDLO={literal(float(binding.low))},CMDHI={literal(float(binding.high))};',
             array('GAMMA', [gamma(k) for k in range(terms+1)]),
             array('PA', [[x for x, _ in row] for row in pa]), array('PDA', [[y for _, y in row] for row in pa]),
             array('PB', [x for x, _ in pb]), array('PDB', [y for _, y in pb]), array('PO', [x for x, _ in po]), array('PDO', [y for _, y in po]),
             array('PBUD', pbud),
             array('RC', [[coefficient(v)[0] for v in row] for row in residual]), array('RD', [[coefficient(v)[1] for v in row] for row in residual]),
             array('RC0', [coefficient(v)[0] for v in residual0]), array('RD0', [coefficient(v)[1] for v in residual0]),
             array('SC', [[coefficient(v)[0] for v in r] for r, _, _, _ in support] or [[0.0]*(2*f+1)]),
             array('SDL', [[coefficient(v)[1] for v in r] for r, _, _, _ in support] or [[0.0]*(2*f+1)]),
             array('SC0', [coefficient(c0)[0] for _, c0, _, _ in support] or [0.0]),
             array('SD0', [coefficient(c0)[1] for _, c0, _, _ in support] or [0.0]),
             array('SA', [s for _, _, s, _ in support] or [0.0]),
             array('SM', [[x for x, _ in row] for row in sm]), array('SP', sp), array('SN', sn),
             array('KC', [[x for x, _ in row] for row in kk]), array('KD', [[y for _, y in row] for row in kk]), array('KN', kn),
             array('CBUD', cbud),
             array('CC', [[x for x, _ in row] for row in cc]), array('CD', [[y for _, y in row] for row in cc]),
             array('CC0', [x for x, _ in cc0]), array('CD0', [y for _, y in cc0]),
             array('INDICES', indices, 'int'), array('RADIUS', radius),
             gate, actuator_source(program), '#include "core.h"', '']
    source = '\n'.join(lines)
    meta = dict(n=n, m=m, f=f, sd=len(indices), phases=phases, delay=kf['delay_steps'],
                support_rows=[k for _, _, _, k in support])
    return source, meta


def build(source):
    """The library of a generated source: built with NATIVE_FLAGS into a fresh folder, then moved
    into build/<hash>/; the stamp records the sources, flags and compiler."""
    import subprocess, shutil, tempfile
    from clarity.taylor_lookup.common import NATIVE_FLAGS, build_lock
    core = (HERE/'core.h').read_text(); policy = (HERE/'policy.h').read_text()
    compiler = subprocess.run(['g++', '--version'], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    want = dict(source=hashlib.sha256(source.encode()).hexdigest(), core=hashlib.sha256(core.encode()).hexdigest(),
                policy=hashlib.sha256(policy.encode()).hexdigest(),
                flags=list(NATIVE_FLAGS), compiler=compiler)
    key = hashlib.sha256(json.dumps(want, sort_keys=True).encode()).hexdigest()[:24]
    folder = HERE/'build'/key; target = folder/'libstep.so'; stamp = folder/'stamp.json'

    def built():
        try:
            record = json.loads(stamp.read_text())
            return record.get('want') == want and record.get('sha256') == hashlib.sha256(target.read_bytes()).hexdigest()
        except (OSError, ValueError):
            return False
    if built(): return target
    with build_lock(folder):               # concurrent jobs on one machine: one builds, the others load its library
        if built(): return target
        work = Path(tempfile.mkdtemp(prefix='.step-', dir=HERE/'build'))
        try:
            (work/'step.cpp').write_text(source); (work/'core.h').write_text(core); (work/'policy.h').write_text(policy)
            run = subprocess.run(['g++', *NATIVE_FLAGS, 'step.cpp', '-o', 'libstep.so'], cwd=work, capture_output=True, text=True)
            if run.returncode: raise RuntimeError('native step build failed: '+run.stderr[-2000:])
            (work/'stamp.json').write_text(json.dumps(dict(want=want, sha256=hashlib.sha256((work/'libstep.so').read_bytes()).hexdigest()), indent=1))
            if built(): return target          # a concurrent build finished first
            if folder.exists(): shutil.rmtree(folder, ignore_errors=True)   # an invalid build (checked under the lock)
            try:
                os.replace(work, folder)
            except OSError:
                if not built(): raise
        finally:
            if work.exists(): shutil.rmtree(work, ignore_errors=True)
    return target


def build_policy():
    """The network forward alone (policy.h; no model constants)."""
    return build('#include "policy.h"\n')
