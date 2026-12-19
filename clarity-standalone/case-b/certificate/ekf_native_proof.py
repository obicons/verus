"""The checks of the native EKF decision (clarity/native_step/ekf_*), as ekf_runtime_proof.py does for
the Python one (the reference path under CLARITY_NATIVE_STEP=0):

 N1 Pins. The decision bodies of ekf_core.h and the arithmetic of ekf_head.h equal, token by token,
    the reviewed bodies of ekf_native_pins.py (as case-b/proof/case_b_proof/hold_application.py
    pins lookup.cpp), and so do the view layout and the libm binding.
 N2 Constants. ekf_generate.py derives every constant as the bounds require (by AST): the
    rounding helpers round outward (down: largest double <= q, upper: smallest double >= q), every
    rounding-error constant (gamma_k, the score's |S| terms, PI_R, EPS_POLY, EXPRMAX, DLN2, the
    reading bounds) is rounded up and every interval constant outward, the budget, drift and
    threshold are the bundle's own binary64 values, the Arb-derived constants (ln 2, e^0.36, pi,
    e^(gz tau), Phi) come from Arb balls at 256 or 128 bits, and the coolant limits must be
    binary64 values.
 N3 Dispatch. ProtectedExecution.__new__ constructs the native class only through
    ekf_native.native_class, which is None unless the native path is enabled and covered; the
    native class's step, initialize and halt bindings are the modelled ones.
 N4 Control flow (nuXmv). A model of the native step: NativeProtectedExecution.step (Python, by AST),
    ekf_observe and ekf_decide (C++, from the pinned bodies, the model's preprocessor branches
    resolved, the loops over the state and reading dimensions unrolled) and SourceModelIO.commit
    must check the packet's freshness, the prediction, the CUSUM alarm, the correction, the gate's
    observe, the shield, the actuator range, the facts, the gate's certify, the execute
    authorization, the owner and the actuator's identity before the plant advances; a copy without
    the C++ authorization check gives a counterexample; the advance is reachable.
Numeric meanings (the bounds themselves) are the documented arithmetic of ekf_head.h, pinned by N1;
the equality of the generated rate code with the Python forms is checked at construction
(ekf_native._check) and by the equivalence runs, not here."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import ast
import hashlib
import re


def _recovery_method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)


ROOT = casebpaths.REPO
CORE, HEAD, GEN, NATIVE, RUNTIME = ('clarity/native_step/ekf_core.h', 'clarity/native_step/ekf_head.h', 'clarity/native_step/ekf_generate.py',
                                    'clarity/native_step/ekf_native.py', 'clarity/verification/ekf_runtime.py')


class Failed(AssertionError):
    pass


def require(condition, message):
    if not condition:
        raise Failed(message)


def tokens(source):
    source = re.sub(r'//[^\n]*|/\*.*?\*/', '', source, flags=re.S)
    return re.findall(r'[A-Za-z_][A-Za-z_0-9]*|0x[0-9a-fA-F.]+p[-+]?\d+|\d+(?:\.\d*)?(?:e[-+]?\d+)?|::|->|&&|\|\||[<>=!]=|\+\+|<<|>>|[^\s]', source)


def cpp_body(source, signature):
    require(source.count(signature) == 1, 'native signature changed: '+signature)
    start = source.index('{', source.index(signature)); depth = 1
    for end in range(start+1, len(source)):
        depth += (source[end] == '{')-(source[end] == '}')
        if depth == 0:
            return source[start+1:end]
    require(False, 'unclosed native body')


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


# -- N1 -----------------------------------------------------------------------------------------
def pin():
    import ekf_native_pins as P
    out = {}
    for path, pins in ((CORE, P.CORE), (HEAD, P.HEAD)):
        text = (ROOT/path).read_text()
        for signature, expected in pins.items():
            require(tokens(cpp_body(text, signature)) == tokens(expected), f'{path}: pinned body changed: {signature}')
        out[path] = dict(sha256=sha(text), bodies=len(pins))
    core, head = (ROOT/CORE).read_text(), (ROOT/HEAD).read_text()
    for block, text in ((P.LAYOUT, core), (P.HEAD_CONSTANTS, head), (P.HEAD_LIBM, head)):
        t = tokens(text); b = tokens(block)
        require(any(t[i:i+len(b)] == b for i in range(len(t)-len(b)+1)), 'pinned declaration changed: '+block[:40])
    # the generated k_over (ekf_generate.KOVER) is pinned too
    gen = ast.parse((ROOT/GEN).read_text())
    kover = [n.value.value for n in gen.body if isinstance(n, ast.Assign) and [ast.unparse(t) for t in n.targets] == ['KOVER']]
    require(len(kover) == 1 and tokens(cpp_body(kover[0], 'static inline bool k_over(')) == tokens(
        ''' if(!(T.lo>0.0)||!(T.hi>=T.lo)||!std::isfinite(T.hi))return false;
 double alo=-up(EA.hi/T.lo),ahi=-dn(EA.lo/T.hi);
 double l1,h1,l2,h2;exp_encl(alo,l1,h1);exp_encl(ahi,l2,h2);
 k=I{dn(K0.lo*l1),up(K0.hi*h2)};
 return std::isfinite(k.hi);'''), 'generated k_over changed')
    return dict(passed=True, files=out, layout_pinned=True, libm_through_volatile_pointers=True)


# -- N2 -----------------------------------------------------------------------------------------
def _functions(tree):
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def _dump(expr):
    return ast.dump(ast.parse(expr, mode='eval').body, include_attributes=False)


def _returns(fn, expected):
    rets = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
    require(len(rets) == 1 and ast.dump(rets[0].value, include_attributes=False) == _dump(expected), f'{fn.name} changed')


def _calls(fn):
    return [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Call)]


def constants():
    text = (ROOT/GEN).read_text(); tree = ast.parse(text); F = _functions(tree); checked = []
    _returns(F['down'], 'math.nextafter(f, -math.inf) if Fraction(f) > q else f'); checked.append('down: largest binary64 <= q')
    _returns(F['upper'], 'math.nextafter(f, math.inf) if Fraction(f) < q else f'); checked.append('upper: smallest binary64 >= q')
    _returns(F['interval'], '(down(q), upper(q))'); checked.append('interval: outward')
    _returns(F['gamma'], 'upper(k*UNIT/(1-k*UNIT)) if k else 0.0'); checked.append('gamma_k rounded up')
    _returns(F['arb_interval'], '(down(lo), upper(hi))'); checked.append('Arb balls rounded outward')
    _returns(F['exact_double'], 'f'); require(any('Fraction(f) != Fraction(q)' in ast.unparse(n.test) for n in ast.walk(F['exact_double']) if isinstance(n, ast.If)),
                                              'exact_double does not reject inexact values')
    require(any(isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'UNIT' and ast.unparse(n.value) == 'Fraction(1, 2 ** 53)' for n in tree.body), 'unit roundoff changed')
    g = F['generate']; src = ast.unparse(g)
    for needle, what in (("[[upper(gm * absS[i][j]) for j in range(m)] for i in range(m)]", 'score: gamma_m |S| rounded up'),
                         ("[[upper(absS[i][j] + absS[j][i]) for j in range(m)] for i in range(m)]", 'score: |S_ij| + |S_ji| rounded up'),
                         ("[[upper(absS[i][j]) for j in range(m)] for i in range(m)]", 'score: |S| rounded up'),
                         ('gm = m * UNIT / (1 - m * UNIT)', 'score: gamma_m exact'),
                         ("abs(Fraction(float(v)))", 'score: |S| from the binary64 inverse covariance'),
                         ("f'static const double HP={literal(filt.hp)},BUDGET={literal(ARITHMETIC_BUDGET)};'", 'budget: the runtime constant, exact'),
                         ("f'static const double DRIFT={literal(float(bundle.drift))},THR={literal(float(bundle.threshold))};'", 'drift and threshold: the bundle binary64 values (the reference path compares the same values exactly)'),
                         ("f'static const double GM={literal(gamma(m))},UNDER_M={literal(m * 2.0 ** (-1074))};'", 'score: gamma_m and the underflow term'),
                         ("array('GAMMA', [gamma(k) for k in range(2 * m + 4)])", 'compensated sums: gamma_k rounded up'),
                         ("minc = exact_double(lim.input[0], 'minimum coolant')", 'coolant limits binary64'),
                         ("chg = exact_double(lim.slew, 'coolant change')", 'coolant change binary64'),
                         ("f'static const double PI_D={literal(math.pi)},PI_R={literal(pi_radius())};'", 'pi radius from Arb'),
                         ("array('KC', K.tolist())", 'gain: the bundle binary64 values'),
                         ("array('SINV', S.tolist())", 'inverse covariance: the bundle binary64 values'),
                         ("array('RADIUS', radius)", 'radius: the bundle binary64 values')):
        require(needle in src, 'generator constant changed: '+what); checked.append(what)
    e = ast.unparse(F['exp_constants'])
    for needle, what in (('ctx.prec = 256', 'Arb at 256 bits'), ('ln2 = arb(2).log()', 'ln 2 from Arb'),
                         ('dl = upper(max(abs(lo - Fraction(h) - Fraction(low)), abs(hi - Fraction(h) - Fraction(low))))', 'ln 2 split error rounded up'),
                         ("erm = Fraction(str(e.exp().upper().fmpq()))", 'e^RMAX: the Arb upper end'),
                         ('g = Fraction(2 * NP) * UNIT / (1 - Fraction(2 * NP) * UNIT)', 'Horner: gamma_2n'),
                         ('eps = g * erm * (1 + UNIT) + cerr + erm * rmax ** (NP + 1) / math.factorial(NP + 1) + Fraction(2 * NP + 2, 2 ** 1074)', 'EPS_POLY: rounding, coefficients, remainder, underflow'),
                         ('EPS_POLY=upper(eps)', 'EPS_POLY rounded up'), ('EXPRMAX=upper(erm)', 'EXPRMAX rounded up')):
        require(needle in e, 'exp constant changed: '+what); checked.append(what)
    p = ast.unparse(F['pi_radius'])
    require('p = arb.pi()' in p and 'upper(max(abs(lo - d), abs(hi - d)))' in p, 'pi radius changed'); checked.append('PI_R: |pi - math.pi| from Arb, rounded up')
    b = ast.unparse(F['band_source'])
    for needle, what in (("ep = [inv._e_phi(X.h / n) for n in counts]", 'e^(gz tau), Phi: the runtime band\'s Arb balls'),
                         ("map(literal, arb_interval(e))", 'e^(gz tau) outward'), ("map(literal, arb_interval(p))", 'Phi outward'),
                         ("hn = [interval(X.h / n) for n in counts]", 'piece lengths outward'),
                         ("half.append(upper(b[1]))", 'plain reading bound rounded up'),
                         ("am.append(upper(a))", 'offset bound rounded up'), ("cm.append(upper(c))", 'slope bound rounded up'),
                         ("rr.append(upper(r))", 'reading rounding bound rounded up'),
                         ("ref_lo.append(down(ref))", 'reference outward'), ("ref_hi.append(upper(ref))", 'reference outward'),
                         ("lo, hi = interval(c[col][i])", 'balance coefficients outward'),
                         ("if not c < 1:", 'slope bound below 1'),
                         ("ival(nm, q)", 'invariant constants outward')):
        require(needle in b, 'band constant changed: '+what); checked.append(what)
    _returns(F['ival'], "f'static const I {name}={{{literal(lo)},{literal(hi)}}};'")
    require('lo, hi = interval(q)' in ast.unparse(F['ival']), 'ival not outward')
    gs = ast.unparse(F['gate_source'])
    require('guards, updates = P.rules()' in gs, 'gate not generated from kf_protocol.rules'); checked.append('gate: kf_protocol.rules')
    return dict(passed=True, source_sha256=sha(text), checked=checked)


# -- N3 -----------------------------------------------------------------------------------------
def _class(tree, name):
    c = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name]
    require(len(c) == 1, 'class not found: '+name)
    return c[0]


def _method(cls, name):
    m = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == name]
    require(len(m) == 1, f'{cls.name}.{name} not found')
    return m[0]


def dispatch():
    rt = ast.parse((ROOT/RUNTIME).read_text()); nat = ast.parse((ROOT/NATIVE).read_text())
    new = _method(_class(rt, 'ProtectedExecution'), '__new__')
    s = ast.unparse(new)
    require(len(new.body) == 2 and ast.unparse(new.body[0].test) == 'cls is ProtectedExecution'
            and 'cls = native_class(bundle, io, native) or cls' in s and ast.unparse(new.body[1]) == 'return object.__new__(cls)',
            'native dispatch changed')
    F = _functions(nat)
    nc = ast.unparse(F['native_class'])
    require('if not enabled(native):\n        return None' in nc and 'return _native_type()' in nc and 'prepare(bundle, io)' in nc, 'native_class changed')
    require(ast.unparse(F['enabled']).count("os.environ.get('CLARITY_NATIVE_STEP', '1') != '0'") == 1, 'native switch changed')
    cls = _class(nat, 'NativeProtectedExecution')
    require([ast.unparse(b) for b in cls.bases] == ['ProtectedExecution'], 'native class base changed')
    init = ast.unparse(_method(cls, '__init__'))
    for needle in ('self._observe = lib.ekf_observe_v', 'self._decide = lib.ekf_decide', 'self._halt = lib.ekf_halt',
                   "self._V = dict(CUSUM=n, ENERGY=n + 1, HELD=n + 2, OBS=n + 3, MAXC=n + 4, ACTION=n + 5, BLO=n + 6, BHI=n + 7, PROP=n + 8, CEN=n + 9)",
                   "self._vaction = self._V['ACTION']", "self._idle = self._phases.index('idle')",
                   'self._vd = (C.c_double * VD).from_address(self._h)', 'self.binding = bundle.binding'):
        require(needle in init, 'native binding changed: '+needle)
    names = {f.name for f in cls.body if isinstance(f, ast.FunctionDef)}
    require('_commit' not in names and '_observe' not in names, 'native class shadows a reference method')
    gen = (ROOT/GEN).read_text()
    require(gen.count("'};return ekf_observe(s,e,v);}'") == 1 and gen.count('extern "C" int ekf_observe_v(State*s,int64_t e') == 1,
            'ekf_observe_v wrapper changed')
    return dict(passed=True, runtime_sha256=sha((ROOT/RUNTIME).read_text()), native_sha256=sha((ROOT/NATIVE).read_text()))


# -- N4: the control-flow model --------------------------------------------------------------------
FLAGS = ('fresh_packet', 'prediction', 'cusum', 'correction', 'accepted', 'shield', 'actuator_finite', 'actuator_range',
         'facts', 'gate_checked', 'authorized', 'owner_checked', 'actuator_checked')
# (rejection code, the C++ condition) -> the check it is; any other rejection is a check that sets no flag
CHECKS = {('E_STALE', 'packet_epoch!=s->vi[I_PEPOCH]+1'): 'fresh_packet',
          ('E_ALARM', '!(updated<=THR)'): 'cusum',
          ('E_CORRECTION', '!(add_up(add_up(std::fabs(a),std::fabs(b)),bound)<=BUDGET)'): 'correction',
          ('E_ACCEPT', 's->gate.phase!=PHASE_observed'): 'accepted',
          ('E_ACTION', '!std::isfinite(action)'): 'actuator_finite',
          ('E_RANGE', '(HAS_LOW&&action<LOW)||(HAS_HIGH&&action>HIGH)||(HAS_SLEW&&std::fabs(action-held)>SLEW)'): 'actuator_range',
          ('E_FACTS', '!admitted'): 'facts',
          ('E_CERTIFY', 's->gate.phase!=PHASE_checked'): 'gate_checked',
          ('E_AUTHORIZE', '!t.authorized'): 'authorized'}
CHECKS = {(code, ' '.join(tokens(cond))): flag for (code, cond), flag in CHECKS.items()}


def preprocess(text, macros):
    """#if/#ifdef/#else/#endif resolved for the model's macros; TMARK(...) (timing, empty) removed."""
    out, stack = [], []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith('#if') or s.startswith('#ifdef'):
            if s.startswith('#ifdef'):
                v = s.split()[1] in macros
            else:
                expr = s[3:].strip(); neg = expr.startswith('!'); name = expr.lstrip('!').strip()
                v = bool(macros.get(name, 0)) != neg
            stack.append([v, v]); continue
        if s.startswith('#else'):
            stack[-1][0] = not stack[-1][1]; continue
        if s.startswith('#endif'):
            stack.pop(); continue
        if all(a for a, _ in stack):
            out.append(line)
    return re.sub(r'\bTMARK\(\d+\)', '', '\n'.join(out))


def parse_statements(tok):
    """A minimal statement tree of a pinned C++ body: ('if', cond, then, else), ('loop', header,
    body), ('return', expr), ('simple', tokens)."""
    i = 0

    def group(j, open_, close):
        d = 0
        for k in range(j, len(tok)):
            d += (tok[k] == open_)-(tok[k] == close)
            if d == 0:
                return k
        require(False, 'unbalanced '+open_)

    def statement(j):
        t = tok[j]
        if t == '{':
            k = group(j, '{', '}'); return ('block', block(tok[j+1:k])), k+1
        if t in ('if', 'for', 'while'):
            k = group(j+1, '(', ')'); head = tok[j+2:k]
            body, n = statement(k+1)
            if t == 'if':
                if n < len(tok) and tok[n] == 'else':
                    other, n = statement(n+1); return ('if', head, [body], [other]), n
                return ('if', head, [body], []), n
            return ('loop', head, [body]), n
        if t == 'return':
            k = j
            while tok[k] != ';': k += 1
            return ('return', tok[j+1:k]), k+1
        d = 0; k = j
        while True:
            d += (tok[k] in '({[')-(tok[k] in ')}]')
            if tok[k] == ';' and d == 0: break
            k += 1
        return ('simple', tok[j:k]), k+1

    def block(ts):
        nonlocal tok
        saved = tok; tok = ts; out = []; j = 0
        while j < len(tok):
            s, j = statement(j); out.append(s)
        tok = saved
        return out
    return block(tok)


class NativeSlice:
    def __init__(self, model, *, mutation=None):
        require(mutation in (None, 'omit_authorization_guard'), 'unknown mutation')
        core = (ROOT/CORE).read_text(); gen = (ROOT/GEN).read_text()
        self.macros = {'SHIELD_REACTOR': int(_recovery_method(model) == 'exp-inverse')}
        self.dims = {'N': 2, 'M': 3 if _recovery_method(model) == 'exp-inverse' else 2}   # the models' state and reading dimensions (checked below)
        text = preprocess(core, self.macros)
        self.cpp = {}
        for name in ('ekf_observe', 'ekf_decide'):
            t = tokens(cpp_body(text, f'extern "C" int {name}('))
            if mutation == 'omit_authorization_guard' and name == 'ekf_decide':
                guard = tokens('if(!t.authorized)return E_AUTHORIZE;')
                at = [i for i in range(len(t)) if t[i:i+len(guard)] == guard]
                require(len(at) == 1, 'authorization guard not found'); t = t[:at[0]]+t[at[0]+len(guard):]
            self.cpp[name] = parse_statements(t)
        nat = ast.parse((ROOT/NATIVE).read_text()); rt = ast.parse((ROOT/RUNTIME).read_text())
        self.step = _method(_class(nat, 'NativeProtectedExecution'), 'step')
        self.io = _method(_class(rt, 'SourceModelIO'), 'commit')
        self.nodes = []; self.error = self.node('terminated'); self.done = self.node('completed')
        self.nodes[self.error]['edges'] = [('TRUE', self.error, {})]; self.nodes[self.done]['edges'] = [('TRUE', self.done, {})]
        body = self.step.body
        require(len(body) == 2 and isinstance(body[1], ast.Try) and len(body[1].handlers) == 1, 'native step structure changed')
        h = body[1].handlers[0]
        require(ast.unparse(h.type) == 'Exception' and [ast.unparse(s) for s in h.body] == ['self._halt(self._h)', 'raise'],
                'native step does not halt on failure')
        halt = tokens(cpp_body(text, 'extern "C" void ekf_halt('))
        require(all(any(halt[i:i+len(p)] == p for i in range(len(halt))) for p in (tokens('s->gate.phase=PHASE_halted;'), tokens('mirror_gate(s);'))),
                'ekf_halt does not halt the gate')
        self.entry = self.py(body, self.done)

    def node(self, event, edges=None):
        self.nodes.append(dict(event=event, edges=edges or [])); return len(self.nodes)-1

    def simple(self, event, following, updates=None):
        return self.node(event, [('raises', self.error, {}), ('!raises', following, updates or {})])

    # Python (NativeProtectedExecution.step and SourceModelIO.commit)
    def py(self, statements, following, context='step'):
        for s in reversed(statements):
            following = self.pystmt(s, following, context)
        return following

    def pystmt(self, s, following, context):
        u = ast.unparse(s)
        if isinstance(s, ast.Raise): return self.error
        if isinstance(s, ast.Return): return self.simple('return', following)
        if isinstance(s, ast.Try): return self.py(s.body, following, context)
        if isinstance(s, ast.If):
            test = ast.unparse(s.test)
            if context == 'step' and test == 'rc':
                require(len(s.body) == 1 and isinstance(s.body[0], ast.Raise) and not s.orelse, 'native rc check changed')
                return ('rc_check', following)
            yes = self.py(s.body, following, context); no = self.py(s.orelse, following, context)
            cond, passed = 'choice', {}
            if context == 'step' and test == 'not self.initialized': cond = 'FALSE'
            if context == 'io' and test == 'owner is not self._owner': passed = {'owner_checked': 'TRUE'}
            if context == 'io' and test == 'action_token(executed) != action_token(expected)': passed = {'actuator_checked': 'TRUE'}
            return self.node('branch', [('raises', self.error, {}), ('!raises & ('+cond+')', yes, {}), ('!raises & !('+cond+')', no, passed)])
        require(isinstance(s, (ast.Assign, ast.AugAssign, ast.Expr)), 'unsupported native step statement: '+u)
        value = s.value; call = value if isinstance(value, ast.Call) else None
        name = ast.unparse(call.func) if call is not None else ''
        if name == 'self._observe' or name == 'self._decide':
            require(context == 'step' and [ast.unparse(t) for t in s.targets] == ['rc'], 'native call binding changed')
            fn = 'ekf_observe' if name == 'self._observe' else 'ekf_decide'
            require([ast.unparse(a) for a in call.args] == (['self._h', 'packet.epoch', '*values'] if fn == 'ekf_observe' else ['self._h', 'proposal']),
                    'native call arguments changed')
            return ('native', fn, following)
        if name == 'self.io.commit':
            require(context == 'step' and [ast.unparse(a) for a in call.args] == ['self._owner', 'action', 'action'], 'committed input binding changed')
            return self.py(self.io.body, following, 'io')
        if name == 'self._plant.advance':
            require(context == 'io' and [ast.unparse(a) for a in call.args] == ['expected'], 'source advances an unchecked input')
            return self.simple('physical_advance', following)
        if context == 'step' and [ast.unparse(t) for t in getattr(s, 'targets', [])] == ['action']:
            require(u == 'action = vd[self._vaction]', 'committed action is not the native authorized action')
        require(not any(isinstance(n, ast.Call) and ast.unparse(n.func) in ('self._observe', 'self._decide', 'self.io.commit', 'self._plant.advance', 'self._halt')
                        for n in ast.walk(s)), 'uncompiled safety-bearing native operation')
        return self.simple('data', following)

    # C++ (pinned ekf_observe / ekf_decide)
    def cpp_block(self, stmts, following, prev=None):
        for i in reversed(range(len(stmts))):
            following = self.cpp_stmt(stmts[i], following, stmts[i-1] if i else None)
        return following

    def cpp_stmt(self, s, following, prev):
        kind = s[0]
        if kind == 'block': return self.cpp_block(s[1], following)
        if kind == 'return':
            require(s[1] in (['0'],), 'unguarded nonzero native return: '+' '.join(s[1]))
            return following   # the success exit
        if kind == 'loop':
            h = s[1]
            m = re.fullmatch(r'int (\w+) = 0 ; \1 < ([NM]) ; \1 \+\+', ' '.join(h))
            if m:   # a loop over a state or reading dimension: unrolled
                for _ in range(self.dims[m.group(2)]):
                    following = self.cpp_block(s[2], following)
                return following
            header = self.node('data_loop'); inside = self.cpp_block(s[2], header)
            require(not self._rejects(s[2]), 'a rejection inside a data-dependent native loop')
            self.nodes[header]['edges'] = [('!choice', following, {}), ('choice', inside, {})]
            return header
        if kind == 'if':
            then, other = self._flat(s[2]), self._flat(s[3])
            if then and then[-1][0] == 'return' and then[-1][1] != ['0'] and all(x[0] == 'simple' for x in then[:-1]) and not other:
                r = then[-1][1]; cond = ' '.join(s[1])
                if len(r) == 1 and r[0].startswith('E_'):
                    flag = CHECKS.get((r[0], cond)); return self.node('check '+r[0], [('choice', self.error, {}), ('!choice', following, {flag: 'TRUE'} if flag else {})])
                if r == s[1]:   # if(rc)return rc;
                    flag = {'rc': 'prediction', 's -> shield_rc': 'shield'}.get(' '.join(r))
                    require(flag is not None and (flag != 'prediction' or (prev and 'predict' in prev[1])), 'unsupported native rejection: '+cond)
                    return self.node('check '+cond, [('choice', self.error, {}), ('!choice', following, {flag: 'TRUE'})])
            require(not self._rejects(then) and not self._rejects(other), 'a rejection in a data branch of the native code')
            yes = self.cpp_block(then, following); no = self.cpp_block(other, following)
            return self.node('data_branch', [('choice', yes, {}), ('!choice', no, {})])
        return self.node('data', [('TRUE', following, {})])   # native statements cannot raise: rejections are returns

    def _flat(self, stmts):
        out = []
        for s in stmts:
            out += self._flat(s[1]) if s[0] == 'block' else [s]
        return out

    def _rejects(self, stmts):
        for s in stmts:
            if s[0] == 'return' and s[1] != ['0']: return True
            if s[0] in ('block',) and self._rejects(s[1]): return True
            if s[0] == 'if' and (self._rejects(s[2]) or self._rejects(s[3])): return True
            if s[0] == 'loop' and self._rejects(s[2]): return True
        return False

    def resolve(self):
        """Replace the Python markers by the C++ bodies: a native call's success exit continues after
        its 'if rc: raise', every rejection exit raises (Python raises self.fail(rc))."""
        def fix(target):
            if isinstance(target, tuple) and target[0] == 'native':
                _, fn, after = target
                require(isinstance(after, tuple) and after[0] == 'rc_check', 'native call not followed by its rc check')
                return self.cpp_block(self.cpp[fn], fix(after[1]))
            if isinstance(target, tuple) and target[0] == 'rc_check':
                require(False, 'rc check without a native call')
            return target
        self.entry = fix(self.entry)
        for n in self.nodes:
            n['edges'] = [(g, fix(d), u) for g, d, u in n['edges']]

    def model(self):
        self.resolve()
        rows = ['MODULE main', f'VAR pc : 0..{len(self.nodes)-1};', 'VAR choice : boolean;', 'VAR raises : boolean;']
        rows += [f'VAR {f} : boolean;' for f in FLAGS]
        rows += ['DEFINE advancing := '+(' | '.join(f'pc = {i}' for i, n in enumerate(self.nodes) if n['event'] == 'physical_advance') or 'FALSE')+';',
                 'ASSIGN', f'  init(pc) := {self.entry};']
        cases = [f'pc = {i} & ({g}) : {d};' for i, n in enumerate(self.nodes) for g, d, _ in n['edges']]
        rows.append('  next(pc) := case '+' '.join(cases)+' TRUE : pc; esac;')
        for f in FLAGS:
            rows.append(f'  init({f}) := FALSE;')
            ups = [f'pc = {i} & ({g}) : {u[f]};' for i, n in enumerate(self.nodes) for g, _, u in n['edges'] if f in u]
            rows.append(f'  next({f}) := case '+' '.join(ups)+f' TRUE : {f}; esac;')
        for f in FLAGS:
            rows.append(f'INVARSPEC NAME {f}_before_physical_advance := advancing -> {f};')
        rows.append(f'INVARSPEC NAME termination_has_no_advance := pc = {self.error} -> !advancing;')
        return '\n'.join(rows)+'\n'


def control(timeout=300, nuxmv=None):
    from case_b_proof.runner import run_job
    from tools.prove_kf_shields import Job
    import tempfile
    nuxmv = nuxmv or ROOT/'tools/nuxmv/bin/nuXmv'
    # the dimensions the unrolled loops assume are the models' (the generated constants)
    from clarity.verification.ekf_model import EKFModel
    out = {}
    for model in __import__('clarity.methods', fromlist=['nonlinear_models']).nonlinear_models():
        f = EKFModel(model); require(f.n == 2 and f.m == (3 if _recovery_method(model) == 'exp-inverse' else 2), 'model dimensions changed')
        good = NativeSlice(model).model()
        jobs = [Job(f'ekf-native-order-{model}', good, statement=f'The native {model} decision checks freshness, prediction, CUSUM, correction, the gate, the shield, the actuator, the facts, certification, authorization, owner and actuator identity before the plant advances.'),
                Job(f'negative-ekf-native-missing-authorization-{model}', NativeSlice(model, mutation='omit_authorization_guard').model(), 'counterexample',
                    selected_property='authorized_before_physical_advance'),
                Job(f'ekf-native-advance-reachability-{model}', good+'INVARSPEC NAME advance_reachable := !advancing;\n', 'counterexample',
                    selected_property='advance_reachable')]
        with tempfile.TemporaryDirectory() as tmp:
            out[model] = [run_job(j, _Path(tmp), nuxmv, timeout) for j in jobs]
    keys = ('name', 'expected', 'status', 'passed', 'invariants', 'smv_sha256', 'seconds')
    return dict(passed=all(r['passed'] for rs in out.values() for r in rs), results=[{k: r[k] for k in keys} for rs in out.values() for r in rs])


def prove(timeout=300, nuxmv=None):
    parts = {}
    for name, fn in (('pins', pin), ('constants', constants), ('dispatch', dispatch)):
        try:
            parts[name] = fn()
        except Failed as exc:
            parts[name] = dict(passed=False, failure=str(exc))
    try:
        parts['control'] = control(timeout, nuxmv)
    except Failed as exc:
        parts['control'] = dict(passed=False, failure=str(exc))
    return dict(passed=all(p['passed'] for p in parts.values()), **parts)


if __name__ == '__main__':
    import json
    r = prove(); print(json.dumps(r, indent=1))
    if not r['passed']:
        raise SystemExit('the native EKF proof failed')
