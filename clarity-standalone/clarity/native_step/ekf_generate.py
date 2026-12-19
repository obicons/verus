"""Generate, build and load the native protected decision of an EKF Case B model (the coupled tanks,
the exothermic reactor): clarity/verification/ekf_runtime.py's ProtectedExecution.step from the
reported packet to the authorized action, in two calls split around the controller proposal.

Everything model-specific comes from the records the Python runtime reads: the SysML rate forms,
hold, readings and actuator bounds (ekf_model.EKFModel, sysml_teacher.facts), the EKF design and
the radius file (EKFBundle: gain, inverse residual covariance, drift, threshold, radius, horizon),
the reactor's exact coolant limits and reaction-invariant band constants (clarity/cstr), and the
dispatch rules (kf_protocol.rules). The generated source is a build product
(clarity/native_step/build/, git-ignored), rebuilt whenever its text, ekf_core.h, the flags or the
compiler change. The fixed arithmetic and its error bounds are in ekf_core.h."""
from clarity.methods import of as _method   # the method detected from the model's SysML (clarity.methods)
import hashlib
import json
import math
import os
from fractions import Fraction
from pathlib import Path

from fastq import Q

HERE = Path(__file__).resolve().parent
UNIT = Fraction(1, 2**53)

# Rejection codes, in ekf_core.h's order; ekf_native.ERRORS maps each to the exception the Python
# reference path raises.
CODES = ('E_STOPPED', 'E_STALE', 'E_INVALID', 'E_POWZERO', 'E_POWOVER', 'E_EXPOVER', 'E_PREDICTION', 'E_ALARM',
         'E_NONFINITE', 'E_CORRECTION', 'E_ACCEPT', 'E_NONFINITEPREV', 'E_DOMAINPREV', 'E_STATE', 'E_BOXV',
         'E_NOINPUT', 'E_ACTION', 'E_RANGE', 'E_FACTS', 'E_CERTIFY', 'E_AUTHORIZE', 'E_INIT')


class Unsupported(ValueError):
    """The records use a construct the native path does not cover; the Python path runs."""


def rn(q):
    f = float(Fraction(q))
    if not math.isfinite(f):
        raise Unsupported('constant overflows binary64')
    return f


def down(q):
    """The largest binary64 value <= q."""
    q = Fraction(q); f = rn(q)
    return math.nextafter(f, -math.inf) if Fraction(f) > q else f


def upper(q):
    """The smallest binary64 value >= q."""
    q = Fraction(q); f = rn(q)
    return math.nextafter(f, math.inf) if Fraction(f) < q else f


def exact_double(q, what):
    f = rn(q)
    if Fraction(f) != Fraction(q):
        raise Unsupported(what+' is not a binary64 value')
    return f


def gamma(k):
    """Higham's gamma_k = k u/(1 - k u), u = 2^-53, rounded upward."""
    return upper(k*UNIT/(1-k*UNIT)) if k else 0.0


def literal(x):
    x = float(x)
    if math.isnan(x):
        raise Unsupported('NaN constant')
    if math.isinf(x):
        return 'INFINITY' if x > 0 else '(-INFINITY)'
    return x.hex()


def array(name, values, ctype='double'):
    def flat(v):
        return '{'+','.join(flat(w) for w in v)+'}' if isinstance(v, (list, tuple)) else (literal(v) if ctype == 'double' else str(int(v)))
    dims = []; v = values
    while isinstance(v, (list, tuple)):
        dims.append(max(len(v), 1)); v = v[0] if v else 0.0
    return f'static const {ctype} {name}'+''.join(f'[{d}]' for d in dims)+'='+flat(values)+';'


def interval(q):
    """An outward binary64 interval of an exact rational."""
    return (down(q), upper(q))


def ival(name, q):
    lo, hi = interval(q)
    return f'static const I {name}={{{literal(lo)},{literal(hi)}}};'


def arb_interval(ball):
    """An outward binary64 interval of an Arb ball."""
    from clarity.cstr.reactor_exact import _ends
    lo, hi = _ends(ball)
    return down(lo), upper(hi)


# -- the dispatch gate (kf_protocol.rules, the table the nuXmv model is emitted from) ------------
def gate_source():
    """Copied from generate.gate_source (that file belongs to the linear path), with the
    initialize event."""
    from clarity.verification import kf_protocol as P
    phases = [p.strip() for p in P.STATE_TYPES['phase'].strip('{}').split(',')]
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
    out = ['enum{'+','.join(f'PHASE_{p}={i}' for i, p in enumerate(phases))+'};']
    out.append('struct Gate{'+''.join(f'{ctype(k, v)} {k};' for k, v in P.STATE_TYPES.items())+'};')
    out.append('struct Evidence{'+''.join(f'{ctype(k, v)} {k};' for k, v in P.INPUT_TYPES.items())+'};')
    out.append('struct Transition{Gate state;bool authorized;};')
    guards, updates = P.rules()
    for event in ('initialize', 'observe', 'certify', 'execute'):
        body = [f'if(!{expr(guards[event])}){{Gate h=g;h.phase=PHASE_halted;return Transition{{h,false}};}}', 'Gate n=g;']
        for name, value in updates[event].items():
            body.append(f'n.{name}=({ctype(name, P.STATE_TYPES[name])}){expr(value)};')
        body.append(f'return Transition{{n,{"true" if event == "execute" else "false"}}};')
        out.append(f'static Transition transition_{event}(const Gate&g,const Evidence&e){{'+''.join(body)+'}')
    initial = P.INITIAL
    return '\n'.join(out), phases, initial


# -- the SysML rate forms: point value (Python float order) and its ball --------------------------
def forms_source(filt):
    """rates(x, u, out): every rate form of ekf_model.evaluate, in its term and factor order, as
    balls (ekf_head.h): the point value is the binary64 value Python computes; the radius bounds
    the distance to the same expression in real arithmetic (exact pi, exp, sqrt and powers) from
    the same binary64 inputs. A repeated atom (the same function of the same values) is computed
    once, at its first use; a value that does not depend on the state (the held input, constants)
    is computed once per prediction (prelude), and any rejection it raises is reported where the
    piece would raise it."""
    from clarity.verification.ekf_model import float_form
    env = {k: f'x[{i}]' for i, k in enumerate(filt.keys)}; env[filt.input] = 'u'
    dep = {f'x[{i}]': True for i in range(len(filt.keys))}; dep['u'] = False; dep['PIB'] = False
    pre, loop, fields = [], [], []; memo = {}; count = [0]

    def ref(v):
        return v if (dep[v] or v in ('u', 'PIB')) else 'p.'+v

    def emit(name, expr, deps, rc=False):
        """name = expr (ball); rc: expr is a call returning a rejection code into name."""
        d = any(dep[v] for v in deps); dep[name] = d
        if d:
            if rc:
                loop.append(f'B {name};{{int rc={expr.format(*[ref(v) for v in deps], out=name)};if(rc)return rc;}}')
            else:
                loop.append(f'B {name}={expr.format(*[ref(v) for v in deps])};')
        else:
            fields.append(f'B {name};' + (f'int r_{name};' if rc else ''))
            if rc:
                pre.append(f'p.r_{name}={expr.format(*[ref(v) for v in deps], out="p."+name)};')
                loop.append(f'if(p.r_{name})return p.r_{name};')
            else:
                pre.append(f'p.{name}={expr.format(*[ref(v) for v in deps])};')
        return name

    def name():
        count[0] += 1
        return f'a{count[0]}'

    def atom(a, k):
        key = (repr(a), k)
        if key in memo:
            return memo[key]
        if a[0] == 'var':
            if a[1] not in env:
                raise Unsupported('unbound rate symbol '+str(a[1]))
            base = env[a[1]]
        elif a[0] == 'const':
            if a[1] != 'pi':
                raise Unsupported('constant '+str(a[1]))
            base = 'PIB'
        elif a[0] == 'call' and a[1] in ('exp', 'sqrt'):
            inner = form(float_form(a[2]))
            base = emit(name(), 'bexp({0},{out})', [inner], rc=True) if a[1] == 'exp' else emit(name(), 'bsqrt({0})', [inner])
        else:
            raise Unsupported('rate atom '+repr(a[:2]))
        if k == 1:
            out = base
        else:
            if not isinstance(k, int) or k == 0 or abs(k) > 64:
                raise Unsupported('power '+repr(k))
            out = emit(name(), 'bpow({0},'+str(int(k))+',{out})', [base], rc=True)
        memo[key] = out
        return out

    def form(f):
        total = None
        for monomial, c in f:
            term = None
            for a, k in monomial:
                v = atom(a, k)
                term = emit(name(), 'bmulc('+literal(c)+',{0})', [v]) if term is None else emit(name(), 'bmul({0},{1})', [term, v])
            if term is None:
                term = emit(name(), 'B{{'+literal(c)+',0.0}}', [])
            total = emit(name(), 'badd0({0})', [term]) if total is None else emit(name(), 'badd({0},{1})', [total, term])
        if total is None:
            total = emit(name(), 'B{{0.0,0.0}}', [])
        return total
    outs = [form(f) for f in filt.forms]
    struct = 'struct Pre{'+''.join(fields)+'int unused;};'
    prelude = 'static void prelude(const B&u,Pre&p){'+''.join(pre)+'}'
    body = ''.join(loop)+''.join(f'out[{i}]={ref(o)};' for i, o in enumerate(outs))+'return 0;'
    return struct+'\n'+prelude+'\nstatic int rates(const B*x,const B&u,const Pre&p,B*out){'+body+'}'


def correction_source(m):
    """K@r as NumPy's BLAS computes it for these shapes (checked against NumPy at construction,
    ekf_native.NativeLibrary): fma(K0, r0, K1 r1), then fma(Kj, rj, .) for j >= 2."""
    if m == 1:
        return 'static inline double kr(int i,const double*r){return KC[i][0]*r[0];}'
    body = 'double s=std::fma(KC[i][0],r[0],KC[i][1]*r[1]);'+''.join(f's=std::fma(KC[i][{j}],r[{j}],s);' for j in range(2, m))
    return 'static inline double kr(int i,const double*r){'+body+'return s;}'


# -- the exponential's enclosure constants ---------------------------------------------------------
def exp_constants():
    """ln 2 as LN2H + LN2L + delta with |delta| <= DLN2; the Taylor coefficients 1/i! (i <= 13)
    rounded to nearest; EPS_POLY bounds |exp(r) - Horner(r)| for |r| <= RMAX (Horner rounding
    gamma_26 sum |c_i| |r|^i <= gamma_26 e^RMAX, coefficient rounding <= u e^RMAX, Taylor remainder
    e^RMAX RMAX^14/14!, underflow 26 x 2^-1074)."""
    from flint import arb, ctx
    old = ctx.prec; ctx.prec = 256
    try:
        ln2 = arb(2).log()
        lo, hi = [Fraction(str(v.fmpq())) for v in (ln2.lower(), ln2.upper())]
        h = rn((lo+hi)/2); low = rn((lo+hi)/2-Fraction(h))
        dl = upper(max(abs(lo-Fraction(h)-Fraction(low)), abs(hi-Fraction(h)-Fraction(low))))
        rmax = Fraction(36, 100)
        e = arb(rmax.numerator)/arb(rmax.denominator); erm = Fraction(str(e.exp().upper().fmpq()))
    finally:
        ctx.prec = old
    NP = 13
    coef = [rn(Fraction(1, math.factorial(i))) for i in range(NP+1)]
    cerr = sum(abs(Fraction(c)-Fraction(1, math.factorial(i)))*rmax**i for i, c in enumerate(coef))
    g = Fraction(2*NP)*UNIT/(1-Fraction(2*NP)*UNIT)
    eps = g*erm*(1+UNIT)+cerr+erm*rmax**(NP+1)/math.factorial(NP+1)+Fraction(2*NP+2, 2**1074)
    inv = rn(1/((lo+hi)/2))
    return dict(LN2H=h, LN2L=low, DLN2=dl, INVLN2=inv, EXPC=coef, EPS_POLY=upper(eps), EXPRMAX=upper(erm), RMAX=rn(rmax), NP=NP)


def pi_radius():
    from flint import arb, ctx
    old = ctx.prec; ctx.prec = 256
    try:
        p = arb.pi(); lo, hi = [Fraction(str(v.fmpq())) for v in (p.lower(), p.upper())]
    finally:
        ctx.prec = old
    d = Fraction(math.pi)
    return upper(max(abs(lo-d), abs(hi-d)))


# -- the reactor's band constants ------------------------------------------------------------------
def band_source(filt, start):
    """The reaction-invariant band of clarity/cstr/invariant_band.py: its constants as outward
    intervals, the Arb balls of e^(gz tau) and Phi per piece length, the readings' error bounds, and
    the SysML balances' f_box with its nonzero terms."""
    from clarity.cstr.invariant_band import Band, PIECES
    band = Band(filt, start, 0.0, '0', reset_hold=False)
    inv = band.inv; X = inv.X
    if not 0 < len(band.cols) <= 8:
        raise Unsupported('band observers')
    out = ['#define HAS_BAND 1', f'constexpr int NOBS={len(band.cols)};', array('OBSCOL', band.cols, 'int')]
    for nm, q in (('LAM', inv.lam), ('GZ', inv.gz), ('GT', inv.gT), ('GU', inv.gu), ('G0', inv.g0), ('K0', X.k0), ('EA', X.ea)):
        out.append(ival(nm, q))
    if not (inv.lam > 0 and X.k0 > 0 and X.ea > 0):
        raise Unsupported('band constants out of the covered signs')
    counts = tuple(PIECES)   # the band's piece levels (design file case_b band_pieces); the native code holds three
    if len(counts) != 3:
        raise Unsupported('band piece levels other than three')
    out.append(array('NPC', counts, 'int'))
    hn = [interval(X.h/n) for n in counts]; ep = [inv._e_phi(X.h/n) for n in counts]
    out.append('static const I HN[3]={'+','.join(f'{{{literal(a)},{literal(b)}}}' for a, b in hn)+'};')
    out.append('static const I EE[3]={'+','.join('{%s,%s}' % tuple(map(literal, arb_interval(e))) for e, _ in ep)+'};')
    out.append('static const I PHI[3]={'+','.join('{%s,%s}' % tuple(map(literal, arb_interval(p))) for _, p in ep)+'};')
    for e, p in ep:
        if not (arb_interval(e)[0] > 0 and arb_interval(p)[0] > 0):
            raise Unsupported('band weights not positive')
    # per observer: the reading's error bound (Band._temperature)
    kinds, half, am, cm, rr, ref_lo, ref_hi = [], [], [], [], [], [], []
    for j in band.cols:
        b = band.bounds[j]
        if b[0] == 'plain':
            kinds.append(0); half.append(upper(b[1])); am.append(0.0); cm.append(0.0); rr.append(0.0); ref_lo.append(0.0); ref_hi.append(0.0)
        else:
            _, r, a, c, ref = b
            if not c < 1:
                raise Unsupported('offset slope bound not below 1')
            kinds.append(1); half.append(0.0); am.append(upper(a)); cm.append(upper(c)); rr.append(upper(r))
            ref_lo.append(down(ref)); ref_hi.append(upper(ref))
    out += [array('OBSKIND', kinds, 'int'), array('OBSHALF', half), array('OBSAM', am), array('OBSCM', cm), array('OBSR', rr),
            array('OBSREFLO', ref_lo), array('OBSREFHI', ref_hi)]
    # f_box: f_i = base_i + c0_i C + c1_i T + c2_i u + c3_i r, r = k(T) C (reactor_exact.Model.f_box)
    b, c = X.base, X.cols
    lines = ['static bool fbox(const I*X,double u,I*F){I k;if(!k_over(X[1],k))return false;I r=imul(k,X[0]);I U{u,u};']
    for i in range(2):
        terms = []
        if b[i] != 0: terms.append(f'I{{{literal(down(b[i]))},{literal(upper(b[i]))}}}')
        for col, operand in zip(range(4), ('X[0]', 'X[1]', 'U', 'r')):
            if c[col][i] != 0:
                lo, hi = interval(c[col][i])
                terms.append(f'imul(I{{{literal(lo)},{literal(hi)}}},{operand})')
        expr = 'I{0.0,0.0}' if not terms else terms[0]
        for t in terms[1:]:
            expr = f'iadd({expr},{t})'
        lines.append(f'F[{i}]={expr};')
    lines.append('return std::isfinite(F[0].lo)&&std::isfinite(F[0].hi)&&std::isfinite(F[1].lo)&&std::isfinite(F[1].hi);}')
    return '\n'.join(out), ''.join(lines), band, inv


KOVER = r'''// k(T) = k0 exp(-ea/T), increasing for T > 0 (reactor_exact.Model.k_over): the lower end from the
// lower argument bound at T.lo, the upper from the upper bound at T.hi.
static inline bool k_over(I T,I&k){
 if(!(T.lo>0.0)||!(T.hi>=T.lo)||!std::isfinite(T.hi))return false;
 double alo=-up(EA.hi/T.lo),ahi=-dn(EA.lo/T.hi);
 double l1,h1,l2,h2;exp_encl(alo,l1,h1);exp_encl(ahi,l2,h2);
 k=I{dn(K0.lo*l1),up(K0.hi*h2)};
 return std::isfinite(k.hi);
}'''


def generate(bundle, io):
    """The generated C++ source of the protected decision of bundle's model, and its description."""
    import numpy as np
    from clarity.verification.ekf_runtime import arithmetic_budget
    ARITHMETIC_BUDGET = float(arithmetic_budget(bundle.device))
    filt = bundle.filter; n, m = filt.n, filt.m
    if bundle.device not in __import__('clarity.methods', fromlist=['nonlinear_models']).nonlinear_models():
        raise Unsupported('device '+str(bundle.device))
    if n != 2:
        raise Unsupported('two plant states required')
    H = np.asarray(filt.H, float); sel = []
    for j in range(m):
        ones = [i for i in range(n) if H[j, i] == 1.0]
        if len(ones) != 1 or any(H[j, i] != 0.0 for i in range(n) if i != ones[0]):
            raise Unsupported('the reading map is not a selection')
        sel.append(ones[0])
    K = np.asarray(bundle.K, float); S = np.asarray(bundle.Sinv, float)
    if K.shape != (n, m) or S.shape != (m, m) or not (np.isfinite(K).all() and np.isfinite(S).all()):
        raise Unsupported('gain or residual covariance shape')
    absS = [[abs(Fraction(float(v))) for v in row] for row in S]
    gm = m*UNIT/(1-m*UNIT)
    sp = [[upper(gm*absS[i][j]) for j in range(m)] for i in range(m)]
    sn2 = [[upper(absS[i][j]+absS[j][i]) for j in range(m)] for i in range(m)]
    sa = [[upper(absS[i][j]) for j in range(m)] for i in range(m)]
    radius = [float(v) for v in bundle.box_radius]   # R_box: the box around the predicted centre (one-hold reading delay)
    if len(radius) != n or not all(math.isfinite(v) and v >= 0 for v in radius):
        raise Unsupported('radius')
    b = io.bounds
    ex = exp_constants()
    gate, phases, initial = gate_source()
    lines = ['// Generated by clarity/native_step/ekf_generate.py from the records; a build product.',
             *(['#define EKF_TIMING 1'] if os.environ.get('CLARITY_EKF_TIMING') == '1' else []),
             '#include <cstdint>', '#include <cmath>',
             f'constexpr int N={n},M={m},PIECES={int(filt.pieces)};',
             f'constexpr int64_t HORIZON={int(bundle.horizon)};',
             'enum{'+','.join(f'{c}={i+1}' for i, c in enumerate(CODES))+'};',
             f'static const double HP={literal(filt.hp)},BUDGET={literal(ARITHMETIC_BUDGET)};',
             f'static const double DRIFT={literal(float(bundle.drift))},THR={literal(float(bundle.threshold))};',
             f'static const double GM={literal(gamma(m))},UNDER_M={literal(m*2.0**-1074)};',
             array('GAMMA', [gamma(k) for k in range(2*m+4)]),
             array('SEL', sel, 'int'), array('KC', K.tolist()), array('SINV', S.tolist()), array('SP', sp), array('SN2', sn2), array('SA', sa),
             array('RADIUS', radius),
             f'#define HAS_LOW {int(b.get("low") is not None)}', f'#define HAS_HIGH {int(b.get("high") is not None)}',
             f'#define HAS_SLEW {int(b.get("slew") is not None)}',
             f'static const double LOW={literal(b.get("low") or 0.0)},HIGH={literal(b.get("high") or 0.0)},SLEW={literal(b.get("slew") or 0.0)};',
             f'static const double LN2H={literal(ex["LN2H"])},LN2L={literal(ex["LN2L"])},DLN2={literal(ex["DLN2"])},INVLN2={literal(ex["INVLN2"])};',
             f'static const double EPS_POLY={literal(ex["EPS_POLY"])},EXPRMAX={literal(ex["EXPRMAX"])},RMAX={literal(ex["RMAX"])};',
             f'constexpr int NP={ex["NP"]};', array('EXPC', ex['EXPC']),
             f'static const double PI_D={literal(math.pi)},PI_R={literal(pi_radius())};',
             gate]
    meta = dict(n=n, m=m, phases=phases, initial=initial, device=bundle.device)
    band = ''
    if _method(bundle.device) == 'exp-inverse':
        from clarity.cstr.model import ReactorModel
        lim = ReactorModel().exact_limits
        minc = exact_double(lim.input[0], 'minimum coolant'); maxc = exact_double(lim.input[1], 'maximum coolant')
        chg = exact_double(lim.slew, 'coolant change')
        if not (chg >= 0 and minc <= maxc):
            raise Unsupported('coolant limits')
        lines += ['#define SHIELD_REACTOR 1', f'static const double MINC={literal(minc)},MAXC={literal(maxc)},CHG={literal(chg)};']
        consts, fbox, bandobj, inv = band_source(filt, io.initial_state)
        band = consts+'\n'+KOVER+'\n'+fbox+'\nconstexpr int NOBS_=NOBS;'
        meta.update(lam=inv.lam, band_cols=list(bandobj.cols))
    else:
        lines.append('#define SHIELD_REACTOR 0'); band = 'constexpr int NOBS_=0;'
    lines += ['#include "ekf_head.h"', forms_source(filt), correction_source(m), band, '#include "ekf_core.h"',
              ''.join([f'extern "C" int ekf_observe_v(State*s,int64_t e', ''.join(f',double v{j}' for j in range(m)),
                       '){double v[M]={', ','.join(f'v{j}' for j in range(m)), '};return ekf_observe(s,e,v);}']), '']
    return '\n'.join(lines), meta


def build(source):
    """The library of a generated source: built with NATIVE_FLAGS in a fresh folder, then moved into
    build/<hash>/; the stamp records the sources, flags and compiler."""
    import subprocess, shutil, tempfile
    from clarity.taylor_lookup.common import NATIVE_FLAGS, build_lock
    heads = {name: (HERE/name).read_text() for name in ('ekf_head.h', 'ekf_core.h')}
    compiler = subprocess.run(['g++', '--version'], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    want = dict(source=hashlib.sha256(source.encode()).hexdigest(), flags=list(NATIVE_FLAGS), compiler=compiler,
                **{k: hashlib.sha256(v.encode()).hexdigest() for k, v in heads.items()})
    key = 'ekf-'+hashlib.sha256(json.dumps(want, sort_keys=True).encode()).hexdigest()[:24]
    folder = HERE/'build'/key; target = folder/'libekf.so'; stamp = folder/'stamp.json'

    def built():
        try:
            record = json.loads(stamp.read_text())
            return record.get('want') == want and record.get('sha256') == hashlib.sha256(target.read_bytes()).hexdigest()
        except (OSError, ValueError):
            return False
    if built():
        return target
    with build_lock(folder):               # concurrent jobs on one machine: one builds, the others load its library
        if built():
            return target
        work = Path(tempfile.mkdtemp(prefix='.ekf-', dir=HERE/'build'))
        try:
            (work/'step.cpp').write_text(source)
            for k, v in heads.items():
                (work/k).write_text(v)
            run = subprocess.run(['g++', *NATIVE_FLAGS, 'step.cpp', '-o', 'libekf.so'], cwd=work, capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError('native EKF step build failed: '+run.stderr[-3000:])
            (work/'stamp.json').write_text(json.dumps(dict(want=want, sha256=hashlib.sha256((work/'libekf.so').read_bytes()).hexdigest()), indent=1))
            if built(): return target          # a concurrent build finished first
            if folder.exists(): shutil.rmtree(folder, ignore_errors=True)   # an invalid build (checked under the lock)
            try:
                os.replace(work, folder)
            except OSError:
                if not built(): raise
        finally:
            if work.exists():
                shutil.rmtree(work, ignore_errors=True)
    return target
