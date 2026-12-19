"""Generate and build the native base-pipeline shield of one continuous model (README.md in this folder).

Everything model-specific comes from the records the Python reference path reads: the SysML sensor
step (clarity.sensor_box: the reads, their steps and scales, the measurement delay), the plant's
exact held-input map (Phi, Psi, the tail bounds, B, offset), the shield objects built from the
SysML and the prepared tables (voltage and supply limits, the bridge allowance, the band and Picard
constants). The generated source is a build product (clarity/native_shield/build/, git-ignored):
it is regenerated from those records and rebuilt whenever its text, shield.h, the flags or the
compiler change.

The box of the affine models (pendulum, buck, motor). For one read per plant state, the Python
reference box (clarity.sensor_box.SensorBox.box, then outward) is, per endpoint, the binary64
value next to the nearest double of an exact rational X that is affine in the readings y_j, their
magnitudes |y_j| and the executed input u, with coefficients that depend only on the signs of the
held-input terms w_j = B_j u + offset_j (sigma_j = sign(w_j); |w_j| = sigma_j w_j). This module
computes those coefficients exactly (every pattern of sigma), and shield.h evaluates X by the
compensated dot product of clarity/native_step/core.h with a proven error bound; when the bound
does not prove which double is nearest, shield.h's refine() decides it exactly from the
coefficients split into four binary64 parts (split), and only when that fails too does the
decision run on the Python reference path.
"""
import hashlib
import json
import math
import os
from pathlib import Path
from fastq import Q

HERE = Path(__file__).resolve().parent
U = Q(1, 2**53)


# The constant helpers of clarity/native_step/generate.py, the same definitions (kept here so this
# path does not import the Case B package).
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


def gamma(k):
    """Higham's gamma_k = k u/(1 - k u), u = 2^-53, rounded upward."""
    return upper(k*U/(1-k*U)) if k else 0.0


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
# The emulation of the Python reference's Arb enclosures (Arb at 256 bits: sqrt for the tanks, exp for
# the reactor's rate constant): each endpoint Python uses is taken within ARB_REL (relative) of the
# true value. This is used only to reproduce the reference's doubles; the native box's soundness
# does not rest on it (shield.h, the double-double section).
ARB_REL = 2.0**-200
# Return codes of decide(), in this order after 0 (decided) and 1 (FALLBACK: the Python reference
# path decides). The Python owner raises the reference path's exception with its message.
CODES = ('FALLBACK', 'E_NOACTION', 'E_DOMAIN', 'E_EMPTYLOOKUP', 'E_EMPTY', 'E_BRIDGE', 'E_NORECOVERY', 'E_SLEW', 'E_PICARD',
         'E_INCONSISTENT')


def split(q, parts=4):
    """(c, d2, d4): c the doubles c1..c4, each the nearest double of what the earlier ones leave of q;
    d2 >= |q - c1 - c2| and d4 >= |q - c1 - c2 - c3 - c4| (rounded upward)."""
    q = Q(q); c = []; rest = q
    for _ in range(parts):
        x = rn(rest); c.append(x); rest -= Q(x)
    return tuple(c), upper(abs(q-Q(c[0])-Q(c[1]))), upper(abs(rest))


def bracket(q):
    """(down(q), up(q)): x > q iff x > down(q); x < q iff x < up(q), for every double x."""
    return down(Q(q)), upper(Q(q))


class Form(dict):
    """An exact linear form: variable -> rational coefficient."""
    def __add__(self, other):
        out = Form(self)
        for k, v in other.items():
            out[k] = out.get(k, Q(0))+v
        return out

    def __sub__(self, other):
        return self+other*Q(-1)

    def __mul__(self, c):
        c = Q(c); return Form({k: v*c for k, v in self.items()})
    __rmul__ = __mul__


def var(name, j=None):
    return Form({(name, j): Q(1)})


ONE = var('1')


def affine_box(sensors, order=None, measured=False):
    """The exact coefficient tables of the affine box (module docstring) for SensorBox `sensors`;
    order: the plant state keys of the box, in the shield's order (default: all); measured: the box
    of the states the readings measure (SensorBox.measured), not carried over the hold."""
    from clarity.verification.ekf_radius import reading_error
    keys = sensors.keys; n = len(keys)
    order = list(keys) if order is None else list(order)
    idx = [keys.index(k) for k in order]
    reads = {}
    for key, state, step, scale in sensors.reads:
        j = keys.index(state)
        if j in reads:
            raise Unsupported('a plant state read twice (intersection of reads)')
        reads[j] = (key, Q(step), Q(scale))
    lo, hi, M = {}, {}, {}
    for j, (key, s, scale) in reads.items():
        if scale == 0:
            raise Unsupported('zero reading scale')
        a0 = reading_error(s, 0); a1 = reading_error(s, 1)-a0
        if reading_error(s, 2) != a0+2*a1 or a1 < 0:
            raise ValueError('reading error bound is not affine in the magnitude')
        c0, c1 = a0+a1*(s+1), a1
        if scale != 1:
            c0 += 4*U*(s+1); c1 += 4*U
        v = var('y', j)*scale; av = var('a', j)*abs(scale)       # |v| = |scale| |y|
        half = ONE*c0+av*c1
        lo[j], hi[j], M[j] = v-half, v+half, av+half
    if sensors.delay == 0 or measured:
        outs = [f for i in idx for f in (lo[i], hi[i])]
        W = None
    else:
        if hasattr(sensors, 'tanks'):
            raise Unsupported('not an affine hold')
        Phi, Psi, tPhi, tPsi = sensors.Phi, sensors.Psi, sensors.tPhi, sensors.tPsi
        w = [var('W', j) for j in range(n)]; aw = [var('A', j) for j in range(n)]
        outs = []
        sumM = Form(); sumW = Form()
        for j in range(n):
            sumM = sumM+M[j]; sumW = sumW+aw[j]
        for i in idx:
            base = Form()
            for j in range(n):
                base = base+w[j]*Psi[i][j]
            low, high = Form(base), Form(base)
            size = Form()
            for j in range(n):
                p = Psi[i][j]; f = Phi[i][j]
                low = low+(lo[j] if f >= 0 else hi[j])*f; high = high+(hi[j] if f >= 0 else lo[j])*f
                size = size+M[j]*abs(f)+aw[j]*abs(p)
            m = sumM*tPhi+sumW*tPsi+(size+ONE)*sensors.margin
            outs += [low-m, high+m]
        W = [(sensors.B[j], sensors.offset[j]) for j in range(n)]
    # sigma patterns: bit j set when sigma_j = -1 (only for states whose w_j can change sign)
    modes, taus, bsign = [], [], []
    for j in range(n):
        if W is None:
            modes.append(0); taus.append(0.0); bsign.append(1); continue
        b, o = W[j]
        if b == 0:
            modes.append(0 if o >= 0 else 1); taus.append(0.0); bsign.append(1)
        else:
            tau = -o/b
            if not math.isfinite(float(tau)): raise Unsupported('sign threshold overflows binary64')
            modes.append(2); taus.append(down(tau)); bsign.append(1 if b > 0 else -1)
            if Q(taus[-1]) == tau: modes[-1] = 3     # the threshold is a double
    variables = [('y', j) for j in range(n)]+[('a', j) for j in range(n)]+[('u', None), ('1', None)]
    patterns = []
    for bits in range(2**n if W is not None else 1):
        sig = [(-1 if bits >> j & 1 else 1) for j in range(n)]
        if W is not None and any((modes[j] == 0 and sig[j] < 0) or (modes[j] == 1 and sig[j] > 0) for j in range(n)):
            patterns.append(None); continue
        rows = []
        for f in outs:
            g = Form()
            for (name, j), c in f.items():
                if name == 'W':
                    b, o = W[j]; g = g+var('u')*(c*b)+ONE*(c*o)
                elif name == 'A':
                    b, o = W[j]; g = g+var('u')*(c*b*sig[j])+ONE*(c*o*sig[j])
                else:
                    g = g+Form({(name, j): c})
            rows.append([split(g.get(v, Q(0))) for v in variables])
        patterns.append(rows)
    filler = [[((0.0,)*4, 0.0, 0.0)]*len(variables) for _ in outs]
    patterns = [p if p is not None else filler for p in patterns]
    keys_read = [reads[j][0] for j in range(n)]
    return dict(n=n, nout=len(outs), npat=len(patterns), nv=len(variables), patterns=patterns,
                modes=modes, taus=taus, bsign=bsign, read_keys=keys_read, order=order)


def _box_source(b):
    lines = [f'constexpr int NREAD={b["n"]},NOUT={b["nout"]},NPAT={b["npat"]},NV={b["nv"]};',
             array('KC', [[[list(c) for c, _, _ in row] for row in p] for p in b['patterns']]),
             array('KD2', [[[d for _, d, _ in row] for row in p] for p in b['patterns']]),
             array('KD4', [[[d for _, _, d in row] for row in p] for p in b['patterns']]),
             array('SMODE', b['modes'], 'int'), array('TAU', b['taus']), array('BSIGN', b['bsign'], 'int')]
    return lines


def generate(kind, **records):
    """The generated C++ source of one model's base-pipeline shield, and its description."""
    lines = ['// Generated by clarity/native_shield/generate.py from the SysML records; a build product.',
             '#include <cstdint>',
             'enum{'+','.join(f'{name}={i+1}' for i, name in enumerate(CODES))+'};',
             array('GAMMA', [gamma(k) for k in range(64)])]
    meta = dict(kind=kind)
    if kind in ('pendulum', 'motor', 'device'):
        b = affine_box(records['sensors'], records.get('order'))
        lines += _box_source(b); meta.update(read_keys=b['read_keys'], n=b['n'], nout=b['nout'])
        lines.append('#define SHIELD_AFFINE 1')
    if kind == 'pendulum':
        lines += [f'static const double VOLT={literal(records["voltage"])};', '#define SHIELD_PENDULUM 1']
    elif kind == 'motor':
        budget, limit = Q(records['budget']), Q(records['limit'])
        bh = rn(budget); g = budget-Q(bh)
        lines += [f'static const double VMOTOR={literal(records["V"])},BETA={literal(bh)},GUP={literal(upper(abs(g)))};',
                  f'static const double NEGG_DOWN={literal(down(-g))},NEGG_UP={literal(upper(-g))},POSG_DOWN={literal(down(g))},POSG_UP={literal(upper(g))};',
                  f'static const double NEGLIM_DOWN={literal(down(-limit))},LIM_UP={literal(upper(limit))};',
                  '#define SHIELD_MOTOR 1']
    elif kind == 'device':
        lines.append('#define SHIELD_DEVICE 1')
    elif kind == 'tanks':
        b = affine_box(records['sensors'], measured=True)
        lines += _box_source(b); meta.update(read_keys=b['read_keys'], n=b['n'], nout=b['nout'])
        lines += ['#define SHIELD_AFFINE 1', '#define SHIELD_DD 1', '#define SHIELD_TANKS 1', 'struct D{double h,l,e;};',
                  f'static const double ARB_REL={literal(ARB_REL)};']
        T = records['plant']
        from clarity.design import margins
        width = Q(margins(records['sensors'].model)['picard_minimum_width'])   # Rounding-margins.json
        if T.h <= 0: raise Unsupported('hold must be positive')
        def dd(name, q):
            c, _, d4 = split(q, 2)
            return f'static const D {name}={{{literal(c[0])},{literal(c[1])},{literal(d4)}}};'
        for name, iv in (('PA', T.a), ('PB1', T.b1), ('PC', T.c), ('PB2', T.b2)):
            lines += [dd(name+'_LO', iv[0]), dd(name+'_HI', iv[1])]
        lines += [dd('HOLD', T.h), dd('MARGIN', records['sensors'].margin), dd('WMIN', width)]
    elif kind == 'reactor':
        from .reactor import source_lines
        more, extra = source_lines(**records); lines += more; meta.update(extra)
    else:
        raise Unsupported('unknown shield kind '+kind)
    lines += ['#include "shield.h"', '']
    return '\n'.join(lines), meta


def build(source):
    """The library of a generated source: built with NATIVE_FLAGS into a fresh folder, then moved
    into build/<hash>/; the stamp records the sources, flags and compiler."""
    import subprocess, shutil, tempfile
    from clarity.taylor_lookup.common import NATIVE_FLAGS, build_lock
    headers = {p.name: p.read_text() for p in sorted(HERE.glob('*.h'))}
    compiler = subprocess.run(['g++', '--version'], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    want = dict(source=hashlib.sha256(source.encode()).hexdigest(), headers={k: hashlib.sha256(v.encode()).hexdigest() for k, v in headers.items()},
                flags=list(NATIVE_FLAGS), compiler=compiler)
    key = hashlib.sha256(json.dumps(want, sort_keys=True).encode()).hexdigest()[:24]
    folder = HERE/'build'/key; target = folder/'libshield.so'; stamp = folder/'stamp.json'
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
        work = Path(tempfile.mkdtemp(prefix='.shield-', dir=HERE/'build'))
        try:
            (work/'shield.cpp').write_text(source)
            for name, text in headers.items(): (work/name).write_text(text)
            run = subprocess.run(['g++', *NATIVE_FLAGS, 'shield.cpp', '-o', 'libshield.so'], cwd=work, capture_output=True, text=True)
            if run.returncode: raise RuntimeError('native shield build failed: '+run.stderr[-2000:])
            (work/'stamp.json').write_text(json.dumps(dict(want=want, sha256=hashlib.sha256((work/'libshield.so').read_bytes()).hexdigest()), indent=1))
            if built(): return target          # a concurrent build finished first
            if folder.exists(): shutil.rmtree(folder, ignore_errors=True)   # an invalid build (checked under the lock)
            try:
                os.replace(work, folder)
            except OSError:
                if not built(): raise
        finally:
            if work.exists(): shutil.rmtree(work, ignore_errors=True)
    return target
