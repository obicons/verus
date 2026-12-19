"""The fixed-gain EKF of the sensor-attack runtime for a plant whose #ContinuousHold rates are
not affine (the coupled tanks, the exothermic reactor), generated from the SysML model and the
design file.

From the SysML (clarity.uniform_model): the plant states and its input, the rate equations as
exact forms, the hold, and the sensor readings: each reading field the sensor step assigns as
quantize(plant state, step), off by at most step/2, or as a calibration-offset reading
quantize(x + a + c (x - reference), step) with the offset a and slope c #ScenarioInputs bounded by the
#ScenarioConstraint (sensor_offsets), off by at most max|a| + max|c| |x - reference| + step/2 (plus the
binary64 rounding of quantize and of its argument, offset_rounding). From the design file
(case_b.ekf, case_b.cusum): the number of prediction pieces, the measurement variance divisor,
the process noise (per-state standard deviations, or a multiple of the measurement noise), the
tracked value whose steady state sets the linearization, and the CUSUM threshold and drift
margin.

Prediction: `pieces` first-order (Euler) pieces of the SysML rates, in binary64, under the held
input (a square-root argument of the estimate clamped at 0). Design: the stationary filter gain of the prediction map linearized at the steady state of
the linearization value; measurement noise R = p^2/divisor per reading (p = step/2). The CUSUM
drift is not set here: the radius stage computes it (ekf_radius.py: drift_margin x a proven
bound on every honest score of this filter) and writes it to the radius file."""
import math
from fractions import Fraction
from functools import lru_cache

import numpy as np

from clarity.paths import ROOT
import sys
for _p in (ROOT/'sysml-models', ROOT/'rl', ROOT/'tools/dstl/src'):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))


def quantize(x, step):
    """The SysML quantize (sysml-models/simulator.py): x rounded to the nearest multiple of step."""
    return step*math.floor(x/step+0.5)


def float_form(form):
    """A form with binary64 coefficients, in a fixed term order (the runtime's evaluation order)."""
    return tuple((m, float(c)) for m, c in sorted(dict(form).items(), key=repr))


def evaluate(form, values):
    total = 0.0
    for monomial, c in form:
        term = c
        for atom, k in monomial:
            if atom[0] == 'var':
                v = values[atom[1]]
            elif atom[0] == 'const':
                v = math.pi
            else:
                arg = evaluate(float_form(atom[2]), values)
                v = math.exp(arg) if atom[1] == 'exp' else math.sqrt(max(arg, 0.0))   # the estimate's root clamped at 0
            term *= v**k if k != 1 else v
        total += term
    return total


@lru_cache(None)
def sensor_readings(model):
    """[(reading field, plant state key, quantization step as an exact rational)], in the order of
    the reading item the controller accepts (clarity.uniform_model.readings)."""
    from clarity.uniform_model import load, model_path
    from sysml_parser import CallExpr, RefExpr
    from clarity.uniform_model import readings
    u = load(model)   # a model name or a SysML file path
    fields = readings(model)
    steps = {sa.target_key: sa for sa in u.parser.step_actions}
    by_name = {}
    for key, sa in steps.items():
        by_name.setdefault(key.split('::')[-1], []).append(sa)
    out = []
    for field in fields:
        # the reading item's field is assigned from a sensor attribute, which is assigned a quantize
        item = [sa for sa in by_name.get(field, []) if '::reading::' in sa.target_key]
        local = item[0].expression.path[-1] if item and isinstance(item[0].expression, RefExpr) else field
        quant = [sa for sa in by_name.get(local, []) if '::reading::' not in sa.target_key and isinstance(sa.expression, CallExpr)
                 and sa.expression.name == 'quantize']
        if len(quant) != 1:
            raise ValueError(f'{model}: reading {field} is not one quantize(plant state, step) assignment')
        call = quant[0].expression; source = call.args[0]
        if isinstance(source, RefExpr):
            state = [k for k in u.state_keys if k.split('::')[-1] == source.path[-1]]
        else:   # a calibration-offset reading (sensor_offsets)
            state = [_offset_form(u, quant[0], model, field)[0]]
        step = u.form(call.args[1], quant[0].context, set())
        if len(state) != 1 or set(step) - {()}:
            raise ValueError(f'{model}: reading {field}: state {state}, step not constant')
        out.append((field, state[0], Fraction(step.get((), 0))))
    return tuple(out)


def offset_rounding(X):
    """A bound on the binary64 rounding of the argument x + a + c (x - reference) of a calibration-offset
    reading, |x| <= X, |a| <= 1, |c (x - reference)| <= 1: four operations, each within the unit roundoff
    u = 2^-53 of its result, every intermediate result at most X + 2 in magnitude."""
    return Fraction(8, 2**53)*(Fraction(X)+2)


def _offset_form(u, sa, model, field):
    """(plant state key, offset key, slope key, reference) of quantize(x + a + c (x - reference), step)."""
    f = u.form(sa.expression.args[0], sa.context, set(u.engine.state))
    terms = {tuple((u.origin(k), n) for (kind, k), n in m): c for m, c in f.items()}
    states = [k for k in u.state_keys if ((k, 1),) in terms and terms[((k, 1),)] == 1]
    if len(states) != 1:
        raise ValueError(f'{model}: reading {field}: no unit plant-state term')
    x = states[0]; rest = {m: c for m, c in terms.items() if m != ((x, 1),)}
    a = [m[0][0] for m, c in rest.items() if len(m) == 1 and m[0][1] == 1 and c == 1]
    cs = [next(k for k, _ in m if k != x) for m, c in rest.items() if len(m) == 2 and ((x, 1) in m) and c == 1]
    if len(a) != 1 or len(cs) != 1 or len(rest) != 3 or ((cs[0], 1),) not in rest:
        raise ValueError(f'{model}: reading {field} is not quantize(x + a + c (x - reference), step)')
    return x, a[0], cs[0], -rest[((cs[0], 1),)]


def sensor_offsets(model):
    """Per reading (sensor_readings' order): None for quantize(plant state, step), or for a calibration-offset
    reading quantize(x + a + c (x - reference), step): dict(offset, slope keys, reference, and their
    #ScenarioConstraint bounds as exact rationals)."""
    from clarity.uniform_model import load, model_path, readings
    from sysml_parser import CallExpr, RefExpr
    from env import _extract_scenario_bounds
    u = load(model); bounds = _extract_scenario_bounds(u.parser)   # a model name or a SysML file path
    by_name = {}
    for sa in u.parser.step_actions:
        by_name.setdefault(sa.target_key.split('::')[-1], []).append(sa)
    out = []
    for field in readings(model):
        item = [sa for sa in by_name.get(field, []) if '::reading::' in sa.target_key]
        local = item[0].expression.path[-1] if item and isinstance(item[0].expression, RefExpr) else field
        quant = [sa for sa in by_name.get(local, []) if '::reading::' not in sa.target_key and isinstance(sa.expression, CallExpr)
                 and sa.expression.name == 'quantize']
        if isinstance(quant[0].expression.args[0], RefExpr):
            out.append(None); continue
        x, a, c, ref = _offset_form(u, quant[0], model, field)
        lim = lambda k: (Fraction(str(bounds[k]['lower'])), Fraction(str(bounds[k]['upper'])))
        out.append(dict(state=x, offset=a, slope=c, reference=Fraction(ref), offset_bounds=lim(a), slope_bounds=lim(c)))
    return tuple(out)


class EKFModel:
    def __init__(self, model):
        from clarity.uniform_model import load, model_path
        from clarity.design import load as design
        self.model = model
        u = self.u = load(model_path(model))
        self.keys = list(u.state_keys); self.input = u.input_key; self.n = len(self.keys)
        self.exact_forms = [dict(f) for f in u.hold_forms()]
        self.forms = [float_form(f) for f in self.exact_forms]
        self.h_exact = u.value('plant::stepDurationSeconds', exact_value=True); self.h = float(self.h_exact)
        d = design(model)['case_b']; self.settings = d['ekf']; self.cusum = d['cusum']
        self.pieces = int(self.settings['prediction_pieces']); self.hp = self.h/self.pieces
        r = sensor_readings(model)
        self.fields = [f for f, _, _ in r]; self.m = len(r)
        self.H = np.zeros((self.m, self.n))
        for j, (_, key, _) in enumerate(r):
            self.H[j, self.keys.index(key)] = 1.0
        self.steps = [float(s) for _, _, s in r]; self.steps_exact = [s for _, _, s in r]
        self.offsets = sensor_offsets(model)
        self.scenario = {o[k]: float(u.engine.state[o[k]]) for o in self.offsets if o for k in ('offset', 'slope')}
        from clarity.initialization.sysml_teacher import facts as _facts
        _hb = _facts(model)['hold_bounds']
        def _largest(j, s):   # half the step, plus the calibration offset's largest deviation over the hold bounds
            o = self.offsets[j]
            if not o: return s/2
            lo, hi = (float(v) for v in _hb[o['state']])
            am = max(abs(float(v)) for v in o['offset_bounds']); cm = max(abs(float(v)) for v in o['slope_bounds'])
            return s/2+am+cm*max(abs(lo-float(o['reference'])), abs(hi-float(o['reference'])))
        self.p = np.array([_largest(j, s) for j, s in enumerate(self.steps)])          # the largest reading error
        from clarity.initialization.sysml_teacher import derivative
        self.jforms = [[float_form(derivative(f, k)) for k in self.keys] for f in self.exact_forms]
        self.threshold = float(self.cusum['threshold'])

    # -- the runtime arithmetic ------------------------------------------------------------
    def values(self, x, u):
        v = dict(zip(self.keys, map(float, x))); v[self.input] = float(u); return v

    def rates(self, x, u):
        v = self.values(x, u); return np.array([evaluate(f, v) for f in self.forms])

    def jacobian(self, x, u):
        v = self.values(x, u); return np.array([[evaluate(f, v) for f in row] for row in self.jforms])

    def predict(self, x, u):
        x = np.array(x, float)
        for _ in range(self.pieces):
            x = x+self.hp*self.rates(x, u)
        return x

    def reading(self, x):
        out = []
        for j, ((_, k, _), s) in enumerate(zip(sensor_readings(self.model), self.steps)):
            v = float(x[self.keys.index(k)]); o = self.offsets[j]
            if o: v = v+self.scenario[o['offset']]+self.scenario[o['slope']]*(v-float(o['reference']))
            out.append(quantize(v, s))
        return np.array(out)

    def prediction_slope(self, x, u):
        a = np.eye(self.n)
        for _ in range(self.pieces):
            a = (np.eye(self.n)+self.hp*self.jacobian(x, u))@a
            x = x+self.hp*self.rates(x, u)
        return a

    # -- the design ------------------------------------------------------------------------
    def steady(self, value):
        """The steady state (state, input) with the tracked state at value: the teacher's steady
        state (clarity/initialization/sysml_teacher.py) and the input holding it."""
        from clarity.initialization.sysml_teacher import Teacher
        t = Teacher(self.model); x = t.steady(value)
        return np.array(x), t.input_for(x, 0.0) if t.law != 'state-feedback' else 0.0

    def target_range(self):
        """The #ScenarioInput target the tracked state follows, and its #ScenarioConstraint range."""
        from clarity.initialization.sysml_teacher import facts
        from clarity.prepared_devices.models import start_groups
        name = facts(self.model)['target'].split('.')[-1]
        groups = start_groups(self.u.path, ['controller::'+name])
        if not groups or len(groups) != 1:
            raise ValueError(f'{self.model}: expected one #ScenarioConstraint range of {name}')
        (lo, hi), = groups[0]
        return float(lo), float(hi)

    def tracked_value(self, spec):
        """A linearization or drift value: a number, or 'target-midpoint' (the middle of the SysML
        target range; for a fixed target, the target)."""
        if not isinstance(spec, str):
            return float(spec)
        if spec != 'target-midpoint':
            raise ValueError('unknown tracked value: '+spec)
        lo, hi = self.target_range()
        return (lo+hi)/2

    def design(self):
        """(K, S^-1): the stationary gain and the inverse residual covariance of the filter."""
        import scipy.linalg as sl
        s = self.settings
        x0, u0 = self.steady(self.tracked_value(s['linearization']))
        a = self.prediction_slope(x0, u0)
        R = np.diag(self.p**2/s['measurement_variance_divisor'])
        if 'process_noise_std' in s:
            Q = np.diag(np.array(s['process_noise_std'], float)**2)
        else:
            Q = float(s['process_noise_scale'])*(self.H.T@R@self.H)
        P = sl.solve_discrete_are(a.T, self.H.T, Q, R); S = self.H@P@self.H.T+R
        Sinv = np.linalg.inv(S); K = P@self.H.T@Sinv
        return K, Sinv
