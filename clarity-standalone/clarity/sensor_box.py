"""The base pipeline's shield's state box (the shield of training and evaluation) from the SysML sensor
readings, for the models whose base-pipeline shield takes a state box (pendulum, motor, buck, tanks; the reactor adds its invariant band,
clarity/cstr/invariant_band.py).

Readings (from the SysML sensor step): every reading attribute assigned quantize(x, step), or
quantize(x, step)/scale, of a plant state x. The reading y then measures x within step/2 plus the
binary64 rounding of quantize (clarity.verification.ekf_radius.reading_error) and, for a scaled
reading, of the division and of the training code's multiplication back by the scale. Every plant
state must be read by some sensor; a state read twice takes the intersection.

Timing (clarity.verification.linear_spec.measurement_delay, from the SysML execution order): when the
readings measure the state one hold before the state the command is held from, the box is carried
over that hold with the input executed over it: for an affine plant by its exact held-input map
(clarity.continuous_hold: Phi = e^(Ah), Psi = int_0^h e^(As) ds, entrywise tail bounds), for the
coupled tanks by Picard enclosures (clarity.prepared_devices.tanks_plant.TanksPlant). The simulator
advances the hold in binary64 (the affine map) or by RK4 (the tanks), not exactly; the carried box is
widened by a margin for that (the design file's sensor_box.simulator_margin: relative for the affine
map, absolute for RK4), which is not proven here."""
from fractions import Fraction
import math

from fastq import Q

U = Q(1, 2**53)


def _readings(u):
    """[(reading attribute key, plant state key, step, scale)] of the SysML sensor step."""
    from sysml_parser import CallExpr, BinaryExpr, RefExpr
    out = []
    for sa in u.parser.step_actions:
        if '::reading::' in sa.target_key:
            continue
        e, scale = sa.expression, Fraction(1)
        if isinstance(e, BinaryExpr) and e.op == '/' and isinstance(e.left, CallExpr) and e.left.name == 'quantize':
            d = u.form(e.right, sa.context, set())
            if set(d) - {()} or not d.get((), 0):
                raise ValueError(f'{sa.target_key}: the reading divides by a non-constant')
            scale = Fraction(d[()]); e = e.left
        if not (isinstance(e, CallExpr) and e.name == 'quantize'):
            continue
        if not isinstance(e.args[0], RefExpr):
            raise ValueError(f'{sa.target_key}: quantize of an expression (calibration offsets: the reactor band)')
        state = u.ref_key(e.args[0].path, sa.context)
        step = u.form(e.args[1], sa.context, set())
        if state not in u.state_keys or set(step) - {()}:
            raise ValueError(f'{sa.target_key}: not quantize(plant state, constant step)')
        out.append((sa.target_key, state, Fraction(step[()]), scale))
    return out


class SensorBox:
    def __init__(self, model):
        from clarity.uniform_model import load, model_path
        from clarity.verification.linear_spec import measurement_delay
        self.model = model; self.u = u = load(model_path(model)); self.keys = list(u.state_keys)
        # the widening for the simulator's own arithmetic (design file, section sensor_box)
        from clarity.design import load as design, margins
        self.margin = Q(margins(model)['sensor_box_margin'])   # Rounding-margins.json
        self.reads = _readings(u)
        missing = set(self.keys)-{s for _, s, _, _ in self.reads}
        if missing:
            raise ValueError(f'{model}: plant states no sensor reads: {sorted(missing)}')
        self.delay = measurement_delay(u)
        if self.delay not in (0, 1):
            raise ValueError(f'{model}: measurement delay {self.delay} holds')
        self.h = Q(repr(u.dt))
        # Per read, the constants of its error bound, once: reading_error(step, X) is affine in X, so
        # half = c0 + c1 |v| for X = |v| + step + 1 (plus 4u X for a scaled reading), the same rationals.
        from clarity.verification.ekf_radius import reading_error
        self._reads = []
        for key, state, step, scale in self.reads:
            s = Q(step); a0 = reading_error(s, 0); a1 = reading_error(s, 1)-a0
            if reading_error(s, 2) != a0+2*a1:
                raise ValueError('reading error bound is not affine in the magnitude')
            c0, c1 = a0+a1*(s+1), a1
            if scale != 1:
                c0 += 4*U*(s+1); c1 += 4*U
            self._reads.append((key, self.keys.index(state), Q(scale), c0, c1))
        if self.delay:
            from clarity.methods import estimator, recovery
            if estimator(model) == 'ekf':
                # nonlinear rates: the concave method's plant carries the box (Picard enclosure)
                if recovery(model) != 'concave':
                    raise ValueError(f'{model}: delayed readings with nonlinear rates need the concave method\'s plant')
                from clarity.prepared_devices.tanks_plant import TanksPlant
                self.tanks = TanksPlant()
            else:
                from clarity.continuous_hold import held_input_matrices
                offset, A, B = u.affine_hold()
                self.Phi, self.Psi, self.tPhi, self.tPsi = held_input_matrices(A, self.h)
                self.offset = tuple(Q(v) for v in offset); self.B = tuple(Q(v) for v in B)

    def measured(self, value):
        """The box (per plant state, exact (lo, hi)) of the states the readings allow; value(key) is a
        reading attribute's value."""
        box = [None]*len(self.keys)
        for key, j, scale, c0, c1 in self._reads:
            v = Q.from_float(float(value(key)))*scale
            half = c0+c1*abs(v)
            lo, hi = v-half, v+half
            if box[j] is not None:
                lo, hi = max(lo, box[j][0]), min(hi, box[j][1])
            if lo > hi:
                raise ValueError('inconsistent sensor readings')
            box[j] = (lo, hi)
        return box

    def carry(self, box, executed):
        """A box holding the state one hold later from any state of box, the input executed held."""
        u = Q.from_float(float(executed))
        if hasattr(self, 'tanks'):
            T = self.tanks
            from clarity.enclosure import hold   # the hold split until every sub-step closes
            from clarity.prepared_devices.tanks_plant import WIDTH
            start = hold(tuple(box), lambda X: T.f_box(X[0], X[1], (u, u)), T.h, WIDTH, T.positive, end=True)
            return [(a-self.margin, b+self.margin) for a, b in start]
        n = len(self.keys); M = [max(abs(a), abs(b)) for a, b in box]
        w = [self.B[i]*u+self.offset[i] for i in range(n)]
        out = []
        for i in range(n):
            lo = hi = sum(self.Psi[i][j]*w[j] for j in range(n))
            for j in range(n):
                p = self.Phi[i][j]; a, b = p*box[j][0], p*box[j][1]; lo += min(a, b); hi += max(a, b)
            size = sum(abs(self.Phi[i][j])*M[j] for j in range(n))+sum(abs(self.Psi[i][j])*abs(w[j]) for j in range(n))
            m = self.tPhi*sum(M)+self.tPsi*sum(abs(x) for x in w)+self.margin*(size+1)
            out.append((lo-m, hi+m))
        return out

    def box(self, value, executed):
        """The box of the state the command is held from: the readings' box, carried over one hold with the
        executed input when the readings lag by one."""
        b = self.measured(value)
        return self.carry(b, executed) if self.delay else b


def outward(box, keys=None, order=None):
    """Binary64 (lo0, hi0, lo1, hi1, ...) of an exact box, rounded outward; order: the state keys to keep."""
    idx = range(len(box)) if order is None else [keys.index(k) for k in order]
    out = []
    for i in idx:
        out += [math.nextafter(float(box[i][0]), -math.inf), math.nextafter(float(box[i][1]), math.inf)]
    return tuple(out)
