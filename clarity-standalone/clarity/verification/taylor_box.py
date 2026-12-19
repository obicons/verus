"""Case B shield on the KF uncertainty box with the table shield.

The true state is only known to lie in the box: KF decision centre +- the
certified envelope radius. The admitted voltages are the table's interval over
the whole box (lookup.cpp box mode: every table cell the box touches, every
row evaluated at the corners of the part of the box in that cell). The table's
rows are the first-order Taylor safety rows (angle or current over the hold)
and the precomputed first-order Taylor recovery rows; each is affine in the
state (Taylor rows: plus rounding terms whose sign keeps them convex/concave),
so their corner values bound the whole box. A cell with no recovery interval
refuses. The executed voltage (after the SysML actuator) must lie in the
interval. The runtime uses it in place of linear_factory.SourceBoxSelector (the
CheckedSelector default) and of clarity/verification/conic_pendulum.ConicPendulumSelector."""
import math
from fastq import Q
from .linear_binding import ShieldBinding


class TaylorBoxSelector:
    def __init__(self, path, source, radius):
        self.binding = source if isinstance(source, ShieldBinding) else ShieldBinding(path, source)
        shield = self.binding.shield
        self.table = shield.prediction if self.binding.kind in ('recovery', 'table') else shield.taylor.prepared
        self.radius = tuple(map(float, radius))
        self.V = float(self.binding.input_bound)
        self.calls = self.refusals = 0
        self.statistics = dict(table_box_lookups=0, refusals=0)

    def _box(self, center, radius):
        from clarity.pendulum.lipschitz_shield import downward, upward
        r = self.radius if radius is None else tuple(map(float, radius))
        if len(center) != len(self.binding.indices) or len(r) != len(center):
            raise ValueError('shield box dimension mismatch')
        box = []
        for c, rr in zip(center, r):
            box += [downward(Q.from_float(float(c))-Q.from_float(float(rr))), upward(Q.from_float(float(c))+Q.from_float(float(rr)))]
        return box

    def interval(self, center, radius=None):
        from clarity.taylor_lookup.lookup import NoPrediction
        self.statistics['table_box_lookups'] += 1
        try:
            lo, hi = self.table.interval(tuple(float(v) for v in center), state_box=self._box(center, radius))
        except (NoPrediction, ValueError) as exc:
            raise ValueError('table shield refuses the uncertainty box: '+str(exc)) from exc
        lo, hi = max(lo, -self.V), min(hi, self.V)
        if lo > hi: raise ValueError('table shield: empty interval for the uncertainty box')
        return lo, hi

    def select(self, proposal, center, radius=None):
        from .linear_actuator import execute_bound_actuator
        self.calls += 1
        if not math.isfinite(float(proposal)): raise ValueError('finite proposal required')
        try:
            lo, hi = self.interval(center, radius)
        except ValueError:
            self.refusals += 1; self.statistics['refusals'] += 1; raise
        command = self.binding.command(proposal, lo, hi)
        actual = float(execute_bound_actuator(self.binding.path, command, scalar=float)[0])
        if not lo <= actual <= hi:
            self.refusals += 1; self.statistics['refusals'] += 1
            raise ValueError('executed voltage outside the table interval')
        return command

    def facts(self, center, actual, radius=None):
        actuator = abs(Q.from_float(float(actual))) <= self.binding.input_bound
        try:
            lo, hi = self.interval(center, radius)
        except ValueError:
            return False, bool(actuator), False
        ok = lo <= float(actual) <= hi
        return bool(ok and actuator), bool(actuator), bool(ok)

    def numerical_endpoint_ok(self, center, radius, actual):
        return self.facts(center, actual, radius)[0]


def taylor_selector_factory(bundle, model):
    from .kf_checked_runtime import CheckedSelector
    return CheckedSelector(bundle, model, linear_selector=TaylorBoxSelector)
