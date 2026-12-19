"""Taylor current enclosure plus held-input endpoint current/recovery constraints."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import math
import numpy as np
from clarity.dc_motor.taylor import TaylorCurrentPredictor


class NoSafeAction(RuntimeError):
    pass


def _interval(x, r):
    return (x-r, x+r)


def _mul(a, b):
    p = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    return (min(p), max(p))


def _add(*terms):
    return (sum(t[0] for t in terms), sum(t[1] for t in terms))


def _div(a, b):
    if b[0] <= 0 <= b[1]: raise ValueError('interval division by an interval containing zero')
    return _mul(a, (1/b[1], 1/b[0]))


def recovery_bounds(model):
    """The recovery region x0 + c x1 within +-z (the shield's own certificate), exactly, from the
    SysML rates x' = A x + B v (model.Aq, model.Bq), the supply V and the current limit I: c makes
    the rate of x0 + c x1 free of x1 (A01 + c A11 = 0); that rate is then k x0 + g v with
    k = A00 + c A10 < 0, whose level at the supply is |g/k| V, and z = |g/k| V - c I."""
    A, B = model.Aq, model.Bq
    V, I = model.exact_supply.voltage, model.exact_parameters.limit
    if A[1][1] == 0: raise ValueError('the second state has no self term in the SysML rates')
    c = -A[0][1]/A[1][1]; k = A[0][0]+c*A[1][0]; g = B[0]+c*B[1]
    if k >= 0: raise ValueError('the recovery combination does not decay')
    return c, abs(g/k)*V-c*I


def endpoint_accepted(model, endpoint, volts):
    """The shield's endpoint gate in binary64: the voltage within the supply,
    the endpoint current within its limit and inside the recovery region."""
    c, z = map(float, recovery_bounds(model))
    w, i = float(endpoint[0]), float(endpoint[1])
    momentum = w + c*i
    V, I = model.supply.voltage, model.parameters.limit
    return (volts >= -V and volts <= V and i >= -I and i <= I and
            momentum >= -z and momentum <= z)


class MotorShield:
    def __init__(self, model):
        self.model = model
        m = model
        self.cq, self.zq = recovery_bounds(m)
        self.c, self.z = float(self.cq), float(self.zq)
        self.Iq, self.Vq = m.exact_parameters.limit, m.exact_supply.voltage
        # Intervals enclosing the true held-input map (exact ODE solution).
        M = [[_interval(m.Mq[r][s], m.Mq_bound) for s in range(2)] for r in range(2)]
        G = [_interval(m.Gq[r], m.Gq_bound) for r in range(2)]
        c, one = (self.cq, self.cq), (Q(1), Q(1))
        # Held fallback v = a*omega + b*current that keeps omega + c*current
        # exactly constant over the hold.
        den = _add(G[0], _mul(c, G[1]))
        a = _div(_add(one, _mul((-1, -1), M[0][0]), _mul((-c[0], -c[1]), M[1][0])), den)
        b = _div(_add(c, _mul((-1, -1), M[0][1]), _mul((-c[0], -c[1]), M[1][1])), den)
        # Endpoint current under the fallback: kw*omega + ki*current.
        kw, ki = _add(M[1][0], _mul(G[1], a)), _add(M[1][1], _mul(G[1], b))
        W = self.zq+self.cq*self.Iq
        vertices = [(s2*self.zq-self.cq*s1*self.Iq, s1*self.Iq) for s1 in (-1, 1) for s2 in (-1, 1)]
        volts = [_add(_mul(a, (w, w)), _mul(b, (i, i))) for w, i in vertices]
        conditions = {
            'positive_voltage_direction': G[1][0] > 0,
            'positive_recovery_weight': self.cq > 0,
            'nonempty_region_covering_targets': self.zq > max(abs(m.exact_reference.low),
                abs(m.exact_reference.high))*m.exact_parameters.speed_scale,
            'fallback_preserves_momentum': den[0] > 0,
            'current_contracts_under_fallback': (ki[0] >= 0 and
                max(abs(kw[0]), abs(kw[1]))*W+ki[1]*self.Iq <= self.Iq),
            'fallback_voltage_available': all(-self.Vq <= v[0] and v[1] <= self.Vq for v in volts),
        }
        if not all(conditions.values()): raise ValueError(f'recovery certificate failed: {conditions}')
        self.fa, self.fb = float((a[0]+a[1])/2), float((b[0]+b[1])/2)
        # The same backup for the rational map itself, which it keeps exactly
        # on the momentum level set; used by packages that state guards on Mq.
        rational_den = m.Gq[0]+self.cq*m.Gq[1]
        self.faq = (1-m.Mq[0][0]-self.cq*m.Mq[1][0])/rational_den
        self.fbq = (self.cq-m.Mq[0][1]-self.cq*m.Mq[1][1])/rational_den
        self.taylor = TaylorCurrentPredictor(model)
        self.certificate = {'checked': True, 'arithmetic': 'exact rational intervals',
            'scope': 'real-valued exact held-input step of the continuous ODE', 'conditions': conditions,
            'current_to_speed': str(self.cq), 'momentum_limit': str(self.zq),
            'fallback': f'v = {self.fa!r}*omega + {self.fb!r}*current, held over the interval',
            'fallback_current_contraction': [float(ki[0]), float(ki[1])], 'model_sha256': m.source_hash,
            'taylor_current_enclosure': self.taylor.report}
        self.M = np.array(m.Mq, dtype=float); self.G = np.array(m.Gq, dtype=float)
        # Liveness margin for the Case B selection: the endpoint
        # constraints are tightened by (speed-plus-current, current) so that the
        # next uncertainty box still lies in the region; (0, 0) = unchanged. It
        # only narrows the admitted voltages; the region check is unchanged.
        self.endpoint_margin = (0.0, 0.0)

    def in_region(self, state):
        w, i = map(float, state)
        return math.isfinite(w+i) and abs(i) <= self.model.I and abs(w+self.c*i) <= self.z

    def interval(self, state):
        if not self.in_region(state): raise NoSafeAction('state outside certified DC motor recovery region')
        w, i = map(float, state)
        base_i = self.M[1,0]*w+self.M[1,1]*i
        slope_i = self.G[1]
        base_z = (self.M[0,0]+self.c*self.M[1,0])*w+(self.M[0,1]+self.c*self.M[1,1])*i
        slope_z = self.G[0]+self.c*self.G[1]
        margin_z, margin_i = self.endpoint_margin
        limit_i, limit_z = self.model.I-margin_i, self.z-margin_z
        lo = max(-self.model.V, (-limit_i-base_i)/slope_i, (-limit_z-base_z)/slope_z)
        hi = min(self.model.V, (limit_i-base_i)/slope_i, (limit_z-base_z)/slope_z)
        taylor_lo, taylor_hi = self.taylor.interval(state)
        lo, hi = max(lo, taylor_lo), min(hi, taylor_hi)
        if lo > hi: raise NoSafeAction('empty safe-voltage interval')
        return lo, hi

    def select(self, state, proposed_action):
        if not math.isfinite(float(proposed_action)): raise ValueError('nonfinite proposal')
        lo, hi = self.interval(state)
        # Inward rounding, followed by checking the actual binary64 source step.
        inset = min(1e-7, (hi-lo)/4)
        v = min(max(float(proposed_action)*self.model.V, lo+inset), hi-inset)
        for candidate in (v, (lo+hi)/2, self.fa*float(state[0])+self.fb*float(state[1])):
            action = min(max(candidate/self.model.V,-1.),1.)
            endpoint, _ = self.model.transition(state, action)
            accepted = endpoint_accepted(self.model, endpoint, float(self.model.V*action))
            if (accepted and self.in_region(endpoint)
                    and self.taylor.accepts(state, self.model.V*action)):
                return float(action), bool(abs(action-float(proposed_action)) > 1e-8)
        raise NoSafeAction('no command passed the binary64 endpoint monitor')
