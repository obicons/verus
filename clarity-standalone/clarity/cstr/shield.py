"""Precommit step shield: exact ODE-solution enclosure plus numerical endpoint.

This certifies the state at each observation. A priori boxes hold the exact
solution over equal parts of the hold; the affine balances integrated over
those boxes enclose the exact endpoint. The enclosure uses binary64 interval
arithmetic with every result rounded outward. Failure to find a
certified coolant means no control interval executes; continued controllability
is a separate property. The accepted numerical endpoint is committed verbatim.
"""
from dataclasses import dataclass
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from fractions import Fraction
import math

from clarity.cstr.verification import affine_balance


from clarity.methods import only as _only
_MODEL = _only('exp-inverse')   # the model whose SysML properties choose this method (clarity.methods)

class NoSafeAction(RuntimeError):
    pass


def exact_state(state):
    values = tuple(float(x) for x in state)
    if len(values) != 2 or not all(map(math.isfinite, values)):
        raise ValueError('expected two finite reactor state values')
    return tuple(Q.from_float(x) for x in values)


def _float_inward(value, *, lower):
    result = float(value)
    q = Q.from_float(result)
    if (lower and q < value) or (not lower and q > value):
        result = math.nextafter(result, math.inf if lower else -math.inf)
    return result


def endpoint_accepted(limits, initial, lower, upper, numerical, selected, previous):
    """The precommit gate: the initial state, the ideal endpoint enclosure and
    the numerical endpoint lie within the operating envelope, and the coolant
    lies within its range and slew limit. All values are exact rationals."""
    l = limits

    def inside(c, t):
        return (l.state[0][0] <= c <= l.state[0][1] and
                l.state[1][0] <= t <= l.state[1][1])
    return (inside(*initial) and lower[0] <= upper[0] and lower[1] <= upper[1] and
            inside(*lower) and inside(*upper) and inside(*numerical) and
            l.input[0] <= selected <= l.input[1] and
            previous - l.slew <= selected <= previous + l.slew)


@dataclass(frozen=True)
class CertifiedStep:
    initial_state: tuple[float, float]
    previous_coolant: float
    coolant: float
    endpoint: tuple[float, float]
    ideal_lower: tuple[Q, Q]
    ideal_upper: tuple[Q, Q]
    reaction_bounds: tuple[Q, Q]
    overridden: bool


def _lo(x):
    return math.nextafter(x, -math.inf)


def _hi(x):
    return math.nextafter(x, math.inf)


def _enclose(q):
    """Binary64 interval containing the rational q."""
    f = float(q)
    exact_f = Q.from_float(f)
    return (f if exact_f <= q else _lo(f), f if exact_f >= q else _hi(f))


def _imul(a, b):
    p = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    return _lo(min(p)), _hi(max(p))


def _iadd(terms):
    # fsum rounds the exact sum once; one step outward encloses it.
    return _lo(math.fsum(x[0] for x in terms)), _hi(math.fsum(x[1] for x in terms))


class ReactorShield:
    def __init__(self, model):
        self.model = model
        self.base, self.columns = affine_balance(model)
        self.slope = model.hq*self.columns[2][1]
        if self.slope <= 0 or self.columns[2][0] != 0:
            raise ValueError('unsupported coolant dependence in reactor balances')
        # Outward binary64 intervals around the exact SysML coefficients.
        self._base = tuple(_enclose(b) for b in self.base)
        self._columns = tuple(tuple(_enclose(v) for v in column) for column in self.columns)
        from clarity.cstr.verification import reaction
        k0, ea = reaction(model)   # k(T) = k0 exp(-ea/T), from the SysML reaction term
        self._ea = _enclose(ea)
        self._k0 = _enclose(k0)

    def rate_constant(self, temperature):
        # k0*exp(-ea/T) over a temperature interval; k increases with T (ea > 0).
        # Every binary64 operation is rounded outward; glibc's exp is within
        # 1 ulp (documented worst case 0.52 ulp), so two steps outward on the
        # result cover it.
        e, k0 = self._ea, self._k0
        if e[0] <= 0: raise ValueError('the reaction rate must increase with temperature')
        a_high = _hi(e[1]/temperature[0])
        a_low = _lo(e[0]/temperature[1])
        low = _lo(_lo(math.exp(-a_high)))
        high = _hi(_hi(math.exp(-a_low)))
        return _lo(k0[0]*low), _hi(k0[1]*high)

    PIECES = 8

    def reaction_bounds(self, state, previous_coolant=None):
        """A priori boxes holding the exact trajectory over each of PIECES equal
        parts of the hold, for every admissible coolant, with the reaction rate
        over each box. Binary64 interval arithmetic rounds every result outward.

        If X + [0,d]*F(B) lies in B, where X encloses the state at the start of
        a part and F encloses the vector field on B, no solution starting in X
        leaves B during that part (a priori enclosure)."""
        c,t = exact_state(state)
        l = self.model.exact_limits
        if not (l.state[0][0] <= c <= l.state[0][1] and
                l.state[1][0] <= t <= l.state[1][1]):
            raise NoSafeAction('initial state outside operating envelope')
        coolant = (l.input[0], l.input[1])
        if previous_coolant is not None:
            prev = Q.from_float(float(previous_coolant))
            coolant = (max(coolant[0], prev-l.slew),
                       min(coolant[1], prev+l.slew))
        coolant = (_enclose(coolant[0])[0], _enclose(coolant[1])[1])
        d = self.model.hq/self.PIECES
        if Q.from_float(float(d)) != d:
            raise ValueError('hold part must be a binary64 value')
        d = float(d)
        X, pieces = ((float(c), float(c)), (float(t), float(t))), []
        for _ in range(self.PIECES):
            box, rate = self._a_priori(X, coolant, d)
            pieces.append((box, rate))
            field = self.field_bounds(box, coolant, rate)
            X = tuple((_lo(x[0]+_lo(d*f[0])), _hi(x[1]+_hi(d*f[1]))) for x,f in zip(X,field))
        return tuple(pieces)

    def _a_priori(self, X, coolant, d):
        B = X
        # the inflation of clarity.enclosure (Rump's epsilon-inflation), the padding from Rounding-margins.json;
        # until the reach is inside, or the box stops changing or reaches T <= 0
        from clarity.steady_state import INFLATION
        g = float(INFLATION)/2   # INFLATION of the radius on each side: INFLATION/2 of the width
        pad = float(Fraction(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['shield_relative_padding']))
        while True:
            if B[1][0] <= 0: break
            rate = _imul(self.rate_constant(B[1]), B[0])
            field = self.field_bounds(B, coolant, rate)
            reach = [(_lo(x[0]+_lo(d*min(f[0], 0.))), _hi(x[1]+_hi(d*max(f[1], 0.))))
                     for x,f in zip(X,field)]
            if all(b[0] <= r[0] and r[1] <= b[1] for b,r in zip(B,reach)):
                return B, rate
            new = tuple((r[0]-(r[1]-r[0])*g-pad*max(1., abs(r[0])), r[1]+(r[1]-r[0])*g+pad*max(1., abs(r[1])))
                        for r in reach)
            if new == B: break
            B = new
        raise NoSafeAction('no a priori enclosure of the exact solution over the hold')

    def field_bounds(self, box, coolant, rate):
        values = (box[0], box[1], coolant, rate)
        return [_iadd([self._base[i]]+[_imul(self._columns[j][i], values[j]) for j in range(4)])
                for i in range(2)]

    def endpoint_bounds(self, state, coolant, reaction_bounds):
        # Integrate the affine balances over each part's a priori box: the
        # exact endpoint lies in x0 + sum of d*(field enclosure, coolant fixed).
        c,t = exact_state(state)
        u = float(coolant)
        d = float(self.model.hq)/len(reaction_bounds)
        lower, upper = [[float(c)], [float(t)]], [[float(c)], [float(t)]]
        for box, rate in reaction_bounds:
            for i,(lo,hi) in enumerate(self.field_bounds(box, (u,u), rate)):
                lower[i].append(_lo(d*lo)); upper[i].append(_hi(d*hi))
        return (tuple(Q.from_float(_lo(math.fsum(v))) for v in lower),
                tuple(Q.from_float(_hi(math.fsum(v))) for v in upper))

    def interval(self, state, previous_coolant, reaction_bounds=None):
        previous = float(previous_coolant)
        if not math.isfinite(previous): raise ValueError('nonfinite previous coolant')
        previous = Q.from_float(previous)
        l = self.model.exact_limits
        if not l.input[0] <= previous <= l.input[1]:
            raise NoSafeAction('previous coolant outside actuator domain')
        rates = reaction_bounds if reaction_bounds is not None else self.reaction_bounds(state, previous_coolant)
        lower,upper = self.endpoint_bounds(state,0.,rates)
        if lower[0] < l.state[0][0] or upper[0] > l.state[0][1]:
            raise NoSafeAction('no coolant can certify concentration at the next observation')
        lo = max(l.input[0],previous-l.slew,
                 (l.state[1][0]-lower[1])/self.slope)
        hi = min(l.input[1],previous+l.slew,
                 (l.state[1][1]-upper[1])/self.slope)
        if lo > hi: raise NoSafeAction('empty safe coolant interval')
        return lo,hi

    def accepts(self, state, previous, coolant, endpoint, lower, upper):
        # Exact rational comparisons of the given values, with the limits of
        # the uniform SysML model.
        try:
            u,prev = float(coolant),float(previous)
            if not all(map(math.isfinite,(u,prev))): return False
            return endpoint_accepted(self.model.exact_limits, exact_state(state), lower, upper,
                                     exact_state(endpoint), Q.from_float(u), Q.from_float(prev))
        except (ValueError,OverflowError):
            return False

    def select(self, state, proposed_coolant, previous_coolant):
        proposal = float(proposed_coolant)
        if not math.isfinite(proposal): raise ValueError('nonfinite coolant proposal')
        incoming = tuple(float(x) for x in state)
        previous = float(previous_coolant)
        rates = self.reaction_bounds(incoming,previous)
        lo,hi = self.interval(incoming,previous,rates)
        flo,fhi = _float_inward(lo,lower=True),_float_inward(hi,lower=False)
        if flo > fhi: raise NoSafeAction('safe interval contains no binary64 coolant value')
        inset = min(float(Fraction(__import__('clarity.design', fromlist=['margins']).margins(_MODEL)['shield_inset'])),(fhi-flo)/4)   # Rounding-margins.json
        projected = min(max(proposal,flo+inset),fhi-inset)
        candidates = (proposal,projected,_float_inward((lo+hi)/2,lower=True))
        for coolant in dict.fromkeys(candidates):
            if not lo <= Q.from_float(coolant) <= hi: continue
            endpoint,executed = self.model.transition(incoming,coolant,previous)
            if executed != coolant: continue
            lower,upper = self.endpoint_bounds(incoming,coolant,rates)
            if self.accepts(incoming,previous,coolant,endpoint,lower,upper):
                return CertifiedStep(incoming,previous,coolant,tuple(endpoint),lower,upper,
                                     rates,coolant!=proposal)
        raise NoSafeAction('no coolant passed the ideal and numerical endpoint checks')
