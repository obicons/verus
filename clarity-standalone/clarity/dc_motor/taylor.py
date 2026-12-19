"""Second-order held-voltage current enclosure for the sourced DC motor ODE.

The plant still executes its declared Euler step. This separate predictor
certifies continuous current over a hold using cubic Bernstein bounds on the
quadratic Taylor polynomial plus/minus its third-derivative remainder.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import math


def row_product(row, matrix):
    """Multiply an exact two-state row by the source dynamics matrix."""
    return tuple(sum(row[k]*matrix[k][j] for k in range(2)) for j in range(2))


def upward(value):
    result = float(value)
    return math.nextafter(result, math.inf) if Q.from_float(result) < value else result


def enclosure(value):
    result = float(value)
    exact = Q.from_float(result)
    return (math.nextafter(result, -math.inf) if exact > value else result,
            math.nextafter(result, math.inf) if exact < value else result)


def linear_bounds(coefficients, state):
    """Enclose a linear expression with outward-rounded binary64 operations."""
    low = high = 0.
    for (a, b), x in zip(coefficients, state):
        products = (a*x, b*x)
        low = math.nextafter(low + math.nextafter(min(products), -math.inf), -math.inf)
        high = math.nextafter(high + math.nextafter(max(products), math.inf), math.inf)
    return low, high


class TaylorCurrentPredictor:
    """Whole-hold current certificate for state [speed, current] and voltage."""

    def __init__(self, model):
        self.model = model
        A, B, h = model.Aq, model.Bq, model.hq
        self.first = A[1]
        self.first_voltage = B[1]
        self.second = row_product(self.first, A)
        self.second_voltage = sum(self.first[k]*B[k] for k in range(2))
        third = row_product(self.second, A)
        third_voltage = sum(self.second[k]*B[k] for k in range(2))
        I = model.exact_parameters.limit
        V = model.exact_supply.voltage
        a, b, d, e = abs(A[0][1]), abs(A[1][0]), abs(A[1][1]), abs(B[1])
        denominator = 1-h*d-h*h*a*b
        if A[0][0] != 0 or B[0] != 0 or denominator <= 0:
            raise ValueError('unsupported Taylor state-bound construction')
        # Recovery (|x0 + c x1| <= z, |x1| <= I; dc_motor.shield.recovery_bounds) implies
        # |x0| <= z + c I. Round the speed box up to an integer to cover binary64 boundary
        # comparisons as well; this does not enlarge the recovery region.
        from clarity.dc_motor.shield import recovery_bounds
        c, z = recovery_bounds(model)
        self.initial_speed_bound = Q(math.ceil(z+abs(c)*I))
        # This positive resolvent bounds the integral inequalities for ALL
        # 0 <= t <= h, not just the Euler endpoint or ODE solutions.
        current_bound = (I+h*b*self.initial_speed_bound+h*e*V)/denominator
        speed_bound = self.initial_speed_bound+h*a*current_bound
        self.state_bounds = (speed_bound, current_bound)
        self.third_bound = (sum(abs(c)*bound for c, bound in zip(third, self.state_bounds))
                            + abs(third_voltage)*V)
        self.endpoint_remainder = self.third_bound*h**3/6
        # Cubic Bernstein controls for p2(t) +/- M3*t^3/6 on [0,h].
        # The first control is the already-checked initial current. All three
        # remaining controls are affine in the held voltage.
        self.controls = []
        for first_scale, second_scale, remainder in (
                (h/3, Q(0), Q(0)),
                (2*h/3, h*h/6, Q(0)),
                (h, h*h/2, self.endpoint_remainder)):
            row = tuple(Q(j == 1)+first_scale*self.first[j]+second_scale*self.second[j]
                        for j in range(2))
            slope = first_scale*self.first_voltage+second_scale*self.second_voltage
            if slope <= 0:
                raise ValueError('Taylor voltage coefficient must be positive')
            self.controls.append((row, slope, remainder))
        self.runtime_controls = []
        for row, slope, remainder in self.controls:
            slope_float = float(slope)
            slope_error = abs(slope-Q.from_float(slope_float))*V
            self.runtime_controls.append((tuple(map(enclosure, row)), slope_float,
                                          upward(remainder+slope_error)))
        self.report = {'method': 'second-order Taylor with third-derivative remainder',
            'time_domain_seconds': ['0', str(h)], 'held_voltage_limit': str(V),
            'initial_speed_absolute_bound': str(self.initial_speed_bound),
            'continuous_state_absolute_bounds': list(map(str, self.state_bounds)),
            'absolute_third_current_derivative_bound': str(self.third_bound),
            'endpoint_remainder_amperes': str(self.endpoint_remainder),
            'acceptance': 'upper and lower cubic Bernstein control bounds',
            'arithmetic': 'exact rational coefficients; outward-rounded runtime bounds',
            'model_sha256': model.source_hash}

    def interval(self, state):
        """Return volts satisfying all upper/lower Bernstein control bounds."""
        if (len(state) != 2 or not all(math.isfinite(float(x)) for x in state)
                or abs(state[0]) > self.initial_speed_bound or abs(state[1]) > self.model.I):
            raise ValueError('state outside Taylor initial domain')
        low, high = -self.model.V, self.model.V
        for row, slope, radius in self.runtime_controls:
            base_low, base_high = linear_bounds(row, state)
            lower = math.nextafter(math.nextafter(-self.model.I+radius, math.inf)-base_low,
                                   math.inf)
            upper = math.nextafter(math.nextafter(self.model.I-radius, -math.inf)-base_high,
                                   -math.inf)
            low = max(low, math.nextafter(lower/slope, math.inf))
            high = min(high, math.nextafter(upper/slope, -math.inf))
        return low, high

    def accepts(self, state, volts):
        low, high = self.interval(state)
        return low <= volts <= high

    def current_enclosure(self, state, volts, time):
        """Exact-rational enclosure, useful for certificate inspection/audits."""
        t = self.model.hq if time == self.model.h else Q(time)
        if not 0 <= t <= self.model.hq:
            raise ValueError('time outside certified hold')
        w, i = map(lambda x: Q.from_float(float(x)), state)
        v = Q.from_float(float(volts))
        if abs(v) > self.model.V or abs(i) > self.model.I or abs(w) > self.initial_speed_bound:
            raise ValueError('state or voltage outside Taylor initial domain')
        first = self.first[0]*w+self.first[1]*i+self.first_voltage*v
        second = self.second[0]*w+self.second[1]*i+self.second_voltage*v
        center = i+t*first+t*t*second/2
        remainder = self.third_bound*t**3/6
        return center-remainder, center+remainder
