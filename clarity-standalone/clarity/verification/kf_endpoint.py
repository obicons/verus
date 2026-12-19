"""Numerical endpoint certificates from reported-state uncertainty only."""
from clarity.methods import of as _method   # the method detected from the model's SysML (clarity.methods)
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import itertools
import math
import sys
from .kf_validated_flow import fq


UNIT = Q(1, 2**53)
TINY = Q(1, 2**1075)


def outward(value, lower):
    exact = fq(value)
    point = float(exact)
    if not math.isfinite(point):
        raise ValueError('endpoint input overflow')
    if lower and fq(point) > exact:
        point = math.nextafter(point, -math.inf)
    if not lower and fq(point) < exact:
        point = math.nextafter(point, math.inf)
    return point


class Binary64:
    """Range of binary64 values with rounding after each source operation."""
    def __init__(self, lo, hi=None):
        self.lo = float(lo)
        self.hi = self.lo if hi is None else float(hi)
        if not all(map(math.isfinite, (self.lo, self.hi))) or self.lo > self.hi:
            raise ValueError('finite ordered numerical range required')

    @classmethod
    def box(cls, lo, hi):
        return cls(outward(lo, True), outward(hi, False))

    @staticmethod
    def cast(value):
        return value if isinstance(value, Binary64) else Binary64(value)

    def __add__(self, other):
        other = self.cast(other)
        return Binary64(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __neg__(self):
        return Binary64(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + -self.cast(other)

    def __rsub__(self, other):
        return self.cast(other) + -self

    def __mul__(self, other):
        other = self.cast(other)
        values = [a*b for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Binary64(min(values), max(values))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self.cast(other)
        if other.lo <= 0 <= other.hi:
            raise ValueError('numerical division interval contains zero')
        values = [a/b for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Binary64(min(values), max(values))

    def __rtruediv__(self, other):
        return self.cast(other) / self

    def rational_bounds(self):
        return fq(self.lo), fq(self.hi)

    def point(self):
        if self.lo != self.hi:
            raise ValueError('point endpoint evaluation produced a range')
        return self.lo


def check_arithmetic():
    if (sys.float_info.radix, sys.float_info.mant_dig, sys.float_info.max_exp) != (2, 53, 1024):
        raise ValueError('binary64 arithmetic required')
    # Tie behavior and gradual underflow are part of the numerical contract.
    one = float('1')
    half = math.ldexp(one, -53)
    smallest = math.ldexp(one, -1074)
    if (one + half != one or one + 3.*half != one + 4.*half or
            math.nextafter(0., one) != smallest or (2.*smallest)*.5 != smallest):
        raise ValueError('round-to-nearest binary64 arithmetic required')


def linear_coefficients(device, model):
    if _method(device) == 'free-coordinate':
        return model.transition, model.control
    if _method(device) == 'centred':
        return model.M, model.G
    raise ValueError('linear endpoint device required')


def numerical_endpoint(device, model, state, executed):
    """Plant-side numerical evaluation, performed only after authorization."""
    check_arithmetic()
    state = [Binary64(v) for v in state]
    u = Binary64(executed)
    a, b = linear_coefficients(device, model)
    return tuple((sum((float(v)*x for v, x in zip(row, state)), Binary64(0.)) +
                  float(g)*u).point() for row, g in zip(a, b))


def dot_rounding(coefficients, magnitudes):
    """Uniform absolute error of the explicitly ordered multiply/add graph."""
    total = Q(0)
    error = Q(0)
    for coefficient, magnitude in zip(coefficients, magnitudes):
        term = abs(fq(coefficient))*magnitude
        product_error = UNIT*term + TINY
        error += product_error
        total += term
        error += UNIT*(total + error) + TINY
    if total + error >= fq(sys.float_info.max):
        raise ValueError('linear numerical endpoint may overflow')
    return error


def linear_endpoint_boxes(device, model, center, radius, executed):
    """Vertex images of the real affine map, enlarged by binary64 errors."""
    check_arithmetic()
    a, b = linear_coefficients(device, model)
    from clarity.verification.kf_repair import shield_positions
    indices = tuple(shield_positions(device))
    if len(center) != len(indices) or len(radius) != len(indices):
        raise ValueError('endpoint uncertainty dimension mismatch')
    bounds = []
    for c,r in zip(center,radius):
        lo,hi=fq(c)-fq(r),fq(c)+fq(r)
        conversion=UNIT*max(abs(lo),abs(hi))+TINY
        bounds.append((lo-conversion,hi+conversion))
    magnitudes = [max(abs(lo), abs(hi)) for lo, hi in bounds]
    # The decoupled arm angle has no contribution to the safety coordinates.
    if _method(device) == 'free-coordinate' and any(fq(a[i][0]) != 0 for i in indices):
        raise ValueError('pendulum endpoint decoupling changed')
    rows = [[fq(a[i][j]) for j in indices] for i in indices]
    errors = [dot_rounding(row + [fq(b[i])], magnitudes + [abs(fq(executed))])
              for i, row in zip(indices, rows)]
    boxes = []
    for bits in itertools.product((0, 1), repeat=len(indices)):
        vertex = [bounds[i][bit] for i, bit in enumerate(bits)]
        image = [sum(v*x for v, x in zip(row, vertex)) + fq(b[i])*fq(executed)
                 for i, row in zip(indices, rows)]
        boxes.append(tuple((v-e, v+e) for v, e in zip(image, errors)))
    return boxes


def endpoint_boxes(device, model, center, radius, executed):
    """Numerical endpoints for every initial state in the supplied box."""
    if any(fq(r) < 0 for r in radius):
        raise ValueError('nonnegative endpoint radii required')
    return linear_endpoint_boxes(device, model, center, radius, executed)


def endpoint_safe(device, model, center, radius, executed, *, limit=None, recovery=None):
    boxes = endpoint_boxes(device, model, center, radius, executed)
    if _method(device) == 'free-coordinate':
        from clarity.pendulum.recoverability import W, value
        for box in boxes:
            middle = [(lo+hi)/2 for lo, hi in box]
            delta = [(hi-lo)/2 for lo, hi in box]
            linear = [sum(row[j]*middle[j] for j in range(3)) for row in W]
            bound = value(middle) + 2*sum(abs(v)*d for v, d in zip(linear, delta))
            bound += sum(abs(W[i][j])*delta[i]*delta[j] for i in range(3) for j in range(3))
            if bound > 1 or max(map(abs, box[0])) > fq(limit):
                return False
        return True
    cq, zq = recovery
    return all(max(map(abs, box[1])) <= fq(model.I) and
               max(abs(w+cq*i) for w in box[0] for i in box[1]) <= zq for box in boxes)
