"""Numerical enclosure and source-evaluation correspondence checks."""

from fractions import Fraction as Q
import itertools
import math
import pytest




from clarity.verification.kf_endpoint import (
    Binary64,
    endpoint_boxes,
    endpoint_safe,
    numerical_endpoint,
    dot_rounding,
)
from clarity.verification.kf_validated_flow import fq


def test_binary64_ranges_cover_cancellation_and_underflow():
    assert (Binary64(1.0) + Binary64(2.0**-53)).point() == 1.0
    assert (Binary64(1.0) + Binary64(3.0 * 2.0**-53)).point() == 1.0 + 2.0**-51
    assert (Binary64(math.nextafter(0.0, 1.0)) * Binary64(0.5)).point() == 0.0
    assert (Binary64(-1.0, 1.0) * Binary64(-2.0, 3.0)).rational_bounds() == (
        Q(-3),
        Q(3),
    )
    with pytest.raises(ValueError):
        Binary64(1.0) / Binary64(-1.0, 1.0)
    with pytest.raises(ValueError):
        Binary64(1e308) * Binary64(1e308)


@pytest.mark.parametrize("device", ["pendulum", "motor"])
def test_numerical_endpoint_range_covers_corners_and_interior(device):
    if device == "pendulum":
        from clarity.pendulum.residual_detector import PendulumPhysics

        model = PendulumPhysics.from_sysml()
        center = (0.03, 0.2, -0.1)
        radius = (0.02, 0.04, 0.06)
        u = 0.7
    else:
        from clarity.dc_motor.model import MotorModel

        model = MotorModel()
        center = (100.0, 20.0)
        radius = (0.45, 4.23)
        u = 12.0
    boxes = endpoint_boxes(device, model, center, radius, u)
    hull = [
        (min(box[i][0] for box in boxes), max(box[i][1] for box in boxes))
        for i in range(len(center))
    ]
    for signs in itertools.product((-1.0, 0.0, 1.0), repeat=len(center)):
        state = [c + s * r for c, r, s in zip(center, radius, signs)]
        native = numerical_endpoint(
            device, model, ([1.0] + state if device == "pendulum" else state), u
        )
        if device == "pendulum":
            native = native[1:]
        assert all(lo <= fq(v) <= hi for v, (lo, hi) in zip(native, hull))


def test_linear_rounding_bound_covers_actual_ordered_graph():
    coefficients = [1.0, -1.0, 0.1]
    magnitudes = [Q(10**10), Q(10**10), Q(1)]
    bound = dot_rounding(coefficients, magnitudes)
    for values in (
        (1e10, 1e10, 1.0),
        (1.0, math.nextafter(1.0, 0.0), -0.5),
        (1e-300, 1e-300, 1e-300),
    ):
        point = 0.0
        for a, x in zip(coefficients, values):
            point += a * x
        exact = sum(fq(a) * fq(x) for a, x in zip(coefficients, values))
        assert abs(fq(point) - exact) <= bound
