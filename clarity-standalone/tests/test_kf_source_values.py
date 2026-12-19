"""Source changes must reach scalar limits and certified initial-value calculations.

The uniform models declare each value once, as a literal on `part system`;
exact readers use the literal as written, never its binary64 rounding.
"""
from fractions import Fraction as Q
import pytest
from clarity.paths import ROOT
from clarity.uniform_model import load

PENDULUM = ROOT / "sysml-models/uniform/pendulum/model.sysml"
MOTOR = ROOT / "sysml-models/uniform/motor/model.sysml"


def changed_source(tmp_path, source, before, after):
    text = source.read_text()
    marker = "    part system : "
    prefix, root = text.split(marker, 1)
    assert root.count(before) >= 1
    target = tmp_path / "model.sysml"
    target.write_text(prefix + marker + root.replace(before, after, 1))
    return target


def test_limit_extraction_preserves_exact_source_literal(tmp_path):
    path = changed_source(tmp_path, PENDULUM, "attribute :>> maximumVoltageMagnitude = 10.0 [V];",
                          "attribute :>> maximumVoltageMagnitude = 7.3 [V];")
    assert load(path).value("amplifier::maximumVoltageMagnitude", exact_value=True) == Q(73, 10)
    from clarity.verification.linear_limits import source_limits
    from clarity.verification.linear_spec import extract_linear
    bounds, _ = source_limits(path, extract_linear(path, linear=True))
    assert bounds[4] == (Q(-73, 10), Q(73, 10))


def test_period_extraction_follows_the_plant_usage(tmp_path):
    path = changed_source(tmp_path, MOTOR, "attribute :>> stepDurationSeconds = 0.0001 [s];",
                          "attribute :>> stepDurationSeconds = 0.0003 [s];")
    assert load(path).value("plant::stepDurationSeconds", exact_value=True) == Q(3, 10000)


def test_missing_initial_value_is_an_error_instead_of_a_default(tmp_path):
    path = changed_source(tmp_path, MOTOR, "            attribute :>> currentAmperes = 0.0 [A];\n", "")
    from clarity.verification.linear_spec import extract_linear
    with pytest.raises(ValueError, match="no declared source value|not a SysML source literal"):
        extract_linear(path, linear=True)


@pytest.mark.parametrize("device", ["pendulum", "motor"])
def test_source_io_cannot_receive_an_extra_physical_reset(device):
    from clarity.verification.kf_checked_runtime import SourceModelIO
    if device == "pendulum":
        from clarity.pendulum.residual_detector import PendulumPhysics
        model = PendulumPhysics.from_sysml()
    else:
        from clarity.dc_motor.model import MotorModel
        model = MotorModel()
    with pytest.raises(ValueError, match="SysML initial conditions"):
        # Outside each device's SysML start set: pendulum rate 1.0 rad/s
        # (beyond 0.5), motor current 1.0 A (the start current is fixed at 0).
        SourceModelIO(device, model, (0.0,) * (len(model.initial_state) - 1) + (1.0,))
    io = SourceModelIO(device, model)
    assert io.initial_state == model.initial_state
