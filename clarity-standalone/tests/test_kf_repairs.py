"""Runtime tests for detector, margins, shield guards, and source commit."""

from functools import lru_cache
from dataclasses import replace
from fractions import Fraction as Q
import math
import pytest


from clarity.paths import ROOT
from clarity.verification.kf_dispatch import verify_envelope, plain, ProtectedBoxShield
from clarity.verification.kf_checked_runtime import (
    ProtectedExecution,
    SourceModelIO,
    SensorPacket,
    Rejected,
)
from clarity.verification.kf_validated_flow import ValidatedPlant, fq, scalar, ends
from clarity.verification.kf_protocol import DispatchGate


@pytest.mark.parametrize("field", ["endpoint_ok", "actuator_ok", "enclosure_ok"])
def test_missing_numerical_fact_prevents_authorization(field):
    gate = DispatchGate(2, (), bundle_verified=True)
    gate.initialize(binding=(), initialization_ok=True)
    gate.observe(binding=(), packet_epoch=1, alarm=False)
    facts = dict(endpoint_ok=True, actuator_ok=True, enclosure_ok=True)
    facts[field] = False
    assert not gate.certify(
        binding=(), estimate_epoch=1, action=0.0, shield_ok=True, **facts
    )
    with pytest.raises(RuntimeError):
        gate.execute(binding=(), estimate_epoch=1, action=0.0)


def test_jet_arithmetic_against_exact_known_series():
    from clarity.verification.kf_validated_flow import Jet

    t = Jet([scalar(0), scalar(1)] + [scalar(0)] * 4)
    exponential = t.exp()
    geometric = (1 - t).inv()
    for i in range(6):
        lo, hi = ends(exponential.c[i])
        assert lo <= Q(1, math.factorial(i)) <= hi
        lo, hi = ends(geometric.c[i])
        assert lo <= 1 <= hi


def test_failed_source_readback_restores_state_and_both_commit_counters():
    from clarity.dc_motor.model import MotorModel

    io = SourceModelIO("motor", MotorModel(), (0.0, 0.0))
    owner = object()
    io.bind(owner)
    original = io._reading
    before = io.audit_state()

    def reject(epoch):
        if epoch:
            raise Rejected("readback enclosure failed")
        return original(epoch)

    io._reading = reject
    with pytest.raises(Rejected, match="readback"):
        io.commit(owner, 0.0, 0.0)
    assert io.audit_state() == before and io.commits == 0 and io._plant.commits == 0


def test_model_hash_alone_cannot_substitute_changed_physical_coefficients():
    from clarity.dc_motor.model import MotorModel

    model = MotorModel()
    model.M[0, 0] += 1e-3
    with pytest.raises(ValueError, match="coefficients differ"):
        SourceModelIO("motor", model, (0.0, 0.0))


def test_admission_source_has_no_true_state_query():
    import ast, inspect
    from clarity.verification.kf_checked_runtime import CheckedSelector

    for component in (ProtectedExecution, CheckedSelector):
        tree = ast.parse(inspect.getsource(component))
        methods = [
            node
            for node in tree.body[0].body
            if isinstance(node, ast.FunctionDef)
            and node.name != "fork_initialized_test_run"
        ]
        assert not any(
            isinstance(node, ast.Attribute)
            and node.attr in ("_plant", "audit_state", "native_preview", "_reading")
            for method in methods
            for node in ast.walk(method)
        )


