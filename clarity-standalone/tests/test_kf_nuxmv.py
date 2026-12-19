"""Dispatcher transactions and integration with the three device shields."""

from pathlib import Path
from functools import lru_cache
import json, shutil, math
import pytest


from clarity.verification.kf_protocol import (
    DispatchGate,
    action_token,
    INITIAL,
    transition,
    INPUT_TYPES,
)
from clarity.verification.kf_dispatch import verify_envelope
from clarity.verification.kf_checked_runtime import SourceModelIO, ProtectedExecution

ROOT = Path(__file__).resolve().parents[1]


def test_valid_transactions_and_horizon_expiry():
    gate = DispatchGate(2, ("model", "settings"), bundle_verified=True)
    assert gate.initialize(binding=gate.binding, initialization_ok=True)
    for epoch in (1, 2):
        assert gate.observe(binding=gate.binding, packet_epoch=epoch, alarm=False)
        assert gate.certify(
            binding=gate.binding,
            estimate_epoch=epoch,
            action=0.125,
            shield_ok=True,
            endpoint_ok=True,
            actuator_ok=True,
            enclosure_ok=True,
        )
        assert (
            gate.execute(binding=gate.binding, estimate_epoch=epoch, action=0.125)
            == 0.125
        )
    assert gate.state["phase"] == "expired"
    assert not gate.observe(binding=gate.binding, packet_epoch=3, alarm=False)
    with pytest.raises(RuntimeError):
        gate.execute(binding=gate.binding, estimate_epoch=3, action=0.125)


@pytest.mark.parametrize(
    "fault",
    ["alarm", "packet", "binding", "estimate", "refusal", "action", "reinitialize"],
)
def test_bad_evidence_prevents_dispatch(fault):
    gate = DispatchGate(2, ("binding",), bundle_verified=True)
    gate.initialize(binding=gate.binding, initialization_ok=True)
    if fault == "reinitialize":
        assert not gate.initialize(binding=gate.binding, initialization_ok=True)
    else:
        gate.observe(
            binding=("wrong",) if fault == "binding" else gate.binding,
            packet_epoch=2 if fault == "packet" else 1,
            alarm=fault == "alarm",
        )
        if gate.state["phase"] == "observed":
            gate.certify(
                binding=gate.binding,
                estimate_epoch=0 if fault == "estimate" else 1,
                action=0.2,
                shield_ok=fault != "refusal",
                endpoint_ok=True,
                actuator_ok=True,
                enclosure_ok=True,
            )
    with pytest.raises(RuntimeError):
        gate.execute(
            binding=gate.binding,
            estimate_epoch=1,
            action=0.3 if fault == "action" else 0.2,
        )
    assert gate.state["phase"] == "halted"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_action_stops_gate(value):
    gate = DispatchGate(1, ("binding",), bundle_verified=True)
    gate.initialize(binding=gate.binding, initialization_ok=True)
    gate.observe(binding=gate.binding, packet_epoch=1, alarm=False)
    with pytest.raises(ValueError):
        gate.certify(
            binding=gate.binding, estimate_epoch=1, action=value, shield_ok=True
        )
    assert gate.state["phase"] == "halted"


def test_action_identity_uses_exact_binary64_value():
    assert action_token(0.5) != action_token(math.nextafter(0.5, 1.0))
    assert action_token(0.0) != action_token(-0.0)


def test_protocol_types_match_the_smv_domains():
    inputs = {k: (False if kind == "boolean" else 0) for k, kind in INPUT_TYPES.items()}
    inputs["packet_epoch"] = 1.5
    with pytest.raises(ValueError, match="evidence type"):
        transition(INITIAL, "observe", inputs, 2)
    with pytest.raises(ValueError, match="integer horizon"):
        DispatchGate(1.5, (), bundle_verified=True)


