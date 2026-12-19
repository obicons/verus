"""The STL IR route of the extraction: SysML model -> IR (companion) -> nuXmv properties."""
from pathlib import Path

import pytest
from clarity_dstl.bindings.sysml import _Model, build_spec_from_model
from clarity_dstl.emit import emit_companion
from clarity_dstl.monitor import OBLIGATIONS, Monitor
from clarity_dstl.parse import parse_companion
from clarity_dstl.smv import SMVTranslation
from clarity_dstl.validate import validate_sysml

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT.parents[1] / "sysml-models"


def ir(tmp_path, model, step=None):
    spec = build_spec_from_model(_Model(MODELS / model / "model.sysml"), step)
    path = tmp_path / "model.dstl.sysml"
    emit_companion(spec, path)
    parsed = parse_companion(path, (ROOT / "sysml/DSTL.sysml",))
    assert parsed == spec
    return parsed, path


def test_discrete_model_ir_has_props_and_unbounded_invariants(tmp_path):
    spec, path = ir(tmp_path, "thermostat", "1.0")
    nodes = spec.node_map()
    assert nodes["safe_through_deadline"].kind == "Globally"
    assert nodes[OBLIGATIONS].kind == "Globally"
    assert {n.source_path for n in spec.nodes if n.kind == "Prop"} == {
        "system.controller.heaterOn", "system.controller.acOn"}
    assert validate_sysml(path, (ROOT / "sysml/DSTL.sysml",)).valid


def test_ir_translates_to_smv_with_props(tmp_path):
    spec, _ = ir(tmp_path, "thermostat", "1.0")
    names = {"controller_heaterOn", "controller_acOn", "currentTime", "lastObservedTemperature",
             "controller_setPointCelcius", "controller_toleranceCelcius"}
    t = SMVTranslation(spec, names)
    assert t.body("No Simultaneous Heating and Cooling") == "(!(controller_heaterOn & controller_acOn))"
    assert t.kind("Heat When Cold") == "obligation"
    assert t.kind("No Simultaneous Heating and Cooling") == "prohibition"
    with pytest.raises(ValueError, match="no SMV variable"):
        SMVTranslation(spec, names - {"controller_acOn"}).body("Cool When Hot")


def test_reactor_requirement_and_its_hold_envelope(tmp_path):
    spec, _ = ir(tmp_path / "r", "uniform/reactor")
    names = {"plant_temperatureKelvin", "plant_temperatureKelvin_hold_low", "plant_temperatureKelvin_hold_high",
             "plant_temperatureKelvin_hold_certified", "limits_minimumTemperatureKelvin",
             "limits_maximumTemperatureKelvin"}
    t = SMVTranslation(spec, names)
    name = "Reactor Temperature Within Operating Envelope"
    assert t.body(name) == ("((plant_temperatureKelvin >= limits_minimumTemperatureKelvin) & "
                            "(plant_temperatureKelvin <= limits_maximumTemperatureKelvin))")
    body, used = t.envelope(name, {"plant_temperatureKelvin"})
    assert used == ["plant_temperatureKelvin"]
    assert body == ("((plant_temperatureKelvin_hold_low >= limits_minimumTemperatureKelvin) & "
                    "(plant_temperatureKelvin_hold_high <= limits_maximumTemperatureKelvin))")
    assert t.envelope(name, set()) is None


def test_monitor_leaves_out_the_obligations(tmp_path):
    spec, _ = ir(tmp_path, "uniform/pendulum")
    m = Monitor(spec, capacity=4)
    assert OBLIGATIONS in m.invariants and OBLIGATIONS not in m.monitored
    assert "system.currentTimeSeconds" not in m.paths.values()
    assert "Controller Delivers Selected Voltage" not in set(m.requirement_leaves.values())


def test_prop_and_globally_in_the_monitor(tmp_path):
    spec, _ = ir(tmp_path, "thermostat", "1.0")
    m = Monitor(spec, capacity=4)
    values = {i: 0.0 for i in m.signals}
    m.observe(values)
    assert not m.unsafe_now() and m.verdict("safe_through_deadline") == "unknown"
    values.update({i: 1.0 for i in m.signals if spec.node_map()[i].kind == "Prop"})
    m.observe(values)
    assert m.unsafe_now() and m.verdict("safe_through_deadline") == "false"
    assert m.violated_requirements_now() == ["No Simultaneous Heating and Cooling"]
