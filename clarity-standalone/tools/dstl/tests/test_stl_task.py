"""A task written in STL: a #Completion requirement in place of the completion template."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from clarity_dstl.bindings.sysml import _Model, build_spec_from_model
from clarity_dstl.monitor import Monitor
from clarity_dstl.smv import SMVTranslation

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
LIBRARY = ROOT / "sysml/STL.sysml"
HBW = REPO / "sysml-models/uniform/hbw/model.sysml"
TASK = "Carriage Positioned At Target"
TEMPLATE_MODELS = ("pendulum", "motor", "buck", "tanks", "reactor")


def _hbw_spec():
    return build_spec_from_model(_Model(HBW))


def _goal(spec):
    nodes = spec.node_map()
    root = nodes[spec.root]
    assert root.kind == "And"
    return nodes, nodes[root.operands[1]]


def test_task_replaces_the_completion_template():
    nodes, goal = _goal(_hbw_spec())
    assert (goal.kind, goal.lower, goal.upper) == ("Eventually", "0", "9.5")   # deadline - hold
    held = nodes[goal.operands[0]]
    assert (held.kind, held.lower, held.upper) == ("Always", "0", "0.5")
    band = nodes[held.operands[0]]
    comparisons = [nodes[o] for o in band.operands]
    assert {c.kind for c in comparisons} == {"Ge", "Le"}
    assert {c.source_requirement for c in comparisons} == {TASK}
    # The task states the true position, not the encoder's reading the template used.
    assert {nodes[c.operands[0]].source_path for c in comparisons} == {"system.plant.positionPulses"}
    assert not any(n.source_requirement == "#Completion done" for n in nodes.values())


def test_task_is_a_goal_not_an_invariant():
    spec = _hbw_spec()
    monitor = Monitor(spec, capacity=4)
    nodes, goal = _goal(spec)
    assert monitor.goals == [goal.id]
    assert TASK not in monitor.requirement_leaves.values()
    translation = SMVTranslation(spec, set())
    assert TASK not in translation.requirements and TASK not in translation.temporal
    assert translation.goals == {TASK: [goal.id]}


@pytest.mark.parametrize("name", TEMPLATE_MODELS)
def test_models_without_a_task_keep_the_template(name):
    nodes = build_spec_from_model(_Model(REPO / f"sysml-models/uniform/{name}/model.sysml")).node_map()
    assert nodes["complete_by_deadline"].kind == "Eventually"
    assert any(n.source_requirement and n.source_requirement.startswith("#Completion ") for n in nodes.values())


def _monitor_trace(positions):
    spec = _hbw_spec()
    monitor = Monitor(spec, capacity=len(positions))
    for x in positions:
        values = {}
        for i in monitor.signals:
            path = monitor.paths[i]
            values[i] = 1365.0 if path.endswith("targetPositionPulses") else \
                0.0 if "speed" in path or path.endswith("executedDuty") else x
        monitor.observe(values)
    return monitor


def test_monitor_judges_the_task():
    # Steps of 0.01 s; the band is 1365 +- 5 pulses; the hold is 0.5 s (51 samples).
    arrive = [10.0] * 100 + [1364.0] * 51
    assert _monitor_trace(arrive).goals_met()
    short = [10.0] * 100 + [1364.0] * 50 + [1300.0] * 851   # one sample short, then never back
    monitor = _monitor_trace(short)
    assert monitor.goals_failed() and not monitor.goals_met()
    assert not _monitor_trace([10.0] * 200).goals_failed()   # the deadline is not yet reached


def _variant(tmp_path, old, new):
    text = HBW.read_text()
    assert text.count(old) == 1, old
    path = tmp_path / "model.sysml"
    path.write_text(text.replace(old, new))
    return _Model(path)


BAND = "s.plant.positionPulses >="
EVENTUALLY = "STL::eventually(0.0,\n                    s.controller.episodeDeadlineSeconds - s.controller.requiredHoldSeconds,"


@pytest.mark.parametrize("old, new, message", [
    # Nesting stays a task's privilege.
    ("#Completion\n        requirement def 'Carriage", "#Prohibition\n        requirement def 'Carriage",
     "nested temporal operators"),
    (EVENTUALLY, "STL::eventually(0.0, s.controller.episodeDeadlineSeconds,", "past episodeDeadlineSeconds"),
    ("attribute :>> episodeDeadlineSeconds = 10.0 [s];", "", "needs the model's episodeDeadlineSeconds"),
])
def test_binding_rejects_tasks_it_cannot_evaluate(tmp_path, old, new, message):
    with pytest.raises(ValueError, match=message):
        build_spec_from_model(_variant(tmp_path, old, new))


def test_binding_rejects_an_invariant_as_a_task(tmp_path):
    # Always from 0 over a state condition is what the monitor and the SMV
    # translation take for a safety property: it must be a #Prohibition.
    text = HBW.read_text()
    start = text.index("STL::eventually(0.0,")
    end = text.index("}) })", start) + len("}) })")
    path = tmp_path / "model.sysml"
    path.write_text(text[:start] + "STL::always(0.0, 9.5, { s.plant.positionPulses >= 0.0 })" + text[end:])
    with pytest.raises(ValueError, match="state it as a #Prohibition"):
        build_spec_from_model(_Model(path))


def test_binding_rejects_until_in_a_task(tmp_path):
    model = _variant(tmp_path, "{ STL::always(0.0, s.controller.requiredHoldSeconds,\n                        { " + BAND,
                     "{ STL::'until'(0.0, s.controller.requiredHoldSeconds, { s.plant.positionPulses >= 0.0 },\n                        { " + BAND)
    with pytest.raises(ValueError, match="may not use STL::'until'"):
        build_spec_from_model(model)


def test_extractor_checks_the_task_once(tmp_path):
    smv, ir = tmp_path / "hbw.smv", tmp_path / "hbw.dstl.sysml"
    subprocess.run([sys.executable, str(REPO / "sysml-models/mc-extract.py"), str(HBW), "--dt", "0.01",
                    "-o", str(smv), "--ir", str(ir)], check=True, capture_output=True, cwd=REPO)
    records = {r["requirement"]: r for r in json.loads(ir.with_suffix(".json").read_text())}
    assert records[TASK]["kind"] == "task"
    text = smv.read_text()
    assert f"-- Requirement: {TASK}" in text
    # Checked once: for the first sample, when the observer has seen 9.5 s + 0.5 s of samples.
    assert "scan_phase = 0 & stl" in records[TASK]["dstl"] and "_seen = 1000)" in records[TASK]["dstl"]


def test_official_validator_accepts_the_task():
    sys.path.insert(0, str(REPO / "sysml-models"))
    from sysml_validation import validate
    assert not [m for m in validate(LIBRARY, HBW) if ":ERROR:" in m]
