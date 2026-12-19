"""Strict source binding checks shared by model integrations."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from ..contracts import FormulaSpec, ModelFacts, ResolvedSpec

_PENDULUM_PARAMETER_UNITS = {
    "system.controller.captureAngleRadians": "rad",
    "system.controller.completionArmAngleToleranceRadians": "rad",
    "system.controller.completionPendulumAngleToleranceRadians": "rad",
    "system.controller.completionAngularVelocityToleranceRadiansPerSecond": "rad/s",
    "system.amplifier.maximumVoltageMagnitude": "V",
}


def resolve_bindings(spec: FormulaSpec, model_path: str | Path, model_kind: str | None = None) -> ResolvedSpec:
    """Resolve every declared model reference against the current source file."""
    path = Path(model_path).resolve()
    if not path.is_file():
        raise ValueError(f"model source does not exist: {path}")
    from ..parse import validate_spec
    facts = _extract(path, model_kind)
    if spec.source_sha256 != facts.source_sha256:
        raise ValueError("stale source SHA256: specification was built for different model contents")
    if Path(spec.source_file).name != path.name and spec.source_file != str(path):
        raise ValueError("specification source_file does not identify the supplied model")
    if Decimal(spec.step_duration_seconds) != Decimal(facts.step_duration_seconds):
        raise ValueError("step duration does not match the source model")

    for node in spec.nodes:
        if node.kind == "Signal":
            binding = facts.signals.get(node.source_path)
            if binding is None:
                raise ValueError(f"unresolved signal source path: {node.source_path}")
            if node.unit != binding.unit or node.role != binding.role:
                raise ValueError(f"signal binding mismatch for {node.source_path}")
        elif node.kind == "Prop":
            binding = facts.signals.get(node.source_path)
            if binding is None or node.role != binding.role:
                raise ValueError(f"unresolved or mismatched Boolean signal: {node.source_path}")
        elif node.kind == "Parameter":
            if node.source_path not in facts.parameters:
                raise ValueError(f"unresolved parameter source path: {node.source_path}")
            expected_unit=facts.task.get("unit:"+node.source_path,_PENDULUM_PARAMETER_UNITS.get(node.source_path))
            if expected_unit is None or node.unit != expected_unit:
                raise ValueError(f"parameter unit mismatch for {node.source_path}")
            actual = facts.parameters[node.source_path]
            if Decimal(node.value) != Decimal(actual) and not node.tunable:
                raise ValueError(f"default value mismatch for {node.source_path}: {node.value} != {actual}")
    validate_spec(spec)
    return ResolvedSpec(spec, facts)


def _extract(path: Path, model_kind: str | None = None) -> ModelFacts:
    from . import extract_model
    return extract_model(path, model_kind)
