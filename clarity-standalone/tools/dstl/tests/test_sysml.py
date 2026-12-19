import json
from pathlib import Path
from dataclasses import replace

import pytest
from clarity_dstl.contracts import FormulaSpec, Node
from clarity_dstl.emit import emit_companion
from clarity_dstl.validate import validate_sysml


ROOT = Path(__file__).resolve().parents[1]


def canonical():
    return FormulaSpec.from_dict(json.loads((ROOT / "tests/fixtures/canonical.json").read_text()))


def test_emit_is_deterministic_and_official_validator_accepts(tmp_path):
    spec = canonical()
    a, b = tmp_path / "one.dstl.sysml", tmp_path / "two.dstl.sysml"
    first = emit_companion(spec, a)
    second = emit_companion(spec, b)
    assert a.read_bytes() == b.read_bytes()
    assert first.content_sha256 == second.content_sha256
    result = validate_sysml(a, (ROOT / "sysml/DSTL.sysml",))
    assert result.valid, result.diagnostics


def test_official_validator_rejects_invalid_sysml(tmp_path):
    bad = tmp_path / "bad.dstl.sysml"
    bad.write_text("package Broken { item x : MissingType { } }", encoding="utf-8")
    result = validate_sysml(bad, (ROOT / "sysml/DSTL.sysml",))
    assert not result.valid
    assert result.exit_code != 0


def test_every_declared_node_kind_is_accepted_by_official_validator(tmp_path):
    spec = FormulaSpec(
        name="all_kinds", source_file="fixture.sysml", source_sha256="0" * 64,
        step_duration_seconds="0.1", smoothing_sharpness="10", root="wait_for",
        nodes=(
            Node("sig", "Signal", unit="1", source_path="part.signal"),
            Node("param", "Parameter", value="2", source_path="part.parameter"),
            Node("lit", "Literal", value="1"),
            Node("add", "Add", ("sig", "lit")),
            Node("sub", "Sub", ("add", "lit")),
            Node("mul", "Mul", ("sub", "lit")),
            Node("div", "Div", ("mul", "param")),
            Node("abs", "Abs", ("div",)),
            Node("le", "Le", ("abs", "param")),
            Node("ge", "Ge", ("lit", "lit")),
            Node("lt", "Lt", ("lit", "param")),
            Node("gt", "Gt", ("param", "lit")),
            Node("conj", "And", ("le", "ge")),
            Node("disj", "Or", ("lt", "gt")),
            Node("neg", "Not", ("conj",)),
            Node("always", "Always", ("neg",), lower="0", upper="0.1"),
            Node("eventually", "Eventually", ("disj",), lower="0", upper="0.1"),
            Node("wait_for", "Until", ("always", "eventually"), lower="0", upper="0.1"),
        ),
    )
    companion = tmp_path / "all_kinds.dstl.sysml"
    emit_companion(spec, companion)
    result = validate_sysml(companion, (ROOT / "sysml/DSTL.sysml",))
    assert result.valid, result.diagnostics


def test_emitter_rejects_unknown_kind_before_writing(tmp_path):
    spec = canonical()
    malformed = replace(spec, nodes=(replace(spec.nodes[0], kind="Mystery"), *spec.nodes[1:]))
    out = tmp_path / "invalid.dstl.sysml"
    with pytest.raises(ValueError, match="unknown node kind"):
        emit_companion(malformed, out)
    assert not out.exists()


def test_bootstrap_is_accepted_by_official_validator():
    result = validate_sysml(ROOT / "companions/bootstrap.dstl.sysml", (ROOT / "sysml/DSTL.sysml",))
    assert result.valid, result.diagnostics
