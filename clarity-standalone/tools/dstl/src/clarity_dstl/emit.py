"""Deterministic serialization of a FormulaSpec into a DSTL SysML companion."""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .contracts import CompanionManifest, FormulaSpec
from .parse import validate_spec


def _quoted(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def _number(s: str) -> str:
    try:
        n = Decimal(s)
    except (InvalidOperation, TypeError):
        raise ValueError(f"invalid decimal value: {s!r}") from None
    if not n.is_finite():
        raise ValueError(f"non-finite decimal value: {s!r}")
    # SysML scalar literals are emitted as ordinary decimal numerals.
    result = format(n, "f")
    if "." in result:
        result = result.rstrip("0").rstrip(".")
    return result or "0"


def emit_companion(spec: FormulaSpec, output_path: str | Path) -> CompanionManifest:
    """Write one deterministic package containing the complete specification graph."""
    # Validate the entire graph before writing any output. This rejects unknown
    # kinds, malformed identifiers, bad arities, dangling refs, and ill-typed
    # nodes rather than emitting invalid SysML text.
    validate_spec(spec)
    path = Path(output_path)
    lines = [f"package {_safe_id(spec.name)} {{", " private import ScalarValues::*;", " private import DSTL::*;"]
    lines.extend([
        f" item {_safe_id(spec.name)} : Specification {{",
        f"  attribute :>> sourceFile = {_quoted(spec.source_file)};",
        f"  attribute :>> sourceSha256 = {_quoted(spec.source_sha256)};",
        f"  attribute :>> stepDurationSeconds = {_number(spec.step_duration_seconds)};",
        f"  attribute :>> smoothingSharpness = {_number(spec.smoothing_sharpness)};",
    ])
    for node in spec.nodes:
        nid = _safe_id(node.id)
        lines.append(f"  item {nid} : {node.kind} {{")
        # Every typed node carries its unit where the library declares one.
        if node.kind in {"Signal", "Parameter", "Literal", "Add", "Sub", "Mul", "Div", "Abs"}:
            lines.append(f"   attribute :>> unitName = {_quoted(node.unit)};")
        if node.kind == "Signal":
            lines.append(f"   attribute :>> sourcePath = {_quoted(node.source_path)};")
            lines.append(f"   attribute :>> role = {_quoted(node.role)};")
        elif node.kind == "Parameter":
            if node.value is None: raise ValueError(f"Parameter {node.id} requires value")
            lines.append(f"   attribute :>> value = {_number(node.value)};")
            lines.append(f"   attribute :>> sourcePath = {_quoted(node.source_path)};")
            lines.append(f"   attribute :>> tunable = {'true' if node.tunable else 'false'};")
        elif node.kind == "Literal":
            if node.value is None: raise ValueError(f"Literal {node.id} requires value")
            lines.append(f"   attribute :>> value = {_number(node.value)};")
        elif node.kind == "Prop":
            lines.append(f"   attribute :>> sourcePath = {_quoted(node.source_path)};")
            lines.append(f"   attribute :>> role = {_quoted(node.role)};")
            lines.append(f"   attribute :>> sourceRequirement = {_quoted(node.source_requirement)};")
        elif node.kind in {"Le", "Ge", "Lt", "Gt"}:
            lines.append(f"   attribute :>> scale = {_number(node.scale)};")
            lines.append(f"   attribute :>> sourceRequirement = {_quoted(node.source_requirement)};")
        elif node.kind in {"Always", "Eventually", "Until"}:
            lines.append(f"   attribute :>> lowerSeconds = {_number(node.lower)};")
            lines.append(f"   attribute :>> upperSeconds = {_number(node.upper)};")
        refs = ("operand",) if node.kind in {"Abs", "Not", "Always", "Eventually", "Globally"} else ("left", "right") if node.kind in {"Add", "Sub", "Mul", "Div", "Le", "Ge", "Lt", "Gt", "And", "Or", "Until"} else ()
        if len(node.operands) != len(refs):
            raise ValueError(f"{node.kind} node {node.id} requires {len(refs)} operands")
        for field, target in zip(refs, node.operands):
            lines.append(f"   ref item :>> {field} = {_safe_id(target)};")
        lines.append("  }")
    lines += [f"  ref item :>> root = {_safe_id(spec.root)};", " }", "}", ""]
    content = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return CompanionManifest(str(path), spec.source_sha256, hashlib.sha256(content.encode("utf-8")).hexdigest())


def _safe_id(value: str) -> str:
    import re
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"invalid SysML identifier: {value!r}")
    return value
