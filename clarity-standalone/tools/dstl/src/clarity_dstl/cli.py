"""Command line tools for producing and evaluating DSTL companions."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

from . import bindings
from .bindings.common import resolve_bindings
from .contracts import Trace
from .emit import emit_companion
from .parse import parse_companion
from .validate import validate_sysml


class _CLIParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(f"invalid command arguments: {message}")


def _parser() -> argparse.ArgumentParser:
    p = _CLIParser(prog="clarity-dstl")
    sub = p.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate a companion from an original source model")
    gen.add_argument("model", type=Path)
    gen.add_argument("--kind", default=bindings.GENERIC, choices=(bindings.GENERIC,))
    gen.add_argument("--output", required=True, type=Path)
    gen.add_argument("--horizon")
    val = sub.add_parser("validate", help="check source bindings and run the official SysML validator")
    val.add_argument("companion", type=Path)
    val.add_argument("--source", required=True, type=Path)
    val.add_argument("--kind", choices=(bindings.GENERIC,), help="generic SysML binding (default: detect the original model)")
    val.add_argument("--library", action="append", default=[], type=Path)
    ev = sub.add_parser("evaluate", help="evaluate an existing companion on a trace")
    ev.add_argument("companion", type=Path)
    ev.add_argument("--source", required=True, type=Path)
    ev.add_argument("--kind", choices=(bindings.GENERIC,), help="generic SysML binding (default: detect the original model)")
    ev.add_argument("--trace", required=True, type=Path)
    ev.add_argument("--parameters", type=Path)
    ev.add_argument("--gradient", action="append", default=[])
    ev.add_argument("--library", action="append", default=[], type=Path)
    return p


def _json(value: object) -> None:
    print(json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")))


def _load_json(path: Path, label: str):
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"non-finite JSON number {x}")))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid {label} JSON: {exc}") from None


def _resolve_file(companion: Path, source: Path, libraries: Sequence[Path], kind: str | None = None):
    kind = kind or bindings.detect_model(source)
    spec = parse_companion(companion, tuple(libraries))
    resolved = resolve_bindings(spec, source, kind)
    return kind, spec, resolved


def _library_paths(libraries: Sequence[Path]) -> tuple[Path, ...]:
    if libraries:
        return tuple(libraries)
    return (Path(__file__).resolve().parents[2] / "sysml" / "DSTL.sysml",)


def _validate(companion: Path, source: Path, libraries: Sequence[Path], kind: str | None = None):
    library_paths = _library_paths(libraries)
    _, spec, resolved = _resolve_file(companion, source, library_paths, kind)
    result = validate_sysml(companion, library_paths)
    if not result.valid:
        details = "; ".join(result.diagnostics) or f"validator exited with status {result.exit_code}"
        raise ValueError(f"official SysML validation failed: {details}")
    return spec, resolved, result


def _finite_number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite JSON number")
    try:
        converted = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{label} must be a finite JSON number") from None
    if not math.isfinite(converted):
        raise ValueError(f"{label} must be a finite JSON number")
    return converted


def _run(args) -> dict:
    if args.command == "generate":
        detected = args.kind if args.kind == bindings.GENERIC else bindings.detect_model(args.model)
        if detected != args.kind:
            raise ValueError(f"model package is {detected}, not requested kind {args.kind}")
        facts = bindings.extract_model(args.model, model_kind=args.kind, horizon_seconds=args.horizon)
        binding = bindings.get_binding(args.kind)
        spec = binding.build_spec(facts)
        manifest = emit_companion(spec, args.output)
        return {"status": "ok", "command": "generate", "kind": args.kind, "output": str(Path(manifest.path).resolve()), "source_sha256": manifest.source_sha256, "content_sha256": manifest.content_sha256}
    if args.command == "validate":
        spec, resolved, result = _validate(args.companion, args.source, args.library, args.kind)
        return {"status": "valid", "command": "validate", "kind": resolved.facts.task.get("model_kind") or bindings.detect_model(args.source), "source_sha256": resolved.facts.source_sha256, "specification": spec.name, "validator_exit_code": result.exit_code}
    if args.command == "evaluate":
        import torch
        from .backend import compile_spec, evaluate
        spec, resolved, _ = _validate(args.companion, args.source, args.library, args.kind)
        raw_trace = _load_json(args.trace, "trace")
        if not isinstance(raw_trace, dict) or set(raw_trace) != {"timestamps", "signals"} or not isinstance(raw_trace["signals"], dict):
            raise ValueError("trace JSON must be an object with timestamps and signals fields")
        timestamps = [_finite_number(x, "timestamp") for x in raw_trace["timestamps"]] if isinstance(raw_trace["timestamps"], list) else None
        if timestamps is None:
            raise ValueError("trace timestamps must be an array")
        signals = {key: [_finite_number(x, f"signal {key}") for x in values] if isinstance(values, list) else None for key, values in raw_trace["signals"].items()}
        if any(v is None for v in signals.values()):
            raise ValueError("each trace signal must be an array")
        overrides = {}
        if args.parameters:
            raw_params = _load_json(args.parameters, "parameter override")
            if not isinstance(raw_params, dict):
                raise ValueError("parameter override JSON must be an object keyed by Parameter node ID")
            for name, value in raw_params.items():
                if name not in spec.node_map() or spec.node_map()[name].kind != "Parameter" or not spec.node_map()[name].tunable:
                    raise ValueError(f"unauthorized parameter override: {name}")
                overrides[name] = torch.tensor(_finite_number(value, f"parameter {name}"), dtype=torch.float64)
        gradients = {}
        for name in args.gradient:
            if name in gradients:
                raise ValueError(f"duplicate --gradient parameter: {name}")
            node = spec.node_map().get(name)
            if node is None or node.kind != "Parameter" or not node.tunable:
                raise ValueError(f"--gradient requires a declared tunable Parameter node: {name}")
            if name not in overrides:
                overrides[name] = torch.tensor(float(node.value), dtype=torch.float64)
            overrides[name].requires_grad_(True)
            gradients[name] = overrides[name]
        compiled = compile_spec(spec)
        result = evaluate(compiled, Trace(timestamps, signals), overrides)
        out = {"status": result.status, "command": "evaluate", "truth": result.truth,
               "exact_robustness": None if result.exact_robustness is None else float(result.exact_robustness.detach().cpu()),
               "smooth_robustness": None if result.smooth_robustness is None else float(result.smooth_robustness.detach().cpu()),
               "diagnostics": list(result.diagnostics), "source_sha256": resolved.facts.source_sha256,
               "specification": spec.name, "gradients": {}}
        out["gradient_of"] = "smooth_robustness"
        if gradients:
            if result.status != "ok":
                raise ValueError("cannot compute gradients without a complete trace")
            if result.smooth_robustness.requires_grad:
                derivs = torch.autograd.grad(result.smooth_robustness, list(gradients.values()), allow_unused=True)
            else:
                derivs = (None,) * len(gradients)
            out["gradients"] = {name: 0.0 if d is None else float(d.detach().cpu()) for name, d in zip(gradients, derivs)}
        return out
    raise ValueError("unknown command")


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        result = _run(args)
        _json(result)
        return 0
    except (ValueError, OSError, TypeError, RuntimeError) as exc:
        _json({"status": "error", "error": str(exc)})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
