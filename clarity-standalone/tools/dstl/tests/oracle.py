"""Small, independent scalar interpreter for inclusive-prefix STL semantics.

This intentionally uses ordinary Python numbers and explicit loops.  It does
not import the production parser, validator, compiler, or execution backend.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Mapping

from clarity_dstl.contracts import EvaluationResult, FormulaSpec, Trace


def _f(value: Any) -> float:
    """Read a scalar fixture/input value without retaining tensor machinery."""
    try:
        if hasattr(value, "detach"):
            value = value.detach().cpu().item()
        elif hasattr(value, "item"):
            value = value.item()
        result = float(value)
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError("expected a finite scalar") from exc
    if not math.isfinite(result):
        raise ValueError("nonfinite scalar")
    return result


def _ceil(x: Fraction) -> int:
    return -((-x.numerator) // x.denominator)


def _floor(x: Fraction) -> int:
    return x.numerator // x.denominator


def _window(node: Any, period: Fraction) -> tuple[int, int]:
    lo, hi = Fraction(node.lower), Fraction(node.upper)
    if lo < 0 or hi < lo:
        raise ValueError("invalid time window")
    first, last = _ceil(lo / period), _floor(hi / period)
    if first > last:
        raise ValueError("time window contains no trace value")
    return first, last


def _smooth(values: list[float], beta: float, *, is_min: bool) -> float:
    if not values:
        raise ValueError("empty reduction")
    signed = [-beta * x if is_min else beta * x for x in values]
    peak = max(signed)
    logsum = peak + math.log(sum(math.exp(x - peak) for x in signed))
    return -logsum / beta if is_min else logsum / beta


def oracle_evaluate(spec: FormulaSpec, trace: Trace,
                    parameters: Mapping[str, Any] | None = None,
                    at_index: int = 0) -> EvaluationResult:
    """Evaluate one root time using exact scalar and smooth STL semantics."""
    nodes = spec.node_map()
    period = Fraction(spec.step_duration_seconds)
    beta = _f(spec.smoothing_sharpness)
    if period <= 0 or beta <= 0 or at_index < 0:
        raise ValueError("step duration, sharpness, and index must be positive")
    params = parameters or {}
    for key in params:
        if key not in nodes or nodes[key].kind != "Parameter" or not nodes[key].tunable:
            raise ValueError(f"invalid parameter override: {key}")
        _f(params[key])
    times = [_f(x) for x in trace.timestamps]
    if not times or any(times[i] <= times[i - 1] for i in range(1, len(times))):
        raise ValueError("timestamps must be strictly increasing")
    h = float(period)
    if any(not math.isclose(times[i] - times[i - 1], h, rel_tol=1e-9, abs_tol=1e-12) for i in range(1, len(times))):
        raise ValueError("timestamps must lie on a uniform time grid")
    for key, raw in trace.signals.items():
        if key not in nodes or nodes[key].kind != "Signal":
            raise ValueError(f"unknown signal: {key}")
        if len(raw) != len(times):
            raise ValueError("signal length mismatch")
    if any(n.kind == "Signal" and n.id not in trace.signals for n in spec.nodes):
        raise ValueError("missing signal")

    # Maximal future offset of each subtree, computed from syntax rather than
    # by attempting evaluation and padding a short trace.
    horizons: dict[str, int] = {}
    def horizon(nid: str) -> int:
        if nid in horizons:
            return horizons[nid]
        n = nodes[nid]
        if n.kind == "Until":
            _, end = _window(n, period)
            left, right = n.operands
            # Both operands are evaluated at the witness, including end=0.
            result = end + max(horizon(left), horizon(right))
            horizons[nid] = result
            return result
        child = max((horizon(x) for x in n.operands), default=0)
        if n.kind in ("Always", "Eventually"):
            _, end = _window(n, period)
            child += end
        horizons[nid] = child
        return child
    if spec.root not in nodes:
        raise ValueError("unknown root")
    if at_index + horizon(spec.root) >= len(times):
        return EvaluationResult("insufficient_data", None, None, None, ())

    def val(nid: str, idx: int) -> float:
        n = nodes[nid]
        if n.kind == "Signal": return _f(trace.signals[nid][idx])
        if n.kind == "Parameter": return _f(params[nid] if nid in params else n.value)
        if n.kind == "Literal": return _f(n.value)
        a = val(n.operands[0], idx) if n.operands else 0.0
        if n.kind == "Abs": return abs(a)
        b = val(n.operands[1], idx)
        if n.kind == "Add": return a + b
        if n.kind == "Sub": return a - b
        if n.kind == "Mul": return a * b
        if n.kind == "Div":
            if b == 0: raise ValueError("division by zero")
            return a / b
        raise ValueError(f"not an expression: {n.kind}")

    def ev(nid: str, idx: int) -> tuple[bool, float, float]:
        n = nodes[nid]
        k = n.kind
        if k in ("Le", "Ge", "Lt", "Gt"):
            a, b = val(n.operands[0], idx), val(n.operands[1], idx)
            scale = _f(n.scale)
            if scale <= 0: raise ValueError("comparison scale must be positive")
            truth = {"Le": a <= b, "Ge": a >= b, "Lt": a < b, "Gt": a > b}[k]
            margin = {"Le": b-a, "Ge": a-b, "Lt": b-a, "Gt": a-b}[k] / scale
            return truth, margin, margin
        if k == "Not":
            t, e, s = ev(n.operands[0], idx); return not t, -e, -s
        if k in ("And", "Or"):
            x, y = ev(n.operands[0], idx), ev(n.operands[1], idx)
            is_min = k == "And"
            return (x[0] and y[0] if is_min else x[0] or y[0]), (min if is_min else max)(x[1], y[1]), _smooth([x[2], y[2]], beta, is_min=is_min)
        if k in ("Always", "Eventually"):
            lo, hi = _window(n, period)
            rows = [ev(n.operands[0], idx+j) for j in range(lo, hi+1)]
            is_min = k == "Always"
            return (all if is_min else any)(r[0] for r in rows), (min if is_min else max)(r[1] for r in rows), _smooth([r[2] for r in rows], beta, is_min=is_min)
        if k == "Until":
            lo, hi = _window(n, period)
            phi, psi = n.operands
            rows = []
            for j in range(lo, hi+1):
                # Inclusive prefix: even an immediate witness requires phi.
                prefix = [ev(phi, idx+i) for i in range(j+1)]
                right = ev(psi, idx+j)
                rows.append((right[0] and all(x[0] for x in prefix),
                             min([right[1], *[x[1] for x in prefix]]),
                             _smooth([right[2], *[x[2] for x in prefix]], beta, is_min=True)))
            return any(r[0] for r in rows), max(r[1] for r in rows), _smooth([r[2] for r in rows], beta, is_min=False)
        raise ValueError(f"not a formula: {k}")

    truth, exact, smooth = ev(spec.root, at_index)
    return EvaluationResult("ok", truth, exact, smooth, ())
