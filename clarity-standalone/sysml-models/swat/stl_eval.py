"""Evaluate the SWaT model's requirements, STL ones included, over a sampled trace.

A small sample-based evaluator for the expressions CLARITY's parser builds
(sysml_parser.TemporalExpr and the Boolean/arithmetic nodes), with the semantics of
tools/dstl/sysml/STL.sysml: bounds in seconds from the time of evaluation, both ends
included; until(a, b, h, g) holds when g holds at some time in [t+a, t+b] and h holds
from t up to and including that time. A requirement holds at every time of the trace
(its kind's outer "always"); a time is decided only if its windows end within the trace.

The DSTL companion and monitor (tools/dstl) need a pipeline model with a #Neural
controller; this evaluator serves the simulation-only SWaT model.
"""
from __future__ import annotations

import math

import numpy as np

from sysml_parser import (BinaryExpr, LiteralExpr, RefExpr, TemporalExpr, UnaryExpr,
                          is_temporal)


def _seconds(expr) -> float:
    if isinstance(expr, LiteralExpr) and isinstance(expr.value, (int, float)):
        return float(expr.value)
    raise ValueError(f"STL bound must be a literal number of seconds: {expr!r}")


def horizon(expr) -> float:
    """The future depth of an expression, in seconds."""
    if isinstance(expr, TemporalExpr):
        return _seconds(expr.upper) + max(horizon(c) for c in expr.conditions)
    if isinstance(expr, BinaryExpr):
        return max(horizon(expr.left), horizon(expr.right))
    if isinstance(expr, UnaryExpr):
        return horizon(expr.operand)
    return 0.0


def _window_any(x: np.ndarray, a: int, b: int) -> np.ndarray:
    """out[t] = any(x[t+a .. t+b]), with indices past the end treated as false."""
    n = len(x)
    c = np.concatenate([[0], np.cumsum(x, dtype=np.int64)])
    lo = np.minimum(np.arange(n) + a, n)
    hi = np.minimum(np.arange(n) + b + 1, n)
    return (c[hi] - c[lo]) > 0


def evaluate(expr, signals: dict[str, np.ndarray], step: float = 1.0) -> np.ndarray:
    """The expression's value at every sample. `signals` maps 'TAG.attr' to arrays."""
    if isinstance(expr, LiteralExpr):
        n = len(next(iter(signals.values())))
        return np.full(n, expr.value)
    if isinstance(expr, RefExpr):
        path = expr.path[1:] if len(expr.path) == 3 else expr.path   # drop the subject 's'
        return signals[".".join(path)]
    if isinstance(expr, UnaryExpr):
        x = evaluate(expr.operand, signals, step)
        return ~x.astype(bool) if expr.op == "not" else -x
    if isinstance(expr, BinaryExpr):
        l, r = evaluate(expr.left, signals, step), evaluate(expr.right, signals, step)
        op = expr.op
        if op == "implies":
            return ~l.astype(bool) | r.astype(bool)
        if op in ("and", "or"):
            return (np.logical_and if op == "and" else np.logical_or)(l, r)
        return {"==": np.equal, "<": np.less, "<=": np.less_equal, ">": np.greater,
                ">=": np.greater_equal, "+": np.add, "-": np.subtract,
                "*": np.multiply, "/": np.divide}[op](l, r)
    if isinstance(expr, TemporalExpr):
        a = int(round(_seconds(expr.lower) / step))
        b = int(round(_seconds(expr.upper) / step))
        conds = [evaluate(c, signals, step).astype(bool) for c in expr.conditions]
        if expr.op == "eventually":
            return _window_any(conds[0], a, b)
        if expr.op == "always":
            return ~_window_any(~conds[0], a, b)
        # until: goal at some t' in [t+a, t+b] with hold on [t, t'].
        hold, goal = conds
        n = len(hold)
        # first index >= t where hold fails (n if none)
        fail = np.where(~hold, np.arange(n), n)
        first_fail = np.minimum.accumulate(fail[::-1])[::-1]
        c = np.concatenate([[0], np.cumsum(goal, dtype=np.int64)])
        t = np.arange(n)
        lo = np.minimum(t + a, n)
        hi = np.minimum(np.minimum(t + b + 1, first_fail), n)   # hold must hold at t' too
        return (c[np.maximum(hi, lo)] - c[lo]) > 0
    raise ValueError(f"cannot evaluate {expr!r}")


def report(parser, signals: dict[str, np.ndarray], step: float = 1.0,
           kinds=("Obligation",)) -> list[dict]:
    """Per requirement of the given kinds: the decided times, how many fail, the first."""
    rows = []
    for req in parser.parsed_requirements:
        if not req.metadata or req.metadata[0] not in kinds:
            continue
        values = evaluate(req.expression, signals, step).astype(bool)
        decided = len(values) - int(math.ceil(horizon(req.expression) / step))
        values = values[:max(decided, 0)]
        failed = np.flatnonzero(~values)
        rows.append({"requirement": req.name, "temporal": is_temporal(req.expression),
                     "decided": int(len(values)), "failed": int(len(failed)),
                     "first_failure_s": float(failed[0] * step) if len(failed) else None})
    return rows
