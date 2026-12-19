"""Differentiable bounded-time STL execution."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
from typing import Any, Mapping

import torch

from .contracts import (ARITY, EXPR_KINDS, FORMULA_KINDS, EvaluationResult,
                        FormulaSpec, ResolvedSpec, Trace)
from .parse import validate_spec


@dataclass(frozen=True)
class CompiledSpec:
    spec: FormulaSpec
    nodes: Mapping[str, Any]
    period: Fraction
    windows: Mapping[str, tuple[int, int]]
    horizon: int


def _number(value: Any, label: str) -> Decimal:
    try:
        n = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError(f"{label} must be a finite number") from None
    if not n.is_finite():
        raise ValueError(f"{label} must be finite")
    return n


def _ticks(seconds: Any, period: Fraction, *, upper: bool) -> int:
    f = Fraction(_number(seconds, "window bound")) / period
    return math.floor(f) if upper else math.ceil(f)


def compile_spec(spec: FormulaSpec | ResolvedSpec) -> CompiledSpec:
    if isinstance(spec, ResolvedSpec):
        spec = spec.spec
    if not isinstance(spec, FormulaSpec):
        raise ValueError("expected FormulaSpec or ResolvedSpec")
    validate_spec(spec)
    if spec.schema_version != 1:
        raise ValueError("unsupported schema version")
    try:
        if len(spec.source_sha256) != 64 or any(c not in '0123456789abcdefABCDEF' for c in spec.source_sha256):
            raise ValueError("source_sha256 must be 64 hexadecimal characters")
        period_d = _number(spec.step_duration_seconds, "step duration")
        beta_d = _number(spec.smoothing_sharpness, "smoothing sharpness")
        if period_d <= 0 or beta_d <= 0:
            raise ValueError("step duration and smoothing sharpness must be positive")
        period = Fraction(period_d)
    except (AttributeError, TypeError):
        raise ValueError("malformed specification") from None
    nodes = {}
    windows = {}
    for n in spec.nodes:
        if not n.id or not n.id.isidentifier() or n.id in nodes:
            raise ValueError(f"invalid or duplicate node id: {n.id!r}")
        if n.kind not in ARITY or len(n.operands) != ARITY[n.kind]:
            raise ValueError(f"invalid kind or arity for {n.id}")
        if n.kind in ('Signal', 'Parameter', 'Literal') and n.operands:
            raise ValueError(f"unexpected operands for {n.id}")
        if n.kind == 'Parameter':
            if n.value is None: raise ValueError(f"parameter {n.id} has no value")
            _number(n.value, f"parameter {n.id}")
        if n.kind == 'Literal':
            if n.value is None: raise ValueError(f"literal {n.id} has no value")
            _number(n.value, f"literal {n.id}")
        if n.kind in ('Le','Ge','Lt','Gt'):
            scale = _number(n.scale, f"scale for {n.id}")
            if scale <= 0: raise ValueError(f"scale for {n.id} must be positive")
        if n.kind in ('Always','Eventually','Until'):
            lo, hi = _number(n.lower, f"lower window for {n.id}"), _number(n.upper, f"upper window for {n.id}")
            if lo < 0 or hi < lo: raise ValueError(f"invalid window for {n.id}")
            # Contract conversion is ceil(a/h), floor(b/h).
            a = math.ceil(Fraction(lo) / period)
            b = math.floor(Fraction(hi) / period)
            if a > b: raise ValueError(f"window for {n.id} contains no trace value")
            windows[n.id] = (a,b)
        nodes[n.id] = n
    if spec.root not in nodes or nodes[spec.root].kind not in FORMULA_KINDS:
        raise ValueError("root must reference a formula node")
    for n in nodes.values():
        for op in n.operands:
            if op not in nodes: raise ValueError(f"unresolved reference {op!r} in {n.id}")
        if n.kind in ('And','Or','Until') and any(nodes[o].kind not in FORMULA_KINDS for o in n.operands):
            raise ValueError(f"{n.kind} operands must be formulas")
        if n.kind in ('Not','Always','Eventually') and nodes[n.operands[0]].kind not in FORMULA_KINDS:
            raise ValueError(f"{n.kind} operand must be a formula")
        if n.kind in ('Le','Ge','Lt','Gt') and any(nodes[o].kind not in EXPR_KINDS for o in n.operands):
            raise ValueError("comparison operands must be expressions")
        if n.kind in ('Add','Sub','Mul','Div','Abs') and any(nodes[o].kind not in EXPR_KINDS for o in n.operands):
            raise ValueError("arithmetic operands must be expressions")
        if n.kind in ('Add','Sub'):
            if nodes[n.operands[0]].unit != nodes[n.operands[1]].unit or n.unit != nodes[n.operands[0]].unit:
                raise ValueError(f"unit mismatch in {n.kind} node {n.id}")
        if n.kind == 'Abs' and n.unit != nodes[n.operands[0]].unit:
            raise ValueError(f"Abs must preserve its operand unit: {n.id}")
        if n.kind in ('Le','Ge','Lt','Gt') and nodes[n.operands[0]].unit != nodes[n.operands[1]].unit:
            raise ValueError(f"comparison unit mismatch in {n.id}")
        if n.kind in ('Mul','Div'):
            u1,u2=nodes[n.operands[0]].unit,nodes[n.operands[1]].unit
            if n.kind=='Mul':
                if u1 != '1' and u2 != '1': raise ValueError(f"only dimensionless multiplication is supported: {n.id}")
                expected=u2 if u1=='1' else u1
            else:
                if u2=='1': expected=u1
                elif u1==u2: expected='1'
                else: raise ValueError(f"only dimensionless denominator or matching units are supported: {n.id}")
            if n.unit != expected: raise ValueError(f"unit mismatch in {n.kind} node {n.id}")
    state, horizons = {}, {}
    def visit(i):
        if state.get(i) == 1: raise ValueError("cyclic formula graph")
        if state.get(i) == 2: return horizons[i]
        state[i] = 1; n=nodes[i]; hs=[visit(o) for o in n.operands]
        h=max(hs, default=0)
        if n.kind in ('Always','Eventually'): h += windows[i][1]
        elif n.kind == 'Until':
            b=windows[i][1]
            h=max(hs)+b  # Both operands are required through the witness.
        horizons[i]=h;state[i]=2;return h
    for i in nodes: visit(i)
    return CompiledSpec(spec, nodes, period, windows, horizons[spec.root])


def evaluate(compiled: CompiledSpec, trace: Trace, parameters: Mapping[str, Any] | None = None,
             at_index: int = 0) -> EvaluationResult:
    if not isinstance(compiled, CompiledSpec): raise ValueError("expected CompiledSpec")
    params = dict(parameters or {})
    for k in params:
        if k not in compiled.nodes or compiled.nodes[k].kind != 'Parameter' or not compiled.nodes[k].tunable:
            raise ValueError(f"unauthorized parameter override: {k}")
        try:
            p=torch.as_tensor(params[k], dtype=torch.float64)
            if p.ndim != 0 or not bool(torch.isfinite(p).item()): raise ValueError(f"parameter override {k} must be a finite scalar")
        except (TypeError, RuntimeError, ValueError) as e:
            if isinstance(e, ValueError) and str(e).startswith('parameter override'): raise
            raise ValueError(f"parameter override {k} must be a finite scalar") from None
    try:
        times = torch.as_tensor(trace.timestamps, dtype=torch.float64)
        if times.ndim != 1 or times.numel() == 0 or not torch.isfinite(times).all(): raise ValueError("timestamps must be a finite vector")
        tv = [float(x) for x in times]
        dt=float(compiled.period)
        if any(tv[i] <= tv[i-1] for i in range(1,len(tv))): raise ValueError("timestamps must strictly increase")
        if len(tv)>1:
            if any(not math.isclose(tv[i]-tv[i-1],dt,rel_tol=1e-7,abs_tol=1e-9) for i in range(1,len(tv))): raise ValueError("timestamps must match step duration")
        if any(not math.isclose(t, round(t/dt)*dt, rel_tol=1e-7, abs_tol=1e-9) for t in tv): raise ValueError("timestamps must be aligned")
        if not isinstance(at_index,int) or at_index<0 or at_index>=len(tv): raise ValueError("at_index out of range")
        if not isinstance(trace.signals, Mapping): raise ValueError("signals must be a mapping")
        signals={}
        expected_signals={i for i,n in compiled.nodes.items() if n.kind=='Signal'}
        if set(trace.signals) != expected_signals: raise ValueError("trace signal keys must exactly match Signal node IDs")
        for i,n in compiled.nodes.items():
            if n.kind=='Signal':
                if i not in trace.signals: raise ValueError(f"missing signal {i}")
                x=torch.as_tensor(trace.signals[i], dtype=torch.float64)
                if x.ndim != 1 or x.numel()!=len(tv) or not torch.isfinite(x).all(): raise ValueError(f"malformed signal {i}")
                signals[i]=x
    except (TypeError, RuntimeError, AttributeError) as e:
        raise ValueError(f"malformed trace: {e}") from None
    if at_index+compiled.horizon>=len(tv): return EvaluationResult('insufficient_data',None,None,None,())
    beta=float(_number(compiled.spec.smoothing_sharpness,'smoothing sharpness'))
    cache={}
    def smooth_min(xs): return -torch.logsumexp(-beta*torch.stack(xs),dim=0)/beta
    def smooth_max(xs): return torch.logsumexp(beta*torch.stack(xs),dim=0)/beta
    def ev(i,t):
        key=(i,t)
        if key in cache:return cache[key]
        n=compiled.nodes[i]; k=n.kind
        if k=='Signal': v=signals[i][t]; ret=(v,v)
        elif k in ('Literal','Parameter'):
            q=params.get(i,float(n.value)); v=torch.as_tensor(q,dtype=torch.float64,device=signals[next(iter(signals))].device if signals else times.device); ret=(v,v)
        elif k in ('Add','Sub','Mul','Div'):
            a=ev(n.operands[0],t)[0]; b=ev(n.operands[1],t)[0]
            if k=='Div' and bool((b==0).any().item()): raise ValueError(f"division by zero in {n.id}")
            v={'Add':lambda:a+b,'Sub':lambda:a-b,'Mul':lambda:a*b,'Div':lambda:a/b}[k]()
            if not bool(torch.isfinite(v).all().item()): raise ValueError(f"nonfinite arithmetic result in {n.id}")
            ret=(v,v)
        elif k=='Abs': v=torch.abs(ev(n.operands[0],t)[0]);ret=(v,v)
        elif k in ('Le','Ge','Lt','Gt'):
            a=ev(n.operands[0],t)[0]; b=ev(n.operands[1],t)[0]; sign=1 if k in ('Le','Lt') else -1
            exact=(b-a if sign==1 else a-b)/float(_number(n.scale,'scale'))
            truth=bool((a<=b if k=='Le' else a>=b if k=='Ge' else a<b if k=='Lt' else a>b).item())
            ret=(exact,exact,truth)
        else:
            ret=None
        if k in ('And','Or'):
            a,b=(ev(o,t) for o in n.operands); take=min if k=='And' else max; sm=smooth_min if k=='And' else smooth_max
            ret=(take(a[0],b[0]),sm([a[1],b[1]]),a[2] and b[2] if k=='And' else a[2] or b[2])
        elif k=='Not':
            a=ev(n.operands[0],t);ret=(-a[0],-a[1],not a[2])
        elif k in ('Always','Eventually'):
            lo,hi=compiled.windows[i]; vals=[ev(n.operands[0],t+j) for j in range(lo,hi+1)]; take=min if k=='Always' else max; sm=smooth_min if k=='Always' else smooth_max
            ret=(take(x[0] for x in vals),sm([x[1] for x in vals]),all(x[2] for x in vals) if k=='Always' else any(x[2] for x in vals))
        elif k=='Until':
            lo,hi=compiled.windows[i]; exact_candidates=[]; smooth_max_acc=None; truth_any=False
            prefix_exact=None; prefix_logsum=None; prefix_truth=True
            for j in range(0,hi+1):
                phi=ev(n.operands[0],t+j)
                prefix_exact=phi[0] if prefix_exact is None else min(prefix_exact,phi[0])
                term=-beta*phi[1]
                prefix_logsum=term if prefix_logsum is None else torch.logaddexp(prefix_logsum,term)
                prefix_truth=prefix_truth and phi[2]
                if j>=lo:
                    psi=ev(n.operands[1],t+j)
                    candidate_exact=min(prefix_exact,psi[0])
                    logsum=torch.logaddexp(prefix_logsum,-beta*psi[1])
                    candidate_smooth=-logsum/beta
                    candidate_truth=prefix_truth and psi[2]
                    exact_candidates.append(candidate_exact)
                    term=beta*candidate_smooth
                    smooth_max_acc=term if smooth_max_acc is None else torch.logaddexp(smooth_max_acc,term)
                    truth_any=truth_any or candidate_truth
            ret=(max(exact_candidates),smooth_max_acc/beta,truth_any)
        cache[key]=ret;return ret
    result=ev(compiled.spec.root,at_index)
    return EvaluationResult('ok',result[2],result[0],result[1],())
