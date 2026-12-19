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
    horizons: Mapping[str, int]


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
        if n.kind in ('Prop', 'Globally'):
            raise ValueError(f"the PyTorch backend does not evaluate {n.kind} ({n.id}); "
                             "use the NumPy monitor (clarity_dstl.monitor)")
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
    return CompiledSpec(spec, nodes, period, windows, horizons[spec.root], horizons)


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
    total=len(tv)
    device=next(iter(signals.values())).device if signals else times.device
    # Propagate the root's exact discrete-time demand through the DAG. Keeping
    # sparse sets is essential: shared subexpressions can be needed at t=0 and
    # t=2 while their value at t=1 is irrelevant and may be undefined.
    # Parent-first topological order lets shared children collect the union of
    # all parent demands before propagating their own dependencies.
    postorder=[]; seen=set()
    def order_visit(i):
        if i in seen:return
        seen.add(i)
        for child in compiled.nodes[i].operands: order_visit(child)
        postorder.append(i)
    order_visit(compiled.spec.root)
    order=list(reversed(postorder))
    required={i:set() for i in order};required[compiled.spec.root].add(at_index)
    for i in order:
        n=compiled.nodes[i]; k=n.kind; req=required[i]
        if k in ('Add','Sub','Mul','Div','Abs','Le','Ge','Lt','Gt','And','Or','Not'):
            for child in n.operands: required[child].update(req)
        elif k in ('Always','Eventually'):
            lo,hi=compiled.windows[i]
            required[n.operands[0]].update(t+j for t in req for j in range(lo,hi+1))
        elif k=='Until':
            lo,hi=compiled.windows[i]
            required[n.operands[1]].update(t+j for t in req for j in range(lo,hi+1))
            required[n.operands[0]].update(t+j for t in req for j in range(hi+1))
    ordered={i:tuple(sorted(ix)) for i,ix in required.items()}
    positions={i:{t:j for j,t in enumerate(ix)} for i,ix in ordered.items()}
    cache={}
    def gather(child, times):
        pos=positions[child]
        child_times=ordered[child]
        if tuple(times)==child_times:
            return ev(child)
        if times and all(times[j]==times[0]+j for j in range(len(times))) and all(
                child_times[j]==child_times[0]+j for j in range(len(child_times))):
            start=pos[times[0]]
            return tuple(x[start:start+len(times)] for x in ev(child))
        ids=torch.tensor([pos[t] for t in times],dtype=torch.long,device=device)
        return tuple(x.index_select(0,ids) for x in ev(child))

    def reduce_windows(child, parent_times, lo, hi, kind):
        width=hi-lo+1
        out=[]
        # Bound temporary gather tensors for broad windows and large demand sets.
        batch_size=max(1,1048576//width)
        contiguous_parent=all(parent_times[j]==parent_times[0]+j for j in range(len(parent_times)))
        child_times=ordered[child]
        contiguous_child=all(child_times[j]==child_times[0]+j for j in range(len(child_times)))
        for start in range(0,len(parent_times),batch_size):
            batch=parent_times[start:start+batch_size]
            if contiguous_parent and contiguous_child:
                child_values=ev(child)
                begin=positions[child][batch[0]+lo]
                end=begin+len(batch)+width-1
                selected=tuple(x[begin:end] for x in child_values)
                exact,smooth,truth=(x.unfold(0,width,1) for x in selected)
            else:
                flat=[t+j for t in batch for j in range(lo,hi+1)]
                selected=gather(child,flat)
                exact,smooth,truth=(x.reshape(len(batch),width) for x in selected)
            if kind=='Always':
                out.append((torch.amin(exact,dim=1),-torch.logsumexp(-beta*smooth,dim=1)/beta,torch.all(truth,dim=1)))
            else:
                out.append((torch.amax(exact,dim=1),torch.logsumexp(beta*smooth,dim=1)/beta,torch.any(truth,dim=1)))
        return tuple(torch.cat([part[k] for part in out]) for k in range(3))

    def ev(i):
        if i in cache:return cache[i]
        n=compiled.nodes[i]; k=n.kind
        req=ordered[i]; count=len(req)
        if k=='Signal':
            if req and all(req[j]==req[0]+j for j in range(len(req))):
                v=signals[i][req[0]:req[-1]+1]
            else:
                ids=torch.tensor(req,dtype=torch.long,device=signals[i].device)
                v=signals[i].index_select(0,ids)
            ret=(v,v,v.to(torch.bool))
        elif k in ('Literal','Parameter'):
            q=params.get(i,float(n.value))
            value=torch.as_tensor(q,dtype=torch.float64,device=device).reshape(())
            v=value.expand(count); ret=(v,v,v.to(torch.bool))
        elif k in ('Add','Sub','Mul','Div'):
            a,b=(gather(o,req)[0] for o in n.operands)
            if k=='Div' and bool((b==0).any().item()): raise ValueError(f"division by zero in {n.id}")
            v={'Add':lambda:a+b,'Sub':lambda:a-b,'Mul':lambda:a*b,'Div':lambda:a/b}[k]()
            if not bool(torch.isfinite(v).all().item()): raise ValueError(f"nonfinite arithmetic result in {n.id}")
            ret=(v,v,v.to(torch.bool))
        elif k=='Abs':
            v=torch.abs(gather(n.operands[0],req)[0]);ret=(v,v,v.to(torch.bool))
        elif k in ('Le','Ge','Lt','Gt'):
            a,b=(gather(o,req)[0] for o in n.operands)
            sign=1 if k in ('Le','Lt') else -1
            exact=(b-a if sign==1 else a-b)/float(_number(n.scale,'scale'))
            truth=a<=b if k=='Le' else a>=b if k=='Ge' else a<b if k=='Lt' else a>b
            ret=(exact,exact,truth)
        elif k in ('And','Or'):
            a,b=(gather(o,req) for o in n.operands)
            if k=='And':
                exact=torch.minimum(a[0],b[0]); smooth=-torch.logaddexp(-beta*a[1],-beta*b[1])/beta; truth=a[2]&b[2]
            else:
                exact=torch.maximum(a[0],b[0]); smooth=torch.logaddexp(beta*a[1],beta*b[1])/beta; truth=a[2]|b[2]
            ret=(exact,smooth,truth)
        elif k=='Not':
            a=gather(n.operands[0],req); ret=(-a[0],-a[1],~a[2])
        elif k in ('Always','Eventually'):
            lo,hi=compiled.windows[i]
            ret=reduce_windows(n.operands[0],req,lo,hi,k)
        elif k=='Until':
            lo,hi=compiled.windows[i]
            exact_best=smooth_max_log=truth_any=None
            prefix_exact=prefix_logsum=prefix_truth=None
            for j in range(hi+1):
                # Inclusive prefix [t,t+j]: phi must hold at the witness too.
                phi=gather(n.operands[0],tuple(t+j for t in req))
                prefix_exact=phi[0] if prefix_exact is None else torch.minimum(prefix_exact,phi[0])
                term=-beta*phi[1]
                prefix_logsum=term if prefix_logsum is None else torch.logaddexp(prefix_logsum,term)
                prefix_truth=phi[2] if prefix_truth is None else prefix_truth&phi[2]
                if j>=lo:
                    psi=gather(n.operands[1],tuple(t+j for t in req))
                    candidate=(torch.minimum(prefix_exact,psi[0]),
                               -torch.logaddexp(prefix_logsum,-beta*psi[1])/beta,
                               prefix_truth & psi[2])
                    exact_best=candidate[0] if exact_best is None else torch.maximum(exact_best,candidate[0])
                    term=beta*candidate[1]
                    smooth_max_log=term if smooth_max_log is None else torch.logaddexp(smooth_max_log,term)
                    truth_any=candidate[2] if truth_any is None else truth_any|candidate[2]
            ret=(exact_best,smooth_max_log/beta,truth_any)
        else: raise AssertionError(k)
        cache[i]=ret
        return ret
    result=ev(compiled.spec.root)
    exact,smooth,truth=(v[0] for v in result)
    if not bool(torch.isfinite(exact).all().item()) or not bool(torch.isfinite(smooth).all().item()):
        raise ValueError("nonfinite robustness result")
    return EvaluationResult('ok',bool(truth.item()),exact,smooth,())
