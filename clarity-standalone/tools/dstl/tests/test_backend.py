import json
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from clarity_dstl.contracts import FormulaSpec, Node, Trace
from clarity_dstl.backend import compile_spec, evaluate


def canonical():
    data=json.loads((Path(__file__).parent/'fixtures/canonical.json').read_text())
    return FormulaSpec.from_dict(data)


def trace(vals):
    return Trace(torch.arange(len(vals),dtype=torch.float64)*.1, {'theta':torch.tensor(vals,dtype=torch.float64)})


def test_canonical_exact_truth_and_tail_coverage():
    c=compile_spec(canonical())
    out=evaluate(c,trace([0,.1,.2]))
    assert out.status=='ok' and out.truth is True
    assert out.exact_robustness.item()==pytest.approx(.15/.35)
    assert evaluate(c,trace([0,.1])).status=='insufficient_data'


def test_equality_strict_truth_is_independent_of_zero_margin():
    s=canonical()
    # A single-step Le at equality has exactly zero margin and is true.
    s=FormulaSpec(**{**s.__dict__, 'nodes':tuple(n for n in s.nodes if n.id!='safe'), 'root':'balance'})
    out=evaluate(compile_spec(s),trace([.35]))
    assert out.truth is True and out.exact_robustness.item()==0
    ns=Node('strict','Lt',('angle','limit'),scale='1')
    s=FormulaSpec(**{**s.__dict__, 'nodes':s.nodes+(ns,), 'root':'strict'})
    out=evaluate(compile_spec(s),trace([.35]))
    assert out.truth is False and out.exact_robustness.item()==0


def test_inclusive_until_checks_left_at_immediate_witness_and_autograd():
    s=FormulaSpec('u','x','0'*64,'1',(
        Node('x','Signal',source_path='x'),Node('zero','Literal',value='0'),
        Node('p','Gt',('x','zero')),Node('q','Le',('x','zero')),
        Node('u','Until',('p','q'),lower='0',upper='2')),'u')
    x=torch.tensor([-1.,0.,2.],requires_grad=True)
    out=evaluate(compile_spec(s),Trace(torch.tensor([0.,1.,2.]),{'x':x}))
    # q holds immediately but p is false there; no witness satisfies both.
    assert out.truth is False
    assert out.exact_robustness.item()==pytest.approx(-1.)
    out.smooth_robustness.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_fractional_parameter_survives_integer_timestamps_and_list_inputs():
    s=canonical()
    nodes=tuple(n for n in s.nodes if n.id!='safe')
    s=FormulaSpec(**{**s.__dict__, 'step_duration_seconds':'1', 'nodes':nodes, 'root':'balance'})
    c=compile_spec(s)
    out=evaluate(c,Trace([0,1],{'theta':[0,0]}))
    assert out.exact_robustness.item()==pytest.approx(1.0)
    assert out.truth is True


def test_zero_width_until_requires_left_child_horizon():
    s=FormulaSpec('zero_until','x','0'*64,'1',(
        Node('x','Signal',source_path='x'),Node('z','Literal',value='0'),
        Node('p','Gt',('x','z')),Node('q','Ge',('x','z')),
        Node('left','Always',('p',),lower='0',upper='10'),
        Node('u','Until',('left','q'),lower='0',upper='0')),'u')
    c=compile_spec(s)
    assert c.horizon==10
    assert evaluate(c,Trace([0],{'x':[1.]})).status=='insufficient_data'
    x=torch.ones(11,requires_grad=True)
    out=evaluate(c,Trace(list(range(11)),{'x':x}))
    assert out.status=='ok' and out.truth is True
    out.smooth_robustness.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_invalid_parameter_and_nonfinite_division_raise():
    c=compile_spec(canonical())
    tr=Trace([0.,.1,.2],{'theta':[0.,0.,0.]})
    with pytest.raises(ValueError): evaluate(c,tr,{'limit':[.3]})
    with pytest.raises(ValueError): evaluate(c,tr,{'limit':float('nan')})
    s=FormulaSpec('divzero','x','0'*64,'1',(
        Node('x','Signal',source_path='x'),Node('z','Literal',value='0'),
        Node('q','Div',('x','z')),Node('bound','Literal',value='1'),
        Node('root','Le',('q','bound'))),'root')
    with pytest.raises(ValueError): evaluate(compile_spec(s),Trace([0],{'x':[1]}))


def test_parameter_override_and_finite_difference():
    s=canonical(); c=compile_spec(s)
    x=torch.tensor([.1,.1,.1],dtype=torch.float64,requires_grad=True)
    tr=Trace(torch.tensor([0.,.1,.2],dtype=torch.float64),{'theta':x})
    out=evaluate(c,tr,parameters={'limit':torch.tensor(.4,dtype=torch.float64)})
    out.smooth_robustness.backward(); grad=x.grad[0].item()
    eps=1e-5
    def f(v):
        return evaluate(c,Trace(torch.tensor([0.,.1,.2],dtype=torch.float64),{'theta':torch.tensor([v,.1,.1],dtype=torch.float64)}),{'limit':.4}).smooth_robustness.item()
    assert grad==pytest.approx((f(.1+eps)-f(.1-eps))/(2*eps),rel=1e-4,abs=1e-5)
    with pytest.raises(ValueError): evaluate(c,tr,parameters={'theta':.2})
    with pytest.raises(ValueError): evaluate(c,tr,parameters={'missing':.2})


def test_lower_window_does_not_evaluate_irrelevant_prefix_division():
    s=FormulaSpec('lazy_window','x','0'*64,'1',(
        Node('x','Signal',unit='1',source_path='x'),
        Node('d','Signal',unit='1',source_path='d'),
        Node('ratio','Div',('x','d'),unit='1'),
        Node('limit','Literal',value='1'),
        Node('predicate','Le',('ratio','limit')),
        Node('root','Always',('predicate',),lower='1',upper='1')),'root')
    tr=Trace([0,1,2],{'x':[1,0,0],'d':[0,1,1]})
    baseline_path=Path(__file__).parents[1]/'tests/fixtures/scalar_backend_reference.py'
    loader=importlib.util.spec_from_file_location('clarity_dstl._baseline_backend',baseline_path)
    baseline=importlib.util.module_from_spec(loader);sys.modules[loader.name]=baseline;loader.loader.exec_module(baseline)
    old=baseline.evaluate(baseline.compile_spec(s),tr)
    assert old.status=='ok' and old.truth is True and old.exact_robustness.item()==pytest.approx(1.)
    out=evaluate(compile_spec(s),tr)
    assert out.status=='ok' and out.truth is True and out.exact_robustness.item()==pytest.approx(1.)


def test_shifted_at_index_reads_only_demanded_suffix_and_matches_gradient():
    s=FormulaSpec('shifted_window','x','0'*64,'1',(
        Node('x','Signal',unit='1',source_path='x'),Node('d','Signal',unit='1',source_path='d'),
        Node('ratio','Div',('x','d'),unit='1'),Node('limit','Literal',value='1'),
        Node('predicate','Le',('ratio','limit')),
        Node('root','Always',('predicate',),lower='1',upper='1')),'root')
    x=torch.tensor([1.,1.,.2],dtype=torch.float64,requires_grad=True)
    d=torch.tensor([0.,0.,1.],dtype=torch.float64,requires_grad=True)
    out=evaluate(compile_spec(s),Trace([0,1,2],{'x':x,'d':d}),at_index=1)
    assert out.status=='ok' and out.truth is True and out.exact_robustness.item()==pytest.approx(.8)
    out.smooth_robustness.backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(d.grad).all()
    assert x.grad.tolist()==pytest.approx([0.,0.,-1.])
    assert d.grad.tolist()==pytest.approx([0.,0.,.2])


def test_shared_child_disjoint_demands_skip_zero_divisor_gap():
    s=FormulaSpec('disjoint_demands','x','0'*64,'1',(
        Node('x','Signal',unit='1',source_path='x'),Node('d','Signal',unit='1',source_path='d'),
        Node('ratio','Div',('x','d'),unit='1'),Node('limit','Literal',value='1'),
        Node('predicate','Le',('ratio','limit')),
        Node('first','Always',('predicate',),lower='0',upper='0'),
        Node('last','Always',('predicate',),lower='2',upper='2'),
        Node('root','And',('first','last'))),'root')
    x=torch.tensor([.1,0.,.2],dtype=torch.float64,requires_grad=True)
    d=torch.tensor([1.,0.,1.],dtype=torch.float64,requires_grad=True)
    out=evaluate(compile_spec(s),Trace([0,1,2],{'x':x,'d':d}))
    assert out.status=='ok' and out.truth is True and out.exact_robustness.item()==pytest.approx(.8)
    out.smooth_robustness.backward()
    assert x.grad[1].item()==0 and d.grad[1].item()==0
    assert torch.isfinite(x.grad).all() and torch.isfinite(d.grad).all()


def test_until_nonzero_bound_requires_left_through_last_witness():
    s=FormulaSpec('nested_until','x','0'*64,'1',(
        Node('x','Signal',source_path='x'),Node('z','Literal',value='0'),
        Node('p','Ge',('x','z')),
        Node('left','Always',('p',),lower='0',upper='2'),
        Node('u','Until',('left','p'),lower='1',upper='1')),'u')
    c=compile_spec(s)
    assert c.horizon==3
    assert evaluate(c,Trace([0,1,2],{'x':[1,1,1]})).status=='insufficient_data'
    out=evaluate(c,Trace([0,1,2,3],{'x':[1,1,1,-.5]}))
    assert out.truth is False and out.exact_robustness.item()==pytest.approx(-.5)


def test_until_saved_sysml_roundtrip_uses_inclusive_witness(tmp_path):
    from clarity_dstl.emit import emit_companion
    from clarity_dstl.parse import parse_companion
    s=FormulaSpec('inclusive_roundtrip','x.sysml','0'*64,'1',(
        Node('x','Signal',source_path='x'),Node('z','Literal',value='0'),
        Node('p','Gt',('x','z')),Node('q','Le',('x','z')),
        Node('u','Until',('p','q'),lower='0',upper='1')),'u')
    path=tmp_path/'inclusive.dstl.sysml'
    emit_companion(s,path)
    out=evaluate(compile_spec(parse_companion(path)),Trace([0,1],{'x':[1,-1]}))
    assert out.truth is False and out.exact_robustness.item()==pytest.approx(-1.)
