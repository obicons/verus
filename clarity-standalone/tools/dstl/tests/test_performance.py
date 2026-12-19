"""Full-horizon motor/reactor shape performance and differentiability checks."""
import torch

from clarity_dstl.backend import compile_spec, evaluate
from clarity_dstl.contracts import FormulaSpec, Node, Trace


def _motor():
    n=(Node('speed','Signal',unit='rad/s',source_path='plant.speed'),
       Node('current','Signal',unit='A',source_path='plant.current'),
       Node('target','Parameter',value='1',unit='rad/s',source_path='plant.target',tunable=True),
       Node('imax','Parameter',value='10',unit='A',source_path='plant.imax'),
       Node('tol','Literal',value='0.1',unit='rad/s'),
       Node('abs_speed','Abs',('speed',),unit='rad/s'),
       Node('err','Sub',('abs_speed','target'),unit='rad/s'),
       Node('abs_err','Abs',('err',),unit='rad/s'),
       Node('track','Le',('abs_err','tol'),scale='0.1'),
       Node('current_safe','Le',('current','imax'),scale='10'),
       Node('safety','Always',('current_safe',),upper='10000'),
       Node('hold','Always',('track',),lower='9000',upper='10000'),
       Node('root','And',('safety','hold')))
    return FormulaSpec('motor_shape','motor.sysml','1'*64,'1',n,'root','10')


def _reactor():
    n=(Node('x','Signal',unit='mol/L',source_path='reactor.x'),
       Node('target','Parameter',value='1',unit='mol/L',source_path='reactor.target',tunable=True),
       Node('tol','Literal',value='0.1',unit='mol/L'),
       Node('err','Sub',('x','target'),unit='mol/L'),
       Node('abs_err','Abs',('err',),unit='mol/L'),
       Node('track','Le',('abs_err','tol'),scale='0.1'),
       Node('safe','Le',('x','target'),scale='1'),
       Node('safety','Always',('safe',),upper='2000'),
       Node('hold','Always',('track',),upper='20'),
       Node('done','Eventually',('hold',),upper='1980'),
       Node('root','And',('safety','done')))
    return FormulaSpec('reactor_shape','reactor.sysml','2'*64,'1',n,'root','10')


def _run(spec, signal, timestamps):
    x=torch.as_tensor(signal,dtype=torch.float64).clone().detach().requires_grad_(True)
    out=evaluate(compile_spec(spec),Trace(timestamps,{'speed' if spec.name=='motor_shape' else 'x':x,
        **({'current':torch.zeros_like(x)} if spec.name=='motor_shape' else {})}))
    assert out.status=='ok'
    out.smooth_robustness.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    return out


def test_motor_10000_interval_final_hold_forward_backward():
    t=torch.arange(10001,dtype=torch.int64)
    out=_run(_motor(),torch.ones(10001),t)
    assert out.truth is True


def test_reactor_2000_interval_deadline_and_hold_forward_backward():
    t=torch.arange(2001,dtype=torch.int64)
    out=_run(_reactor(),torch.ones(2001),t)
    assert out.truth is True
