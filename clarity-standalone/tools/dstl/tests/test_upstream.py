"""Differential checks against the pinned reference runtime where compatible."""
import torch
import vehicle_stl
from clarity_dstl.contracts import FormulaSpec,Node,Trace
from clarity_dstl.backend import compile_spec,evaluate

def test_downloaded_runtime_matches_compatible_exact_and_smooth_windows():
    torch.manual_seed(20261027)
    for operator,kind in ((vehicle_stl.Always,'Always'),(vehicle_stl.Eventually,'Eventually')):
        for lower,upper in ((0,3),(1,3)):
            spec=FormulaSpec('comparison','fixture.sysml','0'*64,'1',(
                Node('signal','Signal',source_path='fixture.signal'),
                Node('zero','Literal',value='0'),Node('margin','Ge',('signal','zero')),
                Node('root_node',kind,('margin',),lower=str(lower),upper=str(upper))),
                'root_node',smoothing_sharpness='10')
            compiled=compile_spec(spec)
            for _ in range(16):
                signal=torch.randn(5,dtype=torch.float32)
                ours=evaluate(compiled,Trace([0,1,2,3,4],{'signal':signal}))
                exact=operator(interval=[lower,upper])(signal)[0]
                smooth=operator(interval=[lower,upper],semantics=vehicle_stl.logsumexp(10.))(signal)[0]
                assert abs(float(ours.exact_robustness)-float(exact))<2e-6
                assert abs(float(ours.smooth_robustness)-float(smooth))<2e-6


def _until_spec(lower, upper):
    return FormulaSpec('until_comparison','fixture.sysml','0'*64,'1',(
        Node('p','Signal',source_path='fixture.p'),
        Node('q','Signal',source_path='fixture.q'),
        Node('zero','Literal',value='0'),
        Node('left_margin','Ge',('p','zero')),
        Node('right_margin','Ge',('q','zero')),
        Node('root_node','Until',('left_margin','right_margin'),
             lower=str(lower),upper=str(upper))),
        'root_node',smoothing_sharpness='10')


def test_until_matches_pinned_runtime_at_switch_and_immediate_witness():
    for p, q, interval, expected in (
        ([.5,-.5],[-1.,.5],[0,1],-.5),
        ([-.5],[.5],[0,0],-.5),
        ([.5],[.25],[0,0],.25),
        ([.5,0.],[-1.,.5],[1,1],0.),
    ):
        p=torch.tensor(p,dtype=torch.float64)
        q=torch.tensor(q,dtype=torch.float64)
        ours=evaluate(compile_spec(_until_spec(*interval)),
                      Trace(list(range(len(p))),{'p':p,'q':q}))
        exact=vehicle_stl.Until(interval=interval)((p,q))[0]
        smooth=vehicle_stl.Until(interval=interval,semantics=vehicle_stl.logsumexp(10.))((p,q))[0]
        assert abs(float(exact)-expected)<1e-12
        assert abs(float(ours.exact_robustness)-float(exact))<1e-12
        assert abs(float(ours.smooth_robustness)-float(smooth))<1e-12
        assert ours.truth is (expected>=0)


def test_until_random_exact_smooth_and_gradients_match_pinned_runtime():
    generator=torch.Generator().manual_seed(20261028)
    for lower,upper in ((0,0),(0,3),(1,3),(2,2)):
        compiled=compile_spec(_until_spec(lower,upper))
        for _ in range(16):
            p=torch.randn(6,generator=generator,dtype=torch.float64,requires_grad=True)
            q=torch.randn(6,generator=generator,dtype=torch.float64,requires_grad=True)
            # Include a shifted evaluation to exercise sparse dependency demands.
            for index in (0,1):
                ours=evaluate(compiled,Trace(list(range(6)),{'p':p,'q':q}),at_index=index)
                exact=vehicle_stl.Until(interval=[lower,upper])((p,q))[index]
                smooth=vehicle_stl.Until(interval=[lower,upper],semantics=vehicle_stl.logsumexp(10.))((p,q))[index]
                assert abs(float(ours.exact_robustness)-float(exact))<1e-12
                assert abs(float(ours.smooth_robustness)-float(smooth))<1e-12
                assert ours.truth is (float(exact)>=0)
                actual_grads=torch.autograd.grad(ours.smooth_robustness,(p,q))
                reference_grads=torch.autograd.grad(smooth,(p,q))
                for actual,reference in zip(actual_grads,reference_grads):
                    assert torch.allclose(actual,reference,atol=1e-12,rtol=1e-10)
