"""Analytic optimality and end-to-end tests of classical sensor attacks."""
from fractions import Fraction as Q
import copy
import numpy as np
import pytest
from clarity.verification.linear_attacks import LinearSensorAttackOptimizer


@pytest.mark.parametrize('horizon',[1,2,8])
def test_optimal_integrator_attack_has_independent_closed_form(horizon):
    optimizer=LinearSensorAttackOptimizer([[1]],[[1]],[[1]],[[1]],[[1]],[[1]],9,1,horizon)
    plans,_=optimizer.sensor_plans(0)
    known=np.sqrt(horizon*(9+horizon))
    assert len(plans)==2
    for plan in plans:
        assert abs(plan.numerical_upper-known)<1e-6
        assert abs(plan.achieved-known)<known*2e-6
        actual,maximum=optimizer.replay(0,plan.offsets)
        assert maximum<=9
        assert plan.sign*actual[0]==pytest.approx(plan.achieved)
        assert plan.relative_gap<2e-5


def test_initial_cusum_is_not_reset_by_the_optimizer():
    optimizer=LinearSensorAttackOptimizer([[1]],[[1]],[[1]],[[1]],[[2]],[[1]],9,1,1,initial_cusum=5)
    plans,_=optimizer.sensor_plans(0)
    for plan in plans:
        assert plan.numerical_upper==pytest.approx(np.sqrt(5),rel=1e-7)
        assert abs(plan.offsets[0])==pytest.approx(np.sqrt(5)/2,rel=2e-6)


def test_every_raw_sensor_is_classified_from_its_selector_influence():
    optimizer=LinearSensorAttackOptimizer([[1]],[[1]],[[1]],[[1]],[[2,0]],[[1]],9,1,2,
                                         fields=['active','unused'])
    plans,coverage=optimizer.plans()
    assert [row['status'] for row in coverage]==['OPTIMIZED','ZERO_KF_INFLUENCE']
    assert {plan.raw_index for plan in plans}=={0}


def test_one_raw_sensor_may_influence_multiple_selected_measurements():
    optimizer=LinearSensorAttackOptimizer(np.eye(2),np.eye(2),np.eye(2),
        [[1,.2],[.2,2]],[[1],[3]],np.eye(2),9,1,1)
    plans,_=optimizer.sensor_plans(0)
    j=np.array([1.,3.]);w=np.linalg.inv(optimizer.s)
    maximum_raw=np.sqrt(10/(j@w@j))
    assert len(plans)==4
    for plan in plans:
        assert abs(plan.offsets[0])==pytest.approx(maximum_raw,rel=2e-6)
        assert plan.numerical_upper==pytest.approx(abs(j[plan.target_index])*maximum_raw,rel=1e-7)


@pytest.mark.parametrize('device',['pendulum'])
def test_optimized_raw_packets_run_without_dnn_or_defender_sensor_identity(device,monkeypatch,kf_bundles):
    from tools import evaluate_repaired_kf_shields as ev
    bundles=kf_bundles(device)   # built from the SysML and the design file (tests/conftest.py)
    prepared,_,_=ev.initialized_case(device,0,str(bundles))
    plans,coverage=LinearSensorAttackOptimizer.from_execution(prepared,4).plans()
    assert len(coverage)==len(prepared.io.program.fields)
    plan=plans[0]
    changed=prepared.fork_initialized_test_run();changed.k[0][0]+=Q(1,10)
    with pytest.raises(ValueError,match='model binding'):plan.validate(changed)
    fixed=copy.deepcopy((prepared.a,prepared.b,prepared.k,prepared.s,prepared.profile))
    observed=[];proposed=[];owners=[];nonzero=[]
    observe=ev.ProtectedExecution._observe;propose=ev.ProtectedExecution._proposal

    def spy_observe(owner,packet,**kwargs):
        indices=[i for i,(a,b) in enumerate(zip(packet.values,owner.io.packet.values)) if a!=b]
        assert not indices or indices==[plan.raw_index]
        nonzero.extend(indices);observed.append(packet.values);owners.append(owner)
        return observe(owner,packet,**kwargs)

    def spy_propose(owner,packet):
        proposed.append(packet.values)
        return propose(owner,packet)

    monkeypatch.setattr(ev.ProtectedExecution,'_observe',spy_observe)
    monkeypatch.setattr(ev.ProtectedExecution,'_proposal',spy_propose)
    result=ev.episode(device,0,'classical',plan.raw_index,1,4,bundles,attack_plan=plan)
    assert result['outcome']=='HORIZON',result
    assert observed==proposed and len(observed)==4
    assert nonzero
    assert result['optimizer_to_runtime_bias_difference']<1e-5
    assert result['admission_hidden_state_reads']==0
    assert result['envelope_covered'] and result['state_safe']
    owner=owners[-1]
    assert (owner.a,owner.b,owner.k,owner.s,owner.profile)==fixed
