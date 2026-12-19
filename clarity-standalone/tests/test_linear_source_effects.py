"""Regressions for the source/runtime audit's counterexamples, on the uniform models.

The old models' reset actions and calculation-style holds have no uniform
counterpart (initial values are source literals, the plant is a part step), so
their reset-ordering cases are covered by the initial-state tests in
test_linear_end_to_end_source instead.
"""
from fractions import Fraction as Q
import hashlib
import pytest
from clarity.paths import ROOT
from clarity.verification.linear_spec import extract_linear,compile_source,execute_actuator
from clarity.verification.linear_check import check_extraction
from clarity.verification.linear_actuator import execute_bound_actuator

MOTOR=ROOT/'sysml-models/uniform/motor/model.sysml'
PENDULUM=ROOT/'sysml-models/uniform/pendulum/model.sysml'
HOLD='            #ContinuousHold assign speedRadiansPerSecond :=\n'
PLAIN='            assign speedRadiansPerSecond :=\n'
AFTER_HOLDS=('                 permanentMagnetFluxWebers * speedRadiansPerSecond) / armatureInductanceHenries;\n',
             '                 permanentMagnetFluxWebers * speedRadiansPerSecond) / armatureInductanceHenries;\n'
             '            assign currentAmperes := 0.0;\n')
AFTER_CALL='            assign lastProposedAction := policyCall.normalizedAction;\n'
COMMAND='            assign command.normalizedAction := policyCall.normalizedAction;'


def mutate(tmp_path,source,before,after):
    text=source.read_text();assert text.count(before)==1
    path=tmp_path/'model.sysml';path.write_text(text.replace(before,after));return path


def faulty(monkeypatch,path):
    record=extract_linear(MOTOR,linear=True);record['source_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    import clarity.verification.linear_check as checker
    monkeypatch.setattr(checker,'compile_source',lambda ignored,**kwargs:compile_source(MOTOR,**kwargs))
    return lambda:checker.check_extraction(path,record)


@pytest.mark.parametrize('before,after',[(HOLD,PLAIN),AFTER_HOLDS])
def test_uncompiled_hold_results_and_state_writes_reject(tmp_path,before,after):
    path=mutate(tmp_path,MOTOR,before,after)
    with pytest.raises(ValueError,match='unsupported|unresolved dynamic'):extract_linear(path,linear=True)


@pytest.mark.parametrize('before,after',[(HOLD,PLAIN),AFTER_HOLDS])
def test_independent_checker_catches_effects_with_faulty_compiler(tmp_path,monkeypatch,before,after):
    check=faulty(monkeypatch,mutate(tmp_path,MOTOR,before,after))
    with pytest.raises(ValueError,match='independent'):check()


@pytest.mark.parametrize('nested',[False,True])
def test_state_writes_through_the_controller_reference_are_not_dropped(tmp_path,monkeypatch,nested):
    addition='            assign plant.currentAmperes := 0.0;\n'
    if nested:addition='            if true { assign plant.currentAmperes := 0.0; }\n'
    path=mutate(tmp_path,MOTOR,AFTER_CALL,AFTER_CALL+addition)
    with pytest.raises(ValueError,match='unsupported'):extract_linear(path,linear=True)
    with pytest.raises(ValueError,match='independent'):faulty(monkeypatch,path)()


@pytest.fixture
def scaled(tmp_path):
    return mutate(tmp_path,MOTOR,COMMAND,'            assign command.normalizedAction := 0.5 * policyCall.normalizedAction;')


@pytest.mark.parametrize('proposal',[-2,-1,Q(1,3),1,2,4])
def test_command_transformation_is_executed(scaled,proposal):
    expected=max(Q(-1),min(Q(1),Q(proposal)/2))*60
    assert execute_actuator(scaled,proposal)==(expected,)
    spec=extract_linear(scaled,linear=True)
    assert spec['origins']['execution']['request_affine']['normalizedAction']==dict(coefficient='1/2',offset='0')
    assert check_extraction(scaled,spec)['verified']


def test_stale_actuator_map_cannot_pass_independent_check(scaled,monkeypatch):
    with pytest.raises(ValueError,match='independent source command map'):faulty(monkeypatch,scaled)()


def test_compiled_and_runtime_actuation_use_the_same_call():
    from clarity.dc_motor.model import MotorModel
    from clarity.verification.kf_checked_runtime import SourceModelIO
    model=MotorModel()
    io=object.__new__(SourceModelIO);io.device='motor';io.model=model
    for action in (-2.,-1.,-.3,0.,.3,1.,2.):
        expected=execute_bound_actuator(MOTOR,action,scalar=float)[0]
        _,actual=model.transition((2.,3.),action)
        assert io.preview(action)==actual==model.bridge_volts(action)==expected


