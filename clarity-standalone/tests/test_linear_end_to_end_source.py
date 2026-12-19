"""Execute uniform source variants through extraction, independent checks and detector."""
from fractions import Fraction as Q
import hashlib
import numpy as np
import pytest
from clarity.paths import ROOT
from clarity.verification.linear_spec import extract_linear,compile_source,execute_actuator
from clarity.verification.linear_check import check_extraction
from clarity.pendulum.residual_detector import PendulumPhysics

PENDULUM=ROOT/'sysml-models/uniform/pendulum/model.sysml'
MOTOR=ROOT/'sysml-models/uniform/motor/model.sysml'
TIME='                currentTimeSeconds + stepDurationSeconds;\n'
COMMAND='            assign command.volts := policyCall.proposedMotorVoltage;'


def write(tmp_path,text):
    path=tmp_path/'model.sysml';path.write_text(text);return path


def replaced(source,before,after):
    text=source.read_text();assert text.count(before)==1;return text.replace(before,after)


def faulty_compile_check(monkeypatch,path,baseline):
    import clarity.verification.linear_check as checker
    record=extract_linear(baseline,linear=True)
    record['source_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(checker,'compile_source',lambda ignored,**kwargs:compile_source(baseline,**kwargs))
    with pytest.raises(ValueError,match='independent'):
        checker.check_extraction(path,record)


@pytest.mark.parametrize('current',['1.0','-2.5','7.0 / 3.0'])
def test_source_initial_state_is_extracted_exactly(tmp_path,current):
    text=replaced(MOTOR,'            attribute :>> currentAmperes = 0.0 [A];',
                  f'            attribute :>> currentAmperes = {current} [A];')
    if '/' in current:
        with pytest.raises(ValueError):extract_linear(write(tmp_path,text),linear=True)
        return
    path=write(tmp_path,text);spec=extract_linear(path,linear=True)
    assert spec['initial_state']==['0',str(Q(current))]
    assert check_extraction(path,spec)['verified']


@pytest.mark.parametrize('model,target',[(PENDULUM,'plant.pendulumAngleFromUprightRadians'),
                                         (MOTOR,'plant.currentAmperes')])
def test_state_effects_outside_the_hold_reject(tmp_path,monkeypatch,model,target):
    text=replaced(model,TIME,TIME+f'            assign {target} := 0.5;\n')
    path=write(tmp_path,text)
    with pytest.raises(ValueError,match='unsupported.*write'):extract_linear(path,linear=True)
    faulty_compile_check(monkeypatch,path,model)


@pytest.mark.parametrize('coefficient,offset',[('0.5','0.0'),('-0.5','0.1'),('2.0','1.0')])
def test_event_command_transform_is_extracted_and_executed(tmp_path,coefficient,offset):
    text=replaced(PENDULUM,COMMAND,f'            assign command.volts := {coefficient} * policyCall.proposedMotorVoltage + {offset};')
    path=write(tmp_path,text);spec=extract_linear(path,linear=True)
    assert check_extraction(path,spec)['verified']
    assert spec['origins']['execution']['request_affine']['volts']==dict(coefficient=str(Q(coefficient)),offset=str(Q(offset)))
    from clarity.verification.linear_actuator import execute_bound_actuator
    from clarity.verification.kf_checked_runtime import SourceModelIO
    from types import SimpleNamespace
    io=object.__new__(SourceModelIO);io.device='pendulum';io.model=SimpleNamespace(source_path=path)
    for proposal in (-1,0,1):
        expected=max(Q(-10),min(Q(10),Q(coefficient)*proposal+Q(offset)))
        assert execute_actuator(path,proposal)==(expected,)
        assert execute_bound_actuator(path,float(proposal),scalar=float)[0]==float(expected)
        assert io.preview(proposal)==float(expected)


def test_independent_event_binding_rejects_stale_map(tmp_path,monkeypatch):
    path=write(tmp_path,replaced(PENDULUM,COMMAND,'            assign command.volts := 0.5 * policyCall.proposedMotorVoltage;'))
    faulty_compile_check(monkeypatch,path,PENDULUM)


