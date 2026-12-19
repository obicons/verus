"""The source's own execution must determine hold and observation timing.

The uniform motor's tick (SimulationEngine.step) fires the actuator's state
machine, propagates flows, then runs the part steps in declaration order; its
hold is the system's period. These edits change that execution, and both the
extraction and its independent simulator replay must follow or reject them.
"""
from copy import deepcopy
import hashlib
import pytest
from clarity.paths import ROOT
from clarity.verification.linear_spec import extract_linear,compile_source
from clarity.verification.linear_check import check_extraction
from clarity.verification.linear_kf import construct_kf
from clarity.verification.linear_block import build_linear_block,check_linear_block
START_ERROR='1/1000000'   # the converged start's bound (ASSUMPTIONS.md 4.9)

SOURCE=ROOT/'sysml-models/uniform/motor/model.sysml'
DETECTOR={'cusum_threshold':40,'cusum_drift':3}
PLANT_PERIOD='            attribute :>> stepDurationSeconds = 0.0001 [s];'
DIRECT_READ=([('        port plantPort : MotorPhysicalStatePort;\n','        ref part plant : DcMotorPlant;\n'),
              ('plantPort.physical.','plant.'),
              ('        flow from plant.physicalStatePort to sensor.plantPort;\n','        bind sensor.plant = plant;\n')],None)
# A changed hold period and a sensor that reads the plant directly instead of through its flow (in
# its step after the plant's, so it measures the state the next command is held from: no delay).
MUTATIONS=[(PLANT_PERIOD,PLANT_PERIOD.replace('0.0001','0.0002'),'hold'),
           (*DIRECT_READ,'timing')]


def changed(tmp_path,before,after):
    """The motor model with before replaced by after (once), or with each (before, after) pair of a list
    replaced (every occurrence)."""
    text=SOURCE.read_text()
    for b,a in (before if isinstance(before,list) else [(before,after)]):
        assert text.count(b)==1 or isinstance(before,list) and text.count(b)>0
        text=text.replace(b,a)
    path=tmp_path/'model.sysml';path.write_text(text);return path


def test_changed_hold_period_is_rejected(tmp_path):
    path=changed(tmp_path,*MUTATIONS[0][:2])
    with pytest.raises(ValueError,match='period|scenario constraint'):extract_linear(path,linear=True)


def test_direct_sensor_read_removes_the_reading_delay(tmp_path):
    path=changed(tmp_path,*DIRECT_READ)
    spec=extract_linear(path,linear=True);original=extract_linear(SOURCE,linear=True)
    assert original['origins']['execution']['delay_steps']==1
    assert spec['origins']['execution']['delay_steps']==0
    assert construct_kf(spec)['delay_steps']==0
    assert check_extraction(path,spec)['verified']


@pytest.mark.parametrize('before,after,reason',MUTATIONS)
def test_independent_check_rejects_changes_even_if_compiler_ignores_them(tmp_path,monkeypatch,before,after,reason):
    path=changed(tmp_path,before,after);record=extract_linear(SOURCE,linear=True)
    record['source_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    import clarity.verification.linear_check as checker
    def faulty_compiler(ignored,**kwargs):return compile_source(SOURCE,**kwargs)
    monkeypatch.setattr(checker,'compile_source',faulty_compiler)
    with pytest.raises(ValueError,match='independent source.*(duration|timing)'):
        check_extraction(path,record)


def test_execution_resolution_uses_source_structure_not_names(tmp_path):
    import re
    text=SOURCE.read_text()
    for old,new in (('sensor','meter'),('bridge','driver'),('controller','brain')):
        text=re.sub(r'\b'+old+r'\b',new,text)
    path=tmp_path/'model.sysml';path.write_text(text)
    spec=extract_linear(path,linear=True)
    assert spec['origins']['execution']['actuator']=='system::driver'
    assert spec['origins']['execution']['owner']=='system::brain'
    assert check_extraction(path,spec)['verified']


@pytest.mark.parametrize('before,after,reason',[
 ('        flow from bridge.drivePort to plant.armaturePort;\n','','actuator|unresolved'),
 ('            assign lastProposedAction := policyCall.normalizedAction;\n',
  '            assign lastProposedAction := policyCall.normalizedAction;\n            assign plant.currentAmperes := 0.0;\n',
  'physical state')])
def test_changed_executed_state_and_input_edges_are_rejected(tmp_path,before,after,reason):
    path=changed(tmp_path,before,after)
    with pytest.raises(ValueError,match=reason):extract_linear(path,linear=True)


@pytest.fixture(scope='module')
def construction():
    from clarity.dc_motor.model import MotorModel
    from clarity.dc_motor.shield import MotorShield
    shield=MotorShield(MotorModel())
    return shield,build_linear_block(SOURCE,shield,DETECTOR,4,linear=True,start_error=START_ERROR)


def test_unchanged_kf_record_cannot_verify_against_changed_execution(tmp_path,construction):
    shield,original=construction;path=changed(tmp_path,*DIRECT_READ);record=deepcopy(original)
    record['model']['source_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='independent source.*timing|mismatch'):
        check_linear_block(path,shield,DETECTOR,4,record,linear=True,start_error=START_ERROR)


