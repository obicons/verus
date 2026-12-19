from pathlib import Path
import re
"""The active linear defense must consume the checked SysML contract end to end."""
from copy import deepcopy
from fractions import Fraction as Q
import json
import numpy as np
import pytest
from clarity.paths import ROOT
from clarity.verification.linear_factory import create_linear_execution
from clarity.verification.linear_contract import SourceProgram,extract_contract,check_contract
from clarity.verification.linear_spec import extract_linear
from clarity.verification.linear_kf import LinearKF,construct_kf,matrix,mv,point_map
from clarity.verification.linear_block import check_linear_block
START_ERROR='1/1000000'   # the converged start's bound (ASSUMPTIONS.md 4.9)

MODELS={'pendulum':ROOT/'sysml-models/uniform/pendulum/model.sysml',
        'motor':ROOT/'sysml-models/uniform/motor/model.sysml'}
DETECTOR={'cusum_threshold':40,'cusum_drift':3}


def shield(name):
    if name=='pendulum':
        from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield
        return PendulumLipschitzShield(MODELS[name])
    from clarity.dc_motor.model import MotorModel
    from clarity.dc_motor.shield import MotorShield
    return MotorShield(MotorModel(MODELS[name]))


@pytest.fixture(scope='module',params=['pendulum','motor'])
def honest(request):
    name=request.param
    e=create_linear_execution(MODELS[name],shield(name),DETECTOR,3,linear=True,start_error=START_ERROR).initialize()
    return name,e


class Capture:
    def __init__(self):self.received=[]
    def __call__(self,values,owner):self.received.append(dict(values));return 0.


@pytest.mark.parametrize('honest',['motor'],indirect=True)
def test_every_raw_field_is_scored_before_filter_controller_or_actuator(honest):
    from clarity.verification.kf_checked_runtime import Rejected
    name,base=honest
    assert len(base.io.packet.values)==(4 if name=='pendulum' else 3)
    fixed=deepcopy((base.profile['construction']['model'],base.a,base.k,base.s,base.inv))
    for index,field in enumerate(base.io.program.fields):
        e=base.fork_initialized_test_run();e.controller=Capture()
        received=list(e.io.packet.values);received[index]+=1e-6
        estimate=e.estimate.copy();history=e._joint_previous;commits=e.io.commits
        # Speed has one direct motor reading; its small innovation is scored
        # rather than being a deterministic contradiction of another channel.
        if name=='motor' and field=='omega':
            shadow=LinearKF(e.profile['construction']['kf'],DETECTOR,e.estimate);shadow.score=e.cusum
            row=shadow.observe(e.io.program.selected(received),[e._observer_input])
            assert not row['alarm']
            e.step(attack=lambda *args:received)
            assert 0<e.innovation_energy<np.inf
            np.testing.assert_array_equal(e.estimate,shadow.estimate)
            assert len(e.controller.received)==1
            assert len(e.joint_residual)==len(received)
            continue
        with pytest.raises(Rejected,match='CUSUM alarm'):
            e.step(attack=lambda *args:received)
        assert e.alarm and e.cusum>DETECTOR['cusum_threshold'],field
        assert np.isinf(e.innovation_energy),field
        assert len(e.joint_residual)==len(received)
        assert len(e.joint_covariance)==len(received)
        np.testing.assert_array_equal(e.estimate,estimate)
        assert e._joint_previous==history and e.io.commits==commits
        assert e.controller.received==[]
        assert fixed==(e.profile['construction']['model'],e.a,e.k,e.s,e.inv)


def test_coherent_joint_innovation_retains_the_checked_kf_score_and_update(honest):
    _,base=honest
    for coordinate in range(len(base.s)):
        e=base.fork_initialized_test_run();e.controller=Capture()
        reduced=[Q(i==coordinate)*Q('1e-8') for i in range(len(base.s))]
        offset=mv(e.joint_measurements._score_liftq,reduced)
        received=[float(Q(v)+d) for v,d in zip(e.io.packet.values,offset)]
        shadow=LinearKF(e.profile['construction']['kf'],DETECTOR,e.estimate);shadow.score=e.cusum
        expected=shadow.observe(e.io.program.selected(received),[e._observer_input])
        assert not expected['alarm']
        e.step(attack=lambda *args:received)
        np.testing.assert_array_equal(e.estimate,shadow.estimate)
        assert e.cusum==shadow.score
        assert len(e.controller.received)==1
        assert np.linalg.matrix_rank(np.array(e.joint_covariance,float))==len(base.s)


def test_projection_cancels_each_single_raw_attack_exactly_even_at_extreme_amplitude(honest):
    _,e=honest;p=e.io.program;original=p.selected(e.io.packet.values)
    for index,case in enumerate(p.record['attack_cases']):
        values=list(e.io.packet.values);values[index]=1e250
        delta=[a-b for a,b in zip(p.selected(values),original)]
        assert mv(matrix(case['honest_projection']),delta)==[Q(0)]*len(case['honest_projection'])


def test_saved_witness_rechecks_in_fresh_process_without_optimizer(honest,tmp_path):
    import subprocess,sys
    name,e=honest;record=e.profile['construction'];path=tmp_path/'construction.json';path.write_text(json.dumps(record))
    code="""
import json,sys
from clarity.verification import linear_enclosure
from clarity.verification.linear_block import check_linear_block
from clarity.verification.linear_binding import ShieldBinding
from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield
from clarity.dc_motor.model import MotorModel
from clarity.dc_motor.shield import MotorShield

def forbidden(*args,**kwargs):raise AssertionError('checker attempted optimization')
linear_enclosure.dual_proposal=forbidden
name,source,record=sys.argv[1:]
s=PendulumLipschitzShield(source) if name=='pendulum' else MotorShield(MotorModel(source))
assert check_linear_block(source,ShieldBinding(source,s),{'cusum_threshold':40,'cusum_drift':3},3,json.load(open(record)),linear=True,start_error='1/1000000')['verified']
"""
    result=subprocess.run([sys.executable,'-c',code,name,str(MODELS[name]),str(path)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


@pytest.mark.parametrize('forgery',['selector','projection','radius','dual'])
def test_forged_runtime_or_enclosure_is_rejected(honest,forgery):
    name,e=honest;record=deepcopy(e.profile['construction'])
    if forgery=='selector':record['runtime']['selector_matrix'][0][0]='17'
    elif forgery=='projection':record['runtime']['attack_cases'][0]['honest_projection'][0][0]='17'
    elif forgery=='radius':record['enclosure']['physical_radius'][0]='0'
    else:
        case=next(c for c in record['enclosure']['cases'] if 'dual_witnesses' in c)
        case['dual_witnesses'][0]['weights'][0]='-1'
    with pytest.raises(ValueError):check_linear_block(MODELS[name],shield(name),DETECTOR,3,record,linear=True,start_error=START_ERROR)


def test_source_context_is_reconstructed_and_scenario_constraints_checked(honest):
    name,e=honest;p=e.io.program
    key=next(key for key,value in p.record['policy']['context_defaults'].items() if not isinstance(value,bool))
    requested=Q(1,25) if name=='pendulum' else Q(3,4)
    assert p.source_context({key:float(requested)})[key]==Q(float(requested))
    with pytest.raises(ValueError,match='scenario constraints'):p.source_context({key:1e6})
    with pytest.raises(ValueError,match='undeclared'):p.source_context({'invented':0})


def design_patch(mp,name,change,path=None):
    """Change the KF design of one model (only for the source at `path`, when given)."""
    import clarity.verification.kf_config as config
    original=config.design
    def design(model,u,h):
        plan=original(model,u,h)
        if model==name and (path is None or u.path==Path(path).resolve()):change(plan)
        return plan
    mp.setattr(config,'design',design)


def test_pre_hold_sensor_packet_uses_executed_feedthrough_and_previous_prediction_input(tmp_path,monkeypatch):
    text=MODELS['motor'].read_text()
    # The sensor now reads before the plant's hold, and also reports the
    # executed drive as u = volts / 60.
    order='        part plant : DcMotorPlant;\n        part sensor : MotorSensor;\n'
    fields='        attribute i : Real;\n    }\n\n    port def MotorSensorPort'
    emit='            assign reading.i := i;\n'
    for before in (order,fields,emit):assert text.count(before)==1
    text=text.replace(order,'        part sensor : MotorSensor;\n        part plant : DcMotorPlant;\n')
    text=text.replace(fields,'        attribute i : Real;\n        attribute u : Real;\n    }\n\n    port def MotorSensorPort')
    text=text.replace(emit,emit+'            assign reading.u := bridge.executedVoltage / 60.0;\n')
    def change(plan):
        plan['measurements'][0]=('speed',{'omega':1,'u':1})
    path=tmp_path/'model.sysml';path.write_text(text)
    design_patch(monkeypatch,'motor',change,path)
    e=create_linear_execution(path,shield('motor'),DETECTOR,3,linear=True,start_error=START_ERROR).initialize()
    kf=e.profile['construction']['kf'];assert Q(kf['D'][0][0])==Q(float(Q(1,60)))
    assert e.profile['construction']['model']['settings']['measurementDelaySteps']=='1'
    assert e.io.packet.epoch==e.io.commits-1
    before=e._held_input
    e.step(.001)
    packet=e.io.packet
    # As in the SysML tick, a sensor that runs before the plant's hold reads
    # the state before it and the input in effect then (the earlier command).
    assert packet.input_value==before
    assert e._held_input!=packet.input_value
    assert packet.values[e.io.program.fields.index('u')]==packet.input_value/60
    prediction=point_map(matrix(kf['A']),e.estimate,matrix(kf['B']),[e._observer_input],kf['offset'])
    expected=[a+b+c for a,b,c in zip(mv(matrix(kf['C']),list(map(Q,prediction))),mv(matrix(kf['D']),[Q(packet.input_value)]),map(Q,kf['observation_offset']))]
    residual=[a-b for a,b in zip(e.io.program.selected(packet.values),expected)]
    prior=e.cusum;energy=sum(a*b for a,b in zip(residual,mv(e.inv,residual)))
    estimate=[float(Q(a)+b) for a,b in zip(prediction,mv(matrix(kf['K']),residual))]
    result=e.step(.002)
    assert e.cusum==max(Q(0),prior+energy-3)
    np.testing.assert_array_equal(e.estimate,estimate)
    assert result['epoch']==2


@pytest.mark.parametrize('name',['pendulum'])
def test_saved_controllers_run_through_full_packet_runtime_without_hidden_state(name,kf_bundles):
    from tools.evaluate_repaired_kf_shields import initialized_case,admission_guard
    # The bundle built from the SysML and the design file, and the test controller (tests/conftest.py).
    base,_,_=initialized_case(name,0,str(kf_bundles(name)));e=base.fork_initialized_test_run()
    with admission_guard(e):
        e.step()
    assert e.statistics['admission_hidden_state_reads']==0
    assert len(e.io.packet.values)==len(e.io.program.fields)


def test_unused_sensor_memory_fields_do_not_become_safety_premises(tmp_path):
    from clarity.verification.linear_binding import ShieldBinding
    text=MODELS['pendulum'].read_text().replace('part controller : BalanceController;',
               'part controller : BalanceController;\nitem unusedReading : PendulumReading;',1)
    path=tmp_path/'model.sysml';path.write_text(text)
    binding=ShieldBinding(path,shield('pendulum'))
    assert binding.checked_domain()[2]['indices']==[1,2,3]


def test_inverse_actuator_preserves_nearest_certified_input(honest):
    from clarity.verification.linear_actuator import execute_bound_actuator
    _,e=honest;binding=e.selector.binding;limit=float(binding.input_bound)/4
    for proposal,target in ((float(binding.high),limit),(float(binding.low),-limit)):
        command=binding.command(proposal,-limit,limit)
        actual=execute_bound_actuator(binding.path,command,scalar=float)[0]
        assert -limit<=actual<=limit
        assert abs(actual-target)<1e-12


def test_extreme_finite_raw_attack_reaches_exact_cusum_decision(honest):
    from clarity.verification.kf_checked_runtime import Rejected
    _,base=honest;e=base.fork_initialized_test_run()
    index=next(i for i,case in enumerate(e.io.program.record['attack_cases']) if any(map(Q,case['influence'])))
    values=list(e.io.packet.values);values[index]=1e250
    with pytest.raises(Rejected,match='CUSUM alarm'):e.step(0.,attack=lambda *args:values)
    assert e.alarm and e.cusum>Q(DETECTOR['cusum_threshold'])
    assert np.isfinite(e.statistics['maximum_cusum'])
