"""Source mutations, independent equation checking and generated numerical kernels."""
from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path
import math
import pytest

from clarity.paths import ROOT
from clarity.verification.linear_spec import extract_linear,execute_actuator
from clarity.verification.linear_check import check_extraction
from clarity.verification.linear_kf import construct_kf,LinearKF,matrix,mv,point_map
from clarity.verification.linear_bounds import FloatBound,derive_bounds
from clarity.verification.linear_block import build_linear_block,check_linear_block
START_ERROR='1/1000000'   # the converged start's bound (ASSUMPTIONS.md 4.9)

MODELS={'pendulum':ROOT/'sysml-models/uniform/pendulum/model.sysml',
        'motor':ROOT/'sysml-models/uniform/motor/model.sysml'}
DETECTOR={'cusum_threshold':Q(40),'cusum_drift':Q(3)}


def mutate(tmp_path,name,before,after,*,count=1):
    text=MODELS[name].read_text()
    assert text.count(before)>=count
    path=tmp_path/(name+'.sysml')
    path.write_text(text.replace(before,after,count))
    return path


@pytest.mark.parametrize('name',['pendulum','motor'])
def test_source_equations_pass_independent_affine_check(name):
    spec=extract_linear(MODELS[name],linear=True)
    assert check_extraction(MODELS[name],spec)['verified']
    assert spec['initial_input']==['0']
    assert spec['source_contract']['requirements']
    assert spec['source_contract']['static_constraints']


def test_actual_pendulum_equation_change_reaches_the_matrix(tmp_path):
    original=extract_linear(MODELS['pendulum'],linear=True)
    path=mutate(tmp_path,'pendulum','armAccelerationFromPendulum * pendulumAngleFromUprightRadians +',
                '2.0 * armAccelerationFromPendulum * pendulumAngleFromUprightRadians +')
    changed=extract_linear(path,linear=True)
    assert Q(changed['F'][2][1])==2*Q(original['F'][2][1])
    assert construct_kf(changed)['A']!=construct_kf(original)['A']
    assert check_extraction(path,changed)['verified']
    with pytest.raises(ValueError,match='mismatch'):check_extraction(path,original)


def test_added_linear_term_is_not_dropped(tmp_path):
    path=mutate(tmp_path,'pendulum','assign derivative.armAngularAcceleration :=',
                'assign derivative.armAngularAcceleration := 2.0 * armAngleRadians +')
    spec=extract_linear(path,linear=True)
    assert Q(spec['F'][2][0])==2
    assert check_extraction(path,spec)['verified']


def test_state_declaration_order_changes_coordinate_order(tmp_path):
    first='            #ContinuousHold assign armAngleRadians := derivative.armAngleRate;\n'
    second='            #ContinuousHold assign pendulumAngleFromUprightRadians :=\n                derivative.pendulumAngleRate;\n'
    path=mutate(tmp_path,'pendulum',first+second,second+first)
    spec=extract_linear(path,linear=True)
    assert spec['state_fields'][:2]==['pendulumAngleFromUprightRadians','armAngleRadians']
    assert spec['F'][0]==['0','0','0','1']
    assert spec['F'][1]==['0','0','1','0']
    assert check_extraction(path,spec)['verified']


def test_nested_motor_calculation_change_is_extracted(tmp_path):
    path=mutate(tmp_path,'motor',"attribute :>> armatureResistanceOhms = 0.016 ['Ω'];",
                "attribute :>> armatureResistanceOhms = 0.020 ['Ω'];")
    old=extract_linear(MODELS['motor'],linear=True);new=extract_linear(path,linear=True)
    assert new['F'][1][1]!=old['F'][1][1]
    assert check_extraction(path,new)['verified']


def test_source_coordinate_scale_reaches_kf(tmp_path):
    path=mutate(tmp_path,'motor','attribute :>> speedScaleRadiansPerSecond = 400.0 [rad/s];',
                'attribute :>> speedScaleRadiansPerSecond = 500.0 [rad/s];')
    spec=extract_linear(path,linear=True)
    assert spec['coordinates'][0]==['1/500','0']
    assert spec['observation'][0][0]=='1/500'
    assert construct_kf(spec)['C']==[['1','0'],['0','1']]


def test_measurement_equation_change_reaches_kf(tmp_path):
    path=mutate(tmp_path,'pendulum','assign reading.armAngleRadians := armAngleRadians;',
                'assign reading.armAngleRadians := 2.0 * armAngleRadians;')
    spec=extract_linear(path,linear=True)
    assert spec['observation'][0][0]=='2'
    assert construct_kf(spec)['C'][0]==['2','0','0','0']


def test_mutable_initial_value_is_not_a_constant_coefficient(tmp_path):
    path=mutate(tmp_path,'pendulum','assign derivative.armAngularAcceleration :=',
                'assign derivative.armAngularAcceleration := system.controller.lastProposedVoltage +')
    with pytest.raises(ValueError):extract_linear(path,linear=True)


def test_nonlinear_term_is_rejected_instead_of_discarded(tmp_path):
    path=mutate(tmp_path,'pendulum','assign derivative.armAngularAcceleration :=',
                'assign derivative.armAngularAcceleration := armAngleRadians * armAngleRadians +')
    with pytest.raises(ValueError,match='linear|affine'):extract_linear(path,linear=True)


def test_inconsistent_source_timing_is_rejected(tmp_path):
    path=mutate(tmp_path,'pendulum','attribute :>> stepDurationSeconds = 0.01 [s];',
                'attribute :>> stepDurationSeconds = 0.02 [s];')
    with pytest.raises(ValueError,match='scenario constraint|period'):extract_linear(path,linear=True)


def patched_design(monkeypatch,change):
    import clarity.verification.kf_config as config
    original=config.design
    def design(name,u,h):
        plan=original(name,u,h);change(name,plan);return plan
    monkeypatch.setattr(config,'design',design)


def test_missing_design_does_not_get_defaults(monkeypatch,tmp_path):
    patched_design(monkeypatch,lambda name,plan:plan['noise'].pop('KalmanMeasurementNoise'))
    with pytest.raises(ValueError,match='KalmanMeasurementNoise'):extract_linear(MODELS['motor'],linear=True)
    monkeypatch.undo()
    import re
    path=tmp_path/'other.sysml';path.write_text(re.sub(r'package GEMDcMotorSpeedControlTemporary','package SomeOtherMotor',MODELS['motor'].read_text(),1))
    with pytest.raises(ValueError,match='no linear KF design'):extract_linear(path,linear=True)


def test_unattained_stabilization_is_rejected(monkeypatch):
    import clarity.verification.kf_config as config
    monkeypatch.setitem(config.SETTINGS,'gainIterations',Q(1))
    with pytest.raises(ValueError,match='stabilization'):construct_kf(extract_linear(MODELS['motor'],linear=True))


@pytest.mark.parametrize('name,limit',[('pendulum',Q(10)),('motor',Q(60))])
def test_source_actuator_is_evaluated(name,limit):
    assert execute_actuator(MODELS[name],Q(-20))==(-limit,)
    assert execute_actuator(MODELS[name],Q(0))==(Q(0),)
    assert execute_actuator(MODELS[name],Q(20))==(limit,)


def test_actuator_source_change_changes_execution(tmp_path):
    path=mutate(tmp_path,'pendulum','attribute :>> maximumVoltageMagnitude = 10.0 [V];',
                'attribute :>> maximumVoltageMagnitude = 8.0 [V];')
    assert execute_actuator(path,Q(20))==(Q(8),)


@pytest.mark.parametrize('a,b',[('0.1','0.2'),('10000000000','-9999999999.9'),('1e-320','-1e-320')])
def test_binary64_graph_error_encloses_rounding(a,b):
    qa,qb=Q(a),Q(b)
    bound=(FloatBound(qa)+FloatBound(qb))*FloatBound(Q(1,3))
    actual=(float(qa)+float(qb))*float(Q(1,3))
    exact=(qa+qb)/3
    assert abs(Q(actual)-exact)<=bound.error


def test_binary64_division_requires_nonzero_rounded_denominator():
    with pytest.raises(ValueError,match='denominator'):
        FloatBound(1)/FloatBound(lo=-1,hi=1,error=0)


def test_generated_cusum_retains_its_running_score():
    spec=extract_linear(MODELS['motor'],linear=True);kf=construct_kf(spec)
    point=LinearKF(kf,{'cusum_threshold':100,'cusum_drift':1},[0.,0.])
    previous=Q(0)
    for _ in range(3):
        predicted=point_map(point.a,point.estimate,point.b,[0.],kf['offset'])
        reading=[v+0.001 for v in mv(point.c,predicted)]
        row=point.observe(reading,[0.])
        residual=row['residual'];energy=sum(v*w for v,w in zip(residual,mv(point.inv,residual)))
        assert row['score']==max(Q(0),previous+energy-1)
        previous=row['score']


@pytest.mark.parametrize('field',['F','observation','coordinates'])
def test_forged_extracted_equation_is_rejected(field):
    path=MODELS['pendulum'];spec=extract_linear(path,linear=True)
    spec[field][0][0]=str(Q(spec[field][0][0])+1)
    with pytest.raises(ValueError,match='mismatch'):check_extraction(path,spec)


@pytest.fixture(scope='module',params=['pendulum','motor'])
def generated(request):
    name=request.param
    if name=='pendulum':
        from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield
        shield=PendulumLipschitzShield(MODELS[name])
    else:
        from clarity.dc_motor.model import MotorModel
        from clarity.dc_motor.shield import MotorShield
        shield=MotorShield(MotorModel())
    record=build_linear_block(MODELS[name],shield,DETECTOR,64,linear=True,start_error=START_ERROR)
    return name,shield,record


def test_complete_block_checks_without_estimation_error_input(generated):
    name,shield,record=generated
    assert check_linear_block(MODELS[name],shield,DETECTOR,64,record,linear=True,start_error=START_ERROR)['verified']
    assert record['bounds']['initial_error']
    assert all(Q(v)>=0 for key in ('initial_error','flow_defect','prediction_arithmetic',
                                  'correction_arithmetic','measurement_error') for v in record['bounds'][key])


@pytest.mark.parametrize('section,field', [('kf','K'),('bounds','initial_error'),
    ('bounds','prediction_arithmetic'),('bounds','measurement_error'),('kf','Q')])
def test_changed_generated_coefficients_or_bounds_are_rejected(generated,section,field):
    name,shield,original=generated;record=deepcopy(original)
    if isinstance(record[section][field][0],list):record[section][field][0][0]=str(Q(record[section][field][0][0])+1)
    else:record[section][field][0]=str(Q(record[section][field][0])+1)
    with pytest.raises(ValueError,match='reconstruction mismatch'):
        check_linear_block(MODELS[name],shield,DETECTOR,64,record,linear=True,start_error=START_ERROR)


def test_detector_and_threat_inputs_are_bound(generated):
    name,shield,record=generated
    with pytest.raises(ValueError,match='input mismatch'):
        check_linear_block(MODELS[name],shield,DETECTOR,65,record,linear=True,start_error=START_ERROR)
    with pytest.raises(ValueError,match='only CUSUM'):
        build_linear_block(MODELS[name],shield,dict(DETECTOR,estimation_error=1),64,linear=True,start_error=START_ERROR)


def test_flow_error_covers_independent_arb_exponential_over_whole_domain(generated):
    from flint import arb_mat,ctx
    from clarity.verification.kf_validated_flow import scalar,ends
    name,_,record=generated;spec,kf,bounds=record['model'],record['kf'],record['bounds']
    f,g=matrix(spec['F']),matrix(spec['G']);n=len(f);u=len(g[0]);ctx.prec=1024
    augmented=arb_mat([[scalar(f[i][j]) if i<n and j<n else scalar(g[i][j-n]) if i<n and n<=j<n+u else scalar(Q(spec['offset'][i])) if i<n and j==n+u else scalar(0) for j in range(n+u+1)] for i in range(n+u+1)])
    flow=(augmented*scalar(Q(spec['period']))).exp()
    t=matrix(kf['coordinates']);a=matrix(kf['A']);b=matrix(kf['B'])
    domain=list(map(Q,bounds['source_domain']));voltage=Q(bounds['input_bound'])
    def magnitude(value):return max(map(abs,ends(value)))
    for i in range(n):
        error=Q(0)
        for j in range(n):
            actual=sum((scalar(t[i][l])*flow[l,j] for l in range(n)),scalar(0))
            point=sum(a[i][l]*t[l][j] for l in range(n))
            error+=magnitude(actual-scalar(point))*domain[j]
        for j in range(u):
            actual=sum((scalar(t[i][l])*flow[l,n+j] for l in range(n)),scalar(0))
            error+=magnitude(actual-scalar(b[i][j]))*voltage
        assert error<=Q(bounds['flow_defect'][i])


def test_ordered_runtime_rounding_is_covered_at_domain_vertices(generated):
    import itertools
    from clarity.verification.linear_bounds import arithmetic
    name,_,record=generated;kf=record['kf'];bounds=record['bounds']
    a,b,k=map(lambda field:matrix(kf[field]),('A','B','K'));domain=list(map(Q,bounds['protected_estimate_domain']))
    prediction=list(map(Q,bounds['prediction_arithmetic']));correction=list(map(Q,bounds['correction_arithmetic']))
    cap=Q(DETECTOR['cusum_threshold'])+Q(DETECTOR['cusum_drift'])
    s=matrix(kf['S']);inverse=__import__('clarity.verification.linear_kf',fromlist=['inverse']).inverse(s)
    for signs in itertools.product((-1,1),repeat=len(a)):
        state=[float(d*sign) for d,sign in zip(domain,signs)]
        u=[float(Q(bounds['input_bound']))]
        point=point_map(a,state,b,u,kf['offset'])
        exact=[v+w+Q(offset) for v,w,offset in zip(mv(a,list(map(Q,state))),mv(b,list(map(Q,u))),kf['offset'])]
        assert all(abs(Q(v)-e)<=r for v,e,r in zip(point,exact,prediction))
        residual=[Q(1,10000)]*len(s)
        assert sum(v*w for v,w in zip(residual,mv(inverse,residual)))<=cap
        corrected=[Q(v)+w for v,w in zip(point,mv(k,residual))]
        assert all(abs(Q(float(v))-v)<=r for v,r in zip(corrected,correction))


def test_cold_build_does_not_read_saved_experiments(monkeypatch):
    original_text,original_bytes=Path.read_text,Path.read_bytes
    def text(path,*args,**kwargs):
        assert 'experiments' not in path.parts,'cold build used experiment outputs'
        return original_text(path,*args,**kwargs)
    def data(path,*args,**kwargs):
        assert 'experiments' not in path.parts,'cold build used experiment outputs'
        return original_bytes(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',text);monkeypatch.setattr(Path,'read_bytes',data)
    for name in ('pendulum','motor'):
        if name=='pendulum':
            from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield
            shield=PendulumLipschitzShield(MODELS[name])
        else:
            from clarity.dc_motor.model import MotorModel
            from clarity.dc_motor.shield import MotorShield
            shield=MotorShield(MotorModel())
        result=build_linear_block(MODELS[name],shield,DETECTOR,2,linear=True,start_error=START_ERROR)
        assert result['horizon']==2


def test_unknown_sensor_identity_is_part_of_the_checked_threat(generated):
    name,shield,record=generated
    assert record['threat']==dict(steps=64,attacked_sensors=1,sensor_identity='unknown')
    forged=deepcopy(record);forged['threat']['sensor_identity']=0
    with pytest.raises(ValueError,match='input mismatch'):
        check_linear_block(MODELS[name],shield,DETECTOR,64,forged,linear=True,start_error=START_ERROR)


def test_source_intermediate_overflow_is_rejected():
    with pytest.raises(ValueError,match='overflow'):
        FloatBound(Q('1e300'))*FloatBound.variable(Q('1e20'))


def test_source_symbolic_equality_cannot_silently_choose_a_branch(tmp_path):
    path=mutate(tmp_path,'pendulum','assign reading.armAngleRadians := armAngleRadians;',
                'assign reading.armAngleRadians := if armAngleRadians == 0.0 ? 1.0 else armAngleRadians;')
    with pytest.raises(ValueError,match='unknown|symbolic|condition|unresolved if|cannot read'):   # the parser refuses a statement it cannot read
        extract_linear(path,linear=True)


def test_rounding_sensitive_constant_branch_is_rejected():
    with pytest.raises(ValueError,match='rounding'):
        (FloatBound(Q(1,10))+FloatBound(Q(2,10)))>FloatBound(Q(3,10))
