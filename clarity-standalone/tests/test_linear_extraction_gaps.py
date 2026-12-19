"""Regression cases for confirmed source-extraction defects, on the uniform models."""
from fractions import Fraction as Q
import math
import pytest
from clarity.paths import ROOT
from clarity.verification.linear_spec import extract_linear
from clarity.verification.linear_check import check_extraction
from clarity.verification.linear_contract import SourceProgram,extract_contract,check_contract
from clarity.verification.linear_binding import ShieldBinding,command_domain,extract_command_domain
from clarity.verification.linear_factory import create_linear_execution
from clarity.dc_motor.model import MotorModel
from clarity.dc_motor.shield import MotorShield
START_ERROR='1/1000000'   # the converged start's bound (ASSUMPTIONS.md 4.9)

MOTOR=ROOT/'sysml-models/uniform/motor/model.sysml'
PENDULUM=ROOT/'sysml-models/uniform/pendulum/model.sysml'
DETECTOR={'cusum_threshold':40,'cusum_drift':3}
DOMAIN='p.normalizedAction >= 0.0 - 1.0 and\n                p.normalizedAction <= 1.0 and'
CALL='            action policyCall : Policy {\n'
AFTER_CALL='            assign lastProposedAction := policyCall.normalizedAction;\n'
REFERENCE='                in normalizedSpeedReference := normalizedSpeedReference;'


def changed(tmp_path,name,text):
    path=tmp_path/(name+'.sysml');path.write_text(text);return path


def replaced(source,before,after):
    text=source.read_text();assert text.count(before)==1;return text.replace(before,after)


EXTRA="""
        #Prohibition
        requirement def 'Additional Current Limit' {
            subject s : DcMotorSpeedControlSystem;
            require constraint {
                s.plant.currentAmperes >= -1.0 and s.plant.currentAmperes <= 1.0
            }
        }
"""


def test_all_instantiated_prohibitions_are_collected_and_enforced(tmp_path):
    marker="        #Prohibition\n        requirement def 'Current Limit Not Exceeded' {"
    path=changed(tmp_path,'extra',replaced(MOTOR,marker,EXTRA+marker));spec=extract_linear(path,linear=True)
    extra=next(r for r in spec['source_contract']['requirements'] if r['name']=='Additional Current Limit')
    assert extra['context']=='system'
    from clarity.verification.linear_limits import source_limits,verify_region
    assert source_limits(path,spec)[0][1]==(Q(-1),Q(1))
    assert check_extraction(path,spec)['verified']
    with pytest.raises(ValueError,match='prohibition'):verify_region(path,spec,[Q(400),Q(210)],Q(60))
    with pytest.raises(ValueError,match='safety requirements differ'):ShieldBinding(path,MotorShield(MotorModel()))


def test_unused_type_requirements_are_not_instantiated(tmp_path):
    text=replaced(MOTOR,'    part system : DcMotorSpeedControlSystem {',"""    part def UnusedPlant {
        #Prohibition requirement def 'Unused Bound' { subject s : UnusedPlant; require constraint { 0.0 <= -1.0 } }
    }
    part system : DcMotorSpeedControlSystem {""")
    path=changed(tmp_path,'unused',text);spec=extract_linear(path,linear=True)
    assert all(r['name']!='Unused Bound' for r in spec['source_contract']['requirements'])
    assert ShieldBinding(path,MotorShield(MotorModel())).checked_domain()


@pytest.mark.parametrize('device',['pendulum','motor'])
def test_lookup_accepts_equivalent_source_and_rejects_changed_dynamics(tmp_path,device):
    """The prepared lookup binds to a source by its mathematics, not its bytes."""
    from clarity.taylor_lookup.adapters import FirstOrderPendulum,FirstOrderMotor
    source=PENDULUM if device=='pendulum' else MOTOR
    shield=FirstOrderPendulum(source) if device=='pendulum' else FirstOrderMotor(MotorModel(source))
    equivalent=changed(tmp_path,'equivalent',source.read_text()+'\n// semantic equivalence\n')
    assert ShieldBinding(equivalent,shield).prepared_bindings
    if device=='motor':
        text=replaced(source,"attribute :>> armatureResistanceOhms = 0.016 ['Ω'];","attribute :>> armatureResistanceOhms = 0.016001 ['Ω'];")
    else:
        text=replaced(source,'armAccelerationFromPendulum * pendulumAngleFromUprightRadians +',
                      '(armAccelerationFromPendulum + 0.0001) * pendulumAngleFromUprightRadians +')
    with pytest.raises(ValueError,match='prepared shield dynamics|shield/source equations'):
        ShieldBinding(changed(tmp_path,'different',text),shield)


def test_lookup_rejects_weaker_prepared_safety_limit(tmp_path):
    from clarity.taylor_lookup.adapters import FirstOrderMotor
    path=changed(tmp_path,'limit',replaced(MOTOR,'attribute :>> currentLimitAmperes = 210.0 [A];',
                                         'attribute :>> currentLimitAmperes = 209.0 [A];'))
    with pytest.raises(ValueError,match='prepared shield limits|safety requirements differ|changed DC motor source'):
        ShieldBinding(path,FirstOrderMotor(MotorModel()))


@pytest.mark.parametrize('predicate',[
    'p.normalizedAction > -1.0 and p.normalizedAction < 1.0 and',
    'p.normalizedAction >= -1.0 and p.normalizedAction < 1.0 and p.normalizedAction <= 1.0 and',
    'p.normalizedAction <= 1.0 and p.normalizedAction < 1.0 and p.normalizedAction >= -1.0 and'])
def test_strict_command_limits_preserve_open_endpoints(tmp_path,predicate):
    path=changed(tmp_path,'strict',replaced(MOTOR,DOMAIN,predicate))
    record=extract_command_domain(path);low,high=command_domain(path)
    assert record['upper_open'] and high==Q(math.nextafter(1.,-math.inf))
    assert record['lower_open']==('> -1.0' in predicate)
    from calculations import Record,expression_tree,evaluate_tree
    for value in (low,high):
        assert evaluate_tree(expression_tree(predicate.removesuffix(' and')),Record(p=Record(normalizedAction=value)),scalar=Q)
    binding=ShieldBinding(path,MotorShield(MotorModel()))
    with pytest.raises(ValueError,match='cannot realize'):binding.command(.5,60.,60.)
    assert binding.command(1.,-60.,60.)<1.


def test_closed_unrepresentable_command_endpoint_rounds_inward(tmp_path):
    low,high=command_domain(changed(tmp_path,'decimal',replaced(MOTOR,DOMAIN,
        'p.normalizedAction >= -0.1 and p.normalizedAction <= 0.1 and')))
    assert Q(-1,10)<=low<=high<=Q(1,10)


def test_empty_representable_command_domain_is_rejected(tmp_path):
    with pytest.raises(ValueError,match='no binary64'):
        command_domain(changed(tmp_path,'empty',replaced(MOTOR,DOMAIN,'p.normalizedAction > 0.0 and p.normalizedAction < 0.0 and')))


def policy_variant(tmp_path,prefix='',suffix=''):
    text=replaced(MOTOR,CALL,prefix+CALL)
    if suffix:text=text.replace(AFTER_CALL,AFTER_CALL+suffix,1)
    path=changed(tmp_path,'policy',text);spec=extract_linear(path,linear=True)
    return path,spec,SourceProgram(path,spec)


def test_ordered_controller_writes_persist_and_use_the_received_sensor_packet(tmp_path):
    path,spec,p=policy_variant(tmp_path,
        '            assign normalizedSpeedReference := normalizedSpeedReference + reading.omega;\n',
        '            assign normalizedSpeedReference := 2.0 * normalizedSpeedReference;\n')
    raw=list(p.sample([0.,0.],[0.]));raw[p.fields.index('omega')]=.125
    for expected in (.125,.375,.875):
        p.stage_packet(raw);inputs=p.controller_inputs(raw,p.source_context())
        assert float(inputs['normalizedSpeedReference'])==expected
        p.advance_context([0.,0.],[0.,0.],0.,0.,raw)
    clone=p.fork();clone.stage_packet(raw);clone.advance_context([0.,0.],[0.,0.],0.,0.,raw)
    assert clone.context!=p.context
    assert check_contract(path,spec,p.record)['verified']


def test_active_runtime_applies_source_reference_write_before_controller(tmp_path):
    from tools.evaluate_repaired_kf_shields import admission_guard
    path,_,_=policy_variant(tmp_path,'            assign normalizedSpeedReference := 0.25;\n')
    class Probe:
        def __init__(self):self.first=None;self.last=None
        def __call__(self,values,owner):
            if self.first is None:self.first=float(values['normalizedSpeedReference'])
            self.last=float(values['normalizedSpeedReference']);return 0.
    probe=Probe();e=create_linear_execution(path,MotorShield(MotorModel()),DETECTOR,1,linear=True,start_error=START_ERROR,controller=probe)
    with admission_guard(e):e.initialize();e.step()
    assert probe.first==probe.last==.25
    assert e.statistics['admission_hidden_state_reads']==0


def test_unreported_physical_controller_input_is_rejected(tmp_path):
    path=changed(tmp_path,'unreported',replaced(MOTOR,REFERENCE,
        '                in normalizedSpeedReference := plant.speedRadiansPerSecond;'))
    with pytest.raises(ValueError,match='unreported physical state'):extract_contract(path,extract_linear(path,linear=True))


def test_context_written_by_another_part_is_rejected(tmp_path):
    # The system's clock is advanced by the system's own step, not the controller's.
    path=changed(tmp_path,'timer',replaced(MOTOR,REFERENCE,'                in normalizedSpeedReference := currentTimeSeconds;'))
    with pytest.raises(ValueError,match='outside the compiled owning action'):
        extract_contract(path,extract_linear(path,linear=True))


def test_context_validation_does_not_reset_source_updates(tmp_path):
    _,_,p=policy_variant(tmp_path,'            assign normalizedSpeedReference := normalizedSpeedReference + 0.125;\n')
    raw=p.sample([0.,0.],[0.]);p.stage_packet(raw);p.advance_context([0.,0.],[0.,0.],0.,0.,raw)
    key='system::controller::normalizedSpeedReference'
    before=p.source_context();assert before[key]==.125
    assert p.source_context({key:before[key]})==before
