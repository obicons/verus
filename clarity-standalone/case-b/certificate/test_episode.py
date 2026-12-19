"""Mutation tests: the closure must reject each broken composition."""
import copy, json, os
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from pathlib import Path
import pytest
from episode_closure import close


@pytest.fixture(scope='module')
def evidence():
    root = Path(os.environ['EPISODE_RUN'])

    def read(name):
        return json.loads((root/name).read_text())
    return dict(output=root, fact=read('episode-facts.json'), profile=read('envelope/setup.json')['profile'],
                context=read('contexts.json'), metadata=read('episode-interfaces.json'), results=read('results.json'),
                checks=read('application-checks.json'), parent=read('inherited-theorems.json'))


def test_closes_complete_only_with_a_fresh_rerun(evidence):
    result = close(**evidence)
    assert result['certificate_complete'] is True and result['open_obligations'] == []
    e = copy.deepcopy(evidence)
    e['checks']['independent_rerun']['evidence'] = e['checks']['independent_rerun']['reference']
    stale = close(**e)
    assert stale['certificate_complete'] is False and stale['open_obligations'][0]['id'] == 'independent-rerun'


@pytest.mark.parametrize('kind', ['start-epoch', 'long-episode', 'arm-start', 'missing-case', 'failed-proof', 'substituted-model',
                                  'wrong-error', 'missing-entry', 'alarmed-episode', 'substituted-radius', 'missing-control'])
def test_broken_composition_rejected(evidence, kind):
    if kind == 'arm-start' and evidence['fact']['device'] != 'pendulum':
        pytest.skip('only the pendulum has a free arm coordinate')
    e = copy.deepcopy(evidence)
    if kind == 'start-epoch':
        e['context']['start_epoch'] = 999
    elif kind == 'long-episode':
        e['fact']['decisions'] = e['profile']['horizon']+1
    elif kind == 'arm-start':
        e['checks']['episode_arm_domain']['initial'] = '1'
    elif kind == 'missing-case':
        e['context']['cases'].pop()
    elif kind == 'failed-proof':
        e['results'][0]['passed'] = False
    elif kind == 'substituted-model':
        e['results'][5]['smv_sha256'] = '0'*64
    elif kind == 'wrong-error':
        e['profile']['initial'] = ['1']*4
    elif kind == 'missing-entry':
        e['checks']['entry'] = []
    elif kind == 'alarmed-episode':
        e['checks']['runtime_episode'][0]['outcome'] = 'alarm'
    elif kind == 'substituted-radius':
        e['context']['cases'][0]['runtime_radius'][0] = '100'
    else:
        e['results'] = [r for r in e['results'] if r['name'] != 'negative-start-region']
    with pytest.raises(ValueError):
        close(**e)


def test_arm_certificate_rejects_a_window_longer_than_the_source_domain(evidence):
    if evidence['fact']['device'] != 'pendulum':
        pytest.skip('only the pendulum has a free arm coordinate')
    from case_b_proof.domain_closure import free_source_coordinate_certificate
    free = evidence['checks']['episode_arm_domain']
    delta = Q(free['period'])*Q(free['derivative_bound'])
    profile = copy.deepcopy(evidence['profile'])
    profile.update(horizon=int(Q(free['allocated'])/delta)+10)
    with pytest.raises(ValueError):
        free_source_coordinate_certificate(profile)


def test_episode_facts_come_from_sysml():
    from episode_source import facts, scenario_allowed
    fact = facts('pendulum')
    assert fact['decisions'] == 1000 and fact['delay'] == 1
    key, = fact['controller_inputs']
    assert scenario_allowed(fact, {key: '1.5707963'}) and not scenario_allowed(fact, {key: '1.6'})
    arm, pend, arm_rate, pend_rate = fact['state_keys']
    # displaced arm, tilted, moving; and starts outside every group.
    assert scenario_allowed(fact, {arm: '0.5'}) and scenario_allowed(fact, {pend: '-0.08'})
    assert scenario_allowed(fact, {arm: '0.2', pend: '0.05', arm_rate: '-0.7', pend_rate: '0.4'})
    assert scenario_allowed(fact, {pend: '0.01'})  # moving group
    assert not scenario_allowed(fact, {arm: '0.5', pend_rate: '0.1'}) and not scenario_allowed(fact, {arm: '0.1', pend: '0.06'})
    assert len(fact['start_groups']) == 5  # rest, displaced arm, tilted (two signs), moving


@pytest.mark.parametrize('start,allowed', [([0.2, 0.05, -0.7, 0.4], True), ([0.5, 0., 0., 0.], True), ([0.53, 0., 0., 0.], False), ([0., 0.08, 0.1, 0.], False)])
def test_runtime_accepts_only_sysml_starts(start, allowed):
    from clarity.verification.kf_checked_runtime import SourceModelIO
    from clarity.pendulum.residual_detector import PendulumPhysics
    model = PendulumPhysics.from_sysml()
    if allowed:
        io = SourceModelIO('pendulum', model, start)
        # Four memoryless sensors (one per state): no sensor memory, and each
        # first reading is within its sensor's precision of the true start.
        from fractions import Fraction
        spec = io.program.spec
        assert spec['memory_keys'] == [] and len(spec['full_reading_fields']) == 4
        fields = list(io.program.fields)
        for name, true in zip(spec['full_reading_fields'], start):
            step = Fraction(spec['quantization'][name])
            assert abs(Fraction(float(io.initial_packet.values[fields.index(name)])) - Fraction(true)) <= step/2
    else:
        with pytest.raises(ValueError):
            SourceModelIO('pendulum', model, start)


@pytest.mark.parametrize("start,allowed", [([250., 0.], True), ([-250., 0.], True), ([260., 0.], False), ([0., 1.], False)])  # SysML start range +-250 rad/s
def test_motor_runtime_accepts_only_sysml_starts(start, allowed):
    from clarity.verification.kf_checked_runtime import SourceModelIO
    from clarity.dc_motor.model import MotorModel
    if allowed:
        assert not SourceModelIO('motor', MotorModel(), start).start_is_declared_default
    else:
        with pytest.raises(ValueError, match='SysML initial conditions'):
            SourceModelIO('motor', MotorModel(), start)
