"""Reject changed native decisions: core.h, the generated gate and actuator, the constants, the dispatch."""
import pytest

from test_step_preservation import source, application_imports, ChangedSource
from case_b_proof.algebra import CertificateError
from case_b_proof.native_application import (check_core, check_gate, check_gate_text, check_evidence, check_actuators,
    check_actuator_text, check_generator, check_dispatch, check_native, CORE_PATH, GENERATE, NATIVE, RUNTIME)
from case_b_proof.runtime_order import NativeControlSlice


@pytest.mark.parametrize('old,new', (
    ('REQUIRE(gate_authorize(s),E_AUTHORIZE);', 'gate_authorize(s);'),
    ('if(!(updated<=THR)){s->alarm=true;return E_ALARM;}', 'if(updated>THR){s->alarm=true;return E_ALARM;}'),
    ('STEP(actuator_preview(s));\n STEP(shield_facts(s));', 'STEP(shield_facts(s));\n STEP(actuator_preview(s));'),
    ('if(!(add_up(err,coef)<=PBUD[i]))return E_PREDICTION;', 'if(!(err<=PBUD[i]))return E_PREDICTION;'),
    ('s->gate=s->after;s->held_input=s->actual;', 's->gate=s->after;s->held_input=s->action;'),
    ('s->gate.phase=PHASE_halted;s->refusals', 's->refusals'),
))
def test_core_mutations(source, tmp_path, old, new):
    with pytest.raises(CertificateError):
        check_core(ChangedSource(source, tmp_path, CORE_PATH, old, new))


@pytest.mark.parametrize('old,new', (
    ('e.alarm=s->alarm!=0;', 'e.alarm=false;'),
    ('e.dispatch_epoch=s->epoch;e.delivered_action=token(s->action);', 'e.dispatch_epoch=s->epoch;e.delivered_action=token(s->actual);'),
))
def test_evidence_mutations(source, tmp_path, old, new):
    with pytest.raises(CertificateError):
        check_evidence(ChangedSource(source, tmp_path, CORE_PATH, old, new))


@pytest.mark.parametrize('old,new', (
    ('(!e.alarm)', 'e.alarm'),
    ('(((__int128)e.packet_epoch)==(((__int128)g.step)+((__int128)1)))', '(((__int128)e.packet_epoch)==((__int128)g.step))'),
    ('return Transition{n,true};', 'return Transition{n,false};'),
    ('n.checked_action=(uint64_t)', 'n.checked_action=(int64_t)'),
))
def test_gate_mutations(old, new):
    from clarity.native_step.generate import gate_source
    text, phases = gate_source()
    assert check_gate_text(text, phases)['verified']
    assert old in text
    with pytest.raises(CertificateError):
        check_gate_text(text.replace(old, new, 1), phases)


@pytest.mark.parametrize('device', ('pendulum', 'motor', 'buck'))
@pytest.mark.parametrize('mutation', ('guard', 'effect', 'selection', 'one'))
def test_actuator_mutations(source, device, mutation):
    from clarity.verification.linear_spec import actuator_program
    from clarity.native_step.generate import actuator_source
    program = actuator_program(source/'sysml-models/uniform'/device/'model.sysml')
    text = actuator_source(program)
    assert check_actuator_text(text, program)
    if mutation == 'guard':
        changed = text.replace('<=', '<', 1) if '<=' in text else text.replace('>=', '>', 1)
    elif mutation == 'effect':
        changed = text.replace('if(selected==0){', 'if(selected==1){', 1)
    elif mutation == 'selection':
        changed = text.replace('if(count!=1)return E_ACTUATOR;', '', 1)
    else:
        changed = text.replace('count++;selected=0;', 'selected=0;', 1)
    assert changed != text
    with pytest.raises(CertificateError):
        check_actuator_text(changed, program)


@pytest.mark.parametrize('old,new', (
    ("pbud = [down(v) for v in bounds['prediction_arithmetic']]", "pbud = [upper(v) for v in bounds['prediction_arithmetic']]"),
    ("thr = down(Q(float(profile['config']['cusum_threshold'])))", "thr = upper(Q(float(profile['config']['cusum_threshold'])))"),
    ("drift = down(", "drift = upper("),
    ('return upper(k*UNIT/(1-k*UNIT)) if k else 0.0', 'return rn(k*UNIT/(1-k*UNIT)) if k else 0.0'),
    ('IBD={literal(down(binding.input_bound))}', 'IBD={literal(float(binding.input_bound))}'),
    ('return math.nextafter(f, -math.inf) if Q(f) > q else f', 'return f'),
    ("support.append(([v*scale for v in row], const*scale, down(Q(allowance[k])*scale), k))",
     "support.append(([v*scale for v in row], const*scale, upper(Q(allowance[k])*scale), k))"),
))
def test_generator_mutations(source, tmp_path, old, new):
    with pytest.raises(CertificateError):
        check_generator(ChangedSource(source, tmp_path, GENERATE, old, new))


@pytest.mark.parametrize('relative,old,new', (
    (RUNTIME, 'except Unsupported:\n                if native:raise', 'except Exception:\n                if native:raise'),
    (NATIVE, 'actual = d[native.o_actual]', 'actual = d[native.o_action]'),
    (NATIVE, "b.q[native.o_binding_ok] = int(self.binding == d['_gate'].binding)", 'b.q[native.o_binding_ok] = 1'),
    (NATIVE, 'super()._initialize()\n', 'pass\n'),
))
def test_dispatch_mutations(source, tmp_path, relative, old, new):
    with pytest.raises(CertificateError):
        check_dispatch(ChangedSource(source, tmp_path, relative, old, new))


@pytest.mark.parametrize('old,new', (
    ('            rc = native.begin(b.ptr)\n            if rc:raise native.fail(rc)\n', '            rc = native.begin(b.ptr)\n'),
    ('delivered = io.commit(self._owner, action, actual)', 'delivered = io.commit(self._owner, action, proposal)'),
    ('            native.halt(b.ptr)\n            raise', '            raise'),
))
def test_native_control_slice_rejects(source, old, new):
    runtime = (source/RUNTIME).read_text(); native = (source/NATIVE).read_text(); core = (source/CORE_PATH).read_text()
    assert old in native
    with pytest.raises(CertificateError):
        NativeControlSlice(runtime, native.replace(old, new, 1), core)


def test_actual_native_decision(source):
    assert check_native(source)['verified']
    runtime = (source/RUNTIME).read_text(); native = (source/NATIVE).read_text(); core = (source/CORE_PATH).read_text()
    slice_ = NativeControlSlice(runtime, native, core)
    assert slice_.binding()['physical_advance_sites'] == 1
    assert 'authorized_checked_before_physical_advance' in slice_.model()
