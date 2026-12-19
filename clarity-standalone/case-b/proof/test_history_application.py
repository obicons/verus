"""Mutations of the actual-to-witness and numerical endpoint connections."""
import copy
from pathlib import Path
from types import SimpleNamespace
import pytest

from test_step_preservation import source, bundles, profiles, application_imports, ChangedSource
from case_b_proof.algebra import CertificateError
from case_b_proof.history_application import bind_history, linear_history, linear_start
from case_b_proof.numerical_application import bind_numerical, conic_numerical


@pytest.mark.parametrize('relative,old,new', (
    ('clarity/verification/kf_checked_runtime.py', 'k=self.k\n', 'k=self.k*2\n'),
    ('clarity/verification/kf_checked_runtime.py', 'before=exact_mv(inverse(self.a),prior)', 'before=prior'),
    ('clarity/verification/kf_checked_runtime.py', "zip(error,self.profile['start_error_kf'])", "zip(error,self.profile['initial'])"),
    ('clarity/verification/kf_checked_runtime.py', 'self._packet_epoch=-1\n', 'self._packet_epoch=0\n'),
    ('clarity/verification/kf_checked_runtime.py',
     'self.initialized=True', 'self.cusum=Q(0);self.initialized=True'),
    ('clarity/verification/kf_checked_runtime.py', "for _ in range(kf['delay_steps']):", "for _ in range(kf['delay_steps']+1):"),
    ('clarity/verification/kf_checked_runtime.py', 'delivered=self.io.commit(self._owner,held,actual)', 'delivered=self.io.commit(self._owner,actual,actual)'),
))
def test_history_source_mutations(source, tmp_path, relative, old, new):
    changed = ChangedSource(source, tmp_path, relative, old, new)
    with pytest.raises(CertificateError):
        bind_history(changed)


@pytest.mark.parametrize('relative,old,new', (
    ('clarity/verification/kf_endpoint.py', 'other.lo <= 0 <= other.hi', 'False'),
    ('clarity/verification/kf_endpoint.py', 'return Binary64(-self.hi, -self.lo)', 'return Binary64(-self.lo, -self.hi)'),
))
def test_numerical_source_mutations(source, tmp_path, relative, old, new):
    changed = ChangedSource(source, tmp_path, relative, old, new)
    with pytest.raises(CertificateError):
        bind_numerical(changed)


@pytest.mark.parametrize('device', ('pendulum', 'motor'))
def test_linear_history_rejects_wrong_budget_and_selection(profiles, device):
    bad = copy.deepcopy(profiles[device])
    bad['measurement'][0] = '123'
    with pytest.raises(CertificateError, match='budget mismatch'):
        linear_history(bad)
    bad = copy.deepcopy(profiles[device])
    bad['construction']['kf']['C'][0][0] = '0'
    with pytest.raises(CertificateError, match='actual observation'):
        linear_history(bad)


@pytest.mark.parametrize('device', ('pendulum', 'motor', 'buck'))
@pytest.mark.parametrize('field', ('start_error', 'start_error_kf', 'initial', 'w'))
def test_converged_start_rejects_another_start(source, profiles, device, field):
    bad = copy.deepcopy(profiles[device])
    bad[field] = [str(2*__import__('fractions').Fraction(v)+1) for v in bad[field]]
    with pytest.raises(CertificateError):
        linear_start(bad, source)


def test_actual_converged_start(source, profiles):
    for device in ('pendulum', 'motor', 'buck'):
        assert linear_start(profiles[device], source)['verified']


def test_actual_history_and_numerical_source(source):
    assert bind_history(source)['verified']
    assert bind_numerical(source)['verified']


def test_induction_runner_reads_multiline_case_outcome(tmp_path, monkeypatch):
    from case_b_proof import runner
    job = SimpleNamespace(name='multiline', engine='induction', expected='proved', statement='', dependencies=(),
        source='MODULE main\nVAR x : boolean;\nINVARSPEC x;\nINVARSPEC !x;\n')
    transcript = '-- invariant (case x : TRUE;\n TRUE : FALSE; esac) is true\n-- invariant !x is true\n'
    monkeypatch.setattr(runner.subprocess, 'run', lambda *args, **kwargs:
        SimpleNamespace(stdout=transcript, stderr='', returncode=0))
    result = runner.run_job(job, tmp_path, Path('/unused/nuXmv'), 1)
    assert result['passed'] and result['true'] == 2


@pytest.mark.parametrize('mutation', ('missing', 'escape', 'false', 'source'))
def test_application_links_reject_missing_or_rejected_evidence(tmp_path, mutation):
    import json
    from case_b_proof.application_links import bind_artifacts
    relative = 'evidence.json'
    value = dict(verified=True)
    if mutation == 'escape':
        relative = '../evidence.json'
    elif mutation == 'false':
        value = [dict(verified=False)]
    elif mutation == 'source':
        value['source_sha256'] = dict(unknown='different')
    if mutation != 'missing':
        (tmp_path/'evidence.json').write_text(json.dumps(value))
    claims = dict(history=dict(statement='check',evidence=[relative],remaining_premises=[]))
    with pytest.raises(CertificateError):
        bind_artifacts(tmp_path,claims,{})
