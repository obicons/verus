"""Reject damaged source bindings and insufficient preservation certificates."""
import ast
import copy
import json
import os
import sys
from pathlib import Path

import pytest

from case_b_proof.algebra import CertificateError
from case_b_proof.runtime_equations import EquationBinding
from case_b_proof.backend_bindings import check_backend_bindings
from case_b_proof.domain_closure import (
    linear_decision_certificate, endpoint_coefficient_certificate, box_quadratic_certificate,
)


@pytest.fixture(scope='module')
def source():
    local = Path(__file__).resolve().parents[1]/'source-snapshot'
    return Path(os.environ.get('CASE_B_PROOF_SOURCE', str(local)))


@pytest.fixture(scope='module', autouse=True)
def application_imports(source):
    previous = sys.path[:]
    sys.path[:0] = [str(source), str(source/'rl'), str(source/'sysml-models')]
    yield
    sys.path[:] = previous


@pytest.fixture(scope='module')
def bundles():
    local = Path(__file__).resolve().parents[1]/'evidence/artifacts/kf_shield_uniform_20261113'
    return Path(os.environ.get('CASE_B_PROOF_EVIDENCE', str(local)))


@pytest.fixture(scope='module')
def profiles(bundles):
    return {device: json.loads((bundles/device/'synthesis/setup.json').read_text())['profile']
            for device in ('pendulum', 'motor', 'buck')}


class ChangedSource:
    """Overlay one mutated file; all other reads use the pinned source."""
    def __init__(self, root, temporary, relative, old, new):
        self.root, self.relative = root, relative
        text = (root/relative).read_text()
        assert old in text
        self.file = temporary/'mutation.py'
        self.file.write_text(text.replace(old, new, 1))

    def __truediv__(self, relative):
        return self.file if relative == self.relative else self.root/relative


@pytest.mark.parametrize('old,new', (
    ('any(v>b for v,b in zip(error,allowed))', 'all(v>b for v,b in zip(error,allowed))'),
    ('abs(fq(v)-r)>b', 'abs(fq(v)-r)<b'),
    ('energy=joint[\'energy\']', 'energy=Q(0)'),
    ('self.inv=positive_inverse(self.s)', 'self.inv=positive_inverse(self.a)'),
    ('self.io.input_at(self.io.packet.epoch)', 'self.io.input_at(self.io.packet.epoch+1)'),
    ('self._packet_epoch=-1\n', 'self._packet_epoch=0\n'),
    ("held=float(u0)\n", "held=float(u0)\n        self._observe(self.io.packet)\n"),
))
def test_runtime_equation_mutations_are_rejected(source, tmp_path, old, new):
    changed = ChangedSource(source, tmp_path, 'clarity/verification/kf_checked_runtime.py', old, new)
    with pytest.raises(CertificateError):
        EquationBinding(changed).check()


@pytest.mark.parametrize('relative,old,new', (
    # Table shield: the runtime selector is taylor_box.py.
    ('clarity/verification/taylor_box.py',
     'downward(Q.from_float(float(c))-Q.from_float(float(rr)))', 'upward(Q.from_float(float(c))-Q.from_float(float(rr)))'),
    ('clarity/verification/taylor_box.py',
     'state_box=self._box(center, radius)', 'state_box=None'),
    ('clarity/verification/taylor_box.py',
     "raise ValueError('table shield refuses the uncertainty box: '+str(exc)) from exc", 'return -self.V, self.V'),
    ('clarity/verification/taylor_box.py',
     'lo, hi = max(lo, -self.V), min(hi, self.V)', 'lo, hi = -self.V, self.V'),
    ('clarity/verification/taylor_box.py', 'ok = lo <= float(actual) <= hi', 'ok = True'),
    ('clarity/verification/taylor_box.py',
     'return bool(ok and actuator), bool(actuator), bool(ok)', 'return bool(actuator), bool(actuator), bool(ok)'),
))
def test_backend_mutations_are_rejected(source, tmp_path, relative, old, new):
    changed = ChangedSource(source, tmp_path, relative, old, new)
    with pytest.raises(CertificateError):
        check_backend_bindings(changed)


@pytest.mark.parametrize('old,new', (
    ('range(owner._packet_epoch+1,owner.io.commits+1)', 'range(owner._packet_epoch+1,owner.io.commits)'),
    ('owner.io.input_at(epoch)', 'owner.io.input_at(epoch+1)'),
    ('physical=list(map(float,exact))', 'physical=list(map(float,state))'),
    ('tuple(physical[i] for i in indices)', 'tuple(physical)'),
))
def test_decision_mapping_mutations_are_rejected(source, tmp_path, old, new):
    changed = ChangedSource(source, tmp_path, 'clarity/verification/linear_live.py', old, new)
    with pytest.raises(CertificateError):
        EquationBinding(changed).check()


def test_actual_source_bindings(source):
    assert EquationBinding(source).check()['verified']
    assert check_backend_bindings(source)['verified']


def test_motor_conversion_cannot_use_zero_margin(profiles):
    bad = copy.deepcopy(profiles['motor'])
    bad['decision_rounding'] = ['0', '0']
    with pytest.raises(CertificateError, match='conversion exceeds'):
        linear_decision_certificate(bad)


@pytest.mark.parametrize('device', ('pendulum', 'motor'))
def test_endpoint_certificate_rejects_uncovered_source_error(profiles, device):
    bad = copy.deepcopy(profiles[device])
    bad['construction']['kf']['phi_tail'] = '1'
    with pytest.raises(CertificateError, match='omits a source-flow'):
        endpoint_coefficient_certificate(bad)


def test_box_quadratic_requires_sufficient_norm_budget():
    from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
    with pytest.raises(CertificateError, match='exceeds the allocated'):
        box_quadratic_certificate([[Q(1)]], [Q(1)], Q(0))
