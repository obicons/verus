"""Mutation tests for the numerical proof checker, using compact saved artifacts."""
import copy
import json
import os
from pathlib import Path
import pytest

from case_b_proof.algebra import CertificateError, Poly
from case_b_proof.support import linear_witness, hash_rational
from case_b_proof.conic import bank_identity


@pytest.fixture(scope='module')
def evidence():
    root = Path(__file__).resolve().parents[1]
    bundles = Path(os.environ.get('CASE_B_PROOF_EVIDENCE', str(root/'evidence/artifacts/kf_shield_uniform_20261113')))
    result = {}
    for device in ('pendulum', 'motor', 'buck'):
        directory = bundles/device/'synthesis'
        profile = json.loads((directory/'setup.json').read_text())['profile']
        row = json.loads((directory/'certificates.jsonl').read_text().splitlines()[-1])
        result[device] = profile, row
    return result


@pytest.mark.parametrize('device', ('pendulum', 'motor', 'buck'))
def test_source_witness_identity_and_shrunken_bound(device, evidence):
    p, row = evidence[device]
    check = linear_witness
    check(p, row)
    bad = copy.deepcopy(row)
    bad['bound'] = '0'
    with pytest.raises(CertificateError, match='below'):
        check(p, bad)


@pytest.mark.parametrize('device', ('pendulum', 'motor', 'buck'))
def test_wrong_target_is_not_repaired_by_a_loose_published_bound(device, evidence):
    p, row = evidence[device]
    check = linear_witness
    bad = copy.deepcopy(row)
    bad['bound'] = '1000000000000000'
    bad['target'][0] = '12345'
    with pytest.raises(CertificateError, match='target mismatch'):
        check(p, bad)


@pytest.mark.parametrize('device', ('pendulum', 'motor'))
def test_uncertified_window_start_cannot_be_substituted(device, evidence):
    p, row = evidence[device]
    bad = copy.deepcopy(row)
    bad['initial'] = p['initial']
    with pytest.raises(CertificateError, match='window-start'):
        linear_witness(p, bad)


def test_polynomial_equality_collects_cross_terms_exactly():
    x, y = Poly.variable('x'), Poly.variable('y')
    assert ((x+y)**2).equals(x*x+2*x*y+y*y)
    assert not ((x+y)**2).equals(x*x+y*y)


def test_exact_proof_hash_handles_long_rationals_without_decimal_conversion():
    from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
    import hashlib
    large = Q((1 << 50000)+1, (1 << 40000)+3)
    a, b = hashlib.sha256(), hashlib.sha256()
    hash_rational(a, large)
    hash_rational(b, -large)
    assert a.digest() != b.digest()


def test_conic_polynomial_rejects_bad_effective_bound():
    from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
    w = [[Q(1), Q(0)], [Q(0), Q(1)]]
    bank = dict(tau=['2', '2'], slack=[['1', '0'], ['0', '1']],
                effective=[['2', '0'], ['0', '2']], cost='4')
    bank_identity(w, w, [Q(1), Q(1)], bank)
    bad = copy.deepcopy(bank)
    bad['effective'][0][0] = '1'
    with pytest.raises(CertificateError, match='polynomial identity'):
        bank_identity(w, w, [Q(1), Q(1)], bad)


def test_conic_polynomial_rejects_nonpositive_slack():
    from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
    bank = dict(tau=['0'], slack=[['-1']], effective=[['1']], cost='0')
    with pytest.raises(CertificateError, match='positive matrix pivot'):
        bank_identity([[Q(1)]], [[Q(1)]], [Q(1)], bank)


@pytest.mark.parametrize('old,new', (('self._plant.advance(expected)', 'self._plant.advance(executed)'),
                                    ('self.io.commit(self._owner,action,actual)', 'self.io.commit(self._owner,action,center)'),
                                    ('delivered_action=action_token(action)', 'delivered_action=action_token(actual)'),
                                    ('self._commit(action,center,epoch,packet=packet)', 'self._commit(action,center,epoch,packet=packet,protected=False)')))
def test_source_control_rejects_wrong_argument_bindings(old, new):
    from case_b_proof.runtime_order import ControlSlice
    local = Path(__file__).resolve().parents[1]/'source-snapshot'
    root = Path(os.environ.get('CASE_B_PROOF_SOURCE', str(local)))
    source = (root/'clarity/verification/kf_checked_runtime.py').read_text()
    assert old in source
    with pytest.raises(CertificateError):
        ControlSlice(source.replace(old, new, 1))


def test_source_control_slice_is_nonempty():
    from case_b_proof.runtime_order import ControlSlice
    local = Path(__file__).resolve().parents[1]/'source-snapshot'
    root = Path(os.environ.get('CASE_B_PROOF_SOURCE', str(local)))
    source = (root/'clarity/verification/kf_checked_runtime.py').read_text()
    slice_ = ControlSlice(source)
    assert slice_.binding()['physical_advance_sites'] == 1
    assert 'authorized_checked_before_physical_advance' in slice_.model()
