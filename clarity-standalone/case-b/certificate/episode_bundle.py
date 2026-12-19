"""Checked Case B bundle whose dispatch horizon is the SysML episode deadline.

The bundle's lifetime is exactly the SysML deadline in decisions, and that deadline must
not exceed the attack length the support envelope covers. checked_bundle reconstructs the
parent's source envelope, checks the profile and envelope against it and replays the support.

The certificate (compose_episode.py) runs every check and records the hashes of the bundle files
it checked (bundle-checked.json in its run folder, record_checked). A later reader of the same run
(the honest runs, the attack batteries) skips the two reconstructions only when every one of those
files still has the recorded hash, so it reads exactly the bytes the certificate checked; otherwise
it runs them again.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from dataclasses import dataclass
from pathlib import Path
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import copy
import hashlib
import json


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)


_AUTHORITY = object()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def payload(device, envelope, profile, decisions):
    return dict(device=device, support_horizon=profile['horizon'], episode_decisions=decisions,
                envelope=envelope, profile=profile)


@dataclass(frozen=True)
class CheckedEpisodeEnvelope:
    device: str
    envelope: object
    horizon: int
    identity: tuple
    profile: object
    content_sha256: str
    _authority: object = None
    source_shield: object = None

    def __post_init__(self):
        from clarity.verification.kf_dispatch import canonical, freeze
        if self._authority is not _AUTHORITY:
            raise ValueError('checked episode factory required')
        actual = hashlib.sha256(canonical(payload(self.device, self.envelope, self.profile, self.horizon)).encode()).hexdigest()
        if actual != self.content_sha256:
            raise ValueError('episode bundle contents changed')
        object.__setattr__(self, 'envelope', freeze(self.envelope))
        object.__setattr__(self, 'profile', freeze(self.profile))

    def runtime_binding(self, model_sha256, config, *, gain=None, residual_covariance=None):
        from clarity.verification.kf_dispatch import VerifiedEnvelope
        return VerifiedEnvelope.runtime_binding(self, model_sha256, config, gain=gain, residual_covariance=residual_covariance)


CHECKED = 'bundle-checked.json'
PARENT_FILES = ('setup.json', 'envelope.json', 'certificates.jsonl')


def _files(directory, parent):
    """The hashes of the bundle files the reconstructions read: every .json/.jsonl of the
    envelope folder and the source envelope's files."""
    return dict(directory={p.name: digest(p) for p in sorted(Path(directory).iterdir()) if p.suffix in ('.json', '.jsonl')},
                parent={name: digest(Path(parent)/name) for name in PARENT_FILES})


def record_checked(directory, parent):
    """After every check passed: the hashes of the checked files, next to the envelope folder."""
    (Path(directory).parent/CHECKED).write_text(json.dumps(_files(directory, parent), indent=1, sort_keys=True)+'\n')


def _already_checked(directory, parent):
    path = Path(directory).parent/CHECKED
    return path.exists() and json.loads(path.read_text()) == _files(directory, parent)


def checked_bundle(directory, fact, *, parent):
    from clarity.verification.kf_dispatch import canonical
    from case_b_proof.support import check_support
    from clarity.verification.kf_repair import check, coarse
    directory, parent = Path(directory), Path(parent)
    recorded = _already_checked(directory, parent)   # the certificate checked these exact files
    if not recorded and not check(parent)['verified']:
        raise ValueError('original source envelope failed reconstruction')
    original = json.loads((parent/'setup.json').read_text())['profile']
    profile = json.loads((directory/'setup.json').read_text())['profile']
    envelope = json.loads((directory/'envelope.json').read_text())
    start = envelope['epoch_minus_one_error']
    expected = copy.deepcopy(original)
    expected['initial'] = start
    expected['coarse'] = [coarse(expected, h, list(map(Q, start))) for h in range(len(expected['S']))]
    if profile != expected:
        raise ValueError('unexpected profile change')
    if envelope['parent_sha256'] != {name: digest(parent/name) for name in ('setup.json', 'envelope.json', 'certificates.jsonl')}:
        raise ValueError('original source envelope identity mismatch')
    if start != profile['initial']:
        raise ValueError('envelope start error differs from checked profile')
    if profile['device'] != fact['device'] or envelope['model_sha256'] != profile['model_sha256'] or profile['model_sha256'] != fact['source_sha256']:
        raise ValueError('envelope model differs from the SysML episode model')
    decisions = fact['decisions']
    if type(decisions) is not int or not 0 < decisions <= profile['horizon']:
        raise ValueError('SysML episode is longer than the attack length the support covers')
    if envelope['horizon'] != profile['horizon']:
        raise ValueError('attack length mismatch')
    if canonical(envelope['config']) != canonical(profile['config']):
        raise ValueError('detector configuration mismatch')

    def matrix(value):
        return [[Q(v) for v in row] for row in value]
    if matrix(envelope['convergence']['gain']) != matrix(profile['K']) or matrix(envelope['convergence']['normalization']) != matrix(profile['S']):
        raise ValueError('stored converged KF differs')
    if not recorded and not check_support(directory)['verified']:
        raise ValueError('support replay failed')
    indices = profile['construction']['bounds']['shield_region']['indices']
    maxima = [Q(0)]*len(indices)
    for line in (directory/'certificates.jsonl').read_text().splitlines():
        row = json.loads(line)
        i = indices.index(row['coordinate'])
        scale = Q(profile['scale'][i])   # the SysML reading scale (1 for unscaled readings)
        maxima[i] = max(maxima[i], Q(row['bound'])*scale+Q(profile['decision_rounding'][i]))
    if list(map(Q, envelope['rational_radius'])) != maxima or any(Q(float(r)) < v for r, v in zip(envelope['radius'], maxima)):
        raise ValueError('published radius does not cover checked support')
    identity = tuple((p.name, digest(p)) for p in sorted(directory.iterdir()) if p.suffix in ('.json', '.jsonl'))
    content = hashlib.sha256(canonical(payload(fact['device'], envelope, profile, decisions)).encode()).hexdigest()
    return CheckedEpisodeEnvelope(fact['device'], envelope, decisions, identity, profile, content, _AUTHORITY)
