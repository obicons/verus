"""Certificate-bound use of the shared dispatcher with existing box shields."""
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib,json
from collections.abc import Mapping
from types import MappingProxyType
from .kf_protocol import DispatchGate


def plain(value):
    if isinstance(value,Mapping):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value


def freeze(value):
    if isinstance(value,Mapping):return MappingProxyType({k:freeze(v) for k,v in value.items()})
    if isinstance(value,(tuple,list)):return tuple(map(freeze,value))
    return value


def canonical(value):return json.dumps(plain(value),sort_keys=True,separators=(',',':'),allow_nan=False)
_FACTORY=object()


def verify_envelope(device,directory):
    directory=Path(directory)
    if device not in __import__('clarity.methods', fromlist=['linear_models']).linear_models() or not (directory/'repaired.json').is_file():raise ValueError('a linear KF bundle is required')
    from .kf_repair import check
    checked=check(directory)
    if not checked.get('verified'):raise ValueError('certificate verification failed')
    setup=json.loads((directory/'setup.json').read_text())
    envelope=json.loads((directory/'envelope.json').read_text())
    profile=setup['profile']
    if profile['device']!=device:raise ValueError('repaired device mismatch')
    horizon=profile['horizon']
    identity=tuple((p.name,hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(directory.iterdir())
        if p.suffix in ('.json','.jsonl') and p.name!='independent-check.json')
    payload=canonical(dict(device=device,horizon=horizon,envelope=envelope,profile=profile))
    return VerifiedEnvelope(device,envelope,horizon,identity,profile,hashlib.sha256(payload.encode()).hexdigest(),_FACTORY)


@dataclass(frozen=True)
class VerifiedEnvelope:
    device:str
    envelope:dict
    horizon:int
    identity:tuple
    profile:object=None
    content_sha256:str=''
    _authority:object=None
    source_shield:object=None

    def __post_init__(self):
        if self._authority is not _FACTORY:raise ValueError('verified envelope factory required')
        actual=hashlib.sha256(canonical(dict(device=self.device,horizon=self.horizon,envelope=self.envelope,profile=self.profile)).encode()).hexdigest()
        if actual!=self.content_sha256:raise ValueError('verified contents changed')
        object.__setattr__(self,'envelope',freeze(self.envelope))
        object.__setattr__(self,'profile',freeze(self.profile))

    def runtime_binding(self,model_sha256,config,*,gain=None,residual_covariance=None):
        config=asdict(config) if hasattr(config,'__dataclass_fields__') else dict(config)
        if model_sha256!=self.envelope['model_sha256']:raise ValueError('runtime model mismatch')
        if canonical(config)!=canonical(self.envelope['config']):raise ValueError('runtime detector configuration mismatch')
        expected=self.envelope['convergence']
        if gain is None or residual_covariance is None:raise ValueError('stored linear KF matrices required')
        gain=gain.tolist() if hasattr(gain,'tolist') else gain
        residual_covariance=residual_covariance.tolist() if hasattr(residual_covariance,'tolist') else residual_covariance
        if canonical(gain)!=canonical(expected['gain']):raise ValueError('runtime gain mismatch')
        if canonical(residual_covariance)!=canonical(expected['normalization']):raise ValueError('runtime residual covariance mismatch')
        return (self.device,self.identity,self.content_sha256,model_sha256,canonical(config))


class ProtectedBoxShield:
    """Retired interface: initialization and detector evidence must be owned."""
    def __init__(self,*args,**kwargs):
        raise TypeError('use ProtectedExecution with owned initialization, detector and commit')
