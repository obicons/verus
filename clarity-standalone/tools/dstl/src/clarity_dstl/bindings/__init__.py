"""The DSTL binding: the generic SysML binding, which reads every fact from the model itself."""
import importlib,re
from pathlib import Path

# The generic binding reads every fact from the model itself; it is requested explicitly.
GENERIC='sysml'

def get_binding(kind):
    if kind!=GENERIC:raise ValueError(f'unsupported model kind: {kind}')
    return importlib.import_module('.'+kind,__name__)

def detect_model(path):
    if not Path(path).is_file():raise ValueError(f'cannot read model: {path}')
    return GENERIC

def extract_model(path,model_kind=None,horizon_seconds=None):
    detected=GENERIC if model_kind==GENERIC else detect_model(path)
    if model_kind is not None and model_kind!=detected:raise ValueError('requested model kind does not match original source')
    binding=get_binding(detected)
    if horizon_seconds is None:return binding.extract_model(path)
    return binding.extract_model(path,horizon_seconds=horizon_seconds)
