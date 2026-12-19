"""Standalone source extraction, KF generation, error calculations and checking."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from pathlib import Path
import hashlib
import json

from .linear_spec import extract_linear
from .linear_check import check_extraction
from .linear_kf import construct_kf
from .linear_bounds import derive_bounds


def _detector(configuration):
    if set(configuration)!={'cusum_threshold','cusum_drift'}:
        raise ValueError('only CUSUM threshold and drift are detector inputs')
    result={key:str(Q(value)) for key,value in configuration.items()}
    if any(Q(value)<=0 for value in result.values()):raise ValueError('positive detector configuration required')
    return result


def build_linear_block(model,shield,detector,steps,*,linear,start_error):
    """start_error: the converged start's bound, in every state (ASSUMPTIONS.md 4.9)."""
    spec=extract_linear(model,linear=linear)
    extraction=check_extraction(model,spec)
    from .linear_contract import extract_contract
    runtime=extract_contract(model,spec)
    kf=construct_kf(spec)
    settings=_detector(detector)
    bounds=derive_bounds(model,spec,kf,shield,settings,steps,str(start_error))
    from .linear_enclosure import derive_enclosure
    enclosure=derive_enclosure(spec,kf,bounds,runtime,settings,steps)
    return dict(schema='clarity.linear-construction.v1',model=spec,kf=kf,bounds=bounds,
                runtime=runtime,enclosure=enclosure,threat=dict(steps=steps,attacked_sensors=1,sensor_identity='unknown'),
                detector=settings,horizon=steps,extraction_check=extraction)


def check_linear_block(model,shield,detector,steps,record,*,linear,start_error):
    if linear is not True:raise ValueError('the linear classification is required')
    if set(record)!={'schema','model','kf','bounds','detector','horizon','threat','extraction_check','runtime','enclosure'} or record['schema']!='clarity.linear-construction.v1':
        raise ValueError('invalid linear block record schema')
    if record['detector']!=_detector(detector) or record['horizon']!=steps:
        raise ValueError('linear block detector/threat input mismatch')
    if record['threat']!=dict(steps=steps,attacked_sensors=1,sensor_identity='unknown'):
        raise ValueError('linear block detector/threat input mismatch')
    extraction=check_extraction(model,record['model'])
    if extraction!=record['extraction_check']:raise ValueError('linear extraction-check record mismatch')
    from .linear_contract import check_contract
    check_contract(model,record['model'],record['runtime'])
    expected_kf=construct_kf(record['model'])
    if expected_kf!=record['kf']:raise ValueError('source-generated KF reconstruction mismatch')
    expected_bounds=derive_bounds(model,record['model'],expected_kf,shield,_detector(detector),steps,str(start_error))
    if expected_bounds!=record['bounds']:raise ValueError('source-generated error-bound reconstruction mismatch')
    from .linear_enclosure import derive_enclosure
    if record['enclosure']!=derive_enclosure(record['model'],expected_kf,expected_bounds,record['runtime'],_detector(detector),steps,witnesses=record['enclosure']):raise ValueError('source-sensor enclosure reconstruction mismatch')
    return dict(verified=True,source_sha256=record['model']['source_sha256'],horizon=steps,
                state_dimension=len(record['model']['state_fields']),measurements=len(record['model']['measurement_fields']),
                scope='source correspondence, generated linear KF and calculated numerical bounds from the converged start')


def write_linear_block(path,record):
    Path(path).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
