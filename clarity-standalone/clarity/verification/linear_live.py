"""Active-runtime operations driven by the checked linear construction record."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .linear_kf import matrix,mv,point_map


def controller_inputs(owner,packet):
    requested=owner.controller.source_context(owner) if hasattr(owner.controller,'source_context') else None
    context=owner.io.program.source_context(requested)
    return owner.io.program.controller_inputs(packet.values,context)


def decision_state(owner):
    value=list(owner.estimate)
    for epoch in range(owner._packet_epoch+1,owner.io.commits+1):
        value=list(owner._point_prediction(owner.io.input_at(epoch),estimate=value))
    return value


def decision_center(owner):
    block=owner.profile['construction'];kf=block['kf'];spec=block['model']
    state=decision_state(owner);inverse=owner._inverse_coordinates
    exact=mv(inverse,[Q(float(value))-offset for value,offset in zip(state,owner._coordinate_offset)])
    physical=list(map(float,exact))
    if any(abs(Q(value)-target)>owner._arith for value,target in zip(physical,exact)):
        raise ValueError('source decision coordinate conversion exceeded calculated arithmetic budget')
    indices=block['bounds']['shield_region']['indices']
    return tuple(physical[i] for i in indices)


