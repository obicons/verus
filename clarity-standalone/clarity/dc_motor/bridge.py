"""Binary64 allowances of the motor's table shield: the bridge conversion budget around an accepted voltage and
the domain padding, checked against the rounding of the motor model's arithmetic."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from clarity.dc_motor.shield import MotorShield

from clarity.design import load as _design
from clarity.methods import only as _only
_MODEL = _only('centred')   # the model whose SysML properties choose this method (clarity.methods)

_M=__import__('clarity.design', fromlist=['margins']).margins(_MODEL)   # Rounding-margins.json
DOMAIN_PADDING=Q(_M['domain_padding'])
BRIDGE_BUDGET=Q(_M['bridge_budget'])


def rounding_budgets(model):
    s=MotorShield(model);unit=Q(1,2**52);tiny=Q(1,2**1074)
    speed=s.taylor.initial_speed_bound;c=Q.from_float(s.c);z=Q.from_float(s.z)
    domain=abs(z-s.zq)+abs(c-s.cq)*s.Iq+8*unit*(speed+abs(c)*s.Iq+abs(z)+1)+16*tiny
    # The pinned bridge uses fewer than 64 bounded elementary operations.
    # This conservative absolute budget includes both bridge and V*action.
    bridge=64*unit*(s.Vq+1)+128*tiny
    if domain>=DOMAIN_PADDING or bridge>=BRIDGE_BUDGET:raise ValueError('binary64 compatibility budget')
    return dict(domain_absolute_error_bound=str(domain),domain_padding=str(DOMAIN_PADDING),
                bridge_absolute_error_bound=str(bridge),bridge_budget=str(BRIDGE_BUDGET))
