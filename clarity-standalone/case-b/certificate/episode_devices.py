"""Per-device pieces of the episode runs: shield selector and the safety audit.

The audit is evidence only (the proof covers whole holds). It reads the true
state at hold endpoints, outside admission:
- pendulum: the SysML capture angle;
- buck: the SysML current limit (strict) and voltage range;
- motor: the SysML current limit.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)



def selector_factory(device):
    # The table shield on the KF uncertainty box (clarity/verification/taylor_box.py),
    # for every KF device.
    from clarity.verification.taylor_box import taylor_selector_factory
    return taylor_selector_factory


_BOUNDS = {}


def _bounds(device):
    """Per plant state with SysML safety bounds (the DSTL companion's throughout-each-hold bounds):
    (index, (low, strict), (high, strict))."""
    if device not in _BOUNDS:
        from clarity.uniform_model import load, model_path
        from clarity.taylor_lookup.table_inputs import companion, hold_bounds
        u = load(model_path(device)); paths = [k.replace('::', '.') for k in u.state_keys]
        b = hold_bounds(companion(device))
        _BOUNDS[device] = [(i, *b[p]) for i, p in enumerate(paths) if p in b and None not in b[p]]
    return _BOUNDS[device]


def audit(device, state, limits=None):
    """(safe, region value in [0, 1] means inside) for one true state, from the SysML safety bounds:
    safe when every bounded state is within its bounds (strict where the SysML says so); the value
    is the largest fraction of a bounded state's range used, measured from the range's middle."""
    x = [float(v) for v in state]; ok = True; used = 0.0
    for i, (lo, slo), (hi, shi) in _bounds(device):
        lo, hi = float(lo), float(hi)
        ok &= (lo < x[i] if slo else lo <= x[i]) and (x[i] < hi if shi else x[i] <= hi)
        used = max(used, abs(x[i]-(lo+hi)/2)/((hi-lo)/2))
    return ok, used


def limits(device, context, domains):
    if _method(device) == 'free-coordinate':
        return dict(capture=float(Q(context['safety_limits'][1])))
    if _method(device) == 'offset':
        from clarity.prepared_devices.models import DeviceModel
        a, b, c, d = DeviceModel(device).bounds
        return dict(current=float(b), voltage=(float(c), float(d)))
    from clarity.dc_motor.model import MotorModel
    return dict(current=float(MotorModel().I))   # the SysML current limit
