"""The shield tables' recovery regions (ASSUMPTIONS.md 3.2): generated data files
clarity/taylor_lookup/inputs/<model>-recovery-region.json, one per model.

Each model's recovery method is chosen from its SysML (clarity.methods: synthesis(), checker()).
A region file is a proposal of the synthesis (clarity/recovery_synthesis.py: binary64 and Clarabel,
computed from the SysML; margins and roundings from sysml-models/uniform/Rounding-margins.json). It holds only because the model's exact checker accepts it, in exact rationals:
  pendulum  clarity/pendulum/recoverability.py (certified_data)
  motor     clarity/dc_motor/taylor_recovery.py (_certify)
  buck      clarity/prepared_devices/buck_taylor_recovery.py (_certify)
  tanks     clarity/prepared_devices/tanks_taylor_recovery.py (_certify)
  reactor   clarity/cstr/taylor_recovery.py (_certify)
Those modules read the files (W, K, gamma, pieces; the ellipsoid lists of the tanks and the
reactor). The tables rebuild (regenerate.py) runs the synthesis programs, then the acceptance
of every region in a fresh process, before any table is built from the regions:
  python -m clarity.taylor_lookup.recovery_region --check pendulum,motor,buck,tanks,reactor [--report FILE]
"""
import json
from pathlib import Path

SCHEMA = 'clarity.recovery-region.v1'
INPUTS = Path(__file__).resolve().with_name('inputs')


def models():
    """The pipeline's continuous models (clarity.methods)."""
    from clarity.methods import models
    return models()


def synthesis(model):
    """The synthesis program of the model's recovery method (chosen from its SysML: clarity.methods)."""
    from clarity.methods import RECOVERY, recovery
    return RECOVERY[recovery(model)][0]


def checker(model):
    """The exact checker of the model's recovery method (chosen from its SysML: clarity.methods)."""
    from clarity.methods import RECOVERY, recovery
    return RECOVERY[recovery(model)][1]


def path(model):
    return INPUTS/f'{model}-recovery-region.json'


def check_header(data, model, where):
    if data.get('schema') != SCHEMA or data.get('model') != model:
        raise ValueError(f'not the recovery region of {model}: {where}')
    return data


def load(model, file=None):
    file = Path(file or path(model))
    return check_header(json.loads(file.read_text()), model, file)


def write(model, region, file=None):
    """Write a synthesized region: the header, then the region's own fields in order."""
    data = dict(schema=SCHEMA, model=model, synthesis=synthesis(model), checker=checker(model), **region)
    file = Path(file or path(model)); file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data, indent=1)+'\n')
    return file


def accept(model):
    """The exact checker's acceptance of the recorded region (raises when it fails): a compact report."""
    load(model)   # the header names this model
    from clarity.methods import recovery
    from clarity.uniform_model import model_path
    method = recovery(model)
    if method == 'free-coordinate':
        from clarity.pendulum.residual_detector import PendulumPhysics
        from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield
        report = PendulumLipschitzShield(model_path(model)).recovery.report
        report = {k: report[k] for k in ('checked', 'sha256', 'coordinate_bounds', 'backup_voltage_bound',
                                         'full_hold_angle_bound_radians', 'backup_taylor_remainder_W_norm_bound')}
    elif method == 'centred':
        from clarity.dc_motor.model import MotorModel
        from clarity.dc_motor.taylor_recovery import MotorTaylorRecovery
        report = dict(MotorTaylorRecovery(MotorModel(model_path(model))).report)
    elif method == 'offset':
        from clarity.prepared_devices.models import DeviceModel
        from clarity.prepared_devices.buck_taylor_recovery import BuckTaylorRecovery
        report = dict(BuckTaylorRecovery(DeviceModel(model)).report)
    elif method == 'concave':
        from clarity.prepared_devices.models import DeviceModel
        from clarity.prepared_devices.tanks_taylor_recovery import TanksTaylorRecovery
        report = dict(TanksTaylorRecovery(DeviceModel(model)).report)
    elif method == 'exp-inverse':
        from clarity.cstr.model import ReactorModel
        from clarity.cstr.taylor_recovery import ReactorTaylorRecovery
        report = dict(ReactorTaylorRecovery(ReactorModel(model_path(model))).report)
    if not report.get('checked'):
        raise ValueError(f'the {model} recovery region was not accepted')
    import hashlib
    return dict(model=model, file=str(path(model).relative_to(INPUTS.parents[2])),
                sha256=hashlib.sha256(path(model).read_bytes()).hexdigest(), checker=checker(model), report=report)


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser(description='Exact acceptance of the recorded recovery regions.')
    p.add_argument('--check', default=','.join(models())); p.add_argument('--report', type=Path)
    a = p.parse_args(); chosen = a.check.split(',')
    with ProcessPoolExecutor(__import__('clarity.workers', fromlist=['cap']).cap(len(chosen))) as pool:
        reports = dict(zip(chosen, pool.map(accept, chosen)))
    for m, r in reports.items():
        print(m, 'accepted:', r['file'], r['sha256'][:12], flush=True)
    if a.report:
        a.report.write_text(json.dumps(reports, indent=1, default=str)+'\n')


if __name__ == '__main__':
    main()
