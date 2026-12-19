"""The buck's SysML-generated linear model and KF, in the form the Case B
runtime reads (as PendulumPhysics for the pendulum)."""
from functools import cached_property
from pathlib import Path
import numpy as np
from fastq import Q


from clarity.methods import only as _only
_MODEL = _only('offset')   # the model whose SysML properties choose this method (clarity.methods)

class BuckKFModel:
    def __init__(self, path=None):
        from clarity.uniform_model import model_path
        from clarity.verification.linear_spec import extract_linear
        from clarity.verification.linear_kf import construct_kf, matrix
        from clarity.prepared_devices.models import DeviceModel
        self.path = self.source_path = Path(path or model_path(_MODEL)).resolve()
        self.source_spec = extract_linear(self.path, linear=True)
        self.generated_kf = construct_kf(self.source_spec)
        self.source_hash = self.source_spec['source_sha256']
        self.initial_state = tuple(float(Q(v)) for v in self.source_spec['initial_state'])
        self.transition = np.array(matrix(self.generated_kf['A']), float)
        self.control = np.array([Q(row[0]) for row in self.generated_kf['B']], float)
        self.device = DeviceModel(_MODEL, self.path)
        self.dt, self.hold, self.horizon = self.device.dt, self.device.hold, self.device.horizon
        self.target, self.tolerance, self.bounds = self.device.target, self.device.tolerance, self.device.bounds
        self.action_bounds = self.device.action_bounds
