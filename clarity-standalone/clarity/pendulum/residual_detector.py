"""The rotary pendulum's SysML physics (PendulumPhysics)."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from pathlib import Path
from functools import cached_property

import numpy as np

from clarity.paths import ROOT


from clarity.methods import only as _only
from clarity.uniform_model import model_path as _model_path
MODEL = _model_path(_only('free-coordinate'))   # the model whose SysML properties choose this method (clarity.methods)


@dataclass(frozen=True)
class PendulumPhysics:
    transition: np.ndarray
    control: np.ndarray
    dt: float
    source_sha256: str
    source_path: str = str(MODEL)

    @property
    def initial_state(self):
        return tuple(map(Fraction, self.source_spec['initial_state']))

    @cached_property
    def source_spec(self):
        from clarity.verification.linear_spec import extract_linear
        return extract_linear(self.source_path, linear=True)

    @cached_property
    def generated_kf(self):
        from clarity.verification.linear_kf import construct_kf
        return construct_kf(self.source_spec)

    @classmethod
    def from_sysml(cls, path=MODEL):
        path = Path(path)
        from clarity.uniform_model import load
        source = load(path)
        from clarity.verification.linear_spec import extract_linear
        from clarity.verification.linear_kf import discretize, matrix
        spec = extract_linear(path, linear=True)
        generated = discretize(spec)
        return cls(np.asarray(matrix(generated['A']), dtype=float),
                   np.asarray(matrix(generated['B']), dtype=float)[:, 0], float(Fraction(spec['period'])),
                   hashlib.sha256(path.read_bytes()).hexdigest(), str(path.resolve()))
