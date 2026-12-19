"""Buck converter and coupled tanks, driven by their uniform SysML models.

Plant values, limits, initial state, timing and the safety requirements are
read from sysml-models/uniform/<name>/model.sysml; the hold is the plant's
#ContinuousHold step, advanced by the SysML simulator. Rewards are training
choices (TRAINING).
"""
import hashlib
from fractions import Fraction
import math
from pathlib import Path

from calculations import Record
from clarity.uniform_model import load, model_path

# Training rewards (design, not the SysML models): sysml-models/uniform/<model>/design.json.
from clarity.design import load as _design


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


from clarity.uniform_model import start_groups   # (moved; the SysML start groups)


class DeviceModel:
    def __init__(self, name, path=None):
        self.name = name
        self.source = load(Path(path) if path else model_path(name))
        self.path = self.source.path
        self.source_hash = self.source.source_hash
        src = self.source
        plant, controller = src.part("plant"), src.part("controller")
        self.weights = Record(dict(_design(name)['training']['reward']))
        self.dt = float(plant.stepDurationSeconds)
        if src.dt != self.dt:
            raise ValueError("plant step must equal the control period")
        # Everything below from the SysML (clarity.facts): the safety bounds of the two states in
        # state order (low, high, low, high), the input range, the target and the completion band.
        from clarity.facts import facts
        f = facts(self.path)
        if len(f['states']) != 2 or set(f['bounds']) != set(f['states']):
            raise ValueError("expected two plant states, both with SysML safety bounds")
        self.bounds = tuple(float(Fraction(f['bounds'][k][end])) for k in f['states'] for end in ('low', 'high'))
        self.action_bounds = tuple(float(Fraction(v)) for v in f['input_range'])
        self.target = float(src.initial(f['target']))
        self.tolerance = float(Fraction(f['completion_tolerance']))
        self.tracked = f['states'].index(f['tracked'])
        self.tracking_scale = float(next(v for k, v in _design(name)['training']['reward'].items() if k.startswith('trackingScale')))   # design file
        # The plant state: the #ContinuousHold states in SysML order, at their declared values.
        self.state_names = tuple(k.split(src.parser.system_part + "::", 1)[1] for k in src.state_keys)
        self.initial = tuple(float(src.initial(k)) for k in src.state_keys)
        self.hold = controller.requiredHoldSeconds
        self.horizon = controller.episodeDeadlineSeconds
        # Episode start groups: boxes in the plant state from the SysML
        # #ScenarioConstraint ('or' alternatives). None: the declared initial state.
        self.start_groups = start_groups(self.path, self.state_names)
        # The plant-state requirements decide whether a state is safe.
        requirements = src.prohibitions_reading(src.state_keys)
        if not requirements:
            raise ValueError("expected #Prohibition requirements on the plant state")
        self._safe = src.requirements_check(requirements, src.state_keys)

    def draw_start(self, rng):
        """A start from the SysML groups: each group with equal chance, then each
        value uniformly in its range. The declared initial state without groups."""
        if not self.start_groups:
            return self.initial
        group = self.start_groups[int(rng.integers(len(self.start_groups)))]
        return tuple(float(lo) if lo == hi else float(rng.uniform(lo, hi)) for lo, hi in group)

    def in_start_groups(self, x):
        if not self.start_groups:
            return tuple(x) == tuple(self.initial)
        return any(all(lo <= v <= hi for v, (lo, hi) in zip(x, g)) for g in self.start_groups)

    def step(self, x, u):
        """One hold of the plant: its #ContinuousHold step in the SysML simulator."""
        return self.source.step(x, u)

    def safe(self, x):
        if not all(math.isfinite(v) for v in x):
            return False
        return self._safe(float(x[0]), float(x[1]))

    def in_band(self, x):
        return abs(x[self.tracked]-self.target) <= self.tolerance

    def reference_control(self, x):
        """The pretraining teacher's input at x, for the SysML target (derived from the SysML:
        clarity/initialization/sysml_teacher.py)."""
        from clarity.initialization.sysml_teacher import Teacher
        if not hasattr(self, "_teacher"):
            self._teacher = Teacher(self.name)
        return self._teacher.command(x, self.target)
