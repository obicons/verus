"""The DC motor's selected controller for the sensor-attack programs: where it is, how it is
loaded and how it maps the reported readings to a voltage proposal."""
from functools import lru_cache

import numpy as np

from clarity.dc_motor.model import MotorModel
from clarity.numpy_backend.faithful import FaithfulPPO


from clarity.methods import only as _only
_MODEL = _only('centred')   # the model whose SysML properties choose this method (clarity.methods)

def motor_policy_path():
    """The controller file the run gives (CLARITY_MOTOR_POLICIES, CLARITY_CONTROLLER_SEED)."""
    from clarity.pendulum.experiment_policy import controller_seed, policies
    return policies(_MODEL) / f"{_MODEL}-{controller_seed()}.npz"


@lru_cache(None)
def controller_resources():
    """The motor model and the selected controller, which must have been trained on this exact
    SysML model."""
    m = MotorModel()
    policy, meta = FaithfulPPO.load(motor_policy_path())
    if meta["model_sha256"] != m.source_hash:
        raise ValueError("selected source-matched controller required")
    return m, policy, meta


def controller(policy, m, reported, target, integral, derivative, volts):
    """The controller's proposals (normalized to [-1, 1]) for rows of reported readings, with the
    observation the training used: tracking error, its integral and derivative, current, the
    held voltage and the target."""
    obs = np.column_stack(
        (
            (target - reported[:, 0]) / m.scale[0],
            integral / m.scale[0],
            derivative / (abs(m.A[0, 1]) * m.I),
            reported[:, 1] / m.I,
            volts / m.V,
            np.full(len(reported), target / m.scale[0]),
        )
    ).astype(np.float32)
    critic = np.column_stack((obs, np.ones(len(obs)), np.zeros(len(obs)))).astype(np.float32)
    return np.clip(policy.forward(obs, critic)[0][:, 0], -1, 1).astype(float)
