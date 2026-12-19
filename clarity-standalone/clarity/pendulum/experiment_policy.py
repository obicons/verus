"""Explicit controller binding and PPO provenance for pendulum experiments."""
import os
import hashlib
from pathlib import Path
from clarity.numpy_backend.faithful import FaithfulPPO

from clarity.methods import only as _only
_MODEL = _only('free-coordinate')   # the model whose SysML properties choose this method (clarity.methods)

def required(name):
    """An environment setting the caller must give (the pipeline's controllers stage does): no
    default, so a program never runs other controllers than the ones it was given."""
    if name not in os.environ:
        raise RuntimeError(f'{name} is not set: give the controllers explicitly (the pipeline sets it for every Case B stage)')
    return os.environ[name]


def policies(model=_MODEL):
    """The folder of the linear models' controllers (<model>-<seed>.npz): CLARITY_<MODEL>_POLICIES."""
    return Path(required(f'CLARITY_{model.upper()}_POLICIES')).resolve()


def controller_seed():
    """The training seed of the controller the linear models' Case B programs run: the pipeline
    passes its --seed (CLARITY_CONTROLLER_SEED)."""
    return int(required('CLARITY_CONTROLLER_SEED'))


def load_controller(path):
    backend,metadata=FaithfulPPO.load(path)
    if os.environ.get('CLARITY_PENDULUM_REQUIRE_PPO')=='1':
        if metadata.get('model')!=_MODEL or metadata.get('training_episodes',0)<=0 or backend.updates<=0 or backend.optimizer.steps<=0:
            raise ValueError('this experiment requires a controller checkpoint after PPO updates')
    return backend,metadata


def provenance(seed):
    path=policies()/f'{_MODEL}-{seed}.npz';backend,metadata=load_controller(path)
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        training_episodes=metadata.get('training_episodes',0),ppo_updates=backend.updates,
        optimizer_steps=backend.optimizer.steps,
        model_sha256=metadata.get('model_sha256',metadata.get('model_source_sha256')))


def controller(seed=None):
    """The saved pendulum controller of `seed` (default: controller_seed()): its network and the
    observation scales it was trained with, the readings' then the target's (the design file's,
    checked against the controller's own record)."""
    import numpy as np
    from clarity.pendulum.observation_scales import observation_scales
    from clarity.pendulum.lipschitz_shield import neural_interface
    from clarity.uniform_model import load, model_path
    seed = controller_seed() if seed is None else seed
    backend, metadata = load_controller(policies()/f'{_MODEL}-{seed}.npz')
    scales = observation_scales()
    if metadata.get('observation_scales', scales) != scales:
        raise ValueError('policy observation scales differ from the design file')
    # the SysML #Neural action's inputs (the readings, then the target; not the completion input)
    names = neural_interface(load(model_path(_MODEL)).parser)[4]
    return backend, np.array([scales[name] for name in names])
