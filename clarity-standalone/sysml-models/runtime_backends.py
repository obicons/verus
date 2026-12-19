"""Shared simulator construction for the active scalar SysML models."""
from pathlib import Path
import re


def runtime_bindings(model_path):
    return set(re.findall(r'#RuntimeBinding\s+action def\s+(\w+)', Path(model_path).read_text()))


def create_simulator_twin(model_path, dt=0.1, *, generic=False):
    """The shared SysML simulator, for every model."""
    bindings = runtime_bindings(model_path)
    if bindings:
        raise ValueError(f'unsupported native runtime services: {sorted(bindings)}')
    from simulator_adapter import SimulatorTwin
    return SimulatorTwin(model_path, dt=dt)
