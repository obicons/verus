"""The source actuator: the controller's command and the actuator's guarded
transitions, read from the uniform SysML model (see linear_spec)."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .linear_spec import execute_bound_actuator, actuator_program


def _program(path, digest=None, scalar=None):
    return actuator_program(path)
