"""Prepare the source actuator program before control; live commands only
evaluate its prepared expression nodes (see linear_spec.actuator_program)."""
from .linear_spec import actuator_program, execute_bound_actuator


def prepare(path):
    actuator_program(path)
