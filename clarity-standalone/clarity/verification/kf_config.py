"""Kalman filter design for the linear sensor-attack shields, per model.

These are estimator design choices, not model facts: each model declares them
in its design file (sysml-models/uniform/<model>/design.json), not in the SysML
model. Everything about the model itself
(states, readings, sensor memory, hold period, timing, actuator) is extracted
from its uniform SysML model by clarity.verification.linear_spec. The maps
here only name the model's fields, and read the model values they use (sensor
scales, current limit) from the uniform model, from the part found by its role.

The noise maps define covariance weights for the filter. They do not assert
physical noise: the plants are noiseless.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction

# The offline steady gain: the Riccati recursion iterated gainIterations times, its last
# stabilityWindow coefficients within the relative tolerance of the final ones.
SETTINGS = dict(gainIterations=Q(999), stabilityWindow=Q(128),
                stabilityRelativeTolerance=Q(1, 10**12))


def _sensor(u):
    from clarity.verification.linear_spec import sensor_step
    return sensor_step(u)[1]


def _part_value(u, context, name):
    """A value of the part found by its role (the plant, the sensor), exactly."""
    return u.value(context.removeprefix(u.system + "::") + "::" + name, exact_value=True)


def design(name, u, h):
    """The KF design for model `name` (u: its UniformModel, h: its exact hold
    period), read from the model's design file (sysml-models/uniform/<model>/
    design.json, section "kf"). Maps over the plant state are given in the
    plant's state order (its #ContinuousHold order); the selected measurements
    name the sensor's reported reading fields. Returns:
      measurements: [(measurement name, {reading field: coefficient})], the
        linear combinations of reported readings the filter updates with (the
        detector monitors every reported reading); a bare field name means
        that reading itself;
      coordinates: the filter's coordinate map as rows over the state (one
        row per state), or None for the physical state itself;
      noise: {role: (unit names, [{unit: coefficient} per output])}, outputs in
        state order, or in measurement order for KalmanMeasurementNoise;
"""
    from clarity.design import load, evaluate
    try:
        kf = load(name)['kf']
    except FileNotFoundError:
        raise ValueError(f"no linear KF design for model {name}") from None
    part = lambda role, attr: _part_value(u, _sensor(u) if role == 'sensor' else u.plant_context, attr)
    names = {'h': h}
    for key, text in kf['values'].items():
        names[key] = evaluate(text, names, part)
    value = lambda text: evaluate(text, names, part)
    return dict(
        measurements=[tuple(m) for m in kf['measurements']],
        coordinates=None if kf['coordinates'] is None else [[value(v) for v in row] for row in kf['coordinates']],
        noise={role: (tuple(n['units']), [{k: value(v) for k, v in row.items()} for row in n['rows']])
               for role, n in kf['noise'].items()})
