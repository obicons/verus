"""Which of the pipeline's methods a model uses, decided from properties detected in its SysML
(clarity.facts), never from its name.

Each method keeps its own implementation; this module only states the condition under which a
model meets it:

  estimator   'kf'                affine rate equations
              'ekf'               nonlinear rate equations
  recovery    'free-coordinate'   affine, and a state outside the shield state (the bounded
                                  states and what their rates read): one ellipsoid on the shield
                                  state, whole-hold bound by the bounded state's rate
              'centred'           affine, no free state, an input range symmetric about zero:
                                  one ellipsoid around the origin
              'offset'            affine, no free state, an input range not symmetric about zero:
                                  one ellipsoid around the equilibrium of the range's centre
              'concave'           nonlinear terms all concave functions of one state, no slew:
                                  a union of ellipsoids along the steady-state curve, the
                                  remainder bounded through concavity
              'exp-inverse'       one nonlinear term exp(a/x) times another state, a slew limit:
                                  a union of ellipsoids with the previous input as a state
  shield      the same keys as the recovery method (each shield is built around its region)
  band        True where the nonlinear models have a state combination whose rate has no
              nonlinear term (the reaction-invariant band)

A model that meets no condition is refused with the property it lacks.
"""
from fractions import Fraction
from functools import lru_cache

from clarity.facts import facts


def _symmetric(f):
    lo, hi = (Fraction(v) for v in f['input_range'])
    return lo == -hi


def estimator(model):
    return 'kf' if facts(model)['properties']['affine'] else 'ekf'


def recovery(model):
    f = facts(model); p = f['properties']
    if p['affine']:
        if p['free_coordinates']:
            return 'free-coordinate'
        return 'centred' if _symmetric(f) else 'offset'
    if p['concave_one_state'] and not p['slew']:
        return 'concave'
    if p['exp_inverse_times_state'] and p['slew']:
        return 'exp-inverse'
    raise ValueError(f'{model}: no recovery method for nonlinear terms {[t["function"] for t in f["nonlinear"]]} '
                     f'(concave of one state without a slew limit, or exp(a/x) times a state with one)')


shield = recovery


@lru_cache(None)
def of(name):
    """The shield and recovery method of a model given by folder or pipeline name (cached: one
    run's SysML files do not change)."""
    from clarity.design import folder
    return recovery(folder(name))


def band(model):
    p = facts(model)['properties']
    return p['invariant'] and not p['affine']


def linear(model):
    """The linear (KF) certificate and its combined proof apply."""
    return estimator(model) == 'kf'


# The implementation of each recovery method: (synthesis program, exact checker module). The synthesis is one
# program for every method (clarity/recovery_synthesis.py, the method's part chosen inside it).
RECOVERY = {
    'free-coordinate': ('clarity/recovery_synthesis.py', 'clarity/pendulum/recoverability.py'),
    'centred': ('clarity/recovery_synthesis.py', 'clarity/dc_motor/taylor_recovery.py'),
    'offset': ('clarity/recovery_synthesis.py', 'clarity/prepared_devices/buck_taylor_recovery.py'),
    'concave': ('clarity/recovery_synthesis.py', 'clarity/prepared_devices/tanks_taylor_recovery.py'),
    'exp-inverse': ('clarity/recovery_synthesis.py', 'clarity/cstr/taylor_recovery.py'),
}


def models():
    """The continuous models the pipeline runs (clarity.verification.uniform.MODELS)."""
    from clarity.verification.uniform import MODELS
    return list(MODELS)


def only(key, kind=None):
    """The one model of the run whose detected properties choose method `key` (kind: the method
    family, recovery by default). A method's implementation keeps per-model state (its region file,
    its tables), so two models with the same method are refused rather than mixed."""
    kind = kind or recovery
    found = [m for m in models() if kind(m) == key]
    if len(found) != 1:
        raise ValueError(f'{len(found)} models use the {key} method; this implementation serves one: {found}')
    return found[0]


def linear_models():
    """The run's models with affine SysML rates (the KF methods and the combined proof)."""
    return [m for m in models() if estimator(m) == 'kf']


def nonlinear_models():
    """The run's models with nonlinear SysML rates (the EKF methods)."""
    return [m for m in models() if estimator(m) == 'ekf']
