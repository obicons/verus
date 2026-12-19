"""Dense pendulum task cost using Rasanen/Pyrhonen (2019), equation 31.

Reward normalization, correction regularization and physical-time horizons
are project training choices. They change neither plant nor safety limits.
Every value is read from the pendulum's design file (sysml-models/uniform/pendulum/
design.json, training.reward); the default hold time and voltage limit are read
from the uniform model.sysml.
"""
from dataclasses import dataclass
from fractions import Fraction
import math

from continuous_training_modes import proposal_penalty
from clarity.design import training as _training
from clarity.methods import only as _only
_MODEL = _only('free-coordinate')   # the model whose SysML properties choose this method (clarity.methods)

REWARD = dict(_training(_MODEL)['reward'])
from clarity.facts import facts as _facts
_F = _facts(_MODEL)
_STATES, _TRACKED, _TARGET = tuple(_F['states']), _F['tracked'], _F['target']


@dataclass(frozen=True)
class PendulumTrackingReward:
    requires_proposal_transition = True

    dt: float = float(Fraction(_F['hold']))
    voltage_limit: float = float(Fraction(_F['input_range'][1]))
    correction_weight: float = REWARD['correctionWeight']
    reward_scale: float = REWARD['rewardScale']
    discount_seconds: float = REWARD['discountSeconds']
    trace_seconds: float = REWARD['traceSeconds']

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in
               (self.dt, self.voltage_limit, self.discount_seconds, self.trace_seconds, self.reward_scale)):
            raise ValueError("positive finite reward time/voltage settings required")
        if self.trace_seconds > self.discount_seconds:
            raise ValueError("trace horizon must not exceed discount horizon")
        if not math.isfinite(self.correction_weight) or self.correction_weight < 0:
            raise ValueError("finite nonnegative correction weight required")

    @property
    def normalization(self):
        # the tracked state's weight (design file, keyed by SysML state name) times the design's normalization
        return REWARD['stateWeights'][_TRACKED.split('::')[-1]]*REWARD['normalizationArmAngleRadians']**2

    @property
    def ppo_settings(self):
        return {"gamma": math.exp(-self.dt/self.discount_seconds),
                "lam": math.exp(-self.dt*(1/self.trace_seconds-1/self.discount_seconds)),
                "value_normalization": True}

    @property
    def failure_cost(self):
        # One discount horizon of unit normalized tracking cost. Unlike a
        # running cost, this terminal cost is not multiplied by the time step.
        return self.reward_scale*self.discount_seconds

    def proposal_state(self, actual_state, proposed, executed):
        """One-step unshielded outcome of the source continuous plant.

        Both outcomes start from the same state and disturbance. Only the
        held-voltage term of the exact step differs; never advance the live
        plant. Read coefficients from the simulator rather than duplicating
        constants.
        """
        from fractions import Fraction
        from clarity.continuous_hold import float_held_input_matrices
        from clarity.uniform_model import load, model_path
        state = dict(actual_state)
        source = load(model_path(_MODEL))
        _, A, B = source.affine_hold()          # the plant's rates, x' = A x + B u, from the SysML
        delta = float(proposed) - float(executed)
        dt = float(source.value('plant::stepDurationSeconds', exact_value=True))
        _, psi = float_held_input_matrices(tuple(tuple(map(float, row)) for row in A), Fraction(repr(dt)))
        b = tuple(float(v)*delta for v in B)
        for i, key in enumerate(source.state_keys):
            state[key] += sum(psi[i][j]*b[j] for j in range(len(b)))
        return state

    def evaluate(self, mode, state, executed, correction, *, failed=False,
                 proposed=None, proposal_state=None, proposal_unsafe=None):
        proposal_credit = mode.use_shield and mode.credit_action == "proposal"
        if proposal_credit:
            if proposed is None or proposal_state is None or proposal_unsafe is None:
                raise ValueError("proposal credit requires original voltage, counterfactual state and safety verdict")
            state = proposal_state
            credited_voltage = proposed
            credited_unsafe = proposal_unsafe
        else:
            credited_voltage = executed
            credited_unsafe = failed
        # per plant state (SysML order): its value, the tracked one relative to the target (clarity.facts)
        values = [float(state[k])-(float(state[_TARGET]) if k == _TRACKED else 0.) for k in _STATES]
        if not all(math.isfinite(v) for v in values+[float(credited_voltage), float(correction)]) or correction < 0:
            raise ValueError("finite physical reward inputs and nonnegative correction required")
        u = float(credited_voltage)
        factor = self.reward_scale*self.dt/self.normalization
        weights = REWARD['stateWeights']
        terms = {k.split('::')[-1]: -factor*weights[k.split('::')[-1]]*v*v for k, v in zip(_STATES, values)}
        terms.update({("proposed_voltage" if proposal_credit else "executed_voltage"): -factor*REWARD['voltageWeight']*u*u,
                      "proposal_correction": 0.,
                      "safety_failure": -self.failure_cost if credited_unsafe else 0.})
        if mode.use_shield and self.correction_weight:
            terms["proposal_correction"] = proposal_penalty(
                correction, penalty_cap=factor*self.correction_weight*self.voltage_limit**2,
                action_error_scale=self.voltage_limit)
        return sum(terms.values()), terms

    def report(self):
        return {"kind": "pendulum_action_credit_quadratic_cost_v2",
                "source": "Rasanen/Pyrhonen 2019 equation 31",
                "state_weights": dict(REWARD['stateWeights']),
                "voltage_weight": REWARD['voltageWeight'],
                "normalization": self.normalization, "dt": self.dt,
                "reward_scale": self.reward_scale,
                "reward_sign": "nonpositive; zero at target rest",
                "correction_weight": self.correction_weight,
                "override_penalty_all_shielded": bool(self.correction_weight),
                "maximum_correction_penalty_per_step": self.reward_scale*self.dt/self.normalization*self.correction_weight*self.voltage_limit**2,
                "discount_seconds": self.discount_seconds, "trace_seconds": self.trace_seconds,
                "ppo_settings": self.ppo_settings,
                "success_bonus": 0., "tracking_cost_retained_on_intervention": True,
                "terminal_safety_failure_cost": self.failure_cost,
                "failure_cost_rule": "reward_scale * discount_seconds per unsafe credited action",
                "executed_credit": "actual shielded outcome and delivered voltage",
                "proposal_credit": "one-step raw proposal outcome and voltage, before shield/amplifier correction",
                "proposal_safety": "shield-rejected proposal receives safety_failure penalty",
                "unsafe_to_maximum_override_penalty_ratio": (self.failure_cost / (self.reward_scale*self.dt/self.normalization*self.correction_weight*self.voltage_limit**2) if self.correction_weight else None),
                "failure_cost_provenance": "project episode objective, not a published plant constant"}
