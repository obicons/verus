"""One adversarial evaluation episode: SysML start, converged KF, Case B shield.

The start is the runtime's own converged start (ProtectedExecution._initialize, Assumption A),
from any SysML #ScenarioInput start in the start box. Differences from the runtime:
- The start may be any SysML start (sources_any_start); the episode certificate discharges it.
- The gate horizon is the SysML deadline. After each decision's hold has
  executed, the SysML #Completion of that decision's reported packet can end
  the episode.

initialize(), step(), the KF/CUSUM update, the shield and the commit are the runtime's
unchanged code (the source-trace proof binds to that text).
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import numpy as np
from clarity.verification.kf_checked_runtime import ProtectedExecution, Rejected
from episode_source import reported_done, scenario_allowed, require


from clarity.dc_motor.shield import NoSafeAction


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)

REFUSALS = (Rejected, ValueError, ArithmeticError, NoSafeAction)


def fq(value):
    return Q(float(value))


def prepare_actor(device, actor, io):
    """Set the controller's own memory for this episode's start, as the
    normal evaluation does (motor: integral and derivative start at 0, the
    previous speed is the start speed). The pendulum controller has none."""
    if _method(device) == 'offset':
        actor.held = actor.steps = 0
        actor.in_band = False
    if _method(device) == 'centred':
        speed = float(io.initial_state[0])
        actor.start = actor.previous = speed
        actor.integral = actor.derivative = 0.0
    return actor


def warm_network(controller):
    """One forward pass of the controller's network on a zero observation, at initialization: the
    deployment's start-up, so the first decision does not load the network's weights and code between
    the certified system's two native calls. The forward pass has no state; no decision changes."""
    import numpy as np
    backend = getattr(controller, 'engine', None) or getattr(getattr(controller, 'actor', controller), 'backend', None)
    if backend is None or not hasattr(backend, 'forward'):
        return False
    n = getattr(backend, 'inputs', None) or backend.policy.spec['obs_dim']
    backend.forward(np.zeros((1, int(n)), np.float32))
    return True


class EpisodeController:
    """The selected controller, with the episode's source scenario input."""

    def __init__(self, actor, fact, scenario):
        require(scenario_allowed(fact, scenario), 'scenario input violates the SysML #ScenarioConstraint')
        self.actor = actor
        self.scenario = {k: float(Q(v)) for k, v in scenario.items()}

    def source_context(self, owner):
        return dict(self.scenario)

    def __call__(self, values, owner):
        return self.actor(values, owner)


class EpisodeExecution(ProtectedExecution):
    # Any SysML #ScenarioInput start; SourceModelIO checks it against the source.
    sources_any_start = True

    def __init__(self, bundle, io, controller, fact, user_error, **kwargs):
        super().__init__(bundle, io, controller, **kwargs)
        self.fact_error = list(map(Q, user_error))
        # One converged start (Assumption A): the designated bound is the one the bundle was proven from.
        require(self.fact_error == list(map(Q, self.profile['start_error_kf'])), 'start-error bound differs from the bundle')
        require(bundle.profile['construction']['kf']['delay_steps'] == fact['delay'], 'startup delay differs from the SysML')
        require(bundle.horizon == fact['decisions'], 'gate horizon must be the SysML deadline')
        require(all(Q(lo) <= fq(v) <= Q(hi) for v, (lo, hi) in zip(io.initial_state, fact['start_box'])), 'start outside the SysML start box')
        require(fq(io.previous_input) == Q(fact['initial_input'][0]), 'held input differs from the SysML start')
        self.fact = fact


def run_episode(owner, attack=None, *, guard=None, record=False):
    """Run decisions until SysML completion, the deadline, an alarm or a refusal.

    attack(values, epoch, owner) returns the reported packet. The SysML
    #Completion is evaluated on the same packet the decision uses.
    """
    import contextlib
    guard = guard or (lambda owner: contextlib.nullcontext())
    fact, rows = owner.fact, []
    outcome, reason = 'deadline', None
    for _ in range(fact['decisions']):
        packet = owner.io.packet
        before = tuple(map(float, owner.io.audit_state())) if record else None
        epoch = owner.gate.state['step']+1
        values = tuple(packet.values) if attack is None else tuple(map(float, attack(packet.values, epoch, owner)))
        context = owner.io.program.source_context(owner.controller.source_context(owner))
        done = reported_done(owner.io.program, values, context, fact)
        try:
            with guard(owner):
                result = owner.step(attack=lambda v, e, o: values)
        except REFUSALS as exc:
            # An alarm, or the shield finding no certified input (refusal;
            # the motor shield raises NoSafeAction). Either ends execution;
            # step() has already halted the gate.
            outcome, reason = ('alarm' if owner.alarm else 'refusal'), str(exc)
            break
        state = tuple(map(float, owner.io.audit_state()))
        row = dict(epoch=result['epoch'], executed=result['executed'], state=state, reported_done=done)
        if record:
            # Audit only: the true state and the honest packet are read outside admission.
            row.update(action=result['action'], cusum=result['cusum'], before=before, center=tuple(result['center']),
                       true_done=reported_done(owner.io.program, tuple(packet.values), context, fact))
        rows.append(row)
        if done:
            outcome = 'completed'
            break
    return dict(outcome=outcome, reason=reason, decisions=len(rows), rows=rows, statistics=dict(owner.statistics))
