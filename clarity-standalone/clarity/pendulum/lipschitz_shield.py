"""Exact-rational local envelope and nearest certified voltage for the pendulum.

No plant advancement, candidate rollout, or reference LQR override is used.
"""
from dataclasses import dataclass
from functools import lru_cache
from fractions import Fraction
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import hashlib
import math
from pathlib import Path
import time

from continuous_spec import ContinuousInterface
from sysml_parser import SysMLParser
from clarity.pendulum.recoverability import RecoveryCertificate, value as recovery_value


from clarity.uniform_model import neural_interface   # (moved; the SysML #Neural interface)


from clarity.methods import only as _only
_MODEL = _only('free-coordinate')   # the model whose SysML properties choose this method (clarity.methods)

def shield_keys(model_path=None):
    """The shield state's plant keys, from the SysML (hold_data)."""
    from clarity.uniform_model import model_path as _path
    return hold_data(model_path or _path(_MODEL))['keys']


def exact(value):
    if isinstance(value, Q):
        return value
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("nonfinite shield input")
    return Q.from_float(value)


def upward(value):
    result = float(value)
    return math.nextafter(result, math.inf) if exact(result) < value else result


def downward(value):
    return -upward(-value)


def dot(a, b):
    return sum((x*y for x, y in zip(a, b)), Q(0))


def matvec(a, b):
    return tuple(dot(row, b) for row in a)


def inverse(a):
    n = len(a)
    m = [list(row)+[Q(int(i == j)) for j in range(n)]
         for i, row in enumerate(a)]
    for j in range(n):
        pivot = next(i for i in range(j, n) if m[i][j])
        m[j], m[pivot] = m[pivot], m[j]
        d = m[j][j]
        m[j] = [v/d for v in m[j]]
        for i in range(n):
            if i != j:
                d = m[i][j]
                m[i] = [x-d*y for x, y in zip(m[i], m[j])]
    return tuple(tuple(row[n:]) for row in m)


class NoCertifiedAction(RuntimeError):
    """No command was executed; this is distinct from an executed violation."""


@dataclass(frozen=True)
class LocalEnvelope:
    state: tuple
    radius: tuple
    jerk: Q
    remainder: Q
    beta: Q
    lower: Q
    upper: Q


@lru_cache(maxsize=8)
def _hold_bounds(path, source_hash):
    """The DSTL companion's throughout-each-hold bounds of a model file (once per file content)."""
    from clarity.taylor_lookup.table_inputs import companion, hold_bounds
    return hold_bounds(companion(path))


def hold_data(model_path, epsilon=1e-6):
    """The exact inputs of the shield's recovery check, from the SysML: the hold h, the capture
    angle limit, the voltage limit, the angle cushion epsilon, the plant's exact linear hold
    (A, B) on the shield state and the local tube P = (I - h|A|)^-1, checked nonnegative and exact.
    The shield state, from the SysML rates and the DSTL companion: the angle (the one state with
    throughout-each-hold bounds), the states its rate equations read, closed under reading, with
    the angle first and its rate (the state the angle's equation reads) last."""
    from clarity.uniform_model import load
    source = load(Path(model_path))
    h, epsilon = source.initial(f"{source.plant_context}::stepDurationSeconds"), exact(epsilon)
    offset, A, B = source.affine_hold()
    if any(offset):
        raise ValueError("the shield needs linear rates without a constant term")
    keys = list(source.state_keys); paths = [k.replace('::', '.') for k in keys]
    bounds = _hold_bounds(Path(model_path).resolve(), source.source_hash)
    constrained = [i for i, p in enumerate(paths) if p in bounds and None not in bounds[p]]
    if len(constrained) != 1:
        raise ValueError(f"the shield needs one state with hold bounds, found {len(constrained)}")
    angle = constrained[0]
    # the angle's limit and the input's: the SysML safety bound and input range, both symmetric
    (low, _), (high, _) = bounds[paths[angle]]
    from clarity.facts import facts
    ulow, uhigh = (Fraction(v) for v in facts(Path(model_path))['input_range'])
    if low != -high or ulow != -uhigh:
        raise ValueError("the shield needs a symmetric angle bound and input range")
    limit, voltage = Q(high), Q(uhigh)
    if epsilon < 0 or epsilon >= limit:
        raise ValueError("invalid angle cushion")
    reads = [j for j in range(len(keys)) if j != angle and A[angle][j]]
    if len(reads) != 1 or A[angle][angle]:
        raise ValueError("the angle's rate must be one other state (its rate)")
    rate = reads[0]
    state = {angle}
    while True:
        more = {j for i in state for j in range(len(keys)) if A[i][j]} | state
        if more == state:
            break
        state = more
    order = [angle, *sorted(state-{angle, rate}), rate]
    if len(order) != 3:
        raise ValueError("the shield is for a three-state hold")
    A = tuple(tuple(A[i][j] for j in order) for i in order); B = tuple(B[i] for i in order)
    absA = tuple(tuple(abs(v) for v in row) for row in A)
    if h*max(map(sum, absA)) >= 1 or B[2] <= 0:
        raise ValueError("unsupported local tube or voltage direction")
    identity = tuple(tuple(Q(int(i == j)) for j in range(3)) for i in range(3))
    m = tuple(tuple(identity[i][j]-h*absA[i][j] for j in range(3)) for i in range(3))
    P = inverse(m)
    if any(v < 0 for row in P for v in row):
        raise ValueError("tube inverse is not nonnegative")
    if any(sum(m[i][k]*P[k][j] for k in range(3)) != identity[i][j] for i in range(3) for j in range(3)):
        raise ValueError("tube inverse validation failed")
    return dict(h=h, limit=limit, voltage=voltage, epsilon=epsilon, A=A, B=B, P=P, keys=tuple(keys[i] for i in order))


class PendulumLipschitzShield:
    comparison_abs_tol = 1e-6

    def __init__(self, model_path, *, epsilon=1e-6):
        self.model_path = Path(model_path).resolve()
        self.source_hash = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        self.parser = SysMLParser(str(self.model_path))
        self.parser.parse()

        data = hold_data(self.model_path, epsilon)
        self.h, self.limit, self.voltage, self.epsilon = data['h'], data['limit'], data['voltage'], data['epsilon']
        self.A, self.B, self.P = data['A'], data['B'], data['P']
        self.state_keys = data['keys']
        self.g = self.A[2]
        self.gA = tuple(sum(self.g[i]*self.A[i][j] for i in range(3)) for j in range(3))
        self.gB = dot(self.g, self.B)
        self.absA = tuple(tuple(abs(v) for v in row) for row in self.A)
        self.recovery = RecoveryCertificate(self)
        # The runtime twin must hold the SysML values the shield was built from: every constant
        # value of the model (not the state the steps change, not a #ScenarioInput an episode sets).
        from clarity.uniform_model import load as _load
        _src = _load(self.model_path)
        self.parameter_values = {
            x.qualified_name: x.value for x in self.parser.parameters
            if not _src.is_mutable(x.qualified_name) and 'ScenarioInput' not in (x.metadata or [])}
        self.executed_key = _src.executed_input_key
        self.interface = ContinuousInterface(*neural_interface(self.parser))
        self.calls = self.interventions = self.refusals = 0
        self.elapsed_seconds = 0.
        self.last = None
        self._tokens = {}
        self._resolved = {}   # source path -> resolved path, once per path

    def envelope(self, state):
        z = tuple(exact(v) for v in state)
        if len(z) != 3:
            raise ValueError("shield needs three physical states")
        try:
            recovery_low, recovery_high = self.recovery.interval(z)
        except ValueError as exc:
            raise NoCertifiedAction(str(exc)) from exc
        field = matvec(self.A, z)
        f = tuple(abs(v)+abs(b)*self.voltage for v, b in zip(field, self.B))
        r = matvec(self.P, tuple(self.h*v for v in f))
        jerk = abs(dot(self.gA, z))+abs(self.gB)*self.voltage+dot(tuple(map(abs, self.gA)), r)
        remainder = jerk*self.h**3/6
        beta = self.limit-self.epsilon-remainder
        alpha, _, q = z
        if abs(alpha) > beta:
            raise NoCertifiedAction("current angle lacks the configured certificate margin")
        ax = dot(self.g, z)
        b = self.B[2]

        def lower(t):
            return (2*(-beta-alpha-q*t)/t**2-ax)/b

        def upper(t):
            return (2*(beta-alpha-q*t)/t**2-ax)/b

        lows, highs = [-self.voltage, lower(self.h)], [self.voltage, upper(self.h)]
        if q:
            tl, tu = -2*(beta+alpha)/q, 2*(beta-alpha)/q
            if 0 < tl < self.h:
                lows.append(lower(tl))
            if 0 < tu < self.h:
                highs.append(upper(tu))
        if beta+alpha == 0:
            if q < 0:
                raise NoCertifiedAction("outward velocity at lower certificate boundary")
            if q == 0:
                lows.append(-ax/b)
        if beta-alpha == 0:
            if q > 0:
                raise NoCertifiedAction("outward velocity at upper certificate boundary")
            if q == 0:
                highs.append(-ax/b)
        low, high = max(*lows, recovery_low), min(*highs, recovery_high)
        if low > high:
            raise ArithmeticError("certified in-region voltage intersection is empty")
        return LocalEnvelope(z, r, jerk, remainder, beta, low, high)

    def score(self, envelope, voltage):
        u = exact(voltage)
        alpha, _, q = envelope.state
        a = dot(self.g, envelope.state)+self.B[2]*u
        times = [Q(0), self.h]
        if a and 0 < -q/a < self.h:
            times.append(-q/a)
        peak = max(abs(alpha+q*t+a*t*t/2) for t in times)
        return max((peak+envelope.remainder+self.epsilon)/self.limit,
                   abs(u)/self.voltage, self.recovery.score(envelope.state, u))

    def select_state(self, proposal, state):
        return self._select_state(proposal, state, latent=False)

    def select_latent_state(self, proposal, state):
        return self._select_state(proposal, state, latent=True)

    def _select_state(self, proposal, state, *, latent, state_box=None):
        if state_box is not None:
            raise NoCertifiedAction('the Lipschitz shield decides on a state, not a box')
        started = time.perf_counter()
        self.calls += 1
        try:
            if not math.isfinite(float(proposal)):
                raise ValueError("nonfinite policy voltage")
            e = self.envelope(state)
            low, high = upward(e.lower), downward(e.upper)
            if low > high:
                raise NoCertifiedAction("no representable voltage inside certified interval")
            latent_value = float(proposal) if latent else None
            if latent:
                fraction = (1+math.tanh(latent_value))/2
                # Convex interpolation, then an inward numerical clamp. The
                # original exact certificate is still replayed below.
                proposal = min(high, max(low, (1-fraction)*low+fraction*high))
            selected = min(high, max(low, float(proposal)))
            score = self.score(e, selected)
            if score > 1:
                raise NoCertifiedAction("final voltage failed exact certificate replay")
            correction = abs(selected-float(proposal))
            intervened = selected != float(proposal)
            self.interventions += int(intervened)
            self.last = {"state": list(map(float, e.state)), "proposal": float(proposal),
                         "action": selected, "lower": low, "upper": high,
                         "score_upper": upward(score), "jerk_upper": upward(e.jerk),
                         "recovery_value": upward(recovery_value(e.state)),
                         "recovery_endpoint_score": upward(self.recovery.score(e.state, exact(selected))),
                         "remainder_upper": upward(e.remainder)}
            if latent:
                self.last.update(policy_latent=latent_value,
                                 action_coordinates="pendulum_safe_interval_latent_v1")
            return selected, intervened, correction
        except NoCertifiedAction as exc:
            self.refusals += 1
            self.last = {"proposal": float(proposal), "state": list(map(float, state)),
                         "outcome": "NO_CERTIFIED_ACTION", "reason": str(exc)}
            raise
        finally:
            self.elapsed_seconds += time.perf_counter()-started

    def _snapshot(self, env):
        twin = env._twin
        if twin._response is None or twin._response.outcome != "decision":
            raise ValueError("shield requires a paused source decision")
        path = twin.parser.file_path
        source = self._resolved.get(path)
        if source is None:
            source = self._resolved[path] = Path(path).resolve()
        if source != self.model_path or twin.dt != float(self.h):
            raise ValueError("source or time interval does not match shield")
        state = twin.engine.state   # env.process_state is a copy of it
        for name, value in self.parameter_values.items():
            if name not in state or state[name] != value:
                raise ValueError("runtime plant parameter changed")
        z = tuple(float(state[key]) for key in self.state_keys)
        identity = (twin._episode_id, env._step_count, twin.engine.time, z,
                    state[self.executed_key])
        return z, identity

    def configure_environment(self, env):
        if hashlib.sha256(Path(env._model_path).read_bytes()).hexdigest() != self.source_hash:
            raise ValueError("environment source changed")
        if hasattr(env, "_pendulum_guard_owner"):
            if env._pendulum_guard_owner is not self:
                raise ValueError("environment already has a different shield")
            self._tokens.pop(id(env), None)
            return
        original = env.step

        def guarded_step(action):
            token = self._tokens.pop(id(env), None)
            _, identity = self._snapshot(env)
            if token is None or token[0] != identity or len(action) != 1 or float(action[0]) != token[1]:
                raise ValueError("missing, stale, or mismatched pendulum action certificate")
            result = original(action)
            result[3]["shield"] = dict(token[2])
            return result

        env.step = guarded_step
        env._pendulum_guard_owner = self

    def select_for_env(self, proposal, env, *, state_box=None, **_):
        """state_box: decide for every shield state in the box (lo, hi per state_keys state), e.g. the
        sensor readings' box (clarity/sensor_box.py), instead of the source's true state."""
        return self._select_for_env(proposal, env, latent=False, state_box=state_box)

    def select_latent_for_env(self, proposal, env):
        return self._select_for_env(proposal, env, latent=True)

    def _select_for_env(self, proposal, env, *, latent, state_box=None):
        if getattr(env, "_pendulum_guard_owner", None) is not self:
            raise ValueError("configure environment before selecting")
        self._tokens.pop(id(env), None)
        z, identity = self._snapshot(env)   # the token's identity of the paused decision
        result = self._select_state(proposal, z, latent=latent) if state_box is None else             self._select_state(proposal, tuple((state_box[2*i]+state_box[2*i+1])/2 for i in range(len(z))), latent=latent, state_box=state_box)
        self._tokens[id(env)] = (identity, result[0], dict(self.last))
        return result

    def report(self):
        return {"contract_kind": "pendulum_local_lipschitz_voltage_interval",
                "input_names": list(self.interface.input_names), "input_types": list(self.interface.input_types),
                "output_name": self.interface.output_name, "output_type": self.interface.output_type,
                "learned_policy_autonomous": True, "source_sha256": self.source_hash,
                "hold_seconds": float(self.h), "epsilon_radians": float(self.epsilon),
                "arithmetic": "exact-rational; voltage endpoints rounded inward",
                "extra_plant_steps": 0, "extra_ode_solver_calls": 0,
                "calls": self.calls, "interventions": self.interventions,
                "refusals": self.refusals, "bound_seconds": self.elapsed_seconds,
                "conditional_next_hold_safety_only": False,
                "recoverability_active": True,
                "recoverability_certificate": self.recovery.report}
