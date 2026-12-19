"""The exothermic CSTR, driven by its uniform SysML model.

Plant, feed, limits, initial state, timing and the safety requirements are
read from sysml-models/uniform/reactor/model.sysml; the plant hold is that
model's #ContinuousHold step, advanced by the SysML simulator. Rewards are a
training choice, read from the model's design file (TRAINING), not the SysML model.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import math

from calculations import Record
from clarity.uniform_model import load, model_path

from clarity.methods import only as _only
_MODEL = _only('exp-inverse')   # the model whose SysML properties choose this method (clarity.methods)

MODEL = model_path(_MODEL)
# Training reward settings (design, not the SysML model): sysml-models/uniform/reactor/design.json.
from clarity.design import load as _design
TRAINING = dict(_design(_MODEL)['training']['reward'])


class ReactorModel:
    def __init__(self, path=MODEL):
        self.source = load(path)
        self.path = self.source.path
        self.source_hash = self.source.source_hash
        self.parser = self.source.parser
        # The plant state's field names, in SysML order (state_record).
        self.state_fields = tuple(k.rsplit('::', 1)[1] for k in self.source.state_keys)
        # Every value below from the SysML (clarity.facts): each state's safety bounds (state order),
        # the input range and its slew limit, the declared start and input, the target's range and
        # completion band, and the controller's inputs.
        from clarity.facts import facts
        f = facts(self.path)
        if f['slew'] is None:
            raise ValueError('the reactor model needs the SysML slew limit of its input')
        keys = list(self.source.state_keys)
        if set(f['bounds']) != set(keys):
            raise ValueError('every reactor state needs SysML safety bounds')
        self.target_field = f['target'].split('::')[-1]
        inputs = list(f['controller']['required'])
        others = [n for n in inputs if n not in self.state_fields and n != self.target_field]
        if len(others) != 1:
            raise ValueError('the controller inputs must be the states, the target and one previous input')
        self.previous_field = others[0]
        self.tracked = keys.index(f['tracked'])
        self.policy_inputs = tuple(inputs)
        for prefix, convert in (('', float), ('exact_', None)):
            exact = convert is None
            c = (lambda v: Q(v)) if exact else (lambda v: float(Q(v)))
            plant = self.source.part('plant', exact_value=exact)
            controller = self.source.part('controller', exact_value=exact)
            setattr(self, prefix+'initial', Record(
                state=tuple(c(str(self.source.initial(k))) for k in keys),
                input=c(str(self.source.initial(self.source.executed_input_key)))))
            setattr(self, prefix+'limits', Record(
                state=tuple((c(f['bounds'][k]['low']), c(f['bounds'][k]['high'])) for k in keys),
                input=tuple(c(v) for v in f['input_range']), slew=c(f['slew']['limit'])))
            substeps = plant.stepDurationSeconds / plant.integrationStepSeconds
            setattr(self, prefix+'task', Record(
                stepDurationSeconds=plant.stepDurationSeconds,
                solutionSubsteps=int(substeps) if substeps == int(substeps) else substeps,
                tolerance=c(f['completion_tolerance']),
                requiredHoldSeconds=controller.requiredHoldSeconds,
                episodeDeadlineSeconds=controller.episodeDeadlineSeconds,
                **{k: (Q(repr(v)) if exact else v) for k, v in TRAINING.items()}))
        # The SysML target range (#ScenarioConstraint on the target).
        self.target_range = tuple(float(Q(v)) for v in f['target_range'])
        self.exact_target_range = tuple(Q(v) for v in f['target_range'])
        self.h = self.task.stepDurationSeconds
        self.hq = self.exact_task.stepDurationSeconds
        if self.source.dt != self.h:
            raise ValueError('CSTR plant step must equal the control interval')
        self.max_steps = self._step_count(self.exact_task.episodeDeadlineSeconds)
        self.hold_steps = self._step_count(self.exact_task.requiredHoldSeconds)
        self.substeps = self.task.solutionSubsteps
        if type(self.substeps) is not int or self.substeps < 1:
            raise ValueError('the integration step must divide the control interval')
        self._compile_vector_field()
        # The plant-state requirements decide whether a state is unsafe.
        keys = self.source.state_keys
        self._state_requirements = self.source.prohibitions_reading(keys)
        if not self._state_requirements:
            raise ValueError('the reactor needs #Prohibition requirements on its state')
        self._safe = self.source.requirements_check(self._state_requirements, keys)

    def _compile_vector_field(self):
        # The plant rates as affine balances in (C, T, coolant, reaction rate)
        # with the Arrhenius rate; everything is read exactly from the uniform
        # model's #ContinuousHold rates (clarity.cstr.verification).
        from clarity.cstr.verification import affine_balance, reaction
        base, columns = affine_balance(self)
        self._base = tuple(map(float, base))
        self._columns = tuple(tuple(map(float, column)) for column in columns)
        self._k0, self._activation = (float(v) for v in reaction(self))
        # checked against the SysML simulator's own rates at the declared start
        x = tuple(float(self.source.initial(k)) for k in self.source.state_keys)
        u = float(self.exact_initial.input)
        for value, want in zip(self._field(*x, u), self.source.rates(x, u)):
            if abs(value-want) > 1e-12*max(1., abs(want)):
                raise ValueError('compiled reactor vector field differs from the SysML model')

    def _field(self, c, t, u):
        r = self._k0*math.exp(-self._activation/t)*c
        b, k = self._base, self._columns
        return (b[0]+k[0][0]*c+k[1][0]*t+k[2][0]*u+k[3][0]*r,
                b[1]+k[0][1]*c+k[1][1]*t+k[2][1]*u+k[3][1]*r)

    def _step_count(self, seconds):
        count = seconds / self.hq
        if count <= 0 or count.denominator != 1:
            raise ValueError('task duration must be a positive integral number of steps')
        return int(count)

    def state_record(self, state):
        c, t = map(float, state)
        if not all(map(math.isfinite, (c, t))) or t <= 0:
            raise ValueError('CSTR state must be finite with strictly positive absolute temperature')
        return Record(zip(self.state_fields, (c, t)))

    def executed_coolant(self, proposed_kelvin, previous_kelvin):
        """The coolant the valve executes: its SysML transition applies the
        command unchanged (range and slew are #Prohibitions the shield keeps)."""
        if not all(map(math.isfinite, (proposed_kelvin, previous_kelvin))):
            raise ValueError('nonfinite coolant command')
        if not self.limits.input[0] <= previous_kelvin <= self.limits.input[1]:
            raise ValueError('previous coolant outside actuator domain')
        return float(proposed_kelvin)

    def transition(self, state, proposed_kelvin, previous_kelvin):
        """One hold. The valve executes the command it is given (its SysML
        transition); the shield admits only commands within the coolant
        range and slew limit."""
        incoming = self.state_record(state)
        executed = self.executed_coolant(proposed_kelvin, previous_kelvin)
        values = self.source.step(tuple(getattr(incoming, k) for k in self.state_fields), executed)
        if not all(map(math.isfinite, values)):
            raise ValueError('nonfinite reactor endpoint')
        return values, executed

    def unsafe(self, state):
        """True when the state violates an operating-envelope #Prohibition."""
        return not self._safe(float(state[0]), float(state[1]))

    def observation(self, state, coolant, target):
        values = dict(zip(self.state_fields, map(float, state)))
        values.update({self.previous_field: coolant, self.target_field: target})
        return {k: values[k] for k in self.policy_inputs}

    def task_progress(self, before, after, target, previous, steps):
        """Completion: the tracked state stays within the tolerance band at
        both ends of consecutive holds for requiredHoldSeconds; timeout at
        episodeDeadlineSeconds. Exact rational comparisons."""
        t = self.exact_task
        target = Q.from_float(float(target))

        def in_band(c):
            c = Q.from_float(float(c))
            return target - t.tolerance <= c <= target + t.tolerance
        holds = previous + 1 if in_band(before[self.tracked]) and in_band(after[self.tracked]) else 0
        return Record(consecutiveInBandIntervals=holds,
                      completed=holds * t.stepDurationSeconds >= t.requiredHoldSeconds,
                      timedOut=steps * t.stepDurationSeconds >= t.episodeDeadlineSeconds)

    def task_reward(self, state, target, completed, overridden):
        t = self.task
        if self.unsafe(state):
            return t.safetyFailureReward
        error = abs(float(state[self.tracked]) - target)
        return (-error / t.concentrationScale * t.stepDurationSeconds / t.episodeDeadlineSeconds
                + (t.completionReward if completed else 0.0)
                - (t.overridePenalty if overridden else 0.0))
