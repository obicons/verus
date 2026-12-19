"""The DC motor, driven by its uniform SysML model.

Plant, sensor scales, bridge, timing and the safety requirement are read from
sysml-models/uniform/motor/model.sysml. The hold is the plant's affine
#ContinuousHold step, solved exactly; the bridge executes the transition its
SysML state machine defines. The reward weights are training choices and are
read from the model's design file (TRAINING), not the SysML model; the applied-voltage observation is
scaled by the SysML bridge supply voltage.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from functools import cached_property
import numpy as np
from calculations import Record
from clarity.continuous_hold import held_input_map
from clarity.uniform_model import load, model_path

from clarity.methods import only as _only
_MODEL = _only('centred')   # the model whose SysML properties choose this method (clarity.methods)

MODEL = model_path(_MODEL)
# Training settings (design, not the SysML model): sysml-models/uniform/motor/design.json.
from clarity.design import load as _design
TRAINING = dict(_design(_MODEL)['training']['reward'])


class MotorModel:
    def __init__(self, path=MODEL):
        self.source = load(path)
        self.path = self.source.path
        self.source_hash = self.source.source_hash
        self.parser = self.source.parser
        # The controller's observation: the SysML sensor reading fields, then the training's
        # applied-voltage, supply and target inputs.
        from clarity.uniform_model import readings
        self.reading_fields = tuple(readings(self.path))
        # Every value below from the SysML (clarity.facts): the current limit (the one bounded state),
        # the supply (the symmetric input range), each reading's scale, the target's range and the
        # completion band (in the target's units, times the tracked reading's scale).
        from clarity.facts import facts
        f = facts(self.path)
        if len(f['bounds']) != 1:
            raise ValueError('the motor model needs one bounded state')
        (bounded, b), = f['bounds'].items()
        lo, hi = (Q(v) for v in f['input_range'])
        if Q(b['low']) != -Q(b['high']) or lo != -hi:
            raise ValueError('the motor model needs a symmetric current bound and input range')
        scale = {r['field']: Q(r['scale']) for r in f['readings']}
        tracked = [r for r in f['readings'] if r['state'] == f['tracked'] and r['direct']]
        bounded_reads = [r for r in f['readings'] if r['state'] == bounded and r['direct']]
        if len(tracked) != 1 or not bounded_reads:
            raise ValueError('the motor model needs one reading of the tracked state and one of the bounded state')
        speed_scale, current_scale = Q(tracked[0]['scale']), Q(bounded_reads[0]['scale'])
        torque_scale = next((v for k, v in scale.items() if k not in (tracked[0]['field'], bounded_reads[0]['field'])), current_scale)
        target = tuple(Q(v) for v in f['target_range'])
        # names the simulator's reset and readings use: the tracked state's field, the target's, and
        # the readings of the tracked and the bounded state
        self.speed_field, self.target_field = f['tracked'].split('::')[-1], f['target'].split('::')[-1]
        self.speed_reading, self.current_reading = tracked[0]['field'], bounded_reads[0]['field']
        self.exact_reference_range = tuple(f['target_range'])
        tolerance = Q(f['completion_tolerance'])*speed_scale
        for prefix, exact in (('', False), ('exact_', True)):
            controller = self.source.part('controller', exact_value=exact)
            conv = (lambda v: v) if exact else float
            training = {k: (Q(repr(v)) if exact else v) for k, v in TRAINING.items()}
            setattr(self, prefix+'parameters', Record(
                limit=conv(Q(b['high'])), speed_scale=conv(speed_scale),
                other_scale=conv(torque_scale), current_scale=conv(current_scale),
                voltage_scale=conv(hi)))
            setattr(self, prefix+'supply', Record(voltage=conv(hi)))
            setattr(self, prefix+'reference', Record(low=conv(target[0]),
                                                     high=conv(target[1])))
            setattr(self, prefix+'task', Record(
                tolerance=conv(tolerance),
                requiredHoldSeconds=controller.requiredHoldSeconds,
                episodeDeadlineSeconds=controller.episodeDeadlineSeconds,
                completionReward=training['completionReward'],
                overridePenaltyPerStep=training['overridePenaltyPerStep']))
        self.initial = tuple(float(self.source.initial(k)) for k in self.source.state_keys)
        self.initial_volts = float(self.source.initial(self.source.executed_input_key))
        self.hq = self.source.initial(f'{self.source.plant_context}::stepDurationSeconds')
        self.h = float(self.hq)
        self.max_steps = self._step_count(self.exact_task.episodeDeadlineSeconds)
        self.hold_steps = self._step_count(self.exact_task.requiredHoldSeconds)
        # The plant's #ContinuousHold rates, read exactly: affine, A x + B v.
        offset, self.Aq, self.Bq = self.source.affine_hold()
        if offset != (0, 0):
            raise ValueError('only the zero-load linear motor is supported')
        # HeldInputStep: next = Mq state + Gq volts, the exact solution over one
        # hold to within Mq_bound and Gq_bound per entry.
        self.Mq, self.Gq, self.Mq_bound, self.Gq_bound = held_input_map(self.Aq, self.Bq, self.hq)
        self.A = np.array(self.Aq, dtype=float); self.B = np.array(self.Bq, dtype=float)
        self.M = np.array(self.Mq, dtype=float); self.G = np.array(self.Gq, dtype=float)
        self.V = float(self.supply.voltage)
        self.I = float(self.parameters.limit)
        self.scale = np.array([float(self.parameters.speed_scale),
                               float(self.parameters.other_scale), self.I,
                               float(self.parameters.voltage_scale), self.V])
        # The bridge: the voltage its SysML transitions assign for an action.
        # the actuator part and the input it executes (SysML): the executed input's key
        part, output = self.source.executed_input_key.split('::')[-2:]
        self.bridge_source = self.source.transition_source(part, output, 'action')
        self._bridge = eval(compile('lambda action: '+self.bridge_source, '<motor bridge>', 'eval'),
                            {'__builtins__': {}})
        requirements = self.source.prohibitions()
        if len(requirements) != 1:
            raise ValueError('motor requires its #Prohibition current requirement')
        self._safe = self.source.requirements_check(requirements, self.source.state_keys)

    # -- the linear sensor-attack shield's view of the same source ----------------
    @property
    def source_path(self):
        return str(self.path)

    @cached_property
    def source_spec(self):
        """The extracted linear record (clarity.verification.linear_spec)."""
        from clarity.verification.linear_spec import extract_linear
        return extract_linear(self.path, linear=True)

    @cached_property
    def generated_kf(self):
        from clarity.verification.linear_kf import construct_kf
        return construct_kf(self.source_spec)

    @property
    def initial_state(self):
        return tuple(map(Q, self.source_spec['initial_state']))

    def _step_count(self, duration):
        count = duration/self.hq
        if count.denominator != 1 or count <= 0:
            raise ValueError('task duration must be a positive integral number of source steps')
        return int(count)

    def bridge_volts(self, normalized_action):
        return float(self._bridge(float(normalized_action)))

    def transition(self, state, normalized_action):
        w, i = map(float, state)
        a = float(normalized_action)
        if not np.isfinite([w, i, a]).all(): raise ValueError('nonfinite motor state or action')
        volts = self.bridge_volts(a)
        # The plant's own #ContinuousHold step, advanced by the SysML simulator.
        return np.array(self.source.step((w, i), volts)), volts

    def held_step(self, w, i, v):
        """The exact held-input solution from the SysML rates (the shields'
        prediction; the plant itself is advanced by transition)."""
        M, G = self.M, self.G
        return np.array([M[0,0]*w+M[0,1]*i+G[0]*v, M[1,0]*w+M[1,1]*i+G[1]*v])

    def unsafe(self, state):
        """True when the state violates the current #Prohibition."""
        return not self._safe(float(state[0]), float(state[1]))

    def observation(self, state, volts, target):
        # The sensor's readings (its SysML step, run by the SysML simulator), then the
        # training's extra applied-voltage, supply and target observations.
        reading = self.source.sensor_reading(state)
        return np.array([*(float(reading[f]) for f in self.reading_fields), float(volts)/self.parameters.voltage_scale,
                         self.V/self.V, float(target)/self.scale[0]], dtype=np.float32)

    def source_reward(self, state, target):
        error = float(state[0])/self.scale[0] - float(target)/self.scale[0]
        if self.unsafe(state):
            return -1.0/(1.0-TRAINING['unsafeDiscount'])
        return -(error if error >= 0.0 else -error)*TRAINING['trackingWeight']

    def task_progress(self, initial_state, final_state, target, previous, steps):
        t = self.exact_task
        target = Q.from_float(float(target))

        def in_band(w):
            w = Q.from_float(float(w))
            return target - t.tolerance <= w <= target + t.tolerance
        holds = int(previous) + 1 if in_band(initial_state[0]) and in_band(final_state[0]) else 0
        return Record(consecutiveInBandIntervals=holds,
                      completed=holds * self.hq >= t.requiredHoldSeconds,
                      timedOut=int(steps) * self.hq >= t.episodeDeadlineSeconds)

    def task_reward(self, state, target, completed, overridden):
        t = self.task
        tracking = self.source_reward(state, target)
        reward = tracking if self.unsafe(state) else \
            tracking*self.h + (t.completionReward if completed else 0.0)
        return reward - (t.overridePenaltyPerStep if overridden else 0.0)
