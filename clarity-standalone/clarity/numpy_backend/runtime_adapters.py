"""Torch-free adapters for the existing source simulators and lookup shields.

No model, task or lookup file is changed. Importing this module is safe before
bootstrap; native project modules are loaded only by make_adapter().
"""
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from .core import Episode, HeldGaussianNoise

from clarity.paths import ROOT as REPO
class _SeedStreams:
    """Each model's index in the random-number streams (design file, training.seed_stream)."""
    def __getitem__(self, model):
        from clarity.design import training
        return int(training(model)['seed_stream'])


MODEL_INDEX = _SeedStreams()


def verify_payload():
    from clarity.taylor_lookup.lookup import verify
    from clarity.taylor_lookup.common import HERE, sha
    verify(force=True)
    return sha(HERE/'manifest.json')


def summarize(rows):
    margins = [r['dstl_min_margin'] for r in rows if r.get('dstl_min_margin') is not None]
    return dict(episodes=len(rows), successes=sum(r['success'] for r in rows),
                dstl_min_margin=min(margins) if margins else None,
                dstl_mean_min_margin=float(np.mean(margins)) if margins else None,
                unsafe_episodes=sum(r['unsafe_steps'] > 0 for r in rows),
                unsafe_steps=sum(r['unsafe_steps'] for r in rows),
                refusals=sum(r['refused'] for r in rows),
                errors=[r['error'] for r in rows if r.get('error')],
                mean_return=float(np.mean([r['reward'] for r in rows])),
                mean_final_error=float(np.mean([r['final_error'] for r in rows])),
                transitions=sum(r['steps'] for r in rows), rows=rows)


# Checkpoint selection: the validation summary ranked by criteria in order. The method's rule
# (DEFAULT_SELECTION) unless the design file's training.ppo.selection lists other criteria.
SELECTION_CRITERIA = {
    'fewest failed episodes': lambda e: -sum(bool(r.get('error') or r['refused'] or r['unsafe_steps']) for r in e['rows']),
    'fewest unsafe episodes': lambda e: -e['unsafe_episodes'],
    'fewest unsafe steps': lambda e: -e['unsafe_steps'],
    'most successes': lambda e: e['successes'],
    'highest mean return': lambda e: e['mean_return'],
}
DEFAULT_SELECTION = 'default (runtime_adapters.selection_score)'
DEFAULT_CRITERIA = ('fewest failed episodes', 'fewest unsafe steps', 'most successes', 'highest mean return')


def selection_score(evaluation, selection=DEFAULT_SELECTION):
    """The checkpoint score of a validation summary; selection: DEFAULT_SELECTION or a list of
    SELECTION_CRITERIA names (the design file's training.ppo.selection)."""
    if isinstance(selection, str):
        if selection != DEFAULT_SELECTION:
            raise ValueError('unknown checkpoint selection: '+selection)
        selection = DEFAULT_CRITERIA
    return tuple(SELECTION_CRITERIA[c](evaluation) for c in selection)


def episode_arrays(trace):
    if not trace['observations']:
        return None
    critic = trace.get('critic_observations')
    return Episode(np.asarray(trace['observations'], dtype=np.float32),
                   np.asarray(trace['actions'], dtype=np.float32),
                   np.asarray(trace['rewards']), np.asarray(trace['values']),
                   np.asarray(trace['log_probs']), np.asarray(trace['terminals'], dtype=bool),
                   None if critic is None else np.asarray(critic, dtype=np.float32))


def new_trace(critic=False):
    result = {k: [] for k in ('observations', 'actions', 'rewards', 'values', 'log_probs', 'terminals')}
    if critic:
        result['critic_observations'] = []
    return result


class SequentialAdapter:
    recorder = None  # optional clarity.extended_readings.ReadingRecorder; reads only

    def __init__(self, seed, total_episodes, metadata):
        self.seed, self.total_episodes, self.metadata = seed, total_episodes, metadata
        self.rng = np.random.default_rng(seed)
        self.position = 0
        self.policy_seconds = self.environment_seconds = 0.

    def collect(self, policy, count, *, training=True, split='validation', gamma=.9995):
        traces, rows = [], []
        env = self.environment(count, training, split)
        if self.recorder is not None: self.recorder.begin('training' if training else split)
        try:
            for index in range(count):
                if training and getattr(self,'controlled_randomness',False):
                    self.rng=np.random.default_rng(np.random.SeedSequence([self.seed,MODEL_INDEX[self.name],self.position,0]))
                trace, row = self.episode(policy, env, index, training, split, gamma)
                if training:
                    self.position += 1
                    episode = episode_arrays(trace)
                    if episode is not None:
                        traces.append(episode)
                rows.append(row)
        finally:
            env.close() if hasattr(env, 'close') else None
        return traces, rows

    def propose(self, policy, obs, training):
        started = time.perf_counter()
        if training:
            action, log_prob, value = policy.act(np.asarray(obs)[None], self.rng)
        else:
            action, _, value = policy.forward(np.asarray(obs)[None])
            log_prob = np.zeros(1)
        self.policy_seconds += time.perf_counter()-started
        return float(action[0, 0]), float(log_prob[0]), float(value[0])


class PendulumAdapter(SequentialAdapter):
    hold_steps = 1   # dt and deadline: from the SysML in __init__
    def __init__(self, name, seed, total_episodes, metadata):
        self.name = name
        super().__init__(seed, total_episodes, metadata)
        from clarity.pendulum.shield_factory import make_pendulum_shield
        from clarity.pendulum.tracking_reward import PendulumTrackingReward
        from continuous_training_modes import ContinuousTrainingMode
        from clarity.uniform_model import model_path
        self.path = model_path(self.name)
        self.shield = make_pendulum_shield(self.path, **metadata.get("shield_options", {"backend":"taylor-lookup"}))
        self.model_source_hash = self.shield.source_hash
        # Timing from the uniform model: its control step and episode deadline.
        from clarity.uniform_model import load
        source = load(self.path)
        step = source.value('plant::stepDurationSeconds', exact_value=True)
        deadline = source.value('controller::episodeDeadlineSeconds', exact_value=True)/step
        if deadline.denominator != 1:
            raise ValueError('pendulum deadline must be a whole number of steps')
        self.dt, self.deadline = float(step), int(deadline)
        # The plant state keys (SysML order), and the tracked state and target of the completion condition.
        from clarity.initialization.sysml_teacher import facts
        f = facts(self.name)
        self._plant_keys = tuple(source.state_keys)
        self._tracked, self._target = f['tracked'], f['target'].replace('.', '::')
        from clarity.pendulum.observation_scales import observation_scales
        self.scales = observation_scales()
        if metadata.get('observation_scales', self.scales) != self.scales:
            raise ValueError('policy observation scales differ from the design file')
        self.reward = PendulumTrackingReward(dt=float(self.shield.h), voltage_limit=float(self.shield.voltage))
        self.mode = ContinuousTrainingMode('shielded_executed_credit', True, 'executed', False)
        # The base pipeline's shield's sensor box and its native path (clarity/native_shield; CLARITY_NATIVE_SHIELD=0:
        # the Python reference), built once here rather than at the first decision.
        from clarity.sensor_box import SensorBox
        from clarity.native_shield import attach
        self._sensors = SensorBox(self.name); self._native = attach(self)

    def environment(self, count, training, split):
        from continuous_env import ContinuousSysMLEnv
        # Episode starts and targets are drawn by the environment from the
        # SysML #ScenarioInput ranges. Training draws a fresh stream per block.
        seed = (int(np.random.SeedSequence([self.seed, self.position]).generate_state(1)[0]) if training
                else self.seed+(20000 if split == 'validation' else 10000))
        env = ContinuousSysMLEnv(str(self.path), dt=self.dt, max_steps=self.deadline, phase=2,
                                rng_seed=seed, terminate_on_violation=False, violation_penalty=0.,
                                terminating_metadata=frozenset({'Prohibition'}),
                                observation_scales=self.scales)
        self.shield.configure_environment(env)
        source_sample, drawn = env._sample_scenario, [0]
        def sample():
            values = source_sample()
            env.active_scenario = dict(scenario_id=f"{'training' if training else split}-{seed}-{drawn[0]:05d}", values=dict(values))
            drawn[0] += 1
            return values
        env._sample_scenario = sample
        return env

    def _sensor_box(self, env):
        """The shield's box from the SysML sensor readings (clarity/sensor_box.py), not the true state."""
        from clarity.sensor_box import outward
        from clarity.pendulum.lipschitz_shield import NoCertifiedAction
        state = env._twin.engine.state     # env.process_state is a copy of it
        try:
            b = self._sensors.box(state.__getitem__, state[self.shield.executed_key])
        except ValueError as exc:
            raise NoCertifiedAction(str(exc)) from exc
        return outward(b, self._sensors.keys, self.shield.state_keys)

    def _select(self, action, env):
        """The base pipeline's shield's decision: native, or the Python reference."""
        if self._native is not None:
            return self._native.select_for_env(action, env)
        return self.shield.select_for_env(action, env, state_box=self._sensor_box(env))

    def episode(self, policy, env, index, training, split, gamma):
        from clarity.pendulum.lipschitz_shield import NoCertifiedAction
        obs = env.reset(); trace = new_trace()
        row = dict(success=False, unsafe_steps=0, refused=False, error=None, reward=0.,
                   steps=0, final_error=0., overrides=0, scenario=env.active_scenario['scenario_id'])
        for step in range(self.deadline):
            action, log_prob, value = self.propose(policy, obs, training)
            started = time.perf_counter()
            try:
                _m = time.perf_counter_ns(); selected, _, _ = self._select(action, env)
                if getattr(self, 'monitor_ns', None) is not None and not training: self.monitor_ns.append(time.perf_counter_ns()-_m)
            except NoCertifiedAction as exc:
                row.update(refused=True, refusal_reason=str(exc))
                if trace['terminals']: trace['terminals'][-1] = True
                break
            following, _, done, info = env.step([selected])
            state = env.process_state
            executed = float(state[self.shield.executed_key])
            if self.recorder is not None:
                self.recorder.record(index, step, None, [state[key] for key in self._plant_keys], executed)
            correction = abs(action-executed)
            reward, _ = self.reward.evaluate(self.mode, state, executed, correction,
                                             failed=bool(info['unsafe_executed']))
            terminal = bool(done or info['unsafe_executed'] or info['outcome'] == 'ERROR')
            # The original observed-return recipe treats the full task horizon as terminal.
            terminal |= step+1 == self.deadline
            self.environment_seconds += time.perf_counter()-started
            if training:
                for key, item in [('observations', obs.copy()), ('actions', [action]), ('rewards', reward),
                                  ('values', value), ('log_probs', log_prob), ('terminals', terminal)]:
                    trace[key].append(item)
            error = abs(state[self._tracked]-state[self._target])
            if info.get('dstl_margin') is not None:
                row['dstl_min_margin'] = min(row.get('dstl_min_margin', info['dstl_margin']), info['dstl_margin'])
            row.update(success=info['outcome'] == 'SUCCESS', steps=step+1, final_error=float(error),
                       unsafe_steps=row['unsafe_steps']+int(info['unsafe_executed']),
                       overrides=row['overrides']+int(correction > self.shield.comparison_abs_tol),
                       reward=row['reward']+float(reward))
            if info['outcome'] == 'ERROR':
                row['error'] = str(info['error'] or info['evaluation_errors'])
            obs = following
            if terminal: break
        return trace, row


class ReactorAdapter(SequentialAdapter):
    hold_steps = 1    # dt and deadline: from the SysML in __init__
    def __init__(self, name, seed, total_episodes, metadata):
        self.name = name
        super().__init__(seed, total_episodes, metadata)
        from clarity.cstr.model import ReactorModel
        self.model = ReactorModel()
        for key,value in metadata.get('shield_options', {'backend':'taylor-lookup'}).items():
            setattr(self.model, 'shield_'+key if key in ('backend','artifact','prepared_digest') else key, value)
        self.model_source_hash = self.model.source_hash
        self.dt, self.deadline = self.model.h, self.model.max_steps

    def environment(self, count, training, split):
        # The reactor's whole SysML system in the generic simulator.
        from clarity.numpy_backend.sysml_sim import SysMLSim
        if not hasattr(self, 'shield'):
            backend = getattr(self.model, 'shield_backend', 'taylor-lookup')
            if backend == 'taylor-lookup':
                from clarity.taylor_lookup.adapters import FirstOrderReactor
                self.shield = FirstOrderReactor(self.model)
            elif backend == 'source':
                from clarity.cstr.shield import ReactorShield
                self.shield = ReactorShield(self.model)
            else:
                raise ValueError(f'reactor training supports the taylor-lookup and source shields, not {backend}')
            # The shield's select() also steps the plant (model.transition) to report an
            # endpoint; that plant step is not shield work, so its time is taken out of
            # the shield check latency below.
            self._transition_ns = 0
            transition = self.model.transition
            def timed_transition(*args, **kwargs):
                started = time.perf_counter_ns()
                try: return transition(*args, **kwargs)
                finally: self._transition_ns += time.perf_counter_ns()-started
            self.model.transition = timed_transition
        return SysMLSim(self.name, seed=self.seed)

    def collect(self,policy,count,**kwargs):
        self.evaluation_count=count
        return super().collect(policy,count,**kwargs)

    def _sensor_band(self, env):
        """The episode's band observers, from the SysML start (within the design's initial error bound)."""
        from clarity.cstr.invariant_band import Band
        from clarity.verification.ekf_model import EKFModel
        from clarity.design import load as design
        if not hasattr(self, '_filter'):
            self._filter = EKFModel(self.name); self._eps = design(self.name)['case_b']['initial_error_bound']
            from clarity.facts import facts   # each reading's sensor attribute (SysML)
            attribute = {r['field']: r['attribute'] for r in facts(self.name)['readings']}
            self._reading_keys = [attribute[f] for f in self._filter.fields]
        i = self.model.initial
        start = tuple(i.state)
        band = Band(self._filter, start, i.input, self._eps, reset_hold=self.sensor_reset_hold)
        if not hasattr(self, '_native'):
            # The native path (clarity/native_shield/reactor.py; CLARITY_NATIVE_SHIELD=0: the Python
            # reference), built from the first episode's band: its constants are every episode's.
            from clarity.native_shield import enabled
            from clarity.native_shield.reactor import NativeReactor
            self._native = NativeReactor(self, band) if enabled() else None
        if self._native is not None:
            self._native.start(band)
        return band

    sensor_reset_hold = False   # the observers start at the SysML start; each decision carries them over the hold before it

    def _sensor_readings(self, env):
        """The SysML sensor's readings (the filter's order: concentration, temperature, second temperature)."""
        state = env.env._twin.engine.state     # env.value reads copies of it
        return tuple(float(state[k]) for k in self._reading_keys)

    def _sensor_select(self, env, band, command, previous, step):
        """The base pipeline's shield's decision: native (clarity/native_shield/reactor.py), or the Python reference."""
        if self._native is not None:
            return self._native.select(env, band, command, previous, step)
        return self._reference_select(env, band, command, previous, step)

    def _reference_select(self, env, band, command, previous, step):
        """The admitted coolant nearest the command for every state the readings allow (the box cut by the band).
        The simulator's readings at a decision measure the state of the decision before (the SysML flows deliver
        them at the start of the tick), so the box of the state the readings
        measure is carried over the hold just executed with its input (Picard), and the band observers too;
        at the first decision that hold is the SysML reset hold from the SysML start."""
        from clarity.cstr.shield import NoSafeAction, _float_inward
        values = self._sensor_readings(env); band.observe(values); measured = band.state_box(values)
        box = band.hold_end(measured, previous); band.advance(previous); cut = band.current()
        d = lambda v: math.nextafter(float(v), -math.inf); up = lambda v: math.nextafter(float(v), math.inf)
        box = (max(d(box[0][0]), 0.0), up(box[0][1]), d(box[1][0]), up(box[1][1]))
        mid = ((box[0]+box[1])/2, (box[2]+box[3])/2); best = None
        self.last_box, self.last_band = box, cut
        for a, b in self.shield.pieces(mid, previous, state_box=box, band=cut):
            fa, fb = _float_inward(a, lower=True), _float_inward(b, lower=False)
            if fa <= fb:
                u = min(max(float(command), fa), fb)
                if best is None or abs(u-command) < abs(best-command): best = u
        if best is None:
            raise NoSafeAction('the table admits no coolant for the sensor box')
        return best

    def normalize(self, raw):
        c, t, u, target = map(float, raw); l = self.model.limits; low, high = self.model.target_range
        return np.asarray([(c-target)/self.model.task.concentrationScale,
                           (t-(l.state[1][0]+l.state[1][1])/2)/
                           ((l.state[1][1]-l.state[1][0])/2),
                           (u-(l.input[0]+l.input[1])/2)/
                           ((l.input[1]-l.input[0])/2),
                           (target-(low+high)/2)/((high-low)/2)], dtype=np.float32)

    def episode(self, policy, env, index, training, split, gamma):
        from clarity.cstr.shield import NoSafeAction
        offset = 0 if training else 10000 if split == 'validation' else 20000
        # Full-range fixed validation, separate held-out final targets.
        # The SysML target range (#ScenarioConstraint).
        low, high = self.model.target_range
        final_targets=[low]+np.random.default_rng(self.seed+20000).uniform(low,high,self.evaluation_count-1).tolist()
        target = None if training else float(np.linspace(low, high, self.evaluation_count)[index]) if split == 'validation' else final_targets[index]
        # Training targets are drawn by the environment from the SysML #ScenarioConstraint.
        reading = env.reset(None if target is None else {self.model.target_field: target},
                            seed=(int(np.random.SeedSequence([self.seed, MODEL_INDEX[self.name], self.position]).generate_state(1)[0]) if training
                                  else self.seed+offset+index), draw=target is None)
        # Training episode streams are independent per training seed (as the pendulum's): seed + position would give
        # seed s+1 the episodes of seed s shifted by one. Evaluation keeps its fixed per split and index starts.
        m = self.model; l = m.limits; scale = m.task.concentrationScale
        target = float(reading[m.target_field])
        policy_input = lambda r: tuple(r[k] for k in m.policy_inputs)   # the SysML controller's inputs
        trace = new_trace()
        row = dict(success=False, unsafe_steps=0, refused=False, error=None, reward=0., steps=0,
                   final_error=abs(env.state[0]-target), overrides=0, target=target)
        # The shield sees the SysML sensor readings, not the plant state: the box of states within each
        # reading's SysML error bound, cut by the reaction-invariant band (clarity/cstr/invariant_band.py).
        band = self._sensor_band(env)
        for step in range(self.deadline):
            obs = self.normalize(policy_input(reading))
            action, log_prob, value = self.propose(policy, obs, training)
            started = time.perf_counter()
            command = min(l.input[1], max(l.input[0],
                          float(reading[m.previous_field])+l.slew*math.tanh(action)))
            before, previous = env.state, env.executed
            refused = overridden = unsafe = False; error = None
            try:
                self._transition_ns = 0; _m = time.perf_counter_ns()
                coolant = self._sensor_select(env, band, command, previous, step)
                if getattr(self, 'monitor_ns', None) is not None and not training: self.monitor_ns.append(time.perf_counter_ns()-_m-self._transition_ns)
            except (NoSafeAction, ValueError, OverflowError):
                refused = True
            if refused:
                reward = float(m.task.safetyRefusalReward); after = before
            else:
                certificate = SimpleNamespace(coolant=coolant, overridden=coolant != command)
                overridden = bool(certificate.overridden)
                try:
                    reading, info = env.step(certificate.coolant)
                except RuntimeError as exc:
                    error = str(exc)
                after = env.state
                if error is None:
                    unsafe = bool(info['unsafe_executed'])
                reward = m.task_reward(after, target, env.completed and not unsafe, overridden)
                if self.recorder is not None:
                    self.recorder.record(index, step, before, after, certificate.coolant)
            terminal = bool(refused or error or env.completed or unsafe or step+1 == self.deadline)
            potential = -abs(float(before[0])-target)/scale
            next_potential = 0. if terminal else -abs(float(after[0])-target)/scale
            learning_reward = reward+gamma*next_potential-potential
            self.environment_seconds += time.perf_counter()-started
            if training:
                for key, item in [('observations', obs), ('actions', [action]), ('rewards', learning_reward),
                                  ('values', value), ('log_probs', log_prob), ('terminals', terminal)]:
                    trace[key].append(item)
            row.update(success=bool(env.completed and not unsafe), refused=refused,
                       unsafe_steps=row['unsafe_steps']+int(unsafe), overrides=row['overrides']+int(overridden),
                       error=error, reward=row['reward']+float(reward), steps=step+1, final_error=abs(after[0]-target),
                       dstl_min_margin=env.min_margin)
            if terminal: break
        return trace, row


class DeviceAdapter(SequentialAdapter):
    def __init__(self, name, seed, total_episodes, metadata):
        super().__init__(seed, total_episodes, metadata)
        from clarity.prepared_devices.shield import make_device_shield
        self.name = name; self.shield = make_device_shield(name, **metadata.get("shield_options", {"backend":"taylor-lookup"})); self.model = self.shield.model
        self.model_source_hash = self.model.source_hash
        self.dt, self.deadline, self.hold_steps = self.model.dt, round(self.model.horizon/self.model.dt), 1
        # Episode starts from the SysML start groups: a training stream of its
        # own; evaluation starts fixed per split and index (the same for every
        # checkpoint and seed).
        self.starts_rng = np.random.default_rng(np.random.SeedSequence([seed, MODEL_INDEX[name], 1]))
        from clarity.sensor_box import SensorBox
        from clarity.native_shield import attach
        self._sensors = SensorBox(name); self._native = attach(self)

    def environment(self, count, training, split):
        # The device's whole SysML system in the generic simulator.
        from clarity.numpy_backend.sysml_sim import SysMLSim
        return SysMLSim(self.name, seed=self.seed)

    def _sensor_decide(self, env, command):
        """The shield's decision for every state the SysML sensor readings allow (clarity/sensor_box.py),
        not the true state: native (clarity/native_shield), or the Python reference."""
        if self._native is not None:
            return self._native.decide(env, command)
        return self._reference_decide(env, command)

    def _reference_decide(self, env, command):
        """The box's midpoint as the point, the box as the state box."""
        from clarity.sensor_box import outward
        from clarity.prepared_devices.shield import Decision
        state = env.env._twin.engine.state     # env.value and env.executed read copies of it
        try:
            box = outward(self._sensors.box(state.__getitem__, float(state[env.source.input_key])))
        except ValueError:
            return Decision(False, reason='no_certified_action')
        mid = tuple((box[2*i]+box[2*i+1])/2 for i in range(len(box)//2))
        return self.shield.decide(mid, command, integrate=False, state_box=box)

    def episode(self, policy, env, index, training, split, gamma):
        m = self.model; a,b,c,d = m.bounds
        if m.start_groups:
            rng = self.starts_rng if training else np.random.default_rng(np.random.SeedSequence(
                [MODEL_INDEX[self.name], sum(map(ord, split)), index]))
            start = m.draw_start(rng)
        else:
            start = None
        reading = env.reset(None if start is None else dict(zip(m.state_names, start)))
        first, second = env.env._obs_keys[:2]          # the sensor readings the policy reads
        trace = new_trace(); run = held = 0
        row = dict(success=False, unsafe_steps=0, refused=False, error=None, reward=0., steps=0,
                   final_error=abs(env.state[m.tracked]-m.target), overrides=0, start=list(env.state),
                   scenario='SysML start group draw' if m.start_groups else 'fixed sourced reset and target; deterministic evaluation repeats')
        for step in range(self.deadline):
            obs = np.asarray([(reading[first]-(a+b)/2)/((b-a)/2), (reading[second]-m.target)/(d-c),
                              min(1., held*m.dt/m.hold), min(1., step*m.dt/m.horizon)], dtype=np.float32)
            action, log_prob, value = self.propose(policy, obs, training)
            started = time.perf_counter()
            lo, hi = m.action_bounds
            command = (lo+hi)/2+(hi-lo)/2*math.tanh(action)
            # integrate=False: the shield decision only. integrate=True also stepped the plant
            # to report a next state that nothing here reads (env.step below is the hold).
            _m = time.perf_counter_ns(); decision = self._sensor_decide(env, command)
            if getattr(self, 'monitor_ns', None) is not None and not training: self.monitor_ns.append(time.perf_counter_ns()-_m)
            unsafe = False
            if not decision.accepted:
                reward, refused = float(m.weights.safetyRefusalReward), True
            else:
                refused = False
                reading, info = env.step(decision.action)
                unsafe = bool(info['unsafe_executed'])
                run = run+1 if reading.get('done') else 0; held = max(0, run-1)
                reward = (-abs(env.state[m.tracked]-m.target)/m.tracking_scale*m.dt/m.horizon
                          + m.weights.completionReward*int(env.completed))
                if self.recorder is not None:
                    self.recorder.record(index, step, None, env.state, decision.action)
            self.environment_seconds += time.perf_counter()-started
            terminal = bool(refused or env.completed or step+1 == self.deadline)
            if training:
                for key, item in [('observations', obs), ('actions', [action]), ('rewards', reward),
                                  ('values', value), ('log_probs', log_prob), ('terminals', terminal)]:
                    trace[key].append(item)
            row.update(success=bool(env.completed), refused=refused,
                       unsafe_steps=row['unsafe_steps']+int(unsafe),
                       overrides=row['overrides']+int((not refused) and decision.projected),
                       steps=step+1, final_error=abs(env.state[m.tracked]-m.target), reward=row['reward']+float(reward),
                       dstl_min_margin=env.min_margin)
            if terminal: break
        return trace, row


def case_grid(count):
    """(starts, targets) of a grid of `count` evaluation cases: the most nearly square
    factorization, starts <= targets (12 = 3x4, 20 = 4x5, 30 = 5x6, 100 = 10x10, 144 = 12x12)."""
    if type(count) is not int or count < 1:
        raise ValueError('evaluation needs a positive whole number of cases')
    starts = max(d for d in range(1, math.isqrt(count)+1) if count % d == 0)
    return starts, count//starts


class MotorAdapter:
    recorder = None  # optional clarity.extended_readings.ReadingRecorder; reads only
    def __init__(self, name, seed, total_episodes, metadata):
        self.name = name
        from clarity.design import training as design_training
        self.hold_steps = int(design_training(name)['ppo']['exploration_hold_steps'])   # exploration noise
        from clarity.dc_motor.shield_factory import make_motor_shield
        from clarity.dc_motor.model import MotorModel
        self.model = MotorModel(); self.shield = make_motor_shield(self.model, **metadata.get("shield_options", {"backend":"taylor-lookup"}))
        self.model_source_hash = self.model.source_hash
        self.seed, self.position = seed, 0
        self.dt, self.deadline = self.model.h, self.model.max_steps
        # Training streams independent per training seed (as the pendulum's and the reactor's): seeds s,
        # s+2, s+4 would give seed s+2 the start stream as seed s's targets, and so on.
        self.starts_rng = np.random.default_rng(np.random.SeedSequence([seed, MODEL_INDEX[self.name], 1]))
        self.targets_rng = np.random.default_rng(np.random.SeedSequence([seed, MODEL_INDEX[self.name], 2]))
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, MODEL_INDEX[self.name], 3]))
        self.policy_seconds = self.environment_seconds = 0.
        # Start-speed and target ranges from the SysML (clarity.facts): the start group's range of the
        # tracked state, and the target range times the tracked reading's scale.
        from clarity.facts import facts
        f = facts(self.name); i = f['states'].index(f['tracked']); scale = float(self.model.parameters.speed_scale)
        lows, highs = zip(*[(float(Fraction(g[i][0])), float(Fraction(g[i][1]))) for g in f['start_groups']])
        self.start_range = (min(lows), max(highs))
        self.target_range = tuple(float(Fraction(v))*scale for v in f['target_range'])
        # Training strata per SysML range (design file: training.ppo.training_strata).
        from clarity.design import training as design_training
        self.strata = design_training(self.name)['ppo']['training_strata']
        if type(self.strata) is not int or self.strata < 3:
            raise ValueError('motor training needs at least three strata (both range ends and one bin)')
        from clarity.sensor_box import SensorBox
        from clarity.native_shield import attach
        self._sensors = SensorBox(self.name); self._native = attach(self)

    def _sensor_select(self, sim, action):
        """The shield's selection for every state the SysML sensor readings allow (clarity/sensor_box.py),
        not the true state: native (clarity/native_shield), or the Python reference."""
        if self._native is not None:
            return self._native.select(sim, action)
        return self._reference_select(sim, action)

    def _reference_select(self, sim, action):
        from clarity.sensor_box import outward
        from clarity.dc_motor.shield import NoSafeAction
        state = sim.env._twin.engine.state     # sim.value and sim.executed read copies of it
        try:
            box = outward(self._sensors.box(state.__getitem__, float(state[sim.source.input_key])))
        except ValueError as exc:
            raise NoSafeAction(str(exc)) from exc
        mid = tuple((box[2*i]+box[2*i+1])/2 for i in range(len(box)//2))
        return self.shield.select(mid, action, state_box=box)

    def collect(self, policy, count, *, training=True, split='validation', gamma=.9999):
        from clarity.dc_motor.shield import NoSafeAction
        m = self.model; p = m.parameters
        n = count
        if self.recorder is not None: self.recorder.begin('training' if training else split)
        if training:
            strata = self.strata
            seq = np.arange(self.position, self.position+n); slot, batch = seq%strata, seq//strata
            wb, tb = slot, (slot+batch)%strata
            (s0, s1), (t0, t1) = self.start_range, self.target_range
            wu=(self.starts_rng.uniform(s0,s1,n)-s0)/(s1-s0)
            tu=(self.targets_rng.uniform(t0,t1,n)-t0)/(t1-t0)
            # The strata over each SysML range: both ends, then strata-2 equal bins.
            def covered(bins, uniform, lo, hi):
                width = (hi-lo)/(strata-2)
                lower = lo+width*(bins-1); upper = lower+width
                interior = np.clip(lo+width*(bins-1+uniform), np.nextafter(lower, upper), np.nextafter(upper, lower))
                return np.where(bins == 0, lo, np.where(bins == strata-1, hi, interior))
            w, targets = covered(wb, wu, s0, s1), covered(tb, tu, t0, t1)
        else:
            # Evaluation and checkpoint validation: a grid of starts by targets over the SysML ranges.
            side_starts, side_targets = case_grid(count)
            starts = np.linspace(*self.start_range, side_starts)
            target_levels = np.linspace(*self.target_range, side_targets)
            w, targets = np.repeat(starts, len(target_levels)), np.tile(target_levels, len(starts))
        initial_w = w.copy()
        # Each episode's whole SysML system in the generic simulator (a pool reused across calls).
        from clarity.numpy_backend.sysml_sim import SysMLSim
        sims = getattr(self, 'sims', [])
        while len(sims) < n: sims.append(SysMLSim(self.name))
        self.sims = sims
        speed_scale, current_scale = float(p.speed_scale), float(p.current_scale)
        readings = [sims[k].reset({m.speed_field: float(w[k]), m.target_field: float(targets[k])/speed_scale})
                    for k in range(n)]
        true_w = np.array([sims[k].state[0] for k in range(n)]); true_i = np.array([sims[k].state[1] for k in range(n)])
        w = np.array([r[m.speed_reading]*speed_scale for r in readings]); current = np.array([r[m.current_reading]*current_scale for r in readings])
        integral = np.zeros(n); derivative = np.zeros(n); volts = np.array([sims[k].executed for k in range(n)])
        dwell = np.zeros(n, dtype=int); run = np.zeros(n, dtype=int); steps = np.zeros(n, dtype=int); active = np.ones(n, dtype=bool)
        noise = HeldGaussianNoise(n, hold_steps=self.hold_steps, seed=int(self.rng.integers(2**32))) if training else None
        unsafe_reward = float(m.source_reward((0., m.I+1.), 0.))
        from clarity.dc_motor.model import TRAINING as motor_reward
        tracking_weight = motor_reward['trackingWeight']   # design file: training.reward
        # Observation scales from the SysML sensor (speed, current) and bridge (supply voltage).
        speed_scale, current_scale = float(p.speed_scale), float(p.current_scale)
        voltage_scale = float(p.voltage_scale)
        traces = [new_trace(critic=True) for _ in range(n)]
        rows = [dict(success=False, unsafe_steps=0, refused=False, error=None, reward=0., steps=0,
                     final_error=float(abs(targets[k]-true_w[k])), overrides=0,
                     start=float(initial_w[k]), target=float(targets[k])) for k in range(n)]
        for vector_step in range(self.deadline):
            ix = np.flatnonzero(active)
            if not len(ix): break
            obs = np.stack(((targets[ix]-w[ix])/speed_scale, integral[ix]/speed_scale,
                            derivative[ix]/(abs(m.A[0,1])*current_scale), current[ix]/current_scale,
                            volts[ix]/voltage_scale, targets[ix]/speed_scale), axis=-1).astype(np.float32)
            critic_obs = np.column_stack((obs, np.maximum(0, 1-steps[ix]/m.max_steps),
                                           np.minimum(1, dwell[ix]/m.hold_steps))).astype(np.float32)
            started = time.perf_counter()
            if training:
                if getattr(self,'controlled_randomness',False):
                    if vector_step%1000==0:
                        generator=np.random.default_rng(np.random.SeedSequence([self.seed,4,self.position//10,vector_step//1000,2]))
                        generator.normal(size=(1,1))
                        held=generator.normal(size=(n,1,1)).astype(np.float32).reshape(n,1)
                    action_noise=held[ix]
                else:
                    action_noise=noise.sample(active)[ix]
                actions, log_probs, values = policy.act(obs, self.rng, critic_obs, noise=action_noise)
            else:
                actions, _, values = policy.forward(obs, critic_obs); log_probs = np.zeros(len(ix))
            self.policy_seconds += time.perf_counter()-started
            started = time.perf_counter()
            selected = np.zeros(len(ix)); accepted = np.ones(len(ix), dtype=bool); overrides = np.zeros(len(ix), dtype=bool)
            for j,k in enumerate(ix):
                try:
                    _m = time.perf_counter_ns(); selected[j], overrides[j] = self._sensor_select(sims[k], float(np.clip(actions[j,0], -1., 1.)))
                    if getattr(self, 'monitor_ns', None) is not None and not training: self.monitor_ns.append(time.perf_counter_ns()-_m)
                except NoSafeAction as exc:
                    accepted[j] = False; active[k] = False
                    rows[k].update(refused=True, refusal_reason=str(exc))
                    if traces[k]['terminals']: traces[k]['terminals'][-1] = True
            good = np.flatnonzero(accepted); k = ix[good]
            selected = selected[good]
            wn, inn, vn, tw, ti = (np.zeros(len(k)) for _ in range(5))
            success = np.zeros(len(k), dtype=bool); unsafe = np.zeros(len(k), dtype=bool)
            for j, e in enumerate(k):
                reading, info = sims[e].step(selected[j])
                wn[j], inn[j] = reading[m.speed_reading]*speed_scale, reading[m.current_reading]*current_scale
                vn[j] = sims[e].executed; tw[j], ti[j] = sims[e].state
                unsafe[j] = bool(info['unsafe_executed']); success[j] = sims[e].completed and not unsafe[j]
                run[e] = run[e]+1 if reading.get('done') else 0
            before, after = targets[k]-w[k], targets[k]-wn
            dwell[k] = np.maximum(0, run[k]-1)
            steps[k] += 1
            terminal = success | unsafe | (steps[k] >= self.deadline)
            reward = np.where(unsafe, unsafe_reward, -abs(targets[k]-tw)*tracking_weight/float(m.scale[0])*m.h+
                              success*m.task.completionReward)-overrides[good]*m.task.overridePenaltyPerStep
            for j, pos in enumerate(good):
                env_index = ix[pos]
                if training:
                    record = traces[env_index]
                    for key, item in [('observations', obs[pos].copy()), ('critic_observations', critic_obs[pos].copy()),
                                      ('actions', actions[pos].copy()), ('rewards', float(reward[j])),
                                      ('values', float(values[pos])), ('log_probs', float(log_probs[pos])),
                                      ('terminals', bool(terminal[j]))]:
                        record[key].append(item)
                row = rows[env_index]
                row.update(success=bool(success[j]), unsafe_steps=row['unsafe_steps']+int(unsafe[j]),
                           steps=int(steps[env_index]), final_error=float(abs(targets[env_index]-tw[j])),
                           reward=row['reward']+float(reward[j]), overrides=row['overrides']+int(overrides[pos]),
                           dstl_min_margin=sims[env_index].min_margin)
            if self.recorder is not None:
                for j, env_index in enumerate(k):
                    self.recorder.record(env_index, int(steps[env_index])-1, None, (tw[j], ti[j]), vn[j])
            integral[k] += m.h*before; derivative[k] = (after-before)/m.h
            w[k], current[k], volts[k] = wn, inn, vn
            true_w[k], true_i[k] = tw, ti
            active[k[terminal]] = False
            self.environment_seconds += time.perf_counter()-started
        if training:
            self.position += count
        return [ep for trace in traces if (ep := episode_arrays(trace)) is not None], rows


def make_adapter(model, seed, total_episodes, metadata):
    """The training adapter of the model's detected method (clarity.methods.shield)."""
    from clarity.methods import shield as method
    adapter = {'free-coordinate': PendulumAdapter, 'exp-inverse': ReactorAdapter, 'offset': DeviceAdapter,
               'concave': DeviceAdapter, 'centred': MotorAdapter}[method(model)]
    return adapter(model, seed, total_episodes, metadata)
