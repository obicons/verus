"""The generic SysML simulation used by training.

Every continuous model runs its whole uniform SysML system in the shared
simulator (sysml-models/simulator.py through ContinuousSysMLEnv), the way the
pendulum and the discrete models run: plant, sensor, actuator, controller,
completion and requirements all come from the model. The policy's inputs are
the model's #Neural inputs, i.e. its sensor readings.

Training code (per model, unchanged in what it computes) supplies the episode's
#ScenarioInput values and the command its shield admitted, and reads back the
readings, the plant state, the executed input, completion and the requirement
outcome. Nothing here is model specific."""
import math

from clarity.uniform_model import load, model_path


class SysMLSim:
    def __init__(self, name, *, seed=None):
        from continuous_env import ContinuousSysMLEnv
        self.name = name
        self.path = model_path(name)
        self.source = load(self.path)
        self.env = ContinuousSysMLEnv(
            str(self.path), dt=self.source.dt, max_steps=2**62, phase=2, rng_seed=seed,
            terminate_on_violation=False, violation_penalty=0.,
            terminating_metadata=frozenset({'Prohibition'}), generic_twin=True)
        if len(self.env.action_names) != 1:
            raise ValueError('one #Neural output expected')
        self.action_name = self.env.action_names[0]
        self.scenario = dict(self.env._scenario_inputs)
        self.readings = None
        self.completed = False
        self.min_margin = None
        if getattr(self.env._twin, 'monitor', None) is None:
            raise RuntimeError(f'{name}: no DSTL companion ({self.env._twin.dstl_status})')

    def qualify(self, key):
        """A #ScenarioInput by its qualified name or by a unique suffix ('plant::x')."""
        if key in self.scenario:
            return key
        found = [k for k in self.scenario if k.endswith('::'+key)]
        if not found:   # another model attribute set at reset (a start state)
            found = [q.qualified_name for q in self.env._twin.parser.parameters
                     if q.qualified_name.endswith('::'+key)]
        if len(found) != 1:
            raise KeyError(f'{self.name}: no unique #ScenarioInput or attribute {key}')
        return found[0]

    def reset(self, values=None, *, seed=None, draw=False):
        """Start an episode. values: #ScenarioInput values chosen by training.
        Every other #ScenarioInput is drawn as the SysML constrains it (draw=True,
        the environment's own draw, seeded by seed) or takes its SysML default."""
        chosen = {self.qualify(k): float(v) for k, v in (values or {}).items()}
        base = self.env._sample_scenario

        def sample():
            out = base() if draw else {k: info['default'] for k, info in self.scenario.items()}
            out.update(chosen)
            return out
        self.env._sample_scenario = sample
        try:
            result = self.env.reset_with_result(seed)
        finally:
            self.env._sample_scenario = base
        if result.outcome != 'decision':
            raise RuntimeError(f'{self.name}: reset ended with {result.outcome}: {result.error}')
        self.readings = self.env.raw_model_inputs
        self.completed = False
        monitor = self.env._twin.monitor
        self.min_margin = monitor.margin_now() if monitor.n else None
        return self.readings

    def step(self, command):
        """Execute one control period with the command as the #Neural output."""
        _, _, done, info = self.env.step([float(command)])
        if info['outcome'] == 'ERROR':
            raise RuntimeError(f"{self.name}: {info['error'] or info['evaluation_errors']}")
        if info['state'] is not None:
            self.readings = dict(info['state'])
        self.completed = info['outcome'] == 'SUCCESS'
        if info.get('dstl_margin') is not None:
            m = info['dstl_margin']
            self.min_margin = m if self.min_margin is None else min(self.min_margin, m)
        return self.readings, info

    @property
    def state(self):
        s = self.env.process_state
        return tuple(float(s[k]) for k in self.source.state_keys)

    @property
    def executed(self):
        return float(self.env.process_state[self.source.input_key])

    def value(self, key):
        return self.env.process_state[key]

    def close(self):
        self.env.close()
