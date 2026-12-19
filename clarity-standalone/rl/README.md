# rl

This folder holds the control environments over the SysML simulator
([`sysml-models/`](../sysml-models/)), and the shield of the discrete models (the run-time check
that passes only commands their controller requirement allows). Every environment takes its
states, inputs, scenarios and requirements from the SysML model. The training algorithm,
proximal policy optimization (PPO), is not here; it is in
[`clarity/numpy_backend/`](../clarity/numpy_backend/). Importing `clarity` adds this folder to
Python's import path, so its modules are imported by bare name (`from env import SysMLEnv`). The
project's terms are collected in the [glossary](../GLOSSARY.md).

| File | Contents |
|---|---|
| [`env.py`](env.py) | `SysMLEnv`: a Gym-style environment (the `reset` and `step` interface of reinforcement-learning environments) over the SysML simulator |
| [`continuous_env.py`](continuous_env.py) | `ContinuousSysMLEnv`: `SysMLEnv` with one real-valued input, used by the continuous models' training, pretraining and evaluation |
| [`continuous_spec.py`](continuous_spec.py) | Reads a continuous model's controller output and the SysML constraint that defines it; used by the pendulum's shield class (`clarity/pendulum/lipschitz_shield.py`), whose input checks and selection the table shield of `clarity/taylor_lookup/` extends |
| [`continuous_training_modes.py`](continuous_training_modes.py) | The training modes (with or without the shield, and whether the reward credits the proposed or the executed input) and the penalty for shield overrides (replacements of a proposed input by the nearest admitted one) |
| [`shield.py`](shield.py) | `SpecShield`: the discrete models' shield, compiled from the model's controller requirement (`#NeuralRequirement`); used by `clarity/discrete/` |
