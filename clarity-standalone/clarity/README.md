# clarity

The Python package that implements the pipeline; [`pipeline.py`](../pipeline.py) at the
repository root is its command line. Facts about a system (its plant equations, sensors, safety
limits and scenarios) are read from its SysML v2 model in [`sysml-models/`](../sysml-models/).
The choices that are not facts about the system are read from the model's design file,
`sysml-models/uniform/<model>/design.json`: the training settings, the settings of the
**shield** (the run-time check that admits only control inputs proven to keep the safety limits)
and those of the **sensor-attack setting** (in which an attacker may forge sensor readings). Importing the
package adds [`rl/`](../rl/) and `sysml-models/` to Python's import path, so the modules in those
folders are imported by bare name (for example `import sysml_parser`).

The terms below are explained where they first appear; the [glossary](../GLOSSARY.md) collects
them for reference.

| Path | Contents |
|---|---|
| [`cli.py`](cli.py) | The command line that `pipeline.py` calls: single runs (`--mode`), staged runs (`--stages`; a **stage** is a named step of the pipeline that saves its outputs for later commands) and the installation check (`--check`) |
| [`stages/`](stages/) | The stages: `__init__.py` (the stage machinery: what each stage needs, and the reuse of saved stages), `base.py` (the stages without an attacker, from the shield tables and the verification to the trained and evaluated controller), `case_b.py` (the stages of the sensor-attack setting, which the code calls Case B), `results.py` (the summary tables, the results document, and their copy into `experiments/`) |
| [`discrete/`](discrete/) | The three discrete models (thermostat, cruise control, chemical mixing: on/off commands in fixed time steps): the proof of their requirements with the nuXmv model checker, their shield and their analytic controller (constructed from the model's controller requirement, with no training) |
| [`numpy_backend/`](numpy_backend/) | Training by proximal policy optimization (PPO) in NumPy, and the adapters between training, the SysML simulator and the shield |
| [`initialization/`](initialization/) | Pretraining: the teacher (a fixed feedback controller derived from the SysML model), the data collected by running it behind the shield, and the network fitted to that data |
| [`taylor_lookup/`](taylor_lookup/) | The shield of the five continuous models: the construction of its tables and their native C++ evaluator ([README](taylor_lookup/README.md)) |
| [`native_shield/`](native_shield/) | The shield of training and evaluation as generated native code ([README](native_shield/README.md)) |
| [`native_step/`](native_step/) | The certified systems' decisions as generated native code ([README](native_step/README.md)) |
| [`verification/`](verification/) | The SysML-to-nuXmv extraction and proof (`formal.py`, `uniform.py`), and the parts of the **certified systems** (the state estimator, the CUSUM detector, a cumulative-sum test on the estimator's residuals that raises an alarm, and the shield, all running under sensor attack): for the linear models (pendulum, DC motor, buck converter, whose dynamics are linear in the state and the input) the Kalman filter (KF), its error bounds and the checked runtime (`kf_*`, `linear_*`); for the coupled tanks and the reactor the fixed-gain extended Kalman filter (EKF), its certified radius (a proven bound on the estimation error) and runtime (`ekf_*`); the shield applied to the box "estimate ± certified radius" (`taylor_box.py`) |
| [`pendulum/`](pendulum/), [`dc_motor/`](dc_motor/), [`cstr/`](cstr/) | Code for one model (rotary inverted pendulum, DC motor, exothermic reactor): the model read from its SysML file, its shield and the check of its recovery region (the set of states from which a proven backup controller keeps the system safe); for the pendulum also its scenarios and reward, for the pendulum and the motor their controller loading and estimator parts, and for the reactor its reaction-invariant band (`cstr/invariant_band.py`) |
| [`prepared_devices/`](prepared_devices/) | The same for the buck converter and the coupled tanks |
| [`uniform_model.py`](uniform_model.py) | Reads a continuous model's values, its hold step (the plant's motion while the input is held for one control period, the **hold**) and its safety requirements from its SysML file |
| [`facts.py`](facts.py) | Everything the pipeline needs to know about a continuous model, read from its SysML once: states, input, hold and deadline, the rate equations' form, each reading's state, step and scale, the reading delay, the safety bounds, the input range and slew limit, the start groups, the target and its range, the completion bands, the controller's interface; and what follows from them (the shield state, free states, invariants, the detected properties). `python -m clarity.facts --output DIR` saves them. Code reads model information here, not from typed names or values |
| [`methods.py`](methods.py) | Which of the pipeline's methods a model uses (estimator, recovery region and shield, reaction-invariant band), decided from the properties `facts.py` detects in its SysML, never from its name; the models are the folders under `sysml-models/uniform` that have a design file |
| [`rate_forms.py`](rate_forms.py) | The plant's rate equations read from the SysML and split by form: constant, state and input coefficients, and nonlinear terms (one function of one state, such as a square root or an exponential, times state powers), each coefficient an exact rational interval. Every program that needs a model's equations (the tanks and reactor plants, the table inputs, the recovery checks) reads them here, never from parameter names |
| [`sensor_box.py`](sensor_box.py) | The state box of the base pipeline's shield (the shield of training and evaluation): every plant state the SysML sensor readings allow, carried over the previous hold where the readings arrive one hold late (the reading delay) |
| [`design.py`](design.py) | Loads a model's design file and evaluates its expressions in exact rationals |
| [`continuous_hold.py`](continuous_hold.py) | Exact solution of the affine ODE dx/dt = Ax + Bu with the input held over one hold, with rounding bounds |
| [`paths.py`](paths.py) | Repository paths, and file names in records without machine-specific folders |
| [`runtime.py`](runtime.py) | The environment check (`pipeline.py --check`) |
| [`workers.py`](workers.py) | The worker-process count (`--workers`, `CLARITY_WORKERS`) |
| [`timing.py`](timing.py) | Runs a program and records its wall time and resource use |
