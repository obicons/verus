# SysML models

This folder holds every SysML v2 model the pipeline uses, and the Python code that reads and runs
them: the SysML parser, the extraction of the nuXmv model, the simulator and the SysML v2
validation ([section 6](#6-code-in-this-folder)). Each model is one file and is the source of
truth for its system: the pipeline **extracts** what it needs from it (reads it there instead of
writing it in the code). The simulator executes the model's equations, the nuXmv model (the
formal model on which the nuXmv model checker proves the requirements) is extracted from it, and
the shield, the estimators and the attack programs read its limits, sensors and scenarios. Read
this file to find a model, to see what a model must declare, or to write a new one. The project's
terms are collected in the [glossary](../GLOSSARY.md).

## Contents

1. [The continuous models](#1-the-continuous-models)
2. [The discrete models](#2-the-discrete-models)
3. [What a model declares](#3-what-a-model-declares)
4. [Annotations](#4-annotations)
5. [Validation](#5-validation)
6. [Code in this folder](#6-code-in-this-folder)

## 1. The continuous models

[`uniform/`](uniform/) holds the five continuous models (real-valued control input, plant given by
differential equations). They are called the **uniform models** because they are written in one
common style, so that the same simulator and the same extraction serve all of them. The last column
names the parts of each model's certified system in the sensor-attack setting (where an attacker
may forge sensor readings; the certified system is what runs there, with a machine-checked
certificate that it stays safe): a Kalman filter (KF) for the three linear models (pendulum, motor,
buck converter, whose dynamics are linear in the state and the input) or a fixed-gain extended
Kalman filter (EKF) for the two nonlinear ones, a CUSUM detector (a cumulative-sum test on the
filter's residuals that raises an alarm) and the shield (the run-time check that admits only
inputs proven safe).

| Model | Folder | Pipeline name (`--model`) | Sensor-attack certified system |
|---|---|---|---|
| Rotary inverted pendulum | [`uniform/pendulum/`](uniform/pendulum/) | `pendulum` | KF + CUSUM + shield |
| DC motor (speed control) | [`uniform/motor/`](uniform/motor/) | `dc-motor` | KF + CUSUM + shield |
| Buck converter (DC-DC power converter) | [`uniform/buck/`](uniform/buck/) | `buck` | KF + CUSUM + shield |
| Coupled tanks (two water tanks in series) | [`uniform/tanks/`](uniform/tanks/) | `tanks` | EKF + CUSUM + shield |
| Exothermic reactor (continuous stirred-tank reactor, CSTR) | [`uniform/reactor/`](uniform/reactor/) | `cstr` | EKF + CUSUM + shield |

Each of these folders holds `model.sysml` and the model's **design file** `design.json`: the
design choices that are not facts about the system. Its sections are `training` (the reward, the
recipe and schedule of PPO, the reinforcement-learning method, and the pretraining that first
fits the network to a fixed teacher controller), `tables` and `recovery` (the shield's
precomputed tables, and its recovery regions: sets of states from which a proven backup
controller keeps the system safe) and `case_b` (the sensor-attack settings, including the EKF and CUSUM settings of the
tanks and reactor); the linear models also have `kf` and `cusum` (their KF and detector
settings).

[`uniform/reactor-excursion/`](uniform/reactor-excursion/) holds a sixth, verification-only
model: the reactor model with one requirement added, `'Temperature Excursion Bounded'`. Written
with the operators of the STL library ([`tools/dstl/sysml/STL.sysml`](../tools/dstl/sysml/STL.sysml);
STL is signal temporal logic, a logic of conditions over time), it allows the temperature to
exceed the operating envelope's maximum (390 K) for at most 90 s at a time. nuXmv proves it: the
reactor's other requirements keep the temperature within the envelope at every decision, so no
excursion starts. It is not a pipeline model (no `--model` name, design file, shield tables or
certificate). [`tools/dstl/tests/test_stl_temporal.py`](../tools/dstl/tests/test_stl_temporal.py)
checks that it differs from the reactor model only by its header comment, its package name, the
STL import and that requirement.

[`uniform/hbw/`](uniform/hbw/) holds a seventh, verification-only model: the horizontal axis of
the stacker crane of the fischertechnik Automated High-Bay Warehouse 24V (HBW, art. no. 536631).
An encoder motor drives the carriage along the rack through a worm spindle; the controller
proposes a signed PWM duty (the sign is the direction relay) and reads the encoder's pulse count,
and the carriage must stay within its travel and below the encoder's 1 kHz counting rate. The
model's header gives the sources (the fischertechnik HBW and encoder-motor sheets and the
Learning Factory S7-1500 documentation) and the values that are project choices, not source
data (the mechanical time constant, the end of travel, the control period and the task). It
models one axis because a continuous model's controller has one real output; the vertical axis
has the same form. Its task is written in STL, as a `#Completion` requirement
(`'Carriage Positioned At Target'`: within the deadline, the carriage reaches the target's band
and stays in it for the required hold), in place of the completion template the other models
use. nuXmv checks the task along with the other obligations, once, for the run's first
sample; it is not proved, since the controller's outputs are free in the extracted model (a
controller that never moves the carriage is admissible). Like the excursion model, it is not a
pipeline model.

## 2. The discrete models

In the discrete models the controller sets on/off (Boolean) commands and the state advances in
fixed time steps.

| Model | Folder | Pipeline name (`--model`) |
|---|---|---|
| Thermostat | [`thermostat/`](thermostat/) | `thermostat` |
| Cruise control | [`cruise-controller-model/`](cruise-controller-model/) | `cruise` |
| Chemical mixing | [`mixing-sysml-model/`](mixing-sysml-model/) | `mixing` |

`pipeline.py --mode analytic` constructs their controllers from the model's controller
requirement (with no training) and verifies them with nuXmv.

## 3. What a model declares

Each model is one SysML v2 system with:
- the **plant** (the physical system under control): its state, its parameters and its dynamics;
- the **sensors**: what each reports, with its precision (readings are rounded to a declared step) and its delay;
- the **actuator**: the input range and the input the actuator actually applies;
- the **controller interface**: the inputs the controller reads and the action it proposes;
- the **requirements**: the safety limits (conditions the state must never violate) and the obligations (requirements that something must happen);
- the **scenarios**: the start states, the target range and the completion condition (when the task counts as done).

The discrete and continuous models share this layout and the same SysML v2 constructs. They
differ in three ways:
- The continuous models state their dynamics as time derivatives over a **hold** (the control
  period during which the input is held constant; `#ContinuousHold`), while the discrete models
  advance their state in fixed time steps (`#ContinuousRate`; the continuous models use it only
  for the clock).
- The continuous controller outputs one real number, the discrete controller Boolean commands.
- The continuous models also use calculation definitions (`calc def`) and time units.

## 4. Annotations

SysML v2 metadata annotations (`#Name`, declared with `metadata def Name;` in each model) mark
the parts the pipeline treats specially:

| Annotation | Marks |
|---|---|
| `#Neural` | The controller's action definition: its inputs are what the controller reads, its outputs the proposed actions |
| `#Completion` | The controller input that reports whether the task is complete; on a requirement, the task itself, in STL (the HBW model; [`tools/dstl/README.md`](../tools/dstl/README.md)) |
| `#NeuralRequirement` | A requirement on the controller's proposals |
| `#Prohibition` | A safety requirement: a condition that must never be violated |
| `#Obligation` | A requirement that something must happen, such as delivering the selected input |
| `#Termination` | Declared in the continuous models but not used |
| `#ScenarioInput` | A value set per episode (one run from a start state toward a target): a start state or a target |
| `#ScenarioConstraint` | The allowed range of the scenario inputs |
| `#ContinuousHold` | An assignment that gives a state's time derivative during a hold |
| `#ContinuousRate` | An assignment that advances a quantity at a fixed rate per step, such as time |
| `#AnalyticFunction` | A calculation the simulator evaluates exactly, such as the rounding of a reading |

## 5. Validation

The models are checked with the OMG SysML v2 Pilot Implementation, release 2026-09
(`jupyter-sysml-kernel` 0.63.0), the reference implementation of SysML v2. It checks parsing,
name resolution, typing and the language's validation rules. It is part of the repository
([`tools/sysml_validate/`](../tools/sysml_validate/); Java comes from the `jdk4py` package).

The pipeline validates each model together with its generated DSTL companion every time it
generates the companion (`sysml_validation.py`). DSTL is this project's SysML v2 library for
bounded-time signal temporal logic ([`tools/dstl/`](../tools/dstl/README.md)); a model's DSTL
companion is a SysML file, generated from the model, that states its requirements, safety limits,
input limits and completion condition as DSTL formulas. `tools/sysml_validate/validate.sh`
checks every model at once.

| Files | Result |
|---|---|
| The five uniform models, the reactor excursion model and the HBW model (`uniform/*/model.sysml`; with the STL library where a model imports it) | valid (0 errors) |
| The three discrete models | valid (0 errors) |
| The DSTL library (`tools/dstl/sysml/DSTL.sysml`) and its example companion (`tools/dstl/companions/bootstrap.dstl.sysml`) | valid (0 errors, 0 warnings) |
| The STL library (`tools/dstl/sysml/STL.sysml`) | valid (0 errors, 0 warnings) |

The remaining warnings are of two kinds:
- "Duplicate of inherited member name 'done'": the controller's `#Completion` input is named
  `done`, as is the completion feature every SysML action inherits.
- "Bound features should have conforming types": a quantity value is bound to a `Real` port
  attribute, or, in the HBW model, a `[s]` model value to an STL operator's `Real` bound.

## 6. Code in this folder

| File | What it does |
|---|---|
| [`sysml_parser.py`](sysml_parser.py), [`parser_values.py`](parser_values.py), [`calculations.py`](calculations.py) | The SysML parser, and the evaluation of values and calculations |
| [`mc-extract.py`](mc-extract.py) | The nuXmv extraction (SysML model to SMV, nuXmv's input language), with the DSTL companion written by `--ir` |
| [`simulator.py`](simulator.py), [`simulator_adapter.py`](simulator_adapter.py), [`runtime_backends.py`](runtime_backends.py) | The simulator |
| [`requirement_events.py`](requirement_events.py) | The record of each requirement check at each step |
| [`sysml_validation.py`](sysml_validation.py) | The official SysML v2 validation of a model and its DSTL companion |
| [`scan_clock.py`](scan_clock.py) | Exact comparisons of the simulated clock for the models' periodic conditions |
