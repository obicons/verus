# CLARITY: verified controllers from SysML v2 system designs

[How it works](#1-how-it-works) · [Installation](#3-installation) · [Quick start](#4-quick-start) · [Models](#5-the-models) · [Results](experiments/results_payload/README.md) · [Glossary](GLOSSARY.md) · [Assumptions](ASSUMPTIONS.md)

CLARITY builds controllers from system designs written in SysML v2 (the Systems Modeling
Language, version 2, a standard language for describing engineered systems). From one SysML
model, the pipeline does the following:
- translates the model into a formal model and proves the model's requirements with the nuXmv
  model checker (a tool that proves properties of a formal model or finds a counterexample);
- states the model's safety limits and task as temporal-logic formulas (formulas about how
  conditions hold over time);
- trains a controller and evaluates it in simulation.

Neural-network controllers run behind a **safety shield**: a run-time check that passes only
control inputs proven to keep the system within the model's safety limits. For the
**sensor-attack setting**, in which an attacker may forge sensor readings, the pipeline also
builds a state estimator (a filter that infers the system's state from its sensor readings), an
attack detector (a statistical test on the readings) and a shield that accounts for the
estimator's error, and it checks a machine-verified certificate that the system stays safe.

This repository extends the research artifact (code and data) of the paper *Clarity: From
Formal System Designs to Verified RL Controllers* (ASE 2026), with a similar subset of SysML v2;
the paper's pipeline is one of its parts. It contains:
- three models with on/off control actions (a thermostat, a cruise controller and a chemical
  mixing process), whose controllers are constructed directly from their SysML requirements;
- five models with continuous dynamics and real-valued control inputs (a rotary inverted
  pendulum, a DC motor, a buck converter, two coupled water tanks and an exothermic chemical
  reactor), whose controllers are neural networks trained by reinforcement learning (learning
  from rewards in simulation) behind the shield;
- a SysML v2 library for temporal-logic specifications;
- the programs that build machine-checked certificates that the five continuous systems stay
  safe while an attacker forges the readings of all but one of their sensors (all but two for
  the reactor), and that reproduce every result.

The repository holds only the source code, the inputs the pipeline cannot compute and the
results of its **reference run** (a run of the whole pipeline from a checkout with no generated
files, section 10); the pipeline generates every other file it needs (section 2). To run it, see
[Installation](#3-installation) and [Quick start](#4-quick-start). The results of the reference
run are in the [results document](experiments/results_payload/README.md). Section 1 introduces
the project's terms; the [glossary](GLOSSARY.md) collects them for reference.

## Contents

1. [How it works](#1-how-it-works)
2. [Repository layout](#2-repository-layout)
3. [Installation](#3-installation)
4. [Quick start](#4-quick-start)
5. [The models](#5-the-models)
6. [Running the pipeline in stages](#6-running-the-pipeline-in-stages)
7. [The base pipeline](#7-the-base-pipeline)
8. [Sensor-attack certificates](#8-sensor-attack-certificates)
9. [Attack experiments (optional)](#9-attack-experiments-optional)
10. [Reproducing the results](#10-reproducing-the-results)
11. [Further documentation](#11-further-documentation)
12. [Relation to the development branch](#12-relation-to-the-development-branch)

## 1. How it works

This section introduces the project's terms in the order the pipeline uses them; each term is in
bold where it is defined. The [glossary](GLOSSARY.md) collects them for reference.

**Models and verification.** Each system is one SysML v2 file, its **model**. It declares the
**plant** (the physical system under control), the sensors, the actuator, the controller's
interface, the **requirements** (conditions the model states about the system) and the
**scenarios** (the start states and targets of a run). A **safety limit** is a requirement that
the plant's state must never violate, such as a maximum current; the **completion condition**
states when the task is done. The pipeline **extracts** what it needs from the model (it reads
it there instead of writing it in the code): the plant equations the simulator runs, a nuXmv
model on which it proves the requirements, and a **DSTL companion**. DSTL is this project's
SysML v2 library for bounded-time signal temporal logic (STL, a logic of conditions over time
such as "always within the limit"); a model's DSTL companion is a SysML file, generated from the
model, that states its requirements, safety limits, input limits and completion condition as
DSTL formulas. The choices that are not facts about the system (training, shield and
sensor-attack settings) are in each continuous model's **design file**, `design.json`.

**Decisions, holds and the shield.** At each **decision** the controller reads the sensor
readings and proposes a control input, which is then held constant for one control period, the
**hold**. The **shield** stands between the controller and the plant. It admits a proposed input
only if a prediction of the state, with a proven error bound, keeps every safety limit for the
whole hold and ends the hold inside a **recovery region**: a set of states from which a proven
**backup controller** keeps the system safe indefinitely. Otherwise the shield **overrides** the
proposal with the nearest admitted input or, if no input is admitted, **refuses**, and the run
ends in a safe state. These checks are computed in advance into **shield tables** over a grid of
states (the safety tables, and the **recovery rows**: for each table cell, the inputs proven to end
the hold inside the recovery region), so the check at run time is a table lookup.

**Training.** An **episode** is one run from a start state toward a target. It ends
**completed** (the completion condition holds), at the **time limit**, by a refusal, or, if a
safety limit is violated, **unsafe**. A continuous model's controller is a neural network. It is
first fitted to a **teacher**, a fixed feedback controller run behind the shield
(**pretraining**), then improved behind the shield by proximal policy optimization (**PPO**), a
reinforcement-learning method. Snapshots of the network taken during training are
**checkpoints**; one is selected on validation cases and evaluated over 100 episodes. A discrete
model needs no training: its **analytic controller** is constructed from the model's controller
requirement, which states the correct output exactly.

**The sensor-attack setting.** Here an attacker may **forge** (choose the values of) the
readings of any set of sensors for a whole episode, as long as one sensor stays **truthful**
(two for the reactor), and knows the whole system, including its defenses and its true state.
The code and folder names call this setting **Case B** (`case-b/`). Each continuous model gets a
**certified system**, made of three parts:
- a **state estimator**, which infers the state from the readings: a Kalman filter (**KF**) with
  a constant gain for the three **linear models** (the pendulum, the DC motor and the buck
  converter, whose dynamics are linear in the state and the input), and a fixed-gain extended
  Kalman filter (**EKF**) for the nonlinear coupled tanks and reactor;
- a **CUSUM detector**, a cumulative-sum test on the **residuals** (the differences between the
  readings and the estimator's predictions of them), which raises an **alarm** when its sum
  exceeds the **threshold** τ; an alarm ends the episode in a safe state;
- the shield, applied to the whole **box** "estimate ± **certified radius**", where the certified
  radius is a proven bound on the estimation error until an alarm. An input the shield admits is
  therefore safe for every state in the box, the true state included. (For the coupled tanks and
  the reactor, whose readings arrive one hold late, the box is centred at the estimate predicted
  over the last hold, with half-widths **R_box** that carry the certified radius through that
  prediction; [`case-b/README.md`](case-b/README.md), section 4.)

A **certificate** is a machine-checked record, built with exact rational arithmetic and nuXmv
proofs, that under attack every hold is safe, or an alarm or a refusal ends the episode. For the
three linear models, the estimator and detector parameters with their exact error bounds form
each model's **bundle**, and one **combined proof** checks the runtime source code that executes
their certified systems. The **certificates of record** are those the pipeline copies into
`case-b/certificates/`. **Honest runs** run the certified systems without an attacker, to show
that the protection does not stop normal operation.

**Attack runs.** A **hidden attack** forges readings without raising the alarm. Its **usage** is
the largest fraction of a safety limit that the true state reaches over a hold; above 1, the
episode is unsafe. The optional **attack runs** compute **upper bounds** (proofs that no hidden
attack exceeds a usage; the programs that compute them are the **bound programs**) and **lower
bounds** (the usage of the worst attack a search finds, replayed on the runtime). They are evidence, not part of the certificates.

**Stages.** The pipeline runs as named **stages**, such as `train` or `certificate`. Each saves
its outputs, which later commands reuse. A **stage group**, such as `base`, names a sequence of
stages (section 6).

## 2. Repository layout

| Path | Contents |
|---|---|
| [`pipeline.py`](pipeline.py) | The pipeline's command line |
| [`setup.sh`](setup.sh) | Installation (section 3) |
| [`requirements.txt`](requirements.txt) | The Python packages, at pinned versions |
| [`fastq.py`](fastq.py) | Exact rational numbers for every exact check (the GMP library's rationals; `CLARITY_FRACTIONS=python` uses Python's `fractions.Fraction` instead) |
| [`sysml-models/`](sysml-models/) | The SysML models, the SysML parser, the extraction of the nuXmv model and the simulator ([README](sysml-models/README.md)) |
| [`sysml-models/uniform/`](sysml-models/uniform/) | The five continuous models, each with its design file, and two verification-only models: the reactor excursion model and the high-bay warehouse (HBW) crane axis |
| [`clarity/`](clarity/) | The pipeline's implementation ([README](clarity/README.md)) |
| [`clarity/stages/`](clarity/stages/) | The pipeline stages (section 6) |
| [`clarity/discrete/`](clarity/discrete/) | The discrete pipeline |
| [`clarity/numpy_backend/`](clarity/numpy_backend/), [`clarity/initialization/`](clarity/initialization/) | Training: PPO, and the pretraining data |
| [`clarity/taylor_lookup/`](clarity/taylor_lookup/) | The shield: its tables and their native evaluator ([README](clarity/taylor_lookup/README.md)) |
| [`clarity/native_step/`](clarity/native_step/) | The certified systems' decisions as generated native code ([README](clarity/native_step/README.md)) |
| [`clarity/native_shield/`](clarity/native_shield/) | The base pipeline's shield as generated native code ([README](clarity/native_shield/README.md)) |
| [`clarity/verification/`](clarity/verification/) | nuXmv verification, and the estimators and detector of the certified systems |
| [`clarity/pendulum/`](clarity/pendulum/), [`clarity/dc_motor/`](clarity/dc_motor/), [`clarity/cstr/`](clarity/cstr/), [`clarity/prepared_devices/`](clarity/prepared_devices/) | Code specific to one model (`prepared_devices/`: the buck converter and the coupled tanks) |
| [`rl/`](rl/) | The control environments over the simulator ([README](rl/README.md)) |
| [`case-b/`](case-b/) | The sensor-attack certificates ([README](case-b/README.md), [programs](case-b/EXPERIMENTS.md)) |
| [`case-b/certificate/`](case-b/certificate/) | The certificate programs |
| [`case-b/proof/`](case-b/proof/) | The combined proof ([README](case-b/proof/README.md)) |
| [`case-b/tables/`](case-b/tables/) | Construction of the shield's recovery regions and recovery rows |
| [`case-b/attacks/`](case-b/attacks/) | The attack settings, the hidden-attack bound programs and the runner of the attack runs |
| [`case-b/results/`](case-b/results/) | The results-document builder and the lines-of-code count |
| [`experiments/`](experiments/) | Where the pipeline writes its results ([index](experiments/README.md)) |
| [`tools/`](tools/) | Installation helpers, nuXmv, the DSTL library, SysML v2 validation, and programs the stages call ([README](tools/README.md)) |
| [`tests/`](tests/) | The test suite ([README](tests/README.md)) |
| [`GLOSSARY.md`](GLOSSARY.md) | The project's terms |
| [`ASSUMPTIONS.md`](ASSUMPTIONS.md) | Every input and assumption outside the SysML models |
| [`AGENTS.md`](AGENTS.md) | Instructions for automated coding assistants: which experiment outputs the repository keeps |

**Generated files.** The repository contains no file the pipeline needs that it can generate.
Whatever a command needs is built on first use and reused afterwards while its inputs are
unchanged; the `--regenerate` options rebuild it regardless. The pipeline writes these into the
checkout:
- the shield tables, in `clarity/taylor_lookup/` (`payload/`, `inputs/`, `manifest.json`,
  `build-key.json`, `preparation.json`, `motor_source.h`) and this machine's native evaluator
  `liblookup.so`;
- this machine's native decision code, in `clarity/native_step/build/` and
  `clarity/native_shield/build/`;
- the certificates of record, with the linear models' bundles, in `case-b/certificates/`;
- the results document in `experiments/results_payload/` and the summary tables in
  `experiments/paper_tables/` (with attack runs, also `experiments/attack_runs/`).

Git ignores all of them except the results folders in `experiments/`, which hold the committed
results of the reference run (section 10); a new run overwrites them.

Every other output goes to the run folder given by `--output`. Single runs (`--mode`) and the
tests build the shield tables in `../<repository>-runs/`, next to the checkout (`<repository>` is
the checkout's folder name), and copy them into `clarity/taylor_lookup/`. The inputs that are not in the
SysML models (design files, attacker settings and other assumptions) are listed in
[`ASSUMPTIONS.md`](ASSUMPTIONS.md).

## 3. Installation

Requirements:
- Linux on x86-64, or macOS on arm64 (Apple silicon). These are the two platforms with an
  official nuXmv release; both releases are pinned by SHA-256 in `tools/nuxmv/manifest.json`.
- Python 3.12 or newer. The pipeline is tested with Python 3.14.4. On macOS, for example, run
  `uv python install 3.14.4`, then `PYTHON=<that python> ./setup.sh`.
- A C++17 compiler as `g++` (on macOS, the Xcode command-line tools' `g++`, which is clang).
- Network access during installation, for the Python packages and the nuXmv release.

From the repository root:

```sh
./setup.sh
```

`setup.sh` checks the platform and the compiler, then:
- creates the Python environment `.venv/`, installing pip from the bundled wheel (`tools/bootstrap/`);
- downloads this platform's nuXmv 2.2.0 release from its official site and checks its SHA-256 hashes;
- installs the Python packages (`requirements.txt`, including the Java runtime `jdk4py` for the
  SysML v2 validator in `tools/sysml_validate/`, whose jar is downloaded on first use and checked
  against `pilot.json`);
- runs `pipeline.py --check`.

The shield's native table evaluator (`clarity/taylor_lookup/liblookup.so`) is compiled on each
machine at first use. Results are reproducible bit for bit across machines of one architecture:
on x86-64 the pipeline (`pipeline.py`) pins OpenBLAS (the linear-algebra library NumPy uses) to
one set of processor-specific routines, `OPENBLAS_CORETYPE=Haswell`, with the fixed cache size
`OPENBLAS_L2_SIZE=256`, so machines with the AVX2 and AVX-512 instruction sets agree. On arm64, floating-point results can differ from x86-64 ones; the exact checks hold on
either.

To run the tests:

```sh
.venv/bin/python -m pytest -q tests
```

The tests build the generated files they read on first use, and reuse them afterwards: the
shield tables (with every core unless `CLARITY_WORKERS` is set: about 6 minutes on 32 cores) and
a short-trained rotary inverted pendulum controller in `../<repository>-runs/test-controllers/`,
next to the checkout. After that the suite takes about a minute. The
long-running tests of the estimator error bounds run only when `CLARITY_LONG_TESTS=1` is set.
The combined proof's own tests (`case-b/proof/test_*.py`, `case-b/certificate/test_episode.py`)
run inside the pipeline's `proof` and `certificate` stages, which supply the evidence they check.

## 4. Quick start

Run every command from the repository root. A first check, one model and one seed through its
certificate, takes about 20 minutes on a multi-core machine (building the shield tables, about
6 minutes on 32 cores, then training and the certificate):

```sh
.venv/bin/python pipeline.py --stages case-b --model tanks --seed 45 --workers auto --output ../runs
```

The pipeline runs end to end from the SysML models with one command; each command below
includes everything before it:

```sh
# 1. Through training: verification, DSTL companions, shield tables, pretraining, PPO and evaluation.
.venv/bin/python pipeline.py --stages base --model all --seeds 45,46,47,48,49,50,51,52,53,54 --workers auto --output ../runs

# 2. Through the certificates: all of 1, then the estimators, detectors and shields of the certified
#    systems, their certificates and the honest runs.
.venv/bin/python pipeline.py --stages case-b --model all --seeds 45,46,47,48,49,50,51,52,53,54 --workers auto --output ../runs

# 3. The whole pipeline: all of 2, then the summary tables and the results document.
.venv/bin/python pipeline.py --stages all --model all --seeds 45,46,47,48,49,50,51,52,53,54 --workers auto --output ../runs
```

| Command | Ends with | Processor time (5 models, 10 seeds) |
|---|---|---|
| `--stages base` | the trained and evaluated controllers | about 11 core-hours |
| `--stages case-b` | the certificates of record and the honest runs | about 35 core-hours in all |
| `--stages all` | the results document | seconds more |

**Cores and time.** A command runs its stages one after another, each on one core unless
`--workers` lets it use more (section 6). The table build and the sensor-attack stages use the
workers; each PPO training run is one process. So on one machine the three commands above take more than seven hours even with
`--workers auto`, mostly because the 50 training runs (about 47 minutes per seed for the five
models) follow one another. A job scheduler that runs independent stages at the same time
(section 6) is much faster: the reference run (section 10) took 86 minutes on one 32-core
machine.

How these commands behave:
- `--model` takes one model, a comma list or `all`; `--seed S` alone (default 45) trains a single seed.
- The run folder (`--output`) must be outside the repository, because the proof and certificate
  programs refuse to write inside the source they check.
- Each stage saves its outputs, and a later command reuses every stage whose inputs and code are
  unchanged. `--dry-run` prints the stages a command would run, and which are already saved.
- The attack experiments are not included; section 9 shows how to add them.

Single runs of one part of the pipeline:

```sh
.venv/bin/python pipeline.py --check                     # check the environment
.venv/bin/python pipeline.py --mode analytic --model thermostat --output ../runs/thermostat
.venv/bin/python pipeline.py --mode train --model pendulum --seed 45 --output ../runs/pendulum-45
.venv/bin/python pipeline.py --mode evaluate --model pendulum \
    --policy ../runs/pendulum-45/best.npz --output ../runs/pendulum-45-evaluation
```

The analytic run of a discrete model takes under a minute. A training run of 500 episodes,
verification and pretraining included, takes on one core about 5 minutes (rotary inverted
pendulum, buck converter, coupled tanks), 12 minutes (exothermic reactor) or 19 minutes (DC
motor), as measured in the reference run (Table 4 of the results document). `--episodes`
(default 500) sets the number of PPO training episodes; `--schedule-episodes` (default 500) sets
the training length that the learning-rate and checkpoint schedules are planned for, so a smaller
`--episodes` runs the first part of the full schedule. `--help` lists every option.

## 5. The models

**Continuous models** (`sysml-models/uniform/<folder>/model.sysml`):

| Model | Folder | `--model` | Sensors (SysML readings) | Control input | Sensor-attack protection |
|---|---|---|---|---|---|
| Rotary inverted pendulum | [`pendulum`](sysml-models/uniform/pendulum/) | `pendulum` | arm angle, pendulum angle, arm rate, pendulum rate | motor voltage | KF + CUSUM + shield |
| DC motor (speed control) | [`motor`](sysml-models/uniform/motor/) | `dc-motor` | speed, torque, current | armature voltage | KF + CUSUM + shield |
| Buck converter (DC-DC power converter) | [`buck`](sysml-models/uniform/buck/) | `buck` | inductor current, output voltage | switch duty cycle | KF + CUSUM + shield |
| Coupled tanks (two water tanks in series) | [`tanks`](sysml-models/uniform/tanks/) | `tanks` | tank 1 level, tank 2 level | pump voltage | EKF + CUSUM + shield |
| Exothermic reactor (continuous stirred-tank reactor, CSTR) | [`reactor`](sysml-models/uniform/reactor/) | `cstr` | concentration, temperature, second temperature | coolant temperature | EKF + CUSUM + shield |

Each folder also holds the model's design file.

**Discrete models:** thermostat ([`sysml-models/thermostat/`](sysml-models/thermostat/),
`--model thermostat`), cruise control
([`sysml-models/cruise-controller-model/`](sysml-models/cruise-controller-model/),
`--model cruise`) and chemical mixing
([`sysml-models/mixing-sysml-model/`](sysml-models/mixing-sysml-model/), `--model mixing`).
They run with `--mode analytic`.

The discrete and continuous models use the same SysML v2 constructs and the same layout of
parts, requirements and annotations. The continuous models add time derivatives over a hold,
calculation functions and time units. [`sysml-models/README.md`](sysml-models/README.md)
describes the models, their annotations and their validation.

## 6. Running the pipeline in stages

`pipeline.py --stages` runs the pipeline as named stages (`clarity/stages/`). A command names
stages or groups of stages, and first runs every stage they need. The groups `base`, `case-b` and
`all` each include the groups before them; `results` holds the results stages alone:

| Group | Ends with | Stages |
|---|---|---|
| `base` | the trained and evaluated controllers | `tables`, `verify`, `pretrain-data`, `pretrain`, `train`, `evaluate` |
| `case-b` | the certificates and honest runs | `base`, then `controllers`, `kf-synthesis` and `start-error` (linear models), `radius` (nonlinear models), `certificate`, `honest`, `record`; the linear models also share the stages `bundles` and `proof`; with `--batteries`, also the attack stages (section 9) |
| `all` | the results document | `case-b`, then `paper-tables`, `results`, `record-results` |
| `results` | the results document | `paper-tables`, `results`, `record-results`, and whatever they need that is not saved |

The base stages are described in section 7. The other stages:
- `controllers`: the controllers that the training stages selected, for the sensor-attack programs;
- `kf-synthesis`: a linear model's estimator and detector parameters;
- `bundles` and `proof`: the linear models' bundles and the combined proof;
- `start-error`: a linear model's bound on the estimator's error at the episode start;
- `radius`: a nonlinear model's certified radius;
- `certificate` and `honest`: the certificate and the honest runs;
- `record`: the copy into the certificates of record (`case-b/certificates/`);
- `paper-tables`, `results` and `record-results`: the summary tables, the results document and
  their copy into `experiments/`.

The stages `pretrain`, `train` and `evaluate` run once for each seed of `--seeds` (a comma list;
default: `--seed`). The honest runs use the controller of every seed; the certificates' own
evidence runs (example episodes that the certificate programs run) use the controller of
`--seed`. The SysML model decides which stages a model has: a KF for linear dynamics, an EKF
otherwise.

More examples:

```sh
.venv/bin/python pipeline.py --dry-run --stages all --model all --output ../runs   # the stages a command would run, in order
.venv/bin/python pipeline.py --list-stages --output ../runs                        # every model's stages and what is saved
.venv/bin/python pipeline.py --stages train --model buck --output ../runs          # one stage and the stages it needs
.venv/bin/python pipeline.py --stages certificate,honest --model tanks --output ../runs
.venv/bin/python pipeline.py --stages honest --model cstr --output ../runs --regenerate certificate
```

**Saved stages.** Each stage saves its files and a `stage.json` with the hashes of what it read
and of the code. A later command reuses a saved stage whose inputs and code are unchanged. A
saved stage whose settings, inputs or code have changed stops the command, which names what
changed, until the stage is regenerated:
`--regenerate` reruns every stage the command needs (except the shield tables, section 7), and
`--regenerate S1,S2` reruns the named stages and the stages after them.

**Portable records.** The paths the pipeline writes into its records are relative to the
repository, or written as `<run>/...` inside the run folder (`clarity/paths.py`), and links
inside a run folder are relative. A checkout and a run folder can therefore be moved or copied
to another machine. The stages `record` and `record-results` refuse to copy into the repository
a file that still names the machine's own repository, run or home folder.

**Cores.** Every stage runs on one core by default, in its own process, timed by
`clarity/timing.py`; each process does its arithmetic on one core (the numerical libraries are
pinned to one thread). `--workers N` (or `auto`: every core the process may use) lets each stage use up to N worker
processes; the results do not depend on N. The stages of different models and seeds are
independent until a stage reads them both, so a job scheduler such as Slurm can run them at the
same time: one command per stage (`--stages NAME --model M --seed S`) against one shared
`--output` folder, in the order `--dry-run` prints.

## 7. The base pipeline

The `base` group, and `pipeline.py --mode train` for one model and seed, run these steps from
the SysML model:

1. **Extraction and verification.** The nuXmv model is extracted from the SysML (`sysml-models/mc-extract.py`) and every requirement is proved (`clarity/verification/formal.py`). Each requirement is proved in its own nuXmv run, by the IC3 algorithm (a standard model-checking method); where IC3 reaches no verdict within the time limit (`--timeout`, 300 seconds per requirement), by k-induction, a second complete method. The macOS build of nuXmv needs k-induction for one rotary inverted pendulum requirement that the Linux build proves with IC3.
2. **DSTL companion.** The requirements, safety limits and completion condition are extracted into the DSTL companion. Its formulas are the intermediate representation from which the extractor writes every requirement's nuXmv property, and through which the simulator evaluates safety. The official SysML v2 validator checks the SysML model and the companion (`sysml-models/sysml_validation.py`), and the DSTL parser checks the companion.
3. **Pretraining.** The teacher, run behind the shield, collects data covering the SysML start and target ranges, and the network is fitted to it.
4. **PPO training** behind the shield (500 episodes by default).
5. **Selection** of a checkpoint on validation cases.
6. **Final evaluation** over 100 episodes.

The simulator (`sysml-models/simulator.py`) executes the model's own equations, sensors
included. The controller sees the SysML sensor readings, and the shield decides for every state
those readings allow within their SysML error bounds. Where the SysML execution order delivers a
reading one hold late (the **reading delay**: every continuous model), those
states are carried over the previous hold; [`ASSUMPTIONS.md`](ASSUMPTIONS.md) section 1.2 describes it.

**Shield tables.** The `tables` stage provides the shield tables, so training times exclude
their construction. It builds them on first use and reuses them while their **build key**
(`clarity/taylor_lookup/build-key.json`) is unchanged. The build key holds the hashes of
everything the build reads: the SysML models, the design file sections `tables`,
`recovery`, `enclosure` and `sensor_box`, the build code, the native evaluator's source and the numerical libraries' versions. When the key
changes, or with `--regenerate tables`, the stage rebuilds the tables from the SysML
(`clarity/taylor_lookup/regenerate.py`) and writes them into the checkout it runs from;
`--regenerate tables` also reruns everything after them. The build has four steps:

1. **Recovery regions**, per model, computed from the SysML alone (`clarity/recovery_synthesis.py`: the steady states, the start and target states, the limits; margins and roundings from `sysml-models/uniform/Rounding-margins.json`). The linear models get one ellipsoid, the nonlinear ones a union along the steady-state curve. Each region is synthesized, then accepted only by its exact checker (`.venv/bin/python -m clarity.taylor_lookup.recovery_region` checks them all; `--check pendulum,buck` checks some).
2. **Table inputs**, per model, from the SysML, its DSTL companion and the design file section `tables` (`clarity/taylor_lookup/table_inputs.py`).
3. **Safety tables** (`tools/build_taylor_lookup.py --regenerate-tables`).
4. **Recovery rows**, per model: for each table cell, the inputs proven to end the hold inside the recovery region.

| Model | Recovery region | Recovery rows | Exact checker |
|---|---|---|---|
| Rotary inverted pendulum | `clarity/recovery_synthesis.py` | `case-b/tables/build_recovery_tables.py` | `clarity/pendulum/recoverability.py` |
| DC motor | `clarity/recovery_synthesis.py` | `case-b/tables/build_recovery_tables.py` | `clarity/dc_motor/taylor_recovery.py` |
| Buck converter | `clarity/recovery_synthesis.py` | `case-b/tables/build_buck_table.py` | `clarity/prepared_devices/buck_taylor_recovery.py` |
| Coupled tanks | `clarity/recovery_synthesis.py` | `case-b/tables/build_tanks_table.py` | `clarity/prepared_devices/tanks_taylor_recovery.py` |
| Exothermic reactor | `clarity/recovery_synthesis.py` | `case-b/tables/build_reactor_table.py` | `clarity/cstr/taylor_recovery.py` |

## 8. Sensor-attack certificates

The `case-b` group builds a certified system for each continuous model from its trained
controllers:
- **Linear models** (rotary inverted pendulum, DC motor, buck converter): a KF, a CUSUM detector
  with τ = 10⁻⁹, and the shield applied to the box "estimate ± certified radius". The combined
  proof checks the runtime source code itself.
- **Nonlinear models** (coupled tanks, exothermic reactor): a fixed-gain EKF in place of the KF.

Each certificate states that every hold is safe, or that an alarm or a refusal ends the episode,
which is also safe. The `honest` stage runs each certified system without an attacker, and the
`record` stage copies the certificates of record into `case-b/certificates/`. The certificates
use the controllers the pipeline trains; `--policies MODEL=DIR` gives others. The stages pass
the controllers to the certificate programs through the environment variables
`CLARITY_<MODEL>_POLICIES` (the controllers' folder, for the linear models; the coupled-tanks and
reactor programs receive their controllers as command-line arguments) and
`CLARITY_CONTROLLER_SEED` (the seed).

**Native decisions.** Each decision of a certified system runs as native code generated from the
certified records (`clarity/native_step/`), in binary64 floating point with proven error bounds;
the proofs cover that code. The Python runtimes remain the reference and give the same decisions
(`CLARITY_NATIVE_STEP=0` selects them). Every certified system reads its sensors in the SysML
execution order, with the reading delay where the model has one. The honest runs record the time of each
decision; these times are measured, not proven.

[`case-b/README.md`](case-b/README.md) explains the parts, and
[`case-b/EXPERIMENTS.md`](case-b/EXPERIMENTS.md) describes every program.

## 9. Attack experiments (optional)

The attack runs bound how close a hidden attack (one that forges sensor readings without raising
the CUSUM alarm) can push each model to a safety limit
([`case-b/attacks/ATTACKER-AND-BOUNDS.md`](case-b/attacks/ATTACKER-AND-BOUNDS.md); assumptions in
[`case-b/attacks/BOUNDS-ASSUMPTIONS.md`](case-b/attacks/BOUNDS-ASSUMPTIONS.md)). They are
evidence, not part of certification, take hours, and run only when a command names them with
`--batteries`:

```sh
.venv/bin/python pipeline.py --stages all --batteries all --model all --output ../runs       # the whole pipeline with every attack run
.venv/bin/python pipeline.py --stages attacks --batteries all --model tanks --output ../runs  # one model's attack runs
```

- `--batteries all` runs, for every model, the tests of the bound programs against the runtime
  and an upper bound on the usage of a hidden attack for every set of forged readings. A bound
  below 1 shows that no hidden attack makes the model unsafe.
- The rotary inverted pendulum's threshold sweep, `tau-sweep`, runs only when named
  (`--batteries all,tau-sweep`): lower bounds, the attacks found by a search and replayed on the
  runtime, for the estimator and detector alone and for the certified system with the radius
  R(τ) computed for each threshold τ.
- Without `--batteries`, no attack stage runs, and naming one is an error. With them, the results
  document gains its section on the bounds, and `record-results` records each run's result in
  `experiments/attack_runs/`.
- The settings are in `case-b/attacks/attack-spec.json` (sections `bounds` and `sweeps`).
  `--attack-settings FILE` gives another file, and `--attack-set KEY=VALUE` (repeatable) changes
  one setting, as a dotted key and a JSON value.
- Each run (a test, one bound, or a piece of the sweep) is its own stage (`battery@<run>`), and the
  `attacks` stage collects them. `pipeline.py --list-batteries --batteries all --model all --output
  DIR` lists the runs with their CPUs, for a job scheduler.

[`case-b/EXPERIMENTS.md`](case-b/EXPERIMENTS.md) (section 5) describes the runs and the runner.

## 10. Reproducing the results

Command 3 of section 4 reproduces every result from the source alone, with the full training
settings and the seeds 45 to 54. It writes the results document, which collects every number
and lists the data files behind it, to `experiments/results_payload/`, and the summary tables to
`experiments/paper_tables/`. The repository holds these two folders from its reference run, a
run of command 3 from a checkout with no generated files; the document records the date and the
settings of its run. The lines of code of the
certification method are counted by `.venv/bin/python case-b/results/cert_loc.py`.

## 11. Further documentation

| Document | Contents |
|---|---|
| [`experiments/results_payload/README.md`](experiments/results_payload/README.md) | The results document of the reference run |
| [`ASSUMPTIONS.md`](ASSUMPTIONS.md) | Inputs and assumptions outside the SysML models, by kind, and candidates for further extraction |
| [`sysml-models/README.md`](sysml-models/README.md) | The models, their annotations and their validation |
| [`clarity/taylor_lookup/README.md`](clarity/taylor_lookup/README.md) | The shield: method, files and rebuilding |
| [`clarity/native_step/README.md`](clarity/native_step/README.md), [`clarity/native_shield/README.md`](clarity/native_shield/README.md) | The native decisions of the certified systems and of the base pipeline's shield |
| [`tools/dstl/README.md`](tools/dstl/README.md) | The DSTL library |
| [`case-b/README.md`](case-b/README.md) | The sensor-attack certificates |
| [`case-b/EXPERIMENTS.md`](case-b/EXPERIMENTS.md) | Every certificate, table, attack and results program |
| [`case-b/proof/README.md`](case-b/proof/README.md) | The combined proof |
| [`case-b/attacks/ATTACKER-AND-BOUNDS.md`](case-b/attacks/ATTACKER-AND-BOUNDS.md), [`case-b/attacks/BOUNDS-ASSUMPTIONS.md`](case-b/attacks/BOUNDS-ASSUMPTIONS.md) | The hidden-attack bounds and their assumptions |
| [`experiments/README.md`](experiments/README.md) | The folders the pipeline writes its results to |
| [`clarity/README.md`](clarity/README.md), [`rl/README.md`](rl/README.md), [`tools/README.md`](tools/README.md), [`tests/README.md`](tests/README.md) | What each of these folders holds |

## 12. Relation to the development branch

This repository holds the code and models that the pipeline and the certificates use. It began
as a reviewed subset of the development branch,
[`unified-sysml-pipeline`](https://github.com/learningformality/clarity-standalone/tree/unified-sysml-pipeline),
which also keeps the full history, earlier experiments and superseded documents.
