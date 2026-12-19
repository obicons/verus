# Sensor-attack programs

This document describes every program that the pipeline's stages run from `case-b/`: what it
does, how to run it and what it writes. Each section also names the support modules that these
programs import. Read it when you run or change one of these programs; [`README.md`](README.md) explains
what the certificates claim and defines the certified system's parts. The
[glossary](../GLOSSARY.md) collects the terms. The model names are those of
`sysml-models/uniform/`:
- `pendulum`: rotary inverted pendulum;
- `motor`: DC motor;
- `buck`: buck converter;
- `tanks`: coupled tanks;
- `reactor`: exothermic reactor.

## Contents

1. [Conventions](#1-conventions)
2. [Threat model](#2-threat-model)
3. [Certificates (`certificate/`)](#3-certificates-certificate)
4. [Shield tables (`tables/`)](#4-shield-tables-tables)
5. [Attacks (`attacks/`)](#5-attacks-attacks)
6. [Results (`results/`)](#6-results-results)

## 1. Conventions

Run every program from the repository root with the repository's Python, `.venv/bin/python`.
Each program finds the repository through `case-b/casebpaths.py`.

Programs that write take an output folder; the pipeline gives each one a folder in its run
folder. A program run on its own writes to `<repository>-runs/`, next to the repository, by
default. Run outputs never go inside the repository: the combined proof and the linear models'
episode certificate refuse to write inside the source they check, and the pipeline's bundle,
proof and certificate stages refuse a run folder inside the repository. Only the `record` stage
(into `case-b/certificates/`, not committed) and the `record-results` stage (into
`experiments/`) copy files into the repository.

## 2. Threat model

The sensor-attack setting is declared in the attacker settings file, `attacks/attack-spec.json`
(section `threat_model`). For the whole episode, any set of sensors may be forged (their readings
chosen by the attacker) that leaves at least the model's number of sensors truthful (reporting
the SysML sensor reading): one for the linear models and the tanks, and two for the reactor,
which has three readings. The attacker knows the plant, the sensors, the controller, the shield,
the estimator, the detector and the true state.

## 3. Certificates (`certificate/`)

The pipeline's sensor-attack stages (`clarity/stages/case_b.py`;
[repository README, section 6](../README.md#6-running-the-pipeline-in-stages)) build the
certificates; `pipeline.py --stages certificate,honest,record --model all` builds every
certificate. The SysML decides each model's estimator: a Kalman filter (KF) for affine rate
equations (pendulum, motor, buck), a fixed-gain extended Kalman filter (EKF) otherwise (tanks,
reactor). Every model's detector is a CUSUM (cumulative-sum) test on the estimator's residuals
(README, section 1).

Two terms recur in the table below:
- The **converged start** is the assumed state of the estimator when the episode starts: it runs
  its steady-state gain, and its error is within the design file's initial error bound
  (`case_b.initial_error_bound`; `ASSUMPTIONS.md` 4.9).
- The **drift rule** sets the CUSUM drift of every model: the drift margin (1.1) times a proven
  upper bound on every honest residual score, that is, the score r'S⁻¹r of a residual r when
  every reading is truthful, from the converged start.

| Stage | Models | Program | Output |
|---|---|---|---|
| `controllers` | all | (inline: the stage's code is in `clarity/stages/case_b.py`) | the trained controllers of the `train` stage, named as the certificate programs read them (`--policies MODEL=DIR` gives others) |
| `kf-synthesis` | KF | `clarity/verification/kf_synthesis.py` | the KF, the CUSUM drift (by the drift rule) and the support linear programs of the certified radius: linear programs whose dual solutions are proposed bounds, which the `bundles` stage rechecks in exact arithmetic |
| `bundles` | KF | `tools/repair_kf_shields.py` | the bundles (each model's estimator and detector parameters with their exact error bounds) of the pendulum, motor and buck, from the converged start: the program rechecks every proposed bound exactly and keeps only the bounds that hold ("repair" in the program names means this step) |
| `proof` | KF | `proof/verify_case_b.py` | the combined proof ([README](proof/README.md)) |
| `start-error` | KF | (inline) | `start-error.json` (recorded as `start-error-<model>-<tag>.json`, with the tag `cb1117` of the attacker settings file, `certificates.tag`): the initial error bound of the design file, per SysML state variable |
| `radius` | EKF | `clarity/verification/ekf_radius.py` | `envelope.json`: the certified radius, as one hypothesis (a candidate error bound) per forged reading, the box half-widths R_box = \|A\| R + \|μ\| (the radius carried through the one-hold prediction, plus that prediction's error bound) and the reading delay (each reading arrives one hold late) ([README, section 4](README.md#4-the-ekf-models-coupled-tanks-and-exothermic-reactor)) |
| `certificate` | all | `compose_episode.py`; `tanks_certificate.py`, `reactor_certificate.py` | the episode certificate (`episode-<model>-<tag>/` for the linear models, `<model>-certificate.json` for the tanks and reactor) |
| `honest` | all | `honest_episodes.py`; `tanks_honest.py`, `reactor_honest.py` | honest runs (runs without an attacker) over SysML targets and start states with every controller (evaluation, not certification; the counts are in the design file, `case_b.honest`) |
| `attack-spec` | all, with `--batteries` | `attacks/attack_spec.py` | `attack-spec.json`: the effective attacker settings (the settings file, or `--attack-settings FILE`, with the `--attack-set` overrides), checked against the SysML readings |
| `battery@<run>` | all, with `--batteries` | `attacks/run_attacks.py --part` | one attack run (a test, an upper bound, or a piece of the pendulum threshold sweep: lower bounds over a range of CUSUM thresholds τ), in its own folder ([section 5](#5-attacks-attacks)) |
| `attacks` | all, with `--batteries` | (inline) | every attack run of the model (`batteries.json`: their folders and status lines) |
| `record` | all | (inline) | copies the certificates, radii, initial error bounds and honest-run summaries into `case-b/certificates/` (not committed) |
| (support) | | `episode_*.py`, `onset_closure.py`; `ekf_caseb.py`, `tanks_caseb.py`, `reactor_caseb.py`; `ekf_runtime_proof.py`, `ekf_native_proof.py`, `ekf_native_pins.py`, `tanks_table_check.py`, `reactor_table_check.py`, `reactor_band_check.py`; `test_episode.py` | modules the programs above import or run, not run by a stage directly: the linear models' episode certificate, the tanks' and reactor's episode loops, the EKF certificates' checks, and the episode certificate's tests (run by `compose_episode.py`) |

The EKF certificates rerun every check (the steps are described in
[README, section 2](README.md#2-what-a-certificate-states)):
- the certified radius, rechecked from the `radius` stage's file, with its box half-widths R_box
  and its reading delay, which must equal the SysML's;
- the box rule;
- the recovery induction;
- the table checks (`tanks_table_check.py`, `reactor_table_check.py`);
- the actuator domain, and the table's safety limits, checked against the bounds of the DSTL
  companion (the requirements and limits as temporal-logic formulas, generated from the SysML);
- the reset hold (the first hold, which runs a fixed input from the SysML start state before any
  decision);
- the nuXmv proof of the Python runtime code (`ekf_runtime_proof.py`) and the check of the native
  decision (`ekf_native_proof.py`, against the reviewed text in `ekf_native_pins.py`);
- for the reactor, the band (`reactor_band_check.py`).

They then make evidence runs: episodes with the trained controller, honest and under forged
readings, which are not part of the argument.

The honest runs record each decision's time (`decision_latency` in their summary), after a
throwaway certified system's warm-up decisions (`honest_episodes.py`; `warm_system` and
`warm_steps` in `ekf_caseb.py`); [`ASSUMPTIONS.md`](../ASSUMPTIONS.md) 4.12 says what is timed.

The design inputs come from each model's design file (`sysml-models/uniform/<model>/design.json`):
the KF and EKF design, the CUSUM threshold and drift margin, the initial error bound and the
table settings.

## 4. Shield tables (`tables/`)

These programs construct, offline, the shield tables' recovery regions and recovery rows (the
table rows, per-cell bounds on the input, that keep the end of each hold inside the recovery
region, the set of states from which a proven backup controller keeps the system safe):
- `synth_*.py` synthesize the recovery regions in floating point, with the settings of the
  design file section `recovery`, and write them as
  `clarity/taylor_lookup/inputs/<model>-recovery-region.json`.
- The exact recovery checkers in `clarity/` read those files and accept them
  (`clarity/taylor_lookup/recovery_region.py`).
- `build_recovery_tables.py` (pendulum, motor) and `build_buck_table.py`, `build_tanks_table.py`
  and `build_reactor_table.py` build the recovery rows.

The tables rebuild (`pipeline.py --stages tables --regenerate tables`) runs all of them; the
[repository README, section 7](../README.md#7-the-base-pipeline), gives the build steps and the
programs of each model.

## 5. Attacks (`attacks/`)

The attack runs are the hidden-attack bounds of
[`attacks/ATTACKER-AND-BOUNDS.md`](attacks/ATTACKER-AND-BOUNDS.md). A hidden attack forges
readings without raising the CUSUM alarm; its usage is the largest fraction of a SysML safety
limit that the true state reaches over a hold. The runs give, for each model and set of forged
readings, an upper bound on the usage of a hidden attack (a proof that no hidden attack exceeds
it), the tests of the programs that compute it, and for the rotary pendulum the lower bounds of
the threshold sweep (the usage of the worst attack a search finds, replayed on the runtime).
Their assumptions are [`attacks/BOUNDS-ASSUMPTIONS.md`](attacks/BOUNDS-ASSUMPTIONS.md).

An upper bound is a forward reachability analysis over a grid of cells: from the start cells, each
cell's possible next states are added until the **reached set** of cells **closes** (no new cell
appears), and a **coverage test** checks that the states of sampled and searched attacks lie in
reached cells. For the tanks and reactor, the closure uses each forged reading's **box radius**
(its R_box); when reached cells lie outside the window-start cells of the radius proof
([README, section 4](README.md#4-the-ekf-models-coupled-tanks-and-exothermic-reactor)), the
**joint search** recomputes the radius over the reached cells and reruns the closure. The runner,
`run_attacks.py`, runs the attack runs one at a time:

```sh
run_attacks.py --model M --list [--batteries B]                     # the runs: name, CPUs, the runs each reads
run_attacks.py --model M --part RUN --output DIR [--spec FILE] --certificates DIR \
    [--bundles DIR] [--controllers DIR] [--need RUN=DIR ...]          # one run
```

- `--spec` is the attacker settings file (default `attacks/attack-spec.json`; in a pipeline run,
  the effective settings its `attack-spec` stage wrote). Every setting of the runs is in its
  sections `bounds` and `sweeps.pendulum_tau`: cell sizes, test counts, the off-target test
  starts (start states away from the target, for the tests), the buck's start claims (the starts a
  buck bound covers: the default start or every SysML start), the joint-search rounds, `eh_certificate` (motor and pendulum)
  and `true_cell` (reactor). The forged sets, the starts, each forged reading's box radius and
  R(τ) (the certified radius for the threshold τ) are computed, not set.
- `--certificates` is the certificate stage's folder, `--bundles` the linear models' bundles and
  `--controllers` the controllers' folder. The linear models' controllers come from
  `CLARITY_<MODEL>_POLICIES`, the tanks and reactor radius file from `CLARITY_RADIUS_FILE`, and
  the run's seed from `CLARITY_CONTROLLER_SEED`.
- `--need RUN=DIR` gives the folders of the runs this run reads, in order.
- `--batteries`: `all` (the bounds and their tests, every model) and, named, `tau-sweep` (the
  rotary pendulum's lower bounds over τ), e.g. `all,tau-sweep`. The pipeline runs no attack
  unless its own `--batteries` names some.

| Run | Programs | Passes when |
|---|---|---|
| `<model>-check` (pendulum, motor, buck) | `linear_twin.py check`, for the certified system and for the KF without the shield (`kf-none`); for the buck also `hidden_attack.py check` | the programs' copies of the runtime loop give the runtime's executed inputs exactly |
| `<model>-bound-<set>` (motor, pendulum) | `shield_bound.py` `error`, `contain` and `table` tests, then `closure` (with `SB_SOUND=1`) | every test passes, the reached set closes and its coverage test finds no state outside it |
| `buck-bound-<set>-<starts>` | `invariant_bound.py closure` (`--kernel sound`) for each start claim | the reached set closes and its coverage test finds no state outside it |
| `<model>.radius`, `<model>-tests` (tanks, reactor) | `tanks_radius.py check`; `tanks_bound.py` or `reactor_bound.py` `flow` and `shield` | every forged reading's radius windows close; the tests find no violation |
| `<model>-bound-<F>` (tanks, reactor) | the closure with forged reading F's box radius, then `tanks_radius.py cover`; while cells are uncovered, the joint search (`tanks_radius.py search` over the reached cells, the closure again) until the box radius stops growing | the reached set closes and the radius proof covers every reached cell |
| `pendulum-tau.radius`, `pendulum-tau-<τ>-<kf-none\|certified>`, `pendulum-tau-sweep` | `results/tau_sweep_radius.py` (R(τ)); `linear_twin.py search` over every forged set and start; the collection | (lower bounds: the largest usage the searches found, replayed on the runtime) |

Support modules, imported by the programs above and not run alone: `protection_experiment.py`, `attack_program.py`, `linear_search.py`,
`optimal_attack.py`, `reach_bound.py`, `shield_sound.py` and `table_query.py`.

A run with another threshold τ (the threshold sweep, `--tau`) builds its runtime from a bundle that
carries τ (`protection_experiment.tau_bundle`), because the runtime's constants are fixed when it
is built ([`clarity/native_step/README.md`](../clarity/native_step/README.md#generated-from-the-records)).

Each run writes `DIR/<run>/result.json` (passed; the bound, the tests' counts, or the reason it is
not established) and each program's JSON lines, log and time file beside it; `DIR/status.log`
lists the program runs and ends with `ALL-DONE`. A failed test or a bound that is not established
is a result, not an error: the run finishes and the results document reports it. A bound of 1 or
more is proven but does not show safety; the document marks it. In the pipeline, each run is its
own stage (`battery@<run>`), so a job scheduler can place each on free cores
(`pipeline.py --list-batteries --batteries all --model M --output DIR` lists them), and the
`attacks` stage collects them.

A pipeline run with attacks (`--batteries`) records them in `experiments/attack_runs/` (the
`record-results` stage), keeping each run's `result.json`, its time files and the sweep's radii;
the programs' line logs and the reached cells stay in the run folder (the repository's storage
policy, [`AGENTS.md`](../AGENTS.md)). A run without attacks leaves `experiments/attack_runs/` as
it is.

## 6. Results (`results/`)

| Program | What it does |
|---|---|
| `results_payload.py --stages FILE [--attacks DIR] --output DIR` | The `results` stage: the results document (`README.md`) and `results.json`, from the run's stage folders (`--stages`), its attack runs (when it has them) and the lines of code; `record-results` copies it into `experiments/results_payload/` |
| `cert_loc.py` | Counts the lines of code of the certification method: the project files that its programs import, directly or indirectly, except the infrastructure shared with the base pipeline (the results stage writes this list of files and the counts by role into the results folder) |
| `tau_sweep_radius.py` | The rotary pendulum threshold sweep's box radius R(τ) for each threshold τ (the run `pendulum-tau.radius`) |
