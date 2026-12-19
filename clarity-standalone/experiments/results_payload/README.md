# CLARITY experimental results

Built 2026-11-28 17:12 by `case-b/results/results_payload.py` from one pipeline run's stage folders (listed in `results.json`). Do not edit it by hand; rerun the results stage instead. The machine-readable form of every number below is `results.json` in this folder.

## Contents

1. [Terms](#1-terms)
2. [Summary](#2-summary)
3. [Base pipeline (no attacker)](#3-base-pipeline-no-attacker)
4. [Sensor-attack certificates](#4-sensor-attack-certificates)
5. [Lines of code](#5-lines-of-code)
6. [Data files and how to rebuild them](#6-data-files-and-how-to-rebuild-them)

## 1. Terms

Terms not listed here are defined in the [glossary](../../GLOSSARY.md).

- **Models.** The five continuous models: the rotary inverted pendulum, the DC motor (speed control), the buck converter (a DC-DC power converter), the coupled tanks (two water tanks in series) and the exothermic reactor (a continuous stirred-tank reactor, CSTR). Their SysML models are in `sysml-models/uniform/`.
- **Decision and hold.** At each decision the controller proposes an input (a voltage, a duty cycle, a pump voltage or a coolant temperature). The input is then held constant for one control period: the hold.
- **Shield.** The first-order Taylor table shield. Before each hold it checks the proposed input against precomputed tables: an input is admitted only if the predicted state, with a bound on the prediction error, stays inside every SysML safety limit for the whole hold and ends inside a region from which a proven backup controller keeps the system safe.
- **Override and refusal.** The shield overrides a proposal by replacing it with the nearest admitted input. If no input is admitted, it refuses: the episode ends, in a safe state.
- **Unsafe.** The true state leaves a SysML safety limit during a hold. *Use of the limit* is the largest fraction of the nearest safety limit reached; a value above 1 is unsafe.
- **KF and EKF.** The state estimators, which infer the plant state from the sensor readings: a Kalman filter for the linear models (rotary pendulum, DC motor, buck converter) and a fixed-gain extended Kalman filter for the coupled tanks and the reactor. A residual is the difference between a reading and the estimator's prediction of it.
- **CUSUM detector.** A cumulative-sum test on the estimator's residuals. At each decision it adds the residual score minus a drift *b* and keeps the sum at zero or above; it raises an alarm when the sum exceeds the threshold τ. An alarm ends the episode safely.
- **Episode outcomes.** *Completed*: the SysML completion condition was reached. *Time limit*: the episode reached its deadline. *Alarm*, *refusal* and *unsafe*: see above.
- **Sensor-attack setting (Case B in the code).** For the whole episode, every sensor but one may be forged; the reactor has three readings, a concentration and two temperatures, and there every set of sensors that leaves 2 truthful may be forged (`case-b/attacks/attack-spec.json`). A forged sensor reports values chosen by the attacker; a truthful sensor reports the SysML sensor reading. The attacker knows the plant, sensors, controller, shield, estimator, detector and true state.
- **Certified system.** The estimator, the CUSUM detector (τ = 1e-09, from the certified bundles) and the shield applied to the whole box "estimate ± certified radius", where the certified radius is a proven bound on the estimation error. Its certificate, a machine-checked proof, shows that every hold is safe, or an alarm or a refusal ends the episode, which is also safe.
- **Training shield.** The shield the controller was trained with, applied to the reported readings, with no estimator or detector.
- **Honest run.** A run of a certified system with no attacker (evaluation, not part of certification).
- **Training seeds and ±.** Each continuous model was trained with 10 random seeds (45, 46, 47, 48, 49, 50, 51, 52, 53, 54). ± is a 95% t-interval over them.

## 2. Summary

- **Base pipeline:** successful final-evaluation episodes per model, over 10 seeds: Rotary inverted pendulum 1000/1000, DC motor 1000/1000, Exothermic reactor (CSTR) 1000/1000, Coupled tanks 1000/1000, Buck converter 1000/1000. Unsafe steps: Rotary inverted pendulum 0, DC motor 0, Exothermic reactor (CSTR) 0, Coupled tanks 0, Buck converter 0.
- **Honest runs (the certified systems with no attacker):** Rotary inverted pendulum 2460 of 2460 completed, 0 alarms, 0 refusals, 0 unsafe; DC motor 2460 of 2460 completed, 0 alarms, 0 refusals, 0 unsafe; Buck converter 2460 of 2460 completed, 0 alarms, 0 refusals, 0 unsafe; Coupled tanks 250 of 250 completed, 0 alarms, 0 refusals, 0 unsafe; Exothermic reactor (CSTR) 95 of 250 completed, 155 reached the time limit, 0 alarms, 0 refusals, 0 unsafe.

## 3. Base pipeline (no attacker)

Tables 2-4 follow the layout of the ASE 2026 paper: 10 training seeds per continuous model, from the run's paper-tables stage (`tools/paper_tables.py` over the train and evaluate stages). The reactor model has two independent temperature sensors; its runs use both.

### Table 2: automation

| Model | SysML lines | Extracted nuXmv lines | Ratio |
|---|---|---|---|
| Rotary inverted pendulum | 557 | 328 | 59% |
| DC motor | 349 | 217 | 62% |
| Exothermic reactor (CSTR) | 422 | 273 | 65% |
| Coupled tanks | 539 | 279 | 52% |
| Buck converter | 524 | 264 | 50% |

Shared infrastructure (parser, extraction, simulator, environments): 8135 lines (files listed in tables.json).

### Table 3: end-to-end results

| Model | Requirements verified | Successful episodes | Unsafe steps | Average steps | Shield override (%) | Shield check mean (µs) | Shield check 99th percentile (µs) |
|---|---|---|---|---|---|---|---|
| Rotary inverted pendulum | 7/7 | 1000/1000 | 0 | 115.4 ± 2.3 | 0.05 ± 0.02 | 30.1 ± 0.3 | 38.5 ± 1.0 |
| DC motor | 4/4 | 1000/1000 | 0 | 2885.7 ± 27.8 | 8.08 ± 0.75 | 9.0 ± 0.2 | 45.1 ± 5.9 |
| Exothermic reactor (CSTR) | 11/11 | 1000/1000 | 0 | 900.1 ± 32.7 | 84.80 ± 4.28 | 48.5 ± 1.3 | 55.4 ± 1.5 |
| Coupled tanks | 7/7 | 1000/1000 | 0 | 269.0 ± 3.7 | 0.00 ± 0.00 | 25.0 ± 0.3 | 31.5 ± 0.5 |
| Buck converter | 10/10 | 1000/1000 | 0 | 32.5 ± 2.0 | 0.00 ± 0.00 | 14.4 ± 0.5 | 21.8 ± 0.7 |

### Table 4: pipeline cost

| Model | Extraction (s) | Verification (s) | Training (min) | Total (min) | Peak memory (MB) |
|---|---|---|---|---|---|
| Rotary inverted pendulum | 0.08 ± 0.00 | 24.57 ± 0.00 | 4.69 ± 0.96 | 5.35 ± 0.96 | 686.7 ± 0.0 |
| DC motor | 0.08 ± 0.00 | 0.13 ± 0.00 | 17.88 ± 0.60 | 19.14 ± 0.63 | 636.0 ± 0.0 |
| Exothermic reactor (CSTR) | 0.08 ± 0.00 | 20.16 ± 0.00 | 11.18 ± 0.37 | 12.23 ± 0.38 | 787.1 ± 0.0 |
| Coupled tanks | 0.07 ± 0.00 | 0.54 ± 0.00 | 5.38 ± 0.42 | 5.64 ± 0.42 | 647.2 ± 0.0 |
| Buck converter | 0.07 ± 0.00 | 1.49 ± 0.00 | 4.27 ± 0.13 | 4.46 ± 0.13 | 565.0 ± 0.0 |

#### Training stages

| Model | Pretraining data (s) | Behavior cloning (s) | PPO rollouts (s) | PPO updates (s) | Checkpoint evaluations (s) | Final evaluation (s) |
|---|---|---|---|---|---|---|
| Rotary inverted pendulum | 53.0 ± 0.0 | 29.7 ± 0.1 | 83.7 ± 24.8 | 1.9 ± 0.5 | 112.9 ± 32.3 | 4.5 ± 0.1 |
| DC motor | 74.1 ± 0.0 | 38.8 ± 0.6 | 399.6 ± 18.1 | 8.6 ± 0.4 | 551.8 ± 18.7 | 65.3 ± 2.4 |
| Exothermic reactor (CSTR) | 45.0 ± 0.0 | 70.6 ± 0.9 | 200.8 ± 8.3 | 23.8 ± 1.3 | 330.6 ± 12.0 | 34.0 ± 1.3 |
| Coupled tanks | 12.9 ± 0.0 | 18.7 ± 0.2 | 54.7 ± 2.3 | 1.2 ± 0.0 | 235.3 ± 24.1 | 7.8 ± 0.1 |
| Buck converter | 14.7 ± 0.0 | 18.1 ± 0.5 | 81.7 ± 2.2 | 1.9 ± 0.1 | 140.0 ± 5.5 | 0.9 ± 0.1 |

### Notes

- Stage times and peak RSS are from each stage's own process (clarity.timing); the verification and pretraining data are counted in every seed of their model.
- Shield check latency: each selected controller re-evaluated by the evaluate stage (100 episodes, one process, other jobs may share the machine); the time of the shield check at each decision.
- Successful episodes are over 10 seeds x 100 final-evaluation episodes. Average steps are over the successful episodes. Shield override = overridden decisions / all final-evaluation decisions. Peak memory is the resident set size.
- Training (min) = pretraining (data + behavior cloning) + PPO collection + PPO updates + checkpoint evaluations; total (min) = the stages of one seed (verification, pretraining data, pretraining, training with selection and final evaluation).


The shield tables are built by the tables stage (`clarity/taylor_lookup/payload/`) before training; Table 4 excludes their construction.

## 4. Sensor-attack certificates

### 4.1 Certificate construction cost

The linear models (Rotary inverted pendulum, DC motor, Buck converter) share 2 stages: the estimator bundles and the combined proof. Each then has its own stages: the KF synthesis, the initial error bound and the episode certificate (`case-b/certificate/compose_episode.py`), which composes the shared proof with that model's bundle, shield table and initial error bound. The coupled-tanks and reactor certificates are separate: the radius stage, then the certificate. Times are the wall-clock times of the run's stages (each stage timed in its own process, `clarity/timing.py`).

| Stage | Covers | What it does | Wall time (s) | Peak memory (MB) |
|---|---|---|---|---|
| shared/bundles | Rotary inverted pendulum, DC motor, Buck converter | the bundles of the linear models: the KF and CUSUM settings with their exact error bounds | 199.49 | 431.7 |
| shared/proof | Rotary inverted pendulum, DC motor, Buck converter | the combined proof of the linear models: exact bounds and nuXmv proofs of the runtime code | 320.19 | 450.1 |
| pendulum/kf-synthesis | Rotary inverted pendulum | the KF, its CUSUM drift (1.1 times a proven bound on the residual score without an attacker) and proposed bounds on its estimation error, which the bundles stage checks exactly | 506.58 | 1303.3 |
| pendulum/start-error | Rotary inverted pendulum | the bound on the estimator's initial error, one per SysML state (design file) | 0.12 | 49.7 |
| pendulum/certificate | Rotary inverted pendulum | the sensor-attack certificate: every hold is safe, or an alarm or a refusal ends the episode | 264.18 | 327.3 |
| motor/kf-synthesis | DC motor | the KF, its CUSUM drift (1.1 times a proven bound on the residual score without an attacker) and proposed bounds on its estimation error, which the bundles stage checks exactly | 1194.45 | 1851.1 |
| motor/start-error | DC motor | the bound on the estimator's initial error, one per SysML state (design file) | 0.11 | 48.5 |
| motor/certificate | DC motor | the sensor-attack certificate: every hold is safe, or an alarm or a refusal ends the episode | 604.24 | 418.8 |
| buck/kf-synthesis | Buck converter | the KF, its CUSUM drift (1.1 times a proven bound on the residual score without an attacker) and proposed bounds on its estimation error, which the bundles stage checks exactly | 11.96 | 2051.5 |
| buck/start-error | Buck converter | the bound on the estimator's initial error, one per SysML state (design file) | 0.13 | 49.1 |
| buck/certificate | Buck converter | the sensor-attack certificate: every hold is safe, or an alarm or a refusal ends the episode | 9.23 | 274.0 |
| tanks/radius | Coupled tanks | the EKF's CUSUM drift (1.1 times a proven bound on the residual score without an attacker) and its certified radius, one bound per forgeable reading, each checked in exact arithmetic | 249.72 | 755.3 |
| tanks/certificate | Coupled tanks | the sensor-attack certificate: every hold is safe, or an alarm or a refusal ends the episode | 55.64 | 564.9 |
| reactor/radius | Exothermic reactor (CSTR) | the EKF's CUSUM drift (1.1 times a proven bound on the residual score without an attacker) and its certified radius, one bound per forgeable reading, each checked in exact arithmetic | 215.66 | 205.0 |
| reactor/certificate | Exothermic reactor (CSTR) | the sensor-attack certificate: every hold is safe, or an alarm or a refusal ends the episode | 54.1 | 633.5 |

The shared stages take 519.7 s and run once for the linear models together.

| Model | Own certificate stages (s) | Including the shared stages (s) | Peak memory (MB) |
|---|---|---|---|
| Rotary inverted pendulum | 770.9 | 1290.6 | 1303.3 |
| DC motor | 1798.8 | 2318.5 | 1851.1 |
| Buck converter | 21.3 | 541.0 | 2051.5 |
| Coupled tanks | 305.4 | 305.4 | 755.3 |
| Exothermic reactor (CSTR) | 269.8 | 269.8 | 633.5 |

### 4.2 Honest runs of the certified systems

The certified system with no attacker, from the SysML default start and random SysML starts.

- Rotary inverted pendulum: 41 SysML targets × 6 starts for each of 10 controllers; DC motor: 41 SysML targets × 6 starts for each of 10 controllers; Buck converter: the fixed SysML target × 246 starts for each of 10 controllers.
- Coupled tanks: the SysML model fixes the target; 10 controllers × 25 starts.
- Exothermic reactor: the SysML model fixes the start and gives a range of targets; 10 controllers × 25 targets (the low end of the target range and random targets in it).

| Model | Episodes | Completed | Time limit | Alarms | Refusals | Unsafe holds | Decisions | Shield overrides | Largest CUSUM sum | Wall time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Rotary inverted pendulum | 2460 | 2460 | 0 | 0 | 0 | 0 | 299050 | 3968 | 0.0 | 91.4 |
| DC motor | 2460 | 2460 | 0 | 0 | 0 | 0 | 3961262 | 686460 | 0.0 | 741.4 |
| Buck converter | 2460 | 2460 | 0 | 0 | 0 | 0 | 28145 | 0 | 0.0 | 15.77 |
| Coupled tanks | 250 | 250 | 0 | 0 | 0 | 0 | 66600 | 0 | 0.0 | 25.97 |
| Exothermic reactor (CSTR) | 250 | 95 | 155 | 0 | 0 | 0 | 368544 | 360765 | 0.0 | 68.17 |

## 5. Lines of code

Base pipeline: section 3, Table 2 (SysML lines per model, extracted nuXmv lines and the shared infrastructure).

Certification method: the import closure of the certificate chain's programs, this project's own files only, minus the base pipeline's shared infrastructure, grouped by role. Files in the closure that are not part of the method are counted separately.

| Part | Lines | Code lines | Files |
|---|---|---|---|
| Combined sensor-attack proof (case-b/proof: verify_case_b.py and its obligations) | 3901 | 3493 | 26 |
| KF/EKF and CUSUM runtime, error envelopes, bundle repair, certificate composition | 8915 | 7736 | 55 |
| Table shield (Taylor table and recovery) | 3549 | 2991 | 23 |
| Coupled-tanks EKF certificate | 609 | 525 | 4 |
| Exothermic-reactor EKF certificate | 808 | 675 | 5 |
| excluded: imported, but not the certification method | 3323 | 2889 | 22 |

Certification method total: 17782 lines. Per-file counts: `case-b-loc-by-role.json`, `case-b-loc-closure.json`.



## 6. Data files and how to rebuild them

| Data | Where | Built by |
|---|---|---|
| Base pipeline tables, per-seed data and selected controllers | the paper-tables stage (copied here as `base-*`) | `tools/paper_tables.py` |
| Certificates, starting errors, radii, honest-run summaries and stage timings | the sensor-attack stages (`<model>/certificate`, `start-error`, `radius`, `honest`; `<folder>.time`) | `pipeline.py --stages certificate,honest` |
| Lines of code | `case-b-loc-*.json` here | `case-b/results/cert_loc.py` |
| This document and `results.json` | the results stage; record-results copies it into `experiments/results_payload/` | `pipeline.py --stages results,record-results` |

Every stage folder read is listed in `results.json` (`stages`).

