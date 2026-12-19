# Sensor-attack certificates

This folder builds and checks the certificates of the sensor-attack setting, which the code and
folder names call **Case B**. In that setting an attacker may **forge** (choose the values of) the
readings of any set of sensors for a whole **episode** (one run from a start state toward a
target), as long as one sensor stays **truthful** (two for the exothermic reactor), and knows the
whole system, including its true state. A **certificate** is a machine-checked record that, in
this setting, every **hold** (the control period over which the controller's input is held
constant) of an episode is safe, or an **alarm** of the attack detector or a **refusal** of the
shield (no input admitted) ends the episode in a safe state. Terms are defined where they first
appear; the [glossary](../GLOSSARY.md) collects them.

| Path | Contents |
|---|---|
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Every program the pipeline's stages run from this folder: what it does, how to run it and what it writes |
| [`casebpaths.py`](casebpaths.py) | The repository paths that every program here imports |
| [`certificate/`](certificate/) | The certificate programs of the linear models (the rotary inverted pendulum, the DC motor and the buck converter) and of the coupled tanks and reactor, the tanks' and reactor's episode loops (the protected loop each certificate covers), and the programs of the honest runs (runs without an attacker) |
| `certificates/` | The certificates of record (the copies the `record` stage keeps), with their certified radii, initial error bounds and honest-run summaries (generated, not committed) |
| [`proof/`](proof/) | The combined proof: the one proof behind the linear models' certificates ([README](proof/README.md)) |
| [`tables/`](tables/) | Offline construction of the shield's recovery regions (sets of states from which a proven backup controller keeps the system safe) and recovery rows (the table rows that keep each hold's end inside them) |
| [`attacks/`](attacks/) | The attacker settings file (`attack-spec.json`), the hidden-attack bound programs (bounds on how close an attack that raises no alarm can bring the state to a safety limit) and the runner of the optional attack runs ([bounds](attacks/ATTACKER-AND-BOUNDS.md), [assumptions](attacks/BOUNDS-ASSUMPTIONS.md)) |
| [`results/`](results/) | The results-document builder, the lines-of-code count and the rotary pendulum threshold sweep's radius program (`tau_sweep_radius.py`) |

## Contents

1. [The certified systems](#1-the-certified-systems)
2. [What a certificate states](#2-what-a-certificate-states)
3. [Running](#3-running)
4. [The EKF models: coupled tanks and exothermic reactor](#4-the-ekf-models-coupled-tanks-and-exothermic-reactor)

## 1. The certified systems

Each continuous model gets a **certified system** of three parts:
- a **state estimator**, which infers the state from the readings: a Kalman filter (**KF**) with a
  constant gain for the three **linear models** (the rotary inverted pendulum, the DC motor and the
  buck converter, whose dynamics are linear in the state and the input), and a fixed-gain extended
  Kalman filter (**EKF**, the Kalman filter for nonlinear dynamics, here with a constant gain) for
  the coupled tanks and the exothermic reactor;
- a **CUSUM detector**, a cumulative-sum test on the **residuals** (the differences between the
  readings and the estimator's predictions of them): at each **decision** (each time the controller
  reads the readings and proposes an input) it adds the residual's
  **score** (the squared residual weighted by the inverse of its covariance) minus a **drift** b,
  keeps the sum at zero or above, and raises an **alarm** when the sum exceeds the **threshold** τ;
  an alarm ends the episode in a safe state;
- the **shield** (the run-time check between the controller and the plant, a lookup in
  precomputed **shield tables**; [repository README, section 1](../README.md#1-how-it-works)),
  applied to the whole **box** "estimate ± **certified radius**", where the certified radius is a
  proven bound on the estimation error until an alarm. An input the shield admits is therefore
  safe for every state in the box, the true state included. If it admits no input, it
  **refuses**, and the episode ends in a safe state.

| Model | Estimator | Detector | Shield |
|---|---|---|---|
| Rotary inverted pendulum | KF | CUSUM, τ = 10⁻⁹ | the shield applied to the box |
| DC motor | KF | CUSUM, τ = 10⁻⁹ | as above |
| Buck converter | KF | CUSUM, τ = 10⁻⁹ | as above |
| Coupled tanks | fixed-gain EKF | CUSUM, τ = 10⁻⁹ | as above, box centred at the estimator's prediction (section 4) |
| Exothermic reactor | fixed-gain EKF on three readings | CUSUM, τ = 10⁻⁹ | as above, and restricted by the reaction-invariant band (section 4) |

Each model's estimator and detector settings are in its **design file**,
`sysml-models/uniform/<model>/design.json`, which holds the choices that are not facts about the
system: the sections `kf` and `cusum` for the KF models, and `case_b.ekf` and `case_b.cusum` for
the EKF models. Every design file's section `case_b` also holds the initial error bound
(`case_b.initial_error_bound`, section 2) and the honest-run counts (`case_b.honest`).

## 2. What a certificate states

In the sensor-attack setting, every hold is safe, or an alarm or a refusal ends the episode,
which is also safe. The certificate bounds the estimation error by the certified radius, so the
true state stays inside the box the shield checks until an alarm.

Every decision of a certified system runs by default as native C++ code generated from the
certified records (`clarity/native_step/`); the Python runtimes are the reference
(`CLARITY_NATIVE_STEP=0` selects them). The proofs below cover both.

**Linear models.** One **combined proof** ([`proof/verify_case_b.py`](proof/verify_case_b.py);
[README](proof/README.md)) covers the three linear models. It checks the runtime source code
itself:
- it rebuilds the numerical bounds in exact arithmetic;
- it proves the protocol and control-flow properties with nuXmv (a symbolic model checker);
- it checks the native decision code (`proof/case_b_proof/native_application.py`): the C++ step is
  pinned token by token to reviewed text, the generated dispatch gate (the state machine that
  authorizes each plant step) is checked against the protocol rules `kf_protocol.rules`, the generated actuator against the SysML actuator program,
  the generator's derivation of the constants on its syntax tree, and the order of the native
  calls with nuXmv ([`clarity/native_step/README.md`](../clarity/native_step/README.md#proof-coverage));
- it records the hashes of the source it checked.

Each model's **episode certificate** (`certificate/compose_episode.py`), the certificate for a
whole episode, combines the proof with the model's **bundle** (its estimator and detector
parameters with their exact error bounds), its shield table and its **initial error bound**: the
assumed bound on the estimator's error at the start of the episode, given in the design file
(`case_b.initial_error_bound`; [`ASSUMPTIONS.md`](../ASSUMPTIONS.md) 4.9).

**Nonlinear models.** The coupled tanks and the exothermic reactor have rate equations that are
not affine, so they get a fixed-gain EKF in place of the KF (section 4). Their certificates
(`certificate/tanks_certificate.py`, `certificate/reactor_certificate.py`) check these steps in
turn:
- the certified radius, and the box built from it: its half-widths R_box and the reading delay
  it assumes (each reading arrives one hold late; section 4);
- the **box rule**: the shield checks the whole box, not one point, by evaluating every table
  **row** (a bound on the input, affine in the state for the tanks and bilinear for the reactor)
  of every cell the box touches at the corners of the box's part in that cell
  ([`clarity/taylor_lookup/README.md`](../clarity/taylor_lookup/README.md#how-it-decides));
- the **recovery induction**: the admitted input keeps the true state ending every hold inside
  the **recovery region**, the set of states from which a proven backup controller keeps the
  system safe (for the reactor, the recovery pieces of every touched cell that meets the band,
  the true state's cell among them);
- the shield table: its inputs are exact enclosures, and its stored rows imply every
  first-order Taylor safety constraint, including the native evaluator's rounding;
- the **actuator domain**: the admitted input lies within the actuator's range;
- the **reset hold**: the first hold, before any decision, runs a fixed initial input from the
  SysML start state (zero pump voltage for the tanks, the initial coolant for the reactor), and
  the table admits that input there;
- the runtime code: the nuXmv proof of the Python runtime (`certificate/ekf_runtime_proof.py`, on
  `clarity/verification/ekf_runtime.py`), and the check of the native decision
  (`certificate/ekf_native_proof.py`): its C++ decision code must equal, token by token, the
  reviewed text in `certificate/ekf_native_pins.py`, its constants must be derived with outward
  rounding, and its control flow is model-checked;
- for the reactor, the band (section 4; `certificate/reactor_band_check.py`): the reaction
  invariant's identity, the observers' hold enclosure, the temperature readings' error bounds
  re-read from the SysML sensor step, that every forged set leaves a temperature reading
  truthful, and the cell rule. The reactor's theorem covers every **calibration offset** (a
  temperature sensor's fixed error for an episode) within the SysML ranges; its evidence runs put
  the sensors at the corners of those ranges.

## 3. Running

The pipeline's `case-b` group builds the certificates and runs the **honest runs** (runs of the
certified systems without an attacker), after the training stages they need
([repository README, sections 4 and 6](../README.md#4-quick-start)). For example, from the
repository root:

```sh
.venv/bin/python pipeline.py --stages case-b --model all --seeds 45,46,47,48,49,50,51,52,53,54 --output ../runs
.venv/bin/python pipeline.py --stages certificate,honest,record --model tanks --output ../runs   # one model, seed 45
```

The `record` stage copies the certificates of record into `certificates/`. The attack runs (the
hidden-attack bounds) run only when requested with `--batteries`
([repository README, section 9](../README.md#9-attack-experiments-optional)).

## 4. The EKF models: coupled tanks and exothermic reactor

**Estimator.** `clarity/verification/ekf_model.py` builds the EKF from the SysML:
- The prediction applies a fixed number of first-order (Euler) steps, the **prediction
  pieces** (`case_b.ekf.prediction_pieces`), of the SysML rate equations under the held input.
- Each reading is the SysML `quantize(state, step)`, off by at most half a step, or, for the
  reactor's temperatures, a calibration-offset reading `quantize(T + a + c (T − 273.15 K), step)`:
  each temperature sensor (a Pt100 platinum resistance thermometer) has an offset a and a slope
  c, fixed for the episode within the SysML `#ScenarioConstraint` (|a| ≤ 0.15 K, |c| ≤ 0.002:
  the class A tolerance ±(0.15 + 0.002|t|) °C of the IEC 60751 standard), and reports to 0.06 K.
- The gain is fixed: the steady-state Kalman gain (from the discrete algebraic Riccati
  equation) of the prediction map linearized at one operating point. That point is the steady
  state, and the input that holds it, at which the tracked quantity sits at the middle of the
  SysML target range (`case_b.ekf.linearization: "target-midpoint"`).

**Reading delay.** The tanks and the reactor read their sensors in the SysML execution order,
which delivers each reading one hold late (the **reading delay**,
[`ASSUMPTIONS.md`](../ASSUMPTIONS.md) 4.11): the readings at decision k measure the state
at decision k − 1. The estimate x̂_{k−1} computed at decision k is therefore of that earlier state,
and the shield's box at decision k is centred at the estimator's prediction Φ(x̂_{k−1}, u_{k−1}),
that estimate carried over the executed hold with its input u_{k−1} (Φ is the runtime predictor,
the prediction pieces). Its half-widths R_box are given below.

**Drift.** The CUSUM drift follows the same rule as for every model: 1.1 times a proven bound
on every **honest residual score** (the score r'S⁻¹r of a residual r when every reading is
truthful, S its covariance). The bound is proven from the **converged start**: the estimator
starts with its steady-state gain and an error of at most the initial error bound
([`ASSUMPTIONS.md`](../ASSUMPTIONS.md) 4.9). The design file gives the noise settings and the
threshold (`case_b.cusum.threshold`).

**Reactor readings.** The reactor has three readings: the concentration and two independent
temperature sensors. The sensor-attack setting keeps two of the three truthful. The second
temperature sensor is there because, with one, a forged temperature reading would leave the
temperature visible only through the coarse concentration analyzer.

**Reactor band.** The reactor's balances share one reaction-rate term, so z = T + λC, with
λ = −ΔH/(ρCp) read exactly from the SysML, has no reaction term (the **reaction invariant** of a
stirred tank, Dochain, Perrier and Ydstie 1992). One observer per temperature reading carries a
guaranteed interval of z over every hold, from that reading's SysML error bound and Picard
enclosures (guaranteed bounds of the state over the hold, `clarity/cstr/invariant_band.py`). At
least one temperature reading is truthful, so the hull of the observers' intervals, the
**band**, holds the true z. At each decision the runtime updates the band in a fixed order: it
**observes** (each observer bounds z from its reading, which measures the state one hold
earlier), **advances** the intervals over the executed hold, and then **cuts**: the shield takes
the recovery pieces only over the box's cells that meet the band. The box's corners that pair a
high concentration with a high temperature, which the true state cannot occupy, then no longer
restrict the coolant. `certificate/reactor_band_check.py` checks the invariant, the hold
enclosure, the reading bounds, the threat model and the cell rule, and rechecks every decision of
the certificate's evidence runs, with the sensors at the corners of their offset ranges.

**Certified radius.** `clarity/verification/ekf_radius.py` (the `radius` stage) computes, for
each reading the attacker may forge, a bound rE on |x − x̂| (componentwise) for every estimate,
where x is the true state the estimate x̂ is of. One hold gives the error recursion

    e⁻ = A e + μ,    r = y − H Φ(x̂),    e⁺ = e⁻ − K r,

where:
- e = x − x̂ is the estimation error, e⁻ the error of the prediction over the hold and e⁺ the
  error after the correction;
- y are the readings, H the map from the state to the readings and K the fixed gain;
- A is an interval matrix enclosing the mean-value slopes (Jacobians) of the prediction pieces;
- μ encloses the difference between the true flow (the plant's exact state change over the
  hold) and Φ, plus the runtime rounding.

Every enclosure is computed in interval arithmetic. A truthful reading's residual is the error
plus a quantization error within half a step (for a calibration-offset reading, plus one offset
shared by a window's readings); a forged reading's residual is arbitrary. At every decision
without an alarm, the CUSUM bounds the residual's score by b + τ (the sum is at least 0 before
the decision and at most τ after it).

The bound rE is proven by induction over decisions, with windows of W holds, for each window
length W in the design file (`case_b.ekf.radius_windows`). The candidate value of rE for each
forged reading is called its **hypothesis**.

1. The first decisions: the window starts from the SysML start, with the starting error within
   the initial error bound (an input, the same for every model; `ASSUMPTIONS.md` 4.9).
2. Any later decision k is the end of a window of W holds starting at decision k − W. By the
   induction hypothesis, every error before k is within rE. The window's start lies in a cell
   (of the shield table's grid) that meets the recovery region, because every hold ends inside
   that region (the certificate's recovery induction, section 2).
3. A linear program bounds e at the window's end. Its constraints are the window equations,
   supporting planes of the CUSUM ellipsoid (the residuals whose score is at most b + τ), and
   the boxes of the residuals, the quantization errors and the earlier errors. Each value is
   confirmed in exact rational arithmetic by weak duality: a feasible solution of the dual
   linear program bounds the optimum. The window closes when the bound is within rE.

So the error is within rE at every decision, for episodes of any length: each window uses the
hypothesis on the decisions before it, not a bound on the episode's length. The hypotheses come
from a search that starts at each reading's SysML precision. The certified radius R is the
componentwise largest hypothesis. The true state at decision k differs from the box centre
Φ(x̂_{k−1}, u_{k−1}) by A e + μ, so the box's half-widths are R_box = |A| R + |μ|, taken over every
window-start cell and the start and rounded outward (`box_radius` in `ekf_radius.py`). The radius
stage's file, `envelope.json`, stores R, R_box and the reading delay it was computed with. The certificate rechecks
every window, R_box and the delay. The runtime rejects a prediction or a correction whose
floating-point rounding exceeds the rounding allowance (the arithmetic budget) that the radius
assumes.
