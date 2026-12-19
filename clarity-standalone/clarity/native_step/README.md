# Native certified decisions

This folder holds the certified systems' decisions as generated native code. A **certified
system** is what runs under sensor attack: the state estimator, the CUSUM detector (a
cumulative-sum test on the estimator's residuals, the differences between the readings and their
predictions, that raises an alarm) and the shield applied to
the **box** "estimate ± certified radius", where the certified radius is a proven bound on the
estimation error. The native code is C++ generated from each model's certified records (the
estimator, detector and shield parameters and the SysML sensor and actuator programs that the
certificate checks) and gives
the same decisions as the Python runtimes, which stay the reference; `CLARITY_NATIVE_STEP=0`
selects the Python runtimes.

| Files | Models | Python reference |
|---|---|---|
| [`generate.py`](generate.py), [`core.h`](core.h), [`__init__.py`](__init__.py) | the linear models: rotary inverted pendulum, DC motor, buck converter | `clarity/verification/kf_checked_runtime.py` |
| [`ekf_generate.py`](ekf_generate.py), [`ekf_head.h`](ekf_head.h), [`ekf_core.h`](ekf_core.h), [`ekf_native.py`](ekf_native.py) | coupled tanks, exothermic reactor | `clarity/verification/ekf_runtime.py` |
| [`policy.h`](policy.h) | the controller network's forward pass in IEEE binary32 (single precision; `__init__.py`'s `NativePolicy`), for the linear models' certified runs (`tools/evaluate_repaired_kf_shields.py`); `CLARITY_NATIVE_NETWORK=0` keeps the NumPy network | the NumPy network |

The terms not explained here are in the [glossary](../../GLOSSARY.md).

## One decision

At each decision the certified system receives a **packet** (the sensor readings of that decision
with its decision index). Each decision is two native calls, split around the controller's
proposal: the controller is untrusted input and stays outside the certified decision.
- **Before the proposal** (`step_begin`, `ekf_observe`): the packet checks, the input history, the
  estimator's prediction, the residual's CUSUM score and alarm, the correction, the dispatch
  gate's observe step, the box centre and, for the tanks and reactor, the shield's admitted inputs
  and the reactor band (the interval of the reaction invariant z = T + λC, temperature plus a
  SysML constant times the concentration, that the temperature readings allow). The **dispatch gate** is the state machine that authorizes each plant step
  through its steps observe, certify and execute; its rules are
  `clarity/verification/kf_protocol.rules`.
- **After the proposal** (`step_finish`, `ekf_decide`): the selection of the input, the actuator
  program, the selector's facts (the conditions the selected input must meet), the gate's certify
  step and the execute authorization.

For the tanks and reactor the readings arrive one hold late (the reading delay), so the box is
centred at the estimate predicted over the hold already executed, with half-widths R_box = |A| R + |μ|
(A encloses the prediction's slopes and μ its error over the hold, so |A| R is the certified
radius R carried through the prediction;
[`ASSUMPTIONS.md`](../../ASSUMPTIONS.md) 4.11).

Python fetches the packet, calls the controller and commits the input to the plant. The fields that
other code reads (`estimate`, `cusum`, `alarm`, `gate.state`, `statistics`, `_held_input`,
`_observer_input`) are views of the native state, read on access. Every rejection raises the
exception and the message of the Python path.

## Generated from the records

`generate.py` and `ekf_generate.py` write each model's constants from the records the pipeline
extracts from the SysML model and its design file:
- the estimator and detector parameters: for the linear models their bundle (the parameters with
  their exact error bounds), for the tanks and reactor the EKF design and the radius file
  `envelope.json` of the `radius` stage. They give the gain, the inverse residual covariance, the
  CUSUM drift (subtracted from each score) and threshold (the alarm level), the rounding budgets
  and the certified radius (for the tanks and reactor, R_box);
- the construction record: the observation map, the offsets and the coordinate maps;
- the SysML sensor and actuator programs;
- the dispatch gate's rules.

`core.h`, `ekf_head.h` and `ekf_core.h` are fixed text with no model constant. The generated
source is a build product in `build/<key>/` (ignored by git), where `<key>` is a hash of the
generated source, the fixed text, the compiler flags `clarity.taylor_lookup.common.NATIVE_FLAGS`
(`-ffp-contract=off -fno-fast-math` among them) and the compiler version; a change in any of them
gives a new build. Concurrent jobs that need the same build, on one machine or on a tree shared
over NFS, build it once: each build holds an exclusive POSIX record lock (`lockf`) on
`build/.<key>.lock` (`clarity.taylor_lookup.common.build_lock`), and a valid library is never
removed or replaced. The table shield is evaluated by `lookup.cpp`'s `lookup_interval` through
the already loaded `liblookup.so` ([`../taylor_lookup/`](../taylor_lookup/README.md)).

Everything that holds for every decision runs once, at construction: the constants' conversion, the
library's loading, the binding of the gate and the actuator, and a warm-up decision on a discarded
copy of the state. This warm-up is separate from the honest runs' warm-up run, a throwaway
certified system with its own plant before each timed episode
([`case-b/EXPERIMENTS.md`](../../case-b/EXPERIMENTS.md), section 3).

The constants are fixed when the runtime is built. A setting changed on the runtime's owner
object afterwards, such as `owner.profile['config']['cusum_threshold']`, has no effect; an
experiment builds its runtime from a bundle that carries the setting
(`case-b/attacks/protection_experiment.tau_bundle`).

## Arithmetic

Every operation is one IEEE binary64 (double-precision) operation, rounded to nearest, in the
written order. Every quantity the certificate relies on carries a proven bound on its rounding
error:
- **Sums and dot products** use error-free transformations (Knuth's TwoSum, Dekker's TwoProduct)
  and the compensated dot product Dot2 (Ogita, Rump and Oishi, *Accurate sum and dot product*,
  SIAM J. Sci. Comput. 26(6), 2005), with their running error bounds rounded upward (the next
  double after each round-to-nearest result).
- **Constants** are their nearest binary64 values, with each conversion error recorded as a bound.
  Budgets, drifts and thresholds are rounded down, and rounding constants are rounded up.
- **The EKF prediction** is carried in midpoint–radius arithmetic. `exp` has its own rigorous
  enclosure: the argument is reduced against ln 2 with error-free transformations, and the
  polynomial error bound and the Taylor remainder are added. Its constants come from Arb (a C
  library for arbitrary-precision interval arithmetic).
- **The reactor band** is computed in outward-rounded intervals. Its cell test is rounded outward,
  so it keeps every cell the exact test keeps.
- **The CUSUM sum** is an upper bound on the exact sum. An alarm can come earlier than in exact
  arithmetic, never later.

A decision is rejected, with the Python path's rejection, whenever a bound exceeds its budget.
The only assumption that is not proven is that the compiler and the processor implement IEEE
binary64 round-to-nearest as the flags require.

## Proof coverage

The certificates check the native code as they check the Python code:
- **Linear models:** `case-b/proof/case_b_proof/native_application.py`, run by the combined proof
  (the single proof behind the linear models' certificates, `case-b/proof/`).
  - It pins `core.h`'s function bodies token by token.
  - It checks the generated gate against `kf_protocol.rules` and the generated actuator against
    the SysML program.
  - It checks, on the syntax tree, how `generate.py` derives its constants.
  - It checks the order of the two calls with nuXmv.
- **Tanks and reactor:** `case-b/certificate/ekf_native_proof.py`, required by
  `ekf_runtime_proof.prove()`.
  - It pins `ekf_core.h` and `ekf_head.h` token by token (`ekf_native_pins.py`).
  - It checks, on the syntax tree, the rounding direction and the source of every constant
    `ekf_generate.py` derives (the list `checked` of its `constants()`).
  - It checks the dispatch to the native class.
  - It proves with nuXmv, per model, that every check named in its `FLAGS` runs before the plant
    advances: the packet's freshness, the prediction, the CUSUM alarm, the correction, the gate's
    acceptance, the shield, the actuator input's finiteness and range, the selector's facts, the
    gate's certification, the execute authorization, the owner and the actuator's identity.

## Equivalence

The native decisions are meant to equal the Python reference's: the executed inputs, the
overrides (proposals the shield replaced by the nearest admitted input), the gate states, the
estimates and the refusals (decisions where the shield admitted no input). This was observed on
the honest runs (runs without an attacker) and the certificates' evidence runs (the example
episodes the certificate programs run), with the same controller network on both sides; no test
in the repository repeats that comparison. For the tanks and reactor, construction also checks
the generated code against the Python arithmetic it mirrors and refuses the native path on a
mismatch (`ekf_native._check`). The reported CUSUM sum at an alarm is the native upper bound,
slightly above the exact sum, with the alarm at the same decision. The native controller network
(`policy.h`, binary32) gives proposals slightly different from NumPy's, which the shield checks
like any proposal.

The honest runs record the time of each decision; these times are measured, not proven
([`ASSUMPTIONS.md`](../../ASSUMPTIONS.md) 4.12).
