# The combined sensor-attack proof

This folder holds the **combined proof**: the one proof behind the sensor-attack certificates of
the three linear models (rotary inverted pendulum, DC motor and buck converter). A certificate is a
machine-checked record that, while an attacker forges sensor readings, every hold (the control
period over which the controller's input is held constant) is safe or an alarm or a refusal ends
the episode (one run from a start state toward a target). The proof is about the models' **certified systems**: a
Kalman filter (KF) that estimates the state from the readings; a **CUSUM detector**, a
cumulative-sum test on the filter's residuals that raises an **alarm**; and the **shield**, the
run-time check that admits a control input only if it is safe for every state in the box
"estimate ± certified radius" (a proven bound on the estimation error) and **refuses** when it
admits none. It checks the runtime code itself, bound to its exact source text, rather than a
separate model of it, with exact rational arithmetic and the nuXmv model checker. Read
this file to see what the proof covers, what it assumes and trusts, and how to run it on its own;
the pipeline runs it as its `proof` stage. The [glossary](../../GLOSSARY.md) collects the terms;
[`../README.md`](../README.md) describes the certified systems the proof is about.

| Path | Contents |
|---|---|
| [`verify_case_b.py`](verify_case_b.py) | The proof's entry point: runs every check of section 2 and writes the summary |
| [`prove_step_preservation.py`](prove_step_preservation.py), [`prove_history_application.py`](prove_history_application.py), [`prove_backend_application.py`](prove_backend_application.py), [`prove_final_composition.py`](prove_final_composition.py) | Checks 5, 8, 9 and 10 of section 2 |
| [`case_b_proof/`](case_b_proof/) | The proof's library: the exact polynomial checker (`algebra.py`), the nuXmv models of its rules, the source-to-contract compiler (`runtime_equations.py`, `runtime_order.py`), the estimation-error certificates (`support.py`), the table shield checks (`table_shield.py`) and the native application check (`native_application.py`) |
| [`fastq.py`](fastq.py) | The exact rationals the proof computes with (GMP rationals through `gmpy2`) |
| `test_*.py` | The mutation and unit tests of check 11 |

## Contents

1. [What it proves](#1-what-it-proves)
2. [What it checks, stage by stage](#2-what-it-checks-stage-by-stage)
3. [Running it](#3-running-it)
4. [Outputs and exit codes](#4-outputs-and-exit-codes)
5. [Trusted components](#5-trusted-components)

## 1. What it proves

The proof starts from the **converged start**: the KF runs its steady-state gain, and its error at
the start of the episode is within the initial error bound of
the model's design file (`sysml-models/uniform/<model>/design.json`, key
`case_b.initial_error_bound`; `ASSUMPTIONS.md` 4.9). A **protected hold** is a hold whose input the certified system chose at a **decision** (each
time the controller proposes an input); the **reset hold** (the first hold, which runs the SysML
start input before the first decision) is not a protected hold. For the checked
sources and configurations, the proof shows that from the converged start every protected hold
until the episode ends is safe for the true state, or the episode ends by an alarm of the CUSUM
detector or a shield refusal.

The converged start's premises are stated here, not proved:
- the epoch (the runtime's step index) at which the estimator starts: epoch −1, so that the
  first reading it processes is the time-0 reading;
- the estimator's error bound at that epoch;
- a CUSUM sum of 0;
- a state at the first decision inside the shield's region;
- the held input: the SysML start input, within the actuator limits.

The episode certificate discharges these premises for every SysML start
(`case-b/certificate/episode_entry.py`).

The proof makes no claim that an admissible input always exists (the shield may refuse), and no
claim about hardware deadlines. Its summary (`combined/summary.json` in the `proof` stage
folder) gives the number of proved invariants and of **negative controls**: deliberately broken
models that must fail.

## 2. What it checks, stage by stage

1. **Source identity.** The application's source and data files are hashed when the proof starts; there is no maintained list of files. These files, the proof inputs, the proof's own implementation and the nuXmv executable must not change during the run.
2. **Existing components** (the proofs of the bundles: a bundle is a model's estimator and detector parameters with their exact error bounds). `tools/prove_kf_repairs.py` rebuilds the numerical premises of the pendulum and motor bundles from the sources and reruns the nuXmv proofs of their parts (estimator, detector, shield).
3. **Certificate rules.** The exact-arithmetic checker proves each numerical bound with a **polynomial certificate**: an identity that writes the bound minus the bounded quantity as a sum of terms known to be non-negative plus terms known to be zero. nuXmv proves the rules this checker relies on, each with a broken variant that must fail:
   - the CUSUM budget rule (the cap on the residual score the detector accepts without an alarm);
   - the non-negativity of every kind of certificate term;
   - that a checked identity of this form implies its bound.
4. **Runtime control flow.** A model is extracted from the runtime's step and commit code (`clarity/verification/kf_checked_runtime.py`). The model must show that each step performs four checks before any physical advance of the plant, and removing the authorization check must produce a counterexample. The checks are:
   - the **observation**: the estimator processes the sensor reading, and the runtime's dispatch gate (a state machine whose rules, in `clarity/verification/kf_protocol.py`, are also given to nuXmv) accepts it: no alarm, the expected step, the episode not over;
   - the **guard**: the shield's checks of the selected input for the current box "estimate ± certified radius" (safety for the whole hold, the end of the hold inside the **recovery region**, the set of states from which a proven backup controller keeps the system safe; the actuator range);
   - the **authorization**: the dispatch gate permits executing exactly the checked input at the current step;
   - the **actuator identity**: the input the actuator executes is bit for bit the checked input.
5. **Step preservation** (`prove_step_preservation.py`). The following preserve the certified bounds, and broken arithmetic, timing and propagation must produce counterexamples:
   - the guarded updates: the prediction, residual score, CUSUM and correction, which reject any result whose rounding exceeds its arithmetic budget;
   - the initialization and reading timing: each reading is processed with the input that was applied when it was taken;
   - the conversion of the admitted decision: the floating-point conversion of the box centre from the KF's coordinates to physical coordinates stays within its allotted rounding margin (only the DC motor needs this allowance: the pendulum and buck KFs work in physical coordinates);
   - whole episodes: models of the protected loop over every protected hold up to the episode deadline.
6. **Estimation-error certificates** (`case_b_proof/support.py`). Every polynomial certificate of the estimation-error bounds in each linear model's bundle (`synthesis/certificates.jsonl`) is rechecked in exact arithmetic, and none of the required certificates may be missing.
7. **Table shield** (`case_b_proof/table_shield.py`). Each linear model's shield table is checked exactly from the SysML source, without regenerating it: its dynamics coefficients are those of the SysML hold; every first-order Taylor row (a bound on the input from the first-order Taylor prediction of the state over the hold, with its proven remainder) is present and rounded outward, or dominated in its cell by a retained row; every cell holds either a refusing row (one that admits no input) or an input interval with which every state of the cell ends the hold inside the recovery region; and the recovery region's own certificate holds.
8. **History application** (`prove_history_application.py`). The runtime's converged start is bound to its source text, and its error bound is recomputed exactly from the design file's initial error bound. The filter equations satisfy the bounds the certificate uses.
9. **Backend application** (`prove_backend_application.py`). The native table evaluator is rebuilt and must be bit-identical to the one the runtime loads. The native decision, the C++ code that runs each decision by default (`clarity/native_step/`), is checked by `case_b_proof/native_application.py`: its step code (`core.h`) is pinned token by token to reviewed text and parsed into the event order that the runtime control-flow model checks; the generated dispatch gate is compared with the protocol rules of `kf_protocol.py`; the generated actuator is checked statement by statement against each model's SysML actuator; the generator's derivation of every constant, with its rounding direction, and the dispatch are pinned by their syntax trees. The DC motor's and the buck converter's whole-hold constraints are rebuilt exactly from the SysML dynamics.
10. **Final composition** (`prove_final_composition.py`). The per-step results are composed in time order into the whole-episode claim of section 1. No open obligation (a proof step not yet discharged) may remain.
11. **Mutation and unit tests.** The `test_*.py` files in this folder must pass. Mutation tests deliberately alter the checked code or data and require the checks to reject the result; they run on temporary copies, never on the source.

The exact-arithmetic checks (rational polynomial identities, interval bounds) run in Python;
nuXmv proves the protocol and control models.

## 3. Running it

The pipeline runs it as its `proof` stage (`pipeline.py --stages proof`), on the bundles of its
`bundles` stage. To run it alone on a run's bundles (here a pipeline run folder `../runs`), from
the repository root:

```sh
R=$PWD
(cd .. && PYTHONDONTWRITEBYTECODE=1 "$R/.venv/bin/python" "$R/case-b/proof/verify_case_b.py" \
    --source "$R" \
    --bundles "$PWD/runs/shared/bundles/bundles" \
    --timeout 300 \
    --output "$R-runs/proof")
```

It runs from outside the repository and writes no bytecode, so the checked sources stay
untouched. `--output` must be a new folder outside the repository. In the reference run the
`proof` stage took 320 s (`experiments/results_payload/README.md`, section 4.1).

## 4. Outputs and exit codes

| Output | Contents |
|---|---|
| `summary.json` | The overall status, the hashes checked, each stage's result and the trusted components |
| `open-obligations.json` | The obligations not discharged (empty for a complete proof) |
| `source-binding.json`, `invocation.json` | The hashes of the checked sources, and the command and input hashes |
| `certificate-rules.json`, `runtime-control-binding.json`, `envelope-polynomial-proofs.json`, `table-shield-proofs.json`, `application-links.json` | The results of the certificate rules, the runtime control-flow binding, the estimation-error certificates, the table shield checks, and the links from each per-step claim to the final composition |
| `certificate-rules/`, `existing-components/`, `step-preservation/`, `history-application/`, `backend-application/`, `final-composition/` | Each stage's nuXmv inputs and transcripts and its checked records |
| `mutation-tests.xml`, `mutation-tests.log`, `existing-components.log` | The test report and the logs of the tests and of the existing-components proof |

The exit codes are:
- 0: the proof is complete (`certificate_complete: true`);
- 1: an input was rejected, a check failed or an obligation remained open;
- 2: the run finished but the certificate is not complete (`certificate_complete: false`).

## 5. Trusted components

The proof does not prove the following components; `summary.json` lists them:
- the SysML parser's semantics, and the source-to-contract compiler: the code of this proof that reads the runtime's Python source and translates its checked operations into the equations and models proved here (for example `case_b_proof/runtime_equations.py`);
- the executed-input interface: the runtime code that turns the admitted input into the input the SysML actuator executes and passes it to the plant (`SourceModelIO` in `clarity/verification/kf_checked_runtime.py`), together with the assumption that the controller and attacker callbacks do not change the protected state;
- the exact-rational checker;
- the validated interval arithmetic and the enclosures of the plant's flow over a hold;
- Python, native arithmetic and the libraries;
- nuXmv with its MathSAT engine.

A hash binds a result to an implementation; it does not prove the implementation correct.
