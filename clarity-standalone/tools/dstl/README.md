# DSTL: temporal-logic specifications in SysML v2

DSTL is this project's SysML v2 library for bounded-time signal temporal logic (STL, a logic of
conditions over time such as "always within the limit"), with its Python package `clarity_dstl`.
A **DSTL companion** is a SysML v2 file, separate from the system model and generated from it,
that states the model's requirements, safety limits, input limits and completion condition as
formulas over named signals, each bound to a path in the source model. Read this file to see how
the pipeline uses DSTL, to run the package's own tests, or to find the works DSTL was designed
after. The wider project's terms are collected in the [glossary](../../GLOSSARY.md).

DSTL gives every formula two semantics:
- exact Boolean satisfaction, with an exact robustness margin (how far a signal is from
  violating the formula);
- a smooth (log-sum-exp) robustness score that can be differentiated.

## Contents

1. [Files](#1-files)
2. [How the pipeline uses DSTL](#2-how-the-pipeline-uses-dstl)
3. [Validation](#3-validation)
4. [Tests and audits](#4-tests-and-audits)
5. [Development references and attribution](#5-development-references-and-attribution)

## 1. Files

Paths in this file are relative to `tools/dstl/` unless they say otherwise.

| Location | Contents |
|---|---|
| [`sysml/STL.sysml`](sysml/STL.sysml) | The STL operators a SysML requirement may use (`always`, `eventually`, `'until'`; [section 2](#temporal-requirements-in-sysml)) |
| [`sysml/DSTL.sysml`](sysml/DSTL.sysml) | The typed library: signals, Boolean signals (`Prop`), parameters, arithmetic, comparisons, Boolean and temporal operators (`Always`, `Eventually`, `Until`, and the unbounded `Globally`) |
| [`companions/`](companions/) | A small example companion (`bootstrap`); the pipeline generates each model's companion when it runs (beside the extracted SMV model, the nuXmv model checker's input) |
| [`src/clarity_dstl/`](src/clarity_dstl/) | The formula, trace and result types (`contracts.py`), extraction (`bindings/`), generation (`emit.py`), reading and checking (`parse.py`), validation (`validate.py`), evaluation (`monitor.py`, `backend.py`), nuXmv properties (`smv.py`), the command line (`cli.py`) |
| [`tests/`](tests/) | The package's test suite, an independent scalar oracle (`oracle.py`: a small reference evaluator in plain Python numbers and loops, sharing no code with the package) and fixtures |
| [`tools/`](tools/) | The semantic audit (`audit_semantics.py`), which compares the PyTorch evaluator with the independent scalar oracle on random formulas (the official SysML v2 validator is in `tools/sysml_validate/` at the repository root) |
| [`pyproject.toml`](pyproject.toml) | The package definition, with the optional `test` and `reference` dependencies |
| [`dependencies.json`](dependencies.json) | The pinned validator release, the pinned reference evaluator (`vehicle-stl`) and the tested runtime versions |

## 2. How the pipeline uses DSTL

The companion is the pipeline's intermediate representation (IR) of every model's
requirements. The generic binding (`src/clarity_dstl/bindings/sysml.py`), the code that maps
model paths to DSTL signals, builds it from the SysML model: every signal, limit and horizon is
read from the model itself. The formula is the conjunction of

- `Always[0,T]` over the model's `#Prohibition` requirements (the conditions that must never be
  violated) and the `#NeuralRequirement` bounds (the requirements on the controller's proposals)
  over each hold, the control period during which an input is held (`safe_through_deadline`);
- `Always[0,T]` over its `#Obligation` requirements, which require something to happen
  (`obligations_through_deadline`);
- `Always[0,T]` over its requirements written with the STL operators, of either kind
  (`temporal_through_deadline`; see below);
- the completion goal, `Eventually[0,T-D] Always[0,D]` of the `#Completion` input (the
  controller input that reports whether the task is complete);

with T the model's `episodeDeadlineSeconds` and D its `requiredHoldSeconds`. A model that states
no episode deadline (the discrete models) has no completion goal and unbounded invariants
(`Globally`).

- **Verification, every model.** The SysML-to-nuXmv extractor (`sysml-models/mc-extract.py` at
  the repository root) builds the IR, writes it (`--ir`), parses it back and translates it into
  every requirement property of the SMV model (`src/clarity_dstl/smv.py`). The extractor's own
  direct translation of each requirement remains only as an extra obligation: that the IR
  property is equivalent to it.
- **Simulation, uniform models** (the five continuous models in `sysml-models/uniform/`). The
  simulator reads safety and completion through the same IR, evaluated with NumPy
  (`src/clarity_dstl/monitor.py`). The monitor leaves out the obligations conjunct, which the
  simulator's requirement ledger (its record of every requirement check,
  `sysml-models/requirement_events.py`) does not treat as ending an episode.

### Temporal requirements in SysML

A requirement may state temporal structure with the operators of the STL library
(`sysml/STL.sysml`), inside its constraint. The verification-only reactor excursion model
(`sysml-models/uniform/reactor-excursion/`, described in
[`sysml-models/README.md`](../../sysml-models/README.md#1-the-continuous-models)) uses it:

```sysml
private import STL::*;   // in the model's package
...
#Prohibition
requirement def 'Temperature Excursion Bounded' {
    subject s : ReactorControlSystem;
    require constraint {
        s.plant.temperatureKelvin > s.limits.maximumTemperatureKelvin implies
            STL::eventually(0.0, 90.0,
                { s.plant.temperatureKelvin <= s.limits.maximumTemperatureKelvin })
    }
}
```

- `STL::always(lower, upper, { c })`, `STL::eventually(lower, upper, { c })` and
  `STL::'until'(lower, upper, { hold }, { goal })` (`until` is a SysML keyword, so it is quoted).
  The bounds are seconds from the time of evaluation, both ends included: a literal, read as
  seconds, or a model value in `[s]`. `until` holds when `goal` holds at some time in the window
  and `hold` holds from the start up to and including that time. The conditions may not use the
  operators themselves (one temporal level under the requirement's outer `Always`).
- The kind (`#Prohibition`, `#Obligation`) still supplies the outer "at every time of the run".
- The repository's parser (`sysml-models/sysml_parser.py`) reads exactly these three calls
  (`TEMPORAL_OPERATORS`); `tests/test_stl_temporal.py` checks it against the library, so other
  SysML v2 tools can use the library and this pipeline reads the same requirements.
- **Verification.** The extractor adds observer registers to the SMV model and checks the
  requirement as an `INVARSPEC` at every sample, a sample being a decision (`scan_phase = 0`;
  `SMVTranslation.observer`). Each operator over a window of L samples becomes one counter
  (`always`: consecutive true values; `eventually`: values since the last true one; `until`: its
  window expanded), and operands evaluated at different delays are aligned by shift registers,
  so the registers grow with the windows and the nesting, not with their product. The
  translation handles any nesting; `tests/test_smv_observer.py` checks it against the oracle on
  random formulas with up to two nested levels. There is no direct translation to check it
  against.
- **Simulation: observation only.** The monitor evaluates such requirements
  (`Monitor.temporal_report()`, recorded as `dstl_temporal` in the episode information) but
  they never end an episode, never count as violations and never enter the margin; the
  requirement ledger and the shield's state predicates leave them out. A verdict is `false`
  once some time fails, `true` only when every time is decided, otherwise `unknown` (a window
  still open, e.g. at the end of an episode).

### A task in STL

The completion goal is by default the template F[0,T−D] G[0,D] B, from the controller's
`#Completion` input B, `episodeDeadlineSeconds` T and `requiredHoldSeconds` D. A model may instead
state its task as a requirement marked `#Completion`, in the same operators. The HBW crane-axis
model (`sysml-models/uniform/hbw/`) does:

```sysml
#Completion
requirement def 'Carriage Positioned At Target' {
    subject s : HorizontalAxisControlSystem;
    require constraint {
        STL::eventually(0.0,
            s.controller.episodeDeadlineSeconds - s.controller.requiredHoldSeconds,
            { STL::always(0.0, s.controller.requiredHoldSeconds,
                { s.plant.positionPulses >=
                      s.controller.targetPositionPulses - s.controller.positionTolerancePulses and
                  s.plant.positionPulses <=
                      s.controller.targetPositionPulses + s.controller.positionTolerancePulses }) })
    }
}
```

- **A goal, not an invariant.** It is judged once, from the start of the run (no outer
  `Always`), and replaces the template in the IR. A model without such a requirement keeps the
  template; the IRs and SMV of the other models are unchanged.
- **Form.** The operators may nest two deep (one more level than in a `#Prohibition` or
  `#Obligation`). The model needs `episodeDeadlineSeconds`, and every window must close by it.
  `until` is not allowed (the goal monitor does not evaluate it), nor is a conjunct that is an
  `always` from 0 over a state condition: that is a safety requirement, which the monitor and the
  SMV translation would treat as one, so it is written as a `#Prohibition`. A bound may be a
  difference of `[s]` model values, as above.
- **Verification.** The extractor translates the task into observer registers and an
  `INVARSPEC` checked once, for the run's first sample (`SMVTranslation.goal`; any nesting, see
  below), and nuXmv checks it with the model's other obligations. The policy's outputs are free
  in the extracted model, so the task holds there only if every admissible run achieves it: for
  the HBW model it does not (a policy that never moves the carriage is admissible).
- **Simulation.** The monitor evaluates it as a goal (`Monitor.goals_met()`,
  `Monitor.goals_failed()`), as it does the template.
- **The rest of the pipeline is unchanged.** The simulator adapter
  (`sysml-models/simulator_adapter.py`) ends an episode on this goal when it runs with the
  monitor, but without it counts the `#Completion` input B over `requiredHoldSeconds`; the start
  and target facts (`clarity/facts.py`) and the teacher controller read B. A model in the
  training pipeline would need them moved to the requirement; HBW is not in it.

The pipeline needs only NumPy; the differentiable backend (`src/clarity_dstl/backend.py`) and
the command line need PyTorch. The PyTorch backend does not evaluate `Prop` or `Globally`, and
the NumPy monitor evaluates `Until` only in temporal requirements.

## 3. Validation

The pipeline validates every companion it generates, and the model it came from, with the OMG
SysML v2 Pilot Implementation (release 2026-09, part of the repository in
`tools/sysml_validate/`, run through `sysml-models/sysml_validation.py`) and reads the companion
back with this package's parser (`parse.py`). The DSTL and STL libraries and the example
companion pass with no errors or warnings; `tools/sysml_validate/validate.sh` at the repository
root checks them together with the models.

## 4. Tests and audits

The package's own tests need PyTorch. They validate with the repository's SysML v2 validator, or
with the command in `CLARITY_SYSML_VALIDATE_COMMAND` when it is set. The reference comparison
(`tests/test_upstream.py`) needs `vehicle-stl`; without it, leave that file out
(`--ignore tests/test_upstream.py`). From the repository root,
`pip install -e 'tools/dstl[test,reference]'` installs both. From `tools/dstl/`:

```sh
python -m pytest -q
PYTHONPATH=src python tools/audit_semantics.py
```

The repository's test suite (`tests/` at the repository root) covers the pipeline's use of DSTL
and needs neither.

## 5. Development references and attribution

DSTL was designed after inspecting **Vehicle's temporal extension, vehicle-stl, STLCG++ and
STLJAX**, together with the **C-BASE** paper and its SysML example. These works informed the
design and semantics. They are credited here as development references, separately from the
installed runtime dependencies.

| Downloaded program | Pinned revision | How it was used |
| --- | --- | --- |
| [Vehicle temporal extension, PR 1123](https://github.com/vehicle-lang/vehicle/tree/c382209e455044151d653bf50122ecbd8ca34290) | `c382209e455044151d653bf50122ecbd8ca34290` | Inspected typed temporal specifications, compiler/loss-backend structure, rollout bindings, examples and conformance tests. Vehicle's source language is `.vcl`; its compiler was not built or integrated into DSTL. |
| [vehicle-stl](https://github.com/ggustavs/vehicle-stl/tree/c97f91eda3960a02cc19b3b4e995e40c67dfb894) | `c97f91eda3960a02cc19b3b4e995e40c67dfb894` | Executed the original numerical runtime during evaluation; used its exact/smooth semantics and behavior as design references. It remains the pinned external differential-test reference. |
| [UW-CTRL STLCG++](https://github.com/UW-CTRL/stlcg-plus-plus/tree/44467eec5c21763597e5f6753cec6759a5bc0ac0) | `44467eec5c21763597e5f6753cec6759a5bc0ac0` | Inspected the original PyTorch implementation of differentiable temporal formulas and tensorized robustness computation as a design reference. |
| [UW-CTRL STLJAX](https://github.com/UW-CTRL/stljax/tree/f3e433bc23a15df26693f3b3eb275d82bf5987b1) | `f3e433bc23a15df26693f3b3eb275d82bf5987b1` | Inspected the JAX implementation and parameterized-time examples as design and alternative-backend references. |

The [C-BASE paper (arXiv:2610.33349v1)](https://arxiv.org/html/2610.33349v1) supplied a
published SysML example of temporal constraints bound to traces (its abridged Listing 1); no
C-BASE compiler or contract kernel was released with it. The
[STLCG++ paper](https://arxiv.org/html/2501.04194v2), the
[Vehicle FSCD 2025 paper](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.FSCD.2025.2)
and the
[Vehicle with Time abstract](https://icfp26.sigplan.org/details/lopstr-ppdp-2026-papers/21/Vehicle-with-Time-Signal-First-Order-Logic-for-Closed-Loop-Controller-Synthesis)
were also consulted.

This project supplies the model extraction and formula templates, the typed SysML library, the
emitter, the strict reader (`parse.py`), the source bindings and the PyTorch backend. The evaluator is not
the Vehicle compiler or an STLCG++ or STLJAX backend. The OMG SysML v2 Pilot Implementation is
the external validator.
