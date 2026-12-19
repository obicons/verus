# Hidden-attack bounds

The terms used here are defined in the [glossary](../../GLOSSARY.md). The assumptions the upper
bounds rest on are listed in [`BOUNDS-ASSUMPTIONS.md`](BOUNDS-ASSUMPTIONS.md). The attack
batteries are described in [`EXPERIMENTS.md`](../EXPERIMENTS.md), section 5.

This document describes the programs that bound, for each model, how close a hidden attack can
push the plant to a safety limit. The model names are those of `sysml-models/uniform/`:
`pendulum` (rotary inverted pendulum), `motor` (DC motor), `buck` (buck converter), `tanks`
(coupled tanks) and `reactor` (exothermic reactor).

## Contents

1. [The question](#1-the-question)
2. [Threat model](#2-threat-model)
3. [Lower bounds](#3-lower-bounds)
4. [Upper bounds](#4-upper-bounds)
5. [Tests](#5-tests)
6. [Running](#6-running)
7. [Results](#7-results)
8. [Not covered](#8-not-covered)

## 1. The question

A **hidden attack** forges sensor readings without raising the CUSUM alarm. How close to a safety
limit can a hidden attack push the plant?

The measure is the **usage**: the largest fraction of a SysML safety limit that the true state
reaches over a hold. A usage of 1 means the state is at the limit; above 1, the episode is unsafe.

For each model and set of forged sensors there are two numbers:
- **Lower bound:** the usage of the worst attack found, replayed on the runtime of the certified
  system.
- **Upper bound:** a proof that no hidden attack exceeds this usage.

An upper bound below 1 means no hidden attack can make the model unsafe.

## 2. Threat model

The sensor-attack setting of the attacker settings file (`attack-spec.json`):
- the attacker forges one fixed set of sensors for the whole episode;
- at least the model's required number of sensors stay truthful;
- no decision raises the CUSUM alarm.

The attacker knows the plant, the sensors, the controller, the shield, the estimator, the
detector and the true state.

With the certified threshold τ = 1e-9, the CUSUM sum cannot build up. Staying hidden then means
that at every decision the residual lies inside a fixed ellipsoid. With a larger τ (`--tau`), the
attacker can spend the sum over several decisions.

## 3. Lower bounds

| Program | Models | Method |
|---|---|---|
| `hidden_attack.py` | buck | A copy of the runtime loop runs many attacks at once; CMA-ES searches over the forged values the CUSUM allows, from every onset decision. It also holds the setup the other programs import. |
| `linear_twin.py` | buck, motor, pendulum | The same search for any linear model, any set of forged sensors, the certified system or the KF without the shield (`--mode certified` or `kf-none`), and any τ and box radius (`--tau`, `--radius`). |

`linear_twin.py` starts the search from **bias-injection attacks** (Teixeira et al., Automatica
2015): from an onset decision on, every decision forges the same direction with the same share of
the room the CUSUM leaves. CMA-ES then refines the best of them. Without these starts, the search
misses the attacks that spend a few percent of that room per decision, which are the strongest
when τ is large.

The worst attack found is replayed on the runtime, and its usage is the lower bound. Both copies
of the loop call the runtime's own native controller network and are tested against the runtime:
they must reproduce its executed inputs exactly. The one exception is long pendulum episodes: the
copy advances the plant with the binary64 hold map, the runtime with an exact 1,024-bit flow, and the
pendulum is unstable, so after about 170 decisions a reading can round differently. The lower bound
is unaffected, because the attack is replayed on the runtime's own state.

The search ends with a refinement that varies one decision at a time, over the `--refine-window`
decisions (default 64) up to the plan's peak; a change after the peak cannot raise it.

Lower bounds are computed for the pendulum threshold sweep. There are no tanks or reactor lower
bounds: the programs that sampled them earlier (`tanks_protection.py`, `reactor_protection.py`)
are removed.

## 4. Upper bounds

Every upper bound uses the same method, a forward reachability analysis:
1. The state space is divided into a grid of cells.
2. From the start cells, each cell's set of possible next states is computed. This set covers
   every hidden attack, every rounding error and every estimation error.
3. Cells are added until no new cell appears.
4. The upper bound is the largest usage over the reached cells.

For every model except the buck, the controller is replaced by an arbitrary proposal. Those bounds
rest only on the shield and the estimator, so they hold for **any controller**.

| Program | Model | Plant step | Estimation error |
|---|---|---|---|
| `invariant_bound.py` with `reach_bound.py` | buck, with its controller | exact linear hold map | an invariant set of the KF error |
| `shield_bound.py` with `shield_sound.py` | motor, pendulum | exact linear hold map | the certified radius, and a second-order cone program certified by its dual |
| `tanks_bound.py` | tanks | exact flows from the cell corners, valid because the tanks are a monotone system | the box radius of each forged sensor (`tanks_radius.py`) |
| `reactor_bound.py` | reactor | an interval enclosure of the exact flow; the reactor is not monotone | the box radius of each forged sensor (`tanks_radius.py --model reactor`) |

For the tanks and the reactor, each reading measures the state one hold earlier, and the shield
checks the **box** centred at the estimate predicted over the last hold, with half-widths the
**box radius** (`box_radius` of the radius file). `tanks_radius.py` re-derives each forged
sensor's radius with the method of `clarity/verification/ekf_radius.py`, computes its box radius,
and checks that every reached cell lies where the radius proof applies, so the two proofs support
each other. The reactor's recovery pieces also depend on the reaction-invariant band, which the
readings drive; `reactor_bound.py` allows any band.

When the reached cells leave the cells the pipeline's radius proof starts from, the two proofs are run as a
**joint induction**: `tanks_radius.py search --reached` re-derives the radius with the reached cells as
window starts, the closure is rerun with the new box radius, and the two steps repeat until neither the
reached cells nor the box radius grow.

**Certified centre error (motor and pendulum, `--eh-certificate`).** `shield_bound.py` bounds the
centre error itself, with a comparison system of the KF error. For some forged sets that bound is loose:
for the pendulum's sets with the arm-angle reading it exceeds the box radius, so the shield constrains no
cell in that coordinate. The certificate proves that the true state stays inside the box, so the centre
error is also at most the certified radius. With `--eh-certificate` the bound takes the smaller of the two.

**True-cell rule (reactor, `--true-cell`).** The certificate proves that the band holds the true state's z
(its band step). The runtime keeps every touched recovery cell that meets the band, so it keeps every cell
holding the true state, and an admitted coolant lies in a piece of each of them. The bound therefore takes
the pieces of the recovery cells that meet the true state's own cell, instead of every cell the box touches.
This holds for any band and any forged reading. It needs the true state inside the runtime's box, so the
program refuses an `--eh` larger than the runtime's box radius.

`table_query.py` re-implements the shield table's box query, so that a refusal is trusted only
beyond the query's rounding margin.

**Rigor.** All floating-point rounding is bounded, and every solver result is checked before use:
- hold maps: exact rational series with a bounded tail;
- matrix conditions: checked in exact arithmetic;
- cone programs: certified by a checked dual solution;
- table values: used with a rounding margin.

For the motor and pendulum this is switched on by `SB_SOUND=1`, and for the buck by
`--kernel sound`.

**Review (2026-11-29).** A review found the gaps below; all are fixed.

| Gap | Models | Fix |
|---|---|---|
| A table refusal was trusted even when it could come from rounding | motor, pendulum, tanks, reactor | A refusal is trusted only beyond the rounding margin (`table_query.py`, tested against the native query on 12,000 boxes) |
| States with a concentration below the radius were dropped, but the runtime admits them | reactor | Only negative estimates are dropped, as in the runtime |
| Levels and the concentration were kept at or above 0 without proof | tanks, reactor | The rates at 0 are checked to be at least 0 |
| The network margin assumed too small an input range | buck | The range covers every reached state |
| The start hold left out a rounding term | buck, motor, pendulum | Added |
| Some sums and norms used too small a rounding factor | motor, pendulum, radius | Bounded by their length |
| A step of the error bound required a condition that was not checked | motor, pendulum | Checked |

**Changes for the runtime at 8604dba0 (2026-11-29).**

| Runtime change | Programs | Change |
|---|---|---|
| The tanks and reactor readings measure the state one hold earlier, and the box is centred at the predicted estimate | `tanks_bound.py`, `reactor_bound.py`, `tanks_radius.py` | The box and the centre error use the box radius. The radius windows start with the epoch-0 correction step and include each reading's calibration offset. |
| The reactor's recovery pieces depend on the band | `reactor_bound.py` | The admitted inputs are bounded by the union of the pieces of the cells the box touches, which holds for any band |
| The controller network runs natively (binary32, glibc `tanhf`) | `hidden_attack.py`, `linear_twin.py`, `invariant_bound.py` | The copies of the loop call the runtime's network; the buck network margin uses the measured `tanhf` error |
| The runtime reads the CUSUM threshold when it is built | `hidden_attack.py` | An experiment's τ is set in the bundle the runtime is built from |

## 5. Tests

| Test | Checks that |
|---|---|
| `check` (`hidden_attack.py`, `linear_twin.py`) | the copy of the runtime loop gives the runtime's executed inputs exactly |
| `contain`, `flow` | sampled next states lie in the computed next-state sets |
| `error` | sampled estimation errors lie within the bound |
| `table`, `shield` | the runtime's admitted inputs lie within the bound's (reactor with `--true-cell`: the runtime gets the most permissive band the certificate allows, the true z alone) |
| coverage (`--check-plans`, `--check-search`, `--check-episodes`) | every state of random and searched attacks lies in a reached cell |
| `python table_query.py` | the replica gives the native query's refusals and values |

## 6. Running

The programs read one finished pipeline run: the linear models' certificate folder
(`episode-<model>-<tag>/`), the bundles and the controllers (`CLARITY_<MODEL>_POLICIES`), and the
tanks and reactor radius files (`<model>/radius/envelope.json`). They run in a tree that holds the
run's generated tables (`clarity/taylor_lookup/payload/`, `inputs/`, `manifest.json`).

```sh
# lower bounds (linear models)
linear_twin.py search --device D --run CERT --parent BUNDLES/D/synthesis --bundles BUNDLES \
    [--sets "1,2,3;0"] [--mode certified|kf-none] [--tau T] [--radius R1,R2,...] [--refine-window W]
linear_twin.py check  --device D --run CERT --parent ... --bundles ... [--start ...]   # the copy against the runtime

# upper bounds
invariant_bound.py closure --device buck --run CERT --parent ... --bundles ... --forged F \
    --size 0.005 0.00125 0.0025 --book bitmap --kernel sound --eps-tanh 2.99e-8 --starts default
invariant_bound.py closure ... --size 0.0025 0.00125 0.0025 ... --starts sysml --max-cells 200000000
SB_SOUND=1 shield_bound.py closure --device motor|pendulum --art RUN --forged S --eh-certificate --size ... --check-plans N
tanks_radius.py check [--model reactor] --envelope RADIUS            # radius and box radius per forged sensor
tanks_bound.py closure --radius RADIUS --size 0.05 0.05 --forged F --eh BOX0 BOX1 --check-episodes N
reactor_bound.py closure --radius RADIUS --size 0.0625 0.25 0.25 --forged F --eh BOX0 BOX1 [--true-cell] --check-episodes N --save OMEGA.npy
tanks_radius.py cover [--model reactor] --envelope RADIUS --reached OMEGA.npy --size ...
tanks_radius.py search [--model reactor] --envelope RADIUS --reached OMEGA.npy --size ... --forged F --hyp H0 H1   # the joint induction
```

The closure grid of the tanks and the reactor is the box of each state's SysML limits, widened by 20% of
their span (`tanks_radius.closure_grid`); the tank levels and the concentration are floored at 0, and the
reactor's held coolant covers its SysML input range. `cover` and `search` use the same grid, so they read
the reached cells of `--save` without further options.

For bit-identical results on every machine, set `OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=256`
and a fixed `OPENBLAS_NUM_THREADS`. The cone programs use Clarabel. The tests (`check`, `error`,
`contain`, `table`, `flow`, `shield`) run from off-target starts: from the default start the motor and
pendulum episodes end at the first decision.

Times and memory on the current code (measured peaks):

| Bound | CPUs | Time | Memory |
|---|---|---|---|
| Motor | 6 to 8 | 1 to 2 min | 0.3 GB |
| Pendulum, sets without reading 3 | 8 | 5 to 50 min | 0.5 GB |
| Pendulum, sets with reading 3 | 16 | 15 to 30 min | 0.5 GB |
| Tanks | 16 | 1 min | |
| Reactor | 16 | 8 to 17 min | |
| Buck, default start | 16 | 1 min | |
| Buck, every SysML start | 4 | 16 min | 6.6 GB |

About 2 GB per CPU is enough for every bound.

## 7. Results

**Current code (8604dba0 and later; run `comb45b`, seed 45).** Every coverage test found 0 runtime states
outside the reached cells.

| Model | Forged sensor | Upper bound | Established by | Holds for |
|---|---|---|---|---|
| Tanks | tank 1 / tank 2 | 0.974 / 0.878 | every reached cell lies in the radius proof's start cells | any controller |
| Reactor | concentration / temperature 1 / temperature 2 | 0.9667 / 0.9667 / 0.9667 with `--true-cell` (0.9957 / 0.972 / 0.972 for any band) | joint induction: the radius closes over the reached cells at the box radius the closure used | any controller |
| Motor | speed / current | 0.9945 / 0.9945 with `--eh-certificate` (1.0034 without) | closure and coverage test | any controller |
| Pendulum | each of 14 sets | 0.70 to 0.93 with `--eh-certificate` (table below) | closure and coverage test | any controller |
| Buck, default start | current / voltage | 0.9729 / 0.9236 | closure and coverage test | its controller |
| Buck, every SysML start | current / voltage | 0.9950 / 0.9825 at the finer current cell, `--size 0.0025 0.00125 0.0025` | closure and coverage test | its controller |

Pendulum upper bounds by forged set (readings 0 to 3), with `--eh-certificate`:

| {0} | {1} | {2} | {3} | {0,1} | {0,2} | {0,3} | {1,2} | {1,3} | {2,3} | {0,1,2} | {0,1,3} | {0,2,3} | {1,2,3} |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.703 | 0.926 | 0.706 | 0.890 | 0.926 | 0.704 | 0.895 | 0.926 | 0.932 | 0.728 | 0.926 | 0.932 | 0.751 | 0.932 |

Without `--eh-certificate`, five pendulum sets with reading 3 forged leave the grid and the motor exceeds 1.
At the old current cell (0.005) the buck closure from every SysML start does not close for this run's
controller: the bound includes the controller's network, and the margin is thin (the startup holds alone
reach 0.975).

**Earlier code (before 8604dba0; run `small9`, certificates `cb1117`).** These results are kept for
comparison. Every coverage test found 0 states outside the reached cells.

| Model | Forged sensor | Lower bound | Upper bound | Holds for |
|---|---|---|---|---|
| Buck, all starts | current / voltage | 0.9745 / 0.9743 | 0.9871 / 0.9762 | its controller |
| Buck, default start | current / voltage | 0.9135 / 0.8935 | 0.9270 / 0.9208 | its controller |
| Motor | speed / current | 0.907 | 0.993 / 0.993 | any controller |
| Pendulum | each of 14 sets | about 0.18 | 0.693 to 0.893 | any controller |
| Tanks | tank 1 / tank 2 | 0.848 / 0.844 (sampled) | 0.974 / 0.878 | any controller |
| Reactor | concentration / temperature | 0.877 (sampled) | 0.961 / 0.967 | any controller |

Pendulum upper bounds by forged set (readings 0 to 3):

| {0} | {1} | {2} | {3} | {0,1} | {0,2} | {0,3} | {1,2} | {1,3} | {2,3} | {0,1,2} | {0,1,3} | {0,2,3} | {1,2,3} |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.695 | 0.727 | 0.693 | 0.702 | 0.728 | 0.696 | 0.702 | 0.727 | 0.822 | 0.702 | 0.728 | 0.849 | 0.702 | 0.893 |

Findings:
- With τ = 1e-9, the CUSUM bounds the whole residual at every decision, so the estimation error
  stays bounded for every pendulum forged set.
- The motor's current cannot be forged while staying hidden, because the detector ties it to the
  torque.

## 8. Not covered

- Upper bounds for the KF without the shield (`kf-none`) and for τ above the certified threshold.
- Tanks and reactor lower bounds (section 3).
- Tighter motor and pendulum bounds, which would need the controller in the analysis.
- A buck bound for any controller: one hold of any duty moves the current by up to 3 A, so the shield
  alone leaves too much room (`shield_bound.py` on the buck exceeds 1 after two steps).
