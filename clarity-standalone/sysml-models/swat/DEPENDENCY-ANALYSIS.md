# SWaT: dependency analysis of the STL and the dynamics (worked by hand)

This is the first step of the worst-case cost computation in `HANDOFF.md` (repository root of
`verus/`). It works through the step by hand on [`model.sysml`](model.sysml), so that the
automated version has a reference result. The question is

> W(φ) = sup { J(x, q) : (x, q) obeys the plant dynamics and satisfies φ },

with φ the 25 behavior requirements (STL, `#Obligation`) and the cost c built from the three
safety requirements (`#Prohibition`). The dependency analysis does not compute W. It decides
which variables and requirements each cost term actually depends on: its **cluster**. It also
decides what may be dropped or bounded, and when that is sound.

## 1. What is fixed and what is free

| | In the model | In the problem |
|---|---|---|
| Switching signal q | Actuator `status`: 19 pumps (1/2), 6 valves (0/1/2), UV401 (1/2) | **Free**, subject to φ and to the plant's admissibility (below). φ reads exactly these signals, and the dataset records them. |
| Continuous state x | Tank levels L101, L301, L401; the 22 lagged instruments (FIT, PIT, DPIT, AIT). An LIT value equals its tank's level. | Fixed dynamics f_q |
| Exogenous inputs | `RAW` water quality, the PROC mode levels | Constants |
| PLC code | `Plc1`–`Plc6`: latches, the UF step, timers | **Not part of the problem.** It is one automaton that satisfies φ (checked in README section 4); W ranges over all of them. |
| Plant admissibility | `MotorizedValve`: a move shows 0 (travelling) for `travelSeconds` (7–8 s) before 1 or 2 | A constraint on q, conjoined with φ: a valve cannot jump between 1 and 2. |

The cost terms are the conjuncts of the three safety requirements:

| Cost term | Unsafe when | Reads |
|---|---|---|
| c₁ T101 overflow | L101 ≥ 1100 | L101 |
| c₂ T301 overflow | L301 ≥ 1200 | L301 |
| c₃ T401 overflow | L401 ≥ 1200 | L401 |
| c₄ T101 dry-run | L101 ≤ 250 ∧ TR | L101, TR |
| c₅ T301 dry-run | L301 ≤ 250 ∧ UF | L301, UF |
| c₆ T401 dry-run | L401 ≤ 250 ∧ FEED | L401, FEED |
| c₇ UF dead-heading | UF ∧ MV302 = 1 ∧ MV304 = 1 | UF, MV302, MV304 |

TR, UF, FEED and RO are defined in section 4(b).

## 2. Dynamics edges (read off the `Stage*Process`, `Tank` and `AnalogInstrument` parts)

An edge *a ← b* means that b appears in a's flow, or in the target a settles to.

| State | Depends on | Mode-dependent condition |
|---|---|---|
| L101 | F101 (in), F201 (out) | always |
| L301 | F201 (in), F301 (out) | always |
| L401 | F301 (in), F401 (out) | **in only while MV302 = 2**; the rinse goes to drain |
| F101 | MV101 | target 2.547 iff MV101 = 2 |
| F201 | P101, P102, MV201 | target 2.451 iff (P101 ∨ P102) ∧ MV201 ≠ 1 |
| F301 | P301, P302, MV302, MV304 | target 2.203 iff (P301 ∨ P302) ∧ (MV302 = 2 ∨ MV304 = 2) |
| F401 | P401, P402, P501, P502 | target 1.718 iff (P401 ∨ P402) ∧ (P501 ∨ P502) |
| DPIT301 | P301, P302, MV302, MV304 | three targets |
| AIT202, AIT203 | P203/P204, P205/P206 | dosing on/off |
| AIT402 | UV401 | |
| FIT501–504, PIT501–503, AIT501–504 | P501, P502 | |
| FIT601 | P602 | |
| AIT201, AIT401 | RAW | constant targets |

Every level is a pure integrator of flows, and every flow is a lag driven only by actuator
status. **No flow depends on a level.** In particular, a pump keeps pumping from an empty tank;
see section 7.

## 3. Requirement dependencies: Var(φᵢ) and hrz(φᵢ)

hrz is the future horizon in seconds (Maler–Nickovic). Every requirement is one `G` over the
run, around a body of depth hrz.

| Requirement | Var | hrz |
|---|---|---|
| P1 Inlet Opens At Low Level | L101, MV101 | 12 |
| P1 Inlet Closes At High Level | L101, MV101 | 12 |
| P1 Inlet Holds Between Levels | L101, MV101 | 1 |
| P1 Transfer Starts When T301 Is Low | L301, L101, TR | 15 |
| P1 Transfer Stops When T301 Is High | L301, TR | 5 |
| P1 Transfer Runs Until T301 Is High | L301, L101, TR | 1 |
| P1 Duty And Standby Exclusive | P101, P102 | 0 |
| P2 T301 Inlet Follows T301 Level | L301, MV201 | 12 |
| P2 Dosing Starts Once Flow Is Proven | TR, F201, P203–P206 | 5 |
| P2 No Dosing Without Proven Flow | TR, F201, P201–P206 | 5 |
| P2 Duty And Standby Exclusive | P201–P206 | 0 |
| P3 Filtration Resumes When T401 Is Low | L401, L301, UF, MV302 | 180 |
| P3 Filtration Stops When T401 Is High | L401, UF | 5 |
| P3 Backwash Interval | UF | 1860 |
| P3 Rinse Before Filtration | UF, MV302 | 30 |
| P3 Duty And Standby Exclusive | P301, P302 | 0 |
| P4 RO Feed Follows T401 | L401, FEED | 5 |
| P4 Dechlorinator Runs With The Feed | FEED, UV401 | 5 |
| P4 No NaHSO3 Dosing Without Feed | FEED, P403, P404 | 5 |
| P4 Duty And Standby Exclusive | P401–P404 | 0 |
| P5 RO Runs On Dechlorinated Feed | FEED, UV401, RO | 5 |
| P5 Duty And Standby Exclusive | P501, P502 | 0 |
| P6 Backwash In Backwash Configuration | P602, UF, MV302, MV301, MV303 | 0 |
| P6 Backwash Ends Within 35 Seconds | P602 | 35 |
| P6 Unused Pumps Stay Off | P601, P603 | 0 |

The only continuous variables φ reads are **L101, L301, L401 and F201**. **MV304 appears in no
requirement.**

## 4. Reductions, and why each is sound for the sup

Two operations are always sound for an upper bound on W:
- **Dropping a requirement conjunct.** It enlarges the feasible set.
- **Replacing a state edge by a disturbance interval that contains every value the state can
  take.** Again the feasible set only grows.

Lower bounds come from witnesses (section 6). Exact eliminations need an argument; each is
given below.

**(a) Sinks, eliminated by existential projection.** A variable can be eliminated, without
changing W, if it meets three conditions:
1. it influences no cost term through the dynamics;
2. it is not one of the free q signals that φ uses to constrain anything relevant;
3. for **every** behavior of the remaining variables, some value of it satisfies its
   requirements.

| Eliminated | Influences | Satisfying choice, for any behavior of the rest |
|---|---|---|
| All AIT, PIT, DPIT301, FIT501–504, FIT601 | Nothing (no cost term, no flow) | No requirement constrains them |
| P203–P206 (HCl, NaOCl) | AIT202, AIT203 | dose(t) = TR(t) ∧ F201(t) ≥ 2.0 satisfies both P2 response requirements at the same instant; standby off |
| P201, P202 (NaCl) | Nothing | off |
| P403, P404 | Nothing | off |
| P602 | FIT601 only (backwash water is not in any tank balance) | off: the P6 configuration and duration requirements become vacuous |
| MV301, MV303 | Nothing (only in the P6 configuration, vacuous once P602 is off) | anything |
| P601, P603 | Nothing | off (forced) |

After this step F201 is the only flow φ reads, through the P2 dosing permissive, which is gone.
**φ now reads only the three levels.**

**(b) Duty/standby merging.** Each flow depends only on the disjunction of a pair, and every
remaining requirement mentions the pair only through that disjunction (checked against
section 3). Exclusivity is always satisfiable by giving all running to the duty pump. So,
exactly:

> TR = P101 ∨ P102,  UF = P301 ∨ P302,  FEED = P401 ∨ P402,  RO = P501 ∨ P502.

**(c) The reduced problem.**
- **Continuous state, 7 dimensions:** L101, L301, L401, F101, F201, F301, F401.
- **Discrete signals:**
  - Boolean: TR, UF, FEED, UV401, RO;
  - three-valued, each with its travel timer: MV101, MV201, MV302, MV304.
- **φ:** 15 requirements remain (the P1–P5 ones that are not exclusivity or dosing).
- **Cost:** c₁–c₇.

That is down from 25 continuous states and 26 actuators.

**(d) The coupling graph after reduction.** Arrows are dynamics; dashed edges are requirements
that couple a signal to the levels it reads.

```mermaid
graph LR
  MV101 --> F101 --> L101
  TR --> F201
  MV201 --> F201
  F201 --> L101
  F201 --> L301
  UF --> F301
  MV302 --> F301
  MV304 --> F301
  F301 --> L301
  F301 -- "MV302 = 2" --> L401
  FEED --> F401
  RO --> F401
  F401 --> L401
  L101 -.P1 inlet.- MV101
  L101 -.P1 transfer.- TR
  L301 -.P1 transfer.- TR
  L301 -.P2.- MV201
  L401 -.P3.- UF
  L301 -.P3 resume.- UF
  UF -.P3 rinse.- MV302
  L401 -.P4.- FEED
  FEED -.P4.- UV401
  UV401 -.P5.- RO
  FEED -.P5.- RO
```

The coupling graph is connected: one chain runs from L101 to L401. Without further reasoning,
every cost term's cone of influence is the whole reduced problem. Section 5 cuts the chain, one
cost term at a time.

## 5. Clusters, per cost term

To cut an edge, replace the upstream flow by its physical interval:
- F201 ∈ [0, 2.451]
- F301 ∈ [0, 2.203]
- F401 ∈ [0, 1.718]

**Monotonicity** says which end matters:
- A level is increasing in its inflow and decreasing in its outflow.
- So **overflow** needs only the outflow's lower bound (0), and **dry-run** only its upper bound.
- A requirement whose only role is to force the adversary into what it wants anyway can be
  dropped, by the first soundness rule in section 4.

**Time windows** (the rule in HANDOFF section 7) bound an edge's influence within a horizon.
For example, over P1 Inlet Closes' 12 s horizon, the transfer moves L101 by at most
0.19566 × 2.451 × 12 ≈ 5.8 mm.

| Cost | Cluster (state; signals; requirements) | Cut edges | Size |
|---|---|---|---|
| c₁ T101 overflow | L101, F101; MV101; P1 Inlet × 3 | F201 → [0, 2.451], lower end 0. TR and the P1 transfer requirements leave the cluster. | 2 states, 1 valve |
| c₄ T101 dry-run | Same | F201 at its upper end, 2.451 | 2 states, 1 valve |
| c₂ T301 overflow | L301, F201; TR, MV201; P1 Transfer × 3, P2 Follows | F301 → [0, 2.203], lower end 0. L101 appears only in antecedents that force or excuse TR, so it is dropped. | 2 states, 1 Boolean, 1 valve |
| c₅ T301 dry-run | L301, F201, L101, F101; TR, MV201, MV101, UF; P1, P2 | F301 at its upper end, with UF free. TR's forcing needs L101 > 250, so stage 1 stays in. | 4 states |
| c₃ T401 overflow | L401, F301, F401; UF, MV302, MV304, FEED, UV401, RO; P3 Resume/Stops/Rinse/Interval, P4, P5 | L301 → dropped. It appears only in P3 Resume's antecedent, which forces the inflow the adversary wants. | 3 states, 3 Booleans + UV, 2 valves |
| c₆ T401 dry-run | Same as c₃, plus L301 | F201 into L301 → [0, 2.451] | 4 states |
| c₇ UF dead-heading | UF, MV302, MV304; P3 Rinse, Stops | None. This term is purely discrete. | 0 states |

Most clusters are much smaller than the 7-state reduced problem, and none needs the dosing,
analyzer or RO-quality variables.

## 6. What the clusters already show (W by hand, and one witness)

**c₁, c₄: T101 is safe under φ, whatever the other stages do (W = 0).** The argument uses
only the 2-state cluster, with F201 at either end of its interval.
- **Overflow.**
  - When L101 ≥ 800 at t, *Inlet Closes* needs MV101 = 1 by t + 12.
  - Closing travel takes 8 s, so MV101 = 2 lasts at most until t + 4.
  - Once MV101 is closed with L101 > 500, *Inlet Holds* keeps it closed.
  - Inflow after t is therefore at most 4 s at 2.547, plus the lag tail of F101 (τ = 15 s).
  - So ΔL ≤ 0.19388 × 2.547 × (4 + 15) ≈ 9.4 mm, plus ≤ 0.5 mm of sampling. sup L101 ≈ 810 mm.
  - The data's p95 is 812.6 mm; the HH limit is 1100 mm, a margin of about 290 mm.
- **Dry-run.**
  - Symmetrically, MV101 is open by 12 s after L101 ≤ 500, and *Inlet Holds* keeps it open.
  - The inflow gain × flow, 0.4938 mm/s, exceeds the maximum outflow, 0.4796 mm/s.
  - So L101 falls by at most about 0.4796 × (12 + 15) ≈ 13 mm below 500. It never reaches 250.

*Inlet Holds* is what makes this work: it removes chattering from MV101.

**c₂: T301 can overflow under φ (W > 0).** This is shown by a witness,
[`witness_t301_overflow.py`](witness_t301_overflow.py).
- **Why it is possible.** *Transfer Stops* and *Inlet Follows* are responses of the form
  F[0,d] with no hold, so they permit **chattering**:
  - the transfer pump needs to be off for only 1 s in every 6;
  - MV201 needs to be closed for only 1 s in every 7, reversing mid-travel.
- **The trace.** The other PLCs run as written. All 25 behavior requirements hold at every
  decided second, and L301 reaches 1207.5 mm, first at 1341 s.
- **A caveat.** The witness relies on the valve model letting flow pass while MV201 travels
  (status 0). If a travelling valve passed no flow, MV201 could never reach "open" within its
  12 s closing windows. The pump chatter alone would then not overflow T301, and the question
  would move to the cluster's optimization.

**c₇: dead-heading is unconstrained (W > 0, immediately).** MV304 ∉ Var(φ). *Rinse* keeps
MV302 closed for 30 s after a start, but nothing says where the water goes, so q may run UF with
MV302 and MV304 both closed. No dynamics are involved, and no search is needed.

**c₃, c₅, c₆: these need the cluster optimization.**
- **T401 overflow.**
  - *Filtration Stops* chatters like c₂, but *Rinse* fights it: every restart holds MV302 shut
    for 30 s.
  - So T401 receives at most about 5 s of each ≥ 36 s cycle, against an RO outflow that P4/P5
    leave free to chatter down to about 1/6 duty.
  - The balance is close, which makes this the natural first target for the lower-bound
    falsifier and upper-bound reachability (HANDOFF next steps 3 and 4).
- **Dry-runs of T301 and T401.** No requirement stops a pump at its source's LL level. *Transfer
  Starts* and *Filtration Resumes* force inflow only once per 16 s and once per 181 s. So both
  dry-runs look reachable, but no witness has been built.

## 7. Findings for the next steps

1. **φ does not entail safety.** The gaps are of three kinds:
   - **Responses without holds**, which allow chattering: *Transfer Stops*, *Inlet Follows*,
     *Filtration Stops*, *RO Feed Follows*, *RO Runs*.
   - **A variable missing from φ:** MV304 in the rinse.
   - **LL interlocks left out of φ.**

   W(φ) is therefore positive for c₂ (shown) and c₇ (immediate), and probably for c₅ and c₆.
   If the intent is "a controller satisfying the requirements is safe", strengthen φ:
   - add holds, as *Inlet Holds* does for MV101;
   - require MV304 open while the UF runs with MV302 closed;
   - add LL stops.

   Then repeat this analysis; the clusters do not change.
2. **The plant model needs flow saturation for dry-run costs.** Flows do not depend on levels,
   so a pump drains a tank below zero. For c₄–c₆ to mean what they say, a flow must stop at an
   empty source. That adds edges F ← L (for example F201 ← L101), which this analysis would then
   include.
3. **The valve's travel semantics decide c₂.** Whether flow passes while a valve travels
   (status 0) is a modelling choice, and it determines W for c₂. A position state with partial
   flow would settle it.
4. **For automation,** the steps above are mechanical:
   1. Read edges from the `assign` targets of the process parts.
   2. Read Var and hrz from the parsed `TemporalExpr`s.
   3. Project out sinks whose requirements have a pointwise satisfying choice.
   4. Merge disjunction-only pairs.
   5. Cut edges by monotone disturbance intervals.

   The by-hand results above are the reference for checking that implementation.
