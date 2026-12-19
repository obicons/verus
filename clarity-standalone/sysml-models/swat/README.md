# SWaT: simulation model

[`model.sysml`](model.sysml) is a SysML v2 model of the SWaT water treatment testbed (iTrust, SUTD).
It covers stages P1–P6 and all 51 tags of the 2015 dataset. The model is **simulation-only**: the
CLARITY simulator (`sysml-models/simulator.py`) runs it. It is not a pipeline model: it has no
`#Neural` controller, no design file and no nuXmv extraction. The six PLCs are written out as
explicit scan code. Besides three safety limits, the model states each stage's intended behavior
as STL requirements (section 4). [`compare.py`](compare.py) checks the model against the dataset,
and [`stl_eval.py`](stl_eval.py) evaluates the STL requirements over traces.
[`DEPENDENCY-ANALYSIS.md`](DEPENDENCY-ANALYSIS.md) works the first step of the worst-case cost
analysis by hand, and [`witness_t301_overflow.py`](witness_t301_overflow.py) is a run that
satisfies every behavior requirement and still overflows T301.

## 1. Running it

Use the repository's environment. Create it once from the repository root (`clarity-standalone/`),
then add pandas for `compare.py`:

```sh
./setup.sh                                                         # creates .venv
.venv/bin/python -m pip install -r sysml-models/swat/requirements.txt
```

Then, from `sysml-models/`:

```sh
../.venv/bin/python simulator.py -m swat/model.sysml -t 1 -d 86400 -o 600      # one day, 1 s steps
../.venv/bin/python simulator.py -m swat/model.sysml --list-parameters          # the 199 parameters
../.venv/bin/python swat/compare.py --start "2015-12-25 00:00:00" --hours 24    # check against the data
../.venv/bin/python swat/compare.py --start "2015-12-28 14:28:21" --hours 12 --stl  # and the STL
```

The OMG validator needs the STL library next to the model:
`validate('../tools/dstl/sysml/STL.sysml', 'swat/model.sysml')` (from `sysml_validation`).

Every threshold, timer, flow, gain, initial state and fault flag is a parameter. For example,
`--plc3-backwash-interval-seconds 900` halves the backwash interval, and `--p101-faulted 1`
fails the duty raw-water pump so that the standby pump P102 runs instead.

Do not run `simulator.py` with a Python that has `pysysml2` installed. That package is not a
CLARITY dependency, and when it is present the parser adds stray duplicate parameters whose
names clash on the simulator's command line. `compare.py` disables `pysysml2` itself.

## 2. Structure

| Part | Instances | Role |
|---|---|---|
| `Plc1`–`Plc6` | `PLC1`–`PLC6` | Stage controllers (section 3) |
| `Pump` | `P101`–`P603` (19) | `cmdRun`, `faulted` → `status` (1 stopped, 2 running) |
| `MotorizedValve` | `MV101`, `MV201`, `MV301`–`MV304` | `cmdOpen` → `status` (0 travelling, 1 closed, 2 open) after `travelSeconds` |
| `UvDechlorinator` | `UV401` | `cmdOn` → `status` (1/2) |
| `Tank` | `T101`, `T301`, `T401` | Level integrates in- and outflow, scaled by gains in mm/s per m³/h |
| `LevelTransmitter` | `LIT101`, `LIT301`, `LIT401` | Reports a tank's level |
| `AnalogInstrument` | 22 FIT/PIT/DPIT/AIT tags | First-order lag to a target (implicit Euler) |
| `Stage1Process`–`Stage6Process` | `PROC1`–`PROC6` | Compute instrument targets and tank flows from the actuators' status |
| `RawWaterSource` | `RAW` | Exogenous water quality (`#ScenarioInput`) |

- **Naming and encoding.** Part instances are named by their SWaT tag, and actuator status uses
  the dataset's encoding. A model tag is therefore `system::<TAG>::status` or
  `system::<TAG>::value`, and compares directly with the CSV column.
- **Execution order.** One step is one PLC scan, and the parts run in the order they are
  declared:
  1. The PLCs read the previous step's instruments and write commands.
  2. The actuators respond.
  3. The process parts set targets and flows.
  4. The instruments settle.
  5. The tanks integrate and the level transmitters read them.
- **Requirements.** The model declares three `#Prohibition` requirements: no tank overflow (HH),
  no pump dry-running from a tank at LL, and no UF feed pump dead-heading. They are the unsafe
  states that a cost function c(x) will weigh. The behavior requirements are separate
  `#Obligation` requirements in STL (section 4).

## 3. PLC logic

The logic is inferred from the switching edges in the dataset. *n* is the number of edges
observed in the attack-period record with its attacks cut out (section 7).

| PLC | Logic | Evidence |
|---|---|---|
| PLC1 | MV101 closes at LIT101 ≥ 800 and opens at LIT101 ≤ 500 | n = 113/116; edges at 801 and 499 (p5–p95 800–808 and 492–500) |
| PLC1 | P101 runs from LIT301 ≤ 800 until LIT301 ≥ 1000, and stops at LIT101 ≤ 250 | n = 128; edges at 796 and 1000. **LL = 250 is from the literature**: it never trips in the data (lowest stop at 264) |
| PLC2 | MV201 follows the same LIT301 band (≤ 800 opens, ≥ 1000 closes) | n = 116/120 |
| PLC2 | HCl (P203) and NaOCl (P205) dosing runs while a transfer pump runs and FIT201 ≥ 2.0 | Matches the pump state at 99.8% of samples; on-edges at FIT201 ≈ 2.0–2.1 |
| PLC2 | NaCl dosing (P201) runs when the operator enables it and the same flow permissive holds | P201 runs only while P101 runs, but its on-runs (2–1100 s) start on 29 Dec and follow no threshold, so it is modelled as operator-driven |
| PLC3 | UF step sequence (the doc comment in `Plc3`): start at LIT401 ≤ 800; stop at LIT401 ≥ 1000; backwash after 1800 s of continuous pump running | Pump runs that end in a backwash last 1805–1808 s, measured from P302 starting |
| PLC3 | Sequence timings: rinse 32 s, backwash (P602) 30 s, drain 46 s; valve travel 7–8 s | Median timings of 124 backwashes |
| PLC3 | Stop at LIT301 ≤ 250; backwash at DPIT301 ≥ 40 kPa | **Literature (paper: backwash on high membrane ΔP); not observed** |
| PLC4 | P402 runs while LIT401 > 250, and UV401 with it | One stop at 248 and one restart at 250 |
| PLC4 | NaHSO3 dosing (P403) runs while the feed runs and AIT402 ≥ 250 mV | **Weak**: the only 60 on-samples all have AIT402 ≥ 251 |
| PLC5 | P501 runs while the RO feed pump and UV401 run | UV401 and P501 switched together in all 3 observed events |
| PLC6 | P602 runs while PLC3 requests a backwash; P601 and P603 stay off | P601 was unused while the data was recorded; P603 is not installed |
| All | When a duty pump is faulted, its standby pump runs (P102, P202, P204, P206, P301, P401, P404, P502) | **Assumed**: the data shows no clean switchover |

## 4. Behavior requirements (STL)

The 25 `#Obligation` requirements at the end of `SWaTSystem` state what each stage should do,
in STL over the observable tags (`s.<TAG>.value`, `s.<TAG>.status`). They use the operators of
the repository's STL library (`tools/dstl/sysml/STL.sysml`, imported as `STL::*`):
`STL::eventually(a, b, { c })` and `STL::always(a, b, { c })`, with bounds in seconds from the
time of evaluation. Each requirement holds at every time of a run, and nests at most one
operator, as the library requires. They are separate from the safety limits: they describe
behavior that a controller should show, not unsafe states.

| Stage | Requirements | Form |
|---|---|---|
| P1 | Inlet opens at L (≤ 500 mm) and closes at H (≥ 800 mm) within 12 s; inlet holds between levels; transfer starts at T301 L (≤ 800 mm, T101 above LL) within 15 s and stops at T301 H (≥ 1000 mm) within 5 s; transfer runs until T301 is high; duty and standby exclusive | Response: *trigger → F[0,d] response*. Persistence: *mode ∧ between levels → G[0,1] (mode ∨ threshold)* |
| P2 | MV201 follows T301's levels within 12 s; HCl and NaOCl dosing within 5 s of proven flow (pump running and FIT201 ≥ 2.0); no dosing pump without proven flow; duty and standby exclusive | Response; state |
| P3 | Filtration to T401 resumes within 180 s of T401 L (≤ 800 mm), allowing for the rinse or a backwash in progress; UF feed stops within 5 s of T401 H (≥ 1000 mm); the feed never runs 1860 s without a break (backwash interval); MV302 stays closed for a started pump's first 30 s (rinse); duty and standby exclusive | Response; ¬G[0,1860]; *start → G[1,30] ¬MV302 open*, where a start is *stopped ∧ F[1,1] running* |
| P4 | RO feed runs above T401's LL (250 mm) and stops at it, within 5 s; UV401 follows the feed within 5 s; no NaHSO3 dosing without feed; duty and standby exclusive | Response; state |
| P5 | RO pump runs within 5 s while the feed runs and UV401 is on, and stops within 5 s otherwise; duty and standby exclusive | Response; state |
| P6 | P602 runs only with the UF feed stopped, MV302 closed and neither backwash valve closed; a backwash ends within 35 s; P601 and P603 stay off | State; response |

- **Literals, not PLC parameters.** Thresholds and deadlines are literal numbers. The
  requirements therefore specify behavior independently of the PLC code and its parameters, so
  a different controller can be judged against the same specification. The deadlines leave
  margin over the dataset's response times: valve travel is 7–10 s, and backwash runs last at
  most 1839 s.
- **Tolerances for the 1 s record.** Two requirements allow for it:
  - The transfer may stop from LIT301 ≥ 999.5 mm. The PLC samples the level faster than the
    record, and the level rises up to 0.5 mm in 1 s; one recorded stop is at 999.90 mm.
  - P602 needs the backwash valves *not closed*, rather than open. In 7 of 3756 backwash
    samples, P602 starts in the second that MV303 finishes opening.
- **The rinse requirement reads a pump start as a stopped sample followed by a running one.** It
  assumes 1 s steps.
- **Not checked by the pipeline.** CLARITY's DSTL companion and monitor need a pipeline model
  with a `#Neural` controller, and nuXmv verification is out of scope here. `stl_eval.py`
  evaluates the requirements on sampled traces instead, with the library's semantics. It is
  checked against a brute-force evaluator for `eventually`, `always` and `until` on random
  signals. A time counts only if all its windows end within the trace.

**Results** (`compare.py --stl`): every requirement holds at every decided second of:
- the closed-loop simulation, on all three windows checked: 28 Dec 14:28 for 12 h, 29 Dec
  06:42 for 4 h, and 25 Dec for 24 h;
- the record, on the two windows with complete columns (28 Dec and 29 Dec).

The one exception is on the 25 Dec normal record. There, *P1 Inlet Closes At High Level* fails
for 92 s, because MV101 is inferred from FIT101 and the flow's decay after closing looks like a
late close.

## 5. Parameters

| Group | Values | Source |
|---|---|---|
| Flows when running (m³/h) | FIT101 2.547, FIT201 2.451, FIT301 2.203, FIT401 1.718, FIT501–504 1.728/1.289/0.733/0.307, FIT601 1.731 | Medians in the running mode |
| Tank gains (mm/s per m³/h, in/out) | T101 0.19388/0.19566, T301 0.19870/0.19794, T401 0.18828/0.19623 | Least squares on level rates in each steady mode (residual ≤ 0.005 mm/s); about 1.4 m² of cross-section |
| Instrument time constants (s) | Flows 10–41, DPIT301 10, PITs 37–71, AITs 120–1530 | Regression of 1-s changes on (target − value) near mode changes. AIT202's 120 s and the AIT201/AIT401 constants are guesses: the data cannot identify them |
| Mode levels | DPIT301 20.0 (filtration), 9.46 (rinse), 1.98 (idle); RO pressures and analyzers in the running and stopped modes; AIT202 −0.07 pH with HCl; AIT203 +12.5 mV with NaOCl; AIT402 149.5 or 324.8 mV (UV on/off) | Medians per mode |
| HH levels in the requirements | T101 1100, T301 1200, T401 1200 mm | **Literature, not checked** against the iTrust technical documentation |

## 6. Validation (`compare.py`)

**Normal record, 25 Dec 2015, 24 h:**
- *Closed loop.* Cycle periods are MV101 4180 s in the data against 4175 s simulated, P101 4185
  against 4175, P302 1954 against 1904, and P602 4171 against 4175. The cycle counts (21/21/42/21)
  match exactly.
  - Every actuator's on-fraction is within 0.01 of the data.
  - The LIT p5–p95 ranges are within about 8 mm.
- *Replay* (recorded actuators drive the plant, levels re-anchored hourly):
  - level RMSE: LIT101 3.9 mm, LIT301 6.0 mm, LIT401 9.4 mm;
  - flow RMSE: 0.05–0.15 m³/h;
  - DPIT301 RMSE: 0.53 kPa.

**Attack-period record with attacks cut out, 28 Dec 14:28, 12 h:**
- Replay level RMSE is 6–10 mm.
- The closed loop cycles about 8% slower than this record. The plant ran faster in this period
  (P101 period 3850 s against 4180 s in the normal record), and the model is calibrated to the
  combined data.

**Known gaps:**
- **Analyzers.** AIT and PIT readings are right per mode but do not follow their slow day-to-day
  drift, which is exogenous. For example, AIT402 is 167 mV in the data against 150 simulated, and
  AIT504 is 11.7 against 14.4. Set the `RAW` and `PROC*` mode levels per run if a run needs them.
- **Dosing effects.** NaCl dosing has no effect on AIT201 in the model.
- **Inferred columns.** On the normal record, MV101, MV201 and MV303 are inferred, with no
  travelling state, so their switch rates are not comparable.
- **Validator warning.** The OMG SysML v2 Pilot Implementation finds the model valid with one
  warning: "bound features should have conforming types", on the division in
  `AnalogInstrument`'s lag update.

## 7. The data file

`data/SWaT/normal.csv` is not just the normal record. It contains three pieces:
1. **Rows 0–395,297:** the attack-period record (28 Dec 2015 10:00 to 2 Jan 2016 15:00) with
   its attack windows cut out (36 gaps), relabelled `Normal`. All columns are present.
2. **Rows 395,298–892,097:** the normal record (22 Dec 16:00 to 28 Dec 10:00). MV101, AIT201,
   MV201, P201, P202, P204 and MV303 are empty.
3. **The remaining rows:** a second, identical copy of the normal record from 16:30, the
   published v1 file.

The first hours of the normal record are plant start-up. The attack-period rows include
recovery transients after each cut attack. `compare.py` sorts the data, removes duplicate
timestamps, and keeps each timestamp's complete row.
